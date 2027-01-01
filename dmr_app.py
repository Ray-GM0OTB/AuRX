#!/usr/bin/env python3
"""
AuRX (by GM0OTB) - multi-mode receiver app backend for the SDRplay RSP1B.

Runs a small local web server (127.0.0.1:8737) that drives the SDR,
demodulates one DMR channel, feeds DSD-FME over TCP (port 7355) and streams
spectrum / decoder output to the UI window.

  python3 dmr_app.py --open        # start and open the window
  python3 dmr_app.py --demo        # force the built-in simulated signal source
"""
import argparse
import collections
import json
import math
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dmr_rx import DMRDemod, TCPSink, AUDIO_RATE, ANALOG_MODES, MODE_BW, CWDecoder, RTTYDecoder  # noqa: E402
from sstv import SSTVDecoder, write_png, MODE_NAMES as SSTV_MODE_NAMES  # noqa: E402
import sstv_tx  # noqa: E402
import sstv_txrig  # noqa: E402
import sstv_rxaudio  # noqa: E402
from aprs import AFSKDemod, parse_ax25, parse_aprs  # noqa: E402
from digi import DigiDecoder, BANDS as DIGI_BANDS  # noqa: E402
from lora import LoRaRx  # noqa: E402
import ais as aislib  # noqa: E402
import sdrplay_direct  # noqa: E402
import rtlsdr_direct  # noqa: E402
import webfeeds  # noqa: E402
import meshcore  # noqa: E402
import rfprint  # noqa: E402
import pocsag  # noqa: E402
import adsb as adsblib  # noqa: E402
import acars as acarslib  # noqa: E402
import tetra as tetralib  # noqa: E402
import radiosonde  # noqa: E402
import fmbc  # noqa: E402
import autodetect  # noqa: E402
import modeid  # noqa: E402
import mpt1327 as mptlib  # noqa: E402
import spyserver  # noqa: E402
import base64  # noqa: E402

NARROW_BW = 6500.0     # channel filter cut-off for 12.5 kHz channels (FM narrow)
# digital voice: channel filter cut-off matched to each mode's signal (narrower = less noise into the
# discriminator; in tests a weak DMR signal gave ~3.5x fewer symbol errors at 4 kHz than at 6.5 kHz)
DIGI_BW = {"dmr": 4000.0, "p25": 4000.0, "dstar": 4000.0, "ysf": 5000.0, "nxdn96": 5000.0, "m17": 5000.0,
           "nxdn48": 3500.0, "dpmr": 3500.0, "auto": 5000.0,
           "aprs": 5000.0,     # APRS: 10 kHz wide instead of 13
           "sonde": 8000.0}    # radiosonde: ~16 kHz channel for the 4800-baud GFSK – about 0.7 dB more sensitive, no loss up to 4.5 kHz deviation
VOICE_DIGI = ("dmr", "dstar", "ysf", "m17", "dpmr", "p25", "nxdn48", "nxdn96", "auto")
AFC_MAX = 3000.0       # Hz: largest correction the digital-mode AFC makes
# modes with the squelch control: audio recordings only run while the squelch is open
SQL_GATED = ("fm", "am", "sam", "usb", "lsb", "cw", "rtty", "sstv", "aprs", "ft8", "ft4", "wspr") + VOICE_DIGI
REC_PREROLL = 0.3      # seconds kept from just before the squelch opens
FM_WIDE_BW = 10000.0   # 25 kHz channels: 5 kHz deviation + 3 kHz audio (Carson ~16 kHz)

IS_WIN = sys.platform == "win32"
NOWIN = {"creationflags": 0x08000000} if IS_WIN else {}     # CREATE_NO_WINDOW: no console flashes on Windows
UI_PORT = 8737
DSD_PORT = 7355
DSD_UDP_PORT = 23456          # Windows: DSD-FME's decoded voice comes back here (-o udp)
CONFIG = (Path(os.environ.get("APPDATA", Path.home())) / "AuRX" / "settings.json") if IS_WIN \
    else Path.home() / ".dmr_receiver.json"
RECORD_DIR = Path.home() / "Music" / "AuRX Recordings"
_OLD_REC = Path.home() / "Music" / "DMR Recordings"
try:                                     # the app was called "DMR Receiver" before: keep its recordings
    if _OLD_REC.is_dir() and not RECORD_DIR.exists():
        _OLD_REC.rename(RECORD_DIR)
except OSError:
    pass
try:
    APP_VERSION = (Path(__file__).resolve().parent / "VERSION").read_text().strip()
except OSError:
    APP_VERSION = "dev"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
RE_TG = re.compile(r"\b(?:TGT|TG|Target)\s*[=:]\s*(\d+)", re.I)
RE_SRC = re.compile(r"\b(?:SRC|RID|Source)\s*[=:]\s*(\d+)", re.I)
RE_SLOT = re.compile(r"\bSlot\s*([12])", re.I)
RE_NAC = re.compile(r"\bNAC\s*[=:]?\s*(?:0x)?([0-9A-F]{3})\b", re.I)
# DSD-FME decoder selection per receive mode
MODE_ARGS = {"dmr": ["-fs"], "dstar": ["-fd"], "ysf": ["-fy"], "m17": ["-fz"], "dpmr": ["-fm"], "p25": ["-f1"], "nxdn48": ["-fi"], "nxdn96": ["-fn"], "adsb": [], "acars": [], "tetra": [],
             "auto": ["-fa"], "fm": ["-fA"], "am": [], "sam": [], "usb": [], "lsb": [], "cw": [], "rtty": [], "sstv": [], "aprs": [], "ft8": [], "ft4": [], "wspr": [], "meshcore": [], "ais": [], "pocsag": [], "freedv": [], "mpt1327": ["-fA"], "sonde": [], "wfm": []}
DIGI_MODES = ("ft8", "ft4", "wspr")
PLAYER_MODES = ("am", "sam", "usb", "lsb", "cw", "rtty", "sstv", "aprs", "freedv", "wfm") + DIGI_MODES     # demodulated here and played straight to the audio output
FINE_MODES = ("am", "sam", "usb", "lsb", "cw", "rtty", "sstv", "freedv") + DIGI_MODES       # small retunes move the software mixer, not the SDR
MODE_NAMES = {"dmr": "DMR", "dstar": "D-STAR", "ysf": "Fusion (C4FM)", "m17": "M17", "dpmr": "dPMR", "p25": "P25", "nxdn48": "NXDN48", "nxdn96": "NXDN96", "adsb": "ADS-B", "acars": "ACARS", "tetra": "TETRA",
              "auto": "Auto", "fm": "FM", "wfm": "FM Broadcast", "am": "AM", "sam": "AM (sync)", "usb": "USB", "lsb": "LSB", "cw": "CW", "rtty": "RTTY", "sstv": "SSTV", "aprs": "APRS", "ft8": "FT8", "ft4": "FT4", "wspr": "WSPR", "meshcore": "MeshCore", "ais": "AIS", "pocsag": "POCSAG", "freedv": "FreeDV", "mpt1327": "MPT1327", "sonde": "Radiosonde"}
SILENT_MODES = ("meshcore", "ais", "pocsag", "adsb", "acars", "tetra", "sonde")                 # data only: no audio player / DSD-FME
# M17 link setup:  CAN: 0 DST: BROADCAST SRC: M0ABC Voice (3200bps)
RE_M17 = re.compile(r"CAN:\s*(\d+)\s+DST:\s*(.+?)\s+SRC:\s*([A-Z0-9\-/.]+)")
# dPMR:  TG=0000123 Src=0004567 Channel Code=01
# NXDN (DSD-FME -fi / -fn):  Group Call - Half Duplex 4800bps/EHR (00) - Src=1234 - Dst/TG=56
RE_NXDN = re.compile(r"\bSrc=(\d+)\s*-\s*Dst/TG=(\d+)")
RE_NXDN_RAN = re.compile(r"\bRAN\s+(\d{1,2})\b")
RE_DPMR = re.compile(r"TG=([0-9*]{1,7})\s+Src=([0-9*]{1,7})(?:\s+Channel Code\s*=\s*(\d+))?")
# D-STAR header:  RPT 2: GB7XX  G RPT 1: GB7XX  B DST: CQCQCQ   SRC: M0ABC   ID51
RE_DSTAR = re.compile(r"DST:\s?(.{1,8}?)\s*SRC:\s?([A-Z0-9/ ]{1,8})([A-Z0-9 ]{0,4})")
RE_DSTAR_RPT = re.compile(r"RPT 1:\s?(.{1,8})")
# YSF (Fusion):  DST: ALL        SRC: M0ABC      (fields 10 chars; SRC can also come alone)
RE_YSF_DST = re.compile(r"DST:\s?([A-Z0-9*/\- ]{1,10})")
RE_YSF_SRC = re.compile(r"SRC:\s?([A-Z0-9/\-]{3,10})")
RE_CALL = re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9]{3,8}(?:[/\-.][A-Z0-9]{1,4})?$")
# encryption algorithm IDs as DSD-FME prints them (ALG ID: 0x..); P25 0x80 means unencrypted
ALG_NAMES = {0x01: "RC4 (Anytone)", 0x02: "RC4", 0x21: "RC4 (Motorola EP)", 0x22: "DES", 0x23: "3DES", 0x24: "AES-128",
             0x25: "AES-256", 0x81: "DES", 0x83: "3DES", 0x84: "AES-256", 0x89: "AES-128", 0x9F: "DES-XL", 0xAA: "RC4 (ADP)"}
RE_ALG = re.compile(r"ALG\s*ID\s*[:=]?\s*0x([0-9A-F]{2})", re.I)
RE_CC = re.compile(r"\bColor Code\s*[=:]?\s*(\d+)|\bCC\s*[=:]\s*(\d+)", re.I)

DEFAULTS = {
    "freq": 439_612_500.0,
    "rate": 1_920_000.0,
    "rx_rate": 0,              # SDR sample rate override (Hz); 0 = Auto (derive from span)
    "offset": 200_000.0,
    "agc": True,
    "gain": 45.0,
    "ppm": 0.0,
    "audio_gain": 40000.0,
    "source": "sdrplay",          # "sdrplay" or "demo"
    "device": "driver=sdrplay",
    "dsd_path": "",
    "dsd_args": "",
    "autostart_dsd": True,
    "id_lookup": True,
    "audio_out": "KT USB Audio",
    "scan_limits": [
        {"name": "70cm DMR", "start": 438_000_000.0, "stop": 440_000_000.0, "on": True},
        {"name": "70cm inputs", "start": 430_000_000.0, "stop": 432_000_000.0, "on": False},
    ],
    "lockouts": [],
    "smeter_k": -124.0,
    "chan": {"tg": None, "cc": None, "ts": 0},
    "wsjtx_path": "",          # folder with jt9 / wsprd (auto-detected when empty)
    "lora_sf": 8,              # MeshCore: UK/EU narrow = 869.618 MHz, 62.5 kHz, SF8, CR 4/8
    "lora_bw": 62500.0,
    "mesh_channels": "",       # extra MeshCore hashtag channels to decrypt, comma separated
    "ais_udp": False,          # AIS: also send NMEA !AIVDM sentences to UDP 127.0.0.1:10110 (OpenCPN etc.)
    "rec_iq": False,           # Rec button records IQ (the 150 kHz band, float WAV) instead of audio
    "iq_bits": 32,             # IQ recording sample depth: 8 or 16 (PCM) or 32 (float). Lower = smaller files
    "rx_bits": 16,             # RX path sample depth: 16 (full RSP precision) or 8 (quantise the input to 8-bit)
    "web_aprs": False,         # also show APRS stations from APRS-IS (internet) around your locator
    "web_ais": False,          # also show ships from aisstream.io (needs a free API key)
    "aisstream_key": "",
    "web_mesh": False,
    "web_adsb": False,         # also show aircraft from the internet (adsb.lol, adsb.fi as a fallback)
    "web_sonde": False,        # also show radiosondes from the internet (SondeHub)
    "callsign": "",            # your callsign: the read-only APRS-IS login (receive only, never transmits)         # also show nodes from the MeshCore map (map.meshcore.io)
    "web_radius": 150.0,       # km around your locator for the internet data
    "freedv_mode": "700E",     # FreeDV: 700E, 700D, 1600 (2020 needs LPCNet, not built)
    "span": 150000.0,          # spectrum / waterfall width in Hz
    "tune_step": 0.0,          # tuning step in Hz chosen in the UI (0 = automatic); 0.1 Hz .. 1 MHz
    "eject_dmg": True,         # eject the AuRX installer disk image when the app quits
    "bias_tee": False,
    "dc_correct": True,        # RSP: hardware DC-offset correction (removes the centre spike)
    "iq_correct": True,        # RSP: hardware I/Q-imbalance correction (suppresses the mirror image)
    "afc": True,               # digital voice: follow the transmitter's frequency error (AFC)
    # ---- SSTV transmit (IC-9700 via CI-V PTT + USB Audio CODEC). The ONLY part of AuRX that keys a transmitter.
    "tx_mode": "martin_m1",    # default SSTV TX mode (martin_m1 / scottie_s1 / robot36 / pd120)
    "tx_ptt": "cat",           # how TX is keyed: cat (CI-V) / vox / manual
    "tx_civ_port": "",         # CI-V serial port ("" = auto-detect; IC-9700 = /dev/tty.SLAB_USBtoUART)
    "tx_civ_addr": "A2",       # IC-9700 CI-V address (hex)
    "tx_civ_baud": 19200,      # CI-V USB baud rate
    "tx_audio_out": "",        # TX audio output device ("" = auto -> "USB Audio CODEC")
    "tx_level": 80,            # TX audio level, percent
    "tx_timeout": 360,         # safety cap (s); the effective cut is always at least the mode's own length
    "tx_follow": False,        # mirror the radio's VFO frequency in AuRX (reads freq over CAT)
    "tx_rig_mode": "usbd",     # set the radio's mode before TX: none / fm / usb / usbd (USB-data)
    "sstv_audio_src": "sdr",   # legacy SSTV-only audio source (kept for back-compat; mirrors audio_in_src)
    "audio_in_src": "sdr",     # global receive-audio source: sdr (the SDR) or radio (radio's USB sound card). Decodes audio-based modes (SSTV, FT8/FT4/WSPR, APRS) from the radio's USB sound card.
    "sstv_sdr_fm": False,      # when decoding SSTV from the SDR: False = SSB, True = FM (e.g. 2m FM SSTV)
    "sstv_radio_dev": "",      # SSTV radio-audio input device ("" = auto -> first "USB Audio CODEC"; or "idx: name")
    "sstv_radio_filter": "off", # radio-audio prefilter: off / bp1 (1000-2500) / bp2 (1100-2400) / hp (high-pass 900)
    "sstv_debug_rec": False,   # when true, save the first 16s of radio SSTV audio to ~/Library/Logs for diagnosis
    # SSTV TX text overlay (e.g. callsign) - up to 3 lines, composited onto the picture client-side.
    # Each: {text, color, size, font (sans/serif/mono/impact), bold, outline, x, y} - x/y are 0..1 fractions.
    "tx_lines": [
        {"text": "", "color": "#ffff00", "size": 28, "font": "sans", "bold": True, "outline": True, "x": 0.04, "y": 0.90},
        {"text": "", "color": "#ffffff", "size": 22, "font": "sans", "bold": True, "outline": True, "x": 0.04, "y": 0.80},
        {"text": "", "color": "#ffffff", "size": 22, "font": "sans", "bold": True, "outline": True, "x": 0.04, "y": 0.70},
    ],
    "tx_protocol": "civ",      # rig control protocol: civ (Icom CI-V) or yaesu (Yaesu CAT)
    "tx_preset": "IC-9700",    # name of the active radio preset
    "tx_presets": [            # saved radio profiles (switch radios in one click)
        {"name": "IC-9700",      "protocol": "civ",   "port": "", "baud": 19200, "addr": "A2", "ptt": "cat", "rig_mode": "usbd"},
        {"name": "Yaesu FTDX10", "protocol": "yaesu", "port": "", "baud": 38400, "addr": "",   "ptt": "cat", "rig_mode": "usbd"},
    ],
    "dmr_bw": 4000,            # DMR channel-filter cut-off (Hz, one-sided). 3000-6500; lower rejects more noise
    "dmr_rrc": False,          # DMR: apply a root-raised-cosine symbol matched filter before DSD-FME
    "spy_favs": [],            # favourite SpyServers: [{host, port, name, device, rate, min, max}]
    "dsd_smooth": True,        # digital voice: DSD-FME's audio comes back to AuRX and plays through a jitter buffer         # RTL-SDR (NESDR SMArt v5, RTL-SDR Blog): power an LNA / active antenna through the coax
    "locator": "",             # your Maidenhead locator (map centre, distances)
    "rtty_baud": 45.45,        # RTTY: baud rate (45.45 amateur standard, 50, 75)
    "rtty_shift": 170.0,       # RTTY: shift in Hz (170 amateur, 425 / 850 commercial)
    "rtty_rev": False,         # RTTY: swap mark and space
    "fm_wide": False,          # FM mode: 25 kHz (5 kHz deviation) channel filter instead of 12.5 kHz
    "squelch_on": True,        # mute audio below the squelch level (analogue audio and decoded digital voice)
    "volume": 1.0,             # listening volume, 0..1.5 (applies to everything AuRX plays)
    "mute": False,             # mute button
    "squelch": -120.0,         # squelch level in dBm (S9 = -93 dBm, 6 dB per S-unit)
    "pocsag_fmt": "auto",      # POCSAG message text: auto (from the function bits and content), alpha or numeric
    "mpt_follow": True,        # MPT1327: follow speech calls to their traffic channel
    "mpt_base": 0.0,           # MPT1327: frequency of channel 0 (Hz); 0 = learn it from the control channel
    "mpt_step": 12500.0,       # MPT1327: channel spacing (Hz)
    "mpt_hang": 2.0,           # MPT1327: seconds without a carrier before going back to the control channel
    "rfp_on": False,           # RF fingerprinting: capture every carrier key-up on the tuned channel
    "rfp_thresh": 12.0,        # key-up trigger: dB above the channel's noise floor
    "rfp_keep_iq": True,       # keep each key-up's IQ (≈100 kB) in the database so it can be re-analysed
    "dsd_mode": "dmr",         # dmr | dstar | ysf | auto | fm   # manual channel filters: talkgroup, colour code, time slot (0 = both)        # RSP calibration: dBm = channel dBFS + total gain reduction + K
    "memories": [
        {"name": "Example 70cm DMR", "freq": 439_612_500.0},
    ],
}


def log(msg):
    print(f"[dmr_app] {msg}", file=sys.stderr, flush=True)


def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CONFIG.read_text()))
    except Exception:
        pass
    # keep the SDR rate sane for the wide-audio modes, even from a saved wide span
    m = cfg.get("dsd_mode")
    sp = cfg.get("span", 0) or 0
    if m == "wfm" and (sp < 220_000 or sp > 400_000):
        cfg["span"] = 240_000
    return cfg


def save_cfg(cfg):
    try:
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(cfg, indent=2))
    except Exception as e:
        log(f"could not save settings: {e}")


_WIN_DSD = []


def _win_dsd_search():
    """Windows: DSD-FME is a Cygwin build unpacked anywhere; look in the usual places (once)."""
    if _WIN_DSD:
        return _WIN_DSD[0]
    home = Path.home()
    drive = os.environ.get("SystemDrive", "C:") + "\\"
    roots = [Path(os.environ.get("LOCALAPPDATA", str(home))) / "AuRX" / "dsd-fme", Path(drive), home,
             home / "Downloads", home / "Desktop", home / "Documents", Path(drive, "cygwin64", "home")]
    found = None
    for r in roots:
        if found:
            break
        try:
            if not r.is_dir():
                continue
            pats = ["dsd-fme.exe", "*/dsd-fme.exe", "*/*/dsd-fme.exe", "*/*/*/dsd-fme.exe"]
            if r in (Path(drive), home):                     # big folders: only dsd-fme* subfolders
                pats = ["dsd*/dsd-fme.exe", "dsd*/*/dsd-fme.exe", "dsd*/*/*/dsd-fme.exe", "dsd*/*/*/*/dsd-fme.exe"]
            for pat in pats:
                hits = sorted(r.glob(pat), key=lambda x: -x.stat().st_mtime)
                if hits:
                    found = str(hits[0])
                    break
        except Exception:
            continue
    _WIN_DSD.append(found)
    return found


def find_dsd(path_hint=""):
    cands = [path_hint] if path_hint else []
    if path_hint and IS_WIN and os.path.isdir(path_hint):
        cands.append(os.path.join(path_hint, "dsd-fme.exe"))
    cands += [shutil.which("dsd-fme") or "", "/opt/homebrew/bin/dsd-fme", "/usr/local/bin/dsd-fme",
              str(Path.home() / "dsd-fme/build/dsd-fme")]
    if IS_WIN:
        cands.append(_win_dsd_search() or "")
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def tool_env(cfg=None):
    """Environment for helper programs: Homebrew on macOS; on Windows, DSD-FME's folder (and the
    Cygwin bin folder next to it, which holds cygwin1.dll and PulseAudio)."""
    env = dict(os.environ)
    if IS_WIN:
        extra = []
        d = find_dsd((cfg or {}).get("dsd_path", ""))
        if d:
            p = Path(d).parent
            for q in (p, p / "bin", p.parent / "bin", p.parent.parent / "bin"):
                if q.is_dir():
                    extra.append(str(q))
    else:
        extra = ["/opt/homebrew/bin", "/usr/local/bin"]
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    return env


def player_cmd(env):
    """Command that plays raw PCM from stdin like PulseAudio's paplay (winplay.py on Windows)."""
    if IS_WIN:
        py = sys.executable
        if py.lower().endswith("pythonw.exe"):
            alt = py[:-len("pythonw.exe")] + "python.exe"
            py = alt if os.path.isfile(alt) else py
        return [py, str(HERE / "winplay.py")]
    p = shutil.which("paplay", path=env["PATH"])
    return [p] if p else None


def open_path(path):
    """Show a folder or file in Finder / Explorer."""
    if IS_WIN:
        os.startfile(str(path))
    else:
        subprocess.Popen(["open", str(path)])


QUIT = []          # set by main(): call QUIT[0]() to shut down cleanly


def request_quit(delay=0.2):
    def go():
        time.sleep(delay)
        if QUIT:
            QUIT[0]()
        else:
            os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=go, daemon=True).start()


# ------------------------------------------------------------------ sources
_RELEASED = []

# RSP1A / RSP1B LNA gain reduction (dB) per LNA state, by band (SDRplay API spec)
LNA_GR = [
    (60e6,   [0, 6, 12, 18, 37, 42, 61]),
    (420e6,  [0, 6, 12, 18, 20, 26, 32, 38, 57, 62]),
    (1000e6, [0, 7, 13, 19, 20, 27, 33, 39, 45, 64]),
    (2.1e9,  [0, 6, 12, 20, 26, 32, 38, 43, 62]),
]


def lna_reduction(freq, state):
    for top, tbl in LNA_GR:
        if freq < top:
            return tbl[max(0, min(len(tbl) - 1, int(round(state))))]
    return 0


def s_units(dbm):
    """IARU VHF/UHF S-meter: S9 = -93 dBm, 6 dB per S-unit."""
    if dbm <= -93:
        return f"S{max(0, int(round(9 + (dbm + 93) / 6)))}"
    over = int(round(dbm + 93))
    return "S9" if over < 1 else f"S9+{over}"
def _soapy_has_sdrplay():
    try:
        import SoapySDR
        return any("sdrplay" in m.lower() for m in SoapySDR.listModules())
    except Exception:
        return False


def _use_direct():
    """RSPs through sdrplay_api directly: always on Windows, elsewhere when SoapySDR can't see them."""
    return sdrplay_direct.available() and (IS_WIN or not _soapy_has_sdrplay())


# ---- spectrum span <-> SDR sample rate
# The channel sits `offset` (200 kHz) from the hardware centre, so the band must hold half the span
# on each side of it plus the offset, with some room for the anti-alias filter roll-off.
SPANS = (12_500, 25_000, 50_000, 100_000, 150_000, 300_000, 600_000, 1_000_000, 1_500_000,
         2_000_000, 3_000_000, 5_000_000, 7_500_000)
RSP_RATES = (768_000, 2_304_000, 3_072_000, 4_608_000, 6_144_000, 8_064_000, 9_984_000)   # all x 48 kHz
RTL_RATES = (960_000, 1_920_000, 2_400_000)
USABLE = 0.85


def sdr_kind(cfg):
    if cfg.get("source") == "demo":
        return "demo"
    kv = dict(x.split("=", 1) for x in str(cfg.get("device", "")).split(",") if "=" in x)
    return {"rtlsdr": "rtl", "spyserver": "spy"}.get(kv.get("driver"), "rsp")


SPY_OFFSET = 30_000.0   # SpyServer: keep the channel just off the centre (RTL-SDR DC spike) without wasting bandwidth


def tune_offset(cfg):
    """How far below the wanted frequency the SDR's centre goes (keeps the channel off the DC spike)."""
    if sdr_kind(cfg) == "spy":                     # Airspy / HF+ have no DC spike: tune straight to the channel
        return 0.0 if _spy_kv(cfg).get("dev", "").lower().startswith("airspy") else SPY_OFFSET
    return float(cfg.get("offset", 200_000))


def _spy_kv(cfg):
    return dict(x.split("=", 1) for x in str(cfg.get("device", "")).split(",") if "=" in x)


def spy_rates(cfg):
    """Rates AuRX can get from the SpyServer in the device string (maxrate= from the directory), narrowest first."""
    try:
        top = float(_spy_kv(cfg).get("maxrate") or 2_400_000)
    except ValueError:
        top = 2_400_000.0
    out = sorted({spyserver.aurx_rate(top / (1 << d)) for d in range(0, 8) if top / (1 << d) >= 96_000})
    return out or [spyserver.aurx_rate(top)]


def max_span(cfg, file_rate=None):
    """Widest span the receiver can show: RSP 7.5 MHz (10 MS/s, 8 MHz filter), RTL-SDR 1.5 MHz (2.4 MS/s)."""
    off = tune_offset(cfg)
    if file_rate:
        top = file_rate * 0.9
    else:
        k = sdr_kind(cfg)
        rates = {"rtl": RTL_RATES, "rsp": RSP_RATES, "spy": spy_rates(cfg)}.get(k)
        forced = _rx_rate_override(cfg, rates)
        if forced:                                   # manual sample rate caps the usable span
            top = min(forced * USABLE, 8e6 if k == "rsp" else forced) - 2 * off
        else:
            top = {"rtl": RTL_RATES[-1] * USABLE - 2 * off, "rsp": min(RSP_RATES[-1] * USABLE, 8e6) - 2 * off,
                   "spy": spy_rates(cfg)[-1] * USABLE - 2 * off,
                   "demo": float(cfg.get("rate", 1_920_000)) * USABLE - 2 * off}[k]
    return float(max([x for x in SPANS if x <= top] or [SPANS[0]]))


def _rx_rate_override(cfg, rates):
    """The manual sample-rate override in Hz if set and valid for this source, else 0 (Auto).
    Ignored for ADS-B and FM broadcast, which must run at a fixed rate."""
    if cfg.get("dsd_mode") in ("adsb", "wfm"):
        return 0.0
    try:
        f = float(cfg.get("rx_rate") or 0)
    except (TypeError, ValueError):
        return 0.0
    return f if (f and rates and f in rates) else 0.0


def rate_for(cfg, kind=None):
    """Sample rate for the current span and mode (ADS-B needs megahertz whatever the span)."""
    kind = kind or sdr_kind(cfg)
    rates = RTL_RATES if kind == "rtl" else spy_rates(cfg) if kind == "spy" else RSP_RATES
    off = tune_offset(cfg)
    need = (min(float(cfg.get("span", 150_000)), max_span(dict(cfg, source="sdrplay"))) + 2 * off) / USABLE
    mode = cfg.get("dsd_mode")
    if mode == "adsb":
        need = max(need, 2_400_000 if kind == "rtl" else 6_000_000)
    elif mode == "wfm":
        need = min(need, 760_000)      # FM broadcast: ~200 kHz is plenty; cap the rate so the SDR never overruns USB
    forced = _rx_rate_override(cfg, rates)
    if forced and forced >= need:      # honour a manual sample rate that still fits the span
        return float(forced)
    return float(next((r for r in rates if r >= need), rates[-1]))


def if_bandwidth_for(cfg, rate):
    """Analogue IF filter: wide enough for the span plus the offset, never needlessly wide."""
    off = float(cfg.get("offset", 200_000))
    span = min(float(cfg.get("span", 150_000)), max_span(dict(cfg, source="sdrplay")))
    need = max(2 * (off + 20_000), span + 2 * off + 50_000)
    if cfg.get("dsd_mode") == "adsb":
        need = max(need, min(rate * 0.8, 5e6))
    return min(need, 8e6)


def open_source(cfg):
    kv = dict(x.split("=", 1) for x in str(cfg.get("device", "")).split(",") if "=" in x)
    if kv.get("driver") == "spyserver":
        host = kv.get("host", "")
        if not host:
            raise RuntimeError("SpyServer: no server chosen (Settings › SDR device › SpyServer network)")
        return spyserver.SpyServerSource(cfg, host, int(kv.get("port", 5555) or 5555), want_rate=rate_for(cfg, "spy"), log=log)
    if kv.get("driver") == "rtlsdr":
        # RTL-SDR: 960 kS/s for narrow spans (192 kHz after the first decimation), up to 2.4 MS/s, its top rate
        rate = rate_for(cfg, "rtl")
        idx = kv.get("index", "0")
        return rtlsdr_direct.RTLSDRSource(cfg, serial=kv.get("serial", ""), index=int(idx) if idx.isdigit() else 0,
                                          rate=rate, log=log, model=kv.get("model", ""))
    if _use_direct():
        rate = rate_for(cfg, "rsp")
        src = sdrplay_direct.SDRplayDirect(dict(cfg, if_bw=if_bandwidth_for(cfg, rate)), kv.get("serial", ""),
                                           rate=rate, log=log, lna_reduction=lna_reduction)
        src.want_rate = rate
        return src
    return SoapySource(cfg)


class SoapySource:
    def __init__(self, cfg):
        import SoapySDR
        from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
        self.S, self.RX = SoapySDR, SOAPY_SDR_RX
        self.dev = SoapySDR.Device(cfg["device"])
        self.is_pluto = "plutosdr" in str(cfg.get("device", "")).lower()
        self.name = self.dev.getHardwareKey()
        ser = dict(kv.split("=", 1) for kv in str(cfg["device"]).split(",") if "=" in kv).get("serial")
        if ser:
            self.name = f"{self.name} · {ser}"         # which RSP, when more than one is connected
        log(f"opened SDR {cfg['device']!r}: {self.name}")
        # Pick a rate the device actually supports that divides evenly to 48 kHz.
        try:
            rates = [float(r) for r in self.dev.listSampleRates(SOAPY_SDR_RX, 0)]
        except Exception:
            rates = []
        good = sorted(r for r in rates if r >= 192_000 and abs(r / AUDIO_RATE - round(r / AUDIO_RATE)) < 1e-9)
        want = 768_000.0 if 768_000.0 in good else (min((r for r in good if r >= 384_000), default=None) or (good[-1] if good else cfg["rate"]))
        wide = rate_for(cfg, "rsp")
        if wide > 768_000:
            # wide spans and ADS-B: SoapySDRPlay3 takes any rate from 2 MS/s up, though it lists only a few
            want = wide
        if self.is_pluto:
            # ADALM-Pluto (AD936x) takes a continuous rate range; 768 kS/s = 16x 48 kHz and suits the
            # narrowband transponder. Override the SDRplay-oriented selection above.
            want = 768_000.0
        self.want_rate = want
        self.dev.setSampleRate(SOAPY_SDR_RX, 0, want)
        self.rate = float(self.dev.getSampleRate(SOAPY_SDR_RX, 0))
        log(f"sample rates offered: {rates} -> requested {want}, device reports {self.rate}")
        ratio = self.rate / AUDIO_RATE
        # The Pluto's AD936x clock lands ~1 Hz off an exact 48 kHz multiple (e.g. 767999 for 768000).
        # That is ~1 ppm - inaudible - so accept it and treat it as the clean multiple for the 48 kHz pipeline.
        tol = 0.05 if self.is_pluto else 1e-9
        if abs(ratio - round(ratio)) > tol:
            raise RuntimeError(f"device is running at {self.rate} S/s, which is not a multiple of 48 kHz")
        if self.is_pluto:
            self.rate = round(ratio) * float(AUDIO_RATE)
        # IF bandwidth wide enough to pass the offset channel
        try:
            bws = [float(b) for b in self.dev.listBandwidths(SOAPY_SDR_RX, 0)]
            need = if_bandwidth_for(cfg, self.rate)
            ok = [b for b in bws if b >= need] if bws else []
            self.dev.setBandwidth(SOAPY_SDR_RX, 0, min(ok) if ok else (max(bws) if bws else 1.536e6))
        except Exception:
            pass
        self.set_ppm(cfg["ppm"])
        for key, val in (("rfnotch_ctrl", "false"), ("dabnotch_ctrl", "false"), ("biasT_ctrl", "false")):
            try:
                self.dev.writeSetting(key, val)
            except Exception:
                pass
        try:
            info = {a.key: self.dev.readSetting(a.key) for a in self.dev.getSettingInfo()}
            log(f"device settings: {info}; antennas: {list(self.dev.listAntennas(self.RX, 0))} "
                f"using {self.dev.getAntenna(self.RX, 0)}; gains: {list(self.dev.listGains(self.RX, 0))}")
        except Exception as e:
            log(f"could not read settings: {e}")
        self.set_gain(cfg["agc"], cfg["gain"])
        self.stream = self.dev.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
        rc = self.dev.activateStream(self.stream)
        if rc not in (0, None):
            try:
                self.dev.closeStream(self.stream)
            except Exception:
                pass
            try:
                self.dev.close() if hasattr(self.dev, "close") else SoapySDR.Device.unmake(self.dev)
            except Exception:
                pass
            self.dev = None
            raise RuntimeError(f"SDRplay stream failed to start (code {rc}). Unplug/replug the RSP1B or quit other SDR apps, then Start again.")
        self._last_gain = None
        self.buf = np.empty(1 << 16, np.complex64)

    def set_center(self, f):
        self.dev.setFrequency(self.RX, 0, f)
        self._center = f

    def gain_reduction(self):
        """Total gain reduction in dB (IFGR + LNA), refreshed at most once a second."""
        now = time.time()
        if now - getattr(self, "_gr_t", 0) > 1.0 and self.dev is not None:
            self._gr_t = now
            try:
                ifgr = float(self.dev.getGain(self.RX, 0, "IFGR"))
                st = float(self.dev.getGain(self.RX, 0, "RFGR"))
                self._gr = ifgr + lna_reduction(getattr(self, "_center", 439e6), st)
            except Exception:
                self._gr = getattr(self, "_gr", 0.0)
        return getattr(self, "_gr", 0.0)

    def set_gain(self, agc, gain):
        """`gain` is 0..60, more = more gain. SDRplay exposes gain *reduction* (IFGR 20-59 dB)
        and an LNA state (RFGR, 0 = most gain), so map onto those explicitly."""
        g = max(0.0, min(60.0, float(gain)))
        self.dev.setGainMode(self.RX, 0, bool(agc))
        names = [n.upper() for n in self.dev.listGains(self.RX, 0)]
        if "IFGR" in names and "RFGR" in names:
            lna = int(round((60 - g) / 60 * 6))           # 0 (max) .. 6
            self.dev.setGain(self.RX, 0, "RFGR", lna)
            if not agc:
                self.dev.setGain(self.RX, 0, "IFGR", 59 - g / 60 * 39)
            try:
                cur = (bool(agc), self.dev.getGain(self.RX, 0, "RFGR"), self.dev.getGain(self.RX, 0, "IFGR"))
                if cur != getattr(self, "_last_gain", None):
                    self._last_gain = cur
                    log(f"gain: agc={cur[0]} LNA state={cur[1]} IFGR={cur[2]} dB")
            except Exception:
                pass
        elif not agc:
            self.dev.setGain(self.RX, 0, g)

    def set_ppm(self, ppm):
        try:
            self.dev.setFrequencyCorrection(self.RX, 0, float(ppm))
        except Exception:
            pass

    def read(self):
        if self.dev is None:
            return None
        sr = self.dev.readStream(self.stream, [self.buf], len(self.buf), timeoutUs=1_000_000)
        if sr.ret == -4:                                 # SOAPY_SDR_OVERFLOW: samples were lost (we fell behind)
            self.dropped = getattr(self, "dropped", 0) + 1
        return self.buf[: sr.ret].copy() if sr.ret > 0 else None

    _close_lock = threading.Lock()

    def close(self, release=True):
        """Stop the stream and (unless the app is quitting) release the device.
        Exactly once. When quitting we skip the release: if SDRplay's ReleaseDevice fails it
        throws from a C++ destructor and aborts the process, and process exit frees the
        device anyway."""
        with self._close_lock:
            dev, self.dev = getattr(self, "dev", None), None
        if dev is None:
            return
        try:
            dev.deactivateStream(self.stream)
            dev.closeStream(self.stream)
        except Exception:
            pass
        _RELEASED.append(dev)   # keep a reference so SoapySDR's __del__ never runs a release
        if not release:
            log("SDR stream closed (device freed when the app exits)")
            return
        try:
            dev.close() if hasattr(dev, "close") else self.S.Device.unmake(dev)
        except Exception:
            pass
        log("SDR released")


class IQWavWriter:
    """2-channel IQ WAV (I, Q) - opens in SDR#, SDR++, GQRX etc. Selectable depth:
    32-bit float (best quality), 16-bit PCM (half the size), or 8-bit PCM (a quarter).
    Lower depths trade dynamic range for smaller files."""

    def __init__(self, path, rate, bits=32):
        bits = int(bits)
        if bits not in (8, 16, 32):
            bits = 32
        self.f = open(path, "wb")
        self.rate = int(rate)
        self.bits = bits
        self.tag = 3 if bits == 32 else 1        # 3 = IEEE float, 1 = PCM integer
        self.ba = 2 * (bits // 8)                # block align: 2 channels x bytes/sample
        self.n = 0
        self._hdr()

    def _hdr(self):
        import struct
        data = self.n * self.ba
        self.f.seek(0)
        self.f.write(b"RIFF" + struct.pack("<I", 36 + data) + b"WAVE" + b"fmt " +
                     struct.pack("<IHHIIHH", 16, self.tag, 2, self.rate, self.rate * self.ba, self.ba, self.bits) +
                     b"data" + struct.pack("<I", data))
        self.f.seek(0, 2)

    def write(self, x):
        if self.bits == 32:
            a = np.empty(2 * len(x), np.float32)
            a[0::2], a[1::2] = x.real, x.imag
        elif self.bits == 16:
            a = np.empty(2 * len(x), np.int16)
            a[0::2] = np.clip(x.real * 32768.0, -32768, 32767).astype(np.int16)
            a[1::2] = np.clip(x.imag * 32768.0, -32768, 32767).astype(np.int16)
        else:                                    # 8-bit unsigned, centred at 127.5 (matches the reader)
            a = np.empty(2 * len(x), np.uint8)
            a[0::2] = np.clip(np.round(x.real * 128.0 + 127.5), 0, 255).astype(np.uint8)
            a[1::2] = np.clip(np.round(x.imag * 128.0 + 127.5), 0, 255).astype(np.uint8)
        self.f.write(a.tobytes())
        self.n += len(x)

    def close(self):
        self._hdr()
        self.f.close()


def read_iq_header(path):
    """(rate, channels, bits, format, data offset, frames) of a WAV file."""
    import struct
    with open(path, "rb") as f:
        if f.read(4) != b"RIFF":
            raise ValueError("not a WAV file")
        f.read(4)
        if f.read(4) != b"WAVE":
            raise ValueError("not a WAV file")
        fmt = None
        while True:
            hd = f.read(8)
            if len(hd) < 8:
                raise ValueError("no data chunk")
            cid, size = hd[:4], struct.unpack("<I", hd[4:])[0]
            if cid == b"fmt ":
                b = f.read(size)
                tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", b[:16])
                if tag == 0xFFFE and len(b) >= 26:
                    tag = struct.unpack("<H", b[24:26])[0]
                fmt = (tag, ch, rate, bits)
            elif cid == b"data":
                if not fmt:
                    raise ValueError("no fmt chunk")
                tag, ch, rate, bits = fmt
                frames = size // (ch * bits // 8) if size not in (0, 0xFFFFFFFF) else (os.path.getsize(path) - f.tell()) // (ch * bits // 8)
                return rate, ch, bits, tag, f.tell(), frames
            else:
                f.seek(size + (size & 1), 1)


def iq_center(name):
    m = re.search(r"_(\d{5,11})Hz", name)
    return float(m.group(1)) if m else None


class FileSource:
    """Plays an IQ WAV file in real time in place of the SDR (all modes work on it)."""

    def __init__(self, path, center_hz):
        self.path = Path(path)
        self.rate, self.ch, self.bits, self.tag, self.off, self.frames = read_iq_header(path)
        if self.ch != 2 or not ((self.tag == 3 and self.bits == 32) or (self.tag == 1 and self.bits in (8, 16))):
            raise ValueError("needs a 2-channel IQ WAV (16-bit, 8-bit or 32-bit float)")
        if int(self.rate) % 48000:
            raise ValueError(f"sample rate {self.rate} is not a multiple of 48 kHz")
        self.center = float(center_hz)
        self.name = f"IQ file {self.path.name}"
        self.f = open(path, "rb")
        self.f.seek(self.off)
        self.pos = 0
        self.t0 = time.time()
        self.eof = False
        self.blk = int(self.rate) // 20
        self.smeter_k = None
        try:
            meta = json.loads(self.path.with_suffix(".json").read_text())
            self.smeter_k = float(meta["dbm_offset"])
        except Exception:
            pass

    def set_center(self, f):
        pass

    def set_gain(self, agc, gain):
        pass

    def set_ppm(self, ppm):
        pass

    def gain_reduction(self):
        return 0.0

    def read(self):
        if self.eof:
            time.sleep(0.05)
            return None
        due = self.t0 + self.pos / self.rate
        dt = due - time.time()
        if dt > 0:
            time.sleep(dt)
        w = self.bits // 8
        raw = self.f.read(self.blk * 2 * w)
        if len(raw) < 2 * w:
            self.eof = True
            return None
        if self.tag == 3:
            a = np.frombuffer(raw[: len(raw) // 8 * 8], np.float32)
        elif self.bits == 16:
            a = np.frombuffer(raw[: len(raw) // 4 * 4], np.int16).astype(np.float32) / 32768
        else:
            a = (np.frombuffer(raw[: len(raw) // 2 * 2], np.uint8).astype(np.float32) - 127.5) / 128
        x = (a[0::2] + 1j * a[1::2]).astype(np.complex64)
        self.pos += len(x)
        return x

    def close(self, release=True):
        try:
            self.f.close()
        except Exception:
            pass


class DemoSource:
    """Simulated band: two DMR-like 4FSK repeaters keying up and down, plus noise."""

    def __init__(self, cfg):
        self.name = "Demo (simulated signals)"
        self.fs = cfg["rate"]
        self.rate = self.fs
        self.center = cfg["freq"] - cfg["offset"]
        self.n = 1 << 16
        self.t0 = time.time()
        self.sent = 0
        self.rng = np.random.default_rng()
        self.sigs = [  # absolute freq, amplitude, on-seconds, period
            {"f": 439_612_500.0, "a": 0.30, "on": 4.0, "per": 7.0, "ph": 0.0, "sym": 0.0},
            {"f": 439_637_500.0, "a": 0.08, "on": 2.5, "per": 5.0, "ph": 0.0, "sym": 0.0},
            {"f": 439_575_000.0, "a": 0.03, "on": 6.0, "per": 6.5, "ph": 0.0, "sym": 0.0},
            {"f": 438_812_500.0, "a": 0.20, "on": 8.0, "per": 12.0, "ph": 0.0, "sym": 0.0},
            {"f": 439_900_000.0, "a": 0.05, "on": 5.0, "per": 9.0, "ph": 0.0, "sym": 0.0},
        ]
        # each simulated transmitter has its own key-up signature (PA ramp, ALC overshoot, PLL swing,
        # crystal offset) so RF fingerprinting can be tried in Demo mode; 439.6125 alternates two radios
        def radio(rise, ovs, pll, tau, ring, ph, cfo):
            return {"rise": rise, "ovs": ovs, "pll": pll, "tau": tau, "ring": ring, "ph0": ph, "cfo": cfo}
        self.sigs[0]["radios"] = [radio(1.4, 0.09, 1650, 2.9, 130, 5.5, 15.0), radio(2.1, 0.03, 1100, 4.6, 70, 1.6, -235.0)]
        self.sigs[1]["radios"] = [radio(1.6, 0.11, 2300, 3.4, 145, 2.9, 265.0)]
        self.sigs[2]["radios"] = [radio(0.9, 0.05, 900, 2.0, 200, 4.4, -130.0)]
        self.sigs[3]["radios"] = [radio(3.5, 0.00, 2900, 6.0, 60, 0.3, 410.0)]
        self.sigs[4]["radios"] = [radio(1.2, 0.07, 1900, 3.9, 110, 3.3, -60.0)]
        # a POCSAG pager transmitter (DAPNET-style, 439.9875 MHz): a transmission every 20 s,
        # cycling 1200 / 512 / 2400 baud so the automatic baud detection can be seen working
        self.pager = {"f": 439_987_500.0, "a": 0.12, "per": 20.0, "ph": 0.0, "cache": {}}
        # an MPT1327 trunked system: control channel 64 = 439.7000 MHz (channel 0 = 438.9 MHz, 12.5 kHz steps),
        # a speech call every 20 s on traffic channel 67 = 439.7375 MHz
        self.mpt = {"cc": 439_700_000.0, "tc": 439_737_500.0, "a": 0.10, "ph": [0.0, 0.0], "aph": [0.0, 0.0]}
        self.mpt["cc_bits"], self.mpt["tc_bits"] = self._mpt_build()
        self.gain = 1.0

    def _pager_tx(self, k):
        c = self.pager["cache"]
        if k not in c:
            hm = time.strftime("%H:%M", time.localtime(self.t0 + k * self.pager["per"]))
            sets = [
                [(1234567, 3, f"AuRX demo {hm}: Net tonight 20:00 on GB3XX, all welcome", "alpha"),
                 (2504, 0, "01632-960123", "numeric")],
                [(200, 3, f"WX GM0OTB {hm}: 9C, wind SW 12 kt, 1012 hPa, dry", "alpha"),
                 (16, 1, "", "tone")],
                [(1234567, 3, "Pager test: the quick brown fox jumps over the lazy dog 0123456789", "alpha"),
                 (777, 0, "999 (U)", "numeric")],
            ]
            baud = (1200, 512, 2400)[k % 3]
            c.clear()
            c[k] = (np.array(pocsag.encode(sets[k % len(sets)]), np.int8), baud)
        return c[k]

    def _pager(self, t, off, fs):
        p = self.pager
        kk = np.floor(t / p["per"])
        tx = t - kk * p["per"] - 2.0                     # each period: 2 s quiet, then the transmission
        if tx[-1] < 0 and tx[0] < 0 and kk[0] == kk[-1]:
            return None
        f = np.zeros(len(t))
        on = np.zeros(len(t), bool)
        for k in np.unique(kk):
            bits, baud = self._pager_tx(int(k))
            sel = (kk == k) & (tx >= 0) & (tx < len(bits) / baud)
            if sel.any():
                bi = (tx[sel] * baud).astype(int)
                f[sel] = np.where(bits[bi] == 1, -4500.0, 4500.0)
                on |= sel
        if not on.any():
            return None
        f = np.convolve(f, np.ones(64) / 64, mode="same")    # soften the shifts a little
        ph = p["ph"] + 2 * np.pi * np.cumsum(off + 120.0 + f) / fs
        p["ph"] = ph[-1] % (2 * np.pi)
        return (p["a"] * on * np.exp(1j * ph)).astype(np.complex64)

    @staticmethod
    def _jit(k, i, salt):
        """Repeatable pseudo-random -1..1 per key-up (small over-to-over variation of a radio)."""
        v = math.sin(k * 12.9898 + i * 78.233 + salt * 37.719) * 43758.5453
        return 2 * (v - math.floor(v)) - 1

    def set_center(self, f):
        time.sleep(float(os.environ.get("DMR_DEMO_TUNE_DELAY", "0")))
        self.center = f

    def set_gain(self, agc, gain):
        self.gain = 1.0 if agc else 10 ** ((gain - 30) / 20)

    def set_ppm(self, ppm):
        pass

    def gain_reduction(self):
        return 0.0

    smeter_k = -58.0   # demo: maps the simulated noise floor to about -128 dBm

    def read(self):
        # pace to real time
        due = self.t0 + self.sent / self.fs
        dt = due - time.time()
        if dt > 0:
            time.sleep(dt)
        n, fs = self.n, self.fs
        t = (self.sent + np.arange(n)) / fs
        x = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)).astype(np.complex64) * 0.002
        sps_ = int(fs / 4800)
        nsym = n // sps_ + 2
        for i, s in enumerate(self.sigs):
            off = s["f"] - self.center
            if abs(off) > fs / 2:
                continue
            tp0, tp1 = t[0] % s["per"], t[-1] % s["per"]
            if tp0 > s["on"] + 0.002 and tp1 >= tp0:          # whole block is in the off part
                continue
            kk = np.floor(t / s["per"])
            tp = t - kk * s["per"]                            # time since this over's key-up
            k = int(kk[-1])                                  # the over that is on (or keying up) in this block
            r = s["radios"][k % len(s["radios"])]
            j = lambda salt, sd: 1 + sd * self._jit(k, i, salt)
            R = r["rise"] * 1e-3 * j(1, 0.04)
            ramp = np.where(tp < R, 0.5 - 0.5 * np.cos(np.pi * np.minimum(tp, R) / R), 1.0)
            ramp *= np.clip(1 - (tp - s["on"]) / 0.0015, 0, 1)    # key-down ramp
            env = ramp * (1 + r["ovs"] * j(2, 0.06) * np.exp(-tp / 0.004) * np.sin(2 * np.pi * 120 * tp))
            df = r["pll"] * j(3, 0.06) * np.exp(-tp / (r["tau"] * 1e-3)) * np.cos(2 * np.pi * r["ring"] * tp + r["ph0"])
            syms = self.rng.choice([-3.0, -1.0, 1.0, 3.0], nsym)
            dev = np.repeat(syms * 648.0, sps_)[:n]
            dev = np.convolve(dev, np.ones(40) / 40, mode="same") * (tp > R + 0.002)  # soften symbol edges
            ph = s["ph"] + 2 * np.pi * np.cumsum(off + r["cfo"] + 6 * self._jit(k, i, 4) + df + dev) / fs
            s["ph"] = ph[-1] % (2 * np.pi)
            x += (s["a"] * env * np.exp(1j * ph)).astype(np.complex64)
        poff = self.pager["f"] - self.center
        if abs(poff) < fs / 2 - 10_000:
            y = self._pager(t, poff, fs)
            if y is not None:
                x += y
        x += self._mpt(t, fs)
        self.sent += n
        return x * self.gain

    def _mpt_build(self):
        M = mptlib
        cws = []
        for k in range(188):                                    # 188 slots of 128 bits = 20.05 s
            if k in (20, 21):
                cws.append(M.gtc(32, 1001, 2042, 67))           # 032/2042 calls group 032/1001 on channel 67
            elif k % 30 == 5:
                bc = (1 << 47) | (0 << 42) | (1234 << 27) | (1 << 26) | (3 << 21) | (4 << 18) | (64 << 8)
                cws.append(M.make_cw(bc))                       # BCAST: announce control channel 64 (this one)
            elif k == 120:
                info = (1 << 47) | (32 << 40) | (1005 << 27) | (1 << 26) | (2 << 21) | (6 << 18) | (2042 << 5) | 7
                cws.append(M.make_cw(info))                     # AHYQ: status 7 to 032/1005
            else:
                cws.append(M.aloha(1234, chan4=0, n=1))
        cc = np.array(M.stream(cws)[16:], np.int8)
        tcb = np.zeros(int(20.05 * 1200), np.int8) - 1          # -1 = no signalling (voice)
        for t0, oper in ((2.45, 2), (5.0, 2), (8.0, 3)):        # periodic MAINT, then disconnect
            b = M.stream([M.maint(32, 2042, 67, oper)] * 2, "SYNT")
            i = int(t0 * 1200)
            tcb[i:i + len(b)] = b
        return cc, tcb

    def _mpt(self, t, fs):
        m = self.mpt
        out = np.zeros(len(t), np.complex64)
        cyc = len(m["cc_bits"]) / 1200.0
        tc = t % cyc
        for j, (f, bits) in enumerate(((m["cc"], m["cc_bits"]), (m["tc"], m["tc_bits"]))):
            off = f - self.center
            if abs(off) > fs / 2 - 10_000:
                continue
            bi = np.minimum((tc * 1200).astype(int), len(bits) - 1)
            b = bits[bi]
            if j == 0:
                env = np.ones(len(t))
                tone = np.where(b == 1, 1200.0, 1800.0)
                dev = 1500.0
            else:
                env = ((tc > 2.4) & (tc < 8.25)).astype(float)    # the call: carrier up 2.4-8.25 s in each cycle
                if not env.any():
                    continue
                voice = 650.0 + 250.0 * np.sin(2 * np.pi * 2.3 * tc) + 120.0 * np.sin(2 * np.pi * 5.1 * tc)
                tone = np.where(b == 1, 1200.0, np.where(b == 0, 1800.0, voice))
                dev = np.where(b >= 0, 1500.0, 2200.0 * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 3.0 * tc))))
            aph = m["aph"][j] + 2 * np.pi * np.cumsum(tone) / fs
            m["aph"][j] = aph[-1] % (2 * np.pi)
            ph = m["ph"][j] + 2 * np.pi * np.cumsum(off + dev * np.sin(aph)) / fs
            m["ph"][j] = ph[-1] % (2 * np.pi)
            out += (m["a"] * env * np.exp(1j * ph)).astype(np.complex64)
        return out

    def close(self):
        pass


# ------------------------------------------------------------------ decoder process
class _FMAudio:
    """FM discriminator audio -> listenable speech: 300 Hz-3 kHz band-pass with NFM
    de-emphasis (what DSD-FME's analogue monitor does on the Mac)."""

    def __init__(self, fs=AUDIO_RATE):
        n = np.arange(-128, 129)
        lp = np.sinc(2 * 3000 / fs * n) * 2 * 3000 / fs
        hp = -np.sinc(2 * 300 / fs * n) * 2 * 300 / fs
        hp[128] += 1.0
        h = np.convolve(lp, hp)[128:-128] * np.kaiser(257, 7.0)
        self.taps = h.astype(np.float32)
        self.hist = np.zeros(len(h) - 1, np.float32)
        self.a = float(np.exp(-1.0 / (fs * 530e-6)))       # de-emphasis, 300 Hz corner
        self.y = 0.0
        self.rem = b""

    def __call__(self, data):
        data = self.rem + data
        k = len(data) // 2 * 2
        self.rem = data[k:]
        x = np.frombuffer(data[:k], np.int16).astype(np.float32)
        if not len(x):
            return b""
        full = np.concatenate((self.hist, x))
        self.hist = full[-(len(self.taps) - 1):]
        y = np.convolve(full, self.taps, "valid")
        out = np.empty_like(y)
        a, s = self.a, self.y
        for i in range(0, len(y), 4096):                    # 1-pole low-pass, vectorised per block
            blk = y[i:i + 4096]
            from itertools import accumulate
            acc = list(accumulate(blk, lambda p, v: a * p + (1 - a) * v, initial=s))[1:]
            out[i:i + len(blk)] = acc
            s = acc[-1]
        self.y = s
        return np.clip(out * 4.0, -32767, 32767).astype(np.int16).tobytes()


class Decoder:
    def __init__(self, app):
        self.app = app
        self.proc = None
        self.pulse_proc = None      # PulseAudio we started (stopped again on quit)
        self._muted = None
        self.started_ts = 0
        self.started_mode = "dmr"
        self.env = None

    def start(self, cfg):
        if cfg.get("dsd_mode") in SILENT_MODES:
            self.started_mode = cfg.get("dsd_mode")
            return
        if cfg.get("dsd_mode") == "freedv":
            return self._start_freedv(cfg)
        if cfg.get("dsd_mode") in PLAYER_MODES or cfg.get("dsd_mode") == "fm":
            # Windows: FM is filtered and played here; DSD-FME's analogue monitor stays silent there
            return self._start_player(cfg)
        path = find_dsd(cfg.get("dsd_path", ""))
        if not path:
            self.app.post_log("DSD-FME not found. Set its path in Settings, or run `dsd-fme -i tcp` yourself.", "warn")
            return
        ts = int((cfg.get("chan") or {}).get("ts") or 0)
        mode = cfg.get("dsd_mode", "dmr") if cfg.get("dsd_mode") in MODE_ARGS else "dmr"
        sub = self.app.auto_sub if mode == "auto" and self.app.auto_sub in MODE_ARGS else None
        self.started_sub = sub
        args = [path, "-i", "tcp"] + MODE_ARGS[sub or mode] + \
               (["-V", str(ts)] if ts in (1, 2) and (sub or mode) in ("dmr", "auto") else []) + \
               (cfg.get("dsd_args", "").split() if cfg.get("dsd_args") else [])
        self.started_ts = ts
        self.started_mode = mode
        env = tool_env(cfg)
        self.env = env
        smooth = IS_WIN or cfg.get("dsd_smooth", True)
        if not IS_WIN:
            self._ensure_pulse(env)
        self.apply_output(cfg.get("audio_out", ""))
        if smooth and "-o" not in args:
            # DSD-FME sends its decoded voice to AuRX over UDP; AuRX plays it through a jitter buffer
            # (steady 20 ms blocks, ~0.2 s held at the start of each call), so bursty DMR voice no
            # longer runs the audio device dry between bursts. The talkgroup mute works the same way.
            args += ["-o", f"udp:127.0.0.1:{DSD_UDP_PORT}"]
            self._start_udp_player(env)
        try:
            self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=env, bufsize=0, **NOWIN)
        except Exception as e:
            self.app.post_log(f"Could not start DSD-FME: {e}", "warn")
            return
        self.app.post_log("Started: " + " ".join(args), "info")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def find_freedv(self):
        env_path = tool_env()["PATH"]
        if IS_WIN:
            env_path = os.pathsep.join([str(HERE / "bin"), str(DATA_DIR / "bin"), env_path])
        return shutil.which("freedv_rx", path=env_path)

    def _start_freedv(self, cfg):
        """FreeDV: USB audio (48 kHz) -> 8 kHz -> codec2's freedv_rx -> speech (8 kHz) -> paplay."""
        env = tool_env()
        self.env = env
        self.started_mode = "freedv"
        self.started_ts = 0
        fdv = self.find_freedv()
        if not fdv:
            self.app.post_log("FreeDV decoder (freedv_rx) is not installed – press “Install FreeDV decoder” in the FreeDV window", "warn")
            self.app.emit("freedv", {"installed": False})
            return
        self._ensure_pulse(env)
        self.apply_output(cfg.get("audio_out", ""))
        player = player_cmd(env)
        if not player:
            self.app.post_log("paplay not found (part of Homebrew pulseaudio) - no FreeDV audio", "warn")
            return
        mode = cfg.get("freedv_mode", "700E")
        if mode not in ("700E", "700D", "700C", "1600"):
            mode = "700E"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.fdv_txt = DATA_DIR / "freedv_text.txt"
        self.fdv_txt.write_bytes(b"")
        try:
            self.fproc = subprocess.Popen([fdv, mode, "-", "-", "-v", "--txtrx", str(self.fdv_txt)], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, bufsize=0, **NOWIN)
            args = player + ["--raw", "--format=s16le", "--rate=8000", "--channels=1",
                    "--client-name=AuRX", "--stream-name=FreeDV", "--latency-msec=200"]
            if getattr(self, "out_sink", None):
                args.append(f"--device={self.out_sink}")
            self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, **NOWIN)
            threading.Thread(target=self._fdv_out, args=(self.fproc, self.proc), daemon=True).start()
        except Exception as e:
            self.app.post_log(f"Could not start FreeDV: {e}", "warn")
            return
        self.app.post_log(f"FreeDV {mode} → {cfg.get('audio_out') or 'default output'}", "info")
        self.app.emit("freedv", {"installed": True, "mode": mode, "sync": False})
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._fdv_pump, args=(self.fproc,), daemon=True).start()
        threading.Thread(target=self._fdv_stats, args=(self.fproc,), daemon=True).start()

    def _fdv_out(self, fp, pp):
        """freedv_rx speech -> volume -> player."""
        try:
            while True:
                d = fp.stdout.read(640)
                if not d:
                    break
                pp.stdin.write(self.vol(d))
                pp.stdin.flush()
        except (OSError, ValueError):
            pass

    def _fdv_pump(self, fp):
        taps = np.sinc(np.arange(-48, 49) * 3400 / 24000) * np.kaiser(97, 6.0)
        taps = (taps / taps.sum()).astype(np.float32)
        hist = np.zeros(len(taps) - 1, np.float32)
        phase = 0
        try:
            sock = socket.create_connection(("127.0.0.1", DSD_PORT), timeout=5)
        except OSError as e:
            self.app.post_log(f"FreeDV could not connect: {e}", "warn")
            return
        sock.settimeout(1.0)
        rem = b""
        try:
            while fp.poll() is None and getattr(self, "fproc", None) is fp:
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    break
                data = rem + data
                rem = data[len(data) // 2 * 2:]
                x = np.frombuffer(data[:len(data) // 2 * 2], np.int16).astype(np.float32)
                full = np.concatenate((hist, x))
                hist = full[-(len(taps) - 1):]
                y = np.convolve(full, taps, "valid")[phase::6]           # 48 kHz -> 8 kHz
                phase = (phase - len(x)) % 6
                fp.stdin.write(np.clip(y, -32767, 32767).astype(np.int16).tobytes())
        except (OSError, ValueError):
            pass
        finally:
            sock.close()
            try:
                fp.stdin.close()
            except Exception:
                pass

    def _fdv_stats(self, fp):
        """freedv_rx -v prints a line per frame: 'frame: n  sync: s  nin: ... snr: x dB ...'."""
        last, last_sync, txt_pos = 0.0, None, 0
        rx = re.compile(rb"sync:\s*(\d+).*?snr:\s*(-?[\d.]+)")
        for line in iter(fp.stderr.readline, b""):
            m = rx.search(line)
            now = time.time()
            if not m:
                continue
            sync, snr = m.group(1) != b"0", float(m.group(2))
            if sync != last_sync or now - last > 0.5:
                last, last_sync = now, sync
                text = ""
                try:
                    data = self.fdv_txt.read_bytes()
                    if len(data) > txt_pos:
                        text = data[txt_pos:].decode("utf-8", "replace")
                        txt_pos = len(data)
                except Exception:
                    pass
                self.app.emit("freedv", {"installed": True, "sync": sync, "snr": round(snr, 1), "text": text})

    def _start_player(self, cfg):
        """AM / SSB / CW audio is already demodulated: play it with paplay instead of DSD-FME."""
        env = tool_env()
        self.env = env
        self.started_mode = cfg.get("dsd_mode")
        self.started_ts = 0
        self._ensure_pulse(env)
        self.apply_output(cfg.get("audio_out", ""))
        player = player_cmd(env)
        if not player:
            self.app.post_log("paplay not found (part of Homebrew pulseaudio) - no audio for AM/SSB/CW", "warn")
            return
        args = player + ["--raw", "--format=s16le", f"--rate={AUDIO_RATE}", "--channels=1",
                "--client-name=AuRX", "--stream-name=" + MODE_NAMES[self.started_mode], "--latency-msec=150"]
        if getattr(self, "out_sink", None):
            args.append(f"--device={self.out_sink}")
        try:
            self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=env, bufsize=0, **NOWIN)
        except Exception as e:
            self.app.post_log(f"Could not start audio player: {e}", "warn")
            return
        self.app.post_log(f"{MODE_NAMES[self.started_mode]} audio → {cfg.get('audio_out') or 'default output'}", "info")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        """Feed the demodulated audio (same TCP stream DSD-FME would read) into paplay."""
        try:
            sock = socket.create_connection(("127.0.0.1", DSD_PORT), timeout=5)
        except OSError as e:
            self.app.post_log(f"Audio player could not connect: {e}", "warn")
            return
        sock.settimeout(1.0)
        filt = _FMAudio() if self.started_mode == "fm" else None
        try:
            while proc.poll() is None and self.proc is proc:
                try:
                    data = sock.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    break
                proc.stdin.write(self.vol(filt(data) if filt else data))
        except (OSError, ValueError):
            pass
        finally:
            sock.close()
            try:
                proc.stdin.close()
            except Exception:
                pass

    def _ensure_pulse(self, env):
        """DSD-FME plays decoded audio through PulseAudio; make sure the daemon is up.
        Returns True when a PulseAudio server is available."""
        pa = shutil.which("pulseaudio", path=env["PATH"])
        if not pa:
            if not IS_WIN:        # on Windows DSD-FME falls back to /dev/dsp; the player needs no PulseAudio
                self.app.post_log("PulseAudio not found (brew install pulseaudio) - DSD-FME may not start", "warn")
            return False
        pactl0 = shutil.which("pactl", path=env["PATH"])
        if subprocess.run([pa, "--check"], env=env, capture_output=True, **NOWIN).returncode == 0:
            for _ in range(40):
                if not pactl0 or subprocess.run([pactl0, "info"], env=env, capture_output=True, **NOWIN).returncode == 0:
                    self._ensure_stream_restore(); return True
                time.sleep(0.25)
            self._ensure_stream_restore(); return True
        # Not "-D": daemon mode forks, and CoreAudio doesn't survive a fork on macOS.
        plog = (DATA_DIR / "pulseaudio.log") if IS_WIN else (Path.home() / "Library" / "Logs" / "DMR-pulseaudio.log")
        plog.parent.mkdir(parents=True, exist_ok=True)
        with open(plog, "w") as fh:
            self.pulse_proc = subprocess.Popen([pa, "--daemonize=no", "--exit-idle-time=-1", "--log-target=stderr"],
                                               env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=fh,
                                               start_new_session=not IS_WIN, **NOWIN)
        # "--check" passes as soon as the PID file exists, but the server needs a moment more
        # (it opens every CoreAudio device) before it accepts clients; wait for a real connection.
        pactl = shutil.which("pactl", path=env["PATH"])
        ok = False
        for _ in range(60):
            time.sleep(0.25)
            if pactl:
                if subprocess.run([pactl, "info"], env=env, capture_output=True, **NOWIN).returncode == 0:
                    ok = True
                    break
            elif subprocess.run([pa, "--check"], env=env, capture_output=True, **NOWIN).returncode == 0:
                time.sleep(2)
                ok = True
                break
        tail = ""
        if not ok:
            try:
                tail = plog.read_text()[-400:]
            except Exception:
                pass
        msg = "PulseAudio started" if ok else f"PulseAudio failed to start: {tail.strip()}"
        log(msg)
        self.app.post_log(msg, "info" if ok else "warn")
        if ok:
            self._ensure_stream_restore()
        return ok

    def _ensure_stream_restore(self):
        """Make sure PulseAudio's module-stream-restore is loaded (an earlier build wrongly unloaded
        it, which sent decoded audio to the wrong default sink). Self-heals the persistent daemon."""
        try:
            r = self._pactl("list", "short", "modules")
            if r is not None and r.returncode == 0 and "module-stream-restore" not in r.stdout:
                self._pactl("load-module", "module-stream-restore")
        except Exception:
            pass

    # ---- audio output device (PulseAudio sink)
    def _pactl(self, *args):
        env = self.env or tool_env()
        pactl = shutil.which("pactl", path=env["PATH"])
        if not pactl:
            return None
        try:
            return subprocess.run([pactl, *args], env=env, capture_output=True, text=True, timeout=5, **NOWIN)
        except Exception:
            return None

    def sinks(self):
        """[{name, description}] for every PulseAudio output (Windows: every sound output device)."""
        if IS_WIN:
            try:
                r = subprocess.run(player_cmd(tool_env()) + ["--list"], capture_output=True, text=True, timeout=15, **NOWIN)
                return [{"name": d["name"], "description": d["description"]} for d in json.loads(r.stdout or "[]")]
            except Exception as e:
                log(f"could not list audio outputs: {e}")
                return []
        r = self._pactl("list", "sinks")
        out, cur = [], None
        if r is None or r.returncode != 0:
            return out
        for line in r.stdout.splitlines():
            t = line.strip()
            if t.startswith("Sink #"):
                cur = {"name": "", "description": ""}
                out.append(cur)
            elif cur is not None and t.startswith("Name:") and not cur["name"]:
                cur["name"] = t.split(":", 1)[1].strip()
            elif cur is not None and t.startswith("Description:") and not cur["description"]:
                cur["description"] = t.split(":", 1)[1].strip()
        return out

    def apply_output(self, wanted):
        """Make the sink whose description/name matches `wanted` the default, and move playing streams to it."""
        if not wanted:
            return
        sinks = self.sinks()
        if not sinks:
            return
        w = wanted.lower()
        match = next((x for x in sinks if x["description"].lower() == w), None) or \
                next((x for x in sinks if w in x["description"].lower() or w in x["name"].lower()), None)
        if not match:
            self.app.post_log(f"Audio output '{wanted}' not found. Available: " + ", ".join(x["description"] for x in sinks), "warn")
            return
        self.out_sink = match["name"]
        self._pactl("set-default-sink", match["name"])
        r = self._pactl("list", "short", "sink-inputs")
        if r is not None and r.returncode == 0:
            for line in r.stdout.splitlines():
                idx = line.split("\t", 1)[0].strip()
                if idx.isdigit():
                    self._pactl("move-sink-input", idx, match["name"])
        self.app.post_log(f"Decoded audio → {match['description']}", "info")
        return match

    def test_tone(self, wanted):
        """Play three short beeps on the chosen output through PulseAudio (same path as DSD-FME)."""
        env = self.env or tool_env()
        self.env = env
        if not IS_WIN:
            self._ensure_pulse(env)
        match = self.apply_output(wanted)
        if not match:
            return {"ok": False, "error": f"output '{wanted}' not found", "sinks": [x["description"] for x in self.sinks()]}
        player = player_cmd(env)
        if not player:
            return {"ok": False, "error": "paplay not found (part of Homebrew pulseaudio)"}
        sr = 48000
        t = np.arange(int(sr * 0.18)) / sr
        pip = (0.35 * np.sin(2 * np.pi * 880 * t) * np.hanning(len(t))).astype(np.float32)
        gap = np.zeros(int(sr * 0.12), np.float32)
        tone = np.concatenate([pip, gap, pip, gap, pip])
        path = DATA_DIR / "test_tone.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes((tone * 32767).astype(np.int16).tobytes())
        try:
            r = subprocess.run(player + [f"--device={match['name']}", str(path)], env=env,
                               capture_output=True, text=True, timeout=10, **NOWIN)
            ok = r.returncode == 0
            res = {"ok": ok, "device": match["description"], "sink": match["name"],
                   "error": (r.stderr or r.stdout).strip()[-300:] if not ok else ""}
        except Exception as e:
            res = {"ok": False, "device": match["description"], "error": str(e)}
        log(f"test tone: {res}")
        self.app.post_log(("Test sound played on " + match["description"]) if res["ok"] else f"Test sound failed: {res['error']}",
                          "info" if res["ok"] else "warn")
        return res

    def _dsd_inputs(self):
        """PulseAudio sink-input indexes that belong to the running DSD-FME process."""
        p = self.proc
        if p is None or p.poll() is not None:
            return []
        r = self._pactl("list", "sink-inputs")
        if r is None or r.returncode != 0:
            return []
        out, cur = [], None
        pid = str(p.pid)
        for line in r.stdout.splitlines():
            t = line.strip()
            if t.startswith("Sink Input #"):
                cur = t.split("#", 1)[1].strip()
            elif cur and t.startswith("application.process.id") and pid in t:
                out.append(cur)
        return out

    def vol(self, data):
        """Apply the listening volume (and mute) to 16-bit audio."""
        c = self.app.cfg
        v = 0.0 if c.get("mute") else float(c.get("volume", 1.0))
        if abs(v - 1.0) < 1e-3 or not data:
            return data
        if v <= 0.0:
            return bytes(len(data))
        n = len(data) // 2 * 2
        a = np.frombuffer(data[:n], np.int16).astype(np.float32) * v
        return np.clip(a, -32767, 32767).astype(np.int16).tobytes() + data[n:]

    def set_muted(self, muted):
        if getattr(self, "_muted", None) == muted:
            return
        self._muted = muted
        def work():
            for idx in self._dsd_inputs():
                self._pactl("set-sink-input-mute", idx, "1" if muted else "0")
        threading.Thread(target=work, daemon=True).start()

    def stop_pulse(self):
        p, self.pulse_proc = self.pulse_proc, None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(2)
            except subprocess.TimeoutExpired:
                p.kill()

    def kill_all(self):
        """Last-resort cleanup at exit: never leave our child processes running."""
        for p in (self.proc, self.pulse_proc, getattr(self, "fproc", None), getattr(self, "uproc", None)):
            try:
                if p and p.poll() is None:
                    p.kill()
            except Exception:
                pass

    def _reader(self, proc):
        buf = b""
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            *lines, buf = re.split(rb"[\r\n]", buf)
            for ln in lines:
                text = ANSI.sub("", ln.decode("utf-8", "replace")).rstrip()
                if text.strip():
                    self.app.on_decoder_line(text)
        code = proc.wait()
        if self.proc is proc:
            who = "Audio player" if self.started_mode in PLAYER_MODES else "DSD-FME"
            self.app.post_log(f"{who} exited (code {code})", "warn")
            log(f"{who} exited (code {code})")
            self.proc = None
            self.app.push_status()

    # ---- Windows: DSD-FME "UDP blaster" audio -> winplay
    def _start_udp_player(self, env):
        self._stop_udp()
        self.udp_ch = 1
        try:
            us = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            us.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            us.bind(("127.0.0.1", DSD_UDP_PORT))
            us.settimeout(1.0)
        except OSError as e:
            self.app.post_log(f"Could not open the DSD-FME audio port {DSD_UDP_PORT}: {e}", "warn")
            return
        self.usock = us
        threading.Thread(target=self._udp_pump, args=(us, env), daemon=True).start()

    PREBUF = 0.20          # seconds held at the start of a call
    HANGOVER = 1.0         # seconds of silence fed after the voice stops before the call is over

    def _udp_pump(self, us, env):
        """DSD-FME's voice arrives over UDP in bursts: queue it for the playout thread."""
        jb = {"buf": bytearray(), "ch": None, "lock": threading.Lock(), "under": 0}
        self.jb = jb
        threading.Thread(target=self._playout, args=(us, env, jb), daemon=True).start()
        while getattr(self, "usock", None) is us:
            try:
                data = us.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                continue
            # DSD-FME sends TDMA (DMR) voice as 8 kHz stereo - slot 1 left, slot 2 right - and
            # FDMA modes as mono; one voice frame is 160 samples (320 bytes mono, 640 stereo)
            mode = getattr(self, "started_mode", "")
            if mode == "dmr":
                want = 2
            elif mode == "auto":
                want = 1 if getattr(self, "started_sub", None) else (2 if len(data) % 640 == 0 else 1)
            else:
                want = 1
            try:                                        # which slot(s) carry real audio (before any muting)
                pcm = np.frombuffer(data[:len(data) // (2 * want) * 2 * want], np.int16).astype(np.float32).reshape(-1, want)
                rms = np.sqrt(np.mean(pcm ** 2, axis=0)) if len(pcm) else ()
                now_a = time.time()
                for k, r in enumerate(rms):
                    if r > 150:
                        self.app.slot_audio[("1", "2")[k] if want == 2 else "-"] = now_a
            except Exception:
                pass
            c = self.app.cfg
            if getattr(self, "_muted", False) or (c.get("squelch_on", True) and not getattr(self.app, "sql_open", True)):
                data = bytes(len(data))                 # talkgroup filter, or squelch closed (weak signal)
            with jb["lock"]:
                if jb["ch"] != want:
                    jb["buf"].clear()
                    jb["ch"] = want
                jb["buf"] += data
                most = 16000 * want * 2                 # more than 2 s queued: drop the oldest, keep 0.5 s
                if len(jb["buf"]) > most:
                    del jb["buf"][:len(jb["buf"]) - most // 4]

    def _playout(self, us, env, jb):
        """Feed the player a steady 20 ms at a time: hold PREBUF at the start of a call, fill short
        gaps with silence (so the audio device never underruns mid-call), stop after HANGOVER."""
        up, ch, playing, empty_since = None, None, False, None
        next_t = time.monotonic()
        try:
            while getattr(self, "usock", None) is us:
                c = jb["ch"]
                if c is None:
                    time.sleep(0.02)
                    next_t = time.monotonic()
                    continue
                frame = 320 * c                         # 20 ms of 8 kHz 16-bit audio
                now = time.monotonic()
                if next_t > now:
                    time.sleep(next_t - now)
                    now = time.monotonic()
                next_t += 0.02
                if next_t < now - 0.2:                  # we fell behind (busy computer): resync
                    next_t = now
                chunk = None
                with jb["lock"]:
                    have = len(jb["buf"])
                    if not playing and have >= self.PREBUF * 16000 * c:
                        playing, empty_since = True, None
                    if playing:
                        if have >= frame:
                            chunk = bytes(jb["buf"][:frame])
                            del jb["buf"][:frame]
                            empty_since = None
                        else:
                            chunk = bytes(jb["buf"]) + bytes(frame - have)
                            jb["buf"].clear()
                            if empty_since is None:
                                empty_since = now
                                jb["under"] += 1
                            elif now - empty_since > self.HANGOVER:
                                playing = False         # call over: the next one buffers again
                if chunk is None:
                    continue
                if up is None or up.poll() is not None or ch != c:
                    if up is not None:
                        try:
                            up.stdin.close()
                        except Exception:
                            pass
                    ch = c
                    cmd = player_cmd(env)
                    if not cmd:
                        self.app.post_log("No audio player (paplay) found for the decoded voice", "warn")
                        return
                    args = cmd + ["--raw", "--format=s16le", "--rate=8000", f"--channels={ch}", "--latency-msec=200",
                                  "--client-name=AuRX", "--stream-name=" + MODE_NAMES.get(self.started_mode, "Voice")]
                    if getattr(self, "out_sink", None):
                        args.append(f"--device={self.out_sink}")
                    up = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, env=env, **NOWIN)
                    self.uproc = up
                try:
                    up.stdin.write(self.vol(chunk))
                    up.stdin.flush()
                except (OSError, ValueError):
                    up = None
        finally:
            if up is not None:
                try:
                    up.stdin.close()
                except Exception:
                    pass

    def _stop_udp(self):
        us, self.usock = getattr(self, "usock", None), None
        if us is not None:
            try:
                us.close()
            except Exception:
                pass
        up, self.uproc = getattr(self, "uproc", None), None
        if up is not None and up.poll() is None:
            try:
                up.kill()
            except Exception:
                pass

    def stop(self):
        self._stop_udp()
        fp, self.fproc = getattr(self, "fproc", None), None
        if fp and fp.poll() is None:
            fp.terminate()
        p, self.proc = self.proc, None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(2)
            except subprocess.TimeoutExpired:
                p.kill()

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None




# ------------------------------------------------------------------ DMR ID -> callsign lookup
RADIOID_API = os.environ.get("DMR_RADIOID_API", "https://database.radioid.net/api/dmr/user/?id={}")
RADIOID_CSV = os.environ.get("DMR_RADIOID_CSV", "https://database.radioid.net/static/user.csv")
DATA_DIR = Path(os.environ.get("DMR_DATA_DIR") or (
    Path(os.environ.get("APPDATA", Path.home())) / "AuRX" if IS_WIN
    else Path.home() / "Library" / "Application Support" / "DMR Receiver"))


class IdLookup:
    """Resolves DMR radio IDs to callsign/name/location via RadioID.net.
    Results are cached on disk; an optional full database download allows offline lookups."""

    def __init__(self, app):
        self.app = app
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.cache_path = DATA_DIR / "radioid_cache.json"
        self.csv_path = DATA_DIR / "user.csv"
        self.cache = {}
        try:
            self.cache = json.loads(self.cache_path.read_text())
        except Exception:
            pass
        self.db = None                      # rid -> info, from user.csv
        self.db_call = None                 # callsign -> info, from user.csv
        self.q = queue.Queue()
        self.pending = set()
        self.lock = threading.Lock()
        self.api_ok = True
        self.last_err = 0.0
        self.dirty = False
        self.db_state = "none"
        if self.csv_path.exists():
            threading.Thread(target=self._load_csv, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()
        threading.Thread(target=self._saver, daemon=True).start()

    # -- public
    def get(self, rid):
        """Cached info dict, or None (and queue a lookup)."""
        rid = str(int(rid))
        info = self.cache.get(rid)
        if info is not None and not info.get("none"):
            return info
        if self.db is not None and rid in self.db:      # offline database beats a cached "unknown"
            info = self.db[rid]
            self.cache[rid] = info
            self.dirty = True
            return info
        if info is not None and time.time() - info.get("ts", 0) < 86400:
            return None                                  # known-unknown; retry once a day
        if self.app.cfg.get("id_lookup", True):
            with self.lock:
                if rid not in self.pending:
                    self.pending.add(rid)
                    self.q.put(rid)
        return None

    def is_unknown(self, rid):
        key = rid if str(rid).startswith("call:") else str(int(rid))
        i = self.cache.get(key)
        return bool(i and i.get("none"))

    def get_call(self, call):
        """Look up a callsign (D-STAR / Fusion stations have no DMR ID)."""
        call = (call or "").upper().strip()
        if not call:
            return None
        key = "call:" + call
        info = self.cache.get(key)
        if info is not None and not info.get("none"):
            return info
        if self.db_call is not None and call in self.db_call:
            info = self.db_call[call]
            self.cache[key] = info
            self.dirty = True
            return info
        if info is not None and time.time() - info.get("ts", 0) < 86400:
            return None
        if self.app.cfg.get("id_lookup", True):
            with self.lock:
                if key not in self.pending:
                    self.pending.add(key)
                    self.q.put(key)
        return None

    def status(self):
        n = len(self.db) if self.db is not None else 0
        return {"db_state": self.db_state, "db_count": n, "cached": len(self.cache), "api_ok": self.api_ok}

    def download_db(self):
        if self.db_state == "downloading":
            return
        threading.Thread(target=self._download, daemon=True).start()

    # -- internals
    @staticmethod
    def _norm(callsign, fname, surname, city, state, country):
        name = " ".join(x for x in (fname, surname) if x).strip()
        return {"callsign": (callsign or "").upper(), "name": name, "city": city or "",
                "state": state or "", "country": country or "", "ts": time.time()}

    def _fetch(self, url, timeout=8):
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "DMR-Receiver/1.0 (+SDRplay RSP1B DMR monitor)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def _worker(self):
        while True:
            rid = self.q.get()
            try:
                if rid.startswith("call:"):
                    c = rid[5:]
                    if self.db_call is not None and c in self.db_call:
                        info = self.db_call[c]
                    else:
                        import urllib.parse
                        url = RADIOID_API.split("?")[0] + "?callsign=" + urllib.parse.quote(c)
                        data = json.loads(self._fetch(url))
                        res = data.get("results") or []
                        if res:
                            r0 = res[0]
                            info = self._norm(r0.get("callsign"), r0.get("fname"), r0.get("surname"),
                                              r0.get("city"), r0.get("state"), r0.get("country"))
                        else:
                            info = {"none": True, "ts": time.time()}
                elif self.db is not None and rid in self.db:
                    info = self.db[rid]
                else:
                    data = json.loads(self._fetch(RADIOID_API.format(rid)))
                    res = data.get("results") or []
                    if data.get("count", len(res)) and res:
                        r0 = res[0]
                        info = self._norm(r0.get("callsign"), r0.get("fname"), r0.get("surname"),
                                          r0.get("city"), r0.get("state"), r0.get("country"))
                    else:
                        info = {"none": True, "ts": time.time()}
                self.api_ok = True
                self.cache[rid] = info
                self.dirty = True
                if rid.startswith("call:"):
                    self.app.on_call_info(rid[5:], info)
                else:
                    self.app.on_id_info(rid, info)
            except Exception as e:
                self.api_ok = False
                if time.time() - self.last_err > 60:
                    self.last_err = time.time()
                    self.app.post_log(f"RadioID lookup failed ({e}). Will retry; or download the ID database in Settings.", "warn")
                    log(f"radioid lookup failed: {e}")
            finally:
                with self.lock:
                    self.pending.discard(rid)
            time.sleep(0.5)                  # be gentle with radioid.net

    def _saver(self):
        while True:
            time.sleep(10)
            if self.dirty:
                self.dirty = False
                try:
                    tmp = self.cache_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(self.cache))
                    tmp.replace(self.cache_path)
                except Exception as e:
                    log(f"could not save ID cache: {e}")

    def _load_csv(self):
        import csv
        self.db_state = "loading"
        try:
            db = {}
            with open(self.csv_path, newline="", encoding="utf-8", errors="replace") as fh:
                rd = csv.reader(fh)
                header = [h.strip().upper() for h in next(rd)]
                ix = {k: header.index(k) for k in ("RADIO_ID", "CALLSIGN", "FIRST_NAME", "LAST_NAME", "CITY", "STATE", "COUNTRY") if k in header}
                g = lambda row, k: row[ix[k]].strip() if k in ix and ix[k] < len(row) else ""
                for row in rd:
                    rid = g(row, "RADIO_ID")
                    if rid.isdigit():
                        db[rid] = self._norm(g(row, "CALLSIGN"), g(row, "FIRST_NAME"), g(row, "LAST_NAME"),
                                             g(row, "CITY"), g(row, "STATE"), g(row, "COUNTRY"))
            dbc = {}
            for info in db.values():
                c = info.get("callsign")
                if c and c not in dbc:
                    dbc[c] = info
            self.db = db
            self.db_call = dbc
            self.db_state = "ready"
            log(f"RadioID database loaded: {len(db)} IDs")
            self.app.on_id_db_ready()
        except Exception as e:
            self.db_state = "error"
            log(f"could not load {self.csv_path}: {e}")
        self.app.push_status()

    def _download(self):
        self.db_state = "downloading"
        self.app.push_status()
        self.app.post_log("Downloading the RadioID.net user database…", "info")
        try:
            data = self._fetch(RADIOID_CSV, timeout=120)
            if not data[:200].upper().lstrip(b"\xef\xbb\xbf").startswith(b"RADIO_ID"):
                raise RuntimeError("unexpected file format")
            tmp = self.csv_path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(self.csv_path)
            self.app.post_log(f"Downloaded RadioID database ({len(data)/1e6:.1f} MB)", "info")
            self._load_csv()
        except Exception as e:
            self.db_state = "error" if self.db is None else "ready"
            self.app.post_log(f"RadioID database download failed: {e}", "warn")
            self.app.push_status()

# ------------------------------------------------------------------ scanner
RASTER = 12_500


class Scanner:
    """Band / memory scanner. Measures channel power from the engine's ~192 kHz wide
    spectrum frames, holds on activity, and can require DMR sync from DSD-FME."""

    def __init__(self, app):
        self.app = app
        self.thread = None
        self.stop_evt = threading.Event()
        self.state = "idle"          # idle | scanning | holding
        self.msg = ""
        self.freq = None
        self.params = {}
        self.hits = {}               # channel Hz -> dict
        self.lock = threading.Lock()
        self.skip_evt = threading.Event()
        self.skipped = {}            # channel Hz -> time until which it is ignored ("Next")
        self.SKIP_SECS = 30.0

    # -- public
    @property
    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, params):
        self.stop()
        p = {
            "mode": params.get("mode", "band"),
            "start": float(params.get("start", 438.0e6)),
            "stop": float(params.get("stop", 440.0e6)),
            "threshold": float(params.get("threshold", 8.0)),
            "hang": float(params.get("hang", 4.0)),
            "dwell": max(0.4, float(params.get("dwell", 0.6))),
            "hold": bool(params.get("hold", True)),
            "dmr_only": bool(params.get("dmr_only", False)),
        }
        if p["start"] > p["stop"]:
            p["start"], p["stop"] = p["stop"], p["start"]
        # scan limits: explicit ranges, else the enabled ones from settings, else start/stop
        rng = params.get("ranges")
        if rng is None:
            rng = [x for x in self.app.cfg.get("scan_limits", []) if x.get("on")]
        p["ranges"] = [{"name": x.get("name", ""), "start": float(min(x["start"], x["stop"])),
                        "stop": float(max(x["start"], x["stop"]))} for x in rng] or \
                      [{"name": "", "start": p["start"], "stop": p["stop"]}]
        self.params = p
        self.stop_evt.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_params(self, params):
        """Live-update scan parameters (e.g. dwell/speed) mid-scan, without restarting."""
        if not self.params:
            return
        if params.get("dwell") is not None:
            self.params["dwell"] = max(0.4, float(params["dwell"]))
        if params.get("threshold") is not None:
            self.params["threshold"] = float(params["threshold"])
        if params.get("hang") is not None:
            self.params["hang"] = float(params["hang"])
        self._emit()

    def stop(self, why="Stopped"):
        if self.active:
            self.stop_evt.set()
            if threading.current_thread() is not self.thread:
                self.thread.join(3)
        self.thread = None
        self.state, self.msg = "idle", why
        self._emit()

    def next(self):
        """Leave the channel we're holding on and keep scanning (ignore it for SKIP_SECS)."""
        if self.state == "holding":
            self.skip_evt.set()

    def clear(self):
        with self.lock:
            self.hits.clear()
        self._emit()

    def status(self):
        with self.lock:
            hits = sorted(self.hits.values(), key=lambda h: -h["ts"])[:60]
        now = time.time()
        skipped = [f for f, t in self.skipped.items() if t > now]
        return {"state": self.state, "msg": self.msg, "freq": self.freq, "params": self.params, "hits": hits,
                "skipped": skipped}

    # -- internals
    def _emit(self):
        self.app.emit("scan", self.status())

    def _say(self, state, msg, freq=None):
        self.state, self.msg = state, msg
        if freq is not None:
            self.freq = freq
        self._emit()

    def _sleep(self, t):
        return self.stop_evt.wait(t)

    def _measure(self, settle, dwell, target=None):
        """Max-hold of the wide spectrum frames captured during this measurement window
        (and after the last retune has settled)."""
        if target is not None:
            t_wait = time.time()
            while self.app.applied_freq != target:
                if self._sleep(0.05) or time.time() - t_wait > 5:
                    return None
        t_call = time.time()
        if self._sleep(settle + dwell):
            return None
        t_ok = max(self.app.tuned_at, t_call) + settle
        frames = [f for f in list(self.app.scan_frames) if f[0] >= t_ok]
        if not frames:
            # allow a little more time (slow USB / first frames)
            if self._sleep(0.4):
                return None
            frames = [f for f in list(self.app.scan_frames) if f[0] >= t_ok]
            if not frames:
                return None
        freq, span = (target if target is not None else frames[-1][1]), frames[-1][3]
        frames = [f for f in frames if f[1] == freq]
        if not frames:
            return None
        p = np.max(np.stack([f[2] for f in frames]), axis=0)
        return freq, span, p

    @staticmethod
    def _channels(freq, span, p, halfwidth=62_500, origin=0.0):
        """Channel levels (dB over the noise floor) on a 12.5 kHz grid aligned to `origin`
        (a scan limit's start), so offset channel plans like PMR446 line up."""
        n = len(p)
        hz = span / n
        lin = 10 ** (p / 10)
        floor = float(np.median(p))
        out = {}
        org = int(round(origin)) % RASTER
        lo = int(np.ceil((freq - halfwidth - org) / RASTER)) * RASTER + org
        for ch in range(lo, int(freq + halfwidth) + 1, RASTER):
            off = ch - freq
            a = int(round(n / 2 + (off - 5000) / hz))
            b = int(round(n / 2 + (off + 5000) / hz)) + 1
            if a < 0 or b > n:
                continue
            out[ch] = float(10 * np.log10(np.mean(lin[a:b]))) - floor
        return floor, out

    def _hit(self, ch, rel, dmr=False):
        with self.lock:
            h = self.hits.get(ch) or {"freq": ch, "count": 0, "peak": rel, "dmr": False,
                                      "first": time.strftime("%H:%M:%S")}
            h["level"] = round(rel, 1)
            h["peak"] = round(max(h["peak"], rel), 1)
            h["last"] = time.strftime("%H:%M:%S")
            h["ts"] = time.time()
            h["count"] += 1
            h["dmr"] = h["dmr"] or dmr
            self.hits[ch] = h

    def _locked(self, ch):
        if self.skipped.get(ch, 0) > time.time():
            return True
        return any(abs(ch - f) < 1 for f in self.app.cfg.get("lockouts", []))

    def _dmr_recent(self, secs=2.0):
        """DMR sync reported recently AND after the radio settled on the current channel
        (sync from the previous channel must not make an empty one look busy)."""
        ls = self.app.last_sync
        return time.time() - ls < secs and ls > self.app.tuned_at + 0.3

    def _hold(self, ch, label=""):
        p = self.params
        self.app.tune(ch)
        name = f"{label} · " if label else ""
        self._say("holding", f"Holding on {name}{ch/1e6:.5f} MHz", ch)
        t0 = last_active = time.time()
        dmr_seen = False
        first = True
        self.skip_evt.clear()
        while not self.stop_evt.is_set():
            if self.skip_evt.is_set():
                self.skip_evt.clear()
                self.skipped[ch] = time.time() + self.SKIP_SECS
                self._say("scanning", f"Skipped {ch/1e6:.5f} MHz for {self.SKIP_SECS:.0f} s", ch)
                return
            m = self._measure(0.35 if first else 0.1, 0.35, target=ch)
            first = False
            if self.skip_evt.is_set():
                continue
            if m is None:
                if self.stop_evt.is_set():
                    return
                continue
            freq, span, spec = m
            _, ch_lv = self._channels(freq, span, spec, halfwidth=6_250, origin=ch)
            rel = ch_lv.get(int(round(ch)), ch_lv.get(ch, -99.0))
            sync = self._dmr_recent()
            if sync and self.app.filters_active():
                # with TG / CC / slot set, only a matching call counts as "our" traffic
                sync = time.time() - self.app.last_match < 3.0 and self.app.last_match > self.app.tuned_at + 0.3
            dmr_seen = dmr_seen or sync
            now = time.time()
            if rel > p["threshold"] or sync:
                last_active = now
                self._hit(ch, rel, dmr=sync)
            tag = " · DMR" if dmr_seen else ""
            self._say("holding", f"Holding on {name}{ch/1e6:.5f} MHz ({rel:+.0f} dB{tag})", ch)
            if p["dmr_only"] and not dmr_seen and now - t0 > 3.0:
                return
            if now - last_active > p["hang"]:
                return

    def _run(self):
        app, p = self.app, self.params
        try:
            if not app.running:
                app.start()
                for _ in range(100):
                    if self._sleep(0.1) or app.status_msg == "Receiving" or not app.running:
                        break
            if not app.running:
                self._say("idle", "Receiver failed to start: " + app.status_msg)
                return
            while not self.stop_evt.is_set():
                if p["mode"] == "memories":
                    mems = [m for m in (app.cfg.get("memories") or []) if m.get("scan", True)]
                    if not mems:
                        self._say("idle", "No memories ticked for scanning")
                        return
                    for m in mems:
                        if self.stop_evt.is_set():
                            break
                        ch = float(m["freq"])
                        if self._locked(ch):
                            continue
                        app.update({"chan": {"tg": m.get("tg"), "cc": m.get("cc"), "ts": m.get("ts", 0)}}, internal=True)
                        app.tune(ch)
                        self._say("scanning", f"Memory: {m.get('name', '')} · {ch/1e6:.5f} MHz", ch)
                        r = self._measure(0.3, p["dwell"], target=ch)
                        if r is None:
                            continue
                        freq, span, spec = r
                        _, lv = self._channels(freq, span, spec, halfwidth=6_250, origin=ch)
                        rel = lv.get(int(round(ch)), lv.get(ch, -99.0))
                        if rel > p["threshold"] or self._dmr_recent():
                            self._hit(ch, rel, dmr=self._dmr_recent())
                            if p["hold"]:
                                self._hold(ch, label=m.get("name", ""))
                else:
                    step = 125_000
                    for rg in p["ranges"]:
                        if self.stop_evt.is_set():
                            break
                        lo, hi = rg["start"], rg["stop"]
                        label = (rg["name"] + " · ") if rg.get("name") else ""
                        c = lo + min(step, hi - lo + RASTER) / 2
                        while c - step / 2 <= hi and not self.stop_evt.is_set():
                            app.tune(c)
                            self._say("scanning", f"{label}{max(lo, c - 62_500)/1e6:.3f}–{min(hi, c + 62_500)/1e6:.3f} MHz", c)
                            r = self._measure(0.3, p["dwell"], target=c)
                            c += step
                            if r is None:
                                continue
                            freq, span, spec = r
                            _, lv = self._channels(freq, span, spec, halfwidth=75_000, origin=lo)
                            # inside the limits, not locked out, and stronger than both neighbours
                            # (the last test ignores splatter from strong signals)
                            active = {ch: v for ch, v in lv.items()
                                      if v > p["threshold"] and lo - 1 <= ch <= hi + 1
                                      and abs(ch - freq) <= 62_500 and not self._locked(ch)
                                      and v >= lv.get(ch - RASTER, -99.0) and v >= lv.get(ch + RASTER, -99.0)}
                            for ch, v in active.items():
                                self._hit(ch, v)
                            if active and p["hold"]:
                                best = max(active, key=active.get)
                                self._hold(best)
                                if self.stop_evt.is_set():
                                    break
                                app.tune(c - step)      # carry on from where we were
                self._emit()
        except Exception as e:
            log(f"scanner error: {e}")
            self._say("idle", f"Scanner error: {e}")
            return
        if self.state != "idle":
            self._say("idle", "Stopped")

# ------------------------------------------------------------------ engine
class App:
    def __init__(self, force_demo=False):
        self.cfg = load_cfg()
        if self.cfg.get("dsd_mode") not in MODE_ARGS:          # e.g. "dab" from a removed version
            self.cfg["dsd_mode"] = "dmr"
            if self.cfg.get("pre_dab_freq"):
                self.cfg["freq"] = float(self.cfg.pop("pre_dab_freq"))
        if force_demo:
            self.cfg["source"] = "demo"
        self.events = []          # list of queues, one per connected UI
        self.ev_lock = threading.Lock()
        self.thread = None
        self.running = False
        self.src = None
        self.pending = queue.Queue()
        self.sink = None
        self.decoder = Decoder(self)
        self.wav = None
        self.wav_path = None
        self.heard = {}           # key -> dict
        self.slot_audio = {}      # slot ("1", "2", "-") -> time DSD-FME last sent real audio for it
        self.slot_enc = {}        # slot -> (time, algorithm) of the last encryption header
        self.heard_tick = 0.0
        self.last_client = time.time()
        self.status_msg = "Stopped"
        self.scan_frames = collections.deque(maxlen=40)   # (t, freq, dB array, span)
        self.levels = collections.deque(maxlen=200)       # (t, channel dBFS) for S-meter calibration
        self.sql_open = False
        self.playing = None          # {"name", "pos", "dur"} while a recording is being played back
        self.iq_file = None          # Path of an IQ recording being played in place of the SDR
        self.iqw = None              # IQ recorder
        self.play_push = 0.0
        self.demod_fs1 = 192000.0
        self.play_stop = threading.Event()
        self.cwdec = CWDecoder()
        self.rttydec = RTTYDecoder()
        self.decode_text = {"cw": "", "rtty": ""}      # transcript kept for the decode window
        self.decode_pending = {"cw": "", "rtty": ""}
        self.decode_sent = 0.0
        self.sstv = SSTVDecoder()
        self.sstv_status_sent = 0.0
        self.sstv_force = None                   # pending manual-start VIS code (or "cancel")
        self.sstv_tx = sstv_txrig.Transmitter()  # SSTV transmit (IC-9700)
        self.sstv_radio_cap = None                # SSTV receive-from-radio-audio capture (when enabled)
        self.civ = None                          # shared CI-V link (frequency-follow + PTT)
        self.civ_want = False                    # user pressed Connect — only then do we touch the radio
        self.civ_err = ""
        self._civ_last_freq = 0
        threading.Thread(target=self._civ_follow_loop, daemon=True).start()
        self.sstv_dir = Path.home() / "Pictures" / "AuRX SSTV"
        try:
            old = Path.home() / "Pictures" / "DMR Receiver SSTV"
            if old.is_dir() and not self.sstv_dir.exists():
                old.rename(self.sstv_dir)
        except OSError:
            pass
        self.afsk = AFSKDemod()
        self.lora = LoRaRx(192000, 62500, 8)
        self.aisdec = None
        self.pocdec = None
        self.poc_msgs = collections.deque(maxlen=2000)
        self.mptdec = mptlib.MPTDecoder()
        self.mpt_msgs = collections.deque(maxlen=1500)
        self.mpt_follow = None          # the call being followed on a traffic channel
        self.mpt_sys = collections.deque(maxlen=40)
        self.mpt_chan4 = None
        self.mpt_base_auto = 0.0
        self.mpt_counts = collections.Counter()
        self.mpt_good = collections.deque(maxlen=50)    # (time, codewords) for the decode rate
        self.mpt_push_t = 0.0
        self.mpt_warned = False
        self.poc_saved = 0.0
        self.poc_dirty = False
        try:
            for m in json.loads((DATA_DIR / "pocsag.json").read_text()).get("msgs", []):
                self.poc_msgs.append(m)
        except (OSError, ValueError):
            pass
        # aircraft: ADS-B (key = ICAO hex) and ACARS-only (key = "R:" + registration)
        self.adsbdec = self.adsbtrk = self.acarsdec = None
        self.aircraft = {}
        self.acars_msgs = collections.deque(maxlen=500)
        self.air_dirty = set()
        self.air_flush_t = 0.0
        self.air_saved = 0.0
        self.air_frames = 0
        self.air_samples = 0
        self.air_drop0 = 0
        self.air_rate = 0.0
        try:
            d = json.loads((DATA_DIR / "aircraft.json").read_text())
            self.aircraft = {k: v for k, v in d.get("aircraft", {}).items() if time.time() - v.get("last", 0) < 6 * 3600}
            self.acars_msgs.extend(d.get("acars", [])[-500:])
        except Exception:
            pass
        # radiosonde: weather balloons tracked by serial
        self.sondedec = None
        self.sondes = {}
        self.sonde_dirty = set()
        self.sonde_stat_t = 0.0
        self.sonde_dbm = -150.0
        # FM broadcast (stereo + RDS)
        self.fmbc = None
        self.fm_evt_t = 0.0
        # receive-loop DSP load (fraction of real time spent processing)
        self.cpu_load = 0.0
        self.cpu_evt_t = 0.0
        # TETRA: cells identified from their sync bursts (key = MCC-MNC-CC@kHz)
        self.tetradec = None
        self.tetra_cells = {}
        self.tetra_stat_t = 0.0
        self.tetra_saved = 0.0
        self.tetra_dirty = False
        try:
            d = json.loads((DATA_DIR / "tetra.json").read_text())
            self.tetra_cells = {k: v for k, v in d.get("cells", {}).items() if time.time() - v.get("last", 0) < 30 * 86400}
        except Exception:
            pass
        self.ships = {}
        self.ais_log = collections.deque(maxlen=300)
        self.ais_saved = 0.0
        self.ais_sock = None
        try:
            d = json.loads((DATA_DIR / "ais.json").read_text())
            self.ships = {k: v for k, v in d.get("ships", {}).items() if time.time() - v.get("last", 0) < 2 * 86400}
        except Exception:
            pass
        self.last_dbm = None
        self.mesh_nodes, self.mesh_msgs, self.mesh_pkts = {}, collections.deque(maxlen=300), collections.deque(maxlen=300)
        self.mesh_saved = 0.0
        self.mesh_chans = meshcore.make_channels(str(self.cfg.get("mesh_channels", "")).split(","))
        try:
            d = json.loads((DATA_DIR / "meshcore.json").read_text())
            self.mesh_nodes = {k: v for k, v in d.get("nodes", {}).items() if time.time() - v.get("last", 0) < 14 * 86400}
            self.mesh_msgs.extend(d.get("msgs", [])[-300:])
        except Exception:
            pass
        self.digi = DigiDecoder(DATA_DIR, self.emit, lambda m: self.post_log(m, "warn"))
        threading.Thread(target=lambda: self.digi.set_bin(self.cfg.get("wsjtx_path", "")), daemon=True).start()
        threading.Thread(target=self.webfeeds_apply, daemon=True).start()
        self.aprs_stations = {}
        self.aprs_packets = collections.deque(maxlen=300)
        self.aprs_saved = 0.0
        try:
            d = json.loads((DATA_DIR / "aprs.json").read_text())
            self.aprs_stations = {k: v for k, v in d.get("stations", {}).items() if time.time() - v.get("ts", 0) < 7 * 86400}
        except Exception:
            pass
        self.tuned_at = 0.0
        self.last_sync = 0.0
        self.last_match = 0.0
        self.air_mode = ""
        self.auto_sub = None           # Auto mode: the decoder AuRX switched DSD-FME to (nxdn48, dpmr, nxdn96, m17)
        self.auto_sub_t = 0.0
        self.hunter = autodetect.SyncHunter()
        self.afc_hz = 0.0
        self.last_ran, self.last_ran_t = None, 0.0
        self.ysf_dst = ""
        self.quitting = False
        self.scanner = Scanner(self)
        self.applied_freq = self.cfg["freq"]
        self.ids = IdLookup(self)
        self.rfp = rfprint.RFPrint(DATA_DIR / "fingerprints.db", self.emit, self.post_log)
        self.modeid = modeid.ModeAnalyser(self.emit, self.post_log)

    # ---- event fan-out
    def subscribe(self):
        q = queue.Queue(maxsize=200)
        with self.ev_lock:
            self.events.append(q)
        return q

    def unsubscribe(self, q):
        with self.ev_lock:
            if q in self.events:
                self.events.remove(q)
        self.last_client = time.time()

    def emit(self, kind, data):
        msg = json.dumps({"type": kind, "data": data})
        with self.ev_lock:
            for q in self.events:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass

    def post_log(self, text, level="dsd"):
        self.emit("log", {"t": time.strftime("%H:%M:%S"), "text": text, "level": level})

    def status(self):
        return {
            "running": self.running,
            "source": self.src.name if self.src else self.cfg["source"],
            "decoder": self.decoder.running,
            "recording": self.wav is not None or self.iqw is not None,
            "rec_waiting": bool(self.wav is not None and getattr(self, "rec_waiting", False)),
            "wav_path": str(self.wav_path) if self.wav_path else None,
            "msg": self.status_msg,
            "cfg": self.cfg,
            "dsd_found": find_dsd(self.cfg.get("dsd_path", "")),
            "scan": self.scanner.status(),
            "version": APP_VERSION,
            "api": 3,                                  # the window checks this: an older engine needs a restart
            "max_span": self.max_span_now(),
            "rx_rates": self._rx_rate_choices(),
            "auto_sub": self.auto_sub,
            "net": self.src.stats() if isinstance(self.src, spyserver.SpyServerSource) else None,
            "air_mode": self.air_mode if time.time() - self.last_sync < 3 else "",
            "afc_hz": round(self.afc_hz),
            "playing": self.playing,
            "ids": self.ids.status(),
            "rfp": self.rfp.stats,
        }

    def _decoded(self, mode, text):
        """Collect CW / RTTY text and send it to the window a few times a second."""
        if text:
            self.decode_pending[mode] += text
            self.decode_text[mode] = (self.decode_text[mode] + text)[-6000:]
        now = time.time()
        if now - self.decode_sent < 0.15:
            return
        self.decode_sent = now
        if mode == "cw":
            info = {"wpm": round(self.cwdec.wpm), "sig": bool(self.cwdec.key), "ok": bool(self.cwdec.snr_ok)}
        else:
            d = self.rttydec
            info = {"shift": round(d.measured_shift()), "sig": bool(d.ok), "ok": bool(d.ok)}
        self.emit("decode", {"mode": mode, "text": self.decode_pending[mode], **info})
        self.decode_pending[mode] = ""

    # ---- SSTV
    def _sstv_events(self, events):
        for ev in events:
            if ev[0] == "start":
                m = ev[1]
                self.emit("sstv", {"type": "start", "name": m["name"], "w": m["w"], "h": m["h"],
                                   "freq": self.cfg["freq"], "offset": round(self.sstv.offset)})
                self.post_log(f"SSTV: {m['name']} picture starting (tuning error {self.sstv.offset:+.0f} Hz)", "info")
                log(f"SSTV start: {m['name']} VIS={m.get('vis')} {m['w']}x{m['h']} nlines={self.sstv.nlines} offset={self.sstv.offset:+.0f}Hz src={self.cfg.get('sstv_audio_src')}")
            elif ev[0] == "rows":
                _, y0, rows = ev
                self.emit("sstv", {"type": "rows", "y0": int(y0), "n": int(len(rows)), "w": int(rows.shape[1]),
                                   "data": base64.b64encode(np.ascontiguousarray(rows, np.uint8).tobytes()).decode()})
            elif ev[0] == "end":
                img, m = ev[1], ev[2]
                log(f"SSTV end: {m['name']} reached line {self.sstv.line}/{self.sstv.nlines} "
                    f"locked={getattr(self.sstv, 'locked', '?')} fails={self.sstv.fails} syncs={len(self.sstv.found)}")
                name = time.strftime("%Y%m%d-%H%M%S") + f"-{m['name'].replace(' ', '')}-{self.cfg['freq'] / 1e6:.4f}MHz.png"
                path = None
                for d in (self.sstv_dir, DATA_DIR / "sstv"):
                    try:
                        d.mkdir(parents=True, exist_ok=True)
                        write_png(d / name, img)
                        path = d / name
                        self.sstv_dir = d
                        break
                    except Exception as e:
                        log(f"SSTV save to {d} failed: {e}")
                self.emit("sstv", {"type": "end", "name": m["name"], "file": name if path else None})
                self.post_log(f"SSTV picture saved: {path}" if path else "SSTV picture could not be saved", "info")
        now = time.time()
        if now - self.sstv_status_sent > 1.0:
            self.sstv_status_sent = now
            self.emit("sstv", {"type": "status", "text": self.sstv.status,
                               "offset": round(self.sstv.offset), "slant": round(self.sstv.slant, 5),
                               "decoding": self.sstv.state == "image"})

    # ---- APRS
    def _aprs_frame(self, fr):
        pkt = parse_ax25(fr)
        if pkt:
            self.aprs_packet(pkt, via="rf")

    def aprs_packet(self, pkt, via="rf"):
        p = parse_aprs(pkt)
        now = time.time()
        raw = f"{p['src']}>{p['dst']}{''.join(',' + x for x in p['path'])}:{p['info']}"
        entry = {"ts": now, "src": p["src"], "raw": raw[:300], "kind": p.get("kind", ""),
                 "freq": self.cfg["freq"], "via": via}
        self.aprs_packets.append(entry)
        st = None
        if "lat" in p:
            key = p.get("name") or p["src"]
            st = self.aprs_stations.get(key) or {"call": key, "count": 0, "track": []}
            st.update({k: p[k] for k in ("lat", "lon", "table", "sym", "symname", "comment") if k in p})
            for k in ("speed_kmh", "course"):
                if k in p:
                    st[k] = p[k]
            st["via"] = p["src"] if p.get("name") else ""
            st["path"] = ",".join(p["path"])
            st["ts"] = now
            st["rf" if via == "rf" else "net"] = True
            st["count"] += 1
            st["kind"] = p.get("kind", "")
            tr = st["track"]
            if not tr or (abs(tr[-1][0] - p["lat"]) > 1e-4 or abs(tr[-1][1] - p["lon"]) > 1e-4):
                tr.append([p["lat"], p["lon"], round(now)])
                del tr[:-30]
            self.aprs_stations[key] = st
        elif p["src"] in self.aprs_stations:
            st = self.aprs_stations[p["src"]]
            st["ts"] = now
            st["count"] += 1
            if p.get("kind") == "status":
                st["status"] = p.get("comment", "")[:120]
        self.emit("aprs", {"packet": entry, "station": st})
        if now - self.aprs_saved > 20:
            self.aprs_saved = now
            try:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                (DATA_DIR / "aprs.json").write_text(json.dumps({"stations": self.aprs_stations}))
            except Exception:
                pass

    # ---- AIS
    # ---- aircraft (ADS-B + ACARS)
    def _air_update(self, u, via):
        now = time.time()
        key = u["hex"]
        a = self.aircraft.get(key) or {"hex": key, "count": 0, "track": [], "first": now}
        for k in ("flight", "cat", "alt", "gs", "trk", "vr", "ias", "tas", "squawk", "emergency", "reg", "lat", "lon"):
            if k in u and u[k] not in ("", None):
                a[k] = u[k]
        if "emergency" in u and not u["emergency"]:
            a.pop("emergency", None)
        a["last"] = now
        a[via] = True
        if via == "net":
            a["net_last"] = now                        # from the internet: not counted as a message heard
        else:
            a["count"] += 1
            a["rf_last"] = now
        if u.get("lvl") is not None:
            a["lvl"] = u["lvl"]
        if "lat" in u:
            a["pos_t"] = now
            a["pos_via"] = via
            tr = a["track"]
            if not tr or abs(tr[-1][0] - u["lat"]) + abs(tr[-1][1] - u["lon"]) > 0.01 or now - tr[-1][3] > 30:
                tr.append([u["lat"], u["lon"], a.get("alt"), round(now)])
                del tr[:-300]
        self.aircraft[key] = a
        self.air_dirty.add(key)
        return a

    def air_web(self, lst):
        """Aircraft from the internet feed. An aircraft heard on the radio in the last 20 s keeps the
        radio's own (fresher) data; the internet only marks it as seen there too."""
        now = time.time()
        ch = []
        for u in lst:
            a = self.aircraft.get(u["hex"])
            if a is not None and now - a.get("rf_last", 0) < 20:
                a["net"], a["net_last"] = True, now
            else:
                a = self._air_update(u, "net")
            if u.get("type"):
                a["type"] = u["type"]
            ch.append(a)
        self.air_dirty.difference_update(x["hex"] for x in ch)
        for k in [k for k, v in self.aircraft.items() if now - v.get("last", 0) > 3600 and not k.startswith("R:")]:
            del self.aircraft[k]
        self.emit("air", {"aircraft": ch})

    def _acars_msg(self, mhz, blk):
        m = acarslib.parse(blk)
        if not m:
            return
        now = time.time()
        for o in list(self.acars_msgs)[-30:]:           # aircraft repeat a block until it is acknowledged
            if now - o["t"] < 60 and o.get("reg") == m["reg"] and o.get("label") == m["label"] and o.get("text") == m["text"] \
                    and o.get("msgno") == m.get("msgno"):
                return
        e = dict(m, t=now, mhz=mhz)
        pos = acarslib.position(m["text"])
        home = webfeeds.loc_to_latlon(self.cfg.get("locator", ""))
        if pos and home and adsblib.km_between(pos, home) > 1500:
            pos = None
        if pos:
            e["lat"], e["lon"] = pos
        self.acars_msgs.append(e)
        a = None
        if m["reg"] and not (m["label"] == "SQ" and not m["down"]):
            key = None
            fl = m.get("flight", "")
            for k, v in self.aircraft.items():     # an aircraft already known by this registration
                if v.get("reg") == m["reg"]:
                    key = k
                    break
            if key is None:
                key = "R:" + m["reg"]
            u = {"hex": key, "reg": m["reg"]}
            if fl and key.startswith("R:"):
                u["flight"] = fl
            if pos:
                u["lat"], u["lon"] = pos
            a = self._air_update(u, "acars")
            a["acars_n"] = a.get("acars_n", 0) + 1
            if fl:
                a["acars_flight"] = fl
        self.emit("acars", {"msg": e})
        self.post_log(f"ACARS {mhz:.3f} {m['reg'] or '-'} {m.get('flight', '')} [{m['label']}] {m['text'][:80]}", "info")

    def _air_flush(self):
        now = time.time()
        if now - self.air_flush_t < 1.0:
            return
        dt = now - self.air_flush_t if self.air_flush_t else 1.0
        self.air_flush_t = now
        self.air_rate = round(self.air_frames / dt, 1)
        self.air_frames = 0
        ev = {"aircraft": [], "rate": self.air_rate}
        if self.air_dirty:
            ev["aircraft"] = [self.aircraft[k] for k in self.air_dirty if k in self.aircraft]
            self.air_dirty.clear()
        if self.cfg.get("dsd_mode") == "adsb" and self.adsbdec is not None and self.src is not None:
            st = self.adsbdec.stats()
            drop = int(getattr(self.src, "dropped", 0) or 0)
            st.update(msps=round(self.air_samples / dt / 1e6, 2), set_msps=round(float(self.src.rate) / 1e6, 2),
                      pre=round(st["pre"] / dt), crc_bad=round(st["crc_bad"] / dt),
                      dropped=max(0, drop - self.air_drop0))
            self.air_drop0 = drop
            ev["diag"] = st
        self.air_samples = 0
        self.emit("air", ev)
        if now - self.air_saved > 30:
            self.air_saved = now
            for k in [k for k, v in self.aircraft.items() if now - v.get("last", 0) > (6 * 3600 if k.startswith("R:") else 3600)]:
                del self.aircraft[k]
            if self.adsbtrk is not None:
                self.adsbtrk.prune(now)
            self._air_save()

    def _air_save(self):
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            (DATA_DIR / "aircraft.json").write_text(json.dumps({"aircraft": self.aircraft, "acars": list(self.acars_msgs)}))
        except Exception:
            pass

    # ---- digital voice: AFC and Auto-mode detection of the modes DSD-FME -fa does not look for
    def _digital_assist(self, demod, pcm, now, mode):
        synced = now - self.last_sync < 0.6
        # AFC: with DSD-FME in sync, the mean of the discriminator output is the carrier's frequency error
        if self.cfg.get("afc", True) and synced and len(pcm) > 200 and demod.gain:
            err = float(np.mean(pcm)) / demod.gain * AUDIO_RATE / (2 * math.pi)
            self.afc_hz = max(-AFC_MAX, min(AFC_MAX, self.afc_hz + 0.05 * err))
            if abs(self.afc_hz - demod.afc) >= 10.0:
                demod.set_afc(self.afc_hz)
        elif not self.cfg.get("afc", True) and demod.afc:
            self.afc_hz = 0.0
            demod.set_afc(0.0)
        shown = (round(self.afc_hz / 10), self.air_mode if synced else "")
        if shown != getattr(self, "_assist_shown", None) and now - getattr(self, "_assist_push", 0) > 1.0:
            self._assist_shown, self._assist_push = shown, now
            self.push_status()
        if mode != "auto":
            if self.auto_sub:
                self.auto_sub = None
            return
        found = self.hunter.feed(pcm)
        if found is False or now - self.auto_sub_t < 3.0:
            return
        if found and found != self.auto_sub and (self.auto_sub or now - self.last_sync > 2.0):
            self._switch_auto(found, now)
        elif self.auto_sub and not found and now - self.last_sync > 8.0:
            self._switch_auto(None, now)                # signal gone: back to DSD-FME's own auto

    _APRS_BAND = None

    def _aprs_afc(self, demod, pcm):
        """APRS AFC: while AFSK tones are on the channel, centre the carrier. Each packet's preamble
        (~0.25 s of flags) gives it time to settle before the data, so off-frequency trackers decode."""
        if not self.cfg.get("afc", True):
            if demod.afc:
                self.afc_hz = 0.0
                demod.set_afc(0.0)
            return
        n = len(pcm) // 1600 * 1600
        if n == 0 or not demod.gain:
            return
        x = pcm[:n].astype(np.float32)
        if App._APRS_BAND is None:
            f = np.fft.rfftfreq(1600, 1 / AUDIO_RATE)
            App._APRS_BAND = ((f > 900) & (f < 2500), np.hanning(1600).astype(np.float32))
        band, win = App._APRS_BAND
        X = (np.abs(np.fft.rfft(x.reshape(-1, 1600) * win, axis=1)) ** 2).sum(0)
        if X[band].sum() / (X[1:].sum() + 1e-9) < 0.5:      # no AFSK: noise or voice, hold
            return
        err = float(np.mean(x)) / demod.gain * AUDIO_RATE / (2 * math.pi)
        self.afc_hz = max(-AFC_MAX, min(AFC_MAX, self.afc_hz + 0.5 * err))
        if abs(self.afc_hz - demod.afc) >= 10.0:
            demod.set_afc(self.afc_hz)
        now = time.time()
        if now - getattr(self, "_assist_push", 0) > 1.0:
            self._assist_push = now
            self.push_status()

    def _switch_auto(self, sub, now):
        self.auto_sub, self.auto_sub_t = sub, now
        self.hunter.reset()
        name = MODE_NAMES.get(sub, "") if sub else ""

        def go():
            self.decoder.stop()
            time.sleep(0.2)
            if self.cfg.get("dsd_mode") == "auto":
                self.decoder.start(self.cfg)
            self.post_log(f"Auto: {name} found – decoding {name}" if sub else
                          "Auto: back to detecting DMR, D-STAR, Fusion, P25 (and NXDN, dPMR, M17)", "info")
            self.push_status()
        threading.Thread(target=go, daemon=True).start()

    # ---- TETRA (network identification only)
    def _sonde_update(self, sd, freq):
        now = time.time()
        key = sd.get("serial") or f"?{freq / 1e6:.3f}"      # a sonde with no status block yet: key by frequency
        c = self.sondes.get(key)
        if c is None:
            c = {"serial": key, "track": [], "first": now, "count": 0}
            self.post_log(f"Radiosonde {key} on {freq / 1e6:.3f} MHz", "info")
        c["last"] = now
        c["rf_last"] = now
        c["count"] += 1
        c["freq"] = freq
        for k in ("type", "frame_no", "lat", "lon", "alt", "speed", "climb", "course", "sats", "serial"):
            if k in sd:
                c[k] = sd[k]
        if "lat" in sd:
            tr = c["track"]
            if not tr or abs(tr[-1][0] - sd["lat"]) + abs(tr[-1][1] - sd["lon"]) > 1e-5:
                tr.append([sd["lat"], sd["lon"], round(now), sd.get("alt")])
                if len(tr) > 1200:
                    del tr[: len(tr) - 1200]
        self.sondes[key] = c
        self.sonde_dirty.add(key)

    def _sonde_flush(self, now):
        for k in [k for k, v in self.sondes.items() if now - v.get("last", 0) > 3 * 3600]:
            del self.sondes[k]
            self.sonde_dirty.discard(k)
        if now - self.sonde_stat_t < 1.0:
            return
        self.sonde_stat_t = now
        ev = {"sondes": [self.sondes[k] for k in self.sonde_dirty if k in self.sondes]}
        self.sonde_dirty.clear()
        if self.sondedec is not None:
            ev["diag"] = dict(self.sondedec.stats, dbm=self.sonde_dbm)
        self.emit("sonde", ev)

    # ---- FM broadcast (stereo + RDS) ----
    def _fm_event(self, freq, dbm_k):
        if self.fmbc is None:
            return
        rds = self.fmbc.rds_state() or {}
        ev = {"freq": freq,
              "dbm": round(self.fmbc.level + dbm_k, 1),
              "stereo": bool(self.fmbc.stereo),
              "pilot": round(self.fmbc.pilot_level, 3),
              "rds": rds}
        self.emit("fm", ev)

    def sonde_web(self, lst):
        """Radiosondes from the internet (SondeHub). A sonde heard on this radio in the last 30 s
        keeps the radio's own data; otherwise the internet copy is shown, marked as from the web."""
        now = time.time()
        ch = []
        for u in lst:
            key = u.get("serial")
            if not key:
                continue
            c = self.sondes.get(key)
            if c is not None and now - c.get("rf_last", 0) < 30:
                c["net"], c["net_last"] = True, now
                ch.append(c)
                continue
            if c is None:
                c = {"serial": key, "track": [], "first": now, "count": 0}
            c["last"] = c["net_last"] = now
            c["net"] = True
            for k in ("type", "lat", "lon", "alt", "speed", "climb", "course", "sats", "freq"):
                if k in u:
                    c[k] = u[k]
            if "lat" in u:
                tr = c["track"]
                if not tr or abs(tr[-1][0] - u["lat"]) + abs(tr[-1][1] - u["lon"]) > 1e-5:
                    tr.append([u["lat"], u["lon"], round(now), u.get("alt")])
                    if len(tr) > 1200:
                        del tr[: len(tr) - 1200]
            self.sondes[key] = c
            ch.append(c)
        for k in [k for k, v in self.sondes.items() if now - v.get("last", 0) > 3 * 3600]:
            del self.sondes[k]
        if ch:
            self.emit("sonde", {"sondes": ch})

    def _tetra_sync(self, info, freq, dbm):
        now = time.time()
        key = f"{info['mcc']}-{info['mnc']}-{info['cc']}@{round(freq / 1000)}"
        c = self.tetra_cells.get(key)
        new = c is None
        if new:
            c = {"key": key, "freq": freq, "mcc": info["mcc"], "mnc": info["mnc"], "cc": info["cc"], "first": now, "count": 0,
                 "country": tetralib.COUNTRIES.get(info["mcc"], "")}
        c.update({"last": now, "count": c["count"] + 1, "dbm": round(dbm, 1), "tn": info["tn"], "fn": info["fn"], "mn": info["mn"],
                  "freq_err": info["freq_err"], "quality": info["quality"]})
        for k in ("la", "main_mhz", "encryption", "services"):
            if k in info:
                c[k] = info[k]
        self.tetra_cells[key] = c
        self.tetra_dirty = True
        self.emit("tetra", {"cell": c})
        if new:
            enc = "" if "encryption" not in c else (" · encrypted" if c["encryption"] else " · not encrypted")
            self.post_log(f"TETRA cell {freq / 1e6:.4f} MHz: MCC {c['mcc']} {c['country']} MNC {c['mnc']} CC {c['cc']}{enc}", "info")
        if now - self.tetra_saved > 30:
            self._tetra_save()

    def _tetra_event(self, ev, freq, dbm):
        """A normal-burst event from the TETRA demod: clear SYSINFO, signalling activity, or an SDS/
        call message. Attached to the cell the sync burst already identified."""
        now = time.time()
        key = f"{ev['mcc']}-{ev['mnc']}-{ev['cc']}@{round(freq / 1000)}"
        c = self.tetra_cells.get(key)
        if c is None:                                        # cell not identified yet; wait for a sync burst
            return
        c["last"] = c["act_last"] = now
        c["act"] = c.get("act", 0) + 1
        if "sysinfo" in ev:
            for k in ("la", "main_mhz", "encryption", "services"):
                if k in ev["sysinfo"]:
                    c[k] = ev["sysinfo"][k]
        elif "traffic" in ev:
            msg = ev["traffic"]
            rec = {"t": round(now), "cmce": msg.get("cmce"), "ssi": msg.get("ssi")}
            if msg.get("text"):
                rec["text"] = msg["text"]
            if msg.get("status") is not None:
                rec["status"] = msg["status"]
            if msg.get("call"):
                rec["call"] = True
            c.setdefault("msgs", []).append(rec)
            c["msgs"] = c["msgs"][-40:]
            self.post_log(f"TETRA {msg.get('cmce')} {freq / 1e6:.4f} MHz" +
                          (f": {msg['text']}" if msg.get("text") else ""), "info")
        self.tetra_cells[key] = c
        self.tetra_dirty = True
        self.emit("tetra", {"cell": c})

    def _tetra_save(self):
        if not self.tetra_dirty:
            return
        self.tetra_saved = time.time()
        self.tetra_dirty = False
        try:
            (DATA_DIR / "tetra.json").write_text(json.dumps({"cells": self.tetra_cells}))
        except Exception:
            pass

    def _ais_msg(self, ch, bits):
        m = aislib.parse(bits)
        if not m or not m.get("mmsi"):
            return
        now = time.time()
        sentences = aislib.nmea(bits, ch)
        if self.cfg.get("ais_udp"):
            try:
                if self.ais_sock is None:
                    self.ais_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                for line in sentences:
                    self.ais_sock.sendto((line + "\r\n").encode(), ("127.0.0.1", 10110))
            except Exception:
                pass
        self._ais_store(m, ch, sentences, "rf")

    # ---- MPT1327 trunking: control channel decoding and call following
    def mpt_base(self):
        return float(self.cfg.get("mpt_base") or 0.0) or self.mpt_base_auto

    def mpt_chan_freq(self, chan):
        base = self.mpt_base()
        return base + chan * float(self.cfg.get("mpt_step") or 12500.0) if base else None

    def mpt_state(self):
        now = time.time()
        sysc = collections.Counter(self.mpt_sys).most_common(1)
        good = [n for t, n in self.mpt_good if now - t < 10]
        base, step = self.mpt_base(), float(self.cfg.get("mpt_step") or 12500.0)
        cc_chan = round((self.cfg["freq"] - base) / step) if base else None
        f = self.mpt_follow
        return {"sys": sysc[0][0] if sysc else None, "chan4": self.mpt_chan4, "rate": round(sum(good) / 10.0, 1),
                "base": base, "base_auto": not self.cfg.get("mpt_base") and bool(self.mpt_base_auto),
                "cc_chan": cc_chan, "cc_ok": None if cc_chan is None or self.mpt_chan4 is None else (cc_chan & 15) == self.mpt_chan4,
                "follow": {k: f[k] for k in ("chan", "freq", "since", "from", "to")} if f else None,
                "counts": dict(self.mpt_counts.most_common(12))}

    def _mpt_push(self, force=False):
        now = time.time()
        if force or now - self.mpt_push_t > 1.0:
            self.mpt_push_t = now
            self.emit("mpt_state", self.mpt_state())

    def _mpt_log(self, e):
        now = e["ts"]
        for o in list(self.mpt_msgs)[-12:]:                # repeats (GTCs and ahoys are sent 2-3 times) shown once
            if o["text"] == e["text"] and now - o["ts"] < 4.0:
                o["rep"] = o.get("rep", 1) + 1
                o["ts"] = now
                self.emit("mpt", {"msg": o, "repeat": True})
                return
        self.mpt_msgs.append(e)
        self.emit("mpt", {"msg": e})

    def _mpt_feed(self, pcm, demod, cur_freq, now, sql_open):
        msgs = self.mptdec.feed(pcm)
        if msgs:
            self.mpt_good.append((now, len(msgs)))
        for m in msgs:
            self._mpt_msg(m, cur_freq, now)
        f = self.mpt_follow
        self._mpt_push()
        if f is None:
            return np.zeros_like(pcm)                       # control channel: data only, keep it quiet
        if abs(self.applied_freq - f["freq"]) > 1:
            f["heard"] = now                               # still retuning
            return np.zeros_like(pcm)
        # carrier on the traffic channel: the squelch when it is set, else the FM noise test
        # (with no carrier the discriminator jumps ~6 kHz rms from sample to sample, with one < 3 kHz)
        if self.cfg.get("squelch_on", True) and float(self.cfg.get("squelch", -120.0)) > -119.5:
            carrier = sql_open
        else:
            hz = np.diff(pcm.astype(np.float32)) / max(1.0, float(demod.gain)) * AUDIO_RATE / (2 * math.pi)
            carrier = len(hz) > 10 and float(np.sqrt(np.mean(hz ** 2))) < 4300.0
        if carrier or now - f["since"] < 1.0:
            f["heard"] = now
        if now - f["heard"] > float(self.cfg.get("mpt_hang", 2.0)):
            self._mpt_return("carrier gone")
        elif now - f["since"] > 300:
            self._mpt_return("5 minute limit")
        return pcm if carrier else np.zeros_like(pcm)

    def _mpt_msg(self, m, freq, now):
        t = m["type"]
        self.mpt_counts[t] += 1
        if m.get("sys") is not None and m["sync"] == "SYNC":
            self.mpt_sys.append(m["sys"])
        if t.startswith("ALH") and m["sync"] == "SYNC":
            self.mpt_chan4 = m["chan4"]
        # channel plan: a control channel announcing a channel whose low 4 bits match its own (from the
        # Aloha) is announcing itself - that gives the frequency of channel 0
        if t == "BCAST" and m.get("sysdef") == 0 and self.mpt_chan4 is not None and not self.mpt_follow \
                and (m["chan"] & 15) == self.mpt_chan4 and not self.cfg.get("mpt_base"):
            base = self.cfg["freq"] - m["chan"] * float(self.cfg.get("mpt_step") or 12500.0)
            if abs(base - self.mpt_base_auto) > 1:
                self.mpt_base_auto = base
                self.post_log(f"MPT1327: this control channel is channel {m['chan']} – channel plan learned "
                              f"(channel 0 = {base / 1e6:.5f} MHz, {float(self.cfg.get('mpt_step') or 12500) / 1e3:g} kHz steps)", "info")
        f = self.mpt_follow
        ended = None
        if f and m["sync"] == "SYNT":
            if (t == "MAINT" and m.get("oper") in (3, 6, 7)) or (t == "CLEAR" and m.get("chan") in (f["chan"], None)):
                ended = "cleared down" if t == "CLEAR" else "disconnect"
        quiet = t.startswith("ALH") or t in ("MARK", "CCSC", "DCSC") or (t == "MAINT" and m.get("oper") in (0, 1, 2))
        e = None
        if not quiet:
            e = {"ts": now, "freq": freq, "type": t, "text": m["text"], "from": m.get("from"), "to": m.get("to"),
                 "chan": m.get("chan"), "sync": m["sync"], "fixed": m.get("fixed", 0)}
        if t == "GTC" and m["sync"] == "SYNC":
            fq = self.mpt_chan_freq(m["chan"])
            e["tc"] = fq
            if not m["data"] and self.cfg.get("mpt_follow", True) and not self.mpt_follow and self.running:
                if fq and abs(fq - self.cfg["freq"]) > 1:
                    self.mpt_follow = {"chan": m["chan"], "freq": fq, "since": now, "heard": now,
                                       "from": m["from"], "to": m["to"]}
                    self.pending.put(dict(self.cfg, freq=fq, _soft=True))
                    self.post_log(f"MPT1327: following {m['from']} → {m['to']} to channel {m['chan']} ({fq / 1e6:.5f} MHz)", "info")
                    self._mpt_push(force=True)
                elif not fq and not self.mpt_warned:
                    self.mpt_warned = True
                    self.post_log("MPT1327: a call was set up but the channel plan isn't known yet – set channel 0's "
                                  "frequency (or this control channel's number) in the MPT1327 panel to follow calls", "warn")
        if e:
            self._mpt_log(e)
        if ended:
            self._mpt_return(ended)

    def _mpt_return(self, why):
        f = self.mpt_follow
        if not f:
            return
        self.mpt_follow = None
        self.pending.put(dict(self.cfg, _soft=True))
        dur = time.time() - f["since"]
        self._mpt_log({"ts": time.time(), "freq": f["freq"], "type": "END", "chan": f["chan"], "from": f["from"], "to": f["to"],
                       "sync": "", "fixed": 0, "text": f"call {f['from']} → {f['to']} on channel {f['chan']} ended ({why}, {dur:.0f} s)"})
        self._mpt_push(force=True)

    # ---- POCSAG
    def _pocsag_msg(self, m, freq):
        kind, text, alt = pocsag.choose(m["func"], m["bits"], self.cfg.get("pocsag_fmt", "auto"))
        now = time.time()
        e = {"ts": now, "freq": freq, "ric": m["ric"], "func": m["func"], "baud": m["baud"], "type": kind,
             "text": text, "alt": alt, "errors": m["errors"], "bad": m["bad"], "inv": m["inverted"],
             "bits": "".join(map(str, m["bits"]))}
        # the same page repeated straight away (some networks send twice) is shown once
        for o in list(self.poc_msgs)[-6:]:
            if o["ric"] == e["ric"] and o["bits"] == e["bits"] and now - o["ts"] < 30:
                o["rep"] = o.get("rep", 1) + 1
                o["ts"] = now
                self.emit("pocsag", {"msg": o, "repeat": True})
                return
        self.poc_msgs.append(e)
        self.emit("pocsag", {"msg": e})
        self.poc_dirty = True
        if now - self.poc_saved > 30:
            self._pocsag_save()

    def _pocsag_save(self):
        self.poc_saved = time.time()
        if not self.poc_dirty:
            return
        self.poc_dirty = False
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            (DATA_DIR / "pocsag.json").write_text(json.dumps({"msgs": list(self.poc_msgs)}))
        except OSError:
            pass

    def pocsag_reformat(self):
        """Re-render stored pages after the text format setting changes."""
        fmt = self.cfg.get("pocsag_fmt", "auto")
        for e in self.poc_msgs:
            bits = [int(c) for c in e.get("bits", "")]
            e["type"], e["text"], e["alt"] = pocsag.choose(e["func"], bits, fmt)
        self.poc_dirty = True
        self.emit("pocsag_all", {"msgs": list(self.poc_msgs)[-500:]})

    def ais_web(self, j):
        """One aisstream.io message -> the same fields the radio decoder gives."""
        md, msg = j.get("MetaData") or {}, j.get("Message") or {}
        t = j.get("MessageType", "")
        body = msg.get(t) or {}
        mmsi = md.get("MMSI") or body.get("UserID")
        if not mmsi:
            return
        m = {"mmsi": int(mmsi), "type": 0}
        name = (md.get("ShipName") or "").strip()
        if name:
            m["name"] = name
        la, lo = md.get("latitude"), md.get("longitude")
        if t in ("PositionReport", "StandardClassBPositionReport", "ExtendedClassBPositionReport"):
            m["type"] = 1 if t == "PositionReport" else 18
            m["cls"] = "A" if t == "PositionReport" else "B"
            if body.get("Sog") is not None and body["Sog"] < 102.3:
                m["sog"] = round(float(body["Sog"]), 1)
            if body.get("Cog") is not None and body["Cog"] < 360:
                m["cog"] = round(float(body["Cog"]), 1)
            if body.get("TrueHeading") is not None and body["TrueHeading"] < 360:
                m["hdg"] = int(body["TrueHeading"])
            if "NavigationalStatus" in body:
                try:
                    m["nav"] = aislib.NAV[int(body["NavigationalStatus"])]
                except (ValueError, IndexError):
                    pass
            if la is not None and lo is not None and abs(la) <= 90 and abs(lo) <= 180:
                m["lat"], m["lon"] = round(float(la), 6), round(float(lo), 6)
        elif t == "ShipStaticData":
            m["type"] = 5
            for a, b in (("Name", "name"), ("CallSign", "callsign"), ("Destination", "dest")):
                v = (body.get(a) or "").replace("@", " ").strip()
                if v:
                    m[b] = v
            if body.get("Type") is not None:
                m["shiptype"] = aislib.ship_type(int(body["Type"]))
            if body.get("MaximumStaticDraught"):
                m["draught"] = body["MaximumStaticDraught"]
        elif t == "StaticDataReport":
            m["type"] = 24
            a = (body.get("ReportA") or {}).get("Name") or ""
            if a.strip():
                m["name"] = a.replace("@", " ").strip()
            b = body.get("ReportB") or {}
            if b.get("CallSign"):
                m["callsign"] = b["CallSign"].replace("@", " ").strip()
            if b.get("ShipType") is not None:
                m["shiptype"] = aislib.ship_type(int(b["ShipType"]))
        elif t in ("BaseStationReport", "AidsToNavigationReport"):
            m["type"] = 4 if t == "BaseStationReport" else 21
            m["cls"] = "base" if t == "BaseStationReport" else "aton"
            if t == "BaseStationReport":
                m["name"] = "Base station"
            elif body.get("Name"):
                m["name"] = body["Name"].replace("@", " ").strip()
            if la is not None and lo is not None:
                m["lat"], m["lon"] = round(float(la), 6), round(float(lo), 6)
        else:
            return
        self._ais_store(m, "net", [], "net")

    def _ais_store(self, m, ch, sentences, via):
        now = time.time()
        key = str(m["mmsi"])
        sh = self.ships.get(key) or {"mmsi": m["mmsi"], "count": 0, "track": []}
        for k in ("name", "callsign", "shiptype", "dest", "eta", "draught", "length", "nav", "sog", "cog", "hdg", "cls", "lat", "lon"):
            if k in m and m[k] not in ("", None):
                sh[k] = m[k]
        if "hdg" not in m and m["type"] in (1, 2, 3, 18, 19):
            sh.pop("hdg", None)
        sh["last"] = now
        sh["count"] += 1
        sh["ch"] = ch
        sh["rf" if via == "rf" else "net"] = True
        sh["dbm"] = self.last_dbm
        if "lat" in m:
            tr = sh["track"]
            if not tr or abs(tr[-1][0] - m["lat"]) > 2e-4 or abs(tr[-1][1] - m["lon"]) > 2e-4:
                tr.append([m["lat"], m["lon"], round(now)])
                del tr[:-40]
        self.ships[key] = sh
        entry = {"t": now, "ch": ch, "type": m["type"], "mmsi": m["mmsi"], "nmea": sentences, "via": via,
                 "name": sh.get("name", "")}
        self.ais_log.append(entry)
        self.emit("ais", {"ship": sh, "msg": entry})
        if now - self.ais_saved > 30:
            self.ais_saved = now
            try:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                (DATA_DIR / "ais.json").write_text(json.dumps({"ships": self.ships}))
            except Exception:
                pass

    def mesh_web(self, nodes):
        """Nodes from the MeshCore internet map (refreshed every 15 minutes)."""
        out = []
        for n in nodes:
            if not n["key"]:
                continue
            node = self.mesh_nodes.get(n["key"]) or {"key": n["key"], "id": n["key"][:8], "count": 0}
            for k in ("name", "node_type", "lat", "lon"):
                if n.get(k) not in (None, "") and (not node.get("rf") or k not in node):
                    node[k] = n[k]
            node["net"] = True
            node["web_updated"] = n.get("updated", "")
            node.setdefault("last", 0)
            self.mesh_nodes[n["key"]] = node
            out.append(node)
        self.emit("mesh_web", out)

    def webfeeds_apply(self):
        """Start / stop / restart the internet feeds to match the settings."""
        if not hasattr(self, "feeds"):
            self.feeds = {"aprs": webfeeds.APRSIS(self), "ais": webfeeds.AISStream(self), "mesh": webfeeds.MeshMap(self),
                          "adsb": webfeeds.ADSBWeb(self), "sonde": webfeeds.SondeHubWeb(self)}
        c = self.cfg
        home = webfeeds.loc_to_latlon(c.get("locator", ""))
        rad = max(10.0, min(1000.0, float(c.get("web_radius", 150))))
        want = {
            "aprs": (home[0], home[1], rad, webfeeds.aprs_login(c.get("callsign", ""))) if home and c.get("web_aprs") else None,
            "ais": (home[0], home[1], rad, c.get("aisstream_key", "").strip()) if home and c.get("web_ais") else None,
            "mesh": (home[0], home[1], rad) if home and c.get("web_mesh") else None,
            "adsb": (home[0], home[1], rad) if home and c.get("web_adsb") else None,
            "sonde": (home[0], home[1], rad) if home and c.get("web_sonde") else None,
        }
        for k, f in self.feeds.items():
            if want[k] is None:
                if f.running():
                    f.stop()
                f.status = ("set your locator in Settings" if not home and c.get("web_" + k) else "off")
                self.emit("webfeed", {"feed": k, "status": f.status})
            elif want[k] != f.params or not f.running():
                f.start(want[k])

    # ---- MeshCore
    def _mesh_frame(self, fr):
        now = time.time()
        p = meshcore.parse(fr["data"], self.mesh_chans) if fr["crc_ok"] is not False else None
        entry = {"t": now, "len": fr["len"], "snr": fr["snr"], "cfo": fr["cfo_hz"], "crc": fr["crc_ok"],
                 "dbm": self.last_dbm, "type": p["type"] if p else "bad CRC", "route": p["route"] if p else "",
                 "hops": p["hops"] if p else None, "hex": fr["data"].hex()[:160]}
        node = msg = None
        if p:
            if p["type"] == "advert" and p.get("pubkey"):
                k = p["pubkey"]
                node = self.mesh_nodes.get(k) or {"key": k, "id": p["id"], "count": 0}
                node.update({x: p[x] for x in ("name", "node_type", "lat", "lon") if x in p})
                node.update(last=now, adv_ts=p.get("ts"), hops=p["hops"], snr=fr["snr"], dbm=self.last_dbm,
                            path=p["path"])
                node["count"] += 1
                self.mesh_nodes[k] = node
                entry["name"] = node.get("name", p["id"])
                node["rf"] = True
            elif p["type"] == "group text":
                entry["channel"] = p.get("channel") or f"#{p.get('channel_hash')}"
                if "text" in p:
                    msg = {"t": now, "channel": p["channel"], "text": p["text"], "hops": p["hops"], "snr": fr["snr"],
                           "sent": p.get("ts")}
                    self.mesh_msgs.append(msg)
            for k in ("dest", "src"):
                if k in p:
                    entry[k] = p[k]
        self.mesh_pkts.append(entry)
        self.emit("mesh", {"packet": entry, "node": node, "msg": msg})
        if now - self.mesh_saved > 20:
            self.mesh_saved = now
            try:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                (DATA_DIR / "meshcore.json").write_text(json.dumps({"nodes": self.mesh_nodes, "msgs": list(self.mesh_msgs)}))
            except Exception:
                pass

    def sstv_list(self):
        try:
            files = sorted((p.name for p in self.sstv_dir.glob("*.png")), reverse=True)[:60]
        except Exception:
            files = []
        modes = sorted(({"code": c, "name": n} for c, n in SSTV_MODE_NAMES.items()), key=lambda m: m["name"])
        return {"files": files, "dir": str(self.sstv_dir), "status": self.sstv.status,
                "offset": round(self.sstv.offset), "slant": round(self.sstv.slant, 5),
                "decoding": self.sstv.state == "image", "modes": modes}

    def sstv_delete(self, name):
        if not name or "/" in name or "\\" in name or not name.endswith(".png"):
            return {"ok": False}
        ok = False
        for d in (self.sstv_dir, DATA_DIR / "sstv"):
            try:
                (d / name).unlink()
                ok = True
            except OSError:
                pass
        return {"ok": ok}

    # ---------------- CI-V link (shared by frequency-follow and PTT)
    def _civ_connect(self):
        """Open the CI-V link if not already open. Returns the link or None (sets self.civ_err)."""
        if self.civ is not None:
            return self.civ
        if sstv_txrig.check_deps():
            self.civ_err = "pyserial not installed"
            return None
        try:
            proto = self.cfg.get("tx_protocol", "civ")
            baud = int(self.cfg.get("tx_civ_baud", 19200))
            addr = int(str(self.cfg.get("tx_civ_addr", "A2") or "A2"), 16) if proto == "civ" else 0
            port = self.cfg.get("tx_civ_port", "") or sstv_txrig.find_port(proto, baud, addr)
            if not port:
                self.civ_err = "no serial port found"
                return None
            self.civ = sstv_txrig.open_rig(proto, port, baud, addr)
            self.civ_err = ""
            log(f"rig connected ({proto}) on {port} @ {baud} baud")
            return self.civ
        except Exception as e:
            if self.civ_err != str(e):
                log(f"rig connect failed: {e}")
            self.civ_err = str(e)
            self.civ = None
            return None

    def _civ_close(self):
        if self.civ is not None:
            try:
                self.civ.close()
            except Exception:
                pass
            self.civ = None

    def _civ_follow_loop(self):
        """Only touches the radio once the user has pressed Connect (civ_want). While connected,
        mirror the VFO into AuRX if tx_follow is on. When not wanted, release the port so other
        apps (e.g. the IC-9700 monitor) can use it."""
        while True:
            try:
                if self.civ_want and not self.sstv_tx.busy:
                    link = self._civ_connect()
                    if link is not None and self.cfg.get("tx_follow"):
                        hz = link.read_freq()
                        if hz and abs(hz - self._civ_last_freq) >= 1:
                            log(f"following radio -> {hz/1e6:.5f} MHz")
                            self._civ_last_freq = hz
                            if abs(float(hz) - float(self.cfg.get("freq", 0))) >= 1:
                                if self.scanner.active:
                                    self.scanner.stop("Stopped (following radio)")
                                self.update({"freq": float(hz)}, internal=True)
                                self.push_status()
                    time.sleep(0.6)
                else:
                    if self.civ is not None and not self.sstv_tx.busy and not self.civ_want:
                        self._civ_close()          # user disconnected -> free the port
                    time.sleep(0.7)
            except Exception as e:
                self.civ_err = str(e)
                self._civ_close()
                time.sleep(1.5)

    def sstv_civ_set(self, on):
        """Connect / disconnect the radio link on the user's command."""
        self.civ_want = bool(on)
        if on:
            self._civ_connect()
        else:
            self._civ_close()
            self.civ_err = ""
        return self.sstv_tx_check()

    def rig_set_mode(self, mode):
        """Set the connected radio's operating mode now (for RX) over CI-V / CAT. Connects if needed."""
        if mode not in ("fm", "usb", "usbd"):
            return {"ok": False, "error": "bad mode"}
        self.civ_want = True
        link = self._civ_connect()
        if link is None:
            return {"ok": False, "error": self.civ_err or "radio not connected"}
        try:
            link.set_mode(mode)
            self.post_log(f"radio set to {mode.upper()}", "info")
            return {"ok": True, "mode": mode}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def tx_preset_load(self, name):
        """Apply a saved radio preset to the active TX settings and drop any open link so it reconnects."""
        for p in self.cfg.get("tx_presets", []):
            if p.get("name") == name:
                self.cfg["tx_preset"] = name
                self.cfg["tx_protocol"] = p.get("protocol", "civ")
                self.cfg["tx_civ_port"] = p.get("port", "")
                self.cfg["tx_civ_baud"] = int(p.get("baud", 19200))
                self.cfg["tx_civ_addr"] = p.get("addr", "A2") or "A2"
                self.cfg["tx_ptt"] = p.get("ptt", "cat")
                self.cfg["tx_rig_mode"] = p.get("rig_mode", "usbd")
                self._civ_close()
                self._civ_last_freq = 0
                save_cfg(self.cfg)
                return dict(self.sstv_tx_check(), ok=True)
        return {"ok": False, "error": "preset not found"}

    def tx_preset_save(self, name):
        """Save the current TX settings into a named preset (creates or overwrites)."""
        name = (name or "").strip()[:40]
        if not name:
            return {"ok": False, "error": "name required"}
        snap = {"name": name, "protocol": self.cfg.get("tx_protocol", "civ"),
                "port": self.cfg.get("tx_civ_port", ""), "baud": int(self.cfg.get("tx_civ_baud", 19200)),
                "addr": self.cfg.get("tx_civ_addr", "A2"), "ptt": self.cfg.get("tx_ptt", "cat"),
                "rig_mode": self.cfg.get("tx_rig_mode", "usbd")}
        ps = [p for p in self.cfg.get("tx_presets", []) if p.get("name") != name]
        ps.append(snap)
        self.cfg["tx_presets"] = ps
        self.cfg["tx_preset"] = name
        save_cfg(self.cfg)
        return dict(self.sstv_tx_check(), ok=True)

    def _radio_audio_src(self):
        """Effective receive-audio source, honouring the legacy SSTV-only key for old configs."""
        s = self.cfg.get("audio_in_src")
        if s in ("sdr", "radio"):
            return s
        return "radio" if self.cfg.get("sstv_audio_src") == "radio" else "sdr"

    # modes that can be decoded from the radio's demodulated USB audio (soundcard-style)
    RADIO_AUDIO_MODES = ("sstv", "ft8", "ft4", "wspr", "aprs")

    def _radio_on_z(self, z):
        """Feed the radio's USB audio (delivered as the analytic signal z @ 48 kHz) to whichever
        audio-based decoder the current mode uses — the same decoders the SDR path feeds."""
        try:
            mode = self.cfg.get("dsd_mode")
            if mode == "sstv":
                self._sstv_events(self.sstv.feed(z))
                return
            import numpy as _np
            a = _np.asarray(z.real, dtype=_np.float32)       # real demodulated audio
            freq = float(self.applied_freq if getattr(self, "applied_freq", None) else self.cfg.get("freq", 0))
            if mode in ("ft8", "ft4", "wspr"):
                self.digi.feed(mode, a, time.time(), freq)
            elif mode == "aprs":
                for fr in self.afsk.feed(a):
                    self._aprs_frame(fr)
        except Exception as e:
            self.post_log(f"Radio-audio decode error: {e}", "warn")

    def _radio_audio_sync(self):
        """Start/stop capturing the radio's USB audio, per audio_in_src + mode.
        Runs for any audio-based mode; the SDR main loop skips its own feed for those modes."""
        want = (self._radio_audio_src() == "radio" and self.cfg.get("dsd_mode") in self.RADIO_AUDIO_MODES)
        if want and self.sstv_radio_cap is None:
            try:
                import sounddevice  # noqa: F401
            except Exception:
                self.post_log("Radio audio input needs the 'sounddevice' package", "warn")
                return
            try:
                ins = sstv_rxaudio.list_audio_in()
                log("Radio audio inputs: " + ("; ".join(f"{i}:{n}" for i, n in ins) or "none"))
            except Exception:
                pass
            dev = self.cfg.get("sstv_radio_dev", "")      # "" = auto; else "idx: name"
            try:
                cap = sstv_rxaudio.RadioCapture(
                    dev,
                    on_z=self._radio_on_z,
                    on_status=lambda m: self.post_log(m, "info"),
                    on_level=lambda lvl: self.emit("sstv_rxlevel", {"level": round(lvl, 4)}),
                    on_err=lambda m: (log(m), self.post_log(m, "warn")),
                    prefilter=self.cfg.get("sstv_radio_filter", "off"),
                    rec_path=(os.path.expanduser("~/Library/Logs/aurx_sstv_debug.wav")
                              if self.cfg.get("sstv_debug_rec") else None))
                name = cap.start()
                self.sstv_radio_cap = cap
                log(f"Radio audio capturing from: {name} @ {cap.sr} Hz  (selection: {dev or 'auto'}, mode {self.cfg.get('dsd_mode')})")
            except Exception as e:
                self.post_log(f"Radio audio could not start: {e}", "warn")
                log(f"Radio audio could not start: {e}")
                self.sstv_radio_cap = None
        elif not want and self.sstv_radio_cap is not None:
            try:
                self.sstv_radio_cap.stop()
            except Exception:
                pass
            self.sstv_radio_cap = None

    def _sstv_audio_sync(self):   # back-compat alias
        self._radio_audio_sync()

    # ---------------- SSTV transmit
    def sstv_tx_check(self):
        """Status for the TX panel. Never opens the serial port unless the user is already connected,
        so AuRX doesn't touch the radio just because the dialog opened."""
        miss = sstv_txrig.check_deps()
        info = {"deps_missing": miss, "connected": self.civ is not None, "civ_reply": False,
                "port": None, "audio_out": None, "error": "", "ok": False,
                "follow": bool(self.cfg.get("tx_follow")), "busy": self.sstv_tx.busy}
        if miss:
            info["error"] = "Install in the app's Python: pip install " + " ".join(miss)
        else:
            try:
                _, n = sstv_txrig._find_audio_out(self.cfg.get("tx_audio_out", ""))
                info["audio_out"] = n
            except Exception as e:
                info["error"] = f"Audio: {e}"
            if self.civ is not None:                         # connected: safe to probe over the open link
                info["port"] = self.civ.port
                try:
                    info["civ_reply"] = self.civ.read_freq() is not None
                except Exception:
                    info["civ_reply"] = False
                if not info["civ_reply"] and not info["error"]:
                    info["error"] = "Connected, but the radio isn't answering CI-V — check baud/address."
            else:                                            # not connected: don't open the port
                info["port"] = self.cfg.get("tx_civ_port", "") or None
                if self.civ_err:
                    info["error"] = self.civ_err
        info["ok"] = bool(not miss and self.civ is not None and info["civ_reply"] and info["audio_out"])
        try:
            info["ports"] = sstv_txrig._usb_serial_ports()
        except Exception:
            info["ports"] = []
        try:
            info["audio_devs"] = [n for _, n in sstv_txrig.list_audio_out()]
        except Exception:
            info["audio_devs"] = []
        info["tx_modes"] = [{"key": k, "name": v[0]} for k, v in sstv_tx.MODES_TX.items()]
        info["protocol"] = self.cfg.get("tx_protocol", "civ")
        info["preset"] = self.cfg.get("tx_preset", "")
        info["presets"] = [p.get("name", "") for p in self.cfg.get("tx_presets", [])]
        info["baud"] = int(self.cfg.get("tx_civ_baud", 19200))
        info["addr"] = self.cfg.get("tx_civ_addr", "A2")
        info["ptt"] = self.cfg.get("tx_ptt", "cat")
        info["rig_mode"] = self.cfg.get("tx_rig_mode", "usbd")
        info["tx_mode"] = self.cfg.get("tx_mode", "martin_m1")
        return info

    def sstv_tx_start(self, mode, rgba_b64, w, h):
        import base64
        mode = mode or self.cfg.get("tx_mode", "martin_m1")
        if mode not in sstv_tx.MODES_TX:
            return {"ok": False, "error": "unknown mode"}
        if self.sstv_tx.busy:
            return {"ok": False, "error": "already transmitting"}
        if rgba_b64:
            try:
                raw = base64.b64decode(rgba_b64)
                arr = np.frombuffer(raw, np.uint8).reshape(int(h), int(w), 4)[:, :, :3].copy()
            except Exception as e:
                return {"ok": False, "error": f"bad image data: {e}"}
        else:
            arr = sstv_tx.test_card()
        self.cfg["tx_mode"] = mode

        # For CAT keying, own the one CI-V link (so AuRX never opens the port twice).
        civ = None
        if self.cfg.get("tx_ptt", "cat") == "cat":
            self.civ_want = True                 # transmitting implies a connection; keep it after
            civ = self._civ_connect()
            if civ is None:
                return {"ok": False, "error": f"Can't open the CI-V port: {self.civ_err or 'busy'}. "
                        "Close any other program using the radio (IC-9700 monitor, WSJT-X, FreeDV, wfview, rigctld), then try again."}

        def run():
            ok, msg = self.sstv_tx.transmit(mode, arr, self.cfg, on_update=lambda st: self.emit("sstv_tx", st), civ=civ)
            self.emit("sstv_tx", dict(self.sstv_tx.state, result_ok=ok, result=msg))
            self.post_log(("SSTV TX: " if ok else "SSTV TX failed: ") + msg, "info" if ok else "warn")
        threading.Thread(target=run, daemon=True).start()
        return {"ok": True, "started": True, "mode": mode}

    def clear_decode(self, mode):
        for m in ([mode] if mode in self.decode_text else list(self.decode_text)):
            self.decode_text[m] = ""
            self.decode_pending[m] = ""
        if mode in (None, "cw"):
            self.cwdec.reset()

    def push_status(self):
        self.emit("status", self.status())

    # ---- decoder parsing
    def chan_filter(self):
        c = self.cfg.get("chan") or {}
        tg = c.get("tg"); cc = c.get("cc"); ts = int(c.get("ts") or 0)
        return (int(tg) if tg not in (None, "") else None,
                int(cc) if cc not in (None, "") else None, ts)

    def call_matches(self, slot, tg, cc):
        ftg, fcc, fts = self.chan_filter()
        if ftg is not None and str(ftg) != str(tg):
            return False
        if fcc is not None and cc is not None and int(cc) != fcc:
            return False
        if fts and slot not in ("-", None) and str(slot) != str(fts):
            return False
        return True

    def filters_active(self):
        ftg, fcc, fts = self.chan_filter()
        return ftg is not None or fcc is not None or bool(fts)

    def _record_call(self, mode, call, dst, extra=None, numeric=False, cc=None):
        key = (mode, call, dst)
        entry = self.heard.get(key) or {"mode": mode, "slot": "-", "tg": dst, "src": call, "count": 0,
                                         "first": time.strftime("%H:%M:%S"), "kind": "", "cc": cc}
        if extra:
            entry.update(extra)
        if cc is not None:
            entry["cc"] = cc
        now = time.time()
        self._over(entry, now)
        se = self.slot_enc.get("-")
        if se and now - se[0] < 4.0:
            entry["enc"] = se[1]
        entry["last"] = time.strftime("%H:%M:%S")
        entry["ts"] = now
        entry["count"] += 1
        entry["freq"] = self.cfg["freq"]
        if numeric:                                   # dPMR: numeric IDs, filters apply, no RadioID
            ok = self.call_matches("-", dst, cc)
            entry["match"] = ok
            entry["unknown"] = True
            self.decoder.set_muted(not ok)
            if ok:
                self.last_match = time.time()
        else:
            entry["match"] = True
            self.last_match = time.time()
            if not entry.get("info"):
                base = re.split(r"[/\-.]", call)[0]
                entry["info"] = self.ids.get_call(base)
                entry["unknown"] = entry["info"] is None and self.ids.is_unknown("call:" + base)
            self.decoder.set_muted(False)
        self.heard[key] = entry
        self.emit("heard", sorted(self.heard.values(), key=lambda e: -e["ts"])[:50])
        self.rfp.on_call(call, call, mode, self.applied_freq)
        return True

    def _other_mode_call(self, text):
        """Parse M17, NXDN, dPMR, D-STAR and Fusion (YSF) call details; returns True if the line was a call."""
        m = RE_NXDN.search(text)
        if m:
            ran = self.last_ran if time.time() - getattr(self, "last_ran_t", 0) < 5 else None
            kind = "Private" if "Private Call" in text else "Group" if "Group Call" in text else \
                   "Broadcast" if "Broadcast Call" in text else ""
            return self._record_call("NXDN", m.group(1), m.group(2), {"kind": kind}, numeric=True, cc=ran)
        m = RE_M17.search(text)
        if m:
            call = m.group(3).strip().upper()
            if not RE_CALL.match(call):
                return False
            dst = m.group(2).strip()
            dst = "ALL" if dst.startswith("BROADCAST") else dst
            return self._record_call("M17", call, dst, {"can": int(m.group(1))})
        if "Src=" in text and "TG=" in text and ("Channel Code" in text or self.air_mode == "dPMR"
                                                 or self.cfg.get("dsd_mode") == "dpmr"):
            m = RE_DPMR.search(text)
            if not m:
                return False
            cc = int(m.group(3)) if m.group(3) else None
            return self._record_call("dPMR", m.group(2), m.group(1), numeric=True, cc=cc)
        if "SRC=" in text or "TGT=" in text:          # DMR style, handled elsewhere
            return False
        if "SRC:" not in text and "DST:" not in text:
            return False
        is_dstar = "DSTAR" in text or "RPT 1:" in text or (self.air_mode == "D-STAR" and "RPT" in text)
        is_ysf = not is_dstar and ("YSF" in text or self.air_mode == "YSF" or self.cfg.get("dsd_mode") == "ysf")
        mode = dst = call = suffix = rpt = None
        if is_dstar:
            m = RE_DSTAR.search(text)
            if not m:
                return False
            mode, dst = "D-STAR", m.group(1).strip()
            call, suffix = m.group(2).strip(), m.group(3).strip()
            r = RE_DSTAR_RPT.search(text)
            rpt = r.group(1).strip() if r else ""
        elif is_ysf:
            d = RE_YSF_DST.search(text)
            if d:
                self.ysf_dst = d.group(1).strip()
            m = RE_YSF_SRC.search(text)
            if not m:
                return bool(d)
            mode, dst, call = "YSF", self.ysf_dst or "ALL", m.group(1).strip()
        else:
            return False
        call = call.upper()
        if not RE_CALL.match(call):
            return False
        extra = {"suffix": suffix or ""}
        if rpt:
            extra["rpt"] = rpt
        return self._record_call(mode, call, dst, extra)

    # ---- why a call has (no) audio
    @staticmethod
    def _over(entry, now):
        """A new transmission (over) starts when the call wasn't heard for 3 s: its audio state starts again."""
        if now - entry.get("ts", 0) > 3.0:
            entry["t0"] = now
            entry["aud"] = entry["why"] = entry["enc"] = None

    def _audio_state(self, e, now, measurable):
        slot = e.get("slot") or "-"
        t0 = e.get("t0") or e.get("ts", now)
        if e.get("match") is False:
            return "filtered", "Muted: doesn't match this channel's talkgroup / colour code / slot filter"
        if e.get("enc"):
            alg = e["enc"] if e["enc"] != "encrypted" else ""
            return "enc", f"Encrypted{' with ' + alg if alg else ''}: DSD-FME can't decode the voice without the key"
        if not measurable:
            return None, None
        keys = (slot,) if slot in ("1", "2") else ("1", "2", "-")
        ta = max(self.slot_audio.get(k, 0.0) for k in keys)
        if ta >= t0 - 0.5 or e.get("aud") == "ok":
            if self.cfg.get("squelch_on", True) and not getattr(self, "sql_open", True):
                return "squelch", "Voice decoded, but muted by the squelch: the signal is below the squelch level"
            if self.cfg.get("mute"):
                return "muted", "Voice decoded, but the volume is muted"
            return "ok", "Voice decoded and playing"
        if now - t0 < 1.5:
            return "wait", "Waiting for voice frames…"
        dbm = self.last_dbm
        if dbm is not None and dbm < -115:
            return "weak", f"No voice decoded: the signal is weak ({dbm:.0f} dBm) - try more gain, AGC off or a better antenna"
        return "novoice", ("No voice frames: data or signalling only (e.g. a trunked system's control channel), "
                           "or a voice format DSD-FME can't decode")

    def _heard_tick(self, now):
        if now - self.heard_tick < 0.5 or not self.heard:
            return
        self.heard_tick = now
        measurable = self.decoder.running and (IS_WIN or self.cfg.get("dsd_smooth", True))
        changed = False
        for e in self.heard.values():
            if now - e.get("ts", 0) > 4.0:
                continue                              # over finished: keep how it ended
            st = self._audio_state(e, now, measurable)
            if e.get("aud") == "ok" and st[0] in ("wait", "weak", "novoice"):
                continue                              # had audio in this over: stays "ok"
            if st != (e.get("aud"), e.get("why")):
                e["aud"], e["why"] = st
                changed = True
        if changed:
            self.emit("heard", sorted(self.heard.values(), key=lambda e: -e["ts"])[:50])

    def on_decoder_line(self, text):
        level = "dsd"
        m_alg = RE_ALG.search(text)
        if m_alg and int(m_alg.group(1), 16) not in (0x00, 0x80):
            alg = int(m_alg.group(1), 16)
            name = ALG_NAMES.get(alg, f"ALG 0x{alg:02X}")
            sm = re.search(r"\bslot\s*([12])\b", text, re.I)
            slot = sm.group(1) if sm else "-"
            now = time.time()
            self.slot_enc[slot] = (now, name)
            for e in self.heard.values():             # the call in progress on that slot
                if now - e.get("ts", 0) < 4.0 and (slot == "-" or e.get("slot") == slot):
                    e["enc"] = name
        m_cc = RE_CC.search(text)
        if m_cc:
            self.last_cc = int(m_cc.group(1) or m_cc.group(2))
            self.last_cc_t = time.time()
        if re.search(r"sync", text, re.I):
            mm = re.search(r"Sync:\s*[+-]?\s*(DMR|DSTAR|YSF|P25|NXDN|M17|dPMR|X2-TDMA|IDAS)", text)
            if mm:
                self.last_sync = time.time()
                self.air_mode = {"DSTAR": "D-STAR", "X2-TDMA": "DMR", "IDAS": "NXDN"}.get(mm.group(1), mm.group(1))
        if self.air_mode == "NXDN" or str(self.cfg.get("dsd_mode", "")).startswith("nxdn"):
            m_ran = RE_NXDN_RAN.search(text)          # NXDN radio access number: shown in the CC column
            if m_ran:
                self.last_ran = int(m_ran.group(1))
                self.last_ran_t = time.time()
        m_nac = RE_NAC.search(text)
        if m_nac:
            self.last_nac = m_nac.group(1).upper()
            self.last_nac_t = time.time()
        if self._other_mode_call(text):
            self.emit("log", {"t": time.strftime("%H:%M:%S"), "text": text, "level": "call"})
            return
        tg, src = RE_TG.search(text), RE_SRC.search(text)
        if tg and src:
            level = "call"
            slot = RE_SLOT.search(text)
            key = (slot.group(1) if slot else "-", tg.group(1), src.group(1))
            kind = "Private" if re.search(r"private", text, re.I) else "Group" if re.search(r"group", text, re.I) else ""
            is_p25 = self.cfg.get("dsd_mode") == "p25" or (self.air_mode == "P25" and time.time() - self.last_sync < 5) \
                or "P25" in text or m_nac is not None
            if is_p25:
                key = ("P25",) + key[1:]
            entry = self.heard.get(key) or {"mode": "P25" if is_p25 else "DMR", "slot": "-" if is_p25 else key[0],
                                             "tg": key[1], "src": key[2], "count": 0,
                                             "first": time.strftime("%H:%M:%S"), "kind": kind}
            if is_p25 and time.time() - getattr(self, "last_nac_t", 0) < 5:
                entry["nac"] = self.last_nac
            now = time.time()
            self._over(entry, now)
            if re.search(r"encrypt", text, re.I):
                entry["enc"] = entry.get("enc") or "encrypted"
            se = self.slot_enc.get(key[0]) or self.slot_enc.get("-")
            if se and now - se[0] < 4.0:
                entry["enc"] = se[1]
            entry["last"] = time.strftime("%H:%M:%S")
            entry["ts"] = now
            entry["count"] += 1
            entry["freq"] = self.cfg["freq"]
            if m_cc:
                entry["cc"] = int(m_cc.group(1) or m_cc.group(2))
            elif time.time() - getattr(self, "last_cc_t", 0) < 5:
                entry["cc"] = self.last_cc
            else:
                entry.setdefault("cc", None)
            if not entry.get("info"):
                entry["info"] = self.ids.get(key[2])
                entry["unknown"] = entry["info"] is None and self.ids.is_unknown(key[2])
            ok = self.call_matches(key[0], key[1], entry.get("cc"))
            entry["match"] = ok
            if ok:
                self.last_match = time.time()
            # mute DSD-FME's audio for calls that don't match the channel's TG / CC / slot
            self.decoder.set_muted(not ok)
            self.heard[key] = entry
            self.emit("heard", sorted(self.heard.values(), key=lambda e: -e["ts"])[:50])
            info = entry.get("info") or {}
            self.rfp.on_call(info.get("callsign") or key[2], key[2], entry["mode"], self.applied_freq)
        elif re.search(r"sync|voice|data|encrypt|slot", text, re.I):
            level = "frame"
        self.emit("log", {"t": time.strftime("%H:%M:%S"), "text": text, "level": level})

    # ---- control
    def start(self):
        if self.running:
            return
        self.running = True
        self.status_msg = "Starting…"
        try:                                    # retune requests queued while stopped are stale: start uses the settings
            while True:
                self.pending.get_nowait()
        except queue.Empty:
            pass
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def sdr_devices(self):
        """Every receiver AuRX can use: SDRplay RSPs (SDRplay API / SoapySDR) and RTL-SDR dongles,
        each with the device string that opens it."""
        cur = self.cfg.get("device", "")
        rsps, err = self._rsp_devices()
        rtls, rtl_err = [], None
        try:
            using_rtl = self.running and isinstance(self.src, rtlsdr_direct.RTLSDRSource)
            for d in rtlsdr_direct.enumerate_devices():
                dev = "driver=rtlsdr" + (f",serial={d['serial']}" if d["serial"] else f",index={d['index']}")
                rtls.append({"device": dev, "label": d["label"], "serial": d["serial"], "present": True, "nesdr": d["nesdr"],
                             "in_use": bool(using_rtl and getattr(self.src, "args", "") == dev), "kind": "rtl"})
        except Exception as e:
            rtl_err = str(e)
        plutos = self._pluto_devices()
        devs = rsps + rtls + plutos
        log(f"SDR devices: {[v['label'] for v in devs]}" + (f"; RTL-SDR: {rtl_err}" if rtl_err else ""))
        if not devs and err:
            return {"ok": False, "error": err, "devices": [], "current": cur}
        return {"ok": True, "devices": devs, "current": cur, "note": err or ""}

    def _pluto_devices(self):
        """Connected ADALM-Pluto SDRs via SoapySDR (SoapyPlutoSDR). Empty if the module isn't
        installed or none is connected - never raises, so it can't break device listing."""
        try:
            import SoapySDR
            cur = self.cfg.get("device", "")
            out, seen = [], set()
            for d in SoapySDR.Device.enumerate("driver=plutosdr"):
                kw = {k: d[k] for k in d.keys()}
                uri = kw.get("uri", "")
                dev = "driver=plutosdr" + (f",uri={uri}" if uri else "")
                if dev in seen:
                    continue                       # Pluto reports usb: and ip:pluto.local. twice - list each once
                seen.add(dev)
                in_use = bool(self.running and isinstance(self.src, SoapySource)
                              and "plutosdr" in str(cur).lower())
                out.append({"device": dev, "label": "PlutoSDR" + (f" · {uri}" if uri else " (ADALM-Pluto)"),
                            "serial": uri, "present": True, "kind": "pluto", "in_use": in_use})
            return out
        except Exception:
            return []

    def _rsp_devices(self):
        """(RSP list, error text) - the SDRplay part of sdr_devices()."""
        cur = self.cfg.get("device", "")
        if _use_direct():
            try:
                found = [{"driver": "sdrplay", "serial": d["serial"], "label": f"SDRplay {d['name']} {d['serial']}"}
                         for d in sdrplay_direct.enumerate_devices()]
            except Exception as e:
                return [], str(e)
        else:
            try:
                import SoapySDR
            except Exception:
                return [], ("Install the SDRplay API from sdrplay.com to use an RSP." if IS_WIN else
                            "SoapySDR isn't available in the Python AuRX is running on, so RSPs can't be used.")
            try:
                found = SoapySDR.Device.enumerate("driver=sdrplay")
            except Exception as e:
                return [], str(e)
        seen = getattr(self, "_sdr_seen", {})
        for d in found:
            kw = {k: d[k] for k in d.keys()}
            serial = kw.get("serial", "")
            dev = "driver=sdrplay" + (f",serial={serial}" if serial else "")
            if kw.get("mode"):                                  # RSPduo: one entry per tuner mode
                dev += f",mode={kw['mode']}"
            label = kw.get("label") or " ".join(x for x in ("SDRplay", serial) if x)
            seen[dev] = {"device": dev, "label": label, "serial": serial, "present": True, "kind": "rsp"}
        # a device AuRX is already using is not listed by the SDRplay service - keep the last answer for it
        present = set()
        for d in found:
            kw = {k: d[k] for k in d.keys()}
            present.add(kw.get("serial", ""))
        using = self.running and isinstance(self.src, (SoapySource, sdrplay_direct.SDRplayDirect))
        missing = [v for v in seen.values() if v["serial"] not in present]
        for v in seen.values():
            v["present"] = v["serial"] in present
            # the RSP AuRX has open is hidden by the SDRplay service; with a plain driver=sdrplay it is the one that went missing
            v["in_use"] = bool(using and not v["present"] and (v["device"] == cur or ("serial=" not in cur and len(missing) == 1)))
        self._sdr_seen = seen
        return list(seen.values()), None

    def _file_rate(self):
        """Sample rate of the IQ recording being played, or None."""
        f = getattr(self, "iq_file", None)
        if not f:
            return None
        try:
            return float(read_iq_header(f)[0])
        except Exception:
            return None

    def max_span_now(self):
        return max_span(self.cfg, self._file_rate())

    def _rx_rate_choices(self):
        """Selectable SDR sample rates for the current source (empty while playing a file)."""
        if self._file_rate():
            return []
        k = sdr_kind(self.cfg)
        rates = {"rtl": RTL_RATES, "rsp": RSP_RATES, "spy": spy_rates(self.cfg)}.get(k)
        return [int(r) for r in rates] if rates else []

    def _rate_check(self, why):
        """Restart the SDR when the span or mode now needs a different sample rate."""
        src = self.src
        if not (self.running and isinstance(src, (SoapySource, sdrplay_direct.SDRplayDirect, rtlsdr_direct.RTLSDRSource, spyserver.SpyServerSource))):
            return
        kind = "rtl" if isinstance(src, rtlsdr_direct.RTLSDRSource) else "spy" if isinstance(src, spyserver.SpyServerSource) else "rsp"
        want = rate_for(self.cfg, kind)
        have = float(getattr(src, "want_rate", src.rate))
        if abs(want - have) < 1 or getattr(self, "_rate_restarting", False):
            return
        self._rate_restarting = True
        self.post_log(f"{why[:1].upper() + why[1:]}: restarting the SDR at {want / 1e6:.3f} MS/s", "info")

        def go():
            try:
                self._restart_source()
            finally:
                self._rate_restarting = False
        threading.Thread(target=go, daemon=True).start()

    def _restart_source(self):
        self.stop()
        time.sleep(0.8)
        self.start()

    def stop(self):
        if self.scanner.active and threading.current_thread() is not self.scanner.thread:
            self.scanner.stop()
        self.running = False
        self.modeid.cancel("The receiver stopped during the capture.")
        t = self.thread
        if t:
            t.join(4)
            if not t.is_alive():
                self.thread = None

    def on_id_info(self, rid, info):
        changed = False
        for e in self.heard.values():
            if e["src"] != rid or e.get("mode", "DMR") != "DMR":
                continue
            if info.get("none"):
                if not e.get("info") and not e.get("unknown"):
                    e["unknown"] = True
                    changed = True
            elif e.get("info") != info:
                e["info"] = info
                e["unknown"] = False
                changed = True
        if changed:
            self.emit("heard", sorted(self.heard.values(), key=lambda e: -e["ts"])[:50])

    def on_call_info(self, call, info):
        changed = False
        for e in self.heard.values():
            if e.get("mode") in ("D-STAR", "YSF", "M17") and re.split(r"[/\-.]", e["src"])[0] == call:
                if info.get("none"):
                    if not e.get("info") and not e.get("unknown"):
                        e["unknown"] = True
                        changed = True
                elif e.get("info") != info:
                    e["info"] = info
                    e["unknown"] = False
                    changed = True
        if changed:
            self.emit("heard", sorted(self.heard.values(), key=lambda e: -e["ts"])[:50])

    def on_id_db_ready(self):
        for e in self.heard.values():
            if not e.get("info"):
                if e.get("mode") == "dPMR":
                    continue
                if e.get("mode") in ("D-STAR", "YSF", "M17"):
                    c = re.split(r"[/\-.]", e["src"])[0]
                    e["info"] = self.ids.get_call(c)
                    e["unknown"] = e["info"] is None and self.ids.is_unknown("call:" + c)
                else:
                    e["info"] = self.ids.get(e["src"])
                    e["unknown"] = e["info"] is None and self.ids.is_unknown(e["src"])
        self.emit("heard", sorted(self.heard.values(), key=lambda e: -e["ts"])[:50])

    def calibrate_smeter(self):
        """Set the S-meter constant from the receiver's own noise floor: at full gain on an
        empty channel the noise in the ~10 kHz channel filter is about -130 dBm
        (-174 dBm/Hz + 40 dB bandwidth + ~4 dB noise figure)."""
        if not self.running or not isinstance(self.src, (SoapySource, sdrplay_direct.SDRplayDirect, rtlsdr_direct.RTLSDRSource)):
            return {"ok": False, "error": "Start the receiver with the RSP1B first"}
        if self.scanner.active:
            return {"ok": False, "error": "Stop scanning first, and tune to an empty channel"}
        keep = (self.cfg["agc"], self.cfg["gain"])
        try:
            self.cfg["agc"], self.cfg["gain"] = False, 60.0
            self.pending.put(dict(self.cfg))
            time.sleep(2.0)
            t0 = time.time()
            time.sleep(3.0)
            vals = sorted(v for t, v in list(self.levels) if t >= t0)
            if len(vals) < 10:
                return {"ok": False, "error": "not enough samples - is the receiver running?"}
            noise = vals[len(vals) // 4]              # lower quartile: ignores brief bursts
            spread = vals[int(len(vals) * 0.9)] - noise
            self.src._gr_t = 0
            gr = self.src.gain_reduction()
            k = -130.0 - (noise + gr)
            self.cfg["smeter_k"] = round(k, 1)
            save_cfg(self.cfg)
            res = {"ok": True, "k": round(k, 1), "noise_dbfs": round(noise, 1), "gain_reduction": gr,
                   "busy": spread > 6}
            log(f"S-meter calibrated: {res}")
            return res
        finally:
            self.cfg["agc"], self.cfg["gain"] = keep
            self.pending.put(dict(self.cfg))
            self.push_status()

    def tune(self, freq):
        """Retune without saving settings (used by the scanner)."""
        self.mpt_follow = None
        self.cfg["freq"] = float(freq)
        self.pending.put(dict(self.cfg))
        self.emit("tuned", {"freq": self.cfg["freq"]})

    def update(self, changes, internal=False):
        if "freq" in changes and self.scanner.active and threading.current_thread() is not self.scanner.thread:
            self.scanner.stop("Stopped (manual tune)")
        retune = False
        old_device = self.cfg.get("device")
        for k, v in changes.items():
            if k in DEFAULTS and k not in ("memories", "scan_limits", "lockouts", "chan", "dsd_mode"):
                if k in ("freq", "gain", "ppm", "audio_gain", "rate", "offset", "smeter_k", "squelch", "rtty_baud", "rtty_shift", "lora_bw", "web_radius", "span", "rfp_thresh", "tune_step", "volume", "mpt_base", "mpt_step", "mpt_hang"):
                    v = float(v)
                if k == "squelch":
                    v = max(-150.0, min(-40.0, v))
                if k == "span":
                    v = min(max_span(dict(self.cfg, **{kk: changes[kk] for kk in ("device", "source") if kk in changes}),
                                     self._file_rate()),
                            max(10_000.0, v))
                if k == "volume":
                    v = min(1.5, max(0.0, v))
                if k == "spy_favs":
                    favs, seen = [], set()
                    for f in (v if isinstance(v, list) else [])[:200]:
                        try:
                            host, port = str(f.get("host", "")).strip()[:255], int(f.get("port") or 5555)
                        except (AttributeError, TypeError, ValueError):
                            continue
                        if not host or (host, port) in seen:
                            continue
                        seen.add((host, port))
                        favs.append({"host": host, "port": port, "name": str(f.get("name") or "")[:120],
                                     "device": str(f.get("device") or "")[:40], "rate": float(f.get("rate") or 0),
                                     "min": float(f.get("min") or 0), "max": float(f.get("max") or 0)})
                    v = favs
                if k == "callsign":
                    v = re.sub(r"[^A-Z0-9/-]", "", str(v or "").upper())[:12]
                if k == "tune_step":
                    v = 0.0 if v <= 0 else round(min(1e6, max(0.1, v)), 3)      # 0 = auto, else 0.1 Hz .. 1 MHz
                if k == "gain":
                    v = min(60.0, max(0.0, v))
                if k == "rfp_thresh":
                    v = min(40.0, max(6.0, v))
                if k == "mpt_step":
                    v = v if v in (5000.0, 6250.0, 10000.0, 12500.0, 20000.0, 25000.0) else 12500.0
                if k == "mpt_hang":
                    v = min(15.0, max(0.5, v))
                if k == "mpt_base":
                    v = 0.0 if v < 1e6 else v
                if k == "pocsag_fmt":
                    v = v if v in ("auto", "alpha", "numeric") else "auto"
                if k == "lora_sf":
                    v = int(v) if str(v).isdigit() and 6 <= int(v) <= 12 else 8
                if k == "iq_bits":
                    try:
                        v = int(v)
                    except (TypeError, ValueError):
                        v = 32
                    v = v if v in (8, 16, 32) else 32
                if k == "rx_bits":
                    try:
                        v = int(v)
                    except (TypeError, ValueError):
                        v = 16
                    v = v if v in (8, 16) else 16
                if k == "dmr_bw":
                    try:
                        v = int(round(float(v)))
                    except (TypeError, ValueError):
                        v = 4000
                    v = max(2500, min(6500, v))
                if k == "rx_rate":
                    try:
                        v = int(round(float(v)))        # 0 = Auto; otherwise a specific rate in Hz
                    except (TypeError, ValueError):
                        v = 0
                    v = v if v >= 0 else 0
                if k == "rtty_baud":
                    v = min(300.0, max(10.0, v))
                if k == "rtty_shift":
                    v = min(1000.0, max(50.0, v))
                if k in ("agc", "autostart_dsd", "id_lookup", "fm_wide", "squelch_on", "rtty_rev", "ais_udp", "rec_iq", "web_aprs", "web_ais", "web_mesh", "web_adsb", "web_sonde", "eject_dmg", "rfp_on", "rfp_keep_iq", "bias_tee", "dc_correct", "iq_correct", "dmr_rrc", "dsd_smooth", "mute", "afc", "mpt_follow"):
                    v = bool(v)
                self.cfg[k] = v
                if k in ("freq", "gain", "agc", "ppm"):
                    retune = True
        if "memories" in changes:
            self.cfg["memories"] = changes["memories"]
        if "chan" in changes:
            c = changes["chan"] or {}
            def num(v, lo, hi):
                try:
                    v = int(v)
                    return v if lo <= v <= hi else None
                except (TypeError, ValueError):
                    return None
            self.cfg["chan"] = {"tg": num(c.get("tg"), 1, 16777215), "cc": num(c.get("cc"), 0, 15),
                                "ts": num(c.get("ts"), 1, 2) or 0}
            self.decoder.set_muted(False)
            if self.decoder.running and self.cfg["chan"]["ts"] != self.decoder.started_ts:
                def restart():
                    self.decoder.stop()
                    time.sleep(0.3)
                    self.decoder.start(self.cfg)
                    self.push_status()
                threading.Thread(target=restart, daemon=True).start()
        if "dsd_smooth" in changes and self.decoder.running:
            def restart_smooth():
                self.decoder.stop()
                time.sleep(0.3)
                self.decoder.start(self.cfg)
                self.push_status()
            threading.Thread(target=restart_smooth, daemon=True).start()
        if "bias_tee" in changes and self.running and isinstance(self.src, rtlsdr_direct.RTLSDRSource):
            try:
                self.src.set_bias(self.cfg.get("bias_tee"))
            except Exception as e:
                self.post_log(f"Bias tee: {e}", "warn")
        if ("dc_correct" in changes or "iq_correct" in changes) and self.running and hasattr(self.src, "set_iq_correct"):
            try:
                dc, iq = self.cfg.get("dc_correct", True), self.cfg.get("iq_correct", True)
                self.src.set_iq_correct(dc, iq)
                self.post_log(f"RSP correction: DC-offset {'on' if dc else 'off'}, I/Q-imbalance {'on' if iq else 'off'}", "info")
            except Exception as e:
                self.post_log(f"IQ correction: {e}", "warn")
        if "dsd_mode" in changes:
            m = changes["dsd_mode"] if changes["dsd_mode"] in MODE_ARGS else "dmr"
            old_mode = self.cfg.get("dsd_mode")
            self.cfg["dsd_mode"] = m
            self.auto_sub = None
            self.hunter.reset()
            if m == "wfm" and old_mode != "wfm":
                sp = self.cfg.get("span", 0)        # keep the SDR rate sane for FM broadcast
                if sp < 220_000 or sp > 400_000:
                    self.cfg["span"] = 240_000
            self.decoder.set_muted(False)
            was_on = self.decoder.running or self.decoder.started_mode in SILENT_MODES
            # a mode change can change the sample rate the SDR needs (e.g. wfm/adsb
            # cap or widen the span) - restart the source if so (no-op when unchanged)
            self._rate_check(f"{MODE_NAMES.get(m, m)} mode")
            if m != self.decoder.started_mode and (self.decoder.running or (self.running and (was_on or self.cfg.get("autostart_dsd")))):
                def restart_mode():
                    self.decoder.stop()
                    time.sleep(0.3)
                    self.decoder.start(self.cfg)
                    self.post_log(f"Receive mode: {MODE_NAMES[m]}", "info")
                    self.push_status()
                threading.Thread(target=restart_mode, daemon=True).start()
        if ("device" in changes or "source" in changes) and self.cfg.get("span", 0) > max_span(self.cfg):
            self.cfg["span"] = max_span(self.cfg)            # e.g. an RSP at 5 MHz, then an RTL-SDR (1.5 MHz max)
        if "rx_rate" in changes and self.cfg.get("span", 0) > max_span(self.cfg):
            self.cfg["span"] = max_span(self.cfg)            # a lower forced rate narrows the usable span
        if ("span" in changes or "rx_rate" in changes) and "dsd_mode" not in changes:
            sp = self.cfg["span"]
            rr = self.cfg.get("rx_rate") or 0
            why = (f"rate {rr / 1e6:g} MS/s" if rr else "rate Auto") if "rx_rate" in changes else \
                  (f"span {sp / 1e6:g} MHz" if sp >= 1e6 else f"span {sp / 1e3:g} kHz")
            self._rate_check(why)
        if "scan_limits" in changes:
            lim = []
            for x in changes["scan_limits"] or []:
                try:
                    a, b = float(x["start"]), float(x["stop"])
                    if a > b:
                        a, b = b, a
                    lim.append({"name": str(x.get("name") or "")[:40], "start": a, "stop": b, "on": bool(x.get("on", True))})
                except Exception:
                    pass
            self.cfg["scan_limits"] = lim
        if "lockouts" in changes:
            self.cfg["lockouts"] = sorted({float(f) for f in changes["lockouts"] or []})
        if any(k in changes for k in ("tx_civ_baud", "tx_civ_addr", "tx_civ_port")):
            self._civ_close()                       # reopen with the new CI-V settings on the next poll
            self._civ_last_freq = 0
        if "sstv_radio_dev" in changes and self.sstv_radio_cap is not None:
            try:
                self.sstv_radio_cap.stop()          # device changed -> reopen on the new one
            except Exception:
                pass
            self.sstv_radio_cap = None
        if "sstv_radio_filter" in changes and self.sstv_radio_cap is not None:
            try:
                self.sstv_radio_cap.set_prefilter(self.cfg.get("sstv_radio_filter", "off"))   # live, no reopen
            except Exception:
                pass
        if any(k in changes for k in ("dsd_mode", "sstv_audio_src", "audio_in_src", "sstv_radio_dev")):
            self._radio_audio_sync()                # start/stop radio-audio capture for the current mode
        if not internal:
            save_cfg(self.cfg)
        if any(k in changes for k in ("web_aprs", "web_ais", "web_mesh", "web_adsb", "web_sonde", "web_radius", "aisstream_key", "locator", "callsign")):
            threading.Thread(target=self.webfeeds_apply, daemon=True).start()
        if self.cfg.get("device") != old_device and self.running and isinstance(self.src, (SoapySource, sdrplay_direct.SDRplayDirect, rtlsdr_direct.RTLSDRSource, spyserver.SpyServerSource)):
            self.post_log(f"Switching SDR to {self.cfg.get('device')}…", "info")
            threading.Thread(target=self._restart_source, daemon=True).start()
        if "pocsag_fmt" in changes:
            self.pocsag_reformat()
        if ("freq" in changes or "dsd_mode" in changes) and self.mpt_follow:
            self.mpt_follow = None                  # a manual retune / mode change ends call following
        if any(k in changes for k in ("mpt_base", "mpt_step", "freq", "dsd_mode")):
            self._mpt_push(force=True)
        if "mesh_channels" in changes:
            self.mesh_chans = meshcore.make_channels(str(self.cfg.get("mesh_channels", "")).split(","))
        if "freedv_mode" in changes and self.cfg.get("dsd_mode") == "freedv" and self.decoder.running:
            self.decoder.stop()
            time.sleep(0.2)
            self.decoder.start(self.cfg)
        if "wsjtx_path" in changes:
            threading.Thread(target=lambda: self.digi.set_bin(self.cfg.get("wsjtx_path", "")), daemon=True).start()
        if "audio_out" in changes and self.decoder.running:
            threading.Thread(target=self.decoder.apply_output, args=(self.cfg["audio_out"],), daemon=True).start()
        if retune:
            self.pending.put(dict(self.cfg))
        self.push_status()

    def set_recording(self, on):
        if on and self.wav is None and self.iqw is None and self.cfg.get("rec_iq") and self.iq_file is None:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            rate = int(self.demod_fs1)
            self.wav_path = RECORD_DIR / f"IQ_{self.cfg['freq']:.0f}Hz_{time.strftime('%Y%m%d_%H%M%S')}_{rate // 1000}k.wav"
            self.iqw = IQWavWriter(self.wav_path, rate, bits=self.cfg.get("iq_bits", 32))
            try:   # level calibration so the S-meter reads the same when the file is played back
                src = self.src
                k = getattr(src, "smeter_k", None)
                k = self.cfg.get("smeter_k", -124.0) if k is None else k
                meta = {"center_hz": self.cfg["freq"], "rate": rate, "mode": self.cfg.get("dsd_mode"),
                        "dbm_offset": (src.gain_reduction() if src else 0.0) + k, "started": time.time()}
                self.wav_path.with_suffix(".json").write_text(json.dumps(meta))
            except Exception:
                pass
            self.post_log(f"Recording IQ ({rate / 1000:.0f} kHz wide, {rate * 8 / 1e6:.1f} MB/s) to {self.wav_path}", "info")
            self.push_status()
            return
        if not on and self.iqw is not None:
            w, self.iqw = self.iqw, None
            w.close()
            self.post_log(f"Saved {self.wav_path}", "info")
            self.push_status()
            return
        if on and self.wav is None:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            tag = re.sub(r"[^A-Z0-9]", "", str(self.cfg.get("dsd_mode", "dmr")).upper()) or "DMR"
            self.wav_path = RECORD_DIR / f"{tag}_{self.cfg['freq']/1e6:.5f}MHz_{time.strftime('%Y%m%d_%H%M%S')}.wav"
            w = wave.open(str(self.wav_path), "wb")
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(AUDIO_RATE)
            self.rec_pre = collections.deque()
            self.rec_waiting = False
            self.wav = w
            gated = self.cfg.get("squelch_on", True) and self.cfg.get("dsd_mode") in SQL_GATED
            self.post_log(f"Recording audio to {self.wav_path}" +
                          (" – only while the squelch is open (set SQL to Off to record everything)" if gated else ""), "info")
        elif not on and self.wav is not None:
            w, self.wav = self.wav, None
            w.close()
            self.post_log(f"Saved {self.wav_path}", "info")
        self.push_status()

    # ---- recordings: list / play back through the decoder / delete
    def recordings(self):
        out = []
        try:
            files = sorted(RECORD_DIR.glob("*.wav"), key=lambda f: -f.stat().st_mtime)[:200]
        except Exception:
            files = []
        for f in files:
            try:
                rate, ch, bits, tag, _, frames = read_iq_header(f)
                if ch == 2:                                   # IQ recording
                    out.append({"name": f.name, "size": f.stat().st_size, "dur": round(frames / rate, 1), "kind": "iq",
                                "mode": None, "freq": iq_center(f.name), "rate": rate,
                                "when": time.strftime("%d/%m %H:%M:%S", time.localtime(f.stat().st_mtime))})
                    continue
                dur = frames / rate
                m = re.match(r"([A-Z0-9]+)_(\d+\.(\d+))MHz_(\d{8})_(\d{6})", f.name)
                # files from before the mode was stored in the name ("DMR_<4 decimals>") could be any mode
                mode = None if (not m or (m.group(1) == "DMR" and len(m.group(3)) == 4)) else m.group(1).lower()
                mode = {"dstar": "dstar", "ysf": "ysf"}.get(mode, mode)
                out.append({"name": f.name, "size": f.stat().st_size, "dur": round(dur, 1),
                            "mode": mode if mode in MODE_ARGS else None,
                            "freq": float(m.group(2)) * 1e6 if m else None,
                            "when": f"{m.group(4)[6:8]}/{m.group(4)[4:6]} {m.group(5)[:2]}:{m.group(5)[2:4]}:{m.group(5)[4:]}" if m else
                                    time.strftime("%d/%m %H:%M:%S", time.localtime(f.stat().st_mtime))})
            except Exception:
                continue
        return out

    def _rec_path(self, name):
        name = str(name or "")
        if "/" in name or ".." in name or not name.endswith(".wav"):
            return None
        f = RECORD_DIR / name
        return f if f.is_file() else None

    def play(self, name):
        f = self._rec_path(name)
        if not f:
            return {"ok": False, "error": "recording not found"}
        if self.wav is not None and self.wav_path and self.wav_path.name == name:
            return {"ok": False, "error": "that file is still being recorded"}
        self.stop_play()
        info = next((r for r in self.recordings() if r["name"] == name), None)
        if info and info.get("kind") == "iq":
            return self.play_iq(f, info)
        mode = (info or {}).get("mode") or self.cfg.get("dsd_mode", "dmr")   # unknown: use the current mode
        if mode in SILENT_MODES:
            mode = "fm"
        if self.sink is None:
            self.sink = TCPSink(DSD_PORT)
        if mode != self.cfg.get("dsd_mode"):
            self.cfg["dsd_mode"] = mode
            self.decoder.stop()
            time.sleep(0.3)
        if not self.decoder.running:
            self.decoder.start(self.cfg)
            time.sleep(1.0)                       # let DSD-FME / the player connect
        self.play_stop.clear()
        self.playing = {"name": name, "pos": 0.0, "dur": info["dur"] if info else 0.0, "mode": mode}
        threading.Thread(target=self._play_thread, args=(f,), daemon=True).start()
        self.push_status()
        return {"ok": True, "mode": mode}

    def play_iq(self, f, info):
        """Run the whole receiver on an IQ recording instead of the SDR."""
        if self.iqw is not None:
            return {"ok": False, "error": "stop the IQ recording first"}
        center = info.get("freq")
        if not center:
            return {"ok": False, "error": "the file name does not say its centre frequency (…_<Hz>Hz…)"}
        try:
            FileSource(f, center).close()
        except Exception as e:
            return {"ok": False, "error": str(e)}
        if self.wav is not None:
            self.set_recording(False)
        self.stop()
        self.iq_file = f
        if abs(self.cfg["freq"] - center) > info["rate"] * 0.45:
            self.cfg["freq"] = center
        self.playing = {"name": f.name, "pos": 0.0, "dur": info["dur"], "mode": "iq"}
        self.start()
        self.push_status()
        return {"ok": True, "mode": "iq"}

    def _play_thread(self, f):
        try:
            with wave.open(str(f)) as w:
                rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
                if width != 2:
                    raise ValueError("only 16-bit WAV files can be played")
                blk = rate // 10
                t0 = time.time()
                done = 0
                last_push = 0.0
                while not self.play_stop.is_set():
                    raw = w.readframes(blk)
                    if not raw:
                        break
                    a = np.frombuffer(raw, np.int16)
                    if ch > 1:
                        a = a.reshape(-1, ch)[:, 0]
                    if rate != AUDIO_RATE:
                        a = np.interp(np.arange(0, len(a), rate / AUDIO_RATE), np.arange(len(a)), a).astype(np.int16)
                    if self.sink:
                        self.sink.write(np.ascontiguousarray(a))
                    done += blk
                    self.playing["pos"] = round(done / rate, 1)
                    lag = t0 + done / rate - time.time()     # real time, so the decoder sees normal timing
                    if lag > 0:
                        time.sleep(lag)
                    if time.time() - last_push > 0.5:
                        last_push = time.time()
                        self.emit("playback", self.playing)
        except Exception as e:
            self.post_log(f"Playback failed: {e}", "warn")
        finally:
            self.playing = None
            self.emit("playback", None)
            if not self.running and not self.play_stop.is_set():
                self.decoder.stop()       # receiver is off: nothing else would feed the decoder
            self.push_status()

    def stop_play(self):
        if self.iq_file is not None:            # IQ playback: stop the receiver that is reading the file
            self.stop()
            return
        if self.playing is not None:
            self.play_stop.set()
            for _ in range(30):
                if self.playing is None:
                    break
                time.sleep(0.05)

    def delete_recording(self, name):
        f = self._rec_path(name)
        if not f:
            return {"ok": False, "error": "recording not found"}
        if self.playing and self.playing["name"] == name:
            self.stop_play()
        if self.wav is not None and self.wav_path and self.wav_path.name == name:
            return {"ok": False, "error": "that file is still being recorded"}
        f.unlink()
        try:
            f.with_suffix(".json").unlink()
        except Exception:
            pass
        return {"ok": True}

    def _run(self):
        cfg = dict(self.cfg)
        try:
            if self.iq_file is not None:
                self.src = FileSource(self.iq_file, iq_center(self.iq_file.name) or cfg["freq"])
            else:
                if cfg["source"] != "demo":
                    try:
                        self.sdr_devices()          # note every RSP before one is opened (an open one is hidden)
                    except Exception:
                        pass
                self.src = DemoSource(cfg) if cfg["source"] == "demo" else open_source(cfg)
        except Exception as e:
            self.running = False
            self.src = None
            self.status_msg = f"Could not open SDR: {e}"
            hint = "  (check the SDRplay API service and SoapySDRPlay3; or try Demo source)"
            if IS_WIN:
                hint = ("  (install the SDRplay API from sdrplay.com, check the 'SDRplay API Service' is running and that "
                        "no other program is using the RSP; or try Demo source)")
            try:
                import SoapySDR
                mods = SoapySDR.listModules()
                if not any("sdrplay" in m.lower() for m in mods):
                    hint = f"  - this Python ({sys.executable}) has no SDRplay SoapySDR module. Modules found: {mods or 'none'}"
            except Exception:
                pass
            if sdr_kind(cfg) == "spy":
                self.status_msg = f"Could not connect to the SpyServer: {e}"
                hint = ("  (the server may be off-line, full, or blocking new users; pick another in "
                        "Settings › SDR device › 🌐 SpyServer)")
            log(self.status_msg + hint)
            self.post_log(self.status_msg + hint, "warn")
            self.push_status()
            return
        try:
            if isinstance(self.src, FileSource):
                # the file is the band around its centre: tuning just moves the software mixer
                self.hw_center = self.src.center
                demod = DMRDemod(self.src.rate, cfg["freq"] - self.src.center, cfg["audio_gain"])
            else:
                hw = float(round(cfg["freq"] - tune_offset(cfg)))   # whole hertz; the mixer takes the fraction
                self.src.set_center(hw)
                self.hw_center = hw
                demod = DMRDemod(self.src.rate, cfg["freq"] - hw, cfg["audio_gain"])
            self.post_log(f"{self.src.name}: {self.src.rate/1e3:.0f} kS/s, decimating {demod.d1}x{demod.d2} to 48 kHz", "info")
            if self.sink is None:
                self.sink = TCPSink(DSD_PORT)
            if cfg.get("autostart_dsd") and not self.decoder.running:
                self.decoder.start(cfg)
            self.status_msg = "Receiving"
            self.push_status()
            nfft = 1024
            win = np.blackman(nfft).astype(np.float32)
            avg = None
            last_spec = 0.0
            wide_buf = np.zeros(0, np.complex64)
            disp_buf = np.zeros(0, np.complex64)     # display spectrum (zoomed spans need longer FFTs)
            raw_buf = np.zeros(0, np.complex64)      # undecimated samples, for spans wider than 150 kHz
            wins = {}
            last_data = time.time()
            # Retuning runs on its own thread: SDRplay's setFrequency blocks until the
            # stream acknowledges the change, so it must never stall the sample reader.
            self.applied_freq = cfg["freq"]
            self.tuned_at = time.time()
            tuner = threading.Thread(target=self._tuner, args=(demod, cfg), daemon=True)
            tuner.start()
            seen_tune = self.tuned_at
            sql_open, sql_last = False, 0.0
            rtty_params = None
            digi_sent = 0.0
            lora_params = None
            self.rfp.reset()
            while self.running:
                if self.tuned_at != seen_tune:
                    seen_tune = self.tuned_at
                    if self.iqw is not None:
                        self.set_recording(False)
                        self.post_log("IQ recording stopped: the frequency changed", "info")
                    self.digi.reset()
                    lora_params = None
                    self.rfp.reset()          # new channel: wait for it to go quiet before the next key-up
                    self.mptdec.reset()
                    self.fmbc = None
                    if self.modeid.want:
                        self.modeid.cancel("The frequency changed during the capture – analyse again.")
                    wide_buf = np.zeros(0, np.complex64)
                    avg = None
                cur_freq = self.applied_freq
                x = self.src.read()
                if x is None and getattr(self.src, "eof", False):
                    self.status_msg = "IQ playback finished"
                    break
                if self.iq_file is not None and self.playing is not None:
                    self.playing["pos"] = round(self.src.pos / self.src.rate, 1)
                    if time.time() - self.play_push > 0.5:
                        self.play_push = time.time()
                        self.emit("playback", self.playing)
                if x is None:
                    if time.time() - last_data > 5:
                        raise RuntimeError("no samples from the SDR for 5 s (stream stalled). Press Start to retry; if it persists, replug the RSP1B.")
                    continue
                last_data = time.time()
                t_proc0 = time.perf_counter()
                if self.cfg.get("rx_bits", 16) == 8 and x is not None and len(x):
                    # Emulate an 8-bit front end: quantise the input to 256 levels across
                    # full scale (samples arrive normalised to +/-1). This cuts dynamic
                    # range to ~48 dB; it does not reduce CPU (the DSP stays 32-bit float).
                    xr = np.round(np.clip(x.real, -1.0, 1.0) * 128.0) * (1.0 / 128.0)
                    xi = np.round(np.clip(x.imag, -1.0, 1.0) * 128.0) * (1.0 / 128.0)
                    x = (xr + 1j * xi).astype(np.complex64)
                mode = self.cfg.get("dsd_mode")
                # when the receive audio comes from the radio's USB sound card, the radio-audio
                # capture thread feeds these decoders instead of the SDR path
                radio_audio = (self._radio_audio_src() == "radio" and mode in self.RADIO_AUDIO_MODES)
                fm = mode in ANALOG_MODES or mode in ("aprs",) + DIGI_MODES     # analog: squelch applies (not FreeDV: it has its own)
                dmode = "digi" if mode in DIGI_MODES + ("freedv",) else mode
                demod.set_mode(dmode if dmode in ANALOG_MODES else "fm")
                emode = self.auto_sub if mode == "auto" and self.auto_sub else mode
                if mode == "mpt1327":                   # FFSK control channel: narrow; traffic channel: FM voice
                    demod.set_bandwidth(NARROW_BW if self.mpt_follow else 4500.0)
                elif emode == "dmr":                    # DMR: user-tunable channel filter + optional RRC matched filter
                    demod.set_bandwidth(float(max(2500, min(6500, int(self.cfg.get("dmr_bw", 4000) or 4000)))))
                elif dmode == "sstv":                   # SSTV: SSB by default, or FM (wider channel + discriminator)
                    fm = bool(self.cfg.get("sstv_sdr_fm"))
                    demod.sstv_fm = fm
                    demod.set_bandwidth(12000.0 if fm else MODE_BW["sstv"])
                else:
                    demod.set_bandwidth(MODE_BW.get(dmode) or DIGI_BW.get(emode) or (FM_WIDE_BW if mode == "fm" and self.cfg.get("fm_wide") else NARROW_BW))
                demod.set_rrc(4800 if (emode == "dmr" and self.cfg.get("dmr_rrc")) else 0)
                pcm = demod.process(x)
                # squelch (FM mode): compare this block's channel level, in dBm, with the squelch level
                ch = demod.last_chan
                blk = float(10 * np.log10(np.mean(np.abs(ch) ** 2) + 1e-12)) if len(ch) else -120.0
                k_ = getattr(self.src, "smeter_k", None)
                k_ = self.cfg.get("smeter_k", -124.0) if k_ is None else k_
                blk_dbm = blk + self.src.gain_reduction() + k_
                sq = float(self.cfg.get("squelch", -120.0))
                if blk_dbm >= sq:
                    sql_open, sql_last = True, last_data
                elif sql_open and (blk_dbm < sq - 2.0) and last_data - sql_last > 0.25:
                    sql_open = False      # 2 dB hysteresis + 250 ms hang stops chattering
                elif blk_dbm >= sq - 2.0:
                    sql_last = last_data
                self.sql_open = sql_open
                if mode in VOICE_DIGI and self.decoder.running:
                    self._digital_assist(demod, pcm, last_data, mode)
                elif mode != "aprs" and demod.afc:          # left a mode with AFC: back to the plain tuning
                    self.afc_hz = 0.0
                    demod.set_afc(0.0)
                if self.modeid.want:
                    self.modeid.feed(demod.last_wide, demod.fs1, cur_freq, self.src.gain_reduction() + k_, demod.afc)
                if self.cfg.get("rfp_on"):
                    self.rfp.keep_iq = bool(self.cfg.get("rfp_keep_iq", True))
                    self.rfp.feed(demod.last_wide, demod.fs1, cur_freq, float(self.cfg.get("rfp_thresh", 12.0)),
                                  {"mode": mode, "dbm_k": self.src.gain_reduction() + k_,
                                   "agc": bool(self.cfg.get("agc")) and not isinstance(self.src, (DemoSource, FileSource))})
                if mode == "cw":
                    self._decoded("cw", self.cwdec.feed(demod.last_cw))
                elif mode == "rtty":
                    rp = (float(self.cfg.get("rtty_baud", 45.45)), float(self.cfg.get("rtty_shift", 170.0)),
                          bool(self.cfg.get("rtty_rev")))
                    if rp != rtty_params:
                        rtty_params = rp
                        self.rttydec = RTTYDecoder(*rp)
                        demod.set_rtty_shift(rp[1])
                    self._decoded("rtty", self.rttydec.feed(demod.last_rtty, demod.last_rtty_in, 2 * MODE_BW["rtty"]))
                elif mode == "sstv":
                    if self.sstv_force is not None:
                        fc, self.sstv_force = self.sstv_force, None
                        if fc == "cancel":
                            self.sstv.reset()
                            self.emit("sstv", {"type": "status", "text": self.sstv.status})
                        else:
                            self._sstv_events(self.sstv.start_manual(fc))
                    if not radio_audio:                                  # radio-audio path feeds the decoder itself
                        self._sstv_events(self.sstv.feed(demod.last_sstv))
                elif mode == "ais":
                    if self.aisdec is None or self.aisdec.fs_in != demod.fs1:
                        self.aisdec = aislib.AISDecoder(demod.fs1)
                    for ch, bits in self.aisdec.feed(demod.last_wide, cur_freq):
                        self._ais_msg(ch, bits)
                elif mode == "adsb":
                    if self.adsbdec is None or self.adsbdec.fs != float(self.src.rate):
                        self.adsbdec = adsblib.ADSBDemod(self.src.rate)
                        self.adsbtrk = adsblib.ADSBTracker(webfeeds.loc_to_latlon(self.cfg.get("locator", "")))
                        self.adsbdec.known = self.adsbtrk.known
                    self.air_samples += len(x)
                    for frame, res, lvl in self.adsbdec.feed(x):
                        self.air_frames += 1
                        u = self.adsbtrk.handle(frame, res, lvl)
                        if u:
                            self._air_update(u, "adsb")
                    self._air_flush()
                elif mode == "acars":
                    if self.acarsdec is None or self.acarsdec.fs_in != demod.fs1:
                        self.acarsdec = acarslib.ACARSDecoder(demod.fs1)
                    for mhz, blk in self.acarsdec.feed(demod.last_wide, cur_freq):
                        self._acars_msg(mhz, blk)
                    self._air_flush()
                elif mode == "tetra":
                    if self.tetradec is None or self.tetradec.fs_in != demod.fs1:
                        self.tetradec = tetralib.TetraChannel(demod.fs1)
                    td = self.tetradec.demod
                    _dbm = (td.level or -150) + self.src.gain_reduction() + k_
                    for info in self.tetradec.feed(demod.last_wide):
                        if "sysinfo" in info or "traffic" in info or "activity" in info:
                            self._tetra_event(info, cur_freq, _dbm)
                        else:
                            self._tetra_sync(info, cur_freq, _dbm)
                    if last_data - self.tetra_stat_t > 1.0 and td.level is not None:
                        self.tetra_stat_t = last_data
                        self.emit("tetra_stat", {"freq": cur_freq, "dbm": round(td.level + self.src.gain_reduction() + k_, 1),
                                                 "quality": round(td.quality, 2), "freq_err": round(td.freq_err),
                                                 "locked": last_data - td.last_sync < 3.0, "syncs": td.sync_count})
                elif mode == "sonde":
                    if self.sondedec is None or self.sondedec.fs_in != demod.fs1:
                        self.sondedec = radiosonde.RadiosondeDecoder(demod.fs1)
                    self.sonde_dbm = round((self.sondedec.level or -150) + self.src.gain_reduction() + k_, 1)
                    for sd in self.sondedec.feed(demod.last_wide):
                        self._sonde_update(sd, cur_freq)
                    self._sonde_flush(last_data)
                elif mode == "mpt1327":
                    pcm = self._mpt_feed(pcm, demod, cur_freq, last_data, sql_open)
                elif mode == "pocsag":
                    if self.pocdec is None or self.pocdec.fs_in != demod.fs1:
                        self.pocdec = pocsag.POCSAGDecoder(demod.fs1)
                    for m in self.pocdec.feed(demod.last_wide):
                        self._pocsag_msg(m, cur_freq)
                    if self.poc_dirty and time.time() - self.poc_saved > 30:
                        self._pocsag_save()
                elif mode == "meshcore":
                    lp = (demod.fs1, float(self.cfg.get("lora_bw", 62500)), int(self.cfg.get("lora_sf", 8)), cur_freq)
                    if lp != lora_params:
                        lora_params = lp
                        self.lora.set_params(*lp)
                    for fr in self.lora.feed(demod.last_wide):
                        self._mesh_frame(fr)
                elif mode in DIGI_MODES:
                    if not radio_audio:                   # radio-audio capture feeds digi itself
                        self.digi.feed(mode, demod.last_digi, time.time(), cur_freq)
                    if last_data - digi_sent > 1.0:
                        digi_sent = last_data
                        self.emit("digi_status", self.digi.status)
                elif mode == "aprs":
                    if not radio_audio:                   # radio-audio capture feeds AFSK itself
                        self._aprs_afc(demod, pcm)
                        for fr in self.afsk.feed(pcm.astype(np.float32)):
                            self._aprs_frame(fr)
                elif mode == "wfm":
                    try:
                        if self.fmbc is None or abs(self.fmbc.fs - demod.fs1) > 1:
                            self.fmbc = fmbc.FMBroadcast(demod.fs1)
                        pcm = self.fmbc.process(demod.last_wide)
                        if last_data - self.fm_evt_t > 0.5:
                            self.fm_evt_t = last_data
                            self._fm_event(cur_freq, self.src.gain_reduction() + k_)
                    except Exception as e:
                        if not getattr(self, "_fm_warned", False):
                            self.post_log(f"FM broadcast decode error (keeping narrow FM audio): {e}", "warn")
                            self._fm_warned = True
                        # pcm keeps demod's narrowband FM output; the receiver stays alive
                if fm and self.cfg.get("squelch_on", True) and not sql_open:
                    pcm = np.zeros_like(pcm)
                if self.playing is None:            # during playback the recording feeds the decoder instead
                    self.sink.write(pcm)
                if self.wav is not None and self.playing is None:
                    try:
                        if self.cfg.get("squelch_on", True) and mode in SQL_GATED and not sql_open:
                            pre = self.rec_pre                  # squelch closed: keep only a short pre-roll
                            pre.append(pcm.copy())
                            while sum(len(b) for b in pre) > REC_PREROLL * AUDIO_RATE + len(pcm):
                                pre.popleft()
                            self.rec_waiting = True
                        else:
                            while self.rec_pre:
                                self.wav.writeframes(self.rec_pre.popleft().tobytes())
                            self.wav.writeframes(pcm.tobytes())
                            self.rec_waiting = False
                    except Exception:
                        pass
                    if self.rec_waiting != getattr(self, "_rec_waiting_shown", None):
                        self._rec_waiting_shown = self.rec_waiting
                        self.push_status()
                if self.iqw is not None:
                    try:
                        self.iqw.write(demod.last_wide)
                    except Exception as e:
                        self.post_log(f"IQ recording failed: {e}", "warn")
                        self.set_recording(False)
                self.demod_fs1 = demod.fs1
                wide_buf = np.concatenate((wide_buf, demod.last_wide))[-nfft:]
                span = min(float(self.cfg.get("span", 150_000)), 0.9 * float(self.src.rate))
                wide = span > 0.8 * demod.fs1          # wider than the decimated band: use the raw samples
                if wide:
                    raw_buf = x[-4096:] if len(x) >= 4096 else np.concatenate((raw_buf, x))[-4096:]
                else:
                    dn = int(min(8192, max(1024, 2 ** np.ceil(np.log2(1024 * demod.fs1 / span)))))
                    disp_buf = np.concatenate((disp_buf, demod.last_wide))[-dn:]
                now = time.time()
                self._heard_tick(now)
                if now - last_spec >= 0.06 and len(wide_buf) == nfft:
                    last_spec = now
                    # DSP load: fraction of real time spent processing since the last update
                    _cpu_t0 = getattr(self, "_cpu_t0", None)
                    if _cpu_t0 is not None:
                        wall = now - _cpu_t0
                        if wall > 0:
                            inst = min(2.0, self._proc_accum / wall)
                            self.cpu_load = 0.6 * self.cpu_load + 0.4 * inst
                    self._cpu_t0 = now
                    self._proc_accum = 0.0
                    sp = np.fft.fftshift(np.fft.fft(wide_buf * win))
                    p = 20 * np.log10(np.abs(sp) / nfft + 1e-12)
                    self.scan_frames.append((now, cur_freq, p.astype(np.float32), demod.fs1))
                    # display: crop the chosen span around the tuned frequency, ~1024 points
                    if wide and len(raw_buf) == 4096:
                        fs_d, buf_d, off_d = float(self.src.rate), raw_buf, float(getattr(demod, "offset", 0.0))
                    elif not wide and len(disp_buf) == dn:
                        fs_d, buf_d, off_d = float(demod.fs1), disp_buf, 0.0
                    else:
                        fs_d, buf_d, off_d = float(demod.fs1), wide_buf, 0.0
                    nd = len(buf_d)
                    w = wins.get(nd)
                    if w is None:
                        w = wins[nd] = np.blackman(nd).astype(np.float32)
                    pd = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(buf_d * w))) / nd + 1e-12)
                    c = nd / 2 + off_d / fs_d * nd
                    half = span / 2 / fs_d * nd
                    idx = np.arange(int(np.floor(c - half)), int(np.ceil(c + half)))
                    vals = np.where((idx >= 0) & (idx < nd), pd[np.clip(idx, 0, nd - 1)], -150.0)
                    if len(vals) > 1100:                          # max-hold down to ~1024 points
                        g = int(np.ceil(len(vals) / 1024))
                        vals = vals[: len(vals) // g * g].reshape(-1, g).max(axis=1)
                    p_disp = vals
                    avg = p_disp if avg is None or len(avg) != len(p_disp) else 0.6 * avg + 0.4 * p_disp
                    ch = demod.last_chan
                    lvl = float(10 * np.log10(np.mean(np.abs(ch) ** 2) + 1e-12)) if len(ch) else -120.0
                    src = self.src
                    k = getattr(src, "smeter_k", None)
                    k = self.cfg.get("smeter_k", -124.0) if k is None else k
                    dbm = lvl + (src.gain_reduction() if src else 0.0) + k
                    self.last_dbm = round(dbm, 1)
                    self.levels.append((now, lvl))
                    self.emit("spec", {
                        "dbm": round(dbm, 1),
                        "s": s_units(dbm),
                        "db": np.round(avg, 1).tolist(),
                        "span": span,
                        "freq": cur_freq,
                        "level": round(lvl, 1),
                        "sql": self.sql_open,
                        "cpu": round(self.cpu_load * 100),
                    })
                self._proc_accum = getattr(self, "_proc_accum", 0.0) + (time.perf_counter() - t_proc0)
        except Exception as e:
            self.status_msg = f"Error: {e}"
            self.post_log(self.status_msg, "warn")
        finally:
            if self.src:
                try:
                    self.src.close(release=not self.quitting) if isinstance(self.src, (SoapySource, sdrplay_direct.SDRplayDirect, rtlsdr_direct.RTLSDRSource, spyserver.SpyServerSource)) else self.src.close()
                except Exception:
                    pass
            self.src = None
            self.decoder.stop()
            if self.wav is not None:
                self.set_recording(False)
            self.running = False
            if self.iq_file is not None:
                self.iq_file = None
                self.playing = None
                self.emit("playback", None)
            if not self.status_msg.startswith(("Error", "Could", "IQ playback")):
                self.status_msg = "Stopped"
            self.push_status()

    def _tuner(self, demod, cfg):
        applied = (cfg["agc"], cfg["gain"], cfg["ppm"])
        while self.running:
            try:
                c = self.pending.get(timeout=0.2)
            except queue.Empty:
                continue
            try:                      # only the most recent request matters
                while True:
                    c = self.pending.get_nowait()
            except queue.Empty:
                pass
            src = self.src
            if src is None:
                break
            try:
                hw = getattr(self, "hw_center", None)
                if isinstance(src, FileSource):
                    off = c["freq"] - src.center
                    if abs(off) < src.rate * 0.45:
                        demod.set_offset(off)
                    else:
                        self.post_log(f"{c['freq'] / 1e6:.5f} MHz is outside the IQ recording "
                                      f"({(src.center - src.rate / 2) / 1e6:.4f}–{(src.center + src.rate / 2) / 1e6:.4f} MHz)", "warn")
                elif c.get("dsd_mode") in FINE_MODES and hw is not None and abs(c["freq"] - tune_offset(self.cfg) - hw) <= 60_000:
                    demod.set_offset(c["freq"] - hw)          # fine tuning: just move the software mixer
                elif c.get("_soft") and hw is not None and 25_000 < abs(c["freq"] - hw) < 0.42 * src.rate:
                    demod.set_offset(c["freq"] - hw)          # MPT1327 call following: inside the band, no SDR retune
                else:
                    hw = float(round(c["freq"] - tune_offset(self.cfg)))
                    src.set_center(hw)
                    self.hw_center = hw
                    demod.set_offset(c["freq"] - hw)
                if (c["agc"], c["gain"], c["ppm"]) != applied:
                    applied = (c["agc"], c["gain"], c["ppm"])
                    src.set_gain(c["agc"], c["gain"])
                    src.set_ppm(c["ppm"])
                demod.gain = c["audio_gain"]
                if c["freq"] != self.applied_freq:
                    self.afc_hz = 0.0                 # new channel: AFC starts again
                    demod.set_afc(0.0)
                    if self.auto_sub:                 # Auto: look for every mode again on the new channel
                        self._switch_auto(None, time.time())
            except Exception as e:
                log(f"retune failed: {e}")
            self.applied_freq = c["freq"]
            self.tuned_at = time.time()

    def shutdown(self):
        self.quitting = True
        self.decoder.stop()                 # audio stops straight away
        try:
            self.scanner.stop()
        except Exception:
            pass
        self.stop()
        try:
            self._tetra_save()
        except Exception:
            pass
        if self.thread is None or not self.thread.is_alive():
            src = self.src
            if src is not None:
                try:
                    src.close(release=False) if isinstance(src, (SoapySource, sdrplay_direct.SDRplayDirect, rtlsdr_direct.RTLSDRSource, spyserver.SpyServerSource)) else src.close()
                except Exception:
                    pass
        if self.sink:
            self.sink.close()
        self.decoder.stop_pulse()


# ------------------------------------------------------------------ HTTP
def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("#")[0] in ("/help", "/help.html"):
                body = (HERE / "help.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path in ("/", "/index.html"):
                body = (HERE / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")         # an updated window is picked up at once
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                self._json(app.status())
            elif self.path == "/api/modeid":
                self._json({"last": app.modeid.last, "busy": app.modeid.busy or bool(app.modeid.want)})
            elif self.path == "/api/recordings":
                self._json({"files": app.recordings(), "dir": str(RECORD_DIR), "playing": app.playing})
            elif self.path == "/api/sstv_list":
                self._json(app.sstv_list())
            elif self.path == "/api/sstv_tx_check":
                self._json(app.sstv_tx_check())
            elif self.path == "/api/sstv_tx_status":
                self._json(app.sstv_tx.state)
            elif self.path.startswith("/sstv/"):
                from urllib.parse import unquote
                name = unquote(self.path[6:])
                f = app.sstv_dir / name
                if "/" in name or ".." in name or not name.endswith(".png") or not f.is_file():
                    return self._json({"error": "not found"}, 404)
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/spyservers"):
                try:
                    home = webfeeds.loc_to_latlon(app.cfg.get("locator", ""))
                    lat, lon = (home if home else (None, None))
                    return self._json({"ok": True, "servers": spyserver.directory(lat, lon), "home": bool(home)})
                except Exception as e:
                    return self._json({"ok": False, "error": f"Could not load the SpyServer directory: {e}", "servers": []})
            elif self.path == "/api/sdr_devices":
                self._json(app.sdr_devices())
            elif self.path == "/api/audio_devices":
                self._json({"sinks": app.decoder.sinks(), "current": app.cfg.get("audio_out", "")})
            elif self.path == "/api/audio_inputs":
                try:
                    ins = [{"id": str(i), "name": n} for i, n in sstv_rxaudio.list_audio_in()]
                except Exception as e:
                    ins = []
                active = ""
                cap = getattr(app, "sstv_radio_cap", None)
                if cap is not None:
                    try:
                        import sounddevice as sd
                        di, dn = sstv_rxaudio.find_audio_in(app.cfg.get("sstv_radio_dev", ""))
                        active = f"{di}: {dn}"
                    except Exception:
                        active = ""
                self._json({"inputs": ins, "current": app.cfg.get("sstv_radio_dev", ""), "active": active})
            elif self.path.startswith("/api/lookup?id="):
                rid = self.path.split("=", 1)[1].upper()
                if rid.isdigit():
                    get, unk = (lambda: app.ids.get(rid)), (lambda: app.ids.is_unknown(rid))
                elif re.fullmatch(r"[A-Z0-9]{3,8}", rid):
                    get, unk = (lambda: app.ids.get_call(rid)), (lambda: app.ids.is_unknown("call:" + rid))
                else:
                    return self._json({"error": "bad id"}, 400)
                info = get()
                for _ in range(40):
                    if info is not None or unk():
                        break
                    time.sleep(0.25)
                    info = get()
                rid_unknown = unk()
                self._json({"id": rid, "info": info, "unknown": rid_unknown, "api_ok": app.ids.api_ok})
            elif self.path.startswith("/api/rfp/"):
                return self._rfp_get()
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                q = app.subscribe()
                try:
                    self.wfile.write(f"data: {json.dumps({'type': 'status', 'data': app.status()})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'heard', 'data': sorted(app.heard.values(), key=lambda e: -e['ts'])[:50]})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'decode_all', 'data': app.decode_text})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'webfeeds', 'data': {k: f.status for k, f in getattr(app, 'feeds', {}).items()}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'pocsag_all', 'data': {'msgs': list(app.poc_msgs)[-500:]}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'mpt_all', 'data': {'msgs': list(app.mpt_msgs)[-500:], 'state': app.mpt_state()}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'air_all', 'data': {'aircraft': list(app.aircraft.values()), 'acars': list(app.acars_msgs)[-300:]}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'tetra_all', 'data': {'cells': list(app.tetra_cells.values())}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'sonde_all', 'data': {'sondes': list(app.sondes.values())}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'ais_all', 'data': {'ships': list(app.ships.values()), 'log': list(app.ais_log)[-100:]}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'mesh_all', 'data': {'nodes': list(app.mesh_nodes.values()), 'msgs': list(app.mesh_msgs)[-150:], 'packets': list(app.mesh_pkts)[-100:]}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'digi_all', 'data': {'history': app.digi.history, 'bands': DIGI_BANDS, 'bin': str(app.digi.bin or '')}})}\n\n".encode())
                    self.wfile.write(f"data: {json.dumps({'type': 'aprs_all', 'data': {'stations': list(app.aprs_stations.values()), 'packets': list(app.aprs_packets)[-100:]}})}\n\n".encode())
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=5)
                            self.wfile.write(f"data: {msg}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    app.unsubscribe(q)
            else:
                self.send_error(404)

        def _rfp_get(self):
            from urllib.parse import urlparse, parse_qs
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            db = app.rfp.db
            try:
                if u.path == "/api/rfp/list":
                    rows = db.rows(int(q.get("limit", 300)))
                    return self._json({"captures": rows, "radios": db.radios(),
                                       "groups": db.groups(rows[: int(q.get("group_n", 150))]),
                                       "cal": {k: v for k, v in db.calibration().items()}, "stats": app.rfp.stats})
                if u.path == "/api/rfp/capture":
                    cid = int(q["id"])
                    rows = db.rows(1, "WHERE c.id=?", (cid,))
                    if not rows:
                        return self._json({"error": "not found"}, 404)
                    out = {"capture": rows[0], "feat": db.feat(cid), "matches": db.matches(cid, limit=int(q.get("limit", 20)))}
                    other = q.get("vs")
                    if other:
                        fo = db.feat(int(other))
                        if fo:
                            p_, D, comp = db.compare(out["feat"], fo)
                            out["vs"] = {"id": int(other), "feat": fo, "p": p_, "D": D, "comp": comp}
                    return self._json(out)
                if u.path == "/api/rfp/matrix":
                    rows = db.rows(min(80, int(q.get("n", 30))))
                    ids = [r["id"] for r in rows][::-1]
                    return self._json({"ids": ids, "rows": rows[::-1], "p": db.matrix(ids)})
                if u.path == "/api/rfp/export.csv":
                    import csv, io
                    buf = io.StringIO()
                    w = csv.writer(buf)
                    keys = ["id", "ts", "freq", "mode", "dbm", "snr", "rise_ms", "settle_ms", "cfo_hz", "ppm", "ovs_hz",
                            "ovs_amp", "quality", "radio", "heard_call", "heard_id", "heard_mode", "notes"]
                    w.writerow(["time"] + keys)
                    for r in db.rows(100000):
                        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["ts"]))] + [r[k] for k in keys])
                    body = buf.getvalue().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="AuRX fingerprints.csv"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
            except (KeyError, ValueError) as e:
                return self._json({"error": f"bad request: {e}"}, 400)
            return self._json({"error": "not found"}, 404)

        def _rfp_post(self, p, body):
            db = app.rfp.db
            ids = [int(i) for i in (body.get("ids") or ([body["id"]] if body.get("id") is not None else []))]
            if p == "/api/rfp/label":
                rid = db.label(ids, body.get("radio") or None)
                return {"ok": True, "radio_id": rid}
            if p == "/api/rfp/rename":
                db.rename_radio(int(body["radio_id"]), body.get("name", ""), body.get("notes"))
                return {"ok": True}
            if p == "/api/rfp/notes":
                db.set_notes(ids[0], body.get("notes", ""))
                return {"ok": True}
            if p == "/api/rfp/delete":
                db.delete(ids)
                return {"ok": True}
            if p == "/api/rfp/clear":
                db.clear()
                return {"ok": True}
            if p == "/api/rfp/reanalyse":
                return {"ok": True, "n": db.reanalyse()}
            return None

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            p = self.path
            if p.startswith("/api/rfp/"):
                try:
                    out = self._rfp_post(p, body)
                except (KeyError, ValueError, TypeError) as e:
                    return self._json({"ok": False, "error": f"bad request: {e}"}, 400)
                return self._json(out) if out is not None else self.send_error(404)
            if p == "/api/modeid":
                if body.get("cancel"):
                    app.modeid.cancel("Cancelled")
                    return self._json({"ok": True})
                if not app.running:
                    return self._json({"ok": False, "error": "Press Start first – the analyser listens to the receiver."})
                ok = app.modeid.start(float(body.get("secs") or 4.0))
                return self._json({"ok": ok, "error": None if ok else "An analysis is already running."})
            if p == "/api/start":
                app.start()
            elif p == "/api/stop":
                threading.Thread(target=app.stop, daemon=True).start()
            elif p == "/api/settings":
                app.update(body)
            elif p == "/api/record":
                app.set_recording(bool(body.get("on")))
            elif p == "/api/decoder":
                if body.get("on"):
                    app.decoder.start(app.cfg)
                else:
                    app.decoder.stop()
                time.sleep(0.3)
                app.push_status()
            elif p == "/api/scan":
                act = body.get("action")
                if act == "start":
                    app.scanner.start(body)
                elif act == "stop":
                    app.scanner.stop()
                elif act == "clear":
                    app.scanner.clear()
                elif act == "next":
                    app.scanner.next()
                elif act == "params":
                    app.scanner.set_params(body)
            elif p == "/api/test_audio":
                want = body.get("device") or app.cfg.get("audio_out", "")
                return self._json(app.decoder.test_tone(want))
            elif p == "/api/smeter_cal":
                return self._json(app.calibrate_smeter())
            elif p == "/api/closing":
                # window closed: quit shortly unless another window (or a reload) reconnects
                def later():
                    time.sleep(4)
                    with app.ev_lock:
                        n = len(app.events)
                    if n == 0:
                        log("window closed - quitting")
                        request_quit(0)
                threading.Thread(target=later, daemon=True).start()
            elif p == "/api/ids_download":
                app.ids.download_db()
            elif p == "/api/sstv_open":
                try:
                    app.sstv_dir.mkdir(parents=True, exist_ok=True)
                    open_path(app.sstv_dir)
                except Exception as e:
                    return self._json({"ok": False, "error": str(e)})
            elif p == "/api/sstv_manual":
                c = body.get("code")
                app.sstv_force = "cancel" if c in (None, "cancel", -1) else int(c)
                return self._json({"ok": True})
            elif p == "/api/sstv_slant":
                try:
                    app.sstv.set_slant(float(body.get("slant", 1.0)))
                except (TypeError, ValueError):
                    pass
                return self._json({"ok": True, "slant": round(app.sstv.slant, 5)})
            elif p == "/api/sstv_delete":
                return self._json(app.sstv_delete(body.get("file", "")))
            elif p == "/api/sstv_tx":
                return self._json(app.sstv_tx_start(body.get("mode", ""), body.get("rgba", ""),
                                                    body.get("w", 0), body.get("h", 0)))
            elif p == "/api/sstv_tx_cancel":
                app.sstv_tx.abort()
                return self._json({"ok": True})
            elif p == "/api/civ_connect":
                return self._json(app.sstv_civ_set(bool(body.get("on"))))
            elif p == "/api/rig_set_mode":
                return self._json(app.rig_set_mode(body.get("mode", "")))
            elif p == "/api/tx_preset_load":
                return self._json(app.tx_preset_load(body.get("name", "")))
            elif p == "/api/tx_preset_save":
                return self._json(app.tx_preset_save(body.get("name", "")))
            elif p == "/api/test_aprs" and os.environ.get("DMR_TEST"):
                app._aprs_frame(bytes.fromhex(body.get("hex", "")))
            elif p == "/api/play":
                return self._json(app.play(body.get("name")))
            elif p == "/api/play_stop":
                app.stop_play()
                if not app.running:
                    app.decoder.stop()
                app.push_status()
            elif p == "/api/rec_delete":
                return self._json(app.delete_recording(body.get("name")))
            elif p == "/api/freedv_install" and IS_WIN:
                return self._json({"ok": False, "error": "On Windows, copy freedv_rx.exe (from a codec2 build) into "
                                   + str(DATA_DIR / "bin") + " and press Check again."})
            elif p == "/api/freedv_install":
                src = HERE / "tools" / "Build FreeDV.command"
                dst = Path.home() / "Applications" / "Build FreeDV.command"
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src, dst)
                    os.chmod(dst, 0o755)
                    subprocess.Popen(["open", "-a", "Terminal", str(dst)])
                except Exception as e:
                    return self._json({"ok": False, "error": str(e)})
                return self._json({"ok": True, "log": str(Path.home() / "Library/Logs/DMR-freedv-build.log")})
            elif p == "/api/freedv_check":
                return self._json({"installed": bool(app.decoder.find_freedv())})
            elif p == "/api/mpt_clear":
                app.mpt_msgs.clear()
                app.mpt_counts.clear()
                app._mpt_push(force=True)
                return self._json({"ok": True})
            elif p == "/api/mpt_return":
                app._mpt_return("returned by hand")
                return self._json({"ok": True})
            elif p == "/api/pocsag_clear":
                app.poc_msgs.clear()
                app.poc_dirty = True
                app._pocsag_save()
                return self._json({"ok": True})
            elif p == "/api/tetra_clear":
                app.tetra_cells.clear()
                try:
                    (DATA_DIR / "tetra.json").unlink()
                except Exception:
                    pass
                return self._json({"ok": True})
            elif p == "/api/sonde_clear":
                app.sondes.clear()
                app.sonde_dirty.clear()
                return self._json({"ok": True})
            elif p == "/api/air_clear":
                app.aircraft.clear()
                app.acars_msgs.clear()
                app.air_dirty.clear()
                try:
                    (DATA_DIR / "aircraft.json").unlink()
                except Exception:
                    pass
            elif p == "/api/ais_clear":
                app.ships.clear()
                app.ais_log.clear()
                try:
                    (DATA_DIR / "ais.json").unlink()
                except Exception:
                    pass
            elif p == "/api/test_ais" and os.environ.get("DMR_TEST"):
                app._ais_msg(body.get("ch", "A"), [int(c) for c in body.get("bits", "")])
            elif p == "/api/mesh_clear":
                app.mesh_nodes.clear()
                app.mesh_msgs.clear()
                app.mesh_pkts.clear()
                try:
                    (DATA_DIR / "meshcore.json").unlink()
                except Exception:
                    pass
            elif p == "/api/test_mesh" and os.environ.get("DMR_TEST"):
                app._mesh_frame({"data": bytes.fromhex(body.get("hex", "")), "crc_ok": True, "len": len(body.get("hex", "")) // 2,
                                 "snr": 7.5, "cfo_hz": 1200})
            elif p == "/api/digi_selftest":
                app.digi.set_bin(app.cfg.get("wsjtx_path", ""))
                return self._json(app.digi.selftest())
            elif p == "/api/digi_clear":
                app.digi.history = []
            elif p == "/api/aprs_clear":
                app.aprs_stations.clear()
                app.aprs_packets.clear()
                try:
                    (DATA_DIR / "aprs.json").unlink()
                except Exception:
                    pass
            elif p == "/api/decode_clear":
                app.clear_decode(body.get("mode"))
            elif p == "/api/clear_heard":
                app.heard.clear()
                app.emit("heard", [])
            elif p == "/api/quit":
                self._json({"ok": True})
                request_quit()
                return
            else:
                return self.send_error(404)
            self._json({"ok": True, "status": app.status()})

    return H


def eject_disk_images():
    """On quit, eject any mounted AuRX installer disk image(s) ("AuRX <version>" volumes
    that contain AuRX.app). Runs detached, after we have exited, so it also works when
    AuRX was started straight from the disk image."""
    if sys.platform != "darwin":
        return
    vols = []
    try:
        for v in Path("/Volumes").iterdir():
            if v.name.startswith("AuRX") and (v / "AuRX.app").is_dir():
                vols.append(str(v))
    except Exception:
        return
    if not vols:
        return
    script = ('sleep 2; for v in "$@"; do for i in 1 2 3 4 5; do '
              'hdiutil detach "$v" -quiet && break; sleep 2; done; done')
    try:
        subprocess.Popen(["/bin/sh", "-c", script, "eject"] + vols, start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log(f"ejecting {', '.join(vols)}")
    except Exception as e:
        log(f"eject failed: {e}")


def _win_browser():
    for env_name in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(env_name)
        if not base:
            continue
        for rel in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe",
                    r"BraveSoftware\Brave-Browser\Application\brave.exe"):
            p = os.path.join(base, rel)
            if os.path.isfile(p):
                return p
    return None


def open_window(url):
    prof = DATA_DIR / "window"
    # Open maximized (fills the screen) so the window is never cramped and adapts to any monitor.
    # It stays fully resizable - the user can drag it to any size afterwards. A large --window-size
    # is passed too as a fallback for the rare case a browser ignores --start-maximized.
    size = ["--start-maximized", "--window-size=1600,1000"]
    # Flags for a clean single app window: no first-run wizard, no default-browser prompt, and no
    # extra "What's New" / sign-in / sync promo tab that Chrome otherwise opens (the stray Google page).
    clean = ["--no-first-run", "--no-default-browser-check", "--no-service-autorun", "--disable-sync",
             "--disable-features=ChromeWhatsNewUI,SigninPromo,PrivacySandboxSettings4"]
    if IS_WIN:
        b = _win_browser()
        if b:
            # app-mode window with its own profile, so it is a separate window that closes cleanly
            subprocess.Popen([b, f"--app={url}", f"--user-data-dir={prof}"] + clean + size, **NOWIN)
        else:
            webbrowser.open(url)
    elif sys.platform == "darwin":
        # Launch the Chrome binary directly rather than via `open -na`: when the user's main Chrome is
        # already running, `open` can ignore --user-data-dir/--app and just pop a normal window on their
        # Google homepage. The binary honours the separate profile and opens only the app window.
        bins = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                os.path.expanduser("~/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
        chrome_bin = next((b for b in bins if os.path.isfile(b)), None)
        if chrome_bin:
            subprocess.Popen([chrome_bin, f"--app={url}", f"--user-data-dir={prof}"] + clean + size)
        elif os.path.isdir("/Applications/Google Chrome.app"):
            subprocess.Popen(["open", "-na", "/Applications/Google Chrome.app", "--args",
                              f"--app={url}", f"--user-data-dir={prof}"] + clean + size)
        else:
            webbrowser.open(url)
    else:
        webbrowser.open(url)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true", help="open the app window")
    ap.add_argument("--demo", action="store_true", help="use simulated signals")
    ap.add_argument("--port", type=int, default=UI_PORT)
    ap.add_argument("--idle-exit", type=float, default=20.0, help="quit when no window is open for N seconds (0 = never)")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/"

    try:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), None)
    except OSError:
        log("already running - opening window")
        if args.open:
            open_window(url)
        return
    app = App(force_demo=args.demo)
    srv.RequestHandlerClass = make_handler(app)
    srv.daemon_threads = True

    def bye(*_):
        # never let a stuck SDR driver call keep the process alive
        t = threading.Thread(target=app.shutdown, daemon=True)
        t.start()
        t.join(5)
        if t.is_alive():
            log("shutdown timed out (SDR driver busy) - exiting anyway")
        app.decoder.kill_all()
        if app.cfg.get("eject_dmg", True) and sys.platform == "darwin":
            eject_disk_images()
        log("quit")
        os._exit(0)

    QUIT.append(bye)
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)

    if args.idle_exit > 0:
        def watchdog():
            while True:
                time.sleep(5)
                with app.ev_lock:
                    n = len(app.events)
                if n == 0 and time.time() - app.last_client > args.idle_exit:
                    log("window closed - quitting")
                    bye()
        threading.Thread(target=watchdog, daemon=True).start()

    log(f"UI at {url}  (python: {sys.executable})")
    try:
        import SoapySDR
        log(f"SoapySDR modules: {SoapySDR.listModules()}")
    except Exception as e:
        log(f"SoapySDR not importable: {e}")
    if args.open:
        open_window(url)
    try:
        app._sstv_audio_sync()   # arm radio-audio SSTV capture at launch if the saved config selects it
    except Exception as e:
        log(f"SSTV radio audio init: {e}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
