"""
acars.py - ACARS receiver (VHF airband datalink, AM, 2400 bit/s MSK).

Every ACARS channel inside the wideband samples is received at once: mix to baseband,
filter, decimate to 12 kHz, AM envelope, then a coherent MSK demodulator (1800 Hz centre,
bit clock and carrier phase tracked per bit) feeds a byte framer: SYN SYN SOH, the text
block up to ETX/ETB, the CRC (CRC-16/CCITT, reflected) and DEL.

parse() splits a block into mode, registration, label, block id, message number, flight
and text, and position() pulls a latitude/longitude out of the common position formats.
"""
import cmath
import math
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

AUDIO_FS = 12_000
SYN, SOH, STX, ETX, ETB, DLE, DEL = 0x16, 0x01, 0x02, 0x03, 0x17, 0x10, 0x7F
ETX_P, ETB_P = 0x83, 0x97                # as sent, with the odd-parity bit

# common VHF ACARS channels (MHz); any of them inside the received band is decoded
CHANNELS = (129.125, 130.025, 130.425, 130.450, 131.125, 131.425, 131.450, 131.475, 131.525, 131.550,
            131.725, 131.825, 131.850, 136.700, 136.750, 136.775, 136.800, 136.825, 136.850, 136.875,
            136.900, 136.925, 136.975)

# CRC-16/CCITT reflected (poly 0x8408), init 0: over the block, including the two BCS bytes, must give 0
_CRC = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x8408 if _c & 1 else _c >> 1
    _CRC.append(_c)


def crc16(data):
    c = 0
    for b in data:
        c = (c >> 8) ^ _CRC[(c ^ b) & 0xFF]
    return c


def _odd(b):
    return bin(b).count("1") & 1 == 1


def _firwin(numtaps, cutoff, fs):
    n = np.arange(numtaps) - (numtaps - 1) / 2
    h = 2 * cutoff / fs * np.sinc(2 * cutoff / fs * n) * np.kaiser(numtaps, 7.0)
    return (h / h.sum()).astype(np.float32)


class MSK:
    """Coherent MSK demodulator + ACARS framer on real audio at fs (12 or 12.5 kHz)."""

    OVER = 12

    def __init__(self, fs=AUDIO_FS, on_block=None):
        self.fs = float(fs)
        self.flen = int(self.fs / 1200) + 1
        n = self.flen * self.OVER + 1
        i = np.arange(n)
        h = np.cos(2 * math.pi * 600.0 / self.fs / self.OVER * (i - (n - 1) / 2))
        self.h = np.where(h < 0, 0.0, h)
        self.inb = np.zeros(self.flen, np.complex128)
        self.idx = 0
        self.phi = 0.0
        self.clk = 0.0
        self.s = 0
        self.df = 0.0
        self.lvl = 0.0
        self.on_block = on_block
        self.reset()

    def reset(self):
        self.outbits = 0
        self.nbits = 1
        self.state = "WSYN"
        self.df = 0.0
        self.blk = None

    def feed(self, audio):
        w0 = 1800.0 / self.fs * 2 * math.pi
        inb, flen, h, over = self.inb, self.flen, self.h, self.OVER
        idx, p, clk = self.idx, self.phi, self.clk
        half = 3 * math.pi / 2
        exp = cmath.exp
        for v in audio.tolist():
            s = w0 + self.df
            p += s
            if p >= 2 * math.pi:
                p -= 2 * math.pi
            inb[idx] = v * exp(-1j * p)
            idx += 1
            if idx == flen:
                idx = 0
            clk += s
            if clk >= half - s / 2:
                clk -= half
                o = int(over * (clk / s + 0.5))
                if o > over:
                    o = over
                taps = h[o:o + over * flen:over]
                z = complex(np.dot(taps, np.roll(inb, -idx)))
                lv = abs(z)
                z /= lv + 1e-9
                self.lvl = 0.99 * self.lvl + 0.01 * lv
                if self.s & 1:
                    vo = z.imag
                    dphi = -z.real if vo >= 0 else z.real
                else:
                    vo = z.real
                    dphi = z.imag if vo >= 0 else -z.imag
                self._bit(-vo if self.s & 2 else vo)
                self.s += 1
                self.df = 0.52 * self.df + 0.48 * 38e-4 * dphi
        self.idx, self.phi, self.clk = idx, p, clk

    def _bit(self, v):
        self.outbits = (self.outbits >> 1) | (0x80 if v > 0 else 0)
        self.nbits -= 1
        if self.nbits <= 0:
            self._byte(self.outbits)

    def _byte(self, r):
        st = self.state
        if st == "WSYN":
            if r == SYN:
                self.state, self.nbits = "SYN2", 8
            elif r == (~SYN & 0xFF):
                self.s ^= 2
                self.state, self.nbits = "SYN2", 8
            else:
                self.nbits = 1
        elif st == "SYN2":
            if r == SYN:
                self.state, self.nbits = "SOH", 8
            elif r == (~SYN & 0xFF):
                self.s ^= 2
                self.nbits = 8
            else:
                self.reset()
        elif st == "SOH":
            if r == SOH:
                self.blk, self.perr = bytearray(), 0
                self.state, self.nbits = "TXT", 8
            else:
                self.reset()
        elif st == "TXT":
            self.blk.append(r)
            if not _odd(r):
                self.perr += 1
                if self.perr > 4:
                    self.reset()
                    return
            if r in (ETX_P, ETB_P):
                self.state, self.nbits = "CRC1", 8
            elif len(self.blk) > 240:
                self.reset()
            else:
                self.nbits = 8
        elif st == "CRC1":
            self.crc = bytearray([r])
            self.state, self.nbits = "CRC2", 8
        elif st == "CRC2":
            self.crc.append(r)
            blk, crc = bytes(self.blk), bytes(self.crc)
            self.state, self.nbits = "END", 8
            self.blk = None
            if self.on_block and len(blk) >= 13 and crc16(blk + crc) == 0:
                self.on_block(blk)
        else:
            self.reset()
            self.nbits = 8


class ACARSChannel:
    def __init__(self, mhz, fs_in, on_block):
        self.mhz = mhz
        self.fs_in = fs_in
        self.dec = int(round(fs_in / AUDIO_FS))
        self.taps_r = _firwin(int(8 * self.dec) | 1, 5000.0, fs_in)[::-1].copy()
        self.hist = np.zeros(len(self.taps_r) - 1, np.complex64)
        self.phase = 0
        self.ph = 0.0
        self.dc = None
        self.msk = MSK(AUDIO_FS, lambda b: on_block(self, b))

    def feed(self, x, offset):
        n = len(x)
        step = -2 * math.pi * offset / self.fs_in
        mix = np.exp(1j * (self.ph + step * np.arange(n))).astype(np.complex64)
        self.ph = (self.ph + step * n) % (2 * math.pi)
        full = np.concatenate((self.hist, x * mix))
        self.hist = full[len(full) - len(self.hist):].copy()
        win = sliding_window_view(full, len(self.taps_r))[self.phase::self.dec]
        y = win @ self.taps_r
        self.phase = (self.phase - n) % self.dec
        if not len(y):
            return
        env = np.abs(y).astype(np.float64)
        m = float(np.mean(env))
        self.dc = m if self.dc is None else 0.7 * self.dc + 0.3 * m
        a = (env - self.dc) / (self.dc + 1e-9)
        self.msk.feed(a)


class ACARSDecoder:
    """feed(last_wide, tuned_hz) -> [(mhz, block bytes)] for every ACARS channel in the band."""

    def __init__(self, fs_in):
        self.fs_in = fs_in
        self.ch = {}
        self.out = []

    def _got(self, ch, blk):
        self.out.append((ch.mhz, blk))

    def feed(self, x, tuned_hz):
        half = self.fs_in * 0.36
        want = {round(tuned_hz / 1e6, 4)}
        want |= {f for f in CHANNELS if abs(f * 1e6 - tuned_hz) < half}
        for f in list(self.ch):
            if f not in want:
                del self.ch[f]
        for f in want:
            c = self.ch.get(f)
            if c is None:
                c = self.ch[f] = ACARSChannel(f, self.fs_in, self._got)
            c.feed(x, f * 1e6 - tuned_hz)
        out, self.out = self.out, []
        return out


# ------------------------------------------------------------------ message parsing
LABELS = {
    "_d": "General response (no info)", "H1": "Message to/from terminal", "Q0": "Link test", "SA": "Media advisory",
    "5Z": "Airline designated downlink", "10": "Free text", "15": "Position/weather report", "16": "Position report",
    "20": "Delay message", "21": "Delay message", "2Z": "Progress report", "30": "Gate report", "31": "Gate report",
    "32": "Gate report", "33": "Gate report", "44": "Position report", "4T": "Airline defined", "80": "Out/off/on/in",
    "81": "Out/off/on/in", "83": "Out/off/on/in", "8D": "Airline defined", "B1": "Request oceanic clearance",
    "B2": "Oceanic clearance", "B3": "Request departure clearance", "B6": "ADS-C", "BA": "CPDLC", "C1": "Uplink to cockpit printer",
    "QA": "Out/fuel report", "QB": "Off report", "QC": "On report", "QD": "In/fuel report", "QE": "Out/fuel/destination",
    "QF": "Off/destination", "QG": "Out/return in", "QH": "Out", "QK": "Landing report", "QL": "Arrival report",
    "QM": "Arrival info", "QN": "Diversion report", "QP": "Out report", "QQ": "Off report", "QR": "On report", "QS": "In report",
    "QT": "Out/return in", "RA": "Uplink to cockpit printer", "SQ": "Ground station squitter", "_\x7f": "General response",
    "54": "Voice go-ahead", "57": "Alternate aircrew initiated position report", "A6": "Request ADS-C report",
    "A7": "Uplink to cockpit printer", "AA": "ATC communications", "H2": "Meteorological report", "HX": "Undelivered uplink",
    "MA": "Media advisory (MIAM)",
}


def parse(blk):
    """Block (bytes after SOH, through ETX/ETB) -> dict, or None."""
    t = bytes(b & 0x7F for b in blk)
    if len(t) < 13:
        return None
    m = {"mode": chr(t[0]), "reg": t[1:8].decode("ascii", "replace").replace(".", "").strip(),
         "ack": "NAK" if t[8] == 0x15 else chr(t[8]), "label": t[9:11].decode("ascii", "replace").replace("\x7f", "d"),
         "bid": chr(t[11]) if t[11] >= 0x20 else ""}
    m["down"] = m["bid"].isdigit()
    body = t[13:-1] if t[12] == STX else b""
    txt = body.decode("ascii", "replace")
    if m["down"] and len(txt) >= 10:
        m["msgno"], m["flight"], txt = txt[:4], txt[4:10].strip(), txt[10:]
    m["more"] = t[-1] == ETB
    m["text"] = "".join(c if (c >= " " or c in "\r\n") else " " for c in txt).replace("\r\n", "\n").replace("\r", "\n").strip()
    m["desc"] = LABELS.get(m["label"], "")
    return m


# position formats seen in ACARS free text, most specific first
_POS = (
    # N51234W001234 / N 51234 W 001234 / POSN51234W001234 : deg + minutes x10
    re.compile(r"(?:(?<=POS)|(?<![A-Z0-9]))([NS])\s{0,2}(\d{2})(\d{3})\s{0,2},?\s{0,2}([EW])\s{0,2}(\d{3})(\d{3})(?!\d)"),
    # N5123.4W00123.4 (degrees minutes.decimal)
    re.compile(r"(?:(?<=POS)|(?<![A-Z0-9]))([NS])\s{0,2}(\d{2})(\d{2}\.\d)\s{0,2},?\s{0,2}([EW])\s{0,2}(\d{3})(\d{2}\.\d)(?!\d)"),
    # N 51.234,W  0.987 / N51.2345 W001.2345 (decimal degrees)
    re.compile(r"(?:(?<=POS)|(?<![A-Z0-9]))([NS])\s{0,2}(\d{1,2}\.\d{2,5})\s{0,2}[,/ ]\s{0,2}([EW])\s{0,3}(\d{1,3}\.\d{2,5})(?!\d)"),
)


def position(text):
    """(lat, lon) from message text, or None."""
    if not text:
        return None
    t = text.upper()
    m = _POS[0].search(t)
    if m:
        lat = int(m.group(2)) + int(m.group(3)) / 600.0
        lon = int(m.group(5)) + int(m.group(6)) / 600.0
        return _signed(m.group(1), lat, m.group(4), lon)
    m = _POS[1].search(t)
    if m:
        lat = int(m.group(2)) + float(m.group(3)) / 60.0
        lon = int(m.group(5)) + float(m.group(6)) / 60.0
        return _signed(m.group(1), lat, m.group(4), lon)
    m = _POS[2].search(t)
    if m:
        return _signed(m.group(1), float(m.group(2)), m.group(3), float(m.group(4)))
    return None


def _signed(ns, lat, ew, lon):
    if lat > 90 or lon > 180 or (lat == 0 and lon == 0):
        return None
    return (round(-lat if ns == "S" else lat, 5), round(-lon if ew == "W" else lon, 5))
