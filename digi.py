"""
digi.py - FT8 / FT4 / WSPR reception using the decoders that ship with WSJT-X
(jt9 for FT8/FT4, wsprd for WSPR).

USB audio from the receiver is resampled to 12 kHz and kept with wall-clock time stamps.
At the end of each UTC transmit period the period is written to a WAV file named the way
WSJT-X names its files (so the decoders print the right time) and decoded in the
background.  The computer clock must be right to within about a second.
"""
import os
import sys
import re
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np

FS = 12_000

# period (s), when to decode (s after the period start), audio length the decoder wants (s)
MODES = {
    "ft8": dict(period=15.0, decode_at=14.0, length=15.0, name="FT8"),
    "ft4": dict(period=7.5, decode_at=6.4, length=7.5, name="FT4"),
    "wspr": dict(period=120.0, decode_at=115.0, length=114.0, name="WSPR"),
}

# common dial frequencies (MHz, USB)
BANDS = {
    "ft8": [("160m", 1.840), ("80m", 3.573), ("60m", 5.357), ("40m", 7.074), ("30m", 10.136), ("20m", 14.074),
            ("17m", 18.100), ("15m", 21.074), ("12m", 24.915), ("10m", 28.074), ("6m", 50.313), ("4m", 70.154),
            ("2m", 144.174), ("70cm", 432.174),
            # QO-100 (Es'hail-2) narrowband transponder 3cm downlink 10489.540 MHz; IF for a 9750 MHz LNB LO
            ("QO-100 3cm", 739.540)],
    "ft4": [("80m", 3.575), ("40m", 7.0475), ("30m", 10.140), ("20m", 14.080), ("17m", 18.104), ("15m", 21.140),
            ("12m", 24.919), ("10m", 28.180), ("6m", 50.318), ("2m", 144.170)],
    "wspr": [("160m", 1.8366), ("80m", 3.5686), ("60m", 5.2872), ("40m", 7.0386), ("30m", 10.1387), ("20m", 14.0956),
             ("17m", 18.1046), ("15m", 21.0946), ("12m", 24.9246), ("10m", 28.1246), ("6m", 50.293), ("4m", 70.091),
             ("2m", 144.489)],
}

RE_FT = re.compile(r"^\s*(\d{4,6})\s+(-?\d+)\s+(-?\d+\.\d)\s+(\d+)\s+[~+`]\s+(.*?)\s*$")
RE_WSPR = re.compile(r"^\s*(\d{4})\s+(-?\d+)\s+(-?\d+\.\d)\s+(\d+\.\d+)\s+(-?\d+)\s+(.*?)\s*$")
RE_GRID = re.compile(r"\b([A-R]{2}\d{2}(?:[a-x]{2})?)\b", re.I)


IS_WIN = sys.platform == "win32"
EXE = ".exe" if IS_WIN else ""
NOWIN = {"creationflags": 0x08000000} if IS_WIN else {}     # CREATE_NO_WINDOW: no console flashes on Windows


def find_wsjtx(extra=""):
    """Folder holding jt9 / wsprd (WSJT-X.app/Contents/MacOS or a plain install)."""
    home = Path.home()
    cands = [extra] if extra else []
    cands += ["/Applications/wsjtx.app/Contents/MacOS", str(home / "Applications/wsjtx.app/Contents/MacOS"),
              str(home / "wsjtx-qrz/install/wsjtx.app/Contents/MacOS"), "/Applications/WSJT-X.app/Contents/MacOS",
              "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
    if IS_WIN:
        for root in (os.environ.get("SystemDrive", "C:") + "\\WSJT", os.environ.get("ProgramFiles", ""),
                     os.environ.get("ProgramFiles(x86)", ""), str(home / "AppData/Local/Programs")):
            for name in ("wsjtx", "WSJT-X", "wsjtx-improved"):
                cands.append(str(Path(root, name, "bin")))
    for c in cands:
        if c and Path(c, "jt9" + EXE).is_file():
            return Path(c)
    j = shutil.which("jt9")
    return Path(j).parent if j else None


class DigiDecoder:
    def __init__(self, data_dir, emit, log=print):
        self.dir = Path(data_dir) / "digi"
        self.emit = emit
        self.log = log
        self.buf = np.zeros(0, np.float32)
        self.t_end = None              # wall-clock time of the last sample in buf
        self.rem = np.zeros(0, np.float32)
        self.busy = False
        self.mode = None
        self.done_slot = None
        self.history = []              # recent decodes, for a reopened window
        self.bin = None
        self.has_r = False
        self.status = ""
        self.dial = 0.0

    def set_bin(self, path):
        b = find_wsjtx(path)
        if b != self.bin:
            self.bin = b
            self.has_r = False
            if b:
                try:
                    h = subprocess.run([str(b / ("jt9" + EXE)), "-h"], capture_output=True, text=True, timeout=10, **NOWIN)
                    self.has_r = "-r" in (h.stdout + h.stderr)
                except Exception:
                    pass
        return b

    def reset(self):
        """After a retune: audio from the old frequency must not be decoded."""
        self.buf = np.zeros(0, np.float32)
        self.t_end = None
        self.rem = np.zeros(0, np.float32)

    def feed(self, mode, audio48, now, dial_hz):
        """audio48: float USB audio at 48 kHz ending at wall-clock time `now`."""
        if mode != self.mode:
            self.mode = mode
            self.reset()
            self.done_slot = None
        self.dial = dial_hz
        m = MODES[mode]
        x = np.concatenate((self.rem, np.asarray(audio48, np.float32)))
        n = len(x) // 4
        self.rem = x[4 * n:]
        y = x[: 4 * n].reshape(n, 4).mean(1)            # the sideband filter already limits to ~3 kHz
        self.buf = np.concatenate((self.buf, y))[-int(FS * (m["period"] + m["length"] + 10)):]
        self.t_end = now
        start = np.floor(now / m["period"]) * m["period"]
        if now - start >= m["decode_at"] and self.done_slot != start:
            self.done_slot = start
            self._slot(mode, start)
        nxt = start + m["decode_at"] if now < start + m["decode_at"] else start + m["period"] + m["decode_at"]
        self.status = ("WSJT-X decoders (jt9 / wsprd) not found – set the folder in Settings" if not self.bin
                       else "decoding…" if self.busy else f"next decode in {nxt - now:.0f} s")

    def _slot(self, mode, start):
        m = MODES[mode]
        t0 = self.t_end - len(self.buf) / FS              # time of buf[0]
        i0 = int(round((start - t0) * FS))
        n = int(m["length"] * FS)
        seg = np.zeros(n, np.float32)
        a, b = max(i0, 0), min(i0 + n, len(self.buf))
        if b - a < n * 0.5:                                # less than half the period recorded
            return
        seg[a - i0:b - i0] = self.buf[a:b]
        if self.busy or not self.bin:
            if not self.bin:
                self.status = "WSJT-X decoders (jt9 / wsprd) not found"
            return
        rms = float(np.sqrt(np.mean(seg[a - i0:b - i0] ** 2))) + 1e-12
        pcm = np.clip(seg * (2500.0 / rms), -32767, 32767).astype(np.int16)
        self.busy = True
        threading.Thread(target=self._decode, args=(mode, start, pcm, self.dial), daemon=True).start()

    def _decode(self, mode, start, pcm, dial):
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tm = time.gmtime(start)
            name = time.strftime("%y%m%d_%H%M%S", tm) if mode != "wspr" else time.strftime("%y%m%d_%H%M", tm)
            wav = self.dir / f"{name}.wav"
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(FS)
                w.writeframes(pcm.tobytes())
            res = self.decode_file(mode, wav, dial)
            try:
                wav.unlink()
            except Exception:
                pass
            utc = time.strftime("%H%M%S", tm)
            for d in res:
                d["utc"] = utc
                d["mode"] = mode
            self.history = (self.history + res)[-400:]
            self.emit("digi", {"mode": mode, "utc": utc, "dial": dial, "decodes": res})
        except Exception as e:
            self.log(f"{mode} decode failed: {e}")
        finally:
            self.busy = False

    def decode_file(self, mode, wav, dial):
        out = []
        if mode == "wspr":
            args = [str(self.bin / ("wsprd" + EXE)), "-a", str(self.dir), "-f", f"{dial / 1e6:.6f}", str(wav)]
        else:
            args = [str(self.bin / ("jt9" + EXE)), "-8" if mode == "ft8" else "-5", "-p", "15" if mode == "ft8" else "7.5",
                    "-d", "3", "-L", "100", "-H", "3200", "-a", str(self.dir), "-t", str(self.dir)]
            share = self.bin.parent / ("share" if IS_WIN else "Resources") / "wsjtx"
            if self.has_r and share.is_dir():
                args += ["-r", str(share)]
            args.append(str(wav))
        r = subprocess.run(args, capture_output=True, text=True, timeout=90, cwd=str(self.dir), **NOWIN)
        for line in (r.stdout or "").splitlines():
            if mode == "wspr":
                m = RE_WSPR.match(line)
                if m:
                    f = float(m.group(4))
                    out.append({"snr": int(m.group(2)), "dt": float(m.group(3)), "freq": round(f * 1e6 - dial),
                                "rf": f, "drift": int(m.group(5)), "msg": m.group(6)})
            else:
                m = RE_FT.match(line)
                if m:
                    msg = re.sub(r"\s+a\d$|\s+\?$", "", m.group(5)).strip()
                    out.append({"snr": int(m.group(2)), "dt": float(m.group(3)), "freq": int(m.group(4)), "msg": msg})
        if r.returncode not in (0, None) and not out:
            err = (r.stderr or r.stdout or "").strip()[-200:]
            if err:
                self.log(f"{MODES[mode]['name']} decoder: {err}")
        return out

    def selftest(self):
        """Make an FT8 test signal with WSJT-X's ft8sim and decode it with jt9."""
        if not self.bin:
            return {"ok": False, "error": "jt9 not found"}
        sim = self.bin / ("ft8sim" + EXE)
        if not sim.is_file():
            return {"ok": False, "error": "ft8sim not found next to jt9"}
        d = self.dir / "selftest"
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.wav"):
            f.unlink()
        r = subprocess.run([str(sim), "CQ GM4TST IO75", "1500", "0.0", "0.0", "0.0", "1", "-12"],
                           capture_output=True, text=True, timeout=60, cwd=str(d), **NOWIN)
        wavs = sorted(d.glob("*.wav"))
        if not wavs:
            return {"ok": False, "error": "ft8sim made no file: " + (r.stdout + r.stderr)[-300:]}
        res = self.decode_file("ft8", wavs[0], 14.074e6)
        return {"ok": any("GM4TST" in x["msg"] for x in res), "decodes": res, "bin": str(self.bin), "has_r": self.has_r}
