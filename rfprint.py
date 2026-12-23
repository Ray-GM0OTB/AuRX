"""
AuRX (by GM0OTB) - RF key-up fingerprinting (transient-based emitter identification).

Every transmitter has its own "turn-on signature": how fast its PA ramps the carrier up,
whether the amplitude overshoots, how its synthesiser (PLL) swings and settles onto
frequency, and its exact carrier offset. These are set by hardware (PA bias, ALC loop,
PLL loop filter, reference crystal), so they repeat from one over to the next for the same
radio and differ between radios - even of the same model.

This module:
  * KeyUpCapture  - watches the ~192 kHz band around the tuned frequency, triggers when a
                    carrier appears in the channel (a key-up), and grabs 15 ms before / 185 ms after.
  * analyse()     - turns a capture into a fingerprint: rise time, amplitude envelope,
                    frequency-settling trajectory, carrier offset (ppm), overshoot, spectrum.
  * FingerprintDB - SQLite store of captures and named radios (~/Library/Application Support/...).
  * likelihood    - distance between two fingerprints -> probability they are the same radio.
                    Learns from captures you label as a radio (per-feature spread + a calibrated
                    logistic curve); uses sensible defaults until there are enough labels.

Notes: the receiver's own AGC changes the gain while a strong carrier arrives and distorts the
envelope - turn AGC off (fixed gain) for reliable fingerprints. On a repeater output the
fingerprint is the repeater's transmitter, not the user's radio.
"""
import json
import math
import queue
import sqlite3
import threading
import time
import zlib

import numpy as np

ALGO_VERSION = 1
PRE_S = 0.015            # kept before the trigger
POST_S = 0.185           # kept after the trigger
ENV_S = 0.030            # envelope window after the 10 % point
FTRAJ_S = 0.025          # frequency-trajectory window after the 10 % point (where the PLL swing dominates)
TRACK_S = 3.0            # keep measuring the carrier offset this long after the key-up (refines it)
FBIN = 5.0               # Hz per bin of the carrier-offset histogram
NPTS = 96                # curve resampling
NPSD = 48                # spectrum bins
FILT_HZ = 7_500.0        # one-sided channel filter for the capture: steep, so the next channel (12.5 kHz away) is rejected
CHAN_HZ = 10_000.0       # range of the transient spectrum and of the offset histogram
HOLD_S = 0.30            # carrier must be gone this long before the next key-up can trigger

# per-feature: (default scale = typical difference between two key-ups of the SAME radio, weight)
FEATURES = {
    "ppm":     (0.10, 1.5),   # carrier offset, ppm  (0.1 ppm = 44 Hz at 440 MHz)
    "rise":    (0.20, 1.0),   # log rise time 10-90 %
    "settle":  (0.35, 0.7),   # log PLL settling time
    "ovs_hz":  (0.35, 0.7),   # log frequency overshoot
    "ovs_amp": (0.05, 0.5),   # amplitude overshoot (fraction of steady level)
    "env":     (0.07, 1.2),   # RMS difference of the normalised envelope curves
    "ftraj":   (1.00, 1.2),   # frequency trajectory, scaled internally (80 Hz + 15 % of overshoot)
    "psd":     (3.0, 0.8),    # RMS dB difference of the transient spectrum
}
DEFAULT_CAL = (5.4, 3.0)      # P(same) = 1 / (1 + exp(-(a - b*D)));  D=1 -> 92 %, D=2 -> 35 %, D=3 -> 3 %


def _lowpass(ntaps, cutoff, fs):
    n = np.arange(ntaps) - (ntaps - 1) / 2
    h = np.sinc(2 * cutoff / fs * n) * np.kaiser(ntaps, 7.0)
    return (h / h.sum()).astype(np.float32)


def _movavg(x, n):
    if n <= 1:
        return x
    c = np.cumsum(np.concatenate(([0], x)))
    y = (c[n:] - c[:-n]) / n
    pad = n // 2
    return np.concatenate((np.full(pad, y[0]), y, np.full(len(x) - len(y) - pad, y[-1])))


def _resample(sig, i0, n_win, npts):
    """npts evenly spaced samples of sig over [i0, i0 + n_win), holding the last value past the end."""
    idx = i0 + np.linspace(0, n_win - 1, npts)
    return np.interp(idx, np.arange(len(sig)), sig)


# ------------------------------------------------------------------ capture
class KeyUpCapture:
    """Streaming key-up trigger. feed() complex blocks at fs (centred on the tuned channel);
    finished captures are handed to on_capture(dict) from the caller's thread (keep it cheap)."""

    def __init__(self, on_capture, on_cfo=None):
        self.on_capture = on_capture
        self.on_cfo = on_cfo
        self.track = None
        self.token = 0
        self.fs = None
        self.thresh_db = 12.0
        self.reset()

    def configure(self, fs, thresh_db):
        if fs != self.fs:
            self.fs = float(fs)
            self.taps = _lowpass(int(self.fs / 750) | 1, FILT_HZ, self.fs)     # ~257 taps at 192 kHz
            self.zi = np.zeros(len(self.taps) - 1, np.complex64)
            self.H = {}
            self.sub = max(16, int(self.fs * 0.0005))           # 0.5 ms detector blocks
            self.pre_n = int(PRE_S * self.fs)
            self.post_n = int(POST_S * self.fs)
            self.reset()
        self.thresh_db = float(thresh_db)

    def reset(self):
        """After a retune: wait for the channel to be quiet before arming (no mid-over triggers)."""
        self.state = "hold"
        self.quiet_blocks = 0
        self.busy_blocks = 0
        self.skip_blocks = int(np.ceil(len(self.taps) / self.sub)) + 1 if self.fs else 0   # filter warm-up
        self.floor = None
        self.ring = np.zeros(0, np.complex64)
        self.cap = []
        self.cap_n = 0
        self.leftover = np.zeros(0, np.complex64)
        self.above = 0
        self.meta = None
        self._end_track()

    def feed(self, x, freq, extra=None):
        if self.fs is None or len(x) == 0:
            return
        y = np.concatenate((self.zi, x.astype(np.complex64)))
        self.zi = y[-(len(self.taps) - 1):]
        nt = len(self.taps)                                  # FFT convolution, 'valid' part only
        nfft = 1 << int(np.ceil(np.log2(len(y) + nt)))
        H = self.H.get(nfft)
        if H is None:
            H = self.H[nfft] = np.fft.fft(self.taps, nfft)
        y = np.fft.ifft(np.fft.fft(y, nfft) * H)[nt - 1: len(y)].astype(np.complex64)
        if self.state == "capture":
            self._collect(y)
            return
        if self.track is not None:
            self._track(y)
        buf = np.concatenate((self.leftover, y))
        nb = len(buf) // self.sub
        self.leftover = buf[nb * self.sub:]
        blocks = buf[: nb * self.sub].reshape(nb, self.sub) if nb else np.zeros((0, self.sub), np.complex64)
        pw = 10 * np.log10(np.mean(np.abs(blocks) ** 2, axis=1) + 1e-20) if nb else np.zeros(0)
        now = time.time()
        for i in range(nb):
            p = pw[i]
            if self.skip_blocks > 0:
                self.skip_blocks -= 1
                continue
            if self.floor is None:
                self.floor = p
            on_lvl = self.floor + self.thresh_db
            if self.state == "hold":
                if p < on_lvl - 3.0:
                    self.floor = min(p, self.floor) if p < self.floor else self.floor + 0.02 * (p - self.floor)
                    self.quiet_blocks += 1
                    self.busy_blocks = 0                      # counted in samples: works for IQ playback too
                    if self.quiet_blocks * self.sub >= HOLD_S * self.fs:
                        self.state = "armed"
                else:
                    self.quiet_blocks = 0
                    self.busy_blocks += 1
                    if p < self.floor:
                        self.floor = p
                    if self.busy_blocks * self.sub > 20 * self.fs:     # never quiet for 20 s: a continuous carrier
                        self.floor, self.busy_blocks = p, 0             # (or a bad floor) - re-learn it
                continue
            # armed
            if p >= on_lvl:
                self.above += 1
                if self.above >= 2:                             # 1 ms above threshold: key-up
                    full = np.concatenate((self.ring, buf[: nb * self.sub]))
                    pos = max(0, len(self.ring) + (i - 1) * self.sub)   # first block over the threshold
                    head = full[max(0, pos - self.pre_n): pos]
                    self.cap = [head, full[pos:], self.leftover]
                    self.cap_n = sum(len(c) for c in self.cap)
                    self.trig = len(head)
                    self.meta = {"t": now, "freq": freq, "floor_db": float(self.floor), **(extra or {})}
                    self.leftover = np.zeros(0, np.complex64)
                    self.state = "capture"
                    self.above = 0
                    self.ring = np.zeros(0, np.complex64)
                    if self.cap_n >= self.trig + self.post_n:
                        self._finish()
                    return
            else:
                self.above = 0
                self.floor += 0.05 * (p - self.floor) if p < self.floor + 6 else 0.0   # track the noise
        self.ring = np.concatenate((self.ring, buf[: nb * self.sub]))[-self.pre_n:]

    def _collect(self, y):
        self.cap.append(y)
        self.cap_n += len(y)
        if self.cap_n >= self.trig + self.post_n:
            self._finish()

    def _track(self, y):
        """While the carrier stays up, histogram its instantaneous frequency (0.1 ms smoothed):
        the midpoint of the outer levels is the carrier, whatever the modulation is doing."""
        tr = self.track
        lvl = 10 ** ((self.floor + self.thresh_db) / 10)
        pw = np.abs(y) ** 2
        z = y[1:] * np.conj(y[:-1])
        zs = _movavg(z, max(1, int(self.fs * 0.0001)))
        ok = (pw[1:] > lvl) & (pw[:-1] > lvl)
        f = np.angle(zs[ok]) * self.fs / (2 * np.pi)
        if len(f):
            b = np.clip(np.round((f + CHAN_HZ) / FBIN).astype(int), 0, len(tr["hist"]) - 1)
            tr["hist"] += np.bincount(b, minlength=len(tr["hist"]))
            tr["n"] += len(f)
        tr["dur"] += len(y) / self.fs
        tr["gone"] = tr["gone"] + len(y) / self.fs if ok.mean() < 0.3 else 0.0
        if tr["dur"] >= TRACK_S or tr["gone"] > 0.05:
            self._end_track()

    def _end_track(self):
        tr, self.track = self.track, None
        if not tr or not self.on_cfo or tr["n"] < self.fs * 0.1:
            return
        c = np.cumsum(tr["hist"]) / tr["n"]
        lo, hi = np.searchsorted(c, 0.05), np.searchsorted(c, 0.95)
        cfo = (lo + hi) / 2 * FBIN - CHAN_HZ
        try:
            self.on_cfo(tr["token"], float(cfo), round(tr["dur"] - tr["gone"], 2), tr["n"] / self.fs)
        except Exception:
            pass

    def _finish(self):
        x = np.concatenate(self.cap)[: self.trig + self.post_n]
        meta, self.cap, self.cap_n = self.meta, [], 0
        self.token += 1
        meta["token"] = self.token
        if self.on_cfo:
            self.track = {"token": self.token, "hist": np.zeros(int(2 * CHAN_HZ / FBIN) + 1, np.int64), "n": 0,
                          "dur": POST_S, "gone": 0.0}
        self.state, self.quiet_blocks = "hold", 0              # wait for key-down before the next one
        meta.update({"fs": self.fs, "trig": self.trig})
        try:
            self.on_capture(x, meta)
        except Exception:
            pass


# ------------------------------------------------------------------ features
def analyse(x, fs, trig, freq):
    """Fingerprint of one key-up capture, or (None, reason)."""
    x = np.asarray(x, np.complex64)
    p = _movavg(np.abs(x) ** 2, max(1, int(fs * 0.0001)))
    noise = float(np.median(p[: max(8, int(trig * 0.8))]))
    ss0 = trig + int(0.08 * fs)
    if ss0 >= len(p) - 100:
        return None, "capture too short"
    ss = float(np.median(p[ss0:]))
    snr = 10 * np.log10(ss / (noise + 1e-20))
    if snr < 10:
        return None, f"too weak (SNR {snr:.0f} dB)"
    a = np.sqrt(np.clip(p - noise, 0, None) / max(ss - noise, 1e-20))
    above = np.nonzero(a >= 0.5)[0]
    if not len(above):
        return None, "no rising edge"
    i50 = int(above[0])
    below = np.nonzero(a[:i50] < 0.1)[0]
    i10 = int(below[-1] + 1) if len(below) else 0
    if i10 < int(0.001 * fs):
        return None, "carrier was already up"
    r90 = np.nonzero(a[i50:] >= 0.9)[0]
    i90 = i50 + int(r90[0]) if len(r90) else i50
    rise_ms = max((i90 - i10) / fs * 1000, 0.05)
    n_env = int(ENV_S * fs)
    env = _resample(a, i10, n_env, NPTS)
    ovs_amp = float(max(0.0, a[i10: i10 + n_env].max() - 1.0))
    # instantaneous frequency: amplitude-weighted (complex-averaged) discriminator
    z = x[1:] * np.conj(x[:-1])
    zs = _movavg(z, max(1, int(fs * 0.001)))
    f_inst = np.angle(zs) * fs / (2 * np.pi)
    st = slice(ss0 - 1 - int(0.04 * fs), None)
    f_sym = np.angle(_movavg(z, max(1, int(fs * 0.0001))))[st] * fs / (2 * np.pi)
    f_sym = f_sym[(a[1:][st] > 0.5)]
    if len(f_sym) < 100:
        return None, "carrier dropped straight away"
    lo, hi = np.percentile(f_sym, [5, 95])
    cfo = float((lo + hi) / 2)                    # midpoint of the outer levels: immune to the modulation
    if abs(cfo) > 3000:
        return None, f"signal is {cfo / 1000:+.1f} kHz off the channel (a neighbouring channel?)"
    n_f = int(FTRAJ_S * fs)
    a_f = a[1:]
    ftraj = _resample(f_inst - cfo, i10, n_f, NPTS)
    fmask = (_resample(a_f, i10, n_f, NPTS) >= 0.25).astype(float)
    ovs_hz = float(np.max(np.abs(ftraj) * fmask)) if fmask.any() else 0.0
    # settling: last time (within 60 ms) the 2 ms-smoothed frequency is outside the tolerance
    f2 = np.angle(_movavg(z, max(1, int(fs * 0.002)))) * fs / (2 * np.pi) - cfo
    steady_sd = float(np.std(f2[ss0:]))
    tol = max(150.0, 1.5 * steady_sd)
    n_s = int(0.060 * fs)
    seg = np.abs(f2[i10: i10 + n_s]) * (a_f[i10: i10 + n_s] >= 0.25)
    out = np.nonzero(seg > tol)[0]
    settle_ms = float((out[-1] + 1) / fs * 1000) if len(out) else 0.0
    # spectrum of the transient (1 ms before the 10 % point to 20 ms after)
    s0, s1 = max(0, i10 - int(0.001 * fs)), min(len(x), i10 + int(0.020 * fs))
    seg_x = x[s0:s1] * np.hanning(s1 - s0)
    nfft = 4096
    sp = np.abs(np.fft.fftshift(np.fft.fft(seg_x, nfft))) ** 2
    fr = (np.arange(nfft) - nfft / 2) * fs / nfft
    edges = np.linspace(-CHAN_HZ, CHAN_HZ, NPSD + 1)
    psd = np.array([sp[(fr >= edges[k]) & (fr < edges[k + 1])].mean() for k in range(NPSD)])
    psd = 10 * np.log10(psd / psd.max() + 1e-12)
    psd = np.clip(psd, -50, 0)
    feat = {
        "v": ALGO_VERSION,
        "snr": round(float(snr), 1),
        "level_db": round(float(10 * np.log10(ss + 1e-20)), 1),
        "rise_ms": round(rise_ms, 3),
        "settle_ms": round(settle_ms, 2),
        "cfo_hz": round(cfo, 1),
        "cfo_short_hz": round(cfo, 1),       # from the capture itself; cfo_hz is refined over the over
        "ppm": round(cfo / freq * 1e6, 4) if freq else 0.0,
        "ovs_hz": round(ovs_hz, 1),
        "ovs_amp": round(ovs_amp, 4),
        "steady_sd_hz": round(steady_sd, 1),
        "env": np.round(env, 4).tolist(),
        "ftraj": np.round(ftraj, 1).tolist(),
        "fmask": fmask.astype(int).tolist(),
        "psd": np.round(psd, 2).tolist(),
        "quality": round(float(np.clip((snr - 10) / 20, 0, 1)), 2),
    }
    return feat, ""


# ------------------------------------------------------------------ comparison
def components(a, b):
    """Per-feature normalised differences (1.0 = typical same-radio difference)."""
    d = {}
    d["ppm"] = abs(a["ppm"] - b["ppm"]) / FEATURES["ppm"][0]
    d["rise"] = abs(math.log(a["rise_ms"]) - math.log(b["rise_ms"])) / FEATURES["rise"][0]
    d["settle"] = abs(math.log(a["settle_ms"] + 0.5) - math.log(b["settle_ms"] + 0.5)) / FEATURES["settle"][0]
    d["ovs_hz"] = abs(math.log(a["ovs_hz"] + 50) - math.log(b["ovs_hz"] + 50)) / FEATURES["ovs_hz"][0]
    d["ovs_amp"] = abs(a["ovs_amp"] - b["ovs_amp"]) / FEATURES["ovs_amp"][0]
    ea, eb = np.asarray(a["env"]), np.asarray(b["env"])
    d["env"] = float(np.sqrt(np.mean((ea - eb) ** 2))) / FEATURES["env"][0]
    w = np.asarray(a["fmask"], float) * np.asarray(b["fmask"], float)
    if w.sum() >= 8:
        fa, fb = np.asarray(a["ftraj"]), np.asarray(b["ftraj"])
        rms = float(np.sqrt(np.sum(w * (fa - fb) ** 2) / w.sum()))
        d["ftraj"] = rms / (80.0 + 0.15 * max(a["ovs_hz"], b["ovs_hz"])) / FEATURES["ftraj"][0]
    pa, pb = np.asarray(a["psd"]), np.asarray(b["psd"])
    m = (pa > -45) | (pb > -45)
    if m.sum() >= 4:
        d["psd"] = float(np.sqrt(np.mean((pa[m] - pb[m]) ** 2))) / FEATURES["psd"][0]
    return d


def distance(a, b, mult=None):
    comp = components(a, b)
    snr = min(a.get("snr", 30), b.get("snr", 30))
    infl = 1.0 + max(0.0, 20.0 - snr) / 10.0                    # weak signals: be more forgiving
    num = den = 0.0
    for k, v in comp.items():
        w = FEATURES[k][1]
        s = (mult or {}).get(k, 1.0) * infl
        num += w * (v / s) ** 2
        den += w
    return math.sqrt(num / den) if den else 99.0, comp


def prob(D, cal=DEFAULT_CAL):
    a, b = cal
    z = a - b * D
    return 1.0 / (1.0 + math.exp(-max(-40, min(40, z))))


# ------------------------------------------------------------------ database
class FingerprintDB:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.RLock()
        self.feat_cache = {}
        self.cal = {"a": DEFAULT_CAL[0], "b": DEFAULT_CAL[1], "mult": {}, "pairs_same": 0, "pairs_diff": 0, "learned": False}
        self.cal_dirty = True
        with self.lock:
            c = self.con
            c.execute("""CREATE TABLE IF NOT EXISTS radios(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL,
                         notes TEXT DEFAULT '', created REAL)""")
            c.execute("""CREATE TABLE IF NOT EXISTS captures(id INTEGER PRIMARY KEY, ts REAL, freq REAL, mode TEXT,
                         dbm REAL, snr REAL, rise_ms REAL, settle_ms REAL, cfo_hz REAL, ppm REAL, ovs_hz REAL,
                         ovs_amp REAL, quality REAL, algo INTEGER, feat TEXT, iq BLOB, fs REAL, trig INTEGER,
                         radio_id INTEGER REFERENCES radios(id) ON DELETE SET NULL,
                         heard_call TEXT, heard_id TEXT, heard_mode TEXT, notes TEXT DEFAULT '')""")
            c.execute("CREATE INDEX IF NOT EXISTS cap_ts ON captures(ts)")
            c.execute("CREATE INDEX IF NOT EXISTS cap_radio ON captures(radio_id)")
            c.commit()

    # -- raw IQ, kept so fingerprints can be re-analysed by a later algorithm version
    @staticmethod
    def pack_iq(x):
        m = float(np.max(np.abs(x))) or 1.0
        q = np.empty(2 * len(x), np.int16)
        q[0::2] = np.round(x.real / m * 32000)
        q[1::2] = np.round(x.imag / m * 32000)
        return np.float32(m).tobytes() + zlib.compress(q.tobytes(), 6)

    @staticmethod
    def unpack_iq(blob):
        m = np.frombuffer(blob[:4], np.float32)[0]
        q = np.frombuffer(zlib.decompress(blob[4:]), np.int16).astype(np.float32) / 32000 * m
        return (q[0::2] + 1j * q[1::2]).astype(np.complex64)

    def add(self, meta, feat, iq=None):
        with self.lock:
            cur = self.con.execute(
                """INSERT INTO captures(ts,freq,mode,dbm,snr,rise_ms,settle_ms,cfo_hz,ppm,ovs_hz,ovs_amp,quality,algo,feat,iq,fs,trig)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (meta["t"], meta["freq"], meta.get("mode", ""), meta.get("dbm"), feat["snr"], feat["rise_ms"],
                 feat["settle_ms"], feat["cfo_hz"], feat["ppm"], feat["ovs_hz"], feat["ovs_amp"], feat["quality"],
                 feat["v"], json.dumps(feat), self.pack_iq(iq) if iq is not None else None, meta.get("fs"), meta.get("trig")))
            self.con.commit()
            cid = cur.lastrowid
            self.feat_cache[cid] = feat
            return cid

    def feat(self, cid):
        f = self.feat_cache.get(cid)
        if f is None:
            with self.lock:
                r = self.con.execute("SELECT feat FROM captures WHERE id=?", (cid,)).fetchone()
            if r:
                f = self.feat_cache[cid] = json.loads(r[0])
        return f

    def rows(self, limit=500, where="", args=()):
        with self.lock:
            cur = self.con.execute(
                f"""SELECT c.id,c.ts,c.freq,c.mode,c.dbm,c.snr,c.rise_ms,c.settle_ms,c.cfo_hz,c.ppm,c.ovs_hz,c.ovs_amp,
                    c.quality,c.radio_id,r.name,c.heard_call,c.heard_id,c.heard_mode,c.notes,c.iq IS NOT NULL
                    FROM captures c LEFT JOIN radios r ON r.id=c.radio_id {where} ORDER BY c.ts DESC LIMIT ?""",
                (*args, limit))
            keys = ["id", "ts", "freq", "mode", "dbm", "snr", "rise_ms", "settle_ms", "cfo_hz", "ppm", "ovs_hz", "ovs_amp",
                    "quality", "radio_id", "radio", "heard_call", "heard_id", "heard_mode", "notes", "has_iq"]
            return [dict(zip(keys, r)) for r in cur.fetchall()]

    def radios(self):
        with self.lock:
            cur = self.con.execute("""SELECT r.id,r.name,r.notes,r.created,COUNT(c.id),MAX(c.ts) FROM radios r
                                      LEFT JOIN captures c ON c.radio_id=r.id GROUP BY r.id ORDER BY r.name COLLATE NOCASE""")
            return [dict(zip(["id", "name", "notes", "created", "count", "last"], r)) for r in cur.fetchall()]

    def radio_id(self, name, create=True):
        name = (name or "").strip()[:60]
        if not name:
            return None
        with self.lock:
            r = self.con.execute("SELECT id FROM radios WHERE name=? COLLATE NOCASE", (name,)).fetchone()
            if r:
                return r[0]
            if not create:
                return None
            cur = self.con.execute("INSERT INTO radios(name,created) VALUES(?,?)", (name, time.time()))
            self.con.commit()
            return cur.lastrowid

    def label(self, ids, name):
        rid = self.radio_id(name) if name else None
        with self.lock:
            self.con.executemany("UPDATE captures SET radio_id=? WHERE id=?", [(rid, int(i)) for i in ids])
            self.con.execute("DELETE FROM radios WHERE id NOT IN (SELECT DISTINCT radio_id FROM captures WHERE radio_id IS NOT NULL)")
            self.con.commit()
        self.cal_dirty = True
        return rid

    def rename_radio(self, rid, name, notes=None):
        name = (name or "").strip()[:60]
        with self.lock:
            other = self.con.execute("SELECT id FROM radios WHERE name=? COLLATE NOCASE AND id<>?", (name, rid)).fetchone()
            if other:                                                # renaming onto an existing radio merges them
                self.con.execute("UPDATE captures SET radio_id=? WHERE radio_id=?", (other[0], rid))
                self.con.execute("DELETE FROM radios WHERE id=?", (rid,))
            elif name:
                self.con.execute("UPDATE radios SET name=? WHERE id=?", (name, rid))
            if notes is not None:
                self.con.execute("UPDATE radios SET notes=? WHERE id=?", (str(notes)[:500], other[0] if other else rid))
            self.con.commit()
        self.cal_dirty = True

    def set_heard(self, cid, call, rid, mode):
        with self.lock:
            self.con.execute("UPDATE captures SET heard_call=?, heard_id=?, heard_mode=? WHERE id=?", (call, rid, mode, cid))
            self.con.commit()

    def refine_cfo(self, cid, cfo, dur, secs, freq):
        f = self.feat(cid)
        if not f:
            return
        f = dict(f, cfo_hz=round(cfo, 1), ppm=round(cfo / freq * 1e6, 4) if freq else 0.0,
                 cfo_secs=round(secs, 2), over_s=dur)
        with self.lock:
            self.con.execute("UPDATE captures SET cfo_hz=?, ppm=?, feat=? WHERE id=?", (f["cfo_hz"], f["ppm"], json.dumps(f), cid))
            self.con.commit()
        self.feat_cache[cid] = f
        self.cal_dirty = True

    def set_notes(self, cid, notes):
        with self.lock:
            self.con.execute("UPDATE captures SET notes=? WHERE id=?", (str(notes)[:500], cid))
            self.con.commit()

    def delete(self, ids):
        with self.lock:
            self.con.executemany("DELETE FROM captures WHERE id=?", [(int(i),) for i in ids])
            self.con.execute("DELETE FROM radios WHERE id NOT IN (SELECT DISTINCT radio_id FROM captures WHERE radio_id IS NOT NULL)")
            self.con.commit()
        for i in ids:
            self.feat_cache.pop(int(i), None)
        self.cal_dirty = True

    def clear(self):
        with self.lock:
            self.con.execute("DELETE FROM captures")
            self.con.execute("DELETE FROM radios")
            self.con.commit()
            self.con.execute("VACUUM")
        self.feat_cache.clear()
        self.cal_dirty = True

    def iq(self, cid):
        with self.lock:
            r = self.con.execute("SELECT iq, fs, trig, freq FROM captures WHERE id=?", (cid,)).fetchone()
        if not r or r[0] is None:
            return None
        return self.unpack_iq(r[0]), r[1], r[2], r[3]

    def reanalyse(self):
        """Recompute every fingerprint that has its IQ stored (after an algorithm change)."""
        with self.lock:
            ids = [r[0] for r in self.con.execute("SELECT id FROM captures WHERE iq IS NOT NULL")]
        n = 0
        for cid in ids:
            got = self.iq(cid)
            if not got:
                continue
            feat, _ = analyse(got[0], got[1], got[2], got[3])
            if feat is None:
                continue
            old = self.feat(cid) or {}
            if "cfo_secs" in old:                                    # keep the offset refined over the whole over
                feat.update({k: old[k] for k in ("cfo_hz", "ppm", "cfo_secs", "over_s") if k in old})
            with self.lock:
                self.con.execute("""UPDATE captures SET snr=?,rise_ms=?,settle_ms=?,cfo_hz=?,ppm=?,ovs_hz=?,ovs_amp=?,
                                    quality=?,algo=?,feat=? WHERE id=?""",
                                 (feat["snr"], feat["rise_ms"], feat["settle_ms"], feat["cfo_hz"], feat["ppm"], feat["ovs_hz"],
                                  feat["ovs_amp"], feat["quality"], feat["v"], json.dumps(feat), cid))
            self.feat_cache[cid] = feat
            n += 1
        with self.lock:
            self.con.commit()
        self.cal_dirty = True
        return n

    # -- calibration from labelled captures
    def calibration(self):
        if not self.cal_dirty:
            return self.cal
        with self.lock:
            lab = self.con.execute("SELECT id, radio_id FROM captures WHERE radio_id IS NOT NULL ORDER BY ts DESC LIMIT 400").fetchall()
        feats = [(cid, rid, self.feat(cid)) for cid, rid in lab]
        feats = [f for f in feats if f[2]]
        same, diff = [], []
        for i in range(len(feats)):
            for j in range(i + 1, len(feats)):
                (same if feats[i][1] == feats[j][1] else diff).append((feats[i][2], feats[j][2]))
        mult = {}
        if len(same) >= 3:                                   # spread of each feature within a radio
            sums = {k: [] for k in FEATURES}
            for a, b in same[:3000]:
                for k, v in components(a, b).items():
                    sums[k].append(v * v)
            n0 = 10.0
            for k, v in sums.items():
                if v:
                    m2 = min(25.0, max(0.09, float(np.mean(v))))
                    mult[k] = math.sqrt((n0 + len(v) * m2) / (n0 + len(v)))
        a_, b_ = DEFAULT_CAL
        learned = False
        if len(same) >= 5 and len(diff) >= 5:                 # logistic fit of P(same | D), pulled towards the default
            rng = np.random.default_rng(1)
            s = same if len(same) <= 1500 else [same[i] for i in rng.choice(len(same), 1500, replace=False)]
            d = diff if len(diff) <= 1500 else [diff[i] for i in rng.choice(len(diff), 1500, replace=False)]
            X = np.array([distance(p, q, mult)[0] for p, q in s] + [distance(p, q, mult)[0] for p, q in d])
            y = np.array([1.0] * len(s) + [0.0] * len(d))
            wts = np.where(y == 1, 0.5 / len(s), 0.5 / len(d)) * len(y)     # balance the two classes
            th = np.array([a_, -b_])
            prior, lam = th.copy(), 2.0
            for _ in range(50):
                z = np.clip(th[0] + th[1] * X, -40, 40)
                pr = 1 / (1 + np.exp(-z))
                g = np.array([np.sum(wts * (pr - y)), np.sum(wts * (pr - y) * X)]) + lam * (th - prior)
                h = np.array([[np.sum(wts * pr * (1 - pr)), np.sum(wts * pr * (1 - pr) * X)],
                              [np.sum(wts * pr * (1 - pr) * X), np.sum(wts * pr * (1 - pr) * X * X)]]) + lam * np.eye(2)
                step = np.linalg.solve(h, g)
                th -= step
                if np.max(np.abs(step)) < 1e-6:
                    break
            if th[1] < -0.3:                                   # sane: probability falls with distance
                a_, b_ = float(th[0]), float(-th[1])
                learned = True
        self.cal = {"a": a_, "b": b_, "mult": mult, "pairs_same": len(same), "pairs_diff": len(diff), "learned": learned}
        self.cal_dirty = False
        return self.cal

    def compare(self, fa, fb):
        cal = self.calibration()
        D, comp = distance(fa, fb, cal["mult"])
        return prob(D, (cal["a"], cal["b"])), D, comp

    def matches(self, cid, limit=15, pool=600):
        """Most likely same-radio candidates for capture cid: named radios (best of their captures) and single captures."""
        fa = self.feat(cid)
        if not fa:
            return {"radios": [], "captures": []}
        rows = [r for r in self.rows(pool) if r["id"] != cid]
        caps, per_radio = [], {}
        for r in rows:
            fb = self.feat(r["id"])
            if not fb:
                continue
            p, D, comp = self.compare(fa, fb)
            item = {"id": r["id"], "p": round(p, 4), "D": round(D, 3), "ts": r["ts"], "freq": r["freq"],
                    "radio": r["radio"], "radio_id": r["radio_id"], "heard_call": r["heard_call"],
                    "comp": {k: round(v, 2) for k, v in comp.items()}}
            caps.append(item)
            if r["radio_id"] is not None:
                per_radio.setdefault(r["radio_id"], []).append(item)
        caps.sort(key=lambda m: -m["p"])
        rad = []
        for rid, items in per_radio.items():
            Ds = sorted(m["D"] for m in items)
            Dm = float(np.mean(Ds[: max(1, min(3, len(Ds)))]))      # mean of its 3 closest key-ups
            cal = self.calibration()
            rad.append({"radio_id": rid, "radio": items[0]["radio"], "n": len(items), "D": round(Dm, 3),
                        "p": round(prob(Dm, (cal["a"], cal["b"])), 4), "best_id": min(items, key=lambda m: m["D"])["id"]})
        rad.sort(key=lambda m: -m["p"])
        return {"radios": rad[:limit], "captures": caps[:limit]}

    def matrix(self, ids):
        feats = [self.feat(i) for i in ids]
        n = len(ids)
        P = [[1.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if feats[i] and feats[j]:
                    p = round(self.compare(feats[i], feats[j])[0], 3)
                else:
                    p = 0.0
                P[i][j] = P[j][i] = p
        return P

    def groups(self, rows, thresh=0.5):
        """Average-linkage clustering of captures into 'probable same radio' groups."""
        ids = [r["id"] for r in rows]
        if not ids:
            return []
        P = np.array(self.matrix(ids))
        clusters = [[i] for i in range(len(ids))]
        while len(clusters) > 1:
            best, bi, bj = thresh, -1, -1
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    m = float(np.mean(P[np.ix_(clusters[i], clusters[j])]))
                    if m > best:
                        best, bi, bj = m, i, j
            if bi < 0:
                break
            clusters[bi] += clusters.pop(bj)
        out = []
        for c in clusters:
            members = [rows[i] for i in c]
            names = sorted({m["radio"] for m in members if m["radio"]})
            calls = sorted({m["heard_call"] for m in members if m["heard_call"]})
            coh = float(np.mean(P[np.ix_(c, c)][~np.eye(len(c), dtype=bool)])) if len(c) > 1 else 1.0
            out.append({"ids": [ids[i] for i in c], "n": len(c), "radios": names, "calls": calls[:6],
                        "cohesion": round(coh, 3), "last": max(m["ts"] for m in members),
                        "freqs": sorted({round(m["freq"]) for m in members})[:6]})
        out.sort(key=lambda g: (-g["n"], -g["last"]))
        return out


# ------------------------------------------------------------------ service used by the app
class RFPrint:
    """Glue: capture -> background analysis -> database -> event to the window."""

    def __init__(self, db_path, emit, post_log):
        self.db = FingerprintDB(db_path)
        self.emit, self.post_log = emit, post_log
        self.cap = KeyUpCapture(self._queued, self._cfo)
        self.tokens = {}                 # capture token -> database id
        self.q = queue.Queue(maxsize=20)
        self.recent = []                 # (t, freq, capture id) of the last few key-ups, for call linking
        self.keep_iq = True
        self.stats = {"captured": 0, "rejected": 0, "last_reject": ""}
        threading.Thread(target=self._worker, daemon=True).start()

    def _queued(self, x, meta):
        try:
            self.q.put_nowait(("cap", x, meta))
        except queue.Full:
            pass

    def _cfo(self, token, cfo, dur, secs):
        try:
            self.q.put_nowait(("cfo", token, cfo, dur, secs))
        except queue.Full:
            pass

    def feed(self, x, fs, freq, thresh_db, extra):
        self.cap.configure(fs, thresh_db)
        self.cap.feed(x, freq, extra)

    def reset(self):
        self.cap.reset()

    def _worker(self):
        while True:
            job = self.q.get()
            if job[0] == "cfo":
                try:
                    self._refine(*job[1:])
                except Exception as e:
                    self.post_log(f"Fingerprint offset refine failed: {e}", "warn")
                continue
            _, x, meta = job
            try:
                feat, why = analyse(x, meta["fs"], meta["trig"], meta["freq"])
                if feat is None:
                    self.stats["rejected"] += 1
                    self.stats["last_reject"] = why
                    self.emit("rfp_reject", {"freq": meta["freq"], "why": why, "t": meta["t"]})
                    continue
                feat["agc"] = bool(meta.get("agc"))
                k = meta.get("dbm_k")
                meta["dbm"] = round(feat["level_db"] + k, 1) if k is not None else None
                cid = self.db.add(meta, feat, x if self.keep_iq else None)
                self.tokens[meta.get("token")] = cid
                if len(self.tokens) > 50:
                    self.tokens.pop(next(iter(self.tokens)))
                self.recent = [r for r in self.recent if meta["t"] - r[0] < 30][-20:] + [(meta["t"], meta["freq"], cid)]
                self.stats["captured"] += 1
                m = self.db.matches(cid, limit=5)
                row = self.db.rows(1, "WHERE c.id=?", (cid,))[0]
                self.emit("rfp", {"capture": row, "matches": m})
                best = m["radios"][0] if m["radios"] else None
                bc = m["captures"][0] if m["captures"] else None
                txt = f"Key-up #{cid} at {meta['freq'] / 1e6:.5f} MHz: rise {feat['rise_ms']:.2f} ms, offset {feat['cfo_hz']:+.0f} Hz"
                if best and best["p"] >= 0.5:
                    txt += f" - likely {best['radio']} ({best['p'] * 100:.0f} %)"
                elif bc:
                    txt += f" - closest #{bc['id']} ({bc['p'] * 100:.0f} %)"
                self.post_log(txt, "info")
            except Exception as e:
                self.post_log(f"Fingerprint analysis failed: {e}", "warn")

    def _refine(self, token, cfo, dur, secs):
        cid = self.tokens.get(token)
        if cid is None:
            return
        row = self.db.rows(1, "WHERE c.id=?", (cid,))
        if not row:
            return
        self.db.refine_cfo(cid, cfo, dur, secs, row[0]["freq"])
        row = self.db.rows(1, "WHERE c.id=?", (cid,))[0]
        self.emit("rfp_update", {"capture": row, "matches": self.db.matches(cid, limit=5)})

    def on_call(self, call, rid, mode, freq):
        """A call was decoded: attach it to a key-up on this frequency in the last few seconds."""
        now = time.time()
        for t, f, cid in reversed(self.recent):
            if now - t < 4.0 and abs(f - freq) < 3000:
                row = self.db.rows(1, "WHERE c.id=?", (cid,))
                if row and not row[0]["heard_call"]:
                    self.db.set_heard(cid, call, rid, mode)
                    self.emit("rfp_heard", {"id": cid, "heard_call": call, "heard_id": rid, "heard_mode": mode})
                break
