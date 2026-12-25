"""
sstv.py - SSTV receiver: VIS detection + image decoding for the common amateur modes.

Input is the complex (analytic) USB baseband at 48 kHz, filtered to the SSTV tone band,
so the instantaneous frequency of the signal *is* the audio tone frequency
(1200 Hz sync, 1500 Hz black ... 2300 Hz white, 1900 Hz VIS leader).

Decoding works on a 12 kHz track of tone frequency.  Lines are located from their sync
pulses (searched near the predicted position, with a straight-line fit through the sync
times found so far), which corrects slant from clock differences.  A tuning error is
measured on the VIS leader (should be 1900 Hz) and removed.
"""
import struct
import zlib

import numpy as np

FS_IN = 48_000
DEC = 4
FS = FS_IN // DEC          # 12 kHz frequency track

# Mode tables.  Times in ms.  'segs' are (channel, start, duration) relative to the start of
# the line's sync pulse; channels: R G B (RGB modes), Y Y2 U(=B-Y) V(=R-Y) (YUV modes).
# 'first_sync' = where the first line's sync starts, measured from the end of the VIS code.
MODES = {}


def _martin(name, vis, c, dbl=False):
    s, p = 4.862, 0.572
    MODES[vis] = dict(name=name, w=320, h=256, line=s + 4 * p + 3 * c, sync=s, first_sync=0.0, dbl=dbl,
                      segs=[("G", s + p, c), ("B", s + 2 * p + c, c), ("R", s + 3 * p + 2 * c, c)])


def _wraase(name, vis, pt):
    # Wraase SC-2: sync, porch, then R, G, B back-to-back (no channel separators).
    s, p = 5.5225, 0.5
    c = 320 * pt
    r0 = s + p
    MODES[vis] = dict(name=name, w=320, h=256, line=s + p + 3 * c, sync=s, first_sync=0.0,
                      segs=[("R", r0, c), ("G", r0 + c, c), ("B", r0 + 2 * c, c)])


def _pasokon(name, vis, sync, porch, septr, pt, line):
    # Pasokon: sync, porch, R, septr, G, septr, B (RGB). 640 px wide.
    c = 640 * pt
    r0 = sync + porch
    g0 = r0 + c + septr
    b0 = g0 + c + septr
    MODES[vis] = dict(name=name, w=640, h=496, line=line, sync=sync, first_sync=0.0,
                      segs=[("R", r0, c), ("G", g0, c), ("B", b0, c)])


def _scottie(name, vis, c):
    MODES[vis] = dict(name=name, w=320, h=256, line=13.5 + 3 * c, sync=9.0, first_sync=9.0 + 3.0 + 2 * c,
                      segs=[("G", -2 * c - 1.5, c), ("B", -c, c), ("R", 10.5, c)])


def _pd(name, vis, c, w, h):
    s, p = 20.0, 2.08
    MODES[vis] = dict(name=name, w=w, h=h, line=s + p + 4 * c, sync=s, first_sync=0.0, pairs=True,
                      segs=[("Y", s + p, c), ("V", s + p + c, c), ("U", s + p + 2 * c, c), ("Y2", s + p + 3 * c, c)])


_martin("Martin M1", 44, 146.432)
_martin("Martin M2", 40, 73.216)
_martin("Martin M3", 36, 146.432, dbl=True)   # M1 line timing, 128 lines x 2 px (KB4YZ)
_martin("Martin M4", 32, 73.216, dbl=True)    # M2 line timing, 128 lines x 2 px (KB4YZ)
_scottie("Scottie S1", 60, 138.240)
_scottie("Scottie S2", 56, 88.064)
_scottie("Scottie DX", 76, 345.600)
_wraase("Wraase SC2-180", 55, 0.734532)       # very common on 20 m
_wraase("Wraase SC2-120", 63, 0.489039081)
_pd("PD50", 93, 91.520, 320, 256)
_pd("PD90", 99, 170.240, 320, 256)
_pd("PD120", 95, 121.600, 640, 496)
_pd("PD160", 98, 195.584, 512, 400)
_pd("PD180", 96, 183.040, 640, 496)
_pd("PD240", 97, 244.480, 640, 496)
_pd("PD290", 94, 228.800, 800, 616)
_pasokon("Pasokon P3", 113, 5.208, 1.042, 1.042, 0.2083, 409.375)
_pasokon("Pasokon P5", 114, 7.813, 1.563, 1.563, 0.3125, 614.065)
_pasokon("Pasokon P7", 115, 10.417, 2.083, 2.083, 0.4167, 818.747)
MODES[8] = dict(name="Robot 36", w=320, h=240, line=150.0, sync=9.0, first_sync=0.0, robot36=True,
                segs=[("Y", 12.0, 88.0), ("C", 106.0, 44.0)])
MODES[12] = dict(name="Robot 72", w=320, h=240, line=300.0, sync=9.0, first_sync=0.0,
                 segs=[("Y", 12.0, 138.0), ("V", 156.0, 69.0), ("U", 231.0, 69.0)])
# Robot 24 (VIS 4): published specs are ambiguous; decoded with the Robot 36 structure (best effort).
MODES[4] = dict(name="Robot 24", w=320, h=240, line=150.0, sync=9.0, first_sync=0.0, robot36=True,
                segs=[("Y", 12.0, 88.0), ("C", 106.0, 44.0)])

MODE_NAMES = {v: m["name"] for v, m in MODES.items()}


def yuv_to_rgb(y, u, v):
    """SSTV YUV (as used by Robot / PD; values 0-255, chroma centred on 128) -> uint8 RGB."""
    r = y + 1.402 * (v - 128)
    g = y - 0.344 * (u - 128) - 0.714 * (v - 128)
    b = y + 1.772 * (u - 128)
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def write_png(path, rgb):
    """Minimal PNG writer (no Pillow needed)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


class SSTVDecoder:
    """feed() returns a list of events: ('start', mode dict), ('rows', y0, uint8 RGB rows),
    ('end', full image, mode dict)."""

    def __init__(self):
        self.prev = np.complex64(1)
        self.rem_f = np.zeros(0, np.float64)
        self.rem_p = np.zeros(0, np.float64)
        self.track = np.zeros(0, np.float32)    # 12 kHz tone frequency
        self.base = 0                            # absolute sample index of track[0]
        self.state = "vis"
        self.offset = 0.0                        # Hz, tuning error
        self.vis_pos = 0
        self.status = "Waiting for VIS"
        self.mode = None
        self.img = None
        self.manual_mode = None                  # force a mode (no VIS) - not used by default
        self.slant = 1.0                         # manual line-length trim (1.0 = nominal)

    # ---------- input
    def feed(self, z):
        z = np.asarray(z, np.complex64)
        if not len(z):
            return []
        zz = np.concatenate(([self.prev], z))
        self.prev = z[-1]
        f = np.angle(zz[1:] * np.conj(zz[:-1])) * FS_IN / (2 * np.pi)
        p = np.abs(z).astype(np.float64) ** 2
        f = np.concatenate((self.rem_f, f))
        p = np.concatenate((self.rem_p, p))
        n = len(f) // DEC
        self.rem_f, self.rem_p = f[n * DEC:], p[n * DEC:]
        fb, pb = f[: n * DEC].reshape(n, DEC), p[: n * DEC].reshape(n, DEC)
        fr = (fb * pb).sum(1) / (pb.sum(1) + 1e-30)          # power-weighted: robust in noise
        # light smoothing (3 taps at 12 kHz) - keeps pixel detail
        fr = np.convolve(np.concatenate((self.track[-2:], fr)), np.ones(3) / 3, "valid") if len(self.track) >= 2 else fr
        self.track = np.concatenate((self.track, fr.astype(np.float32)))
        ev = []
        if self.state == "vis":
            ev += self._hunt_vis()
        if self.state == "image":
            ev += self._decode_lines()
        # keep memory bounded: when hunting, ~3 s is enough; when decoding keep from line start
        keep_from = len(self.track) - 3 * FS if self.state == "vis" else self._needed_from()
        if keep_from > 0:
            self.track = self.track[keep_from:]
            self.base += keep_from
        return ev

    def _needed_from(self):
        m = self.mode
        if m is None:
            return 0
        i = self.line
        pos = self._predict(i) + min(s for _, s, _ in m["segs"]) * FS / 1000 - 0.05 * FS
        return int(pos) - self.base

    # ---------- VIS:  1900 leader 300 ms, 1200 break 10 ms, 1900 leader 300 ms,
    #                  1200 start bit 30 ms, 7 data bits + parity (1100 = 1, 1300 = 0), 1200 stop 30 ms
    def _hunt_vis(self):
        t = self.track
        ms = FS // 1000
        need = int(0.31 * FS)
        start = getattr(self, "_vis_scan", 0) - self.base
        start = max(start, need)
        end = len(t) - int(0.300 * FS)                  # room for start + 8 bits + stop
        ev = []
        if end <= start:
            return ev
        # candidate start-bit edges: tone goes from ~1900 to ~1200
        lead = (np.abs(t - 1900 - self.offset) < 120)
        low = (t < 1350)
        cands = np.flatnonzero(low[start:end] & ~low[start - 1:end - 1]) + start
        for i in cands.tolist():
            if lead[i - 30 * ms:i - 2 * ms].mean() > 0.6 and lead[i - need:i].mean() > 0.55:
                off = float(np.median(t[i - 250 * ms:i - 5 * ms])) - 1900.0
                if abs(off) < 250:
                    sb = t[i + 3 * ms:i + 27 * ms].mean() - off
                    if 1100 < sb < 1300:
                        bits = []
                        for k in range(8):
                            a = i + int((30 + 30 * k + 5) * ms)
                            v = t[a:a + 20 * ms].mean() - off
                            bits.append(1 if v < 1200 else 0)
                        code = sum(b << k for k, b in enumerate(bits[:7]))
                        par_ok = (sum(bits[:7]) & 1) == bits[7]
                        if code in MODES and par_ok:
                            self.offset = off
                            self._start_image(code, i + int(300 * ms))
                            self._vis_scan = self.base + len(self.track)
                            ev.append(("start", self.mode))
                            return ev
        self._vis_scan = self.base + end
        return ev

    def start_manual(self, code):
        """Begin decoding a mode immediately (for pictures that started without a VIS)."""
        if code in MODES:
            self.offset = 0.0
            self._start_image(code, self.base + len(self.track))
            return [("start", self.mode)]
        return []

    def set_slant(self, mult):
        """Manual line-length trim to straighten a slanted picture (1.0 = nominal)."""
        self.slant = max(0.97, min(1.03, float(mult)))
        if self.state == "image" and self.mode:
            self.L = self.mode["line"] * FS / 1000 * self.slant

    def reset(self):
        """Abandon the current decode and go back to hunting for a VIS header."""
        self.state = "vis"
        self.mode = None
        self.status = "Waiting for VIS"
        self._vis_scan = self.base + len(self.track)

    def _start_image(self, code, vis_end_local):
        m = MODES[code]
        self.mode = dict(m, vis=code)
        self.state = "image"
        self.line = 0
        self.rows_done = 0
        self.fails = 0
        L = m["line"] * FS / 1000 * self.slant
        self.L = L
        self.t0 = self.base + vis_end_local + m["first_sync"] * FS / 1000   # absolute sync of line 0
        self.found = []                                                    # (line, abs sync pos)
        self.locked = False                                                # set once sync locks well (real picture)
        h = m["h"] // 2 if (m.get("pairs") or m.get("dbl")) else m["h"]
        self.nlines = h
        self.img = np.zeros((m["h"], m["w"], 3), np.uint8)
        self.chroma_prev = None
        self.status = f"{m['name']}: receiving"

    def _predict(self, i):
        if len(self.found) >= 3:
            a = np.array(self.found, float)
            b, c = np.polyfit(a[:, 0], a[:, 1], 1)
            if abs(b / self.L - 1) < 0.01:              # within 1 %: believable clock error
                return c + b * i
        if self.found:
            j, p = self.found[-1]
            return p + (i - j) * self.L
        return self.t0 + i * self.L

    def _find_sync(self, pred):
        m = self.mode
        sl = int(m["sync"] * FS / 1000)
        # Wide window to ACQUIRE the first syncs (a real transmission's sync can sit well off the
        # predicted position), then a tight window to TRACK once the timing is locked.
        acq = len(self.found) < 3
        w = int((0.030 if acq else 0.004) * FS)          # +/- 30 ms acquiring, +/- 4 ms tracking
        a = int(round(pred)) - self.base - w
        a = max(0, a)                                    # keep the window on the retained track
        b = a + 2 * w + sl + 1
        if b > len(self.track):
            return None
        q = (self.track[a:b] - self.offset < 1350).astype(np.float32)
        cs = np.concatenate(([0.0], np.cumsum(q)))
        k = np.arange(0, b - a - sl)
        score = (cs[k + sl] - cs[k]) / sl
        good = np.flatnonzero(score >= 0.6)
        if len(good) == 0:
            return None
        # pick the qualifying sync-length pulse NEAREST the prediction - not the earliest, so an
        # adjacent low-tone run (e.g. the VIS stop bit before line 0's sync) can't capture it.
        pk = int(round(pred)) - self.base - a            # prediction's index within the window
        j = int(good[np.argmin(np.abs(good - pk))])
        best = good[(good >= j - 3) & (good <= j + 3)]
        return self.base + a + float(best.mean())

    def _pixels(self, sync_abs, start_ms, dur_ms, width):
        """Mean tone over each pixel -> 0..255 (1500 Hz black, 2300 Hz white)."""
        t0 = sync_abs - self.base + start_ms * FS / 1000
        edges = t0 + np.arange(width + 1) * (dur_ms * FS / 1000) / width
        tr = self.track.astype(np.float64) - self.offset
        cs = np.concatenate(([0.0], np.cumsum(tr)))
        ce = np.interp(edges, np.arange(len(cs)), cs)
        v = np.diff(ce) / np.diff(edges)
        return np.clip((v - 1500.0) / 800.0 * 255.0, 0, 255)

    def _decode_lines(self):
        ev = []
        m = self.mode
        while self.state == "image":
            i = self.line
            pred = self._predict(i)
            last_end = max(s + d for _, s, d in m["segs"])
            if pred - self.base + (last_end + 6) * FS / 1000 > len(self.track):
                break                                           # not all of this line has arrived yet
            pos = self._find_sync(pred)
            tol = (0.030 if len(self.found) < 3 else 0.004) * FS   # match the acquire/track window
            if pos is not None and abs(pos - pred) < tol:
                self.found.append((i, pos))
                self.found = self.found[-60:]
                self.fails = 0
                pos = self._predict(i)                           # use the smoothed fit
            else:
                self.fails += 1
                pos = pred
            ch = {c: self._pixels(pos, s, d, m["w"]) for c, s, d in m["segs"]}
            y0, rows = self._compose(i, ch)
            if rows is not None:
                self.img[y0:y0 + len(rows)] = rows
                ev.append(("rows", y0, rows))
            self.line += 1
            self.status = f"{m['name']}: line {min(self.line, self.nlines)}/{self.nlines}"
            # a real picture locks sync early (most of the first lines found) -> commit to the
            # whole frame; noise can fake the odd sync, so require a strong early ratio
            if not self.locked and self.line >= 12 and len(self.found) >= self.line * 0.6:
                self.locked = True
            # finish at the last line; otherwise bail only on a FALSE VIS (never locked),
            # not mid-picture - a locked decode runs the whole frame even through fades/noise
            if self.line >= self.nlines or (not self.locked and self.fails > 20 and self.line > 10 and len(self.found) < self.line // 3):
                ev.append(("end", self.img.copy(), m))
                self.state = "vis"
                self.mode = None
                self._vis_scan = self.base + int(pos - self.base)
                self.status = "Waiting for VIS"
                break
        return ev

    def _compose(self, i, ch):
        m = self.mode
        if "R" in ch:
            row = np.stack([ch["R"], ch["G"], ch["B"]], -1).astype(np.uint8)
            if m.get("dbl"):                    # one transmitted line, two image rows (Martin M3/M4)
                return 2 * i, np.stack([row, row])
            return i, row[None]
        if m.get("pairs"):                      # PD: one sync carries two image rows
            rows = np.stack([yuv_to_rgb(ch["Y"], ch["U"], ch["V"]), yuv_to_rgb(ch["Y2"], ch["U"], ch["V"])])
            return 2 * i, rows
        if m.get("robot36"):                    # even lines carry R-Y, odd lines B-Y
            if i % 2 == 0:
                self.chroma_prev = (ch["Y"], ch["C"])
                return i, None
            y_even, v = self.chroma_prev if self.chroma_prev else (ch["Y"], np.full_like(ch["C"], 128))
            u = ch["C"]
            rows = np.stack([yuv_to_rgb(y_even, u, v), yuv_to_rgb(ch["Y"], u, v)])
            return i - 1, rows
        return i, yuv_to_rgb(ch["Y"], ch["U"], ch["V"])[None]
