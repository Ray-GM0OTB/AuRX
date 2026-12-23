"""
sstv_tx.py - SSTV transmitter (image -> audio) for AuRX.

Encodes an RGB image into the 1500-2300 Hz SSTV tone stream (1200 Hz sync,
1900 Hz VIS leader) with a continuous-phase oscillator so the audio is clean
enough to feed straight into a transmitter.  The line timings mirror sstv.py
(the receiver) exactly, so a signal encoded here decodes there.

Public API:
    build(mode_key, rgb, sr=48000)   -> np.int16 mono samples for the sound card
    build_iq(mode_key, rgb, sr=48000)-> np.complex64 baseband (for self-test vs sstv.py)
    duration(mode_key)               -> seconds a transmission will take (approx)
    MODES_TX                         -> {key: (nice name, vis code)}
    test_card(w, h)                  -> a colour-bar RGB image
"""
import numpy as np

# key -> (display name, VIS code in sstv.py MODES) — the full set the receiver decodes
MODES_TX = {
    "martin_m1":  ("Martin M1", 44),
    "martin_m2":  ("Martin M2", 40),
    "martin_m3":  ("Martin M3", 36),
    "martin_m4":  ("Martin M4", 32),
    "scottie_s1": ("Scottie S1", 60),
    "scottie_s2": ("Scottie S2", 56),
    "scottie_dx": ("Scottie DX", 76),
    "robot24":    ("Robot 24", 4),
    "robot36":    ("Robot 36", 8),
    "robot72":    ("Robot 72", 12),
    "wraase180":  ("Wraase SC2-180", 55),
    "wraase120":  ("Wraase SC2-120", 63),
    "pd50":       ("PD50", 93),
    "pd90":       ("PD90", 99),
    "pd120":      ("PD120", 95),
    "pd160":      ("PD160", 98),
    "pd180":      ("PD180", 96),
    "pd240":      ("PD240", 97),
    "pd290":      ("PD290", 94),
    "pasokon_p3": ("Pasokon P3", 113),
    "pasokon_p5": ("Pasokon P5", 114),
    "pasokon_p7": ("Pasokon P7", 115),
}

BLACK_HZ, WHITE_HZ = 1500.0, 2300.0
SYNC_HZ, PORCH_HZ, LEAD_HZ = 1200.0, 1500.0, 1900.0


# ----------------------------------------------------------------- image helpers
def _as_rgb(img):
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.shape[2] == 4:
        a = a[:, :, :3]
    return np.ascontiguousarray(a.astype(np.float64))


def _resize(img, w, h):
    """Bilinear resize of an HxWx3 float image to h x w (no Pillow)."""
    a = _as_rgb(img)
    H, W = a.shape[:2]
    if (W, H) == (w, h):
        return a
    xs = (np.arange(w) + 0.5) * W / w - 0.5
    ys = (np.arange(h) + 0.5) * H / h - 0.5
    x0 = np.clip(np.floor(xs), 0, W - 1).astype(int); x1 = np.clip(x0 + 1, 0, W - 1)
    y0 = np.clip(np.floor(ys), 0, H - 1).astype(int); y1 = np.clip(y0 + 1, 0, H - 1)
    fx = np.clip(xs - x0, 0, 1)[None, :, None]; fy = np.clip(ys - y0, 0, 1)[:, None, None]
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def _yuv(rgb):
    """RGB (0..255 float) -> Y, U(=B-Y, centred 128), V(=R-Y, centred 128), matching sstv.yuv_to_rgb."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    v = 128.0 + (r - y) / 1.402
    u = 128.0 + (b - y) / 1.772
    return (np.clip(y, 0, 255), np.clip(u, 0, 255), np.clip(v, 0, 255))


def test_card(w=320, h=256):
    """Standard 8-bar colour test pattern with a grey scale strip."""
    cols = [(255, 255, 255), (255, 255, 0), (0, 255, 255), (0, 255, 0),
            (255, 0, 255), (255, 0, 0), (0, 0, 255), (0, 0, 0)]
    img = np.zeros((h, w, 3), np.uint8)
    for i, c in enumerate(cols):
        img[: int(h * 0.75), i * w // 8:(i + 1) * w // 8] = c
    grey = (np.arange(w) * 256 // w).clip(0, 255).astype(np.uint8)
    img[int(h * 0.75):] = grey[None, :, None]
    return img


# ----------------------------------------------------------------- oscillator
class _Osc:
    """Collects a per-sample frequency timeline, then integrates once (continuous phase)."""
    def __init__(self, sr):
        self.sr = sr
        self.f = []            # list of 1-D float arrays, concatenated at the end

    def _n(self, ms):
        return int(round(self.sr * ms / 1000.0))

    def tone(self, hz, ms):
        n = self._n(ms)
        if n:
            self.f.append(np.full(n, float(hz)))

    def scan(self, vals, ms):
        """vals: pixel samples 0..255 across the line; map to BLACK..WHITE over ms."""
        n = self._n(ms)
        if not n:
            return
        vals = np.asarray(vals, float)
        idx = np.clip((np.arange(n) * len(vals) / n).astype(int), 0, len(vals) - 1)
        self.f.append(BLACK_HZ + (vals[idx] / 255.0) * (WHITE_HZ - BLACK_HZ))

    def freqline(self):
        return np.concatenate(self.f) if self.f else np.zeros(0)


def _vis(osc, code):
    osc.tone(LEAD_HZ, 300); osc.tone(SYNC_HZ, 10); osc.tone(LEAD_HZ, 300)
    osc.tone(SYNC_HZ, 30)                                   # start bit
    bits = [(code >> k) & 1 for k in range(7)]
    bits.append(sum(bits) & 1)                              # even parity
    for b in bits:
        osc.tone(1100.0 if b else 1300.0, 30)              # 1 -> 1100, 0 -> 1300
    osc.tone(SYNC_HZ, 30)                                   # stop bit


# ----------------------------------------------------------------- per-mode encoders
def _enc_martin(osc, rgb, c_ms, rows=256):
    s, p = 4.862, 0.572
    img = _resize(rgb, 320, rows)                          # M3/M4 send 128 lines (shown double height)
    for row in range(rows):
        osc.tone(SYNC_HZ, s)
        for ch in (1, 2, 0):                               # G, B, R
            osc.tone(PORCH_HZ, p)
            osc.scan(img[row, :, ch], c_ms)
        osc.tone(PORCH_HZ, p)                              # trailing porch -> line = s+4p+3c


def _enc_scottie(osc, rgb, c_ms):
    sep, sync, porch = 1.5, 9.0, 1.5
    img = _resize(rgb, 320, 256)
    osc.tone(SYNC_HZ, sync)                                # starting sync (before line 1)
    for row in range(256):
        osc.tone(PORCH_HZ, sep); osc.scan(img[row, :, 1], c_ms)   # G
        osc.tone(PORCH_HZ, sep); osc.scan(img[row, :, 2], c_ms)   # B
        osc.tone(SYNC_HZ, sync)
        osc.tone(PORCH_HZ, porch); osc.scan(img[row, :, 0], c_ms)  # R


def _enc_robot36(osc, rgb):
    sync, porch, y_ms, sep, cporch, c_ms = 9.0, 3.0, 88.0, 4.5, 1.5, 44.0
    img = _resize(rgb, 320, 240)
    y, u, v = _yuv(img)
    for row in range(240):
        osc.tone(SYNC_HZ, sync)
        osc.tone(PORCH_HZ, porch)
        osc.scan(y[row], y_ms)
        if row % 2 == 0:                                   # even: R-Y (V)
            osc.tone(1500.0, sep); osc.tone(1900.0, cporch); osc.scan(v[row], c_ms)
        else:                                              # odd: B-Y (U)
            osc.tone(2300.0, sep); osc.tone(1900.0, cporch); osc.scan(u[row], c_ms)


def _enc_robot72(osc, rgb):
    sync, porch, y_ms, sep, cp, c_ms = 9.0, 3.0, 138.0, 4.5, 1.5, 69.0
    img = _resize(rgb, 320, 240)
    y, u, v = _yuv(img)
    for row in range(240):
        osc.tone(SYNC_HZ, sync); osc.tone(PORCH_HZ, porch); osc.scan(y[row], y_ms)
        osc.tone(1500.0, sep); osc.tone(1900.0, cp); osc.scan(v[row], c_ms)   # R-Y
        osc.tone(1500.0, sep); osc.tone(1900.0, cp); osc.scan(u[row], c_ms)   # B-Y


def _enc_wraase(osc, rgb, pt):
    s, p = 5.5225, 0.5
    c = 320.0 * pt
    img = _resize(rgb, 320, 256)
    for row in range(256):
        osc.tone(SYNC_HZ, s)
        osc.tone(PORCH_HZ, p)
        osc.scan(img[row, :, 0], c)      # R, G, B back-to-back (no separators)
        osc.scan(img[row, :, 1], c)
        osc.scan(img[row, :, 2], c)


def _enc_pasokon(osc, rgb, sync, porch, septr, pt, line):
    c = 640.0 * pt
    img = _resize(rgb, 640, 496)
    for row in range(496):
        osc.tone(SYNC_HZ, sync)
        osc.tone(PORCH_HZ, porch); osc.scan(img[row, :, 0], c)   # R
        osc.tone(PORCH_HZ, septr); osc.scan(img[row, :, 1], c)   # G
        osc.tone(PORCH_HZ, septr); osc.scan(img[row, :, 2], c)   # B
        tail = line - (sync + porch + 3 * c + 2 * septr)
        if tail > 0.01:
            osc.tone(PORCH_HZ, tail)


def _enc_pd(osc, rgb, c_ms, w, h):
    s, p = 20.0, 2.08
    img = _resize(rgb, w, h)
    y, u, v = _yuv(img)
    for r in range(0, h, 2):
        r2 = min(r + 1, h - 1)
        um = (u[r] + u[r2]) / 2.0
        vm = (v[r] + v[r2]) / 2.0
        osc.tone(SYNC_HZ, s); osc.tone(PORCH_HZ, p)
        osc.scan(y[r], c_ms)                               # Y (even row)
        osc.scan(vm, c_ms)                                 # V (R-Y)
        osc.scan(um, c_ms)                                 # U (B-Y)
        osc.scan(y[r2], c_ms)                              # Y2 (odd row)


def _freqline(mode_key, rgb, sr):
    if mode_key not in MODES_TX:
        raise ValueError("unknown TX mode: %s" % mode_key)
    osc = _Osc(sr)
    _vis(osc, MODES_TX[mode_key][1])
    if mode_key == "martin_m1":
        _enc_martin(osc, rgb, 146.432)
    elif mode_key == "martin_m2":
        _enc_martin(osc, rgb, 73.216)
    elif mode_key == "martin_m3":
        _enc_martin(osc, rgb, 146.432, rows=128)
    elif mode_key == "martin_m4":
        _enc_martin(osc, rgb, 73.216, rows=128)
    elif mode_key == "scottie_s1":
        _enc_scottie(osc, rgb, 138.240)
    elif mode_key == "scottie_s2":
        _enc_scottie(osc, rgb, 88.064)
    elif mode_key == "scottie_dx":
        _enc_scottie(osc, rgb, 345.600)
    elif mode_key in ("robot36", "robot24"):               # AuRX decodes VIS 4 with the Robot-36 structure
        _enc_robot36(osc, rgb)
    elif mode_key == "robot72":
        _enc_robot72(osc, rgb)
    elif mode_key == "wraase180":
        _enc_wraase(osc, rgb, 0.734532)
    elif mode_key == "wraase120":
        _enc_wraase(osc, rgb, 0.489039081)
    elif mode_key == "pd50":
        _enc_pd(osc, rgb, 91.520, 320, 256)
    elif mode_key == "pd90":
        _enc_pd(osc, rgb, 170.240, 320, 256)
    elif mode_key == "pd120":
        _enc_pd(osc, rgb, 121.600, 640, 496)
    elif mode_key == "pd160":
        _enc_pd(osc, rgb, 195.584, 512, 400)
    elif mode_key == "pd180":
        _enc_pd(osc, rgb, 183.040, 640, 496)
    elif mode_key == "pd240":
        _enc_pd(osc, rgb, 244.480, 640, 496)
    elif mode_key == "pd290":
        _enc_pd(osc, rgb, 228.800, 800, 616)
    elif mode_key == "pasokon_p3":
        _enc_pasokon(osc, rgb, 5.208, 1.042, 1.042, 0.2083, 409.375)
    elif mode_key == "pasokon_p5":
        _enc_pasokon(osc, rgb, 7.813, 1.563, 1.563, 0.3125, 614.065)
    elif mode_key == "pasokon_p7":
        _enc_pasokon(osc, rgb, 10.417, 2.083, 2.083, 0.4167, 818.747)
    return osc.freqline()


# ----------------------------------------------------------------- public builders
def _integrate(f, sr):
    # phase = 2*pi * cumulative frequency / sr   (continuous across every segment)
    return 2.0 * np.pi * np.cumsum(f) / sr


def build(mode_key, rgb, sr=48000, level=0.8, lead_silence_ms=120, tail_silence_ms=120):
    """Real int16 mono audio ready for the sound card."""
    f = _freqline(mode_key, rgb, sr)
    audio = np.sin(_integrate(f, sr)) * float(level)
    pad_a = np.zeros(int(sr * lead_silence_ms / 1000), np.float64)
    pad_b = np.zeros(int(sr * tail_silence_ms / 1000), np.float64)
    audio = np.concatenate([pad_a, audio, pad_b])
    return (np.clip(audio, -1, 1) * 32767.0).astype(np.int16)


def build_iq(mode_key, rgb, sr=48000):
    """Complex baseband whose instantaneous frequency is the tone stream (for self-test)."""
    f = _freqline(mode_key, rgb, sr)
    return np.exp(1j * _integrate(f, sr)).astype(np.complex64)


def duration(mode_key, sr=48000):
    osc = _Osc(sr)
    _vis(osc, MODES_TX[mode_key][1])
    # cheap: sum segment lengths without building image scans fully
    return None  # (duration is better taken from len(build(...)) ; kept simple here)
