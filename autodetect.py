"""
autodetect.py - finds the digital voice modes that DSD-FME's own Auto (-fa) does not look for.

DSD-FME -fa covers DMR, D-STAR, Fusion (YSF), P25 Phase 1/2 and X2-TDMA, all at 4800 baud.
NXDN48 and dPMR run at 2400 baud and NXDN96 and M17 use sync words -fa does not search for,
so in Auto mode AuRX watches the same discriminator audio it sends DSD-FME and looks for:

  NXDN48  2400 baud, frame sync word every 192 symbols (80 ms)
  NXDN96  4800 baud, frame sync word every 192/384 symbols
  dPMR    2400 baud, FS2 every 384 symbols (160 ms)
  M17     4800 baud, stream sync every 192 symbols (40 ms)

The sync patterns are DSD-FME's own (sign of each symbol, '1' = positive, '3' = negative). Short
patterns turn up by chance in noise and other modes' data, so a mode only counts when its sync
repeats at the frame period: at least MIN_FRAMES hits on the same frame timing inside a 2 s window,
in two windows running.
"""
import numpy as np

FS = 48000
WINDOW = 2.0               # seconds analysed each time
EVERY = 0.5                # seconds between analyses

# (mode, baud, frame period in symbols, patterns, frames needed in WINDOW)
MODES = (
    ("nxdn48", 2400, 192, ("3131331131", "3331331131", "3131331111"), 8),
    ("dpmr", 2400, 384, ("113333131331", "133131333311", "331111313113", "311313111133"), 5),
    ("nxdn96", 4800, 192, ("3131331131", "3331331131", "3131331111"), 8),
    ("m17", 4800, 192, ("33331131",), 10),
)


def _bits(p):
    return np.array([1 if c == "1" else 0 for c in p], np.int8)


class SyncHunter:
    def __init__(self):
        self.buf = np.zeros(0, np.float32)
        self.since = 0
        self.last = None            # mode found in the previous window
        self.found = None           # mode found in two windows running
        self.score = {}
        self.pats = [(m, baud, per, [_bits(p) for p in pats], need) for m, baud, per, pats, need in MODES]

    def reset(self):
        self.buf = np.zeros(0, np.float32)
        self.since = 0
        self.last = self.found = None
        self.score = {}

    def feed(self, pcm):
        """pcm: 48 kHz int16 discriminator audio. Returns the detected mode (or None) after each analysis,
        and False between analyses."""
        x = np.asarray(pcm, np.float32)
        self.buf = np.concatenate((self.buf, x))[-int(WINDOW * FS):]
        self.since += len(x)
        if self.since < EVERY * FS or len(self.buf) < WINDOW * FS * 0.95:
            return False
        self.since = 0
        best, best_score = None, 0.0
        self.score = {}
        for mode, baud, per, pats, need in self.pats:
            n = self._frames(baud, per, pats)
            self.score[mode] = n
            if n >= need and n / need > best_score:
                best, best_score = mode, n / need
        self.found = best if best is not None and best == self.last else None
        self.last = best
        return self.found

    def _frames(self, baud, per, pats):
        """Most sync hits that sit on one frame timing (same residue modulo the frame period)."""
        sps = FS // baud
        y = self.buf - np.mean(self.buf)                            # carrier offset shows as DC
        c = np.concatenate(([0.0], np.cumsum(y, dtype=np.float64)))
        box = c[sps:] - c[:-sps]                                    # sum over one symbol (integrate and dump)
        best = 0
        step = 2 if sps >= 20 else 1
        for ph in range(0, sps, step):
            s = (box[ph::sps] > 0).astype(np.int8)
            if len(s) < per * 3:
                continue
            res = np.zeros(per, np.int32)
            for p in pats:
                L = len(p)
                if len(s) < L:
                    continue
                w = np.lib.stride_tricks.sliding_window_view(s, L)
                hit = np.flatnonzero(np.all(w == p, axis=1)) + L    # symbol index after the pattern
                np.add.at(res, hit % per, 1)
            # allow the timing to sit on the border between two residues
            m = int(np.max(res + np.roll(res, 1)))
            best = max(best, m)
        return best


# ------------------------------------------------------------------ test signals
def fsk4(symbols, baud, dev=(-3, -1, 1, 3), hz_per_unit=600.0, alpha=0.2, rng=None, noise=0.0, offset_hz=0.0):
    """Symbols (+-1, +-3) -> RRC-shaped 4FSK at 48 kHz -> complex baseband (for tests)."""
    sps = FS // baud
    up = np.zeros(len(symbols) * sps)
    up[::sps] = np.asarray(symbols, float) * hz_per_unit
    t = (np.arange(-4 * sps, 4 * sps + 1)) / sps
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.sinc(t) * np.cos(np.pi * alpha * t) / (1 - (2 * alpha * t) ** 2)
    h[~np.isfinite(h)] = np.pi / 4 * np.sinc(1 / (2 * alpha))
    f = np.convolve(up, h, "same") + offset_hz
    ph = 2 * np.pi * np.cumsum(f) / FS
    z = np.exp(1j * ph)
    if noise:
        rng = rng or np.random.default_rng()
        z = z + noise * (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))
    return z.astype(np.complex64)


def frames(mode, n, rng):
    """Random 4FSK frames carrying the mode's sync word at the frame period (for tests)."""
    spec = {m: (baud, per, pats) for m, baud, per, pats, _ in MODES}
    baud, per, pats = spec[mode]
    syms = []
    for k in range(n):
        p = pats[0] if mode != "dpmr" else pats[0]
        f = list(rng.choice([-3, -1, 1, 3], per))
        f[:len(p)] = [3 if ch == "1" else -3 for ch in p]
        syms += f
    return baud, np.array(syms)
