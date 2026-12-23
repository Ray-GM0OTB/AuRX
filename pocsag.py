"""
pocsag.py - POCSAG pager decoder (512, 1200 and 2400 baud at once, either FSK polarity).

Chain: channel filter (+-8 kHz) and decimation to 48 kHz -> FM discriminator -> for each baud
rate: 1-bit matched filter, resample to 8 samples/bit, DC tracking, bit-clock recovery ->
sync-codeword search (0x7CD215D8, up to 2 bit errors, normal or inverted) -> batches of 16
codewords -> BCH(31,21) correction of up to 2 bit errors + even parity -> address codewords
give the RIC (capcode) and function bits, message codewords carry numeric (4-bit BCD) or
alphanumeric (7-bit ASCII) text.

A batch is only believed when at least half of its codewords are (nearly) error-free, so
noise that happens to look like a sync word does not produce junk pages.

encode() builds a POCSAG transmission (bits) - used by the tests and by the Demo source.
"""
import time

import numpy as np

SYNC = 0x7CD215D8
IDLE = 0x7A89C197
BAUDS = (512, 1200, 2400)
FS_CH = 48_000
SPS = 8                       # samples per bit after resampling
GEN = 0x769                   # BCH(31,21) generator x^10+x^9+x^8+x^6+x^5+x^3+1
NUMERIC = "0123456789*U -)("  # BCD table (A..F = spare, urgent, space, hyphen, brackets)
MASK32 = 0xFFFFFFFF


def _pop(x):
    return bin(x).count("1")


def _bch_rem(c31):
    for i in range(30, 9, -1):
        if (c31 >> i) & 1:
            c31 ^= GEN << (i - 10)
    return c31


# syndrome -> error pattern (31-bit BCH part), for every 1- and 2-bit error
_SYN = {}
for _i in range(31):
    _SYN.setdefault(_bch_rem(1 << _i), 1 << _i)
for _i in range(31):
    for _j in range(_i + 1, 31):
        _SYN.setdefault(_bch_rem((1 << _i) | (1 << _j)), (1 << _i) | (1 << _j))


def correct(w):
    """(corrected codeword, number of corrected bits) or (None, -1) if not correctable."""
    c = w >> 1
    s = _bch_rem(c)
    n = 0
    if s:
        e = _SYN.get(s)
        if e is None:
            return None, -1
        c ^= e
        n = _pop(e)
    par = _pop(c) & 1                       # even parity over all 32 bits
    if par != (w & 1):
        n += 1
        if n > 2:
            return None, -1
    return (c << 1) | par, n


def make_cw(data21):
    """21 bits (flag + 20) -> full 32-bit codeword with BCH and parity."""
    c = data21 << 10
    c |= _bch_rem(c)
    return (c << 1) | (_pop(c) & 1)


# ------------------------------------------------------------------ text
def alpha_text(bits):
    out = []
    for k in range(0, len(bits) - 6, 7):
        out.append(sum(bits[k + j] << j for j in range(7)))
    while out and out[-1] in (0, 3, 4, 0x17):      # NUL / ETX / EOT / ETB padding
        out.pop()
    return out


def render_alpha(codes):
    s = []
    for v in codes:
        if 32 <= v < 127:
            s.append(chr(v))
        elif v in (10, 13):
            s.append("\n" if v == 10 else "")
        else:
            s.append(f"<{v:02X}>")
    return "".join(s).strip("\n")


def numeric_text(bits):
    s = []
    for k in range(0, len(bits) - 3, 4):
        s.append(NUMERIC[bits[k] | bits[k + 1] << 1 | bits[k + 2] << 2 | bits[k + 3] << 3])
    return "".join(s).rstrip()


def choose(func, bits, fmt="auto"):
    """-> (type, text, other)"""
    if not bits:
        return "tone", "", ""
    codes = alpha_text(bits)
    a = render_alpha(codes)
    n = numeric_text(bits)
    if fmt == "alpha":
        return "alpha", a, n
    if fmt == "numeric":
        return "numeric", n, a
    pr = (sum(1 for v in codes if 32 <= v < 127 or v in (10, 13)) / len(codes)) if codes else 0.0
    nv = (sum(1 for ch in n if ch not in "*U") / len(n)) if n else 0.0
    if func == 3:
        alpha = True
    elif func == 0:
        alpha = nv < 0.9 and pr >= 0.9
    else:
        alpha = pr >= 0.85 and not (nv >= 0.98 and len(n) <= 20)
    return ("alpha", a, n) if alpha else ("numeric", n, a)


# ------------------------------------------------------------------ bit recovery
class BaudChain:
    """Discriminator (48 kHz) -> bits at one baud rate -> codeword framing -> pages."""

    def __init__(self, baud, out):
        self.baud = baud
        self.out = out
        self.L = max(1, int(round(FS_CH / baud)))       # matched filter (1 bit long)
        self.cs_tail = np.zeros(self.L, np.float64)
        self.step = FS_CH / (SPS * baud)                 # input samples per output sample
        self.t = 0.0
        self.tail = np.zeros(1, np.float32)
        self.dc = 0.0
        self.alpha = 1.0 / (SPS * 24)
        self.phase = 0.0
        self.last = False
        self.amp = 0.0
        # framer
        self.state = "search"
        self.sr = 0
        self.inv = False
        self.cw = 0
        self.nbits = 0
        self.batch = []
        self.cur = None
        self.batches = 0
        self.rx_start = 0.0

    def feed(self, f):
        # 1-bit moving average (matched filter for NRZ)
        c = np.concatenate((self.cs_tail, f.astype(np.float64)))
        cs = np.cumsum(c)
        m = (cs[self.L:] - cs[:-self.L]) / self.L
        self.cs_tail = c[-self.L:]
        # resample to SPS samples per bit
        buf = np.concatenate((self.tail, m.astype(np.float32)))
        last = len(buf) - 1
        if last < 1:
            return
        n = int(np.floor((last - self.t) / self.step)) + 1
        if n <= 0:
            self.t -= len(m)
            self.tail = buf[-1:]
            return
        pos = self.t + self.step * np.arange(n)
        s = np.interp(pos, np.arange(len(buf)), buf)
        self.t = pos[-1] + self.step - last
        self.tail = buf[-1:]
        self._clock(s)

    def _clock(self, s):
        dc, a, ph, last = self.dc, self.alpha, self.phase, self.last
        inc = 1.0 / SPS
        amp = self.amp
        bits = []
        for v in s.tolist():
            x = v - dc
            dc += a * x
            amp += a * (abs(x) - amp)
            pos = x > 0
            if pos != last:
                ph -= 0.25 * (ph - 0.5 - 0.5 * inc)   # transitions belong half-way between bit centres
                last = pos
            ph += inc
            if ph >= 1.0:
                ph -= 1.0
                bits.append(1 if pos else 0)
        self.dc, self.phase, self.last, self.amp = dc, ph, last, amp
        for b in bits:
            self._bit(b)

    # ---- framing
    def _bit(self, b):
        if self.state == "search":
            self.sr = ((self.sr << 1) | b) & MASK32
            if _pop(self.sr ^ SYNC) <= 2:
                self.inv = False
            elif _pop(self.sr ^ SYNC ^ MASK32) <= 2:
                self.inv = True
            else:
                return
            self.state, self.cw, self.nbits, self.batch = "batch", 0, 0, []
            self.rx_start = self.rx_start or time.time()
            return
        if self.inv:
            b ^= 1
        self.cw = ((self.cw << 1) | b) & MASK32
        self.nbits += 1
        if self.nbits < 32:
            return
        w, self.nbits = self.cw, 0
        if self.state == "batch":
            self.batch.append(w)
            if len(self.batch) == 16:
                ok = self._batch(self.batch)
                self.batch = []
                self.state = "sync" if ok else "search"
                if not ok:
                    self._end()
        else:  # expecting the next sync codeword
            if _pop(w ^ SYNC) <= 4:
                self.state = "batch"
            else:
                self._end()
                self.state, self.sr = "search", (w ^ (MASK32 if self.inv else 0))

    def _batch(self, cws):
        dec = [correct(w) for w in cws]
        good = sum(1 for w, n in dec if w is not None and n <= 1)
        if good < 8:
            return False
        self.batches += 1
        for i, (w, n) in enumerate(dec):
            if w is None:
                if self.cur is not None:
                    self.cur["bits"].extend([0] * 20)
                    self.cur["bad"] += 1
                continue
            if w == IDLE:
                self._flush()
            elif not (w >> 31):                       # address codeword
                self._flush()
                self.cur = {"ric": (((w >> 13) & 0x3FFFF) << 3) | (i // 2), "func": (w >> 11) & 3,
                            "bits": [], "errors": n, "bad": 0}
            elif self.cur is not None:                # message codeword
                d = (w >> 11) & 0xFFFFF
                self.cur["bits"].extend((d >> (19 - k)) & 1 for k in range(20))
                self.cur["errors"] += n
        return True

    def _flush(self):
        if self.cur is not None:
            m, self.cur = self.cur, None
            m["baud"] = self.baud
            m["inverted"] = self.inv
            self.out.append(m)

    def _end(self):
        self._flush()
        self.rx_start = 0.0


class POCSAGDecoder:
    def __init__(self, fs_in):
        self.fs_in = fs_in
        self.dec = max(1, int(round(fs_in / FS_CH)))
        self.fs = fs_in / self.dec
        n = int(fs_in / 1500) | 1
        k = np.arange(n) - (n - 1) / 2
        h = np.sinc(2 * 8000 / fs_in * k) * np.kaiser(n, 7.0)
        self.taps = (h / h.sum()).astype(np.float32)
        self.H = {}
        self.zi = np.zeros(n - 1, np.complex64)
        self.ph = 0
        self.prev = np.complex64(1)
        self.out = []
        self.chains = [BaudChain(b, self.out) for b in BAUDS]
        self.level = 0.0

    def feed(self, x):
        if len(x) == 0:
            return []
        y = np.concatenate((self.zi, x.astype(np.complex64)))
        self.zi = y[-(len(self.taps) - 1):]
        nt = len(self.taps)
        nfft = 1 << int(np.ceil(np.log2(len(y) + nt)))
        H = self.H.get(nfft)
        if H is None:
            H = self.H[nfft] = np.fft.fft(self.taps, nfft)
        y = np.fft.ifft(np.fft.fft(y, nfft) * H)[nt - 1: len(y)]
        y = y[self.ph::self.dec].astype(np.complex64)
        self.ph = (self.ph - len(x)) % self.dec
        if not len(y):
            return []
        z = np.concatenate(([self.prev], y))
        self.prev = y[-1]
        f = (np.angle(z[1:] * np.conj(z[:-1])) * (self.fs / (2 * np.pi))).astype(np.float32)
        for ch in self.chains:
            ch.feed(f)
        out, self.out[:] = list(self.out), []
        return out

    @property
    def batches(self):
        return sum(c.batches for c in self.chains)


# ------------------------------------------------------------------ encoder (tests, demo)
def _alpha_bits(text):
    bits = []
    for ch in text:
        v = ord(ch) & 0x7F
        bits += [(v >> j) & 1 for j in range(7)]
    bits += [(4 >> j) & 1 for j in range(7)]           # EOT
    return bits


def _numeric_bits(text):
    bits = []
    for ch in text:
        v = NUMERIC.index(ch) if ch in NUMERIC else 12
        bits += [(v >> j) & 1 for j in range(4)]
    return bits


def encode(pages, preamble=576):
    """pages: [(ric, func, text, 'alpha'|'numeric'|'tone')] -> list of bits (MSB first, sync-framed)."""
    cws = []                                            # flat codeword stream, 16 per batch
    for ric, func, text, kind in pages:
        frame = ric & 7
        while len(cws) % 16 != 2 * frame:
            cws.append(IDLE)
        cws.append(make_cw(((ric >> 3) & 0x3FFFF) << 2 | (func & 3)))
        bits = [] if kind == "tone" else (_alpha_bits(text) if kind == "alpha" else _numeric_bits(text))
        pad = 0 if kind == "alpha" else 1
        while len(bits) % 20:
            bits.append(0 if pad == 0 else [0, 0, 1, 1][len(bits) % 4])   # numeric pads with spaces
        for k in range(0, len(bits), 20):
            d = 0
            for b in bits[k:k + 20]:
                d = (d << 1) | b
            cws.append(make_cw((1 << 20) | d))
    cws.append(IDLE)
    while len(cws) % 16:
        cws.append(IDLE)
    out = [1, 0] * (preamble // 2)
    for i, w in enumerate(cws):
        if i % 16 == 0:
            out += [(SYNC >> (31 - k)) & 1 for k in range(32)]
        out += [(w >> (31 - k)) & 1 for k in range(32)]
    return out
