"""
lora.py - LoRa receiver (chirp spread spectrum) for an SDR, in numpy.

Signal chain matches the Semtech/gr-lora_sdr reference: dechirp + FFT per symbol,
Gray mapping, diagonal de-interleaving, Hamming decoding, explicit header with checksum,
de-whitening and the payload CRC.  Frames are found from the preamble (repeated up-chirps);
the down-chirps after the sync word separate the frequency error from the timing error.

Input: complex baseband centred on the LoRa channel, at any sample rate >= 2 x bandwidth
(resampled internally to exactly the LoRa bandwidth, 1 sample per chip).
"""
import numpy as np

WHITENING = bytes([0xFF, 0xFE, 0xFC, 0xF8, 0xF0, 0xE1, 0xC2, 0x85, 0x0B, 0x17, 0x2F, 0x5E, 0xBC, 0x78, 0xF1, 0xE3, 0xC6, 0x8D, 0x1A, 0x34, 0x68, 0xD0, 0xA0, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x11, 0x23, 0x47, 0x8E, 0x1C, 0x38, 0x71, 0xE2, 0xC4, 0x89, 0x12, 0x25, 0x4B, 0x97, 0x2E, 0x5C, 0xB8, 0x70, 0xE0, 0xC0, 0x81, 0x03, 0x06, 0x0C, 0x19, 0x32, 0x64, 0xC9, 0x92, 0x24, 0x49, 0x93, 0x26, 0x4D, 0x9B, 0x37, 0x6E, 0xDC, 0xB9, 0x72, 0xE4, 0xC8, 0x90, 0x20, 0x41, 0x82, 0x05, 0x0A, 0x15, 0x2B, 0x56, 0xAD, 0x5B, 0xB6, 0x6D, 0xDA, 0xB5, 0x6B, 0xD6, 0xAC, 0x59, 0xB2, 0x65, 0xCB, 0x96, 0x2C, 0x58, 0xB0, 0x61, 0xC3, 0x87, 0x0F, 0x1F, 0x3E, 0x7D, 0xFB, 0xF6, 0xED, 0xDB, 0xB7, 0x6F, 0xDE, 0xBD, 0x7A, 0xF5, 0xEB, 0xD7, 0xAE, 0x5D, 0xBA, 0x74, 0xE8, 0xD1, 0xA2, 0x44, 0x88, 0x10, 0x21, 0x43, 0x86, 0x0D, 0x1B, 0x36, 0x6C, 0xD8, 0xB1, 0x63, 0xC7, 0x8F, 0x1E, 0x3C, 0x79, 0xF3, 0xE7, 0xCE, 0x9C, 0x39, 0x73, 0xE6, 0xCC, 0x98, 0x31, 0x62, 0xC5, 0x8B, 0x16, 0x2D, 0x5A, 0xB4, 0x69, 0xD2, 0xA4, 0x48, 0x91, 0x22, 0x45, 0x8A, 0x14, 0x29, 0x52, 0xA5, 0x4A, 0x95, 0x2A, 0x54, 0xA9, 0x53, 0xA7, 0x4E, 0x9D, 0x3B, 0x77, 0xEE, 0xDD, 0xBB, 0x76, 0xEC, 0xD9, 0xB3, 0x67, 0xCF, 0x9E, 0x3D, 0x7B, 0xF7, 0xEF, 0xDF, 0xBF, 0x7E, 0xFD, 0xFA, 0xF4, 0xE9, 0xD3, 0xA6, 0x4C, 0x99, 0x33, 0x66, 0xCD, 0x9A, 0x35, 0x6A, 0xD4, 0xA8, 0x51, 0xA3, 0x46, 0x8C, 0x18, 0x30, 0x60, 0xC1, 0x83, 0x07, 0x0E, 0x1D, 0x3A, 0x75, 0xEA, 0xD5, 0xAA, 0x55, 0xAB, 0x57, 0xAF, 0x5F, 0xBE, 0x7C, 0xF9, 0xF2, 0xE5, 0xCA, 0x94, 0x28, 0x50, 0xA1, 0x42, 0x84, 0x09, 0x13, 0x27, 0x4F, 0x9F, 0x3F, 0x7F])


def _firwin(numtaps, cutoff, fs):
    n = np.arange(numtaps) - (numtaps - 1) / 2
    h = 2 * cutoff / fs * np.sinc(2 * cutoff / fs * n) * np.kaiser(numtaps, 7.0)
    return h / h.sum()


def crc16(data):
    crc = 0
    for b in data:
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if ((crc & 0x8000) >> 8) ^ (b & 0x80) else (crc << 1) & 0xFFFF
            b = (b << 1) & 0xFF
    return crc


def upchirp(id_, sf):
    N = 1 << sf
    n = np.arange(N)
    ph = np.where(n < N - id_, n * n / (2 * N) + (id_ / N - 0.5) * n, n * n / (2 * N) + (id_ / N - 1.5) * n)
    return np.exp(2j * np.pi * ph).astype(np.complex64)


def _bits(v, n):
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def _hamming(cw, cr_app):
    """Codeword (cr_app + 4 bits) -> data nibble, correcting one bit error for 4/7 and 4/8."""
    c = _bits(cw, cr_app + 4)
    d = [c[3], c[2], c[1], c[0]]                      # msb first
    if cr_app in (3, 4) and not (cr_app == 4 and sum(c) % 2 == 0):
        s0 = c[0] ^ c[1] ^ c[2] ^ c[4]
        s1 = c[1] ^ c[2] ^ c[3] ^ c[5]
        s2 = c[0] ^ c[1] ^ c[3] ^ c[6]
        syn = s0 + (s1 << 1) + (s2 << 2)
        flip = {5: 0, 7: 1, 3: 2, 6: 3}.get(syn)
        if flip is not None:
            d[flip] ^= 1
    return d[0] << 3 | d[1] << 2 | d[2] << 1 | d[3]


def _deinterleave(symbols, sf_app, cw_len):
    """cw_len symbols (sf_app bits each, already Gray-mapped) -> sf_app codewords."""
    inter = [_bits(s, sf_app) for s in symbols]
    de = [[0] * cw_len for _ in range(sf_app)]
    for i in range(cw_len):
        for j in range(sf_app):
            de[(i - j - 1) % sf_app][i] = inter[i][j]
    out = []
    for row in de:
        v = 0
        for b in row:
            v = (v << 1) | b
        out.append(v)
    return out


def header_ok(h):
    h0, h1, h2 = h[0], h[1], h[2]
    c4 = (h0 & 8) >> 3 ^ (h0 & 4) >> 2 ^ (h0 & 2) >> 1 ^ (h0 & 1)
    c3 = (h0 & 8) >> 3 ^ (h1 & 8) >> 3 ^ (h1 & 4) >> 2 ^ (h1 & 2) >> 1 ^ (h2 & 1)
    c2 = (h0 & 4) >> 2 ^ (h1 & 8) >> 3 ^ (h1 & 1) ^ (h2 & 8) >> 3 ^ (h2 & 2) >> 1
    c1 = (h0 & 2) >> 1 ^ (h1 & 4) >> 2 ^ (h1 & 1) ^ (h2 & 4) >> 2 ^ (h2 & 2) >> 1 ^ (h2 & 1)
    c0 = (h0 & 1) ^ (h1 & 2) >> 1 ^ (h2 & 8) >> 3 ^ (h2 & 4) >> 2 ^ (h2 & 2) >> 1 ^ (h2 & 1)
    return ((h[3] & 1) << 4 | h[4]) == (c4 << 4 | c3 << 3 | c2 << 2 | c1 << 1 | c0)


class LoRaRx:
    def __init__(self, fs_in, bw=62_500, sf=8, rf_hz=869.618e6):
        self.set_params(fs_in, bw, sf, rf_hz)

    def set_params(self, fs_in, bw, sf, rf_hz):
        self.fs_in, self.bw, self.sf, self.rf = float(fs_in), float(bw), int(sf), float(rf_hz)
        self.N = 1 << self.sf
        self.up = upchirp(0, self.sf)
        self.down = np.conj(self.up)
        self.lpf = _firwin(63, 0.47 * bw, fs_in).astype(np.float32)
        self.hist = np.zeros(len(self.lpf) - 1, np.complex64)
        self.step = fs_in / bw                            # input samples per output sample
        self.phase = 0.0                                  # fractional read position into filtered input
        self.tail = np.zeros(0, np.complex64)
        self.buf = np.zeros(0, np.complex64)              # 1 sample per chip
        self.base = 0                                     # absolute index of buf[0]
        self.pos = 0                                      # absolute index of the next search window
        self.wins = []                                    # recent (pos, bin, power ratio)
        self.frames = []

    # ---------- resampling to bw
    def _resample(self, x):
        full = np.concatenate((self.hist, x.astype(np.complex64)))
        self.hist = full[-(len(self.lpf) - 1):].copy()
        y = np.convolve(full, self.lpf, "valid").astype(np.complex64)
        y = np.concatenate((self.tail, y))
        t = np.arange(self.phase, len(y) - 1, self.step)
        if not len(t):
            self.tail = y
            return np.zeros(0, np.complex64)
        i = t.astype(np.int64)
        f = (t - i).astype(np.float32)
        out = y[i] * (1 - f) + y[i + 1] * f
        nxt = t[-1] + self.step
        keep = min(int(nxt), len(y) - 1)
        self.tail = y[keep:]
        self.phase = nxt - keep
        return out.astype(np.complex64)

    # ---------- helpers on the 1-sample-per-chip buffer
    def _get(self, start, n):
        """Samples [start, start+n) at a possibly fractional absolute position."""
        a = start - self.base
        ia = int(np.floor(a))
        fr = a - ia
        if ia < 0 or ia + n + 1 > len(self.buf):
            return None
        s = self.buf[ia:ia + n + 1]
        return (s[:-1] * (1 - fr) + s[1:] * fr) if fr > 1e-3 else s[:-1]

    def _peak(self, w, ref):
        X = np.abs(np.fft.fft(w * ref)) ** 2
        k = int(np.argmax(X))
        # sub-bin peak by parabolic interpolation on log power
        a, b, c = np.log(X[(k - 1) % self.N] + 1e-20), np.log(X[k] + 1e-20), np.log(X[(k + 1) % self.N] + 1e-20)
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den != 0 else 0.0
        ratio = X[k] / (np.mean(X) + 1e-20)
        return k, float(np.clip(frac, -0.5, 0.5)), float(ratio)

    def feed(self, x):
        y = self._resample(np.asarray(x))
        if len(y):
            self.buf = np.concatenate((self.buf, y))
        N = self.N
        out = []
        while True:
            w = self._get(self.pos, N)
            if w is None:
                break
            k, fr, ratio = self._peak(w, self.down)
            self.wins.append((self.pos, k, ratio))
            self.wins = self.wins[-6:]
            self.pos += N
            if len(self.wins) >= 5 and all(r > 6.0 for _, _, r in self.wins[-5:]):
                ks = [b for _, b, _ in self.wins[-5:]]
                if all(min((b - ks[-1]) % N, (ks[-1] - b) % N) <= 1 for b in ks):
                    res = self._frame(self.wins[-1][0], ks[-1])
                    if res == "wait":                     # not enough samples yet: retry later
                        self.pos = self.wins[-1][0]
                        self.wins = self.wins[:-1]
                        break
                    self.wins = []
                    if isinstance(res, tuple):
                        pkt, end = res
                        if pkt is not None:
                            out.append(pkt)
                        self.pos = max(self.pos, end)
        # drop old samples
        keep_from = int(self.pos) - 4 * N - self.base
        if keep_from > 0:
            self.buf = self.buf[keep_from:]
            self.base += keep_from
        return out

    def _frame(self, p, k0):
        """Preamble window at p with peak bin k0: synchronise and decode one frame."""
        N, sf = self.N, self.sf
        # A delay of d chips moves the dechirped up-chirp to bin -d: start the grid at p - k0
        a = p - (k0 if k0 < N // 2 else k0 - N)
        # walk the preamble to the sync word (two up-chirps not on bin 0) and the down-chirps
        i = 0
        while True:
            w = self._get(a + i * N, N)
            if w is None:
                return "wait"
            k, fr, r = self._peak(w, self.down)
            kk = k if k < N // 2 else k - N
            if abs(kk) > 2 or r < 4:
                break
            i += 1
            if i > 80:
                return (None, a + i * N)
        # i: first sync word symbol; down-chirps start at i+2
        d0 = a + (i + 2) * N
        ups = [self._get(a + (i - 1 - j) * N, N) for j in range(2)]
        dws = [self._get(d0 + j * N, N) for j in range(2)]
        if any(v is None for v in ups + dws):
            return "wait"
        uk = [self._peak(v, self.down) for v in ups]
        dk = [self._peak(v, self.up) for v in dws]
        if min(x[2] for x in dk) < 4:
            return (None, a + (i + 1) * N)
        fu = np.mean([(x[0] if x[0] < N // 2 else x[0] - N) + x[1] for x in uk])
        kd = dk[0][0] + dk[0][1]
        kd = kd if kd < N // 2 else kd - N
        # up-chirp bin = cfo - delay, down-chirp bin = cfo + delay  (in chips / bins)
        cfo = (fu + kd) / 2
        delay = (kd - fu) / 2
        if abs(cfo) > N / 4:
            cfo -= np.sign(cfo) * N / 2
            delay -= np.sign(delay) * N / 2
        a2 = a + delay                                  # exact start of the preamble grid
        hdr = a2 + (i + 2) * N + 2.25 * N
        sfo = cfo * self.bw / N / self.rf               # clock error (same reference as the carrier)
        n_cfo = cfo / N                                 # cycles per chip

        def sym(k):
            st = hdr + k * N * (1 - sfo)
            w = self._get(st, N)
            if w is None:
                return None
            n = np.arange(N) + (st - self.base)
            w = w * np.exp(-2j * np.pi * n_cfo * n).astype(np.complex64)
            X = np.abs(np.fft.fft(w * self.down))
            v = int(np.argmax(X))
            self.last_syms[k] = v
            return v, float(X.max() ** 2 / (np.mean(X ** 2) + 1e-20))

        self.last_syms = {}
        # header block: 8 symbols at reduced rate
        hs = [sym(k) for k in range(8)]
        if any(h is None for h in hs):
            return "wait"
        sf_app = sf - 2
        g = []
        for v, _ in hs:
            s = ((v - 1) % N) // 4
            g.append(s ^ (s >> 1))
        cws = _deinterleave(g, sf_app, 8)
        nib = [_hamming(c, 4) for c in cws]
        if not header_ok(nib[:5]):
            return (None, int(hdr + 8 * N))
        length = nib[0] << 4 | nib[1]
        has_crc = nib[2] & 1
        cr = nib[2] >> 1
        if length == 0 or not 1 <= cr <= 4:
            return (None, int(hdr + 8 * N))
        ldro = (N / self.bw) > 0.016
        need = 2 * length + (4 if has_crc else 0)
        data_nib = nib[5:]
        k = 8
        sfp = sf - 2 if ldro else sf
        while len(data_nib) < need:
            blk = [sym(k + j) for j in range(cr + 4)]
            if any(b is None for b in blk):
                return "wait"
            g = []
            for v, _ in blk:
                s = ((v - 1) % N) // (4 if ldro else 1)
                g.append(s ^ (s >> 1))
            cws = _deinterleave(g, sfp, cr + 4)
            data_nib += [_hamming(c, cr) for c in cws]
            k += cr + 4
        end = int(hdr + k * N)
        pay = bytes(((data_nib[2 * j + 1] ^ (WHITENING[j] >> 4)) << 4) | (data_nib[2 * j] ^ (WHITENING[j] & 0xF))
                    for j in range(length))
        crc_ok = None
        if has_crc:
            c = data_nib[2 * length:2 * length + 4]
            got = c[0] | c[1] << 4 | c[2] << 8 | c[3] << 12
            calc = crc16(pay[:-2]) ^ pay[-1] ^ (pay[-2] << 8) if length >= 2 else 0
            crc_ok = got == calc
        snr = 10 * np.log10(np.mean([q for _, q in hs]) / N + 1e-9)
        return ({"data": pay, "crc_ok": crc_ok, "cr": cr, "len": length, "cfo_hz": round(cfo * self.bw / N),
                 "snr": round(float(snr), 1)}, end)
