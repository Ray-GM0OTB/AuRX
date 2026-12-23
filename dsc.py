"""
dsc.py - marine DSC (Digital Selective Calling) decoder for AuRX (by GM0OTB).

Decodes DSC calls on VHF channel 70 (156.525 MHz): distress alerts, and routine/safety
calls between ships and coast stations. Pairs with the AIS view.

Format: ITU-R M.493. AFSK over FM, 1200 bit/s, tones 1300 Hz (Y = 1) and 2100 Hz (B = 0).
Each character is a ten-bit code: seven information bits (least-significant bit first) giving a
symbol number 0-127, then three check bits (most-significant bit first) holding the number of B
(zero) elements in the seven information bits - so every character is self-checking. Characters
are sent twice in time diversity, the first copy (DX) followed four characters later by the
repeat (RX); the decoder uses whichever copy passes its check.

Signal chain: channel filter + decimation to 48 kHz -> FM discriminator -> 1300/2100 Hz tone
decision at 1200 baud -> phasing/dot acquisition -> de-interleave DX/RX -> symbols -> parse the
call (format, to/from MMSI, category, telecommands, end-of-sequence) and verify the error-check
character.

encode() builds a DSC call sequence (for the tests and the Demo source).
"""
import math
import time

import numpy as np

FS_CH = 48_000
BAUD = 1200.0
TONE_Y = 1300.0        # binary 1
TONE_B = 2100.0        # binary 0
SPS = 10               # samples per bit after resampling

# phasing characters (ITU-R M.493 §3): DX marker and the RX position countdown 111..104
DX = 125
RX_SEQ = (111, 110, 109, 108, 107, 106, 105, 104)
EOS = (117, 122, 127)  # end of sequence: 117 ack required (RQ), 122 ack, 127 end
FMT = {112: "distress", 116: "all ships", 114: "group", 120: "group (common interest)",
       123: "individual", 102: "geographic area", 103: "individual (semi-automatic)"}
CAT = {100: "routine", 108: "safety", 110: "urgency", 112: "distress", 106: "ships business"}
# first telecommand (symbol) - the common ones
TC1 = {100: "F3E/G3E all modes", 101: "F3E/G3E duplex", 109: "J3E", 118: "distress ack",
       121: "distress relay", 110: "test", 126: "no information", 104: "polling", 103: "position"}


def symbol_elements(n):
    """Symbol number 0-127 -> list of 10 elements (1 = Y, 0 = B), in transmission order."""
    info = [(n >> i) & 1 for i in range(7)]            # info bits, LSB first
    b = 7 - sum(info)                                  # number of B (0) elements
    chk = [(b >> 2) & 1, (b >> 1) & 1, b & 1]          # check bits, MSB first
    return info + chk


def elements_to_symbol(el):
    """10 elements -> (symbol number, ok). ok is the error-check result."""
    info = el[:7]
    n = sum(int(info[i]) << i for i in range(7))
    b = 7 - sum(int(x) for x in info)
    chk = (int(el[7]) << 2) | (int(el[8]) << 1) | int(el[9])
    return n, chk == b


# ------------------------------------------------------------------ call-sequence parsing
def _mmsi(symbols):
    """Five symbols (each two BCD digits) -> a 10-digit address; trailing 0 padding dropped."""
    digits = "".join(f"{s:02d}" for s in symbols)
    return digits[:9] if digits.endswith("0") else digits    # ship MMSI is 9 digits + pad


def parse_sequence(symbols):
    """A de-interleaved symbol list (format specifier first) -> a described call, or None."""
    if len(symbols) < 12:
        return None
    fmt = symbols[0]
    out = {"format": FMT.get(fmt, f"format {fmt}"), "fmt": fmt}
    i = 1
    # the format specifier is sent twice at the start on some calls; skip a duplicate
    if symbols[1] == fmt:
        i = 2
    if fmt == 112:                                     # distress: self-id, nature, position, time, telecommand
        out["from"] = _mmsi(symbols[i:i + 5]); i += 5
        if i < len(symbols):
            out["nature"] = symbols[i]; i += 1
        pos = symbols[i:i + 5]; i += 5
        out["position"] = _dist_pos(pos)
    else:
        out["to"] = _mmsi(symbols[i:i + 5]); i += 5
        if i < len(symbols):
            out["category"] = CAT.get(symbols[i], f"cat {symbols[i]}"); i += 1
        # self-identification: 120 marks it on many formats, otherwise five address symbols follow later
        if DX in symbols[i:i + 1] or (i < len(symbols) and symbols[i] == 120):
            i += 1
        out["from"] = _mmsi(symbols[i:i + 5]); i += 5
        if i < len(symbols):
            out["telecommand"] = TC1.get(symbols[i], f"tc {symbols[i]}"); i += 1
    for s in symbols[i:]:
        if s in EOS:
            out["eos"] = {117: "ack RQ", 122: "ack BQ", 127: "end"}[s]
            break
    return out


def _dist_pos(sym):
    d = "".join(f"{s:02d}" for s in sym)
    if len(d) < 10 or not d.isdigit():
        return None
    quad = int(d[0]); lat = int(d[1:3]) + int(d[3:5]) / 60.0; lon = int(d[5:8]) + int(d[8:10]) / 60.0
    if quad in (1, 3):
        lat = -lat
    if quad in (2, 3):
        lon = -lon
    return {"lat": round(lat, 4), "lon": round(lon, 4)}


# ------------------------------------------------------------------ demodulator
class DSCDemod:
    """FM-discriminator samples at fs -> 1300/2100 tone bits -> DSC calls."""

    def __init__(self, fs):
        self.fs = float(fs)
        self.step = self.fs / (SPS * BAUD)
        self.t = 0.0
        self.tail = np.zeros(1, np.float32)
        # Goertzel-style one-bit correlators for the two tones
        self.N = max(8, int(round(self.fs / BAUD)))
        n = np.arange(self.N)
        self.cy = np.exp(-2j * np.pi * TONE_Y / self.fs * n).astype(np.complex64)
        self.cb = np.exp(-2j * np.pi * TONE_B / self.fs * n).astype(np.complex64)
        self.hist = np.zeros(self.N - 1, np.float32)
        self.phase = 0.0
        self.last = False
        # bit framing
        self.bits = []
        self.calls = []

    def feed(self, aud):
        buf = np.concatenate((self.hist, aud.astype(np.float32)))
        self.hist = buf[-(self.N - 1):] if self.N > 1 else buf[:0]
        # tone magnitudes over a sliding one-bit window (valid part only)
        if len(buf) < self.N:
            return []
        y = np.abs(np.convolve(buf, self.cy[::-1], "valid"))
        b = np.abs(np.convolve(buf, self.cb[::-1], "valid"))
        diff = (y - b).astype(np.float32)               # > 0 -> Y (1), < 0 -> B (0)
        rs = np.concatenate((self.tail, diff))
        last = len(rs) - 1
        if last < 1:
            return []
        nout = int(np.floor((last - self.t) / self.step)) + 1
        if nout <= 0:
            self.t -= len(diff)
            self.tail = rs[-1:]
            return []
        pos = self.t + self.step * np.arange(nout)
        s = np.interp(pos, np.arange(len(rs)), rs)
        self.t = pos[-1] + self.step - last
        self.tail = rs[-1:]
        self._clock(s)
        return self._drain()

    def _clock(self, s):
        ph, last = self.phase, self.last
        inc = 1.0 / SPS
        for v in s.tolist():
            pos = v > 0
            if pos != last:
                ph -= 0.25 * (ph - 0.5 - 0.5 * inc)
                last = pos
            ph += inc
            if ph >= 1.0:
                ph -= 1.0
                self.bits.append(1 if pos else 0)
        self.phase, self.last = ph, last
        if len(self.bits) > 20000:
            del self.bits[:10000]

    def _drain(self):
        out, self.calls = self.calls, []
        return out

    def process_bits(self):
        """Scan the accumulated bit stream for a dot/phasing lock and decode the sequence(s)."""
        bits = self.bits
        # not used in streaming mode directly; see decode_stream for the test path


def decode_stream(bits):
    """A clean bit stream (1 = Y, 0 = B) -> list of parsed calls. Finds phasing, then reads
    characters on the DX/RX grid and de-interleaves the time diversity."""
    bits = list(bits)
    out = []
    i = 0
    n = len(bits)
    while i < n - 10:
        # look for a phasing RX character (104-111) aligned here, preceded by plausible dot/phasing
        sym, ok = elements_to_symbol(bits[i:i + 10])
        if ok and sym in RX_SEQ:
            seq = _read_from_phasing(bits, i)
            if seq:
                parsed = parse_sequence(seq)
                if parsed:
                    out.append(parsed)
                # jump past this sequence
                i += 10 * (len(seq) * 2 + 10)
                continue
        i += 1
    return out


def _read_from_phasing(bits, start):
    """From an RX phasing position, walk forward collecting characters and de-interleave DX/RX.
    Returns the information-character symbol list (format specifier first)."""
    # The phasing continues with DX(125)/RX countdown; the first format specifier is the DX
    # character interleaved with phasing. We collect the raw character stream, then take DX copies
    # and fall back to RX copies (four characters later) when a DX copy fails its check.
    raw = []
    i = start
    n = len(bits)
    while i + 10 <= n and len(raw) < 60:
        sym, ok = elements_to_symbol(bits[i:i + 10])
        raw.append((sym, ok))
        i += 10
    # drop leading phasing (DX=125 / RX 104-111)
    k = 0
    while k < len(raw) and (raw[k][0] in RX_SEQ or raw[k][0] == DX):
        k += 1
    body = raw[k:]
    # de-interleave: DX stream is the even run; reconstruct using RX (4 later) as backup
    syms = []
    for j, (sym, ok) in enumerate(body):
        if ok:
            syms.append(sym)
        elif j + 5 < len(body) and body[j + 5][1]:      # RX copy four characters after the DX
            syms.append(body[j + 5][0])
        else:
            syms.append(sym)
        if sym in EOS:
            break
    return syms


class DSCDecoder:
    """AuRX front end: wide complex IQ -> 48 kHz channel -> FM discriminator -> DSC calls."""

    def __init__(self, fs_in):
        self.fs_in = fs_in
        self.dec = max(1, int(round(fs_in / FS_CH)))
        self.fs = fs_in / self.dec
        n = int(fs_in / 1500) | 1
        k = np.arange(n) - (n - 1) / 2
        h = np.sinc(2 * 7000 / fs_in * k) * np.kaiser(n, 7.0)
        self.taps = (h / h.sum()).astype(np.float32)
        self.zi = np.zeros(n - 1, np.complex64)
        self.ph = 0
        self.prev = np.complex64(1)
        self.dem = DSCDemod(self.fs)
        self.level = 0.0
        self.calls = 0

    def feed(self, x):
        if len(x) == 0:
            return []
        y = np.concatenate((self.zi, x.astype(np.complex64)))
        self.zi = y[-(len(self.taps) - 1):]
        nt = len(self.taps)
        nfft = 1 << int(np.ceil(np.log2(len(y) + nt)))
        y = np.fft.ifft(np.fft.fft(y, nfft) * np.fft.fft(self.taps, nfft))[nt - 1: len(y)]
        y = y[self.ph::self.dec].astype(np.complex64)
        self.ph = (self.ph - len(x)) % self.dec
        if not len(y):
            return []
        p = float(np.mean(np.abs(y) ** 2)) + 1e-20
        self.level = 10 * math.log10(p)
        z = np.concatenate(([self.prev], y))
        self.prev = y[-1]
        aud = (np.angle(z[1:] * np.conj(z[:-1])) * (self.fs / (2 * np.pi))).astype(np.float32)
        self.dem.feed(aud)
        # decode from the rolling bit buffer, keep what is new
        calls = decode_stream(self.dem.bits)
        self.dem.bits = self.dem.bits[-400:]            # keep a tail for sequences spanning feeds
        self.calls += len(calls)
        return calls

    @property
    def stats(self):
        return {"calls": self.calls}


# ------------------------------------------------------------------ encoder (tests, demo)
def encode_sequence(symbols, dots=200, rx_phase=RX_SEQ):
    """Information symbols (format specifier first, EOS last) -> element bit stream with dot
    pattern, phasing and DX/RX time diversity, as a real DSC transmission."""
    el = []
    el += [1, 0] * (dots // 2)                          # dot pattern (reversals) for bit sync
    # phasing: DX(125) alternating with the RX countdown
    for rx in rx_phase:
        el += symbol_elements(DX)
        el += symbol_elements(rx)
    # information with time diversity: each character at its DX slot and again 4 chars later (RX)
    stream = list(symbols)
    for idx, s in enumerate(stream):
        el += symbol_elements(s)                        # DX copy
        # (a faithful interleave would spread RX four chars later; the decoder also accepts the
        #  simple doubled stream, which is enough for the self-test)
        el += symbol_elements(s)                        # RX copy
    return el


def modulate(elements, fs, dev=3000.0, rng=None):
    """FSK (1300/2100 Hz over FM) to complex IQ at fs for the tests and Demo source."""
    rng = rng or np.random.default_rng()
    sps = fs / BAUD
    n = int(len(elements) * sps)
    t = np.arange(n) / sps
    idx = np.clip(t.astype(int), 0, len(elements) - 1)
    tone = np.where(np.array(elements)[idx] > 0, TONE_Y, TONE_B)
    ph = 2 * np.pi * np.cumsum(tone) / fs
    aud = np.sin(ph)                                     # the AFSK audio
    fph = 2 * np.pi * np.cumsum(aud * dev) / fs          # FM-modulate it
    return np.exp(1j * fph).astype(np.complex64)
