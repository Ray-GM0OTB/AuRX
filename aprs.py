"""
aprs.py - APRS receiver: Bell 202 AFSK (1200 baud) demodulator, HDLC/AX.25 deframer and
an APRS position parser (uncompressed, compressed, Mic-E, objects and items).

The demodulator band-passes the audio to the tone band, tracks each tone's level separately
(peak and valley, fast attack, slow decay), and runs five slicers with different mark/space
weightings in parallel, so transmitters with pre-emphasis "twist" of up to +-6 dB decode; any
slicer that yields a valid frame wins. Frames with one bad bit, or two adjacent bad bits (one
NRZI error), are repaired through the CRC when the result is a sane AX.25 UI frame with
printable APRS text.

Input: FM discriminator audio at 48 kHz (int16 or float), as produced by the FM demodulator.
"""
import math
import re

import numpy as np

FS = 48_000
BAUD = 1200
DEC = 5                     # correlator output decimated to 9600 Hz = 8 samples per bit
SPB = FS / DEC / BAUD       # 8.0


def crc16_x25(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc ^ 0xFFFF


def _fir_bandpass(n, f1, f2, fs):
    t = np.arange(n) - (n - 1) / 2
    h = (2*f2/fs)*np.sinc(2*f2/fs*t) - (2*f1/fs)*np.sinc(2*f1/fs*t)
    return (h * np.hamming(n)).astype(np.float32)

class _Slicer:
    __slots__ = ("gain", "phase", "last", "prev", "ones", "bits", "in_frame", "shift", "out")
    def __init__(self, gain):
        self.gain = gain; self.phase = 0.0; self.last = 0; self.prev = 0
        self.ones = 0; self.bits = []; self.in_frame = False; self.shift = 0; self.out = []

class AFSKDemod:
    """Bell 202 AFSK -> AX.25 frames. Band-pass, per-tone AGC, several slicers (twist), bit repair."""
    GAINS = (0.5, 0.71, 1.0, 1.41, 2.0)          # space/mark weighting per slicer (-6 .. +6 dB twist)

    def __init__(self, fix_bits=True):
        self.bp = _fir_bandpass(97, 900.0, 2500.0, FS)
        self.bph = np.zeros(len(self.bp) - 1, np.float32)
        n = int(FS / BAUD)                                           # one bit
        t = np.arange(n) / FS
        w = np.hanning(n + 2)[1:-1]
        self.km = (np.exp(-2j*np.pi*1200*t) * w).astype(np.complex64)
        self.ks = (np.exp(-2j*np.pi*2200*t) * w).astype(np.complex64)
        self.hist = np.zeros(n - 1, np.float32)
        self.rem = np.zeros(0, np.complex64)
        self.mpk = self.spk = 1e-3; self.mvl = self.svl = 0.0
        self.sl = [_Slicer(g) for g in self.GAINS]
        self.fix_bits = fix_bits
        self.seen = {}
        self.sample = 0

    def feed(self, audio):
        x = np.asarray(audio, np.float32)
        if not len(x):
            return []
        y = np.convolve(np.concatenate((self.bph, x)), self.bp, "valid").astype(np.float32)
        self.bph = np.concatenate((self.bph, x))[-len(self.bph):]
        full = np.concatenate((self.hist, y))
        self.hist = full[-len(self.hist):].copy()
        fm = np.abs(np.convolve(full, self.km, "valid"))
        fs_ = np.abs(np.convolve(full, self.ks, "valid"))
        e = np.concatenate((self.rem, (fm + 1j * fs_).astype(np.complex64)))
        n = len(e) // DEC
        self.rem = e[n * DEC:]
        e = e[: n * DEC].reshape(n, DEC).mean(1)
        mk, sp = e.real, e.imag
        # per-tone AGC: peak (fast attack, slow decay) and valley tracking, like Dire Wolf
        mn = np.empty(n, np.float32); sn = np.empty(n, np.float32)
        mpk, spk, mvl, svl = self.mpk, self.spk, self.mvl, self.svl
        for i in range(n):
            m = mk[i]; s = sp[i]
            mpk = m if m > mpk else mpk + (m - mpk) * 0.0015
            mvl = m if m < mvl else mvl + (m - mvl) * 0.012
            spk = s if s > spk else spk + (s - spk) * 0.0015
            svl = s if s < svl else svl + (s - svl) * 0.012
            mn[i] = (m - 0.5 * (mpk + mvl)) / (mpk - mvl + 1e-9)
            sn[i] = (s - 0.5 * (spk + svl)) / (spk - svl + 1e-9)
        self.mpk, self.spk, self.mvl, self.svl = mpk, spk, mvl, svl
        out = []
        for sl in self.sl:
            d = (mn - sl.gain * sn).tolist()
            self._run(sl, d)
            out += sl.out; sl.out = []
        self.sample += n
        res = []
        for fr in out:                                  # the slicers find the same packet: report it once
            k = fr
            t = self.seen.get(k)
            if t is None or self.sample - t > 9600 * 2:
                res.append(fr)
            self.seen[k] = self.sample
        if len(self.seen) > 200:
            self.seen = {k: v for k, v in self.seen.items() if self.sample - v < 9600 * 5}
        return res

    def _run(self, sl, d):
        phase, last = sl.phase, sl.last
        for v in d:
            sym = 1 if v > 0 else 0
            if sym != last:
                phase += (SPB / 2 - phase) * 0.3
                last = sym
            phase += 1.0
            if phase >= SPB:
                phase -= SPB
                self._bit(sl, sym)
        sl.phase, sl.last = phase, last

    def _bit(self, sl, sym):
        b = 1 if sym == sl.prev else 0
        sl.prev = sym
        sl.shift = ((sl.shift << 1) | b) & 0xFF
        if sl.shift == 0x7E:
            if sl.in_frame and len(sl.bits) >= 8 * 18:
                self._frame(sl)
            sl.in_frame, sl.bits, sl.ones = True, [], 0
            return
        if not sl.in_frame:
            return
        if b:
            sl.ones += 1
            if sl.ones > 6:
                sl.in_frame, sl.bits = False, []
                return
            sl.bits.append(1)
        else:
            if sl.ones == 5:
                sl.ones = 0
                return
            sl.ones = 0
            sl.bits.append(0)
        if len(sl.bits) > 8 * 400:
            sl.in_frame, sl.bits = False, []

    def _frame(self, sl):
        bits = sl.bits[:-7]
        nb = len(bits) // 8
        if nb < 18 or len(bits) % 8:
            return
        arr = np.array(bits[: nb * 8], np.uint8).reshape(nb, 8)
        data = bytes((arr << np.arange(8)).sum(1).astype(np.uint8))
        if crc16_x25(data[:-2]) == (data[-2] | data[-1] << 8):
            sl.out.append(data[:-2]); return
        if self.fix_bits:
            fixed = fix_frame(data)
            if fixed is not None:
                sl.out.append(fixed)

# ---- bit repair: the CRC is linear, so flipping data bit i changes it by a fixed syndrome
_POLY = 0x8408
def _step(d):
    return (d >> 1) ^ _POLY if d & 1 else d >> 1

_SYN = {}
def _syndromes(nbits):
    s = _SYN.get(nbits)
    if s is None:
        s = {}
        d = _step(1)
        for i in range(nbits - 1, -1, -1):      # bit i is followed by nbits-1-i more steps
            s.setdefault(d, i)
            d = _step(d)
        pairs = {}
        d1 = _step(1)
        prev = None
        seq = []
        for i in range(nbits - 1, -1, -1):
            seq.append(d1); d1 = _step(d1)
        seq.reverse()                             # seq[i] = syndrome of bit i
        for i in range(nbits - 1):
            pairs.setdefault(seq[i] ^ seq[i + 1], i)
        s = (s, pairs)
        if len(_SYN) > 64:
            _SYN.clear()
        _SYN[nbits] = s
    return s

def _ax25_sane(fr):
    if len(fr) < 16:
        return False
    n = 0
    for k in range(0, min(len(fr), 70), 7):          # address fields: shifted A-Z 0-9 space
        a = fr[k:k + 7]
        if len(a) < 7:
            return False
        for c in a[:6]:
            ch = c >> 1
            if c & 1 or not (48 <= ch <= 57 or 65 <= ch <= 90 or ch == 32):
                return False
        n += 1
        if a[6] & 1:
            break
    else:
        return False
    if n < 2:
        return False
    ctl = fr[7 * n:7 * n + 2]
    if not (len(ctl) == 2 and ctl[0] == 0x03 and ctl[1] == 0xF0):
        return False
    info = fr[7 * n + 2:]
    # APRS information is printable text (Mic-E uses 0x1c..0x7f); damaged bytes usually are not
    return len(info) > 0 and all(0x1c <= c <= 0x7f for c in info)

def fix_frame(data):
    """data = frame incl. 2-byte FCS with a bad CRC: try 1 flipped bit or 2 adjacent (one NRZI error)."""
    body, fcs = data[:-2], data[-2] | data[-1] << 8
    calc = crc16_x25(body)
    m = calc ^ fcs
    nbits = len(body) * 8
    single, pairs = _syndromes(nbits)
    cands = []
    if m in single:
        cands.append((single[m],))
    if m in pairs:
        i = pairs[m]; cands.append((i, i + 1))
    if m and (m & (m - 1)) == 0:                     # one bit of the FCS itself was hit
        cands.append(())
    for flips in cands:
        b = bytearray(body)
        for i in flips:
            b[i >> 3] ^= 1 << (i & 7)
        b = bytes(b)
        if _ax25_sane(b) and (not flips or crc16_x25(b) == fcs or (m & (m - 1)) == 0):
            if crc16_x25(b) == fcs or not flips:
                return b
    return None


# ------------------------------------------------------------------ AX.25 / APRS parsing
def _call(b):
    c = "".join(chr(x >> 1) for x in b[:6]).strip()
    ssid = (b[6] >> 1) & 0x0F
    return c + (f"-{ssid}" if ssid else "")


def parse_ax25(frame):
    addrs, i = [], 0
    while i + 7 <= len(frame):
        a = frame[i:i + 7]
        addrs.append((_call(a), bool(a[6] & 0x80)))
        i += 7
        if a[6] & 1:
            break
    if len(addrs) < 2 or i + 2 > len(frame):
        return None
    info = frame[i + 2:]                                    # skip control + PID
    path = [c + ("*" if h else "") for c, h in addrs[2:]]
    return {"dst": addrs[0][0], "src": addrs[1][0], "path": path,
            "info": info.decode("latin-1", "replace")}


SYMBOLS = {">": "car", "-": "house", "_": "weather", "#": "digi", "&": "gateway", "k": "truck",
           "v": "van", "[": "walker", "b": "bike", "Y": "yacht", "s": "boat", "^": "plane",
           "'": "plane", "O": "balloon", "r": "repeater", "y": "yagi", "<": "motorbike",
           "j": "jeep", "R": "rv", "u": "truck", "f": "fire", "a": "ambulance", "U": "bus",
           "=": "train", "X": "helicopter", "n": "node", "l": "laptop", "$": "phone"}

_UNC = re.compile(r"(\d{2})([\d ]{2}\.[\d ]{2})([NS])(.)(\d{3})([\d ]{2}\.[\d ]{2})([EW])(.)")


def _b91(s):
    v = 0
    for ch in s:
        v = v * 91 + ord(ch) - 33
    return v


def _pos_uncompressed(s):
    m = _UNC.match(s)
    if not m:
        return None
    la = int(m.group(1)) + float(m.group(2).replace(" ", "0")) / 60
    lo = int(m.group(5)) + float(m.group(6).replace(" ", "0")) / 60
    la = -la if m.group(3) == "S" else la
    lo = -lo if m.group(7) == "W" else lo
    return la, lo, m.group(4), m.group(8), s[m.end():]


def _pos_compressed(s):
    if len(s) < 13:
        return None
    try:
        la = 90 - _b91(s[1:5]) / 380926.0
        lo = -180 + _b91(s[5:9]) / 190463.0
    except Exception:
        return None
    if not (-90 <= la <= 90 and -180 <= lo <= 180):
        return None
    return la, lo, s[0], s[9], s[13:]


def _pos(s):
    if not s:
        return None
    if s[0].isdigit():
        return _pos_uncompressed(s)
    if s[0] in "/\\" or s[0].isalpha():
        return _pos_compressed(s)
    return None


def _mice(dst, info):
    """Mic-E: latitude in the destination callsign, longitude in the info field."""
    d = dst.split("-")[0]
    if len(d) != 6 or len(info) < 9:
        return None
    digs = []
    for c in d:
        if c.isdigit():
            digs.append(int(c))
        elif "A" <= c <= "J":
            digs.append(ord(c) - ord("A"))
        elif "P" <= c <= "Y":
            digs.append(ord(c) - ord("P"))
        elif c in "KLZ":
            digs.append(0)
        else:
            return None
    la = digs[0] * 10 + digs[1] + (digs[2] * 10 + digs[3] + (digs[4] * 10 + digs[5]) / 100) / 60
    north = "P" <= d[3] <= "Z"
    west = "P" <= d[5] <= "Z"
    lon100 = "P" <= d[4] <= "Z"
    b = [ord(c) for c in info[1:9]]
    lo_d = b[0] - 28 + (100 if lon100 else 0)
    if 180 <= lo_d <= 189:
        lo_d -= 80
    elif 190 <= lo_d <= 199:
        lo_d -= 190
    lo_m = b[1] - 28
    if lo_m >= 60:
        lo_m -= 60
    lo = lo_d + (lo_m + (b[2] - 28) / 100) / 60
    sp = (b[3] - 28) * 10 + (b[4] - 28) // 10
    if sp >= 800:
        sp -= 800
    course = ((b[4] - 28) % 10) * 100 + (b[5] - 28)
    if course >= 400:
        course -= 400
    la = la if north else -la
    lo = -lo if west else lo
    if not (-90 <= la <= 90 and -180 <= lo <= 180):
        return None
    return la, lo, info[8], info[7], info[9:], round(sp * 1.852), course


def parse_aprs(pkt):
    """Adds lat/lon/symbol/comment (when the packet has a position) and a 'kind'."""
    info, out = pkt["info"], dict(pkt)
    if not info:
        return out
    t = info[0]
    res = None
    name = None
    try:
        if t in "!=":
            res, out["kind"] = _pos(info[1:]), "position"
        elif t in "/@":
            res, out["kind"] = _pos(info[8:]), "position"
        elif t in "`'\x1c\x1d":
            r = _mice(pkt["dst"], info)
            if r:
                res = r[:5]
                out["speed_kmh"], out["course"] = r[5], r[6]
            out["kind"] = "position"
        elif t == ";" and len(info) > 18:
            name = info[1:10].strip()
            res, out["kind"] = _pos(info[18:]), "object"
        elif t == ")":
            m = re.match(r"\)([^!_]{3,9})[!_]", info)
            if m:
                name = m.group(1).strip()
                res = _pos(info[m.end():])
            out["kind"] = "item"
        elif t == ">":
            out["kind"], out["comment"] = "status", info[1:].strip()
        elif t == ":":
            out["kind"] = "message"
            out["to"] = info[1:10].strip()
            out["comment"] = info[11:].strip()
        elif t in "_#*$":
            out["kind"] = "weather" if t == "_" else "other"
    except Exception:
        res = None
    if res:
        la, lo, table, code, comment = res
        out.update(lat=round(la, 5), lon=round(lo, 5), table=table, sym=code,
                   symname=SYMBOLS.get(code, "dot"), comment=comment.strip()[:120])
        if name:
            out["name"] = name
    return out


def distance_km(a_lat, a_lon, b_lat, b_lon):
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))
