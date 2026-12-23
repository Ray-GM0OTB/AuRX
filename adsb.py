"""
adsb.py - ADS-B / Mode S receiver for 1090 MHz.

Works on the raw complex samples from the SDR (any rate from about 2 MS/s up; 6 MS/s is
best). Signal path: magnitude, noise floor, magnitude averaged over one pulse width (0.5 us, a
matched filter, so the detection threshold can sit only ~5.6 dB over the noise), rising edges,
then a preamble test at each edge over sub-sample offsets reaching a full sample either side
(pulse energies come from a running sum, so fractional timing costs nothing), PPM bit slicing
over the 56 or 112 data bits, CRC-24 (with single-bit repair for DF17/18), and message parsing.

Decoded: DF17/18 extended squitter (identification, airborne position with CPR, velocity,
emergency/squawk), DF11 all-call (presence), and DF4/5/20/21 surveillance replies
(altitude, squawk) for aircraft already known from a squitter.
"""
import math
import time

import numpy as np

CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"

# ------------------------------------------------------------------ CRC-24 (Mode S)
_POLY = 0xFFF409
_CRC_TABLE = []
for _i in range(256):
    _c = _i << 16
    for _ in range(8):
        _c = ((_c << 1) ^ _POLY) if _c & 0x800000 else (_c << 1)
    _CRC_TABLE.append(_c & 0xFFFFFF)


def crc24(data):
    """Remainder over all bytes but the last 3, xor the last 3 (0 = message intact)."""
    c = 0
    for b in data[:-3]:
        c = ((c << 8) & 0xFFFFFF) ^ _CRC_TABLE[((c >> 16) ^ b) & 0xFF]
    return c ^ ((data[-3] << 16) | (data[-2] << 8) | data[-1])


def _syndromes(nbits):
    out = {}
    nbytes = nbits // 8
    for i in range(nbits - 24):          # errors in the parity field itself are not worth repairing
        d = bytearray(nbytes)
        d[i // 8] = 0x80 >> (i % 8)
        out[crc24(d)] = i
    return out


_SYN112 = _syndromes(112)

# ------------------------------------------------------------------ field helpers


def _bits(data, start, n):
    """n bits from bit index `start` (1-based like the Mode S documents use 1..112 -> we use 0-based)."""
    v = int.from_bytes(data, "big")
    total = len(data) * 8
    return (v >> (total - start - n)) & ((1 << n) - 1)


def _ac13(v):
    """13-bit altitude code (DF4/20/0/16): feet, or None."""
    if not v:
        return None
    m = v & 0x40
    q = v & 0x10
    if m:
        return None                                    # metres: very rare
    if q:
        n = ((v & 0x1F80) >> 2) | ((v & 0x20) >> 1) | (v & 0x0F)
        return n * 25 - 1000
    return _gillham(v)


def _ac12(v):
    """12-bit altitude field of airborne position squitters: feet, or None."""
    if not v:
        return None
    if v & 0x10:
        n = ((v & 0xFE0) >> 1) | (v & 0x0F)
        return n * 25 - 1000
    # Gillham: re-insert the M bit position to make a 13-bit code
    return _gillham(((v & 0xFC0) << 1) | (v & 0x3F))


def _gillham(ac13):
    """Gray-coded (100 ft steps) altitude from old transponders: not decoded (rare, error-prone)."""
    return None


def _squawk(id13):
    """13-bit identity field -> 4-digit squawk string."""
    c1, a1, c2, a2, c4, a4 = (id13 >> 12) & 1, (id13 >> 11) & 1, (id13 >> 10) & 1, (id13 >> 9) & 1, (id13 >> 8) & 1, (id13 >> 7) & 1
    b1, d1, b2, d2, b4, d4 = (id13 >> 5) & 1, (id13 >> 4) & 1, (id13 >> 3) & 1, (id13 >> 2) & 1, (id13 >> 1) & 1, id13 & 1
    a = a4 * 4 + a2 * 2 + a1
    b = b4 * 4 + b2 * 2 + b1
    c = c4 * 4 + c2 * 2 + c1
    d = d4 * 4 + d2 * 2 + d1
    return f"{a}{b}{c}{d}"


CATEGORY = {
    (4, 1): "light", (4, 2): "small", (4, 3): "large", (4, 4): "high vortex large", (4, 5): "heavy",
    (4, 6): "high performance", (4, 7): "rotorcraft", (3, 1): "glider", (3, 2): "lighter than air",
    (3, 3): "parachutist", (3, 4): "ultralight", (3, 6): "drone", (3, 7): "space vehicle",
    (2, 1): "surface emergency vehicle", (2, 3): "surface service vehicle", (2, 4): "ground obstruction",
}
EMERGENCY = {1: "general emergency", 2: "medical", 3: "minimum fuel", 4: "no communications",
             5: "unlawful interference", 6: "downed aircraft"}

# ------------------------------------------------------------------ CPR position
NZ = 15


def _nl(lat):
    lat = abs(lat)
    if lat >= 87.0:
        return 1 if lat > 87.0 else 2
    if lat < 1e-9:
        return 59
    a = 1 - math.cos(math.pi / (2 * NZ))
    b = math.cos(math.pi / 180.0 * lat) ** 2
    return int(math.floor(2 * math.pi / math.acos(1 - a / b)))


def cpr_global(even, odd, newest_odd):
    """even/odd: (lat_cpr, lon_cpr) 17-bit values. Returns (lat, lon) or None."""
    lat0, lon0 = even[0] / 131072.0, even[1] / 131072.0
    lat1, lon1 = odd[0] / 131072.0, odd[1] / 131072.0
    d0, d1 = 360.0 / 60, 360.0 / 59
    j = math.floor(59 * lat0 - 60 * lat1 + 0.5)
    rlat0 = d0 * ((j % 60) + lat0)
    rlat1 = d1 * ((j % 59) + lat1)
    if rlat0 >= 270:
        rlat0 -= 360
    if rlat1 >= 270:
        rlat1 -= 360
    if _nl(rlat0) != _nl(rlat1):
        return None                                   # straddles a longitude zone boundary
    if newest_odd:
        lat, nl, lon_c = rlat1, _nl(rlat1), lon1
        ni = max(nl - 1, 1)
    else:
        lat, nl, lon_c = rlat0, _nl(rlat0), lon0
        ni = max(nl, 1)
    m = math.floor(lon0 * (nl - 1) - lon1 * nl + 0.5)
    lon = (360.0 / ni) * ((m % ni) + lon_c)
    if lon >= 180:
        lon -= 360
    if not (-90 <= lat <= 90):
        return None
    return lat, lon


def cpr_local(ref_lat, ref_lon, cpr, odd):
    """Position relative to a reference within ~180 NM (half a CPR zone)."""
    lat_c, lon_c = cpr[0] / 131072.0, cpr[1] / 131072.0
    dlat = 360.0 / (59 if odd else 60)
    j = math.floor(ref_lat / dlat) + math.floor((ref_lat % dlat) / dlat - lat_c + 0.5)
    lat = dlat * (j + lat_c)
    nl = _nl(lat) - (1 if odd else 0)
    dlon = 360.0 / max(nl, 1)
    m = math.floor(ref_lon / dlon) + math.floor((ref_lon % dlon) / dlon - lon_c + 0.5)
    lon = dlon * (m + lon_c)
    if lon >= 180:
        lon -= 360
    return lat, lon


def km_between(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(h)))


# ------------------------------------------------------------------ demodulator
# preamble pulse starts (microseconds); each pulse is 0.5 us
_PULSES = (0.0, 1.0, 3.5, 4.5)
THR_K, PRE_K, PRE_MIN, PRE_MEAN = 1.9, 1.6, 1.3, 1.8
KEEP = 4
_QUIET = ((0.5, 1.0), (1.5, 3.5), (5.0, 7.5))


class ADSBDemod:
    """Finds Mode S frames in complex samples at fs. feed() returns [(bytes, level_db)]."""

    def __init__(self, fs):
        self.fs = float(fs)
        self.spu = self.fs / 1e6                       # samples per microsecond
        self.tail = np.zeros(0, np.float32)
        self.abs0 = 0                                  # absolute sample index of tail[0]
        self.done_until = 0                            # absolute index: frames before this are decoded
        self.noise = None
        self.frames = 0
        self.crc_bad = 0
        self.peak = 0.0                                # largest magnitude since the last stats() call
        self.pre = 0                                   # preambles that passed, for the diagnostics
        # sub-sample start offsets to try, in microseconds before the detected edge
        self.box = max(1, int(round(0.5 * self.spu)))     # half-microsecond matched filter (one pulse)
        self.thr_k = THR_K
        self.pre_k = PRE_K
        step = min(0.1, 0.25 / self.spu)
        lo_us = -(1.0 / self.spu + 0.35)                # the smoothed edge can be early or a sample late
        hi_us = self.box / self.spu + 0.1                 # the edge sample can hold only the start of a pulse
        self.offsets = np.arange(lo_us, hi_us + 1e-6, step).astype(np.float64)
        self.need = int(math.ceil(122 * self.spu)) + 4   # samples needed after a preamble start
        self.known = {}                                # ICAO -> time, shared with the tracker

    def feed(self, x):
        m = np.abs(x).astype(np.float32)
        buf = np.concatenate((self.tail, m)) if len(self.tail) else m
        base = self.abs0
        n = len(buf)
        # noise floor: median of the block, smoothed
        nf = float(np.median(m[:: max(1, len(m) // 4096)])) + 1e-9
        self.noise = nf if self.noise is None else 0.9 * self.noise + 0.1 * nf
        if len(m):
            self.peak = max(self.peak, float(m.max()))
        out = []
        last = n - self.need
        if last > 1:
            # edges on the magnitude averaged over one pulse width: the noise is smoothed away, so the
            # threshold can sit much lower than on single samples (a pulse is 0.5 us at any rate)
            if self.box > 1:
                cs = np.cumsum(np.concatenate(([0.0], buf[:last + self.box])), dtype=np.float64)
                sm = ((cs[self.box:self.box + last] - cs[:last]) / self.box).astype(np.float32)
            else:
                sm = buf[:last]
            above = sm > self.noise * self.thr_k
            edges = np.flatnonzero(above[1:] & ~above[:-1]) + 1
            edges = edges[edges + base >= self.done_until]
            if len(edges):
                out = self._try(buf, edges, base)
        # keep enough history for a frame that started near the end of this block
        keep = min(n, self.need + 4)
        self.tail = buf[n - keep:].copy()
        self.abs0 = base + n - keep
        return out

    def _try(self, buf, edges, base):
        spu = self.spu
        cs = np.concatenate(([0.0], np.cumsum(buf, dtype=np.float64)))
        top = len(cs) - 1

        def at(pos):                            # cs at fractional sample positions (linear interpolation)
            pos = np.clip(pos, 0.0, top - 1e-9)
            i = pos.astype(np.int64)
            f = pos - i
            return cs[i] + f * (cs[i + 1] - cs[i])

        def energy(start, a_us, b_us):          # integral of magnitude between start+a and start+b
            return at(start + b_us * spu) - at(start + a_us * spu)

        no = len(self.offsets)
        starts = np.maximum(edges[:, None] + self.offsets[None, :] * spu, 0.0)       # (edges, offsets)
        flat = starts.ravel()
        hi = np.stack([energy(flat, p, p + 0.5) for p in _PULSES])           # (4, N)
        lo = sum(energy(flat, a, b) for a, b in _QUIET) / sum(b - a for a, b in _QUIET) * 0.5
        hmin = hi.min(axis=0)
        hmean = hi.mean(axis=0)
        noise_half = self.noise * 0.5 * spu
        ok = (hmin > PRE_MIN * lo) & (hmean > PRE_MEAN * lo) & (hmean > self.pre_k * noise_half)
        if not ok.any():
            return []
        self.pre += int(ok.reshape(-1, no).any(axis=1).sum())
        # slice bits only at the best-fitting offsets of each edge (the preamble's pulses against its gaps)
        score = np.where(ok, (hmean - lo) / (hmean + lo + 1e-12) + 0.5 * hmin / (hmean + 1e-12), -1.0).reshape(-1, no)
        best = np.argsort(-score, axis=1)[:, :KEEP]
        rows = np.repeat(np.arange(len(edges)), best.shape[1])
        sel = rows * no + best.ravel()
        sel = sel[ok[sel]]
        starts, hmean = flat[sel], hmean[sel]
        # bit slicing for 112 bits (short frames use the first 56)
        k = np.arange(112, dtype=np.float64)
        a = energy(starts[:, None], 8.0 + k[None, :], 8.5 + k[None, :])
        b = energy(starts[:, None], 8.5 + k[None, :], 9.0 + k[None, :])
        bits = (a > b).astype(np.uint8)
        weak = np.abs(a - b) < 0.15 * (a + b + 1e-9)
        packed = np.packbits(bits, axis=1)
        # pass 1: frames whose CRC proves them (DF17/18, DF11); pass 2: address/parity replies
        # (DF0/4/5/16/20/21) from aircraft already known, where they don't overlap a pass-1 frame
        order = np.argsort(starts)
        cands = []
        for i in order:
            data = bytes(packed[i])
            df = data[0] >> 3
            long_ = df >= 16
            nb = 112 if long_ else 56
            if weak[i, :nb].sum() > (24 if long_ else 8):
                continue
            frame = data if long_ else data[:7]
            res = crc24(frame)
            if df in (17, 18):
                if res:
                    pos = _SYN112.get(res)
                    if pos is None:
                        self.crc_bad += 1
                        continue
                    fb = bytearray(frame)
                    fb[pos // 8] ^= 0x80 >> (pos % 8)
                    frame, res = bytes(fb), 0
                cands.append((0, i, frame, res, nb))
            elif df == 11:
                if res >= 80 and res not in self.known:
                    continue
                cands.append((0 if res == 0 else 1, i, frame, res, nb))
            elif df in (0, 4, 5, 16, 20, 21):
                if res in self.known:
                    cands.append((1, i, frame, res, nb))
        out = []
        taken = []                                     # (start, end) absolute
        best_end = self.done_until
        for tier in (0, 1):
            for _, i, frame, res, nb in (c for c in cands if c[0] == tier):
                s_abs = base + starts[i]
                e_abs = s_abs + (8 + nb) * spu
                if s_abs < self.done_until or any(a < e_abs and s_abs < b for a, b in taken):
                    continue
                taken.append((s_abs, e_abs))
                lvl = 20 * math.log10(max(hmean[i] / (0.5 * spu), 1e-9) / max(self.noise, 1e-9))
                out.append((frame, res, round(lvl, 1)))
                self.frames += 1
                best_end = max(best_end, e_abs)
        self.done_until = max(self.done_until, best_end)
        return out


    def stats(self):
        """Counters since the last call, for the receiver diagnostics: noise and peak in dBFS."""
        out = {"noise_dbfs": round(20 * math.log10(max(self.noise or 1e-9, 1e-9)), 1),
               "peak_dbfs": round(20 * math.log10(max(self.peak, 1e-9)), 1),
               "pre": self.pre, "crc_bad": self.crc_bad}
        self.peak, self.pre, self.crc_bad = 0.0, 0, 0
        return out


# ------------------------------------------------------------------ message decoding + tracking
class ADSBTracker:
    """Turns frames into aircraft updates. update dicts: {"hex", fields...}."""

    def __init__(self, home=None):
        self.home = home                    # (lat, lon) of the receiver, if known
        self.ac = {}                        # hex -> state (cpr frames, last position)
        self.known = {}                     # hex -> last time seen in a squitter / all-call

    def handle(self, frame, res, lvl, now=None):
        now = now or time.time()
        df = frame[0] >> 3
        if df in (17, 18):
            if df == 18 and (frame[0] & 7) not in (0, 1, 6):
                return None                  # TIS-B / ADS-R with non-ICAO addresses
            icao = (frame[1] << 16) | (frame[2] << 8) | frame[3]
            self.known[icao] = now
            u = {"hex": f"{icao:06X}", "lvl": lvl, "df": df}
            self._es(frame, icao, u, now)
            return u
        if df == 11:
            icao = (frame[1] << 16) | (frame[2] << 8) | frame[3]
            if res != 0 and icao not in self.known:
                return None                   # interrogator code non-zero: trust only aircraft we know
            self.known[icao] = now
            return {"hex": f"{icao:06X}", "lvl": lvl, "df": df}
        if df in (0, 4, 5, 16, 20, 21):
            icao = res                        # address/parity: the remainder is the aircraft address
            t = self.known.get(icao)
            if t is None or now - t > 60:
                return None
            u = {"hex": f"{icao:06X}", "lvl": lvl, "df": df}
            f13 = _bits(frame, 19, 13)
            if df in (0, 4, 16, 20):
                alt = _ac13(f13)
                if alt is not None and -1500 < alt < 60000:
                    u["alt"] = alt
            else:
                u["squawk"] = _squawk(f13)
            return u
        return None

    def _es(self, frame, icao, u, now):
        tc = _bits(frame, 32, 5)
        st = self.ac.setdefault(icao, {})
        if 1 <= tc <= 4:
            cat = _bits(frame, 37, 3)
            cs = "".join(CHARSET[_bits(frame, 40 + 6 * i, 6)] for i in range(8)).replace("#", "").strip()
            if cs:
                u["flight"] = cs
            c = CATEGORY.get((tc, cat))
            if c:
                u["cat"] = c
        elif 9 <= tc <= 18 or 20 <= tc <= 22:
            a12 = _bits(frame, 40, 12)
            if tc <= 18:
                alt = _ac12(a12)
            else:
                alt = int(a12 * 3.28084) if a12 else None        # GNSS height, metres
            if alt is not None and -1500 < alt < 60000:
                u["alt"] = alt
            odd = _bits(frame, 53, 1)
            cpr = (_bits(frame, 54, 17), _bits(frame, 71, 17))
            st["odd" if odd else "even"] = (cpr, now)
            pos = None
            e, o = st.get("even"), st.get("odd")
            if e and o and abs(e[1] - o[1]) < 10:
                pos = cpr_global(e[0], o[0], bool(odd))
            if pos is None and st.get("pos") and now - st["pos"][2] < 60:
                pos = cpr_local(st["pos"][0], st["pos"][1], cpr, odd)
                if km_between(pos, st["pos"]) > 50:
                    pos = None
            if pos is None and self.home and not st.get("pos"):
                cand = cpr_local(self.home[0], self.home[1], cpr, odd)
                if km_between(cand, self.home) < 300:
                    pos = cand
                    st["home_fix"] = True
            if pos is not None:
                prev = st.get("pos")
                # reject jumps (bad global decode): over ~ 1500 km/h since the last fix
                if prev and km_between(pos, prev) > 0.5 + 0.42 * max(1.0, now - prev[2]):
                    st.pop("pos", None)
                    return
                if self.home and km_between(pos, self.home) > 600:
                    return
                st["pos"] = (pos[0], pos[1], now)
                u["lat"], u["lon"] = round(pos[0], 5), round(pos[1], 5)
        elif tc == 19:
            sub = _bits(frame, 37, 3)
            if sub in (1, 2):
                ew_d, ew_v = _bits(frame, 45, 1), _bits(frame, 46, 10)
                ns_d, ns_v = _bits(frame, 56, 1), _bits(frame, 57, 10)
                if ew_v and ns_v:
                    k = 4 if sub == 2 else 1
                    vx = (ew_v - 1) * k * (-1 if ew_d else 1)
                    vy = (ns_v - 1) * k * (-1 if ns_d else 1)
                    u["gs"] = round(math.hypot(vx, vy))
                    u["trk"] = round(math.degrees(math.atan2(vx, vy)) % 360)
            elif sub in (3, 4):
                if _bits(frame, 45, 1):
                    u["trk"] = round(_bits(frame, 46, 10) * 360 / 1024)
                asv = _bits(frame, 57, 10)
                if asv:
                    u["ias" if not _bits(frame, 56, 1) else "tas"] = (asv - 1) * (4 if sub == 4 else 1)
            vr = _bits(frame, 69, 9)
            if vr:
                u["vr"] = (vr - 1) * 64 * (-1 if _bits(frame, 68, 1) else 1)
        elif tc == 28 and _bits(frame, 37, 3) == 1:
            es = _bits(frame, 40, 3)
            u["squawk"] = _squawk(_bits(frame, 43, 13))
            u["emergency"] = EMERGENCY.get(es, "")

    def prune(self, now=None):
        now = now or time.time()
        for k in [k for k, t in self.known.items() if now - t > 300]:
            self.known.pop(k, None)
            self.ac.pop(k, None)


# ------------------------------------------------------------------ test signal (for tests / demo)
def encode_es(icao, me_bits_int, df=17, ca=5):
    """A 112-bit DF17 frame (bytes) with the given 56-bit ME field and a valid CRC."""
    head = (df << 3) | ca
    d = bytearray([head, (icao >> 16) & 0xFF, (icao >> 8) & 0xFF, icao & 0xFF])
    d += me_bits_int.to_bytes(7, "big")
    d += b"\0\0\0"
    r = crc24(bytes(d))
    d[-3:] = bytes([(r >> 16) & 0xFF, (r >> 8) & 0xFF, r & 0xFF])
    return bytes(d)


def modulate(frame, fs, amp=1.0):
    """Mode S PPM burst (magnitude envelope) sampled at fs, as complex samples."""
    spu = fs / 1e6
    nb = len(frame) * 8
    dur = 8 + nb
    t = np.arange(int(math.ceil((dur + 1) * spu))) / spu       # microseconds
    env = np.zeros(len(t), np.float32)
    on = []
    for p in _PULSES:
        on.append((p, p + 0.5))
    v = int.from_bytes(frame, "big")
    for k in range(nb):
        bit = (v >> (nb - 1 - k)) & 1
        s = 8 + k + (0 if bit else 0.5)
        on.append((s, s + 0.5))
    for a, b in on:
        env[(t >= a) & (t < b)] = amp
    return env.astype(np.complex64)
