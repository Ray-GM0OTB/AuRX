"""
ais.py - AIS receiver: both channels (161.975 MHz "A" and 162.025 MHz "B") at once from
the wideband samples when the SDR is tuned to 162.000 MHz.

Each channel: mix to baseband, ~7.5 kHz filter, 48 kHz (5 samples per bit), FM
discriminator, DC removal, bit clock recovery, NRZI, HDLC (flag, bit unstuffing, CRC-16),
then the AIS message is parsed (position reports 1/2/3/18/19, base stations 4, static data
5/24, aids to navigation 21).  NMEA !AIVDM sentences are produced too.
"""
import numpy as np

from aprs import crc16_x25

BAUD = 9600
FS_CH = 48_000
SPB = FS_CH / BAUD          # 5 samples per bit
CHANNELS = (("A", -25_000.0), ("B", +25_000.0))   # offsets from 162.000 MHz
CENTER = 162_000_000.0


def _firwin(numtaps, cutoff, fs):
    n = np.arange(numtaps) - (numtaps - 1) / 2
    h = 2 * cutoff / fs * np.sinc(2 * cutoff / fs * n) * np.kaiser(numtaps, 7.0)
    return h / h.sum()


class AISChannel:
    def __init__(self, name, offset, fs_in):
        self.name, self.offset, self.fs_in = name, offset, fs_in
        self.dec = int(round(fs_in / FS_CH))
        self.ok = abs(fs_in / self.dec - FS_CH) < 1
        self.taps = _firwin(int(fs_in / 1500) | 1, 7500.0, fs_in).astype(np.float32)   # ~4 kHz transition band
        self.gate = True
        self.hist = np.zeros(len(self.taps) - 1, np.complex64)
        self.ph = 0.0
        self.phase_i = 0
        self.prev = np.complex64(1)
        self.dc = 0.0
        self.clk = 0.0
        self.last = 0
        self.prev_sym = 0
        self.shift = 0
        self.ones = 0
        self.bits = []
        self.in_frame = False
        self.frames = []
        self.floor = None

    def feed(self, x):
        n = len(x)
        step = -2 * np.pi * self.offset / self.fs_in
        mix = np.exp(1j * (self.ph + step * np.arange(n))).astype(np.complex64)
        self.ph = (self.ph + step * n) % (2 * np.pi)
        full = np.concatenate((self.hist, x * mix))
        self.hist = full[-(len(self.taps) - 1):].copy()
        # filter + decimate (only the kept outputs)
        start = self.phase_i
        y = np.convolve(full, self.taps, "valid")[start::self.dec].astype(np.complex64)
        self.phase_i = (start - n) % self.dec
        if not len(y):
            return []
        z = np.concatenate(([self.prev], y))
        self.prev = y[-1]
        d = np.angle(z[1:] * np.conj(z[:-1]))
        p = float(np.mean(np.abs(y) ** 2))
        self.floor = p if self.floor is None else (min(p, self.floor * 1.02) if p < self.floor * 4 else self.floor * 1.002)
        if self.gate and not self.in_frame and p < self.floor * 2.5:     # quiet channel: nothing to slice
            self.dc += (float(np.mean(d)) - self.dc) * 0.5
            self.shift = 0
            return []
        for v in d.tolist():
            self.dc += (v - self.dc) * 0.004
            sym = 1 if v - self.dc > 0 else 0
            if sym != self.last:                         # transition: pull the bit clock to mid-bit
                self.clk += (SPB / 2 - self.clk) * 0.3
                self.last = sym
            self.clk += 1.0
            if self.clk >= SPB:
                self.clk -= SPB
                self._bit(sym)
        out, self.frames = self.frames, []
        return out

    def _bit(self, sym):
        b = 1 if sym == self.prev_sym else 0               # NRZI
        self.prev_sym = sym
        self.shift = ((self.shift << 1) | b) & 0xFF
        if self.shift == 0x7E:
            if self.in_frame and len(self.bits) >= 7 + 8 * 8:
                self._frame()
            self.in_frame, self.bits, self.ones = True, [], 0
            return
        if not self.in_frame:
            return
        if b:
            self.ones += 1
            if self.ones > 6:
                self.in_frame, self.bits = False, []
                return
            self.bits.append(1)
        else:
            if self.ones == 5:
                self.ones = 0
                return
            self.ones = 0
            self.bits.append(0)
        if len(self.bits) > 1100:
            self.in_frame, self.bits = False, []

    def _frame(self):
        bits = self.bits[:-7]
        nb = len(bits) // 8
        if nb < 8:
            return
        data = bytes(sum(bits[8 * i + k] << k for k in range(8)) for i in range(nb))
        if crc16_x25(data[:-2]) == (data[-2] | data[-1] << 8):
            body = data[:-2]
            # AIS fields are MSB first: reverse the bit order inside each (LSB-first) byte
            payload = []
            for byte in body:
                payload += [(byte >> (7 - k)) & 1 for k in range(8)]
            self.frames.append(payload)


class AISDecoder:
    def __init__(self, fs_in):
        self.fs_in = fs_in
        self.ch = [AISChannel(n, o, fs_in) for n, o in CHANNELS]

    def feed(self, x, tuned_hz=CENTER):
        """x: complex samples at fs_in centred on tuned_hz."""
        out = []
        for c, (_, off) in zip(self.ch, CHANNELS):
            c.offset = CENTER + off - tuned_hz
            if abs(c.offset) > self.fs_in * 0.4:
                continue
            for bits in c.feed(x):
                out.append((c.name, bits))
        return out


# ------------------------------------------------------------------ message parsing
def _u(b, s, n):
    v = 0
    for i in range(s, min(s + n, len(b))):
        v = (v << 1) | b[i]
    return v


def _s(b, s, n):
    v = _u(b, s, n)
    return v - (1 << n) if v & (1 << (n - 1)) else v


def _txt(b, s, n):
    out = ""
    for i in range(s, s + n - 5, 6):
        if i + 6 > len(b):
            break
        c = _u(b, i, 6)
        out += chr(c + 64 if c < 32 else c)
    return out.replace("@", " ").strip()


NAV = ["under way (engine)", "at anchor", "not under command", "restricted manoeuvrability", "constrained by draught",
       "moored", "aground", "fishing", "under way (sail)", "", "", "towing astern", "pushing / towing", "", "AIS-SART",
       ""]


def ship_type(t):
    if t == 30: return "fishing"
    if t in (31, 32): return "towing"
    if t == 33: return "dredger"
    if t == 34: return "diving"
    if t == 35: return "military"
    if t == 36: return "sailing"
    if t == 37: return "pleasure craft"
    if 40 <= t <= 49: return "high speed craft"
    if t == 50: return "pilot"
    if t == 51: return "search and rescue"
    if t == 52: return "tug"
    if t == 53: return "port tender"
    if t == 55: return "law enforcement"
    if t == 58: return "medical"
    if 60 <= t <= 69: return "passenger"
    if 70 <= t <= 79: return "cargo"
    if 80 <= t <= 89: return "tanker"
    if 20 <= t <= 29: return "wing in ground"
    if 90 <= t <= 99: return "other"
    return ""


def _pos(m, b, lon_at, lat_at):
    lon = _s(b, lon_at, 28) / 600000.0
    lat = _s(b, lat_at, 27) / 600000.0
    if -180 <= lon <= 180 and -90 <= lat <= 90 and not (lon == 181 or lat == 91) and (lat or lon):
        m["lat"], m["lon"] = round(lat, 6), round(lon, 6)


def parse(b):
    if len(b) < 38:
        return None
    t = _u(b, 0, 6)
    m = {"type": t, "mmsi": _u(b, 8, 30)}
    if t in (1, 2, 3) and len(b) >= 149:
        m["nav"] = NAV[_u(b, 38, 4)]
        sog = _u(b, 50, 10)
        if sog != 1023:
            m["sog"] = sog / 10
        _pos(m, b, 61, 89)
        cog = _u(b, 116, 12)
        if cog != 3600:
            m["cog"] = cog / 10
        hdg = _u(b, 128, 9)
        if hdg != 511:
            m["hdg"] = hdg
        m["cls"] = "A"
    elif t in (18, 19) and len(b) >= 142:
        sog = _u(b, 46, 10)
        if sog != 1023:
            m["sog"] = sog / 10
        _pos(m, b, 57, 85)
        cog = _u(b, 112, 12)
        if cog != 3600:
            m["cog"] = cog / 10
        hdg = _u(b, 124, 9)
        if hdg != 511:
            m["hdg"] = hdg
        m["cls"] = "B"
        if t == 19 and len(b) >= 312:
            m["name"] = _txt(b, 143, 120)
            m["shiptype"] = ship_type(_u(b, 263, 8))
    elif t == 4 and len(b) >= 134:
        _pos(m, b, 79, 107)
        m["cls"] = "base"
        m["name"] = "Base station"
    elif t == 5 and len(b) >= 420:
        m["callsign"] = _txt(b, 70, 42)
        m["name"] = _txt(b, 112, 120)
        m["shiptype"] = ship_type(_u(b, 232, 8))
        m["length"] = _u(b, 240, 9) + _u(b, 249, 9)
        m["dest"] = _txt(b, 302, 120)
        mo, d, h, mi = _u(b, 274, 4), _u(b, 278, 5), _u(b, 283, 5), _u(b, 288, 6)
        if mo and d:
            m["eta"] = f"{d:02d}/{mo:02d} {h:02d}:{mi:02d}"
        m["draught"] = _u(b, 294, 8) / 10
    elif t == 24 and len(b) >= 160:
        if _u(b, 38, 2) == 0:
            m["name"] = _txt(b, 40, 120)
        else:
            m["shiptype"] = ship_type(_u(b, 40, 8))
            m["callsign"] = _txt(b, 90, 42)
    elif t == 21 and len(b) >= 272:
        m["name"] = _txt(b, 43, 120)
        _pos(m, b, 164, 192)
        m["cls"] = "aton"
    return m


def nmea(bits, channel):
    """!AIVDM sentence(s) for one message (armoured 6-bit payload)."""
    pad = (-len(bits)) % 6
    bb = bits + [0] * pad
    chars = ""
    for i in range(0, len(bb), 6):
        v = _u(bb, i, 6)
        v += 48
        if v > 87:
            v += 8
        chars += chr(v)
    out = []
    parts = [chars[i:i + 60] for i in range(0, len(chars), 60)] or [""]
    for k, p in enumerate(parts):
        s = f"AIVDM,{len(parts)},{k + 1},{'' if len(parts) == 1 else 1},{channel},{p},{pad if k == len(parts) - 1 else 0}"
        cs = 0
        for ch in s:
            cs ^= ord(ch)
        out.append(f"!{s}*{cs:02X}")
    return out
