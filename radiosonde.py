"""
radiosonde.py - weather-balloon radiosonde decoder for AuRX (by GM0OTB).

Decodes the telemetry that disposable weather sondes transmit on 400-406 MHz as they rise
(twice-daily launches from Met Office and other sites). Gives each sonde's serial number and
its live GPS position, so it can be plotted and chased on the map like an aircraft.

Supported:
  Vaisala RS41 (RS41-SG / -SGP)  the type the UK Met Office and most of Europe fly.
      GFSK, 4800 bit/s, continuous frames.  Signal chain:
        channel filter + decimation to 48 kHz -> FM discriminator -> bit-clock recovery
        -> 8-byte frame header (0x10 B6 CA 11 22 96 12 F8, on-air LSB-first, either polarity)
        -> de-whiten with the 64-byte Vaisala XOR mask
        -> walk the data blocks ([ID][len][data][CRC-16]) and check each block's CRC-16/CCITT
        -> status block (0x79): serial, frame number, battery
        -> GPS position block (0x7C): ECEF x/y/z + velocity -> latitude, longitude, altitude.
      Reed-Solomon error correction is present in the frame but not needed here: each block
      carries its own CRC, so only error-free blocks are used and nothing has to be guessed.

  Graw DFM (DFM-09 / -17)  added separately; see DFMDemod.

Nothing here is encrypted - sonde telemetry is sent in the clear by design. The frame format
is from the public reverse-engineering of the RS41 (bazjo/RS41_Decoding, rs1729/RS); the mask
and header are protocol constants, and the ECEF->geodetic step is standard WGS84 maths.

build_rs41_frame()/modulate() generate a test signal, used by the tests and the Demo source.
"""
import math
import time

import numpy as np

FS_CH = 48_000
RS41_BAUD = 4800.0
SPS = 10                              # samples per bit after resampling

# 8-byte RS41 frame header, and the same bits as sent on air (each byte LSB-first)
RS41_HEADER = bytes((0x10, 0xB6, 0xCA, 0x11, 0x22, 0x96, 0x12, 0xF8))
# 64-byte Vaisala de-whitening mask (XOR), applied from frame byte 8 onwards (mask index = byte index)
RS41_MASK = bytes((
    0x96, 0x83, 0x3E, 0x51, 0xB1, 0x49, 0x08, 0x98, 0x32, 0x05, 0x59, 0x0E, 0xF9, 0x44, 0xC6, 0x26,
    0x21, 0x60, 0xC2, 0xEA, 0x79, 0x5D, 0x6D, 0xA1, 0x54, 0x69, 0x47, 0x0C, 0xDC, 0xE8, 0x5C, 0xF1,
    0xF7, 0x76, 0x82, 0x7F, 0x07, 0x99, 0xA2, 0x2C, 0x93, 0x7C, 0x30, 0x63, 0xF5, 0x10, 0x2E, 0x61,
    0xD0, 0xBC, 0xB4, 0xB6, 0x06, 0xAA, 0xF4, 0x23, 0x78, 0x6E, 0x3B, 0xAE, 0xBF, 0x7B, 0x4C, 0xC1))

RS41_FRAME_LEN = 320                  # standard frame; extended (ozone) frames are 518
RS41_FRAME_EXT = 518
POS_FRAMETYPE = 0x38                  # 0x0F = standard (320), 0xF0 = extended (518)
BLOCK_START = 0x39                    # first data block (after header + 48-byte Reed-Solomon)
B_STATUS = 0x79
B_GPSPOS = 0x7C
B_GPSINFO = 0x7B
B_MEAS = 0x7A

WGS_A = 6378137.0                     # WGS84 ellipsoid
WGS_E2 = 6.69437999014e-3


def _header_bits(hdr):
    """Bits as they go on air: each byte LSB-first."""
    out = []
    for by in hdr:
        out += [(by >> j) & 1 for j in range(8)]
    return np.array(out, np.int8)


RS41_HDR_BITS = _header_bits(RS41_HEADER)


def crc16_ccitt(data):
    """CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no final XOR (RS41 blocks)."""
    crc = 0xFFFF
    for by in data:
        crc ^= (by << 8) & 0xFFFF
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def ecef_to_lla(x, y, z):
    """WGS84 earth-centred-earth-fixed metres -> (lat deg, lon deg, altitude m)."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1.0:                                           # at/over a pole
        lat = math.copysign(math.pi / 2, z)
        return math.degrees(lat), math.degrees(lon), abs(z) - WGS_A * math.sqrt(1 - WGS_E2)
    lat = math.atan2(z, p * (1 - WGS_E2))
    for _ in range(6):                                    # Bowring iteration
        sl = math.sin(lat)
        n = WGS_A / math.sqrt(1 - WGS_E2 * sl * sl)
        alt = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - WGS_E2 * n / (n + alt)))
    sl = math.sin(lat)
    n = WGS_A / math.sqrt(1 - WGS_E2 * sl * sl)
    alt = p / math.cos(lat) - n
    return math.degrees(lat), math.degrees(lon), alt


# ------------------------------------------------------------------ RS41 frame parsing
def parse_rs41_frame(frame):
    """De-whitened frame bytes -> dict of what decoded (serial, frame#, lat/lon/alt...), or None.

    Only blocks whose CRC-16 checks are used; a block with a bad CRC is skipped, so a result is
    returned whenever at least the position or the status block came through cleanly."""
    n = len(frame)
    out = {"blocks": [], "bad": 0}
    p = BLOCK_START
    got = False
    while p + 4 <= n:
        bid = frame[p]
        ln = frame[p + 1]
        if bid == 0 or p + 4 + ln > n:
            break
        data = frame[p + 2:p + 2 + ln]
        crc = frame[p + 2 + ln] | (frame[p + 3 + ln] << 8)
        ok = crc16_ccitt(data) == crc
        out["blocks"].append((bid, ln, ok))
        if ok:
            got = True
            _parse_block(bid, data, out)
        else:
            out["bad"] += 1
        p += 4 + ln
    return out if got else None


def _parse_block(bid, d, out):
    if bid == B_STATUS and len(d) >= 10:
        out["frame_no"] = d[0] | (d[1] << 8)
        serial = bytes(d[2:10]).decode("ascii", "replace").strip("\x00 ")
        if serial.isprintable():
            out["serial"] = serial
    elif bid == B_GPSPOS and len(d) >= 18:
        x = int.from_bytes(d[0:4], "little", signed=True) / 100.0     # cm -> m
        y = int.from_bytes(d[4:8], "little", signed=True) / 100.0
        z = int.from_bytes(d[8:12], "little", signed=True) / 100.0
        vx = int.from_bytes(d[12:14], "little", signed=True) / 100.0  # cm/s -> m/s
        vy = int.from_bytes(d[14:16], "little", signed=True) / 100.0
        vz = int.from_bytes(d[16:18], "little", signed=True) / 100.0
        if abs(x) + abs(y) + abs(z) < 1e6:                            # all-zero before a fix
            return
        lat, lon, alt = ecef_to_lla(x, y, z)
        if -90 <= lat <= 90 and -180 <= lon <= 180 and -500 < alt < 60000:
            out["lat"], out["lon"], out["alt"] = round(lat, 6), round(lon, 6), round(alt, 1)
            # horizontal speed and climb from the ECEF velocity, rotated to local east/north/up
            sla, cla = math.sin(math.radians(lat)), math.cos(math.radians(lat))
            slo, clo = math.sin(math.radians(lon)), math.cos(math.radians(lon))
            ve = -slo * vx + clo * vy
            vn = -sla * clo * vx - sla * slo * vy + cla * vz
            vu = cla * clo * vx + cla * slo * vy + sla * vz
            out["speed"] = round(math.hypot(ve, vn) * 3.6, 1)         # km/h
            out["climb"] = round(vu, 1)                               # m/s
            out["course"] = round(math.degrees(math.atan2(ve, vn)) % 360, 0)
        if len(d) >= 19:
            out["sats"] = d[18]


# ------------------------------------------------------------------ RS41 demodulator
class RS41Demod:
    """FM-discriminator samples at fs -> RS41 frames -> telemetry dicts."""

    def __init__(self, fs=FS_CH):
        self.fs = float(fs)
        self.L = max(1, int(round(self.fs / RS41_BAUD)))   # 1-bit matched filter
        self.cs_tail = np.zeros(self.L, np.float64)
        self.step = self.fs / (SPS * RS41_BAUD)
        self.t = 0.0
        self.tail = np.zeros(1, np.float32)
        self.dc = 0.0
        self.alpha = 1.0 / (SPS * 40)
        self.phase = 0.0
        self.last = False
        # frame assembly
        self.sr = 0                                        # 64-bit header shift register
        self.collecting = False
        self.inv = False
        self.bitbuf = 0
        self.nbit = 0
        self.frame = bytearray()
        self.want = RS41_FRAME_LEN
        self.hdr_hits = 0
        self.frames_ok = 0
        self.blocks_ok = 0
        self.blocks_bad = 0

    # ---- bit clock (shared design with the pager decoder)
    def feed(self, f):
        c = np.concatenate((self.cs_tail, f.astype(np.float64)))
        cs = np.cumsum(c)
        m = (cs[self.L:] - cs[:-self.L]) / self.L
        self.cs_tail = c[-self.L:]
        buf = np.concatenate((self.tail, m.astype(np.float32)))
        last = len(buf) - 1
        if last < 1:
            return []
        n = int(np.floor((last - self.t) / self.step)) + 1
        if n <= 0:
            self.t -= len(m)
            self.tail = buf[-1:]
            return []
        pos = self.t + self.step * np.arange(n)
        s = np.interp(pos, np.arange(len(buf)), buf)
        self.t = pos[-1] + self.step - last
        self.tail = buf[-1:]
        return self._clock(s)

    def _clock(self, s):
        dc, a, ph, last = self.dc, self.alpha, self.phase, self.last
        inc = 1.0 / SPS
        out = []
        for v in s.tolist():
            x = v - dc
            dc += a * x
            pos = x > 0
            if pos != last:
                ph -= 0.25 * (ph - 0.5 - 0.5 * inc)
                last = pos
            ph += inc
            if ph >= 1.0:
                ph -= 1.0
                r = self._bit(1 if pos else 0)
                if r:
                    out.append(r)
        self.dc, self.phase, self.last = dc, ph, last
        return out

    def _bit(self, b):
        if not self.collecting:
            self.sr = ((self.sr << 1) | b) & ((1 << 64) - 1)
            srbits = np.array([(self.sr >> (63 - i)) & 1 for i in range(64)], np.int8)
            # header arrives LSB-first per byte; match it and its inverse (either FSK polarity)
            e = int(np.count_nonzero(srbits != RS41_HDR_BITS))
            ei = 64 - e
            if e <= 6 or ei <= 6:
                self.inv = ei <= 6
                self.collecting = True
                self.bitbuf = self.nbit = 0
                self.frame = bytearray(RS41_HEADER)
                self.want = RS41_FRAME_LEN
                self.hdr_hits += 1
            return None
        bit = b ^ 1 if self.inv else b
        self.bitbuf |= bit << self.nbit                    # bytes are LSB-first on air
        self.nbit += 1
        if self.nbit == 8:
            idx = len(self.frame)
            self.frame.append(self.bitbuf ^ RS41_MASK[idx % 64])
            if idx == POS_FRAMETYPE:
                self.want = RS41_FRAME_EXT if self.frame[idx] == 0xF0 else RS41_FRAME_LEN
            self.bitbuf = self.nbit = 0
            if len(self.frame) >= self.want:
                self.collecting = False
                return self._finish()
        return None

    def _finish(self):
        res = parse_rs41_frame(self.frame)
        if res is None:
            return None
        self.frames_ok += 1
        self.blocks_ok += sum(1 for _, _, ok in res["blocks"] if ok)
        self.blocks_bad += res["bad"]
        res["type"] = "RS41"
        return res


class RadiosondeDecoder:
    """AuRX front end: wide complex IQ (tuned channel at 0 Hz, fs_in) -> 48 kHz channel ->
    FM discriminator -> RS41 frames. Returns a list of telemetry dicts per feed()."""

    def __init__(self, fs_in):
        self.fs_in = fs_in
        self.dec = max(1, int(round(fs_in / FS_CH)))
        self.fs = fs_in / self.dec
        n = int(fs_in / 1200) | 1
        k = np.arange(n) - (n - 1) / 2
        h = np.sinc(2 * 9000 / fs_in * k) * np.kaiser(n, 7.0)         # ~18 kHz channel
        self.taps = (h / h.sum()).astype(np.float32)
        self.zi = np.zeros(n - 1, np.complex64)
        self.ph = 0
        self.prev = np.complex64(1)
        self.rs41 = RS41Demod(self.fs)
        self.level = 0.0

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
        f = (np.angle(z[1:] * np.conj(z[:-1])) * (self.fs / (2 * np.pi))).astype(np.float32)
        out = []
        for r in self.rs41.feed(f):
            if r:
                out.append(r)
        return out

    @property
    def stats(self):
        d = self.rs41
        return {"hdr": d.hdr_hits, "frames": d.frames_ok, "blk_ok": d.blocks_ok, "blk_bad": d.blocks_bad}


# ------------------------------------------------------------------ test / demo signal
def _lla_to_ecef(lat, lon, alt):
    la, lo = math.radians(lat), math.radians(lon)
    n = WGS_A / math.sqrt(1 - WGS_E2 * math.sin(la) ** 2)
    x = (n + alt) * math.cos(la) * math.cos(lo)
    y = (n + alt) * math.cos(la) * math.sin(lo)
    z = (n * (1 - WGS_E2) + alt) * math.sin(la)
    return x, y, z


def build_rs41_frame(serial="S1234567", frame_no=1, lat=55.8, lon=-3.1, alt=12000.0,
                     ve=0.0, vn=0.0, vu=5.0):
    """A standard (320-byte) RS41 frame carrying a status block and a GPS position block."""
    frame = bytearray(RS41_FRAME_LEN)
    frame[0:8] = RS41_HEADER
    frame[POS_FRAMETYPE] = 0x0F

    def put_block(p, bid, data):
        frame[p] = bid
        frame[p + 1] = len(data)
        frame[p + 2:p + 2 + len(data)] = data
        crc = crc16_ccitt(data)
        frame[p + 2 + len(data)] = crc & 0xFF
        frame[p + 3 + len(data)] = (crc >> 8) & 0xFF
        return p + 4 + len(data)

    status = bytearray(40)
    status[0] = frame_no & 0xFF
    status[1] = (frame_no >> 8) & 0xFF
    status[2:10] = serial.encode("ascii")[:8].ljust(8, b"\x00")
    p = put_block(BLOCK_START, B_STATUS, bytes(status))

    x, y, z = _lla_to_ecef(lat, lon, alt)
    # local east/north/up velocity -> ECEF
    la, lo = math.radians(lat), math.radians(lon)
    vx = -math.sin(lo) * ve - math.sin(la) * math.cos(lo) * vn + math.cos(la) * math.cos(lo) * vu
    vy = math.cos(lo) * ve - math.sin(la) * math.sin(lo) * vn + math.cos(la) * math.sin(lo) * vu
    vz = math.cos(la) * vn + math.sin(la) * vu
    gps = bytearray(21)
    gps[0:4] = int(round(x * 100)).to_bytes(4, "little", signed=True)
    gps[4:8] = int(round(y * 100)).to_bytes(4, "little", signed=True)
    gps[8:12] = int(round(z * 100)).to_bytes(4, "little", signed=True)
    gps[12:14] = int(round(vx * 100)).to_bytes(2, "little", signed=True)
    gps[14:16] = int(round(vy * 100)).to_bytes(2, "little", signed=True)
    gps[16:18] = int(round(vz * 100)).to_bytes(2, "little", signed=True)
    gps[18] = 9
    put_block(p, B_GPSPOS, bytes(gps))
    return bytes(frame)


def _frame_to_airbits(frame):
    """Frame bytes -> on-air bits: header plain, the rest whitened, every byte LSB-first."""
    bits = []
    for i, by in enumerate(frame):
        v = by if i < 8 else by ^ RS41_MASK[i % 64]
        bits += [(v >> j) & 1 for j in range(8)]
    return bits


def modulate(frames, fs, dev=2400.0, preamble=64, gap=40, rng=None):
    """FSK-modulate one or more RS41 frames to complex IQ at fs (for tests and the Demo source)."""
    rng = rng or np.random.default_rng()
    bits = []
    for fr in (frames if isinstance(frames, (list, tuple)) else [frames]):
        bits += [1, 0] * preamble + _frame_to_airbits(fr) + [0] * gap
    sps = fs / RS41_BAUD
    sym = np.repeat(np.array(bits, np.float64) * 2 - 1, 1)
    n = int(len(bits) * sps)
    t = np.arange(n) / sps
    idx = np.clip(t.astype(int), 0, len(sym) - 1)
    inst = sym[idx] * dev
    ph = 2 * np.pi * np.cumsum(inst) / fs
    return np.exp(1j * ph).astype(np.complex64)
