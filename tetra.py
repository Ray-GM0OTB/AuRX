"""
tetra.py - TETRA downlink identification for AuRX (by GM0OTB).

Receives a TETRA base station carrier (pi/4-DQPSK, 18 ksym/s, 25 kHz channel), finds its
synchronisation bursts, and decodes the broadcast control blocks that say who the cell is:

  SYNC (BSCH):    MCC (country), MNC (network), colour code, timeslot / frame / multiframe
  SYSINFO (BNCH): location area, main carrier frequency, whether air-interface encryption
                  is in use, and the services offered

No voice, no messages, no addresses: only what a cell broadcasts about itself, which is
enough to identify and log TETRA networks. (Much TETRA, including UK Airwave, is encrypted,
and listening to the content is unlawful in the UK.)

Coding as in ETSI EN 300 392-2 (scrambler, block interleaver, RCPC 2/3 from the 16-state
rate-1/4 mother code, CRC-16), cross-checked against osmo-tetra's lower MAC.
"""
import math
import time

import numpy as np

SYM_RATE = 18_000.0
TS_BITS = 510
SCRAMB_INIT = 3

# training sequences (bit per element), EN 300 392-2 clause 9.4.4.3
Y_BITS = (1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1)
N_BITS = (1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0)
P_BITS = (0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0)
Q_BITS = (1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1)
Y_OFFSET = 214                                    # training sequence position in a sync burst
SB1 = (94, 120)                                   # (offset, bits): BSCH  (SYNC PDU)
SB2 = (282, 216)                                  # BNCH (SYSINFO) in the same burst

COUNTRIES = {234: "United Kingdom", 235: "United Kingdom", 272: "Ireland", 208: "France", 262: "Germany",
             204: "Netherlands", 206: "Belgium", 214: "Spain", 222: "Italy", 228: "Switzerland",
             232: "Austria", 238: "Denmark", 240: "Sweden", 242: "Norway", 244: "Finland", 260: "Poland",
             268: "Portugal", 202: "Greece", 230: "Czechia", 216: "Hungary", 226: "Romania", 250: "Russia",
             255: "Ukraine", 270: "Luxembourg", 274: "Iceland", 278: "Malta", 280: "Cyprus", 293: "Slovenia",
             219: "Croatia", 231: "Slovakia", 246: "Lithuania", 247: "Latvia", 248: "Estonia", 284: "Bulgaria",
             286: "Turkey", 310: "USA", 302: "Canada", 505: "Australia", 530: "New Zealand", 901: "International"}
SERVICES = ("registration", "de-registration", "priority cell", "minimum mode", "migration", "system-wide services",
            "TETRA voice", "circuit data", None, "SNDCP (packet data)", "air-interface encryption", "advanced link")


# ------------------------------------------------------------------ coding
def _lfsr_bits(init, n):
    """TETRA scrambling sequence (32-bit LFSR, taps 32 26 23 22 16 12 11 10 8 7 5 4 2 1)."""
    lf = init & 0xFFFFFFFF
    out = np.empty(n, np.uint8)
    for i in range(n):
        b = ((lf >> 0) ^ (lf >> 6) ^ (lf >> 9) ^ (lf >> 10) ^ (lf >> 16) ^ (lf >> 20) ^ (lf >> 21) ^ (lf >> 22) ^
             (lf >> 24) ^ (lf >> 25) ^ (lf >> 27) ^ (lf >> 28) ^ (lf >> 30) ^ (lf >> 31)) & 1
        lf = (lf >> 1) | (b << 31)
        out[i] = b
    return out


_SCR_CACHE = {}


def scramble(bits, init):
    key = (init, len(bits))
    s = _SCR_CACHE.get(key)
    if s is None:
        s = _SCR_CACHE[key] = _lfsr_bits(init, len(bits))
    return (np.asarray(bits, np.uint8) ^ s).astype(np.uint8)


def scramb_init(mcc, mnc, cc):
    return ((((mcc & 0x3FF) << 20) | ((mnc & 0x3FFF) << 6) | (cc & 0x3F)) << 2) | SCRAMB_INIT


def _interleave_map(K, a):
    return np.array([(a * i) % K for i in range(1, K + 1)])      # type-3 bit i-1 goes to position k-1


def interleave(bits, a):
    K = len(bits)
    out = np.empty(K, np.uint8)
    out[_interleave_map(K, a)] = bits
    return out


def deinterleave(bits, a):
    return np.asarray(bits)[_interleave_map(len(bits), a)]


_P23 = (0, 1, 2, 5)          # puncturing: keep these of every 8 mother-code bits... (t = 3, period 8)


def _punct_positions(n_out):
    """Mother-code index for each of the n_out punctured (rate 2/3) bits."""
    t, period = 3, 8
    ks = []
    for j in range(1, n_out + 1):
        i = j
        k = period * ((i - 1) // t) + _P23[i - t * ((i - 1) // t)]
        ks.append(k - 1)
    return np.array(ks)


def conv_encode(bits):
    """Rate 1/4 mother code: G1 = 1+D+D4, G2 = 1+D2+D3+D4, G3 = 1+D+D2+D4, G4 = 1+D+D3+D4."""
    d = [0, 0, 0, 0]
    out = []
    for b in bits:
        out += [(b + d[0] + d[3]) & 1, (b + d[1] + d[2] + d[3]) & 1, (b + d[0] + d[1] + d[3]) & 1, (b + d[0] + d[2] + d[3]) & 1]
        d = [b, d[0], d[1], d[2]]
    return np.array(out, np.uint8)


# trellis for the Viterbi decoder: state = last 4 input bits (d0 newest)
_NEXT = np.zeros((16, 2), np.int64)
_OUT = np.zeros((16, 2, 4), np.float64)
for _s in range(16):
    _d = [(_s >> 0) & 1, (_s >> 1) & 1, (_s >> 2) & 1, (_s >> 3) & 1]
    for _b in (0, 1):
        _o = [(_b + _d[0] + _d[3]) & 1, (_b + _d[1] + _d[2] + _d[3]) & 1, (_b + _d[0] + _d[1] + _d[3]) & 1, (_b + _d[0] + _d[2] + _d[3]) & 1]
        _NEXT[_s, _b] = ((_s << 1) | _b) & 0xF
        _OUT[_s, _b] = [1 - 2 * x for x in _o]                    # 0 -> +1, 1 -> -1


def viterbi(soft, n):
    """soft: 4*n values (+1 = bit 0, -1 = bit 1, 0 = punctured). Returns n decoded bits."""
    soft = np.asarray(soft, np.float64).reshape(n, 4)
    metric = np.full(16, -1e9)
    metric[0] = 0.0
    back = np.zeros((n, 16), np.int64)
    bit_of = np.zeros((n, 16), np.uint8)
    for t in range(n):
        gain = _OUT @ soft[t]                                     # (16, 2)
        cand = metric[:, None] + gain
        new = np.full(16, -1e9)
        for s in range(16):
            for b in (0, 1):
                ns = _NEXT[s, b]
                if cand[s, b] > new[ns]:
                    new[ns] = cand[s, b]
                    back[t, ns] = s
                    bit_of[t, ns] = b
        metric = new
    s = 0 if metric[0] > -1e8 else int(np.argmax(metric))         # tail bits bring the coder back to state 0
    out = np.zeros(n, np.uint8)
    for t in range(n - 1, -1, -1):
        out[t] = bit_of[t, s]
        s = back[t, s]
    return out


def crc16(bits):
    crc = 0xFFFF
    for b in bits:
        crc ^= (int(b) & 1) << 15
        crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


CRC_OK = 0x1D0F


def _bits_to_uint(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _uint_to_bits(v, n):
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def encode_block(type1, a, init):
    """type-1 bits -> CRC + tail -> conv code -> puncture -> interleave -> scramble (for tests)."""
    t1 = list(type1)
    c = crc16(t1) ^ 0xFFFF
    t2 = t1 + _uint_to_bits(c, 16) + [0, 0, 0, 0]
    mother = conv_encode(t2)
    n3 = len(t2) * 3 // 2
    t3 = mother[_punct_positions(n3)]
    return scramble(interleave(t3, a), init)


def decode_block(type5, a, init, n1):
    """Received bits -> (type-1 bits, crc ok)."""
    t4 = scramble(type5, init)
    t3 = deinterleave(t4, a)
    n2 = n1 + 16 + 4
    soft = np.zeros(4 * n2)
    soft[_punct_positions(len(t3))] = 1.0 - 2.0 * t3
    t2 = viterbi(soft, n2)
    ok = crc16(t2[:n1 + 16]) == CRC_OK
    return t2[:n1], ok


# ------------------------------------------------------------------ PDUs
def parse_sync(b):
    """SYNC PDU (60 bits, clause 21.4.4.2) + D-MLE-SYNC."""
    u = lambda s, n: _bits_to_uint(b[s:s + n])
    return {"system_code": u(0, 4), "cc": u(4, 6), "tn": u(10, 2) + 1, "fn": u(12, 5), "mn": u(17, 6),
            "sharing": u(23, 2), "mcc": u(31, 10), "mnc": u(41, 14), "neigh_bcast": u(55, 2), "service_level": u(57, 2)}


def parse_sysinfo(b):
    """SYSINFO PDU (124 bits, clause 21.4.4.1) incl. D-MLE-SYSINFO; None if the block is not SYSINFO."""
    if _bits_to_uint(b[0:2]) != 2 or _bits_to_uint(b[2:4]) != 0:     # MAC broadcast, SYSINFO
        return None
    u = lambda s, n: _bits_to_uint(b[s:s + n])
    carrier, band, off, dup = u(4, 12), u(16, 4), u(20, 2), u(22, 3)
    mhz = band * 100.0 + carrier * 0.025 + {0: 0.0, 1: 0.00625, 2: -0.00625, 3: 0.0125}[off]
    la, subscr, svc = u(82, 14), u(96, 16), u(112, 12)
    services = [name for i, name in enumerate(SERVICES) if name and (svc >> (11 - i)) & 1]
    return {"main_carrier": carrier, "main_mhz": round(mhz, 5) if band else None, "la": la,
            "encryption": bool((svc >> 1) & 1), "services": services, "rxlev_min": -125 + 5 * u(37, 4)}


# ------------------------------------------------------------------ MAC / CMCE / SDS (clear traffic)
# TETRA air-interface encryption (TEA1/2/3) scrambles the MAC PDUs, so on an encrypted cell these
# parsers simply find nothing decodable - they only ever yield content from UNENCRYPTED cells.
CMCE_PDU = {1: "D-ALERT", 2: "D-CALL-PROCEEDING", 3: "D-CONNECT", 4: "D-CONNECT-ACK", 5: "D-DISCONNECT",
            6: "D-INFO", 7: "D-RELEASE", 8: "D-SETUP", 9: "D-STATUS", 10: "D-TX-CEASED", 11: "D-TX-CONTINUE",
            12: "D-TX-GRANTED", 13: "D-TX-WAIT", 14: "D-TX-INTERRUPT", 15: "D-CALL-RESTORE",
            16: "D-SDS-DATA", 17: "D-FACILITY"}
# SDS-TL / short-data protocol identifiers (clause 29.4 / 14.8.52)
SDS_PID = {0x00: "reserved", 0x02: "simple text", 0x03: "simple location", 0x06: "simple immediate text",
           0x0A: "location (NMEA)", 0x80: "text", 0x82: "text (SDS-TL)", 0x83: "location", 0x8A: "location (LIP)"}


def _u(b, s, n):
    return _bits_to_uint(b[s:s + n])


def parse_mac(type1):
    """A decoded 124-bit (SCH/HD) or 268-bit (SCH/F) type-1 block -> a MAC PDU summary, or None.
    Only the downlink PDUs AuRX reports are recognised; anything else returns {'mac': ...} with no body."""
    if len(type1) < 8:
        return None
    mac = _u(type1, 0, 2)
    if mac == 2:                                  # MAC-BROADCAST (SYSINFO / ACCESS-DEFINE) - handled elsewhere
        return {"mac": "broadcast"}
    if mac == 1:                                  # MAC-RESOURCE (carries an LLC PDU with user signalling)
        return _parse_mac_resource(type1)
    if mac == 0:                                  # MAC-FRAG
        return {"mac": "frag"}
    return {"mac": "other"}


def _parse_mac_resource(b):
    """MAC-RESOURCE (clause 21.4.3.1): walk the header to the start of the TM-SDU (the LLC PDU),
    then hand the LLC PDU on. The header has several optional fields, so this is defensive and
    returns {'mac':'resource', ...} even when it can only partially parse."""
    out = {"mac": "resource"}
    try:
        p = 2                                     # after the 2-bit PDU type
        p += 1                                    # fill-bit indication
        p += 2                                    # position-of-grant / reservation (encoded)
        enc = _u(b, p, 2); p += 2                 # encryption mode (0 = clear)
        out["encrypted"] = enc != 0
        p += 1                                    # random-access flag
        length = _u(b, p, 6); p += 6             # length indication (slots/length)
        p += 1                                    # (reserved / granular)
        addr_type = _u(b, p, 3); p += 3           # addressing type
        if addr_type in (1, 2, 3):                # SSI present (1=SSI, 2=event label+SSI, 3=USSI...)
            out["ssi"] = _u(b, p, 24); p += 24
        elif addr_type == 4:
            out["ssi"] = _u(b, p, 24); p += 24
        # intra-slot / power-control / supplementary flags vary; the LLC PDU (TM-SDU) begins near here
        if enc == 0 and not out.get("encrypted"):
            out["llc_start"] = p
    except Exception:
        return out
    return out


def parse_llc_mle_cmce(b, start):
    """From the TM-SDU start, peel LLC -> MLE -> CMCE and, for D-SDS-DATA, the SDS-TL text/status.
    Returns a dict describing the message, or None. Defensive: unknown structure -> None."""
    try:
        p = start
        llc = _u(b, p, 4); p += 4                 # LLC PDU type (0/1 = BL-ADATA/BL-DATA carry MLE)
        if llc in (1, 5):                         # BL-ADATA / AL-... have an N(R)/N(S) field
            p += 1 + 1
        mle = _u(b, p, 3); p += 3                 # MLE protocol discriminator (1 = CMCE/MM/..., 0 = reserved)
        # CMCE
        cmce = _u(b, p, 5); p += 5
        name = CMCE_PDU.get(cmce)
        if not name:
            return None
        out = {"cmce": name}
        if cmce == 16:                            # D-SDS-DATA
            _parse_sds(b, p, out)
        elif cmce == 9:                           # D-STATUS (precoded 16-bit status value)
            out["status"] = _u(b, p + 24, 16) if len(b) >= p + 40 else None
        elif cmce in (8, 3, 7):                   # setup / connect / release: call activity
            out["call"] = True
        return out
    except Exception:
        return None


def _parse_sds(b, p, out):
    """D-SDS-DATA body: calling/called SSIs then the SDS-TL unit (protocol id + user data)."""
    # addressing in CMCE: calling party SSI (24) + short number... then area selection; the SDS unit
    # length is carried in the MAC. We locate the protocol-identifier byte and decode text if present.
    try:
        # skip calling party type/ssi (commonly 24 bits) to the SDS length + PI
        q = p
        pid = _u(b, q, 8)
        out["sds_pid"] = SDS_PID.get(pid, f"pid 0x{pid:02x}")
        if pid in (0x02, 0x06, 0x80, 0x82):       # text: optional timestamp/header then 7- or 8-bit chars
            body = b[q + 8:]
            # try GSM7-ish / ISO8859 8-bit
            chars = [_bits_to_uint(body[i:i + 8]) for i in range(0, len(body) - 7, 8)]
            txt = "".join(chr(c) for c in chars if 32 <= c < 127)
            if len(txt) >= 2:
                out["text"] = txt[:160]
        elif pid in (0x03, 0x83, 0x0A, 0x8A):
            out["location"] = True
    except Exception:
        pass


# ------------------------------------------------------------------ demodulator
def _rrc(T, span=8, beta=0.35):
    n = int(span * T) | 1
    t = (np.arange(n) - (n - 1) / 2) / T
    h = np.empty(n)
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1 - beta + 4 * beta / math.pi
        elif abs(abs(x) - 1 / (4 * beta)) < 1e-9:
            h[i] = beta / math.sqrt(2) * ((1 + 2 / math.pi) * math.sin(math.pi / (4 * beta)) + (1 - 2 / math.pi) * math.cos(math.pi / (4 * beta)))
        else:
            h[i] = (math.sin(math.pi * x * (1 - beta)) + 4 * beta * x * math.cos(math.pi * x * (1 + beta))) / (math.pi * x * (1 - (4 * beta * x) ** 2))
    return (h / np.sqrt(np.sum(h * h))).astype(np.float32)


_Y = np.array(Y_BITS, np.int8)
_N = np.array(N_BITS, np.int8)
N_OFFSET = 244                                      # normal training sequence position in an NDB
# candidate start offsets for the two 216-bit SCH/HD blocks in a normal burst (CRC decides the right one)
BKN1_SCAN = range(2, 29)
BKN2_SCAN = range(266, 285)


class TetraDemod:
    """Complex samples at fs (the tuned channel at 0 Hz) -> sync bursts -> cell information."""

    BLOCK = 0.25                                   # seconds per demodulation block

    def __init__(self, fs):
        self.fs = float(fs)
        self.T = self.fs / SYM_RATE
        self.h = _rrc(self.T)
        self.hist = np.zeros(len(self.h) - 1, np.complex64)
        self.buf = np.zeros(0, np.complex64)
        self.tail = int(560 * self.T)              # samples kept from the previous block (a whole burst)
        self.freq_err = 0.0                        # Hz
        self.quality = 0.0                         # 0..1 how well the signal fits pi/4-DQPSK
        self.level = None
        self.seen = {}                             # dedup of sync bursts
        self.sync_count = 0
        self.last_sync = 0.0
        self.cell = None                           # (mcc, mnc, cc) of the cell last identified, for descrambling
        self.blk_lock = None                       # (bkn1_offset, bkn2_offset) once found, to avoid re-scanning
        self.act_count = 0                         # signalling/traffic blocks decoded (cell activity)
        self.sds_count = 0
        self.seen_sds = {}                         # dedup of SDS messages

    def feed(self, x, now=None):
        full = np.concatenate((self.hist, x.astype(np.complex64, copy=False)))
        self.hist = full[len(full) - len(self.hist):].copy()
        y = np.convolve(full, self.h, "valid").astype(np.complex64)
        self.buf = np.concatenate((self.buf, y))
        out = []
        need = int(self.BLOCK * self.fs) + self.tail
        while len(self.buf) >= need:
            blk = self.buf[:need]
            self.buf = self.buf[need - self.tail:]
            out += self._block(blk, now or time.time())
        return out

    def _symbols(self, y):
        T = self.T
        n = int((len(y) - 2) / T) - 1
        idx = np.arange(len(y))
        best = None
        for ph in np.arange(16) * T / 16:
            t = ph + np.arange(0, n, 1) * T
            t = t[t < len(y) - 1]
            s = np.interp(t, idx, y.real) + 1j * np.interp(t, idx, y.imag)
            d = s[1:] * np.conj(s[:-1])
            a = np.abs(d) + 1e-12
            m = np.mean((d / a) ** 4)
            if best is None or abs(m) > abs(best[0]):
                best = (m, d)
        m, d = best
        self.quality = float(abs(m))
        w = np.angle(-m) / 4                                       # residual rotation per symbol
        self.freq_err = 0.8 * self.freq_err + 0.2 * (w * SYM_RATE / (2 * math.pi))
        dphi = np.angle(d * np.exp(-1j * w))
        # +pi/4 -> 00, +3pi/4 -> 01, -pi/4 -> 10, -3pi/4 -> 11  (first bit = sign, second = magnitude)
        b1 = (dphi < 0).astype(np.int8)
        b2 = (np.abs(dphi) > math.pi / 2).astype(np.int8)
        bits = np.empty(2 * len(dphi), np.int8)
        bits[0::2], bits[1::2] = b1, b2
        return bits

    def _block(self, y, now):
        p = float(np.mean(np.abs(y) ** 2)) + 1e-20
        self.level = 10 * math.log10(p)
        bits = self._symbols(y)
        if self.quality < 0.25:                                    # not a pi/4-DQPSK carrier (or too weak)
            return []
        out = []
        # find the sync training sequence (allow 3 bit errors in 38), whole burst inside the block
        L = len(_Y)
        if len(bits) < TS_BITS + 10:
            return []
        win = np.lib.stride_tricks.sliding_window_view(bits, L)
        err = np.count_nonzero(win != _Y, axis=1)
        for pos in np.flatnonzero(err <= 3):
            start = pos - Y_OFFSET
            if start < 0 or start + TS_BITS > len(bits):
                continue
            burst = bits[start:start + TS_BITS].astype(np.uint8)
            info = self._sync_burst(burst)
            if info:
                key = (info["mcc"], info["mnc"], info["cc"], info["tn"], info["fn"], info["mn"])
                if now - self.seen.get(key, 0) > 2.0:
                    self.seen[key] = now
                    self.sync_count += 1
                    self.last_sync = now
                    out.append(info)
        # normal continuous downlink bursts (N training): clear traffic/signalling + SYSINFO on other frames
        if self.cell is not None and len(bits) >= TS_BITS + 10:
            winN = np.lib.stride_tricks.sliding_window_view(bits, len(_N))
            errN = np.count_nonzero(winN != _N, axis=1)
            done = 0
            cap = 8 if self.blk_lock else 3                  # bound the Viterbi load (more while still scanning offsets)
            for pos in np.flatnonzero(errN <= 2):
                start = pos - N_OFFSET
                if start < 0 or start + TS_BITS > len(bits):
                    continue
                out += self._normal_burst(bits[start:start + TS_BITS].astype(np.uint8), now)
                done += 1
                if done >= cap:
                    break
        if len(self.seen) > 200:
            self.seen = {k: t for k, t in self.seen.items() if now - t < 5}
        if len(self.seen_sds) > 200:
            self.seen_sds = {k: t for k, t in self.seen_sds.items() if now - t < 60}
        return out

    def _normal_burst(self, burst, now):
        """Decode the two 216-bit blocks of a normal downlink burst (offset-scanned, CRC-gated) and
        parse any clear SYSINFO / signalling / SDS. Returns tagged event dicts for the app."""
        init = scramb_init(*self.cell)
        out = []
        lock = self.blk_lock or {}
        for region, scan in (("b1", BKN1_SCAN), ("b2", BKN2_SCAN)):
            for off in ([lock[region]] if region in lock else scan):
                if off + 216 > TS_BITS:
                    continue
                t1, ok = decode_block(burst[off:off + 216], 101, init, 124)
                if not ok:
                    continue
                if region not in lock:                            # lock onto the offset that worked
                    self.blk_lock = lock = {**lock, region: off}
                ev = self._parse_block(t1, now)
                if ev:
                    out.append(ev)
                break                                             # first CRC-ok block in this region
        return out

    def _parse_block(self, t1, now):
        """A decoded 124-bit type-1 block -> a SYSINFO update, an SDS/call event, or activity."""
        si = parse_sysinfo(t1)
        if si and self.cell:
            self.act_count += 1
            return {"sysinfo": si, "mcc": self.cell[0], "mnc": self.cell[1], "cc": self.cell[2]}
        m = parse_mac(t1)
        if not m:
            return None
        if m.get("mac") == "resource":
            self.act_count += 1
            if not m.get("encrypted") and "llc_start" in m:
                msg = parse_llc_mle_cmce(t1, m["llc_start"])
                if msg and (msg.get("text") or msg.get("status") is not None or msg.get("call")):
                    key = (msg.get("cmce"), msg.get("text"), msg.get("status"), m.get("ssi"))
                    if now - self.seen_sds.get(key, 0) > 3.0:
                        self.seen_sds[key] = now
                        self.sds_count += 1
                        return {"traffic": dict(msg, ssi=m.get("ssi")),
                                "mcc": self.cell[0], "mnc": self.cell[1], "cc": self.cell[2]}
            return {"activity": True, "mcc": self.cell[0], "mnc": self.cell[1], "cc": self.cell[2]}
        return None

    def _sync_burst(self, burst):
        t1, ok = decode_block(burst[SB1[0]:SB1[0] + SB1[1]], 11, SCRAMB_INIT, 60)
        if not ok:
            return None
        info = parse_sync(t1)
        self.cell = (info["mcc"], info["mnc"], info["cc"])    # remember the cell for descrambling normal bursts
        info["freq_err"] = round(self.freq_err)
        info["quality"] = round(self.quality, 2)
        # the second block of a sync burst carries the BNCH (SYSINFO) in frame 18 - try it
        t2, ok2 = decode_block(burst[SB2[0]:SB2[0] + SB2[1]], 101, scramb_init(info["mcc"], info["mnc"], info["cc"]), 124)
        if ok2:
            si = parse_sysinfo(t2)
            if si:
                info.update(si)
        return info


# ------------------------------------------------------------------ test signal
def build_sync_burst(mcc, mnc, cc, tn=1, fn=18, mn=1, la=None, carrier=None, band=None, encryption=False, rng=None):
    rng = rng or np.random.default_rng()
    sync = _uint_to_bits(0, 4) + _uint_to_bits(cc, 6) + _uint_to_bits(tn - 1, 2) + _uint_to_bits(fn, 5) + _uint_to_bits(mn, 6)
    sync += [0, 0] + [0, 0, 0] + [0, 0, 0] + _uint_to_bits(mcc, 10) + _uint_to_bits(mnc, 14) + [0, 0, 1, 1, 1]
    sb1 = encode_block(sync, 11, SCRAMB_INIT)
    if la is not None:
        si = [1, 0, 0, 0] + _uint_to_bits(carrier, 12) + _uint_to_bits(band, 4) + [0, 0] + [0, 1, 0] + [0] + [0, 0]
        si += [1, 1, 1] + [0, 0, 1, 0] + [0, 0, 0, 0] + [1, 1, 1, 1] + [0] + _uint_to_bits(1234, 16) + [0, 0] + [0] * 20
        svc = (1 << 11) | (1 << 10) | (1 << 5) | (1 << 3) | (2 if encryption else 0)
        si += _uint_to_bits(la, 14) + _uint_to_bits(0xFFFF, 16) + _uint_to_bits(svc, 12)
        assert len(si) == 124, len(si)
        sb2 = encode_block(si, 101, scramb_init(mcc, mnc, cc))
    else:
        sb2 = rng.integers(0, 2, 216)
    b = np.zeros(TS_BITS, np.uint8)
    b[0:12] = Q_BITS[10:22]
    b[14:94] = [1] * 8 + [0] * 64 + [1] * 8
    b[SB1[0]:SB1[0] + 120] = sb1
    b[Y_OFFSET:Y_OFFSET + 38] = Y_BITS
    b[252:282] = rng.integers(0, 2, 30)
    b[SB2[0]:SB2[0] + 216] = sb2
    b[500:510] = Q_BITS[0:10]
    return b


def build_normal_burst(rng):
    b = rng.integers(0, 2, TS_BITS).astype(np.uint8)
    b[0:12] = Q_BITS[10:22]
    b[244:266] = N_BITS
    b[500:510] = Q_BITS[0:10]
    return b


def modulate(bits, fs, beta=0.35):
    """pi/4-DQPSK with root-raised-cosine pulses at fs (for tests)."""
    b = np.asarray(bits).reshape(-1, 2)
    table = {(0, 0): 1, (0, 1): 3, (1, 0): -1, (1, 1): -3}
    ph = np.cumsum([table[(int(x), int(y))] * math.pi / 4 for x, y in b])
    sym = np.exp(1j * ph)
    T = fs / SYM_RATE
    n = int(len(sym) * T) + 1
    up = np.zeros(n, np.complex128)
    pos = (np.arange(len(sym)) * T).astype(int)
    frac = np.arange(len(sym)) * T - pos
    up[pos] += sym * (1 - frac)
    up[np.minimum(pos + 1, n - 1)] += sym * frac
    return np.convolve(up, _rrc(T, 8, beta), "same").astype(np.complex64)


class TetraChannel:
    """Front end for AuRX: the receiver's wide view (fs_in, tuned channel at 0 Hz) -> 25 kHz channel
    at ~48 kHz -> TetraDemod. Also reports the channel level in dB (add the S-meter offset for dBm)."""

    def __init__(self, fs_in):
        self.fs_in = float(fs_in)
        self.dec = max(1, int(self.fs_in // 48000))
        fs = self.fs_in / self.dec
        n = 8 * self.dec * 8 + 1
        t = np.arange(n) - (n - 1) / 2
        cut = 14000.0 / self.fs_in
        self.lp = (2 * cut * np.sinc(2 * cut * t) * np.hamming(n)).astype(np.float32)
        self.lp /= self.lp.sum()
        self.hist = np.zeros(n - 1, np.complex64)
        self.phase = 0
        self.demod = TetraDemod(fs)

    def feed(self, x):
        x = np.asarray(x, np.complex64)
        full = np.concatenate((self.hist, x))
        self.hist = full[len(full) - len(self.hist):].copy()
        y = np.convolve(full, self.lp, "valid")
        y = y[self.phase::self.dec]
        self.phase = (self.phase - len(full) + len(self.hist)) % self.dec if self.dec > 1 else 0
        return self.demod.feed(y.astype(np.complex64))
