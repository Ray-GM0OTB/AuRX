"""
mpt1327.py - MPT 1327 trunked radio control channel decoder for AuRX (by GM0OTB).

MPT 1327 is the analogue trunking standard used across UK business radio, utilities, taxis and
transport (and as Regionet, Accessnet, Tait / Motorola trunking abroad). A Trunking System
Controller (TSC) sends a continuous control channel: 1200 bit/s FFSK on FM (1200 Hz tone = 1,
1800 Hz = 0). Calls are set up there and then moved to a traffic channel, where the speech is
plain FM. This module decodes the control channel (and the signalling on traffic channels):

  bits      FFSK tone detector over one bit, at 8 timing phases at once
  framing   SYNC 1100010011010111 (control channel) / SYNT 0011101100101000 (traffic channel);
            on a control channel SYNC is the last 16 bits of the CCSC system codeword, so each
            SYNC is followed by an address codeword, and preceded by the system identity
  codeword  64 bits: 48 information + 15 check (x^15+x^14+x^13+x^11+x^4+x^2+1, last bit inverted)
            + even parity. Up to two weak bits are repaired, picked by their soft decisions.
  messages  ALH (Aloha) family, GTC (go to channel), AHY (ahoy) family, ACK family, MAINT,
            CLEAR, MOVE, BCAST, MARK, HEAD (short data) and the CCSC system codeword

Coding and layouts as in MPT 1327 (Jan 1988, revised 1991/1997), sections 3, 4 and 5.
"""
import collections

import numpy as np

FS = 48_000
BAUD = 1200
SPS = FS // BAUD                     # 40 samples per bit
SYNC = 0xC4D7                        # 1100010011010111
SYNT = 0x3B28                        # 0011101100101000
POLY = 0x6815                        # x^15 + x^14 + x^13 + x^11 + x^4 + x^2 + 1 (x^15 implied)

SPECIAL = {0: "DUMMYI", 8101: "PSTNGI", 8102: "PABXI", 8103: "DNI", 8185: "REGI", 8186: "INCI", 8187: "DIVERTI",
           8188: "SDMI", 8189: "IPFIXI", 8190: "TSCI", 8191: "ALLI"}
ALOHA = ("ALH", "ALHS", "ALHD", "ALHE", "ALHR", "ALHX", "ALHF", "ALH?")
ALOHA_TXT = ("Aloha: any call", "Aloha: speech calls only", "Aloha: data calls only", "Aloha: emergency calls only",
             "Aloha: registration only", "Aloha: no emergency", "Aloha: fallback", "Aloha")
ACKS = ("ACK", "ACKI", "ACKQ", "ACKX", "ACKV", "ACKE", "ACKT", "ACKB")
ACK_TXT = ("acknowledged", "intermediate ack (more to follow)", "call queued", "message rejected", "called unit unavailable",
           "emergency acknowledged", "try on given address", "call-back / negative ack")
AHOYS = {0: ("AHY", "ahoy: availability check"), 2: ("AHYX", "cancel waiting call"), 5: ("AHYP", "presence check"),
         6: ("AHYQ", "status message"), 7: ("AHYC", "short data invitation")}
MAINT_OPER = ("pressel on", "pressel off", "periodic message", "disconnect (end of call)", "customised",
              "reserved", "clear down invalid units", "disable transmission")
BCAST_TXT = {0: "announce control channel", 1: "withdraw control channel", 2: "call maintenance parameters",
             3: "registration parameters", 4: "adjacent site control channel", 5: "vote now advice"}


# ------------------------------------------------------------------ coding
def _crc15(info48):
    """Remainder of info(x) * x^15 divided by the generator (MSB = first information bit)."""
    r = 0
    for k in range(47, -1, -1):
        fb = ((info48 >> k) & 1) ^ ((r >> 14) & 1)
        r = (r << 1) & 0x7FFF
        if fb:
            r ^= POLY
    return r


def make_cw(info48):
    """48 information bits -> 64-bit codeword."""
    cw = (info48 << 16) | ((_crc15(info48) ^ 1) << 1)
    return cw | (bin(cw).count("1") & 1)


def cw_ok(cw):
    info = cw >> 16
    return ((cw >> 1) & 0x7FFF) == (_crc15(info) ^ 1) and bin(cw).count("1") % 2 == 0


def field(cw, a, b):
    """Bits a..b of a 64-bit codeword, numbered 1 (first sent) to 64."""
    return (cw >> (64 - b)) & ((1 << (b - a + 1)) - 1)


def ident_txt(pfix, ident):
    if ident in SPECIAL:
        return SPECIAL[ident]
    return f"{pfix:03d}/{ident:04d}"


def bits_of(v, n):
    return [(v >> (n - 1 - k)) & 1 for k in range(n)]


# ------------------------------------------------------------------ messages
def parse(cw):
    """Decode one address codeword (bit 1 = 1) or a CCSC/DCSC data codeword. Returns a dict."""
    if not field(cw, 1, 1):
        if field(cw, 49, 64) in (SYNC, SYNT):
            return {"type": "CCSC" if field(cw, 49, 64) == SYNC else "DCSC", "sys": field(cw, 2, 16),
                    "text": f"system identity {field(cw, 2, 16)}"}
        return {"type": "DATA", "text": f"data codeword {field(cw, 2, 48):012X}"}
    pfix, id1 = field(cw, 2, 8), field(cw, 9, 21)
    to = ident_txt(pfix, id1)
    if field(cw, 22, 22) == 0:                                          # GTC: go to channel
        d, chan, id2 = field(cw, 23, 23), field(cw, 24, 33), field(cw, 34, 46)
        frm = ident_txt(pfix, id2)
        return {"type": "GTC", "pfix": pfix, "to": to, "from": frm, "id1": id1, "id2": id2, "chan": chan,
                "data": bool(d), "text": f"{'data' if d else 'speech'} call {frm} → {to} on channel {chan}"}
    cat, typ, func = field(cw, 23, 25), field(cw, 26, 27), field(cw, 28, 30)
    m = {"pfix": pfix, "to": to, "id1": id1, "cat": cat}
    if cat == 0 and typ == 0:
        m.update(type=ALOHA[func], chan4=field(cw, 31, 34), wt=field(cw, 35, 37), m=field(cw, 40, 44), n=field(cw, 45, 48))
        m["text"] = f"{ALOHA_TXT[func]} · {m['n']} slot{'s' if m['n'] != 1 else ''}" + (f" · for {to}" if id1 != 8191 else "")
    elif cat == 0 and typ == 1:
        id2 = field(cw, 31, 43)
        m.update(type=ACKS[func], id2=id2, **{"from": ident_txt(pfix, id2)})
        m["text"] = f"{ACK_TXT[func]} · {m['from']} → {to}"
    elif cat == 0 and typ == 2:
        id2 = field(cw, 31, 43)
        name, txt = AHOYS.get(func, (f"AHY{func}", "ahoy"))
        m.update(type=name, id2=id2, **{"from": ident_txt(pfix, id2)})
        if name == "AHYQ":
            m["status"] = field(cw, 44, 48)
            txt += f" {m['status']}"
        m["text"] = f"{txt} · {m['from']} → {to}"
    elif cat == 0 and typ == 3:
        if func == 0:
            m.update(type="MARK", chan4=field(cw, 2, 5), sys=field(cw, 7, 21), text=f"mark · system {field(cw, 7, 21)}")
        elif func == 1:
            oper = field(cw, 41, 43)
            m.update(type="MAINT", chan=field(cw, 31, 40), oper=oper,
                     text=f"{MAINT_OPER[oper]} · {to} · channel {field(cw, 31, 40)}")
        elif func == 2:
            m = {"type": "CLEAR", "chan": field(cw, 2, 11), "cont": field(cw, 12, 21),
                 "text": f"clear down channel {field(cw, 2, 11)}" + (f" → control channel {field(cw, 12, 21)}" if field(cw, 12, 21) else "")}
        elif func == 3:
            m.update(type="MOVE", cont=field(cw, 31, 40), text=f"move {to} to control channel {field(cw, 31, 40)}")
        elif func == 4:
            sd, sys = field(cw, 2, 6), field(cw, 7, 21)
            m = {"type": "BCAST", "sysdef": sd, "sys": sys}
            txt = BCAST_TXT.get(sd, f"broadcast {sd}")
            if sd in (0, 1, 4, 5):
                m["chan"] = field(cw, 31, 40)
                txt += f" {m['chan']}"
                if sd in (4, 5):
                    m["site"] = field(cw, 45, 48)
                    txt += f" (site {m['site']})"
            elif sd == 2:
                m["ival"] = field(cw, 32, 36)
                txt += f": periodic messages every {m['ival']} s" if m["ival"] else ""
            m["text"] = f"{txt} · system {sys}"
        else:
            m.update(type=f"MISC{func}", text="reserved message")
    elif cat == 1:
        if field(cw, 26, 26):
            id2 = field(cw, 36, 48)
            m.update(type="HEAD", len=field(cw, 27, 28) + 1, **{"from": ident_txt(field(cw, 29, 35), id2)})
            m["text"] = f"short data ({m['len']} codeword{'s' if m['len'] > 1 else ''}) {m['from']} → {to}"
        else:
            m.update(type="SAMO", text=f"single address message · {to}")
    elif cat in (2, 5):
        m.update(type="DATA-CALL", text=f"standard data message (cat {cat}) · {to}")
    else:
        m.update(type=f"CAT{cat}", text=f"category {cat} type {typ} function {func} · {to}")
    return m


# ------------------------------------------------------------------ receiver
class MPTDecoder:
    """48 kHz FM discriminator audio -> decoded codewords. feed() returns a list of message dicts, each
    with 'sync' ('SYNC' control channel / 'SYNT' traffic channel), 'fixed' (bits repaired) and 'pos' (sample)."""

    BLOCK = int(0.25 * FS)
    TAIL = (16 + 64 * 5 + 16) * SPS          # kept so a message near the end of a block is completed next time

    def __init__(self):
        self.buf = np.zeros(0, np.float32)
        self.base = 0                          # absolute sample index of buf[0]
        self.pending = 0
        self.done = collections.deque(maxlen=64)
        self.good = 0                          # valid codewords
        self.bad = 0
        n = np.arange(80)                      # 80 samples = 2 cycles of 1200 Hz, 3 of 1800 Hz
        self.lo1 = np.exp(-2j * np.pi * 1200 * n / FS).astype(np.complex64)
        self.lo2 = np.exp(-2j * np.pi * 1800 * n / FS).astype(np.complex64)

    def reset(self):
        self.__init__()

    def feed(self, pcm):
        x = np.asarray(pcm, np.float32)
        self.buf = np.concatenate((self.buf, x))
        self.pending += len(x)
        if self.pending < self.BLOCK:
            return []
        self.pending = 0
        out = self._scan()
        keep = min(len(self.buf), self.TAIL)
        self.base += len(self.buf) - keep
        self.buf = self.buf[len(self.buf) - keep:]
        return out

    def _soft(self):
        """Soft bit value at every sample: |1200 Hz|^2 - |1800 Hz|^2 over the bit that ends there."""
        a = self.buf - np.mean(self.buf)
        ph = (self.base + np.arange(len(a))) % 80
        c1 = np.concatenate(([0], np.cumsum(a * self.lo1[ph])))
        c2 = np.concatenate(([0], np.cumsum(a * self.lo2[ph])))
        e1 = np.abs(c1[SPS:] - c1[:-SPS]) ** 2
        e2 = np.abs(c2[SPS:] - c2[:-SPS]) ** 2
        return (e1 - e2) / (e1 + e2 + 1e-9)             # -1 .. +1, independent of level

    def _scan(self):
        if len(self.buf) < (16 + 64) * SPS:
            return []
        soft = self._soft()
        out = []
        cands = []
        for p in range(0, SPS, SPS // 8):
            sv = soft[p::SPS]                              # bit ending at sample p + SPS + k*SPS
            bits = (sv > 0).astype(np.int8)
            if len(bits) < 80:
                continue
            w = np.lib.stride_tricks.sliding_window_view(bits, 16)
            val = w.dot(1 << np.arange(15, -1, -1))
            for kind, word in (("SYNC", SYNC), ("SYNT", SYNT)):
                for k in np.flatnonzero(val == word):
                    cands.append((p + (k + 16) * SPS, kind, p, k + 16, sv, bits))
        # one sync is seen at several neighbouring timing phases: group them, best eye opening first
        cands.sort(key=lambda c: c[0])
        groups = []
        for c in cands:
            if groups and c[0] - groups[-1][-1][0] <= 2 * SPS:
                groups[-1].append(c)
            else:
                groups.append([c])
        for g in groups:
            g.sort(key=lambda c: -float(np.mean(np.abs(c[4][c[3]:c[3] + 64]))) if c[3] + 64 <= len(c[4]) else 0.0)
            apos = self.base + g[0][0]
            if any(abs(apos - d) < 4 * SPS for d in self.done):
                continue
            if any(c[3] + 64 > len(c[5]) for c in g):
                continue                                   # incomplete: decoded in the next block
            for pos, kind, p, k0, sv, bits in g:           # try the phases in order until one decodes
                cw, fixed = self._codeword(bits[k0:k0 + 64], sv[k0:k0 + 64])
                if cw is not None:
                    break
            if cw is None:
                self.bad += 1
                continue
            self.done.append(apos)
            self.good += 1
            m = parse(cw)
            m.update(sync=kind, fixed=fixed, pos=int(apos))
            # on a control channel the 48 bits before SYNC are the CCSC: system identity
            if kind == "SYNC" and k0 >= 64:
                cc, _ = self._codeword(bits[k0 - 64:k0], sv[k0 - 64:k0])
                if cc is None and fixed == 0:      # completion sequence not as expected: the preamble field
                    raw = int("".join(map(str, bits[k0 - 64:k0])), 2)
                    cc = raw if field(raw, 33, 48) == 0xAAAA else None
                if cc is not None and not field(cc, 1, 1):
                    m["sys"] = m.get("sys", field(cc, 2, 16))
            # data codewords that belong to this message (HEAD short data, AHY with a second address)
            ndata = m.get("len", 0) if m["type"] == "HEAD" else 0
            extra = []
            for j in range(ndata):
                s = k0 + 64 * (j + 1)
                if s + 64 > len(bits):
                    break
                dc, _ = self._codeword(bits[s:s + 64], sv[s:s + 64])
                if dc is None:
                    break
                extra.append(field(dc, 3, 48))
            if extra:
                m["payload"] = "".join(f"{v:012X}" for v in extra)
                m["text"] += " · " + m["payload"]
            out.append(m)
        return out

    @staticmethod
    def _codeword(bits, sv):
        """64 hard bits (+ soft values) -> codeword, repairing up to 2 of the 8 least reliable bits."""
        v = int("".join(map(str, bits)), 2)
        if cw_ok(v):
            return v, 0
        weak = np.argsort(np.abs(sv))[:8]
        masks = [1 << (63 - int(i)) for i in weak]
        for a in range(len(masks)):
            if cw_ok(v ^ masks[a]):
                return v ^ masks[a], 1
        for a in range(len(masks)):
            for b in range(a + 1, len(masks)):
                if cw_ok(v ^ masks[a] ^ masks[b]):
                    return v ^ masks[a] ^ masks[b], 2
        return None, 0


# ------------------------------------------------------------------ transmitter side (tests, Demo source)
def aloha(sys, pfix=0, ident=8191, func=0, chan4=0, n=1):
    info = (1 << 47) | (pfix << 40) | (ident << 27) | (1 << 26) | (0 << 23) | (0 << 21) | (func << 18)
    info |= (chan4 << 14) | (0 << 11) | (n & 0xF)
    return make_cw(info)


def gtc(pfix, called, calling, chan, data=False):
    info = (1 << 47) | (pfix << 40) | (called << 27) | (0 << 26) | (int(data) << 25) | (chan << 15) | (calling << 2)
    return make_cw(info)


def maint(pfix, ident, chan, oper):
    info = (1 << 47) | (pfix << 40) | (ident << 27) | (1 << 26) | (0 << 23) | (3 << 21) | (1 << 18) | (chan << 8) | (oper << 5)
    return make_cw(info)


def clear(chan, cont=0):
    info = (1 << 47) | (chan << 37) | (cont << 27) | (1 << 26) | (0 << 23) | (3 << 21) | (2 << 18) | 0b101010101010
    return make_cw(info)


_CCSC = {}


def ccsc(sys):
    """Control channel system codeword: bit 1 = 0, SYS (2-16), completion sequence (17-32), preamble
    1010... (33-48); the completion sequence is chosen so that the check bits come out as SYNC."""
    if sys not in _CCSC:
        for ccs in range(1 << 16):
            cw = (sys << 48) | (ccs << 32) | (0xAAAA << 16) | SYNC
            if cw_ok(cw):
                _CCSC[sys] = cw
                break
        else:
            _CCSC[sys] = (sys << 48) | (0xAAAA << 16) | SYNC
    return _CCSC[sys]


def stream(codewords, chan_type="SYNC", sys=1234):
    """Codewords -> bit list as sent on air: preamble, then [CCSC/SYNT, codeword] pairs."""
    out = [1, 0] * 8
    for cw in codewords:
        if chan_type == "SYNC":
            out += bits_of(ccsc(sys), 64)
        else:
            out += bits_of(SYNT, 16)
        out += bits_of(cw, 64)
    return out


def ffsk(bits, fs=FS, dev=1500.0):
    """Bits -> FM deviation (Hz) of the FFSK audio at fs: phase-continuous 1200 / 1800 Hz tones."""
    spb = fs / BAUD
    n = int(len(bits) * spb)
    idx = np.minimum((np.arange(n) / spb).astype(int), len(bits) - 1)
    tone = np.where(np.asarray(bits)[idx] == 1, 1200.0, 1800.0)
    return dev * np.sin(2 * np.pi * np.cumsum(tone) / fs)
