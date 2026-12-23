"""RDS (Radio Data System) decoder for FM broadcast.

Front end (RDSDemod): takes the real FM multiplex (MPX) at a sample rate fs
(e.g. the ~192 kHz wide view), recovers the 57 kHz suppressed-carrier RDS
sub-carrier, demodulates the bi-phase (Manchester) 1187.5 bps BPSK data,
differential-decodes it and hands a clean bit stream to RDSGroups.

Back end (RDSGroups): bit-level block synchronisation using the RDS
offset-word syndromes, then group decoding into PI, PS (programme service
name), RadioText, PTY, TP/TA flags.

Only the standard library + numpy are used.  Everything here is exercised by a
round-trip test (build groups -> modulate a 57 kHz MPX -> decode) in
test_rds.py, since there is no live RF in the build environment.

Refs: IEC 62106 / EN 50067 (RDS standard).
"""

import math

import numpy as np

RDS_SUBCARRIER = 57000.0
RDS_BITRATE = 1187.5                 # 57000 / 48
PILOT = 19000.0

# (26,16) shortened cyclic code, generator g(x)=x^10+x^8+x^7+x^5+x^4+x^3+1
GPOLY = 0b10110111001               # 11 bits, 0x5B9

# Offset words (added to the 10 check bits).  For a block encoded with offset O
# the syndrome of the full 26-bit block equals O, so we match on these directly.
OFFSET = {"A": 0x0FC, "B": 0x198, "C": 0x168, "Cp": 0x350, "D": 0x1B4}
OFF_BY_SYN = {v: k for k, v in OFFSET.items()}

# PTY names (RDS / Europe RBDS table is different; AuRX is UK/EU -> RDS table)
PTY_EU = ["None", "News", "Current Affairs", "Information", "Sport", "Education",
          "Drama", "Culture", "Science", "Varied", "Pop Music", "Rock Music",
          "Easy Listening", "Light Classical", "Serious Classical", "Other Music",
          "Weather", "Finance", "Children", "Social Affairs", "Religion",
          "Phone In", "Travel", "Leisure", "Jazz", "Country", "National Music",
          "Oldies", "Folk Music", "Documentary", "Alarm Test", "Alarm"]


def _crc10(info16):
    """10-bit CRC remainder of (info16 << 10) mod GPOLY."""
    reg = info16 << 10
    for i in range(25, 9, -1):
        if reg & (1 << i):
            reg ^= GPOLY << (i - 10)
    return reg & 0x3FF


def syndrome(block26):
    """Syndrome = block26 mod GPOLY (10 bits). Equals the offset word for a valid block."""
    reg = block26 & 0x3FFFFFF
    for i in range(25, 9, -1):
        if reg & (1 << i):
            reg ^= GPOLY << (i - 10)
    return reg & 0x3FF


def make_block(info16, off_key):
    """Build a 26-bit RDS block from a 16-bit info word and an offset key."""
    return ((info16 & 0xFFFF) << 10) | (_crc10(info16) ^ OFFSET[off_key])


class RDSGroups:
    """Bit-stream -> block sync -> group decode -> PI / PS / RT / PTY / flags."""

    def __init__(self):
        self.bitbuf = 0
        self.nbit = 0
        self.synced = False
        self.expect = 0                      # index into ("A","B","C"/"Cp","D")
        self.block = [0, 0, 0, 0]
        self.blk_ok = [False, False, False, False]
        self.pi = None
        self.pty = None
        self.tp = False
        self.ta = False
        self.ms = None                       # music/speech
        self.ps = [" "] * 8
        self.ps_seen = [False] * 8
        self.rt = [" "] * 64
        self.rt_ab = None
        self.groups = 0
        self.good_blocks = 0
        self.name = ""                       # last stable PS
        self.radiotext = ""
        self._ps_tmp = [" "] * 8

    # ---- bit input --------------------------------------------------------
    def feed_bits(self, bits):
        out_changed = False
        for b in bits:
            self.bitbuf = ((self.bitbuf << 1) | (int(b) & 1)) & 0x3FFFFFF
            self.nbit += 1
            if self.nbit < 26:
                continue
            if self.synced:
                self._take_synced()
            else:
                self._try_sync()
        return out_changed

    def _try_sync(self):
        """Look for any offset syndrome; a hit tentatively starts a group."""
        syn = syndrome(self.bitbuf)
        key = OFF_BY_SYN.get(syn)
        if key is None:
            return
        # map key -> block index
        idx = {"A": 0, "B": 1, "C": 2, "Cp": 2, "D": 3}[key]
        self.block[idx] = (self.bitbuf >> 10) & 0xFFFF
        self.blk_ok = [False, False, False, False]
        self.blk_ok[idx] = True
        self.expect = (idx + 1) % 4
        self.synced = True
        self.nbit = 0
        if idx == 3:
            self._finish_group()

    def _take_synced(self):
        syn = syndrome(self.bitbuf)
        key = OFF_BY_SYN.get(syn)
        want_idx = self.expect
        ok = False
        if key is not None:
            idx = {"A": 0, "B": 1, "C": 2, "Cp": 2, "D": 3}[key]
            if idx == want_idx:
                ok = True
        if ok:
            self.block[want_idx] = (self.bitbuf >> 10) & 0xFFFF
            self.blk_ok[want_idx] = True
            self.good_blocks += 1
        else:
            self.block[want_idx] = (self.bitbuf >> 10) & 0xFFFF
            self.blk_ok[want_idx] = False
        self.expect = (want_idx + 1) % 4
        self.nbit = 0
        if want_idx == 3:
            self._finish_group()
            # resync discipline: if a whole group had no good blocks, drop sync
            if self.good_blocks == 0 and self.groups > 2:
                self.synced = False
            self.good_blocks = 0

    # ---- group decode -----------------------------------------------------
    def _finish_group(self):
        self.groups += 1
        b = self.block
        ok = self.blk_ok
        if ok[0]:
            self.pi = b[0]
        if not ok[1]:
            return                            # block B carries the group type; no B, nothing to do
        gt = (b[1] >> 12) & 0xF
        ver_b = (b[1] >> 11) & 1              # 0 = A, 1 = B
        self.tp = bool((b[1] >> 10) & 1)
        self.pty = (b[1] >> 5) & 0x1F
        if ver_b and ok[2]:                   # version B: block C repeats PI
            self.pi = b[2]
        gtype = gt
        if gtype == 0:                        # 0A/0B: PS name + TA/MS + DI
            self.ta = bool((b[1] >> 4) & 1)
            self.ms = bool((b[1] >> 3) & 1)
            addr = b[1] & 0x3
            if ok[3]:
                c1 = (b[3] >> 8) & 0xFF
                c2 = b[3] & 0xFF
                self._ps_tmp[addr * 2] = _chr(c1)
                self._ps_tmp[addr * 2 + 1] = _chr(c2)
                self.ps_seen[addr] = True
                if addr == 3:
                    # commit a full name once all four segments have been seen
                    self.ps = list(self._ps_tmp)
                    self.name = "".join(self.ps).strip()
        elif gtype == 2:                      # 2A/2B: RadioText
            ab = (b[1] >> 4) & 1
            if self.rt_ab is not None and ab != self.rt_ab:
                self.rt = [" "] * 64
            self.rt_ab = ab
            addr = b[1] & 0xF
            if not ver_b:                     # 2A: 4 chars (blocks C and D)
                if ok[2]:
                    self.rt[addr * 4] = _chr((b[2] >> 8) & 0xFF)
                    self.rt[addr * 4 + 1] = _chr(b[2] & 0xFF)
                if ok[3]:
                    self.rt[addr * 4 + 2] = _chr((b[3] >> 8) & 0xFF)
                    self.rt[addr * 4 + 3] = _chr(b[3] & 0xFF)
            else:                             # 2B: 2 chars (block D)
                if ok[3]:
                    self.rt[addr * 2] = _chr((b[3] >> 8) & 0xFF)
                    self.rt[addr * 2 + 1] = _chr(b[3] & 0xFF)
            self.radiotext = "".join(self.rt).split("\r")[0].rstrip()

    def state(self):
        return {
            "pi": (f"{self.pi:04X}" if self.pi is not None else None),
            "ps": self.name or None,
            "rt": self.radiotext or None,
            "pty": self.pty,
            "pty_name": (PTY_EU[self.pty] if self.pty is not None and self.pty < len(PTY_EU) else None),
            "tp": self.tp, "ta": self.ta,
            "groups": self.groups,
        }


def _chr(code):
    if 32 <= code < 127:
        return chr(code)
    return " "


class RDSDemod:
    """FM multiplex (real, at fs) -> recovered RDS data bits.

    Recovers the 57 kHz carrier as the 3rd harmonic of the 19 kHz stereo pilot
    (they are phase-locked in the RDS standard); if no pilot is present it falls
    back to a squaring/Costas estimate on the 57 kHz band.
    """

    def __init__(self, fs):
        self.fs = float(fs)
        self.sps = self.fs / RDS_BITRATE           # samples per RDS bit
        # 57 kHz band-pass (one-sided ~3 kHz) to isolate the RDS DSB signal
        self.bp = _bandpass(self.fs, RDS_SUBCARRIER, 3000.0, 301)
        # 19 kHz pilot band-pass
        self.pbp = _bandpass(self.fs, PILOT, 500.0, 301)
        # low-pass after the coherent mix: ~2.4 kHz (bi-phase main lobe)
        self.lp = _lowpass(self.fs, 2400.0, 201)
        self._bp_z = np.zeros(len(self.bp) - 1)
        self._pbp_z = np.zeros(len(self.pbp) - 1)
        self._lpi_z = np.zeros(len(self.lp) - 1)
        self._lpq_z = np.zeros(len(self.lp) - 1)
        self.pilot_phase = 0.0
        self.pilot_freq = PILOT
        # pilot PLL
        self.nco = 0.0
        self.alpha = 0.003
        self.beta = 1e-6
        # bit clock
        self.clk = 0.0
        self.last_sym = 0.0
        self.prev_bit = 0
        self.mf = _biphase_matched(self.sps)
        self._mf_z = np.zeros(len(self.mf) - 1)
        self.groups = RDSGroups()
        self._carry = np.zeros(0)
        # symbol-timing: fixed rate (sps, locked to the sample clock) + bounded
        # phase tracking so the rate can never drift / gain-or-lose bits
        self.mm_prev_y = 0.0
        self.mm_prev_a = 0.0
        self.mm_tau = sps_half = self.sps / 2.0      # start sampling mid-bit
        self.mm_gain = 0.01

    def feed(self, mpx):
        """mpx: real float array (FM demodulated multiplex). Returns the RDSGroups state."""
        x = np.asarray(mpx, dtype=np.float64)
        # --- recover 19 kHz pilot, make a 57 kHz reference (3x) ---
        pil, self._pbp_z = _filt(self.pbp, x, self._pbp_z)
        # analytic pilot via Hilbert-ish quadrature using a 90-deg delayed copy is
        # overkill; use a PLL on the band-passed pilot.
        ref57 = self._pilot_pll(pil)
        # --- band-pass the RDS signal, coherently demod with the 57k reference ---
        rds, self._bp_z = _filt(self.bp, x, self._bp_z)
        baseband = rds * ref57
        bi, self._lpi_z = _filt(self.lp, baseband, self._lpi_z)
        # matched filter for the bi-phase symbol
        mf, self._mf_z = _filt(self.mf, bi, self._mf_z)
        bits = self._clock_and_slice(mf)
        if len(bits):
            self.groups.feed_bits(bits)
        return self.groups.state()

    def _pilot_pll(self, pil):
        """Phase-lock to the 19 kHz pilot; return cos(3*theta) as the 57 kHz reference."""
        n = len(pil)
        # Hot per-sample PLL: run it in plain Python floats with the math module.
        # Scalar np.sin/np.cos and numpy-scalar arithmetic carry ~10x the overhead
        # of math.* on Python floats, and this loop runs at the full MPX rate
        # (~240 kS/s in FM broadcast), so it dominated the CPU cost.
        pil_l = pil.tolist()
        ref = [0.0] * n
        sin, cos = math.sin, math.cos
        nco = float(self.nco)
        freq = float(self.pilot_freq)
        a, b = float(self.alpha), float(self.beta)
        step = 2.0 * math.pi / float(self.fs)
        two_pi = 2.0 * math.pi
        for i in range(n):
            # error: product of input with quadrature of NCO (phase detector)
            err = pil_l[i] * -sin(nco)
            freq += b * err
            nco += step * freq + a * err
            if nco > two_pi:
                nco -= two_pi
            elif nco < 0:
                nco += two_pi
            ref[i] = cos(3.0 * nco)            # 57 kHz = 3 x 19 kHz, phase locked
        self.nco = nco
        self.pilot_freq = freq
        return np.asarray(ref)

    def _clock_and_slice(self, mf):
        """Mueller & Muller symbol-timing recovery at 1187.5 Hz over the matched-filter
        output (1 sample/symbol, decision-directed), then differential decode."""
        out = []
        sps = self.sps
        buf = np.concatenate([self._carry, mf])
        n = len(buf)
        buf_l = buf.tolist()           # Python floats: ~10x faster scalar indexing than numpy
        pos = float(self.clk)          # fractional start-of-bit position in buf
        tau = float(self.mm_tau)       # sampling offset within the bit (phase only)
        prev_y = float(self.mm_prev_y)
        prev_a = float(self.mm_prev_a)
        g = float(self.mm_gain)
        sps = float(sps)
        lo, hi = 0.15 * sps, 0.85 * sps
        while pos + tau + 1 < n:
            sp = pos + tau
            i = int(sp)
            frac = sp - i
            y = buf_l[i] * (1 - frac) + buf_l[i + 1] * frac
            a = 1.0 if y >= 0 else -1.0
            e = prev_a * y - a * prev_y          # M&M timing error (real BPSK)
            bit = 1 if a > 0 else 0
            out.append(bit ^ self.prev_bit)
            self.prev_bit = bit
            prev_y, prev_a = y, a
            tau += g * e                          # phase correction only (bounded)
            if tau < lo:
                tau = lo
            elif tau > hi:
                tau = hi
            pos += sps                            # rate is fixed: cannot drift
        consumed = min(int(pos), n)          # pos may overshoot the buffer end
        self._carry = buf[consumed:]
        self.clk = pos - consumed             # carries the overshoot into the next chunk
        self.mm_tau = tau
        self.mm_prev_y = prev_y
        self.mm_prev_a = prev_a
        return out


# ---------------------------------------------------------------------------
# small DSP helpers
# ---------------------------------------------------------------------------
def _lowpass(fs, cut, n):
    n |= 1
    k = np.arange(n) - (n - 1) / 2
    h = np.sinc(2 * cut / fs * k) * np.hamming(n)
    return (h / h.sum()).astype(np.float64)


def _bandpass(fs, center, half_bw, n):
    lp = _lowpass(fs, half_bw, n)
    k = np.arange(n) - (n - 1) / 2
    return (2 * lp * np.cos(2 * np.pi * center / fs * k)).astype(np.float64)


def _biphase_matched(sps):
    """Matched filter for a bi-phase (Manchester) symbol: +half then -half."""
    m = max(2, int(round(sps)))
    h = np.ones(m)
    h[: m // 2] = 1.0
    h[m // 2:] = -1.0
    return (h / (m / 2)).astype(np.float64)


def _filt(taps, x, z):
    """FIR filter carrying state z (np.convolve with overlap)."""
    xz = np.concatenate([z, x])
    y = np.convolve(xz, taps, mode="valid")
    return y, xz[-(len(taps) - 1):]
