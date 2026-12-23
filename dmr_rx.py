#!/usr/bin/env python3
"""
dmr_rx.py - DMR front end for the SDRplay RSP1B (or any SoapySDR device).

Tunes one narrowband channel, FM-discriminates it and outputs 48 kHz,
16-bit signed mono "discriminator audio" - exactly what DSD-FME expects.

Output modes:
  --tcp  (default)  serve audio on TCP port 7355 -> run:  dsd-fme -i tcp
  --stdout          raw s16le @ 48 kHz to stdout (pipe into anything)
  --wav FILE        record discriminator audio to a WAV (for offline decode)

Example:
  python3 dmr_rx.py -f 439.6125M
  dsd-fme -i tcp                 # in a second terminal

Requirements: numpy, SoapySDR python bindings + SoapySDRPlay3
module, and the SDRplay API service installed from sdrplay.com.
"""
import math
import argparse
import collections
import signal
import socket
import sys
import threading
import wave

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

AUDIO_RATE = 48_000


def parse_freq(s: str) -> float:
    s = s.strip().lower().replace("hz", "")
    mult = {"k": 1e3, "m": 1e6, "g": 1e9}
    if s and s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s)


def firwin(numtaps, cutoff, fs, beta=None):
    """Windowed-sinc low-pass FIR (numpy-only stand-in for scipy.signal.firwin)."""
    n = np.arange(numtaps) - (numtaps - 1) / 2
    fc = cutoff / fs
    h = 2 * fc * np.sinc(2 * fc * n)
    h *= np.kaiser(numtaps, beta) if beta is not None else np.hamming(numtaps)
    return h / h.sum()


def rrc_taps(sps, alpha=0.2, span_syms=8):
    """Root-raised-cosine pulse, `sps` samples per symbol. Used as a symbol matched
    filter on the FM-discriminator output so the slicer sees cleaner 4FSK symbols.
    DC gain is normalised to 1 so the symbol amplitude levels are preserved."""
    N = int(span_syms * sps)
    t = np.arange(-N, N + 1) / float(sps)      # time in symbols
    a = float(alpha)
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-8:
            h[i] = 1.0 - a + 4.0 * a / np.pi
        elif a > 0 and abs(abs(ti) - 1.0 / (4.0 * a)) < 1e-8:
            h[i] = (a / np.sqrt(2.0)) * ((1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * a)) +
                                         (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * a)))
        else:
            num = np.sin(np.pi * ti * (1.0 - a)) + 4.0 * a * ti * np.cos(np.pi * ti * (1.0 + a))
            den = np.pi * ti * (1.0 - (4.0 * a * ti) ** 2)
            h[i] = num / den
    return (h / h.sum()).astype(np.float32)     # unity DC gain: keep the symbol levels


class Decimator:
    """Streaming FIR low-pass + integer decimation (keeps state across blocks).
    Only the output samples that survive decimation are computed."""

    def __init__(self, taps, factor):
        self.taps_r = np.ascontiguousarray(taps[::-1], dtype=np.float32)
        self.D = factor
        self.hist = np.zeros(len(taps) - 1, dtype=np.complex64)
        self.phase = 0

    def __call__(self, x):
        full = np.concatenate((self.hist, x.astype(np.complex64, copy=False)))
        if len(self.hist):
            self.hist = full[-len(self.hist):].copy()
        win = sliding_window_view(full, len(self.taps_r))[self.phase :: self.D]
        out = (win @ self.taps_r).astype(np.complex64)
        self.phase = (self.phase - len(x)) % self.D
        return out


class StreamFIR:
    """Streaming (non-decimating) FIR with complex taps."""

    def __init__(self, taps):
        self.taps = np.asarray(taps, np.complex64)
        self.hist = np.zeros(len(taps) - 1, np.complex64)

    def __call__(self, x):
        full = np.concatenate((self.hist, x))
        self.hist = full[len(full) - len(self.hist):].copy()
        return np.convolve(full, self.taps, mode="valid").astype(np.complex64)


MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H",
    "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P",
    "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z", "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9", ".-.-.-": ".", "--..--": ",",
    "..--..": "?", "-..-.": "/", "-...-": "=", ".-.-.": "+", "-....-": "-", ".----.": "'", "-.--.": "(",
    "-.--.-": ")", "---...": ":", "-.-.-.": ";", ".-..-.": '"', ".--.-.": "@", "-.-.--": "!",
    "...-.-": "<SK>", ".-...": "<AS>", "-.-.-": "<KA>", "...-.": "<SN>", "........": "<HH>",
}


class CWDecoder:
    """Morse decoder with automatic speed tracking.

    Input: the magnitude of the narrow CW-filtered baseband at 48 kHz.  The envelope is
    averaged to 1 ms steps, keyed with an adaptive threshold (between a tracked noise floor
    and a tracked signal peak), and mark/space lengths are classified against a dot length
    that is re-estimated from recent marks (2-cluster split of short vs long elements)."""

    MS = AUDIO_RATE // 1000

    def __init__(self):
        self.reset()

    def reset(self):
        self.rem = np.zeros(0, np.float32)
        self.floor = None
        self.peak = None
        self.key = False
        self.run = 0            # ms in current key state
        self.code = ""
        self.dit = 60.0         # ms (20 WPM) until the speed has been measured
        self.marks = collections.deque(maxlen=24)
        self.word_sent = True
        self.out = []
        self.snr_ok = False

    @property
    def wpm(self):
        return 1200.0 / self.dit

    def _update_speed(self, mark):
        self.marks.append(mark)
        m = np.array(self.marks, float)
        if len(m) >= 4 and m.max() / max(m.min(), 1) > 2.0:
            t = np.sqrt(m.min() * m.max())             # 2-means split: dits vs dahs
            for _ in range(6):
                lo, hi = m[m < t], m[m >= t]
                if not len(lo) or not len(hi):
                    break
                t = (lo.mean() + hi.mean()) / 2
            if len(lo) and len(hi):
                est = (lo.mean() + hi.mean() / 3) / 2 if len(lo) > 1 and len(hi) > 1 else lo.mean()
                self.dit = 0.7 * self.dit + 0.3 * est
                return
        # not enough contrast yet: nudge towards this mark as a dit or a dah
        est = mark if mark < 2 * self.dit else mark / 3
        self.dit = 0.8 * self.dit + 0.2 * est

    def _end_char(self):
        if self.code:
            self.out.append(MORSE.get(self.code, "*"))
            self.code = ""
            self.word_sent = False

    def _mark_done(self, ms):
        if ms < max(8, 0.3 * self.dit):          # a glitch - ignore
            return
        # big speed change (new station / operator): a mark far longer than a dah, or much
        # shorter than a dit, restarts the speed estimate from this mark
        if ms > 5 * self.dit:
            self.marks.clear()
            self.dit = ms / 3
        elif ms < 0.55 * self.dit:
            self.marks.clear()
            self.dit = ms
        self.code += "." if ms < 2 * self.dit else "-"
        if len(self.code) > 9:
            self.code = ""
        self._update_speed(ms)

    def feed(self, mag):
        x = np.concatenate((self.rem, np.asarray(mag, np.float32)))
        n = len(x) // self.MS
        self.rem = x[n * self.MS:]
        env = x[: n * self.MS].reshape(n, self.MS).mean(axis=1)
        for v in env:
            v = float(v)
            if self.floor is None:
                self.floor = self.peak = v
            # noise floor: follows dips quickly, creeps up slowly; peak: jumps up, decays over ~2 s
            self.floor = v if v < self.floor else self.floor * 1.0007
            self.peak = v if v > self.peak else self.peak - (self.peak - self.floor) * 0.0015
            span = self.peak - self.floor
            self.snr_ok = self.peak > 3.0 * self.floor
            on = self.snr_ok and v > self.floor + (0.4 if self.key else 0.6) * span
            if on == self.key:
                self.run += 1
                if not on:
                    if self.code and self.run > 3 * self.dit:
                        self._end_char()
                    if not self.word_sent and self.run > 6.5 * self.dit:
                        self.out.append(" ")
                        self.word_sent = True
                continue
            if self.key:
                self._mark_done(self.run)
            elif self.run >= 2.2 * self.dit:
                self._end_char()
            self.key, self.run = on, 1
        text = "".join(self.out)
        self.out = []
        return text


# ITA2 (Baudot) - bits are LSB first
ITA2_LTRS = "\x00E\nA SIU\rDRJNFCKTZLWHYPQOBG\x0fMXV\x0e"
ITA2_FIGS = "\x003\n- '87\r$4\x07,!:(5\")2#6019?&\x0f./;\x0e"


class RTTYDecoder:
    """Amateur RTTY (ITA2, 5-bit, 1 start / 1.5 stop bits).

    Input: the narrow-filtered complex baseband at 48 kHz, tuned to the centre between the
    two tones (mark = the higher RF tone).  An FM discriminator gives the instantaneous tone
    frequency at 1 ms steps; the mark and space frequencies are tracked automatically, so
    small tuning errors and any shift (170/425/850 Hz) are handled.  Characters are framed
    UART-style from the start bit and dropped when the stop bit is wrong."""

    MS = AUDIO_RATE // 1000

    def __init__(self, baud=45.45, shift=170.0, reverse=False):
        self.baud, self.shift, self.reverse = baud, shift, reverse
        self.reset()

    def reset(self):
        self.prev = np.complex64(1)
        self.rem = np.zeros(0, np.complex64)
        self.hi, self.lo = self.shift / 2, -self.shift / 2
        self.snr = None
        self.state = "idle"
        self.t = 0.0
        self.bits = []
        self.figs = False
        self.out = []
        self.ok = False

    def measured_shift(self):
        return self.hi - self.lo

    def feed(self, z, wide=None, wide_bw=3000.0):
        """z: RTTY-filtered baseband; wide: the same signal before that filter (bandwidth
        wide_bw), used as a noise reference so the decoder stays quiet on an empty channel."""
        z = np.asarray(z, np.complex64)
        if not len(z):
            return ""
        if wide is not None and len(wide):
            bwz = 2 * (self.shift / 2 + 160.0)
            pz, py = float(np.mean(np.abs(z) ** 2)), float(np.mean(np.abs(wide) ** 2))
            nd = max((py - pz) / max(wide_bw - bwz, 1.0), 1e-30)       # noise density outside the tones
            snr = max(pz - nd * bwz, 0.0) / (nd * bwz)
            self.snr = snr if self.snr is None else 0.6 * self.snr + 0.4 * snr
            self.ok = self.snr > 2.5                                     # ~4 dB in the RTTY filter
        else:
            self.ok = True
        zz = np.concatenate(([self.prev], z))
        self.prev = z[-1]
        f = np.angle(zz[1:] * np.conj(zz[:-1])) * AUDIO_RATE / (2 * np.pi)
        p = np.abs(z) ** 2
        x = np.concatenate((self.rem, (f + 1j * p).astype(np.complex64)))
        n = len(x) // self.MS
        self.rem = x[n * self.MS:]
        blk = x[: n * self.MS].reshape(n, self.MS)
        pw = blk.imag            # power-weighted mean frequency per ms: robust between the tones
        fr = (blk.real * pw).sum(axis=1) / (pw.sum(axis=1) + 1e-20)
        bit_ms = 1000.0 / self.baud
        for fv in fr.tolist():
            mid = (self.hi + self.lo) / 2
            if self.ok and abs(fv - mid) < self.shift:
                # track the two tone frequencies (automatic fine tuning / shift)
                if fv > mid:
                    self.hi += 0.01 * (fv - self.hi)
                else:
                    self.lo += 0.01 * (fv - self.lo)
                if self.hi - self.lo < 0.5 * self.shift:
                    self.hi, self.lo = mid + self.shift / 4, mid - self.shift / 4
            mark = (fv > mid) != self.reverse if self.ok else True
            self._step(mark, bit_ms)
        text = "".join(self.out)
        self.out = []
        return text

    def _step(self, mark, bit_ms):
        """UART framing at 1 ms resolution: t = ms since the start-bit edge; bit i (0 = start,
        1..5 = data, 6 = stop) is sampled at its centre (i + 0.5) * bit_ms."""
        if self.state == "idle":
            if not mark:
                self.state, self.t, self.bits = "frame", 0.5, []
            return
        if self.state == "wait":                      # after a framing error, wait for mark
            if mark:
                self.state = "idle"
            return
        self.t += 1.0
        i = len(self.bits)                            # next bit to sample (0 = start bit)
        if self.t < (i + 0.5) * bit_ms:
            return
        if i == 0:
            if mark:                                  # start bit too short: noise spike
                self.state = "idle"
                return
            self.bits.append(0)
        elif i <= 5:
            self.bits.append(1 if mark else 0)
        else:                                         # stop bit
            if mark:
                self._char(sum(b << (k - 1) for k, b in enumerate(self.bits) if k))
                self.state = "idle"
            else:
                self.state = "wait"

    def _char(self, code):
        if code == 0x1F:
            self.figs = False
        elif code == 0x1B:
            self.figs = True
        elif code not in (0x00, 0x08):                # ignore NUL and CR (LF gives the new line)
            c = (ITA2_FIGS if self.figs else ITA2_LTRS)[code]
            if code == 0x04:
                self.figs = False                     # unshift on space (USOS)
            if c != "\x07":
                self.out.append(c)


ANALOG_MODES = ("fm", "am", "sam", "usb", "lsb", "cw", "rtty", "sstv", "digi")
CW_PITCH = 700.0      # Hz: a CW carrier on the dial frequency is heard as a 700 Hz tone
# stage-2 channel filter cut-off (one-sided, Hz) for each demodulator
MODE_BW = {"am": 5000.0, "sam": 5000.0, "usb": 3400.0, "lsb": 3400.0, "cw": 1200.0, "rtty": 1500.0, "sstv": 3400.0, "digi": 3400.0}
RTTY_PITCH = 1000.0   # Hz: the centre between the RTTY tones is heard at 1 kHz


class DMRDemod:
    """Complex baseband at fs -> 48 kHz int16 FM discriminator audio."""

    def __init__(self, fs, offset_hz, gain, chan_bw=6500.0):
        total = int(round(fs / AUDIO_RATE))
        if abs(fs / AUDIO_RATE - total) > 1e-6:
            raise ValueError(f"sample rate {fs} must be an integer multiple of 48 kHz")
        # split decimation into two stages for efficiency
        # stage 2 lands on 48 kHz; aim for a ~192 kHz intermediate rate (used for the spectrum view)
        d2 = next((k for k in (4, 5, 3, 2) if total % k == 0 and total // k >= 1), 1)
        d1 = total // d2
        fs1 = fs / d1
        self.mix_step = -2j * np.pi * offset_hz / fs
        self.mix_phase = 0.0
        self.afc = 0.0            # Hz added to the tuning offset by the digital-mode AFC
        # stage 1: wide anti-alias filter
        t1 = firwin(int(8 * d1) | 1, fs1 * 0.4, fs) if d1 > 1 else np.array([1.0])
        # stage 2: channel filter (DMR occupies ~ +/-5 kHz in a 12.5 kHz slot)
        self.n2 = int(24 * d2) | 1 if d2 > 1 else 129
        t2 = firwin(self.n2, chan_bw, fs1, beta=7.0)
        self.s1 = Decimator(t1, d1)
        self.s2 = Decimator(t2, d2)
        self.chan_bw = chan_bw
        self.prev = np.complex64(1.0)
        self.gain = gain
        self.rrc = None            # optional symbol matched filter on the discriminator (set_rrc)
        self.rrc_hist = np.zeros(0, np.float32)
        self.rrc_rate = 0
        self.d1, self.d2 = d1, d2
        self.fs1 = fs1
        self.last_wide = np.zeros(0, np.complex64)
        self.last_chan = np.zeros(0, np.complex64)
        self.fs = fs
        self.offset = offset_hz
        self.mode = "fm"          # fm = discriminator output (FM audio / input for DSD-FME)
        self.agc = 0.0
        self.dc = 0.0
        self.bfo_phase = 0.0
        # sideband filters at 48 kHz: 300-2700 Hz passband (centre 1500 Hz, +/-1200 Hz)
        n = np.arange(255) - 127
        lp = firwin(255, 1200.0, AUDIO_RATE, beta=6.0)
        self.usb_fir = StreamFIR(lp * np.exp(2j * np.pi * 1500.0 * n / AUDIO_RATE))
        # SSTV: upper sideband, 1000-2450 Hz (sync 1200, black 1500, white 2300, VIS 1100-1900)
        self.sstv_fir = StreamFIR(firwin(255, 725.0, AUDIO_RATE, beta=6.0) * np.exp(2j * np.pi * 1725.0 * n / AUDIO_RATE))
        self.last_sstv = np.zeros(0, np.complex64)
        self.sstv_fm = False                       # SSTV: False = SSB demod, True = FM discriminator
        self._sstv_fm_prev = np.complex64(1.0)
        # FT8 / FT4 / WSPR: wide upper sideband 100-3100 Hz, kept without AGC for the decoders
        self.digi_fir = StreamFIR(firwin(255, 1500.0, AUDIO_RATE, beta=6.0) * np.exp(2j * np.pi * 1600.0 * n / AUDIO_RATE))
        self.last_digi = np.zeros(0, np.float32)
        self.lsb_fir = StreamFIR(lp * np.exp(-2j * np.pi * 1500.0 * n / AUDIO_RATE))
        self.last_cw = np.zeros(0, np.float32)
        self.last_rtty = np.zeros(0, np.complex64)
        self.last_rtty_in = np.zeros(0, np.complex64)
        self.set_rtty_shift(170.0)
        self.cw_fir = StreamFIR(firwin(511, 250.0, AUDIO_RATE, beta=6.0))

    def set_bandwidth(self, chan_bw):
        """Swap the channel filter (one-sided cut-off in Hz) without losing filter state:
        ~6.5 kHz suits 12.5 kHz channels (digital / FM narrow), ~9 kHz suits 25 kHz FM wide."""
        if abs(chan_bw - self.chan_bw) < 1:
            return
        t2 = firwin(self.n2, chan_bw, self.fs1, beta=7.0)
        self.s2.taps_r = np.ascontiguousarray(t2[::-1], dtype=np.float32)
        self.chan_bw = chan_bw

    def set_offset(self, offset_hz):
        """Move the software tuning point inside the captured band (no hardware retune)."""
        self.offset = offset_hz
        self.mix_step = -2j * np.pi * (offset_hz + self.afc) / self.fs

    def set_afc(self, hz):
        """Fine frequency correction on top of the tuning offset (transmitter / SDR clock error)."""
        self.afc = float(hz)
        self.mix_step = -2j * np.pi * (self.offset + self.afc) / self.fs

    def set_rrc(self, symrate):
        """Enable (symrate>0, e.g. 4800 for DMR) or disable (0) a root-raised-cosine
        matched filter on the discriminator output. Rebuilds only when the rate changes."""
        symrate = int(symrate or 0)
        if symrate == self.rrc_rate:
            return
        self.rrc_rate = symrate
        if symrate <= 0:
            self.rrc = None
            self.rrc_hist = np.zeros(0, np.float32)
            return
        sps = AUDIO_RATE / float(symrate)
        self.rrc = rrc_taps(sps, alpha=0.2, span_syms=8)
        self.rrc_hist = np.zeros(len(self.rrc) - 1, np.float32)

    def set_rtty_shift(self, shift):
        """RTTY filter: both tones (+/- shift/2) plus room for the keying sidebands and mistuning."""
        self.rtty_shift = shift
        self.rtty_fir = StreamFIR(firwin(255, shift / 2 + 160.0, AUDIO_RATE, beta=6.0))

    def set_mode(self, mode):
        mode = mode if mode in ANALOG_MODES else "fm"
        if mode != self.mode:
            self.mode = mode
            self.agc = 0.0
            self.dc = 0.0

    def _sam(self, y):
        """Synchronous AM detector: single-pole Costas-style PLL on the carrier
        near baseband DC, then coherent product detection on the I arm."""
        ph = float(getattr(self, "_sam_ph", 0.0))
        fr = float(getattr(self, "_sam_fr", 0.0))
        dc = float(getattr(self, "_sam_dc", 0.0))
        # Hot per-sample Costas loop: run in Python floats with the math module instead
        # of scalar np.exp/np.real, which carry ~10x the per-call overhead.
        sin, cos = math.sin, math.cos
        yl = y.tolist()                          # list of Python complex
        out = [0.0] * len(yl)
        alpha, beta = 0.01, 2e-5
        step = 2.0 * math.pi / AUDIO_RATE
        pi, two_pi = math.pi, 2.0 * math.pi
        for i in range(len(yl)):
            s = yl[i]
            cph, sph = cos(ph), sin(ph)
            di = s.real * cph + s.imag * sph     # real(y * e^{-j ph})
            dq = s.imag * cph - s.real * sph     # imag(y * e^{-j ph})
            err = di * dq                        # Costas phase error (×-detector)
            fr += beta * err
            ph += step * fr + alpha * err
            if ph > pi:
                ph -= two_pi
            elif ph < -pi:
                ph += two_pi
            dc = 0.999 * dc + 0.001 * di
            out[i] = di - dc
        self._sam_ph, self._sam_fr, self._sam_dc = ph, fr, dc
        return np.asarray(out, np.float64)

    def _analog(self, y):
        """AM / SSB / CW demodulation of 48 kHz complex baseband, with AGC -> int16 audio."""
        m = self.mode
        if m == "am":
            env = np.abs(y)
            self.dc = env.mean() if self.dc == 0.0 else 0.9 * self.dc + 0.1 * env.mean()
            a = env - self.dc
        elif m == "sam":
            # synchronous AM: a PLL locks to the (near-DC) carrier, then we
            # product-detect on the in-phase arm. Better on fading HF than the
            # envelope detector because it ignores noise on the quadrature arm.
            a = self._sam(y)
        elif m == "usb":
            a = self.usb_fir(y).real
        elif m == "digi":
            a = self.digi_fir(y).real
            self.last_digi = a.astype(np.float32)
        elif m == "sstv":
            if self.sstv_fm:
                # FM SSTV: discriminate first (the tones are the FM audio), then the complex
                # bandpass turns that real audio into the analytic signal the decoder wants.
                zc = np.concatenate(([self._sstv_fm_prev], y))
                self._sstv_fm_prev = y[-1] if len(y) else self._sstv_fm_prev
                disc = np.angle(zc[1:] * np.conj(zc[:-1])).astype(np.float32) * AUDIO_RATE / (2 * np.pi)
                z = self.sstv_fir(disc.astype(np.complex64))
            else:
                z = self.sstv_fir(y)                # SSB SSTV: baseband already carries the tones
            self.last_sstv = z
            a = z.real
        elif m == "lsb":
            a = self.lsb_fir(y).real
        else:  # cw / rtty: narrow filter around the dial frequency, then a beat oscillator
            if m == "rtty":
                z = self.rtty_fir(y)
                self.last_rtty = z
                self.last_rtty_in = y
                pitch = RTTY_PITCH
            else:
                z = self.cw_fir(y)
                self.last_cw = np.abs(z)
                pitch = CW_PITCH
            ph = self.bfo_phase + 2 * np.pi * pitch / AUDIO_RATE * np.arange(len(z))
            self.bfo_phase = (self.bfo_phase + 2 * np.pi * pitch / AUDIO_RATE * len(z)) % (2 * np.pi)
            a = (z * np.exp(1j * ph)).real
        # AGC: instant attack, 20 dB/s release, gain ramped across the block
        peak = float(np.max(np.abs(a))) + 1e-9
        want = 12000.0 / peak
        g0 = self.agc or want
        dur = len(a) / AUDIO_RATE
        g1 = want if want < g0 else min(want, g0 * 10 ** (20 * dur / 20))
        self.agc = g1
        g = np.linspace(g0, g1, len(a), dtype=np.float32)
        return np.clip(a * g, -32767, 32767).astype(np.int16)

    def process(self, x):
        n = len(x)
        step = self.mix_step.imag
        tab = getattr(self, "_mix_tab", None)
        if tab is None or len(tab) < n or self._mix_tab_step != step:
            # one table of e^(j*step*k) per tuning offset, reused for every block (an exp per sample was
            # half of the receiver's processing time)
            tab = self._mix_tab = np.exp(1j * step * np.arange(max(n, 65536))).astype(np.complex64)
            self._mix_tab_step = step
        x = x * (np.complex64(np.exp(1j * self.mix_phase)) * tab[:n])
        self.mix_phase = (self.mix_phase + step * n) % (2 * np.pi)
        y1 = self.s1(x)
        self.last_wide = y1  # ~192 kHz wide view, used for the spectrum display
        y = self.s2(y1)
        self.last_chan = y
        if len(y) == 0:
            return np.zeros(0, np.int16)
        if self.mode != "fm":
            self.prev = y[-1]
            return self._analog(y)
        z = np.concatenate(([self.prev], y))
        self.prev = y[-1]
        disc = np.angle(z[1:] * np.conj(z[:-1]))  # radians/sample
        if self.rrc is not None:                  # symbol matched filter (keeps state across blocks)
            buf = np.concatenate((self.rrc_hist, disc.astype(np.float32)))
            self.rrc_hist = buf[-(len(self.rrc) - 1):] if len(self.rrc) > 1 else np.zeros(0, np.float32)
            disc = np.convolve(buf, self.rrc, "valid")
        audio = np.clip(disc * self.gain, -32767, 32767)
        return audio.astype(np.int16)


# ---------------------------------------------------------------- sinks
class TCPSink:
    """Serves audio to any client (dsd-fme -i tcp) on the given port."""

    def __init__(self, port):
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(4)
        self.clients = []
        self.lock = threading.Lock()
        threading.Thread(target=self._accept, daemon=True).start()
        log(f"Serving 48 kHz s16le audio on tcp://127.0.0.1:{port}  ->  run: dsd-fme -i tcp")

    def _accept(self):
        while True:
            c, addr = self.srv.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.lock:
                self.clients.append(c)
            log(f"client connected from {addr[0]}:{addr[1]}")

    def write(self, pcm):
        data = pcm.tobytes()
        with self.lock:
            for c in list(self.clients):
                try:
                    c.sendall(data)
                except OSError:
                    self.clients.remove(c)
                    log("client disconnected")

    def close(self):
        self.srv.close()


class StdoutSink:
    def write(self, pcm):
        try:
            sys.stdout.buffer.write(pcm.tobytes())
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            raise SystemExit(0)

    def close(self):
        pass


class WavSink:
    def __init__(self, path):
        self.w = wave.open(path, "wb")
        self.w.setnchannels(1)
        self.w.setsampwidth(2)
        self.w.setframerate(AUDIO_RATE)
        log(f"Recording discriminator audio to {path}")

    def write(self, pcm):
        self.w.writeframes(pcm.tobytes())

    def close(self):
        self.w.close()


def log(msg):
    print(f"[dmr_rx] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="SDRplay RSP1B DMR front end for DSD-FME")
    ap.add_argument("-f", "--freq", required=True, type=parse_freq, help="DMR channel, e.g. 439.6125M")
    ap.add_argument("-s", "--rate", default=1.92e6, type=parse_freq, help="SDR sample rate (multiple of 48k, default 1.92M)")
    ap.add_argument("-o", "--offset", default=250e3, type=parse_freq, help="tune offset to dodge DC spike (default 250k)")
    ap.add_argument("-g", "--gain", default=None, type=float, help="RF gain in dB (omit for AGC)")
    ap.add_argument("-p", "--ppm", default=0.0, type=float, help="frequency correction in ppm")
    ap.add_argument("--audio-gain", default=40000.0, type=float, help="discriminator scaling (default 40000)")
    ap.add_argument("--bw", default=6500.0, type=float, help="channel filter cutoff Hz (default 6500)")
    ap.add_argument("--device", default="driver=sdrplay", help="SoapySDR device string")
    ap.add_argument("--port", default=7355, type=int, help="TCP port (default 7355, dsd-fme default)")
    out = ap.add_mutually_exclusive_group()
    out.add_argument("--stdout", action="store_true", help="write raw s16le to stdout")
    out.add_argument("--wav", metavar="FILE", help="record to WAV file")
    ap.add_argument("--list", action="store_true", help="list SoapySDR devices and exit")
    args = ap.parse_args()

    try:
        import SoapySDR
        from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
    except ImportError:
        sys.exit("SoapySDR python module not found. See setup notes (conda install -c conda-forge soapysdr).")

    if args.list:
        for d in SoapySDR.Device.enumerate():
            print(dict(d))
        return

    sdr = SoapySDR.Device(args.device)
    log(f"Opened {sdr.getHardwareKey()}")
    sdr.setSampleRate(SOAPY_SDR_RX, 0, args.rate)
    try:
        sdr.setBandwidth(SOAPY_SDR_RX, 0, 1.536e6 if args.rate >= 1.6e6 else 600e3)
    except Exception:
        pass
    if abs(args.ppm) > 0:
        try:
            sdr.setFrequencyCorrection(SOAPY_SDR_RX, 0, args.ppm)
        except Exception:
            log("device does not support ppm correction; ignoring")
    centre = args.freq - args.offset
    sdr.setFrequency(SOAPY_SDR_RX, 0, centre)
    if args.gain is None:
        sdr.setGainMode(SOAPY_SDR_RX, 0, True)
        log("Gain: AGC")
    else:
        sdr.setGainMode(SOAPY_SDR_RX, 0, False)
        sdr.setGain(SOAPY_SDR_RX, 0, args.gain)
        log(f"Gain: {args.gain} dB")
    log(f"Channel {args.freq/1e6:.5f} MHz | SDR centre {centre/1e6:.5f} MHz | fs {args.rate/1e6:.3f} MS/s")

    # channel sits at +offset from centre, so mix it down by -offset
    demod = DMRDemod(args.rate, args.offset, args.audio_gain, args.bw)

    sink = StdoutSink() if args.stdout else WavSink(args.wav) if args.wav else TCPSink(args.port)

    rx = sdr.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
    sdr.activateStream(rx)
    block = 1 << 16
    buf = np.empty(block, np.complex64)

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    try:
        while running:
            sr = sdr.readStream(rx, [buf], block, timeoutUs=1_000_000)
            if sr.ret > 0:
                sink.write(demod.process(buf[: sr.ret]))
            elif sr.ret not in (-1, -4):  # ignore timeout / overflow
                log(f"readStream error {sr.ret}")
    finally:
        sdr.deactivateStream(rx)
        sdr.closeStream(rx)
        sink.close()
        log("stopped")


if __name__ == "__main__":
    main()
