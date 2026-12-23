"""Wideband FM broadcast demodulator.

Input: the wide complex IQ view (dmr_rx's last_wide) at fs1, which is
48000*d2 Hz (d2 in 2..5), i.e. 96 / 144 / 192 / 240 kHz.  That band carries the
whole FM multiplex (MPX): mono L+R (0-15 kHz), 19 kHz stereo pilot, 38 kHz DSB
L-R, and the 57 kHz RDS sub-carrier.

Output: mono (L+R) audio as int16 at 48 kHz for the normal audio sink, plus a
stereo-pilot indicator, signal level, and decoded RDS (via rds.py).

Stereo *audio* is decoded internally but summed back to mono because AuRX's
audio path is single channel; the stereo flag still lights when a pilot is
present.  De-emphasis is 50 us (Europe/UK).
"""

import math
import numpy as np
import rds

AUDIO_RATE = 48000
DEEMPH_US = 50e-6                 # 50 us (EU/UK); the Americas use 75 us


def _lowpass(fs, cut, n):
    n |= 1
    k = np.arange(n) - (n - 1) / 2
    h = np.sinc(2 * cut / fs * k) * np.hamming(n)
    return (h / h.sum()).astype(np.float64)


def _bandpass(fs, center, half_bw, n):
    lp = _lowpass(fs, half_bw, n)
    k = np.arange(n) - (n - 1) / 2
    return (2 * lp * np.cos(2 * np.pi * center / fs * k)).astype(np.float64)


class _FIR:
    def __init__(self, taps):
        self.taps = np.asarray(taps, dtype=np.float64)
        self.z = np.zeros(len(self.taps) - 1)

    def __call__(self, x):
        xz = np.concatenate([self.z, x])
        y = np.convolve(xz, self.taps, mode="valid")
        self.z = xz[-(len(self.taps) - 1):]
        return y


class FMBroadcast:
    def __init__(self, fs):
        self.fs = float(fs)
        self.dec = int(round(self.fs / AUDIO_RATE))        # fs = 48000 * d2
        self.has_rds = self.fs >= 120000                    # need > 2*57 kHz
        self.prev = np.complex64(1.0)
        # audio low-pass at 15 kHz, then decimate to 48 kHz
        self.audio_lp = _FIR(_lowpass(self.fs, 15000.0, 201))
        # stereo path
        self.pilot_bp = _FIR(_bandpass(self.fs, 19000.0, 2000.0, 201))
        self.lr_lp = _FIR(_lowpass(self.fs, 15000.0, 201))
        self.nco = 0.0
        self.pfreq = 19000.0
        self.pilot_level = 0.0
        # de-emphasis one-pole (run at 48 kHz on the decimated audio)
        dt = 1.0 / AUDIO_RATE
        self.deemph_a = dt / (DEEMPH_US + dt)
        self.deemph_y = 0.0
        self.rds = rds.RDSDemod(self.fs) if self.has_rds else None
        self.level = -120.0
        self.gain = 8000.0

    def process(self, wide):
        """wide: complex64 IQ at fs. Returns mono int16 audio at 48 kHz."""
        x = np.asarray(wide)
        if len(x) < 2:
            return np.zeros(0, np.int16)
        # signal level (for the meter)
        self.level = float(10 * np.log10(np.mean(np.abs(x) ** 2) + 1e-12))
        # FM discriminator -> MPX (real)
        z = np.empty(len(x) + 1, np.complex64)
        z[0] = self.prev
        z[1:] = x
        self.prev = x[-1]
        mpx = np.angle(z[1:] * np.conj(z[:-1])).astype(np.float64)
        # --- mono (L+R): 0-15 kHz ---
        mono = self.audio_lp(mpx)
        mono_d = mono[:: self.dec]
        audio = self._deemph(mono_d)
        # --- stereo pilot detection (level only; audio summed to mono) ---
        pil = self.pilot_bp(mpx)
        self.pilot_level = float(np.sqrt(np.mean(pil ** 2))) if len(pil) else 0.0
        # --- RDS ---
        if self.rds is not None:
            self.rds.feed(mpx)
        # scale to int16 with a slow AGC
        peak = float(np.max(np.abs(audio))) + 1e-9
        want = 9000.0 / peak
        self.gain = min(want, self.gain * 1.2) if want > self.gain else want
        out = np.clip(audio * self.gain, -32767, 32767).astype(np.int16)
        return out

    def _deemph(self, x):
        # One-pole IIR de-emphasis. Run in plain Python floats (math-free arithmetic):
        # numpy-scalar indexing/arithmetic is ~10x slower per element, and this runs on
        # every 48 kHz audio sample. (A true IIR can't be vectorised with numpy alone.)
        a = float(self.deemph_a)
        b = 1.0 - a
        acc = float(self.deemph_y)
        y = x.tolist()
        for i in range(len(y)):
            acc = a * y[i] + b * acc
            y[i] = acc
        self.deemph_y = acc
        return np.asarray(y, dtype=x.dtype)

    @property
    def stereo(self):
        return self.pilot_level > 0.02

    def rds_state(self):
        return self.rds.groups.state() if self.rds is not None else None
