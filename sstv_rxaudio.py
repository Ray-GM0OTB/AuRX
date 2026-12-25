"""
sstv_rxaudio.py - capture SSTV audio from the radio's USB sound card and feed the decoder.

The SSTV decoder (sstv.py) wants a complex (analytic) baseband at 48 kHz whose
instantaneous frequency is the tone.  Radio USB audio is real PCM, so we convert it
with a streaming FIR Hilbert transformer (continuous across blocks, no scipy).

Usage:
    cap = RadioCapture(device_name, on_z, on_status)
    cap.start()   # begins feeding on_z(numpy complex64) from a worker thread
    cap.stop()
"""
import threading
import queue
import numpy as np


def find_audio_in(wanted=""):
    """Index+name of the radio's input device.

    `wanted` may be an explicit device index ("3" or "3: USB Audio CODEC"), an exact
    name, or "" / "auto" to auto-pick the first 'USB Audio CODEC' input. The index form
    is what disambiguates several identically-named 'USB Audio CODEC' inputs.
    """
    import sounddevice as sd
    devs = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
    w = "" if wanted is None else str(wanted).strip()
    if w and w.lower() != "auto":
        head = w.split(":", 1)[0].strip()          # explicit index, optionally "3: Name"
        if head.isdigit():
            idx = int(head)
            for i, n in devs:
                if i == idx:
                    return i, n
        for i, n in devs:                          # exact name
            if n == w:
                return i, n
        for i, n in devs:                          # substring
            if w.lower() in n.lower():
                return i, n
    for i, n in devs:                              # auto: first USB Audio CODEC
        if "usb audio codec" in " ".join(n.lower().split()):
            return i, n
    if devs:
        raise RuntimeError("radio audio input not found - pick it in the SSTV panel. Inputs: "
                           + "; ".join(f"{i}:{n}" for i, n in devs))
    raise RuntimeError("radio audio input not found - is the radio's USB cable connected?")


def list_audio_in():
    try:
        import sounddevice as sd
        return [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
    except Exception:
        return []


class _Analytic:
    """Streaming FIR Hilbert transformer: real PCM -> analytic complex, continuous across blocks."""
    def __init__(self, L=101):
        n = np.arange(L) - (L - 1) // 2
        h = np.zeros(L)
        nz = n != 0
        h[nz] = (1.0 - np.cos(np.pi * n[nz])) / (np.pi * n[nz])   # ideal Hilbert impulse response
        h *= np.hamming(L)
        self.h = h
        self.L = L
        self.d = (L - 1) // 2
        self.buf = np.zeros(L - 1)          # history for the imag (Hilbert) convolution
        self.dbuf = np.zeros(self.d)        # history for the matched real delay

    def __call__(self, x):
        xb = np.concatenate([self.buf, x]); self.buf = xb[-(self.L - 1):]
        imag = np.convolve(xb, self.h, "valid")          # len == len(x), group delay = d
        xr = np.concatenate([self.dbuf, x]); self.dbuf = xr[-self.d:]
        real = xr[:len(x)]
        return (real + 1j * imag).astype(np.complex64)


def design_prefilter(spec, sr=48000, taps=301):
    """FIR coefficients for a radio-audio prefilter, or None for 'off'.
    spec: 'off' | 'bp1' (1000-2500) | 'bp2' (1100-2400) | 'hp' (high-pass 900)."""
    if not spec or spec == "off":
        return None
    n = np.arange(taps) - (taps - 1) / 2
    def lp(fc):
        h = np.sinc(2.0 * fc / sr * n) * np.hamming(taps)
        return h / h.sum()
    if spec == "bp1":
        h = lp(2500) - lp(1000)
    elif spec == "bp2":
        h = lp(2400) - lp(1100)
    elif spec == "hp":
        h = -lp(900); h[(taps - 1) // 2] += 1.0
    else:
        return None
    return h.astype(np.float64)


class _StreamFIR:
    """Streaming FIR: continuous convolution across blocks (constant group delay)."""
    def __init__(self, h):
        self.h = h
        self.buf = np.zeros(len(h) - 1)
    def __call__(self, x):
        xb = np.concatenate([self.buf, x]); self.buf = xb[-(len(self.h) - 1):]
        return np.convolve(xb, self.h, "valid").astype(np.float32)


def _resample_to_48k(x, sr):
    if sr == 48000:
        return x
    n = int(round(len(x) * 48000.0 / sr))
    if n <= 0:
        return np.zeros(0, np.float32)
    return np.interp(np.linspace(0, len(x), n, endpoint=False),
                     np.arange(len(x)), x).astype(np.float32)


class RadioCapture:
    """Captures mono audio from the radio and delivers 48 kHz analytic blocks to on_z()."""
    def __init__(self, device_name, on_z, on_status=None, on_level=None, on_err=None, rec_path=None, prefilter="off"):
        self.device_name = device_name
        self.on_z = on_z
        self.prefilter = prefilter or "off"
        h = design_prefilter(self.prefilter)
        self.filt = _StreamFIR(h) if h is not None else None
        self.on_status = on_status or (lambda m: None)
        self.on_level = on_level or (lambda lvl: None)
        self.on_err = on_err or (lambda m: None)
        self.rec_path = rec_path                        # one-shot debug WAV of the real 48k audio
        self._rec = [] if rec_path else None
        self._rec_n = 0
        self._rec_max = 16 * 48000
        self._rec_done = False
        self.q = queue.Queue(maxsize=64)
        self.stream = None
        self.worker = None
        self.running = False
        self.sr = 48000
        self.ana = _Analytic()
        self.level = 0.0                      # last reported peak (0..1)
        self._peak = 0.0
        self._lvl_t = 0.0
        self._over = 0                        # input-overflow count (stream can't keep up)
        self._drop = 0                        # blocks dropped because our queue was full
        self._diag_t = 0.0
        self._err_t = 0.0

    def _cb(self, indata, frames, t, status):   # audio thread: keep it light
        if status:
            self._over += 1
        try:
            self.q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            self._drop += 1

    def _run(self):
        while self.running:
            try:
                x = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if len(x):
                    p = float(np.max(np.abs(x)))
                    if p > self._peak:
                        self._peak = p
                import time as _t
                now = _t.time()
                if now - self._lvl_t >= 0.4:      # report peak level ~2.5x/s
                    self._lvl_t = now
                    self.level = self._peak
                    self._peak = 0.0
                    self.on_level(self.level)
                if self.sr != 48000:
                    x = _resample_to_48k(x, self.sr)
                f = self.filt                                      # selectable prefilter (band-pass / high-pass)
                if f is not None:
                    x = f(x)
                if self._rec is not None and not self._rec_done:   # one-shot debug capture of real audio
                    self._rec.append(x.astype(np.float32).copy())
                    self._rec_n += len(x)
                    if self._rec_n >= self._rec_max:
                        self._save_rec()
                self.on_z(self.ana(x))
            except Exception as e:
                import time as _t, traceback
                if _t.time() - self._err_t > 2.0:     # rate-limit, but DO surface it
                    self._err_t = _t.time()
                    self.on_err("SSTV radio decode error: " + repr(e)
                                + " | " + traceback.format_exc().strip().replace("\n", " | "))
            # periodic health line: overflow / dropped-block counts expose a stalling stream
            import time as _t2
            if _t2.time() - self._diag_t > 3.0:
                self._diag_t = _t2.time()
                if self._over or self._drop:
                    self.on_err(f"SSTV radio audio health: input_overflows={self._over} dropped_blocks={self._drop} qsize={self.q.qsize()}")

    def set_prefilter(self, spec):
        """Change the prefilter live (no stream reopen)."""
        self.prefilter = spec or "off"
        h = design_prefilter(self.prefilter)
        self.filt = _StreamFIR(h) if h is not None else None
        self.on_status(f"SSTV prefilter: {self.prefilter}")

    def _save_rec(self):
        self._rec_done = True
        try:
            import wave
            data = np.concatenate(self._rec)
            pcm = np.clip(data * 32767.0, -32768, 32767).astype("<i2")
            with wave.open(self.rec_path, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
                w.writeframes(pcm.tobytes())
            self.on_err(f"SSTV radio debug audio saved: {self.rec_path} ({len(data)/48000:.1f}s)")
        except Exception as e:
            self.on_err(f"SSTV radio debug audio save failed: {e!r}")
        self._rec = None

    def _open(self, sd, dev):
        """Open the input stream, trying 48k then the device default. Returns the opened stream."""
        try:
            self.sr = 48000
            return sd.InputStream(device=dev, samplerate=48000, channels=1,
                                  dtype="float32", blocksize=4800, callback=self._cb)
        except Exception:
            info = sd.query_devices(dev)
            self.sr = int(round(info.get("default_samplerate", 48000))) or 48000
            return sd.InputStream(device=dev, samplerate=self.sr, channels=1,
                                  dtype="float32", blocksize=0, callback=self._cb)

    def start(self):
        import sounddevice as sd, time as _t
        dev, name = find_audio_in(self.device_name)
        # CoreAudio can reject a reopen that follows a close too quickly (PaErrorCode -9986 /
        # AUHAL -10851), so settle and retry rather than failing the whole capture.
        last = None
        for attempt in range(5):
            try:
                self.stream = self._open(sd, dev)
                self.stream.start()
                break
            except Exception as e:
                last = e
                try:
                    if self.stream:
                        self.stream.close()
                except Exception:
                    pass
                self.stream = None
                _t.sleep(0.5)                 # let the device finish releasing, then retry
        if self.stream is None:
            raise last
        self.running = True
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()
        self.on_status(f"SSTV audio from {name}" + ("" if self.sr == 48000 else f" ({self.sr}->48k)"))
        return name

    def stop(self):
        self.running = False
        try:
            if self.stream:
                self.stream.stop(); self.stream.close()
        except Exception:
            pass
        self.stream = None
