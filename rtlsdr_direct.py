"""RTL-SDR dongles through librtlsdr directly (AuRX by GM0OTB).

Same interface as AuRX's other sources: rate, name, set_center, set_gain, set_ppm,
gain_reduction, read, close. The library comes from the pyrtlsdrlib package (Windows: a
librtlsdr DLL with libusb built in), or Homebrew / the system on macOS and Linux.
On Windows the dongle needs the WinUSB driver (install it once with Zadig).

Nooelec NESDR dongles (SMArt v4/v5, SMArTee, Mini, XTR) are RTL-SDRs that say "Nooelec" /
"NESDR ..." in their USB strings: they are listed by model, "model=nesdr" picks the first one,
and the bias tee (SMArt v5, SMArTee, RTL-SDR Blog v3/v4) can be switched from AuRX.
"""
import ctypes as C
import collections
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

TUNERS = {1: "E4000", 2: "FC0012", 3: "FC0013", 4: "FC2580", 5: "R820T", 6: "R828D"}
ReadCb = C.CFUNCTYPE(None, C.POINTER(C.c_ubyte), C.c_uint32, C.c_void_p)

_LIB = None
_LIB_ERR = None


def _lib_paths():
    out = []
    try:
        import importlib.util
        spec = importlib.util.find_spec("pyrtlsdrlib")
        if spec and spec.submodule_search_locations:
            d = Path(list(spec.submodule_search_locations)[0]) / "lib"
            if sys.platform == "win32":
                out.append(str(d / "librtlsdr_w64_static.dll"))
            elif sys.platform == "darwin":
                out.append(str(d / "librtlsdr.dylib"))          # Intel only; Apple Silicon uses Homebrew's
            else:
                out.append(str(d / "librtlsdr.so.0"))
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    if sys.platform == "win32":
        out += [str(here / "rtlsdr.dll"), "rtlsdr.dll", "librtlsdr.dll"]
    elif sys.platform == "darwin":
        out += ["/opt/homebrew/lib/librtlsdr.dylib", "/usr/local/lib/librtlsdr.dylib", "librtlsdr.dylib"]
    else:
        out += ["librtlsdr.so.0", "librtlsdr.so"]
    return out


def lib():
    global _LIB, _LIB_ERR
    if _LIB is not None:
        return _LIB
    err = None
    for p in _lib_paths():
        if os.path.isabs(p) and not os.path.isfile(p):
            continue
        try:
            L = C.CDLL(p)
            break
        except OSError as e:
            err = e
    else:
        _LIB_ERR = f"librtlsdr not found ({err or 'not installed'})"
        raise RuntimeError(_LIB_ERR)
    vp = C.c_void_p
    L.rtlsdr_get_device_count.restype = C.c_uint32
    L.rtlsdr_get_device_name.argtypes = [C.c_uint32]
    L.rtlsdr_get_device_name.restype = C.c_char_p
    L.rtlsdr_get_device_usb_strings.argtypes = [C.c_uint32, C.c_char_p, C.c_char_p, C.c_char_p]
    L.rtlsdr_open.argtypes = [C.POINTER(vp), C.c_uint32]
    L.rtlsdr_close.argtypes = [vp]
    L.rtlsdr_set_center_freq.argtypes = [vp, C.c_uint32]
    L.rtlsdr_set_freq_correction.argtypes = [vp, C.c_int]
    L.rtlsdr_get_tuner_type.argtypes = [vp]
    L.rtlsdr_get_tuner_gains.argtypes = [vp, C.POINTER(C.c_int)]
    L.rtlsdr_set_tuner_gain_mode.argtypes = [vp, C.c_int]
    L.rtlsdr_set_tuner_gain.argtypes = [vp, C.c_int]
    L.rtlsdr_get_tuner_gain.argtypes = [vp]
    L.rtlsdr_set_agc_mode.argtypes = [vp, C.c_int]
    L.rtlsdr_set_sample_rate.argtypes = [vp, C.c_uint32]
    L.rtlsdr_get_sample_rate.argtypes = [vp]
    L.rtlsdr_get_sample_rate.restype = C.c_uint32
    L.rtlsdr_reset_buffer.argtypes = [vp]
    L.rtlsdr_read_async.argtypes = [vp, ReadCb, vp, C.c_uint32, C.c_uint32]
    L.rtlsdr_cancel_async.argtypes = [vp]
    if hasattr(L, "rtlsdr_set_bias_tee"):               # librtlsdr 0.6+
        L.rtlsdr_set_bias_tee.argtypes = [vp, C.c_int]
    _LIB = L
    return L


def available():
    try:
        lib()
        return True
    except Exception:
        return False


def is_nesdr(maker, product):
    return "nooelec" in maker.lower() or "nesdr" in product.lower()


def enumerate_devices():
    """[{index, serial, label, maker, product, nesdr}] for every RTL-SDR on USB (an open one may show no strings)."""
    L = lib()
    out = []
    for i in range(L.rtlsdr_get_device_count()):
        m, p, s = C.create_string_buffer(256), C.create_string_buffer(256), C.create_string_buffer(256)
        serial = maker = product = ""
        if L.rtlsdr_get_device_usb_strings(i, m, p, s) == 0:
            serial = s.value.decode(errors="replace").strip()
            maker = m.value.decode(errors="replace").strip()
            product = p.value.decode(errors="replace").strip()
        name = (L.rtlsdr_get_device_name(i) or b"").decode(errors="replace")
        nes = is_nesdr(maker, product)
        if nes:
            label = "Nooelec " + (product if "nesdr" in product.lower() else "NESDR " + product).strip()
        else:
            label = "RTL-SDR " + (product or name)
        label = " ".join(x for x in (label.strip(), serial) if x)
        out.append({"index": i, "serial": serial, "label": label, "maker": maker, "product": product, "nesdr": nes})
    return out


class RTLSDRSource:
    def __init__(self, cfg, serial="", index=0, rate=960_000.0, log=print, model=""):
        self.log = log
        L = self.L = lib()
        devs = enumerate_devices()
        if not devs:
            raise RuntimeError("no RTL-SDR found (plugged in? on Windows, install the WinUSB driver with Zadig)")
        pick = next((d["index"] for d in devs if serial and d["serial"] == serial), None)
        if pick is None and model == "nesdr":
            pick = next((d["index"] for d in devs if d["nesdr"]), None)
            if pick is None:
                log("no Nooelec NESDR found; using the first RTL-SDR")
        if pick is None:
            pick = index if index < len(devs) else 0
            if serial:
                log(f"RTL-SDR serial {serial} not found; using {devs[pick]['label']}")
        self.dev = C.c_void_p()
        rc = L.rtlsdr_open(C.byref(self.dev), pick)
        if rc != 0 or not self.dev:
            raise RuntimeError(f"could not open the RTL-SDR (error {rc}): in use by another program, "
                               "or (Windows) the WinUSB driver is not installed - run Zadig")
        self.serial = devs[pick]["serial"]
        self.nesdr = devs[pick]["nesdr"]
        tuner = TUNERS.get(L.rtlsdr_get_tuner_type(self.dev), "")
        base = ("Nooelec " + (devs[pick]["product"] or "NESDR")) if self.nesdr else "RTL-SDR"
        self.name = base + (f" ({tuner})" if tuner else "") + (f" · {self.serial}" if self.serial else "")
        self._bias = False
        self.args = "driver=rtlsdr" + (f",serial={self.serial}" if self.serial else f",index={pick}")
        rc = L.rtlsdr_set_sample_rate(self.dev, int(rate))
        self.rate = float(L.rtlsdr_get_sample_rate(self.dev) or rate)
        if rc != 0 or abs(self.rate - rate) > 1:
            self.close()
            raise RuntimeError(f"the RTL-SDR refused {rate / 1e3:.0f} kS/s")
        self.want_rate = self.rate
        n = L.rtlsdr_get_tuner_gains(self.dev, None)
        arr = (C.c_int * max(n, 1))()
        L.rtlsdr_get_tuner_gains(self.dev, arr)
        self.gains = sorted(arr[i] for i in range(max(n, 0))) or [0]       # tenths of a dB
        self._manual_gain = None
        self._ppm = 0
        self._center = float(cfg.get("freq", 100e6) - cfg.get("offset", 200e3))
        self.set_center(self._center)
        self.set_ppm(cfg.get("ppm", 0.0))
        self.set_gain(bool(cfg.get("agc", True)), float(cfg.get("gain", 40)))
        self.set_bias(bool(cfg.get("bias_tee", False)))
        L.rtlsdr_reset_buffer(self.dev)
        self.q = collections.deque(maxlen=128)
        self.ev = threading.Event()
        self.dropped = 0
        self._cb = ReadCb(self._on_data)
        self._stop = False
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()
        log(f"{self.name} streaming at {self.rate / 1e3:.0f} kS/s; gains {self.gains[0] / 10:g}-{self.gains[-1] / 10:g} dB")

    # ---- streaming (librtlsdr calls back from its own thread)
    def _pump(self):
        try:
            self.L.rtlsdr_read_async(self.dev, self._cb, None, 12, 65536)
        except Exception as e:
            self.log(f"RTL-SDR stream stopped: {e}")
        self.ev.set()

    def _on_data(self, buf, n, ctx):
        try:
            if len(self.q) == self.q.maxlen:
                self.dropped += 1
            self.q.append(np.ctypeslib.as_array(buf, shape=(n,)).copy())
            self.ev.set()
        except Exception:
            pass

    def read(self):
        if not self.q:
            self.ev.clear()
            if not self.q:
                self.ev.wait(1.0)
        if not self.q:
            if self._stop or not self.thread.is_alive():
                raise RuntimeError("the RTL-SDR stopped sending samples (unplugged?)")
            return None
        parts = []
        while self.q and len(parts) < 4:
            parts.append(self.q.popleft())
        u = np.concatenate(parts) if len(parts) > 1 else parts[0]
        f = u.astype(np.float32) - 127.4
        return ((f[0::2] + 1j * f[1::2]) * (1 / 128.0)).astype(np.complex64)

    # ---- control
    def set_center(self, f):
        self._center = float(f)
        rc = self.L.rtlsdr_set_center_freq(self.dev, int(round(f)))
        if rc != 0:
            self.log(f"RTL-SDR could not tune to {f / 1e6:.4f} MHz (outside the tuner's range?)")

    def set_ppm(self, ppm):
        p = int(round(float(ppm)))
        if p != self._ppm:
            if self.L.rtlsdr_set_freq_correction(self.dev, p) == 0:
                self._ppm = p

    def set_gain(self, agc, gain):
        """`gain` is 0..60 in AuRX: spread over the tuner's gain steps."""
        if agc:
            self.L.rtlsdr_set_tuner_gain_mode(self.dev, 0)
            self._manual_gain = None
        else:
            want = self.gains[0] + (self.gains[-1] - self.gains[0]) * max(0.0, min(60.0, float(gain))) / 60.0
            g = min(self.gains, key=lambda x: abs(x - want))
            self.L.rtlsdr_set_tuner_gain_mode(self.dev, 1)
            self.L.rtlsdr_set_tuner_gain(self.dev, g)
            self._manual_gain = g

    def set_bias(self, on):
        """Bias tee: about 4.5 V on the antenna socket for an LNA or active antenna (when the dongle has one)."""
        on = bool(on)
        if not hasattr(self.L, "rtlsdr_set_bias_tee") or not self.dev:
            if on:
                self.log("this RTL-SDR library cannot switch a bias tee")
            return False
        if on == self._bias:
            return True
        if self.L.rtlsdr_set_bias_tee(self.dev, 1 if on else 0) != 0:
            self.log("this dongle has no switchable bias tee")
            return False
        self._bias = on
        self.log(f"bias tee {'ON (antenna socket powered)' if on else 'off'}")
        return True

    def gain_reduction(self):
        """dB below the tuner's maximum gain, for the S-meter (unknown under AGC: 0)."""
        if self._manual_gain is None:
            return 0.0
        return (self.gains[-1] - self._manual_gain) / 10.0

    def close(self, release=True):
        dev, self.dev = getattr(self, "dev", None), None
        if not dev:
            return
        self._stop = True
        if getattr(self, "_bias", False) and hasattr(self.L, "rtlsdr_set_bias_tee"):
            try:
                self.L.rtlsdr_set_bias_tee(dev, 0)          # never leave the antenna socket powered
            except Exception:
                pass
        try:
            self.L.rtlsdr_cancel_async(dev)
        except Exception:
            pass
        t = getattr(self, "thread", None)
        if t is not None:
            t.join(2.0)
        try:
            self.L.rtlsdr_close(dev)
        except Exception:
            pass
