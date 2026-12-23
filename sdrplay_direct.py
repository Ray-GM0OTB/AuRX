"""Direct SDRplay API 3.x receiver (AuRX by GM0OTB).

Used when SoapySDR has no SDRplay module (e.g. on Windows, where no prebuilt
SoapySDRPlay3 exists). Talks to sdrplay_api.dll / libsdrplay_api through ctypes.
Only the leading, version-stable parts of the API structures are touched:
  DeviceT, DevParamsT.ppm/fsFreq, RxChannelParamsT.tunerParams/ctrlParams.
"""
import ctypes as C
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- API constants
Success = 0
Tuner_A = 1
RspDuoMode_Single_Tuner = 1
IF_Zero = 0
LO_Auto = 1
AGC_DISABLE, AGC_50HZ = 0, 2

Update_Dev_Fs = 0x00000001
Update_Dev_Ppm = 0x00000002
Update_Tuner_Gr = 0x00008000
Update_Tuner_Frf = 0x00020000
Update_Tuner_BwType = 0x00040000
Update_Tuner_IfType = 0x00080000
Update_Ctrl_Agc = 0x01000000
Update_Ctrl_OverloadMsgAck = 0x04000000
Update_Ctrl_DCoffsetIQimbalance = 0x08000000
Update_Ext1_None = 0

Event_GainChange, Event_PowerOverloadChange, Event_DeviceRemoved = 0, 1, 2
Overload_Detected = 0

HW_NAMES = {1: "RSP1", 2: "RSP2", 3: "RSPduo", 4: "RSPdx", 6: "RSP1B", 7: "RSPdx-R2", 255: "RSP1A"}
BW_KHZ = [200, 300, 600, 1536, 5000, 6000, 7000, 8000]


class DeviceT(C.Structure):
    _fields_ = [("SerNo", C.c_char * 64), ("hwVer", C.c_ubyte), ("tuner", C.c_int), ("rspDuoMode", C.c_int),
                ("valid", C.c_ubyte), ("rspDuoSampleFreq", C.c_double), ("dev", C.c_void_p)]


class FsFreqT(C.Structure):
    _fields_ = [("fsHz", C.c_double), ("syncUpdate", C.c_ubyte), ("reCal", C.c_ubyte)]


class DevParamsT(C.Structure):          # leading part only
    _fields_ = [("ppm", C.c_double), ("fsFreq", FsFreqT)]


class GainValuesT(C.Structure):
    _fields_ = [("curr", C.c_float), ("max", C.c_float), ("min", C.c_float)]


class GainT(C.Structure):
    _fields_ = [("gRdB", C.c_int), ("LNAstate", C.c_ubyte), ("syncUpdate", C.c_ubyte), ("minGr", C.c_int),
                ("gainVals", GainValuesT)]


class RfFreqT(C.Structure):
    _fields_ = [("rfHz", C.c_double), ("syncUpdate", C.c_ubyte)]


class DcOffsetTunerT(C.Structure):
    _fields_ = [("dcCal", C.c_ubyte), ("speedUp", C.c_ubyte), ("trackTime", C.c_int), ("refreshRateTime", C.c_int)]


class TunerParamsT(C.Structure):
    _fields_ = [("bwType", C.c_int), ("ifType", C.c_int), ("loMode", C.c_int), ("gain", GainT),
                ("rfFreq", RfFreqT), ("dcOffsetTuner", DcOffsetTunerT)]


class DcOffsetT(C.Structure):
    _fields_ = [("DCenable", C.c_ubyte), ("IQenable", C.c_ubyte)]


class DecimationT(C.Structure):
    _fields_ = [("enable", C.c_ubyte), ("decimationFactor", C.c_ubyte), ("wideBandSignal", C.c_ubyte)]


class AgcT(C.Structure):
    _fields_ = [("enable", C.c_int), ("setPoint_dBfs", C.c_int), ("attack_ms", C.c_ushort), ("decay_ms", C.c_ushort),
                ("decay_delay_ms", C.c_ushort), ("decay_threshold_dB", C.c_ushort), ("syncUpdate", C.c_int)]


class ControlParamsT(C.Structure):
    _fields_ = [("dcOffset", DcOffsetT), ("decimation", DecimationT), ("agc", AgcT), ("adsbMode", C.c_int)]


class RxChannelParamsT(C.Structure):     # leading part only
    _fields_ = [("tunerParams", TunerParamsT), ("ctrlParams", ControlParamsT)]


class DeviceParamsT(C.Structure):
    _fields_ = [("devParams", C.POINTER(DevParamsT)), ("rxChannelA", C.POINTER(RxChannelParamsT)),
                ("rxChannelB", C.POINTER(RxChannelParamsT))]


class GainCbParamT(C.Structure):
    _fields_ = [("gRdB", C.c_uint), ("lnaGRdB", C.c_uint), ("currGain", C.c_double)]


class PowerOverloadCbParamT(C.Structure):
    _fields_ = [("powerOverloadChangeType", C.c_int)]


class EventParamsT(C.Union):
    _fields_ = [("gainParams", GainCbParamT), ("powerOverloadParams", PowerOverloadCbParamT), ("pad", C.c_ubyte * 64)]


StreamCb = C.CFUNCTYPE(None, C.POINTER(C.c_short), C.POINTER(C.c_short), C.c_void_p, C.c_uint, C.c_uint, C.c_void_p)
EventCb = C.CFUNCTYPE(None, C.c_int, C.c_int, C.POINTER(EventParamsT), C.c_void_p)


class CallbackFnsT(C.Structure):
    _fields_ = [("StreamACbFn", StreamCb), ("StreamBCbFn", StreamCb), ("EventCbFn", EventCb)]


# ---------------------------------------------------------------- library
_LIB = None
_OPEN = 0
_LIB_LOCK = threading.Lock()


def _lib_paths():
    if sys.platform == "win32":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        return [str(Path(pf, "SDRplay", "API", "x64", "sdrplay_api.dll")), "sdrplay_api.dll"]
    if sys.platform == "darwin":
        return ["/usr/local/lib/libsdrplay_api.so.3", "/usr/local/lib/libsdrplay_api.dylib", "libsdrplay_api.so.3"]
    return ["/usr/local/lib/libsdrplay_api.so.3", "libsdrplay_api.so.3", "libsdrplay_api.so"]


def available():
    return any(os.path.isfile(p) for p in _lib_paths() if os.path.isabs(p))


def lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    err = None
    for p in _lib_paths():
        try:
            if sys.platform == "win32" and os.path.isabs(p):
                try:
                    os.add_dll_directory(os.path.dirname(p))
                except (OSError, AttributeError):
                    pass
            L = C.CDLL(p)
            break
        except OSError as e:
            err = e
    else:
        raise RuntimeError(f"SDRplay API not found ({err}). Install it from https://www.sdrplay.com/api/")
    for name in ("sdrplay_api_Open", "sdrplay_api_Close", "sdrplay_api_LockDeviceApi", "sdrplay_api_UnlockDeviceApi"):
        getattr(L, name).restype = C.c_int
    L.sdrplay_api_ApiVersion.argtypes = [C.POINTER(C.c_float)]
    L.sdrplay_api_ApiVersion.restype = C.c_int
    L.sdrplay_api_GetDevices.argtypes = [C.POINTER(DeviceT), C.POINTER(C.c_uint), C.c_uint]
    L.sdrplay_api_GetDevices.restype = C.c_int
    L.sdrplay_api_SelectDevice.argtypes = [C.POINTER(DeviceT)]
    L.sdrplay_api_SelectDevice.restype = C.c_int
    L.sdrplay_api_ReleaseDevice.argtypes = [C.POINTER(DeviceT)]
    L.sdrplay_api_ReleaseDevice.restype = C.c_int
    L.sdrplay_api_GetDeviceParams.argtypes = [C.c_void_p, C.POINTER(C.POINTER(DeviceParamsT))]
    L.sdrplay_api_GetDeviceParams.restype = C.c_int
    L.sdrplay_api_Init.argtypes = [C.c_void_p, C.POINTER(CallbackFnsT), C.c_void_p]
    L.sdrplay_api_Init.restype = C.c_int
    L.sdrplay_api_Uninit.argtypes = [C.c_void_p]
    L.sdrplay_api_Uninit.restype = C.c_int
    L.sdrplay_api_Update.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
    L.sdrplay_api_Update.restype = C.c_int
    L.sdrplay_api_GetErrorString.argtypes = [C.c_int]
    L.sdrplay_api_GetErrorString.restype = C.c_char_p
    _LIB = L
    return L


def _err(L, rc):
    try:
        return (L.sdrplay_api_GetErrorString(rc) or b"").decode(errors="replace") or f"error {rc}"
    except Exception:
        return f"error {rc}"


def _open():
    global _OPEN
    L = lib()
    with _LIB_LOCK:
        if _OPEN == 0:
            rc = L.sdrplay_api_Open()
            if rc != Success:
                raise RuntimeError("SDRplay API service not running (" + _err(L, rc) + "). "
                                   "Restart the PC or the 'SDRplay API Service' in Windows Services.")
        _OPEN += 1
    return L


def _close():
    global _OPEN
    with _LIB_LOCK:
        _OPEN -= 1
        if _OPEN == 0 and _LIB is not None:
            _LIB.sdrplay_api_Close()


def api_version():
    L = _open()
    try:
        v = C.c_float(0)
        L.sdrplay_api_ApiVersion(C.byref(v))
        return round(v.value, 2)
    finally:
        _close()


def enumerate_devices():
    """[{serial, hw, name}] for every RSP the API service can see (not in use by another app)."""
    L = _open()
    try:
        devs = (DeviceT * 16)()
        n = C.c_uint(0)
        L.sdrplay_api_LockDeviceApi()
        try:
            rc = L.sdrplay_api_GetDevices(devs, C.byref(n), 16)
        finally:
            L.sdrplay_api_UnlockDeviceApi()
        if rc != Success:
            raise RuntimeError("GetDevices: " + _err(L, rc))
        out = []
        for i in range(n.value):
            d = devs[i]
            out.append({"serial": d.SerNo.decode(errors="replace"), "hw": d.hwVer,
                        "name": HW_NAMES.get(d.hwVer, f"RSP (hw {d.hwVer})")})
        return out
    finally:
        _close()


class SDRplayDirect:
    """Same interface as AuRX's SoapySource: rate, name, set_center, set_gain, set_ppm,
    gain_reduction, read, close."""

    def __init__(self, cfg, serial="", rate=768_000.0, log=print, lna_reduction=None):
        self.log = log
        self.lna_reduction = lna_reduction
        L = self.L = _open()
        self._opened = True
        # ring buffer the API callback copies into (memmove only - no Python objects per packet)
        self.ring_n = 1 << 23                    # 8 M samples: about 0.8 s even at 10 MS/s
        self.ri = np.zeros(self.ring_n, np.int16)
        self.rq = np.zeros(self.ring_n, np.int16)
        self._ri_p = self.ri.ctypes.data
        self._rq_p = self.rq.ctypes.data
        self.w = 0                               # total samples written
        self.r = 0                               # total samples read
        self.ev = threading.Event()
        self.removed = False
        self._first = True
        self._gr = 0.0
        self._lna = 0
        self.dropped = 0
        try:
            devs = (DeviceT * 16)()
            n = C.c_uint(0)
            L.sdrplay_api_LockDeviceApi()
            try:
                rc = L.sdrplay_api_GetDevices(devs, C.byref(n), 16)
                if rc != Success:
                    raise RuntimeError("GetDevices: " + _err(L, rc))
                pick = None
                for i in range(n.value):
                    if not serial or devs[i].SerNo.decode(errors="replace") == serial:
                        pick = i
                        break
                if pick is None:
                    raise RuntimeError("no SDRplay receiver found (unplugged, or in use by another program?)")
                self.devt = DeviceT()
                C.pointer(self.devt)[0] = devs[pick]
                if self.devt.hwVer == 3:                      # RSPduo: use tuner A on its own
                    self.devt.tuner = Tuner_A
                    self.devt.rspDuoMode = RspDuoMode_Single_Tuner
                    self.devt.rspDuoSampleFreq = 0.0
                rc = L.sdrplay_api_SelectDevice(C.byref(self.devt))
                if rc != Success:
                    raise RuntimeError("SelectDevice: " + _err(L, rc))
            finally:
                L.sdrplay_api_UnlockDeviceApi()
            self.hw = self.devt.hwVer
            self.serial = self.devt.SerNo.decode(errors="replace")
            self.name = f"SDRplay {HW_NAMES.get(self.hw, 'RSP')}"
            self.args = f"driver=sdrplay_api,serial={self.serial}"
            self.dev = self.devt.dev
            p = C.POINTER(DeviceParamsT)()
            rc = L.sdrplay_api_GetDeviceParams(self.dev, C.byref(p))
            if rc != Success or not p:
                raise RuntimeError("GetDeviceParams: " + _err(L, rc))
            self.params = p.contents
            dp = self.params.devParams.contents
            ch = self.params.rxChannelA.contents
            # The RSP's ADC runs at 2 MHz or more; lower output rates use the API's own
            # decimation (zero-IF), so Python only handles e.g. 768 kS/s instead of 3 MS/s.
            self.rate = float(rate)
            self.want_rate = self.rate
            dec = 1
            while self.rate * dec < 2_000_000 and dec < 32:
                dec *= 2
            dp.fsFreq.fsHz = self.rate * dec
            dp.ppm = float(cfg.get("ppm", 0.0))
            tp = ch.tunerParams
            want_bw = float(cfg.get("if_bw") or 0)
            if want_bw:                             # AuRX asks for what the span needs (up to the 8 MHz filter)
                tp.bwType = next((b for b in BW_KHZ if b * 1000 >= want_bw), BW_KHZ[-1])
            else:
                tp.bwType = 5000 if self.rate > 2_400_000 else (1536 if self.rate >= 1_400_000 else (600 if self.rate >= 700_000 else 300))
            tp.ifType = IF_Zero
            tp.loMode = LO_Auto
            tp.rfFreq.rfHz = float(cfg.get("freq", 100e6) - cfg.get("offset", 200e3))
            ch.ctrlParams.decimation.enable = 1 if dec > 1 else 0
            ch.ctrlParams.decimation.decimationFactor = dec if dec > 1 else 1
            ch.ctrlParams.decimation.wideBandSignal = 0
            ch.ctrlParams.dcOffset.DCenable = 1 if cfg.get("dc_correct", True) else 0
            ch.ctrlParams.dcOffset.IQenable = 1 if cfg.get("iq_correct", True) else 0
            self._apply_gain_fields(bool(cfg.get("agc", True)), float(cfg.get("gain", 40)))
            self._center = tp.rfFreq.rfHz
            self._cbs = CallbackFnsT(StreamCb(self._on_stream), StreamCb(self._on_stream_b), EventCb(self._on_event))
            rc = L.sdrplay_api_Init(self.dev, C.byref(self._cbs), None)
            if rc != Success:
                raise RuntimeError("Init: " + _err(L, rc))
            self._inited = True
            self.log(f"{self.name} (serial {self.serial}) streaming at {self.rate/1e3:.0f} kS/s via the SDRplay API"
                     + (f" (ADC {self.rate*dec/1e6:.3f} MHz, decimation {dec})" if dec > 1 else ""))
            self._drop_log = (time.time(), 0)
        except Exception:
            self._teardown()
            raise

    # -------------------------------------------------- callbacks (API thread)
    def _on_stream(self, xi, xq, params, n, reset, ctx):
        try:
            if n == 0:
                return
            if self.w + n - self.r > self.ring_n:         # reader too slow: drop this packet
                self.dropped += n
                return
            pos = self.w % self.ring_n
            k = min(n, self.ring_n - pos)
            C.memmove(self._ri_p + 2 * pos, xi, 2 * k)
            C.memmove(self._rq_p + 2 * pos, xq, 2 * k)
            if k < n:
                C.memmove(self._ri_p, C.cast(xi, C.c_void_p).value + 2 * k, 2 * (n - k))
                C.memmove(self._rq_p, C.cast(xq, C.c_void_p).value + 2 * k, 2 * (n - k))
            self.w += n
            if self.w - self.r >= 8192:
                self.ev.set()
        except Exception:
            pass

    def _on_stream_b(self, xi, xq, params, n, reset, ctx):
        pass

    def _on_event(self, ev, tuner, params, ctx):
        try:
            if ev == Event_GainChange and params:
                g = params.contents.gainParams
                self._gr = float(g.gRdB) + float(g.lnaGRdB)
            elif ev == Event_PowerOverloadChange and self.dev:
                # must be acknowledged, or the API stops sending overload events
                threading.Thread(target=lambda: self.L.sdrplay_api_Update(
                    self.dev, Tuner_A, Update_Ctrl_OverloadMsgAck, Update_Ext1_None), daemon=True).start()
            elif ev == Event_DeviceRemoved:
                self.log("SDRplay receiver removed")
                self.removed = True
                self.ev.set()
        except Exception:
            pass

    # -------------------------------------------------- controls
    def _update(self, reason):
        if not getattr(self, "_inited", False):
            return
        rc = self.L.sdrplay_api_Update(self.dev, Tuner_A, reason, Update_Ext1_None)
        if rc != Success:
            self.log(f"SDRplay update {reason:#x}: {_err(self.L, rc)}")

    def set_center(self, f):
        self.params.rxChannelA.contents.tunerParams.rfFreq.rfHz = float(f)
        self._center = float(f)
        self._update(Update_Tuner_Frf)

    def set_iq_correct(self, dc, iq):
        """Live toggle of the RSP's hardware DC-offset and I/Q-imbalance correction."""
        ch = self.params.rxChannelA.contents
        ch.ctrlParams.dcOffset.DCenable = 1 if dc else 0
        ch.ctrlParams.dcOffset.IQenable = 1 if iq else 0
        self._update(Update_Ctrl_DCoffsetIQimbalance)

    def _apply_gain_fields(self, agc, gain):
        g = max(0.0, min(60.0, float(gain)))
        ch = self.params.rxChannelA.contents
        lna = int(round((60 - g) / 60 * 6))                # 0 (max gain) .. 6
        ch.tunerParams.gain.LNAstate = lna
        self._lna = lna
        if agc:
            ch.ctrlParams.agc.enable = AGC_50HZ
            ch.ctrlParams.agc.setPoint_dBfs = -30
        else:
            ch.ctrlParams.agc.enable = AGC_DISABLE
            ch.tunerParams.gain.gRdB = int(round(59 - g / 60 * 39))     # 20..59 dB
        ch.tunerParams.gain.minGr = 0
        self._gr = float(ch.tunerParams.gain.gRdB)

    def set_gain(self, agc, gain):
        self._apply_gain_fields(bool(agc), gain)
        self._update(Update_Ctrl_Agc)
        self._update(Update_Tuner_Gr)

    def set_ppm(self, ppm):
        self.params.devParams.contents.ppm = float(ppm)
        self._update(Update_Dev_Ppm)

    def gain_reduction(self):
        """IF gain reduction + LNA reduction (dB), for the S-meter."""
        try:
            ifgr = float(self.params.rxChannelA.contents.tunerParams.gain.gRdB)
        except Exception:
            ifgr = self._gr
        lna = self.lna_reduction(self._center, self._lna) if self.lna_reduction else 0.0
        return ifgr + lna

    def read(self):
        if self._first:                      # drop the backlog from while the receiver was starting
            self._first = False
            self.r = self.w
            self.dropped = 0
            self._drop_log = (time.time(), 0)
        t, d = getattr(self, "_drop_log", (0, 0))
        if self.dropped != d and time.time() - t > 10:
            self.log(f"SDRplay: {self.dropped - d} samples dropped (computer too busy?)")
            self._drop_log = (time.time(), self.dropped)
        if self.w - self.r < 8192:
            self.ev.clear()
            if self.w - self.r < 8192:
                self.ev.wait(1.0)
        if self.removed:
            raise RuntimeError("SDRplay receiver was unplugged")
        n = min(self.w - self.r, 1 << 17)
        if n <= 0:
            return None
        pos = self.r % self.ring_n
        idx = (pos + np.arange(n)) % self.ring_n if pos + n > self.ring_n else slice(pos, pos + n)
        z = np.empty(n, np.complex64)
        z.real = self.ri[idx]
        z.imag = self.rq[idx]
        z *= 1 / 32768.0
        self.r += n
        return z

    def _teardown(self):
        L = self.L
        if getattr(self, "_inited", False):
            self._inited = False
            try:
                L.sdrplay_api_Uninit(self.dev)
            except Exception:
                pass
        if getattr(self, "devt", None) is not None and getattr(self, "dev", None):
            try:
                L.sdrplay_api_LockDeviceApi()
                L.sdrplay_api_ReleaseDevice(C.byref(self.devt))
                L.sdrplay_api_UnlockDeviceApi()
            except Exception:
                pass
            self.dev = None
        if getattr(self, "_opened", False):
            self._opened = False
            _close()

    def close(self, release=True):
        self._teardown()
        self.log("SDRplay receiver released")


if __name__ == "__main__":
    # quick check:  python sdrplay_direct.py   (lists receivers, streams 2 s from the first)
    print("API version", api_version())
    devs = enumerate_devices()
    print("receivers:", devs)
    if devs:
        s = SDRplayDirect({"freq": 100e6, "offset": 200e3, "agc": True, "gain": 40}, devs[0]["serial"])
        t0, n = time.time(), 0
        while time.time() - t0 < 2:
            x = s.read()
            if x is not None:
                n += len(x)
        print(f"got {n} samples in 2 s ({n/2/1e3:.0f} kS/s), dropped {s.dropped}, "
              f"rms {float(np.sqrt(np.mean(np.abs(x)**2))) if x is not None else 0:.4f}, gr {s.gain_reduction():.1f} dB")
        s.close()
