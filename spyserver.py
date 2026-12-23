"""
spyserver.py - SpyServer network client for AuRX (by GM0OTB).

Connects to a remote Airspy / Airspy HF+ / RTL-SDR shared with Airspy's SpyServer (the
"SpyServer Network": https://airspy.com/directory/) and streams its IQ into AuRX like a local SDR.

Protocol: SpyServer 2.0 (Youssef Touil, Airspy), little-endian:
  client -> server  command  {u32 type, u32 body size} + body
                    HELLO     body = u32 protocol version + client name
                    SET       body = u32 setting + u32 value
  server -> client  message  {u32 protocol id, u32 type (low 16 bits; high 16 = gain in dB),
                              u32 stream type, u32 sequence, u32 body size} + body
                    DEVICE_INFO, CLIENT_SYNC, UINT8/INT16/FLOAT IQ ...

The server offers its maximum rate halved n times (e.g. Airspy 10 MS/s -> 625 kS/s, RTL-SDR 2.4 MS/s
-> 300 kS/s). AuRX's demodulator needs a multiple of 48 kHz, so other rates go through a windowed-
sinc resampler here.
"""
import collections
import json
import math
import socket
import ssl
import struct
import threading
import time
import urllib.request

import numpy as np

PROTOCOL_VERSION = (2 << 24) | (0 << 16) | 1700
DIRECTORY_URL = "https://airspy.com/directory/status.json"

CMD_HELLO, CMD_SET = 0, 2
SET_STREAMING_MODE, SET_STREAMING_ENABLED, SET_GAIN = 0, 1, 2
SET_IQ_FORMAT, SET_IQ_FREQUENCY, SET_IQ_DECIMATION, SET_IQ_DIGITAL_GAIN = 100, 101, 102, 103
MODE_IQ_ONLY = 1
FMT_UINT8, FMT_INT16, FMT_FLOAT = 1, 2, 4
MSG_DEVICE_INFO, MSG_CLIENT_SYNC, MSG_PONG = 0, 1, 2
MSG_UINT8_IQ, MSG_INT16_IQ, MSG_INT24_IQ, MSG_FLOAT_IQ = 100, 101, 102, 103
DEVICE_NAMES = {1: "Airspy", 2: "Airspy HF+", 3: "RTL-SDR"}
HDR = struct.Struct("<5I")
DEV_INFO = struct.Struct("<12I")
SYNC = struct.Struct("<9I")
AUDIO_RATE = 48000


def aurx_rate(fs):
    """Largest multiple of 48 kHz at or below fs that AuRX's demodulator decimates nicely
    (its last decimation stage must be 3, 4 or 5)."""
    for total in range(int(fs // AUDIO_RATE), 0, -1):
        if total <= 5 or any(total % k == 0 for k in (4, 5, 3)):
            return float(total * AUDIO_RATE)
    return float(AUDIO_RATE)


class Resampler:
    """Streaming complex resampler, fs_in -> fs_out: 32-tap windowed sinc, 256 fractional phases."""
    TAPS, PHASES = 32, 256

    def __init__(self, fs_in, fs_out):
        self.step = fs_in / fs_out
        cut = 0.5 * min(1.0, 1.0 / self.step) * 0.92          # anti-alias below the lower Nyquist
        K, P = self.TAPS, self.PHASES
        j = np.arange(-K // 2 + 1, K // 2 + 1)                 # -15 .. 16
        fr = np.arange(P + 1)[:, None] / P
        t = j[None, :] - fr
        h = 2 * cut * np.sinc(2 * cut * t) * (0.42 + 0.5 * np.cos(np.pi * t / (K / 2)) + 0.08 * np.cos(2 * np.pi * t / (K / 2)))
        h[np.abs(t) > K / 2] = 0
        self.table = (h / h.sum(axis=1, keepdims=True)).astype(np.float32)
        self.j = j
        self.buf = np.zeros(K, np.complex64)                   # history (taps before the first sample)
        self.t = float(K // 2)                                 # next output position in buf

    def __call__(self, x):
        buf = np.concatenate((self.buf, x.astype(np.complex64, copy=False)))
        last = len(buf) - self.TAPS // 2 - 1                   # last usable centre
        if last < self.t:
            self.buf = buf
            return np.zeros(0, np.complex64)
        n = int((last - self.t) // self.step) + 1
        p = self.t + np.arange(n) * self.step
        i = np.floor(p).astype(np.int64)
        ph = np.round((p - i) * self.PHASES).astype(np.int64)
        w = self.table[ph]                                     # (n, K)
        y = np.einsum("nk,nk->n", buf[i[:, None] + self.j[None, :]], w).astype(np.complex64)
        self.t = p[-1] + self.step
        drop = max(0, int(self.t) - self.TAPS)
        self.buf = buf[drop:]
        self.t -= drop
        return y


class SpyServerSource:
    """An AuRX source on a remote SpyServer."""

    def __init__(self, cfg, host, port=5555, want_rate=None, log=print, timeout=10.0):
        self.host, self.port, self.log = host, int(port), log
        self.args = f"driver=spyserver,host={host},port={port}"
        self.q = collections.deque(maxlen=256)
        self.ev = threading.Event()
        self._stop = False
        self.dropped = 0
        self.bytes = 0
        self.t0 = time.time()
        self.info = None
        self.sync = None
        self.err = None
        self._center = float(cfg.get("freq", 100e6))
        self.smeter_k = None
        self.sock = socket.create_connection((host, self.port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self._send(CMD_HELLO, struct.pack("<I", PROTOCOL_VERSION) + b"AuRX")
        self.sock.settimeout(timeout)
        end = time.time() + timeout
        while self.info is None and time.time() < end:
            self._read_message()
        end = time.time() + 2.0                          # the client sync normally follows at once
        self.sock.settimeout(0.5)
        while self.info is not None and self.sync is None and time.time() < end:
            try:
                self._read_message()
            except OSError:
                break
        if self.info is None:
            raise RuntimeError(f"{host}:{port} is not answering as a SpyServer")
        i = self.info
        self.kind = DEVICE_NAMES.get(i["DeviceType"], f"device {i['DeviceType']}")
        self.can_control = bool(self.sync and self.sync["CanControl"])
        # rates the server offers, widest first
        self.server_rates = [(d, i["MaximumSampleRate"] / (1 << d))
                             for d in range(i["MinimumIQDecimation"], i["DecimationStageCount"] + 1)]
        self.server_rates = [(d, r) for d, r in self.server_rates if r >= 48_000] or self.server_rates[:1]
        want = float(want_rate or 0)
        d, r = min((x for x in self.server_rates if aurx_rate(x[1]) >= want), key=lambda x: x[1], default=self.server_rates[0])
        self.decimation, self.server_rate = d, r
        self.rate = aurx_rate(r)
        self.want_rate = want_rate or self.rate
        self.resampler = None if abs(self.rate - r) < 0.5 else Resampler(r, self.rate)
        forced = i["ForcedIQFormat"]
        self.fmt = forced if forced in (FMT_UINT8, FMT_INT16, FMT_FLOAT) else (FMT_UINT8 if i["DeviceType"] == 3 else FMT_INT16)
        self.name = f"SpyServer {self.kind} · {host}:{self.port}" + ("" if self.can_control else " (tuning locked)")
        self._set(SET_STREAMING_MODE, MODE_IQ_ONLY)
        self._set(SET_IQ_FORMAT, self.fmt)
        self._set(SET_IQ_DECIMATION, d)
        self._set(SET_IQ_DIGITAL_GAIN, self._digital_gain())
        self.set_center(self._center)
        self.set_gain(cfg.get("agc", True), cfg.get("gain", 45.0))
        self._set(SET_STREAMING_ENABLED, 1)
        self.sock.settimeout(1.0)
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()
        bps = {FMT_UINT8: 2, FMT_INT16: 4, FMT_FLOAT: 8}[self.fmt] * r
        log(f"{self.name}: {r / 1e3:g} kS/s from the server ({bps * 8 / 1e6:.1f} Mbit/s)"
            + (f", resampled to {self.rate / 1e3:g} kS/s" if self.resampler else "")
            + f"; {i['MinimumFrequency'] / 1e6:g}-{i['MaximumFrequency'] / 1e6:g} MHz")

    # ---- protocol
    def _send(self, cmd, body):
        self.sock.sendall(struct.pack("<II", cmd, len(body)) + body)

    def _set(self, setting, value):
        self._send(CMD_SET, struct.pack("<II", setting, int(value) & 0xFFFFFFFF))

    def _recv(self, n):
        out = bytearray()
        while len(out) < n:
            try:
                b = self.sock.recv(min(n - len(out), 1 << 20))
            except socket.timeout:
                if self._stop:
                    raise OSError("closed")
                continue
            if not b:
                raise OSError("the SpyServer closed the connection")
            out += b
        return bytes(out)

    def _read_message(self):
        pid, mtype, stype, seq, size = HDR.unpack(self._recv(HDR.size))
        if size > (1 << 21):
            raise OSError("bad SpyServer message")
        body = self._recv(size) if size else b""
        self.bytes += HDR.size + size
        kind, gain_db = mtype & 0xFFFF, (mtype >> 16) & 0xFFFF
        if kind == MSG_DEVICE_INFO:
            names = ("DeviceType", "DeviceSerial", "MaximumSampleRate", "MaximumBandwidth", "DecimationStageCount",
                     "GainStageCount", "MaximumGainIndex", "MinimumFrequency", "MaximumFrequency", "Resolution",
                     "MinimumIQDecimation", "ForcedIQFormat")
            self.info = dict(zip(names, DEV_INFO.unpack(body[:DEV_INFO.size].ljust(DEV_INFO.size, b"\0"))))
        elif kind == MSG_CLIENT_SYNC:
            names = ("CanControl", "Gain", "DeviceCenterFrequency", "IQCenterFrequency", "FFTCenterFrequency",
                     "MinimumIQCenterFrequency", "MaximumIQCenterFrequency", "MinimumFFTCenterFrequency", "MaximumFFTCenterFrequency")
            self.sync = dict(zip(names, SYNC.unpack(body[:SYNC.size].ljust(SYNC.size, b"\0"))))
            self.can_control = bool(self.sync["CanControl"])
        elif kind in (MSG_UINT8_IQ, MSG_INT16_IQ, MSG_FLOAT_IQ) and body:
            g = 10 ** (gain_db / 20.0)
            if kind == MSG_UINT8_IQ:
                f = (np.frombuffer(body, np.uint8).astype(np.float32) - 127.5) / (128.0 * g)
            elif kind == MSG_INT16_IQ:
                f = np.frombuffer(body[: len(body) // 4 * 4], np.int16).astype(np.float32) / (32768.0 * g)
            else:
                f = np.frombuffer(body[: len(body) // 8 * 8], np.float32) / g
            x = (f[0::2] + 1j * f[1::2]).astype(np.complex64)
            if self.resampler is not None:
                x = self.resampler(x)
            if len(x):
                if len(self.q) == self.q.maxlen:
                    self.dropped += 1
                self.q.append(x)
                self.ev.set()

    def _digital_gain(self):
        # as SDR# does: scale the decimated samples up so the resolution is not wasted
        i = self.info
        if i["DeviceType"] == 1:
            return int((i["MaximumGainIndex"] - getattr(self, "_gain_idx", i["MaximumGainIndex"])) + self.decimation * 3.01)
        return int(self.decimation * 3.01)

    def _pump(self):
        try:
            while not self._stop:
                self._read_message()
        except Exception as e:
            if not self._stop:
                self.err = str(e)
                self.log(f"SpyServer {self.host}: {e}")
        self.ev.set()

    # ---- AuRX source interface
    @property
    def center(self):
        return self._center

    def read(self):
        if not self.q:
            self.ev.clear()
            if not self.q:
                self.ev.wait(1.0)
        if not self.q:
            if self._stop or not self.thread.is_alive():
                raise RuntimeError(f"SpyServer {self.host}: {self.err or 'connection lost'}")
            return None
        parts = []
        while self.q and len(parts) < 8:
            parts.append(self.q.popleft())
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    def set_center(self, f):
        f = float(f)
        s, i = self.sync or {}, self.info or {}
        lo = s.get("MinimumIQCenterFrequency") or i.get("MinimumFrequency", 0)
        hi = s.get("MaximumIQCenterFrequency") or i.get("MaximumFrequency", 0)
        if hi and not lo <= f <= hi:
            self.log(f"{f / 1e6:.4f} MHz is outside this SpyServer's range ({lo / 1e6:g}–{hi / 1e6:g} MHz)")
        self._center = f
        self._set(SET_IQ_FREQUENCY, int(round(f)))

    def set_gain(self, agc, gain):
        if not self.can_control or not self.info:
            return
        top = max(1, self.info["MaximumGainIndex"])
        if agc:
            return                                   # leave the server's own gain setting
        self._gain_idx = int(round(max(0.0, min(60.0, float(gain))) / 60.0 * top))
        self._set(SET_GAIN, self._gain_idx)
        self._set(SET_IQ_DIGITAL_GAIN, self._digital_gain())

    def set_ppm(self, ppm):
        pass

    def gain_reduction(self):
        return 0.0

    def stats(self):
        """Network rate over the last few seconds."""
        now = time.time()
        h = self._hist = getattr(self, "_hist", collections.deque())
        h.append((now, self.bytes))
        while len(h) > 2 and now - h[0][0] > 4.0:
            h.popleft()
        dt = now - h[0][0]
        rate = (self.bytes - h[0][1]) / dt if dt > 0.5 else self.bytes / max(1e-3, now - self.t0)
        return {"kbps": round(rate * 8 / 1000), "dropped": self.dropped}

    def close(self, release=True):
        self._stop = True
        try:
            self._set(SET_STREAMING_ENABLED, 0)
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


# ------------------------------------------------------------------ directory
_dir_cache = {"t": 0.0, "data": None}


def _ssl_ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def directory(lat=None, lon=None, max_age=120):
    """Public SpyServers from airspy.com, nearest first when a position is given."""
    now = time.time()
    if _dir_cache["data"] is None or now - _dir_cache["t"] > max_age:
        req = urllib.request.Request(DIRECTORY_URL, headers={"User-Agent": "AuRX"})
        with urllib.request.urlopen(req, timeout=20, context=_ssl_ctx()) as r:
            _dir_cache["data"] = json.loads(r.read().decode("utf-8", "replace")).get("servers", [])
            _dir_cache["t"] = now
    out = []
    for s in _dir_cache["data"]:
        loc = s.get("antennaLocation") or {}
        km = None
        if lat is not None and loc.get("lat") is not None:
            p1, p2 = math.radians(lat), math.radians(loc["lat"])
            dl = math.radians(loc.get("long", 0) - lon)
            a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
            km = round(12742 * math.asin(min(1.0, math.sqrt(a))))
        full = s.get("currentClientCount", 0) >= s.get("maxClients", 1)
        out.append({"host": s.get("streamingHost"), "port": s.get("streamingPort", 5555), "device": s.get("deviceType", ""),
                    "desc": (s.get("generalDescription") or "").strip(), "owner": s.get("ownerName", ""),
                    "antenna": s.get("antennaType", ""), "lat": loc.get("lat"), "lon": loc.get("long"), "km": km,
                    "min": s.get("minimumFrequency", 0), "max": s.get("maximumFrequency", 0),
                    "freq": s.get("currentCenterFrequency", 0), "bw": s.get("maximumStreamedBandwidth", 0),
                    "rate": s.get("maximumIQSampleRate", 0), "users": s.get("currentClientCount", 0),
                    "max_users": s.get("maxClients", 1), "control": bool(s.get("fullControlAllowed")),
                    "online": bool(s.get("online")), "full": full, "version": s.get("serverVersion", "")})
    out.sort(key=lambda d: (not d["online"], d["full"], d["km"] if d["km"] is not None else 1e9))
    return out
