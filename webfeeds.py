"""
webfeeds.py - optional internet data for the APRS, AIS and MeshCore maps.

  APRS      APRS-IS (rotate.aprs2.net:14580), read-only login with a range filter
            around your locator.  No account needed.
  AIS       aisstream.io websocket, bounding box around your locator.  Needs a free API key
            from https://aisstream.io (sign in, then "API Keys").
  MeshCore  the MeshCore map (map.meshcore.io), refreshed every 15 minutes, nodes within
            the radius.
  ADS-B     the adsb.lol community network (opendata.adsb.fi as a fallback), aircraft within
            the radius (at most 250 nm), refreshed every 10 seconds.  No account needed.

Each feed runs on its own thread and calls back into the app with parsed data; anything that
came from the internet is flagged so the maps can show it differently from what was heard
on the radio.
"""
import base64
import gzip
import json
import math
import os
import socket
import ssl
import struct
import threading
import time
import urllib.request

UA = "AuRX/1.0 (receive-only SDR receiver)"


def _ssl_ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def aprs_login(call):
    """APRS-IS login for a read-only connection. The servers refuse N0CALL and similar, so use the
    user's own callsign when it is set, otherwise a fixed receive-only name (pass -1 = cannot send)."""
    call = "".join(c for c in (call or "").upper() if c.isalnum() or c == "-")[:9]
    return call if len(call.split("-")[0]) >= 3 else "AURX-RO"


def km_between(a, b):
    """Great-circle distance between two (lat, lon) points, in km."""
    r = 6371.0
    la1, la2 = math.radians(a[0]), math.radians(b[0])
    dla = la2 - la1
    dlo = math.radians(b[1] - a[1])
    h = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(h)))


def loc_to_latlon(loc):
    loc = (loc or "").strip().upper()
    if len(loc) < 4 or not ("A" <= loc[0] <= "R" and "A" <= loc[1] <= "R" and loc[2:4].isdigit()):
        return None
    lon = (ord(loc[0]) - 65) * 20 - 180 + int(loc[2]) * 2
    lat = (ord(loc[1]) - 65) * 10 - 90 + int(loc[3])
    if len(loc) >= 6 and "A" <= loc[4] <= "X" and "A" <= loc[5] <= "X":
        lon += (ord(loc[4]) - 65) / 12 + 1 / 24
        lat += (ord(loc[5]) - 65) / 24 + 1 / 48
    else:
        lon += 1
        lat += 0.5
    return lat, lon


def km(a_lat, a_lon, b_lat, b_lon):
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b_lon - a_lon) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


class Feed:
    name = "feed"

    def __init__(self, app):
        self.app = app
        self.stop_evt = threading.Event()
        self.thread = None
        self.status = "off"
        self.params = None

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, params):
        self.stop()
        self.params = params
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_evt.set()
        self.status = "off"
        self.params = None

    def _say(self, txt):
        if txt != self.status:
            self.status = txt
            self.app.emit("webfeed", {"feed": self.name, "status": txt})

    def _loop(self):
        stop = self.stop_evt
        backoff = 5
        while not stop.is_set():
            try:
                self.run(stop)
                backoff = 5
            except Exception as e:
                self._say(f"error: {e}"[:120])
                backoff = min(backoff * 2, 300)
            if stop.wait(backoff):
                break


class APRSIS(Feed):
    name = "aprs"

    def run(self, stop):
        lat, lon, rad = self.params[:3]
        login = self.params[3] if len(self.params) > 3 else "AURX-RO"
        self._say("connecting to APRS-IS…")
        host, port = os.environ.get("DMR_APRSIS", "rotate.aprs2.net:14580").rsplit(":", 1)
        s = socket.create_connection((host, int(port)), timeout=20)
        try:
            s.settimeout(60)
            f = s.makefile("rb")
            f.readline()                                             # server banner
            s.sendall(f"user {login} pass -1 vers AuRX 1.0 filter r/{lat:.3f}/{lon:.3f}/{int(rad)}\r\n".encode())
            self._say(f"connected · {int(rad)} km around you")
            last_note = ""
            while not stop.is_set():
                line = f.readline()
                if not line:
                    raise ConnectionError("APRS-IS closed the connection" + (f" ({last_note})" if last_note else ""))
                line = line.decode("latin-1", "replace").strip()
                if line.startswith("#"):
                    note = line[1:].strip()
                    if note.lower().startswith("logresp"):           # "logresp CALL unverified, server T2XYZ"
                        self._say(f"connected to {note.split('server')[-1].strip() or 'APRS-IS'} · {int(rad)} km around you")
                    elif not note.lower().startswith(("aprsc", "javaprssrvr", "keepalive")) and "aprsc" not in note[:12].lower():
                        last_note = note[:80]
                    continue
                if not line:
                    continue
                if ">" not in line or ":" not in line:
                    continue
                head, info = line.split(":", 1)
                src, rest = head.split(">", 1)
                parts = rest.split(",")
                path = [p for p in parts[1:] if not p.startswith(("qA", "T2", "APRSFI"))][:8]
                self.app.aprs_packet({"src": src, "dst": parts[0], "path": path, "info": info}, via="net")
        finally:
            s.close()


class ADSBWeb(Feed):
    """Aircraft near you from a community ADS-B network (the readsb "v2" JSON both services share)."""
    name = "adsb"
    SOURCES = (("adsb.lol", "https://api.adsb.lol/v2/lat/{lat:.4f}/lon/{lon:.4f}/dist/{nm}"),
               ("adsb.fi", "https://opendata.adsb.fi/api/v2/lat/{lat:.4f}/lon/{lon:.4f}/dist/{nm}"))
    PERIOD = 10.0

    @staticmethod
    def parse(a):
        hx = str(a.get("hex") or "").strip().upper()
        if len(hx) != 6 or not all(c in "0123456789ABCDEF" for c in hx):
            return None                                   # "~..." = TIS-B / non-ICAO addresses
        if float(a.get("seen") or 0) > 60:
            return None
        u = {"hex": hx}
        fl = str(a.get("flight") or "").strip()
        if fl:
            u["flight"] = fl
        if a.get("r"):
            u["reg"] = str(a["r"]).strip()
        if a.get("t"):
            u["type"] = str(a["t"]).strip()
        if a.get("category"):
            u["cat"] = str(a["category"])
        alt = a.get("alt_baro", a.get("alt_geom"))
        if alt == "ground":
            u["alt"] = 0
        elif isinstance(alt, (int, float)):
            u["alt"] = int(alt)
        for k, d in (("gs", "gs"), ("track", "trk"), ("baro_rate", "vr"), ("ias", "ias"), ("tas", "tas")):
            if isinstance(a.get(k), (int, float)):
                u[d] = int(round(a[k]))
        if a.get("squawk"):
            u["squawk"] = str(a["squawk"])
        em = a.get("emergency")
        if em and em != "none":
            u["emergency"] = str(em)
        if isinstance(a.get("lat"), (int, float)) and isinstance(a.get("lon"), (int, float)) \
                and float(a.get("seen_pos") or 0) < 60:
            u["lat"], u["lon"] = round(float(a["lat"]), 5), round(float(a["lon"]), 5)
        return u

    def run(self, stop):
        lat, lon, rad = self.params
        nm = max(5, min(250, int(round(rad / 1.852))))
        i = fails = 0
        while not stop.is_set():
            name, url = self.SOURCES[i % len(self.SOURCES)]
            try:
                req = urllib.request.Request(url.format(lat=lat, lon=lon, nm=nm), headers={"User-Agent": UA, "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=20, context=_ssl_ctx()) as r:
                    data = json.loads(r.read())
            except Exception as e:
                fails += 1
                i += 1                                        # try the other service next time
                if fails >= 2 * len(self.SOURCES):
                    raise ConnectionError(f"{name}: {e}")
                self._say(f"{name} not answering, trying {self.SOURCES[i % len(self.SOURCES)][0]}…")
                if stop.wait(3):
                    break
                continue
            fails = 0
            out = [u for u in (self.parse(a) for a in (data.get("ac") or data.get("aircraft") or []) if isinstance(a, dict)) if u]
            self.app.air_web(out)
            self._say(f"{len(out)} aircraft within {int(rad)} km · {name} · {time.strftime('%H:%M:%S')}")
            if stop.wait(self.PERIOD):
                break


class SondeHubWeb(Feed):
    """Radiosondes near you from the SondeHub amateur tracking network (sondehub.org)."""
    name = "sonde"
    URL = "https://api.v2.sondehub.org/sondes/telemetry?lat={lat:.4f}&lon={lon:.4f}&distance={m}&last=1800"
    PERIOD = 30.0

    def run(self, stop):
        lat, lon, rad = self.params
        fails = 0
        while not stop.is_set():
            try:
                url = self.URL.format(lat=lat, lon=lon, m=int(rad * 1000))
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=25, context=_ssl_ctx()) as r:
                    raw = r.read()
                if raw[:2] == b"\x1f\x8b" or (r.headers.get("Content-Encoding") == "gzip"):   # SondeHub gzips
                    raw = gzip.decompress(raw)
                data = json.loads(raw)
            except Exception as e:
                fails += 1
                if fails >= 3:
                    raise ConnectionError(f"SondeHub: {e}")
                if stop.wait(5):
                    break
                continue
            fails = 0
            out = []
            for serial, frames in (data.items() if isinstance(data, dict) else []):
                try:
                    rec = frames[max(frames)]                 # latest timestamp for this sonde
                    la, lo = float(rec["lat"]), float(rec["lon"])
                except (KeyError, ValueError, TypeError):
                    continue
                if km_between((lat, lon), (la, lo)) > rad:     # the API returns a wide set; keep ours
                    continue
                u = {"serial": serial, "lat": round(la, 6), "lon": round(lo, 6)}
                if rec.get("type"):
                    u["type"] = str(rec["type"])
                for src, dst, f in (("alt", "alt", 1.0), ("vel_v", "climb", 1.0), ("heading", "course", 1.0)):
                    if isinstance(rec.get(src), (int, float)):
                        u[dst] = round(rec[src] * f, 1)
                if isinstance(rec.get("vel_h"), (int, float)):
                    u["speed"] = round(rec["vel_h"] * 3.6, 1)  # m/s -> km/h
                if isinstance(rec.get("frequency"), (int, float)):
                    u["freq"] = round(rec["frequency"] * 1e6)
                out.append(u)
            self.app.sonde_web(out)
            self._say(f"{len(out)} sondes within {int(rad)} km · SondeHub · {time.strftime('%H:%M:%S')}")
            if stop.wait(self.PERIOD):
                break


class AISStream(Feed):
    """Minimal websocket client for wss://stream.aisstream.io/v0/stream."""
    name = "ais"

    def run(self, stop):
        lat, lon, rad, key = self.params
        if not key:
            self._say("needs an aisstream.io API key")
            stop.wait(3600)
            return
        dlat = rad / 111.0
        dlon = rad / (111.0 * max(0.2, math.cos(math.radians(lat))))
        self._say("connecting to aisstream.io…")
        plain = os.environ.get("DMR_AISSTREAM_PLAIN")          # test hook: host:port without TLS
        if plain:
            h, pt = plain.rsplit(":", 1)
            s = socket.create_connection((h, int(pt)), timeout=20)
        else:
            raw = socket.create_connection(("stream.aisstream.io", 443), timeout=20)
            s = _ssl_ctx().wrap_socket(raw, server_hostname="stream.aisstream.io")
        try:
            wkey = base64.b64encode(os.urandom(16)).decode()
            s.sendall((f"GET /v0/stream HTTP/1.1\r\nHost: stream.aisstream.io\r\nUpgrade: websocket\r\n"
                       f"Connection: Upgrade\r\nSec-WebSocket-Key: {wkey}\r\nSec-WebSocket-Version: 13\r\n"
                       f"User-Agent: {UA}\r\n\r\n").encode())
            hdr = b""
            while b"\r\n\r\n" not in hdr:
                d = s.recv(4096)
                if not d:
                    raise ConnectionError("no websocket handshake")
                hdr += d
            head, buf = hdr.split(b"\r\n\r\n", 1)
            if b" 101 " not in head.split(b"\r\n")[0]:
                raise ConnectionError(head.split(b"\r\n")[0].decode(errors="replace"))
            sub = {"APIKey": key, "BoundingBoxes": [[[lat - dlat, lon - dlon], [lat + dlat, lon + dlon]]]}
            self._send(s, json.dumps(sub).encode())
            self._say(f"connected · {int(rad)} km around you")
            s.settimeout(90)
            self.buf = buf
            msg = b""
            while not stop.is_set():
                op, fin, data = self._frame(s)
                if op == 8:
                    reason = data[2:].decode(errors="replace") if len(data) > 2 else ""
                    raise ConnectionError("aisstream closed" + (f": {reason}" if reason else " (check the API key)"))
                if op == 9:
                    self._send(s, data, 0xA)
                    continue
                if op in (1, 2, 0):
                    msg += data
                    if fin:
                        try:
                            self.app.ais_web(json.loads(msg))
                        except ValueError:
                            pass
                        msg = b""
        finally:
            s.close()

    def _recv(self, s, n):
        while len(self.buf) < n:
            d = s.recv(65536)
            if not d:
                raise ConnectionError("aisstream connection lost")
            self.buf += d
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _frame(self, s):
        b0, b1 = self._recv(s, 2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._recv(s, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._recv(s, 8))[0]
        mask = self._recv(s, 4) if b1 & 0x80 else None
        data = self._recv(s, n)
        if mask:
            data = bytes(c ^ mask[i % 4] for i, c in enumerate(data))
        return b0 & 0x0F, bool(b0 & 0x80), data

    @staticmethod
    def _send(s, data, op=1):
        mask = os.urandom(4)
        n = len(data)
        head = bytes([0x80 | op])
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        s.sendall(head + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))


class MeshMap(Feed):
    name = "mesh"
    URL = "https://map.meshcore.io/api/v1/nodes"
    TYPES = {1: "companion", 2: "repeater", 3: "room server", 4: "sensor"}
    SHORT = {"pk": "public_key", "t": "type", "n": "adv_name", "la": "last_advert", "id": "inserted_date",
             "ud": "updated_date", "p": "params", "l": "link", "s": "source"}

    def run(self, stop):
        lat, lon, rad = self.params
        while not stop.is_set():
            self._say("downloading the MeshCore map…")
            req = urllib.request.Request(os.environ.get("DMR_MESHMAP_URL", self.URL), headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60, context=_ssl_ctx() if req.full_url.startswith("https") else None) as r:
                data = json.loads(r.read())
            nodes = data if isinstance(data, list) else data.get("nodes") or data.get("data") or []
            out = []
            for n in nodes:
                if not isinstance(n, dict):
                    continue
                for a, b in self.SHORT.items():
                    if a in n and b not in n:
                        n[b] = n.pop(a)
                try:
                    nl, no = float(n.get("lat")), float(n.get("lon"))
                except (TypeError, ValueError):
                    continue
                if not (nl or no) or km(lat, lon, nl, no) > rad:
                    continue
                out.append({"key": str(n.get("public_key", "")).lower(), "name": n.get("adv_name") or "",
                            "node_type": self.TYPES.get(n.get("type"), str(n.get("type", ""))),
                            "lat": nl, "lon": no, "updated": n.get("updated_date") or n.get("last_advert") or "",
                            "params": n.get("params")})
            self.app.mesh_web(out)
            self._say(f"{len(out)} nodes within {int(rad)} km · updated {time.strftime('%H:%M')}")
            if stop.wait(900):
                break
