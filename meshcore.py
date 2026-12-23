"""
meshcore.py - parse MeshCore packets (https://docs.meshcore.io/packet_format/).

Adverts are not encrypted: they carry the node's public key, name, type and (often) its
position, which is what the map shows.  Group messages on the well-known "Public" channel
(and on any hashtag channel you list) are decrypted with the channel key; private messages
stay encrypted and are only counted.
"""
import base64
import hashlib
import hmac
import struct

ROUTES = {0: "transport flood", 1: "flood", 2: "direct", 3: "transport direct"}
TYPES = {0: "request", 1: "response", 2: "text message", 3: "ack", 4: "advert", 5: "group text",
         6: "group data", 7: "anon request", 8: "path", 9: "trace", 10: "multipart", 11: "control", 15: "custom"}
NODE_TYPES = {0: "none", 1: "companion", 2: "repeater", 3: "room server", 4: "sensor"}
PUBLIC_PSK = "izOH6cXN6mrJ5e26oRXNcg=="


# ---------------------------------------------------------------- AES-128 (decrypt only, ECB)
_SBOX = [0] * 256
_INV = [0] * 256


def _init_sbox():
    p = q = 1
    while True:
        p = p ^ ((p << 1) & 0xFF) ^ (0x1B if p & 0x80 else 0)
        q ^= q << 1
        q ^= q << 2
        q ^= q << 4
        q &= 0xFF
        if q & 0x80:
            q ^= 0x09
        x = q ^ ((q << 1) | (q >> 7)) & 0xFF ^ ((q << 2) | (q >> 6)) & 0xFF ^ ((q << 3) | (q >> 5)) & 0xFF \
            ^ ((q << 4) | (q >> 4)) & 0xFF
        x = (x ^ 0x63) & 0xFF
        _SBOX[p] = x
        _INV[x] = p
        if p == 1:
            break
    _SBOX[0] = 0x63
    _INV[0x63] = 0


_init_sbox()


def _xt(a):
    return ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1


def _mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = _xt(a)
        b >>= 1
    return r


def _expand(key):
    w = [list(key[i:i + 4]) for i in range(0, 16, 4)]
    rcon = 1
    for i in range(4, 44):
        t = list(w[i - 1])
        if i % 4 == 0:
            t = t[1:] + t[:1]
            t = [_SBOX[b] for b in t]
            t[0] ^= rcon
            rcon = _xt(rcon)
        w.append([a ^ b for a, b in zip(w[i - 4], t)])
    return [sum(w[4 * r:4 * r + 4], []) for r in range(11)]


def aes_ecb_decrypt(key, data):
    rk = _expand(key)
    out = bytearray()
    for o in range(0, len(data) - len(data) % 16, 16):
        s = [a ^ b for a, b in zip(data[o:o + 16], rk[10])]
        for rnd in range(9, -1, -1):
            # inverse shift rows
            s = [s[((c - r) % 4) * 4 + r] for c in range(4) for r in range(4)]   # inverse ShiftRows
            s = [_INV[b] for b in s]
            s = [a ^ b for a, b in zip(s, rk[rnd])]
            if rnd:
                t = []
                for c in range(4):
                    a0, a1, a2, a3 = s[4 * c:4 * c + 4]
                    t += [_mul(a0, 14) ^ _mul(a1, 11) ^ _mul(a2, 13) ^ _mul(a3, 9),
                          _mul(a0, 9) ^ _mul(a1, 14) ^ _mul(a2, 11) ^ _mul(a3, 13),
                          _mul(a0, 13) ^ _mul(a1, 9) ^ _mul(a2, 14) ^ _mul(a3, 11),
                          _mul(a0, 11) ^ _mul(a1, 13) ^ _mul(a2, 9) ^ _mul(a3, 14)]
                s = t
        out += bytes(s)
    return bytes(out)


# ---------------------------------------------------------------- channels
class Channel:
    def __init__(self, name, secret):
        self.name = name
        self.secret = secret + bytes(32 - len(secret))          # 32-byte HMAC key, AES uses first 16
        self.hash = hashlib.sha256(secret).digest()[0]


def make_channels(extra=()):
    chans = [Channel("Public", base64.b64decode(PUBLIC_PSK))]
    for name in extra:
        name = name.strip()
        if not name:
            continue
        if not name.startswith("#"):
            name = "#" + name
        chans.append(Channel(name, hashlib.sha256(name.encode()).digest()[:16]))   # hashtag channels
    return chans


def _decrypt_group(chans, ch_hash, mac_data):
    if len(mac_data) <= 2 or (len(mac_data) - 2) % 16:
        return None
    for c in chans:
        if c.hash != ch_hash:
            continue
        mac = hmac.new(c.secret, mac_data[2:], hashlib.sha256).digest()[:2]
        if mac != mac_data[:2]:
            continue
        plain = aes_ecb_decrypt(c.secret[:16], mac_data[2:])
        ts = struct.unpack("<I", plain[:4])[0]
        txt = plain[5:].split(b"\x00", 1)[0].decode("utf-8", "replace")
        return {"channel": c.name, "ts": ts, "text": txt}
    return None


# ---------------------------------------------------------------- packets
def parse(raw, chans):
    if len(raw) < 2:
        return None
    h = raw[0]
    route, ptype, ver = h & 3, (h >> 2) & 0xF, h >> 6
    i = 1
    if route in (0, 3):
        i += 4
    if i >= len(raw):
        return None
    pl = raw[i]
    i += 1
    hops, hsz = pl & 0x3F, (pl >> 6) + 1
    if hsz == 4:
        return None
    path = raw[i:i + hops * hsz]
    i += hops * hsz
    if i > len(raw):
        return None
    payload = raw[i:]
    out = {"route": ROUTES[route], "type": TYPES.get(ptype, f"type {ptype}"), "ver": ver + 1,
           "hops": hops, "path": [path[k:k + hsz].hex() for k in range(0, len(path), hsz)], "len": len(raw)}
    try:
        if ptype == 4 and len(payload) >= 100:
            pub = payload[:32]
            ts = struct.unpack("<I", payload[32:36])[0]
            app = payload[100:]
            out.update(pubkey=pub.hex(), id=pub[:4].hex(), ts=ts)
            if app:
                fl = app[0]
                j = 1
                out["node_type"] = NODE_TYPES.get(fl & 0x0F, str(fl & 0x0F))
                if fl & 0x10 and len(app) >= j + 8:
                    la, lo = struct.unpack("<ii", app[j:j + 8])
                    j += 8
                    if (la or lo) and abs(la) <= 90_000_000 and abs(lo) <= 180_000_000:
                        out["lat"], out["lon"] = la / 1e6, lo / 1e6
                if fl & 0x20:
                    j += 2
                if fl & 0x40:
                    j += 2
                if fl & 0x80:
                    out["name"] = app[j:].split(b"\x00", 1)[0].decode("utf-8", "replace").strip()
        elif ptype == 5 and len(payload) > 3:
            g = _decrypt_group(chans, payload[0], payload[1:])
            out["channel_hash"] = f"{payload[0]:02x}"
            if g:
                out.update(g)
        elif ptype in (0, 1, 2, 8) and len(payload) >= 2:
            out["dest"], out["src"] = f"{payload[0]:02x}", f"{payload[1]:02x}"
        elif ptype == 3 and len(payload) >= 4:
            out["ack"] = payload[:4].hex()
    except Exception as e:
        out["error"] = str(e)
    return out
