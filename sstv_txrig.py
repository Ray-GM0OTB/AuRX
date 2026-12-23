"""
sstv_txrig.py - transmit SSTV audio through an Icom IC-9700 (or similar).

Reuses the approach proven in GM0OTB's ic9700-monitor:
  * CI-V PTT over USB serial: FE FE <addr> E0 1C 00 01 FD  (key) / ...00 FD (unkey)
  * audio to the radio's "USB Audio CODEC" output via sounddevice (PortAudio)

serial (pyserial) and sounddevice are imported lazily; check_deps() reports what's
missing so the UI can tell the user exactly what to install in the app's Python env.
PTT is ALWAYS released in a finally block, and a hard timeout caps any transmission.
"""
import time
import threading

CONTR_ADDR = 0xE0
START, STOP = 0xFE, 0xFD


def check_deps():
    miss = []
    try:
        import serial  # noqa: F401
        import serial.tools.list_ports  # noqa: F401
    except Exception:
        miss.append("pyserial")
    try:
        import sounddevice  # noqa: F401
    except Exception:
        miss.append("sounddevice")
    return miss


def _usb_serial_ports():
    import serial.tools.list_ports as lp
    out = []
    for p in lp.comports():
        d = p.device or ""
        if ("usbserial" in d.lower() or "usbmodem" in d.lower() or "SLAB" in d
                or "wchusb" in d.lower() or "tty.usb" in d.lower() or "cu.usb" in d.lower()):
            out.append(d)
    # keep the known-good IC-9700 CI-V port first if present
    out.sort(key=lambda d: (0 if "SLAB_USBtoUART" in d else 1, d))
    return out or [p.device for p in lp.comports()]


def find_civ_port(baud, addr):
    """First USB serial port that answers a CI-V 'read frequency'. Falls back to the first likely port."""
    import serial
    ports = _usb_serial_ports()
    ask = bytes([START, START, addr, CONTR_ADDR, 0x03, STOP])
    want = bytes([START, START, CONTR_ADDR, addr, 0x03])
    for dev in ports:
        try:
            with serial.Serial(dev, baud, timeout=0.25, write_timeout=0.5) as s:
                s.reset_input_buffer()
                s.write(ask)
                t_end = time.time() + 0.6
                buf = b""
                while time.time() < t_end:
                    buf += s.read(64)
                    if want in buf:
                        return dev
        except Exception:
            continue
    return ports[0] if ports else None


def list_audio_out():
    try:
        import sounddevice as sd
        return [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0]
    except Exception:
        return []


def _find_audio_out(wanted):
    import sounddevice as sd
    devs = list_audio_out()
    if wanted and wanted not in ("", "auto", "Auto"):
        for i, n in devs:
            if n == wanted:
                return i, n
    for i, n in devs:
        if "usb audio codec" in " ".join(n.lower().split()):
            return i, n
    raise RuntimeError("radio audio output not found - is the IC-9700 USB cable connected?")


def _le_bcd(bs):
    """Little-endian packed BCD (CI-V frequency order) -> int Hz."""
    return int("".join(f"{b:02x}" for b in reversed(bs)))


def _frames(buf):
    """Complete FE FE ... FD frames in a buffer."""
    out, i = [], 0
    while True:
        a = buf.find(b"\xfe\xfe", i)
        if a < 0:
            break
        b = buf.find(b"\xfd", a + 2)
        if b < 0:
            break
        out.append(buf[a:b + 1]); i = b + 1
    return out


class CivLink:
    """One persistent CI-V serial connection, shared by frequency-follow and PTT (the port opens once)."""
    def __init__(self, port, baud, addr):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.2, write_timeout=0.6)
        self.addr = addr
        self.port = port
        self.lock = threading.Lock()

    def _exchange(self, data, want_cmd=None, timeout=0.5):
        frame = bytes([START, START, self.addr, CONTR_ADDR] + data + [STOP])
        with self.lock:
            try:
                self.ser.reset_input_buffer()
                self.ser.write(frame)
            except Exception:
                return None
            end = time.time() + timeout
            buf = b""
            while time.time() < end:
                try:
                    buf += self.ser.read(64)
                except Exception:
                    return None
                for fr in _frames(buf):
                    if len(fr) < 6:
                        continue
                    if fr[2] != CONTR_ADDR or fr[3] != self.addr:   # want radio -> controller
                        continue
                    if want_cmd is None or fr[4] == want_cmd:
                        return fr
            return None

    def read_freq(self):
        fr = self._exchange([0x03], want_cmd=0x03, timeout=0.4)
        if fr and len(fr) >= 11:
            try:
                hz = _le_bcd(fr[5:10])
                return hz if 10_000 <= hz <= 10_000_000_000 else None
            except Exception:
                return None
        return None

    def set_ptt(self, on):
        self._exchange([0x1C, 0x00, 0x01 if on else 0x00], timeout=0.3)

    def set_mode(self, which):
        """Set the radio's operating mode before TX. which: 'fm' | 'usb' | 'usbd' (USB-data)."""
        code = {"fm": 0x05, "usb": 0x01, "usbd": 0x01}.get(which)
        if code is None:
            return
        self._exchange([0x06, code, 0x01], timeout=0.4)                 # mode + FIL1
        data = 1 if which == "usbd" else 0
        self._exchange([0x1A, 0x06, data, 0x01 if data else 0x00], timeout=0.4)  # DATA mode on/off

    def close(self):
        try:
            self.set_ptt(False)
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass


def find_yaesu_port(baud):
    """First USB serial port that answers a Yaesu CAT 'ID;'. Falls back to the first likely port."""
    import serial
    ports = _usb_serial_ports()
    for dev in ports:
        try:
            with serial.Serial(dev, baud, timeout=0.25, write_timeout=0.5) as s:
                s.reset_input_buffer()
                s.write(b"ID;")
                t_end = time.time() + 0.6
                buf = b""
                while time.time() < t_end:
                    buf += s.read(64)
                    if b"ID" in buf and b";" in buf:
                        return dev
        except Exception:
            continue
    return ports[0] if ports else None


class YaesuLink:
    """Yaesu CAT (text ';' protocol, e.g. FTDX10). Same interface as CivLink: read_freq / set_ptt / set_mode."""
    # FTDX10 MD codes: 1 LSB, 2 USB, 4 FM, C DATA-U(SB)
    _MODE = {"fm": "4", "usb": "2", "usbd": "C"}

    def __init__(self, port, baud, addr=0):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.3, write_timeout=0.6)
        self.port = port
        self.lock = threading.Lock()

    def _cmd(self, s, want=False, timeout=0.4):
        with self.lock:
            try:
                self.ser.reset_input_buffer()
                self.ser.write(s.encode("ascii"))
            except Exception:
                return ""
            if not want:
                return ""
            end = time.time() + timeout
            buf = b""
            while time.time() < end:
                try:
                    buf += self.ser.read(64)
                except Exception:
                    break
                if b";" in buf:
                    break
            return buf.decode("ascii", "ignore")

    def read_freq(self):
        import re
        r = self._cmd("FA;", want=True)
        m = re.search(r"FA(\d{8,10});", r)
        return int(m.group(1)) if m else None

    def set_ptt(self, on):
        self._cmd("TX1;" if on else "TX0;")          # TX1 = transmit by CAT, TX0 = receive

    def set_mode(self, which):
        code = self._MODE.get(which)
        if code:
            self._cmd("MD0" + code + ";")

    def close(self):
        try:
            self.set_ptt(False)
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass


def open_rig(protocol, port, baud, addr):
    return YaesuLink(port, baud) if protocol == "yaesu" else CivLink(port, baud, addr)


def find_port(protocol, baud, addr):
    return find_yaesu_port(baud) if protocol == "yaesu" else find_civ_port(baud, addr)


class CivPtt:
    """Minimal CI-V PTT. Opens the port, keys/unkeys, closes. Safe to call unkey even if not keyed."""
    def __init__(self, port, baud, addr):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.3, write_timeout=0.6)
        self.addr = addr
        self.keyed = False

    def _cmd(self, data):
        frame = bytes([START, START, self.addr, CONTR_ADDR] + data + [STOP])
        self.ser.reset_input_buffer()
        self.ser.write(frame)
        time.sleep(0.02)
        try:
            self.ser.read(self.ser.in_waiting or 0)   # drain echo / ACK
        except Exception:
            pass

    def key(self):
        self._cmd([0x1C, 0x00, 0x01]); self.keyed = True

    def unkey(self):
        self._cmd([0x1C, 0x00, 0x00]); self.keyed = False

    def close(self):
        try:
            if self.keyed:
                self.unkey()
        finally:
            try:
                self.ser.close()
            except Exception:
                pass


class Transmitter:
    """One transmission at a time. Thread-safe start/abort; always releases PTT."""
    def __init__(self):
        self.lock = threading.Lock()
        self.busy = False
        self.abort_flag = False
        self.state = {"tx": False, "phase": "idle", "pct": 0, "mode": "", "msg": "", "secs": 0.0}

    # ---- diagnostics the UI can show before going on air
    def check(self, cfg, civ=None):
        miss = check_deps()
        info = {"deps_missing": miss, "ok": not miss, "port": None, "audio_out": None,
                "civ_reply": False, "error": ""}
        if miss:
            info["error"] = "Install in the app's Python: pip install " + " ".join(miss)
            return info
        try:
            addr = int(str(cfg.get("tx_civ_addr", "A2")), 16)
            baud = int(cfg.get("tx_civ_baud", 19200))
            want_port = cfg.get("tx_civ_port", "") or ""
            if civ is not None:                      # follow link already owns the port - probe through it
                info["port"] = civ.port
                info["civ_reply"] = civ.read_freq() is not None
                if not info["civ_reply"]:
                    info["error"] = f"Port {civ.port} open but the radio isn't answering CI-V - check baud/address."
                try:
                    _, name = _find_audio_out(cfg.get("tx_audio_out", ""))
                    info["audio_out"] = name
                except Exception as e:
                    info["error"] = (info["error"] + "; " if info["error"] else "") + f"Audio: {e}"
                info["ok"] = bool(info["port"] and info["civ_reply"] and info["audio_out"])
                return info
            port = want_port or find_civ_port(baud, addr)
            info["port"] = port
            if port:
                import serial
                try:
                    with serial.Serial(port, baud, timeout=0.3, write_timeout=0.6) as s:
                        s.reset_input_buffer()
                        s.write(bytes([START, START, addr, CONTR_ADDR, 0x03, STOP]))
                        want = bytes([START, START, CONTR_ADDR, addr, 0x03])
                        t_end = time.time() + 0.7
                        buf = b""
                        while time.time() < t_end:
                            buf += s.read(64)
                            if want in buf:
                                break
                        info["civ_reply"] = want in buf
                        if not info["civ_reply"]:
                            info["error"] = (f"Port {port} opened but the radio didn't answer CI-V at "
                                             f"{baud} baud (addr {addr:02X}) - check the radio's CI-V USB "
                                             f"baud/address, or that nothing else (IC-9700 monitor?) has the port.")
                except Exception as e:
                    info["error"] = f"Can't open {port}: {e} - is another app (IC-9700 monitor?) using it, or is the radio off?"
            else:
                info["error"] = "No CI-V serial port found - check the IC-9700 USB cable."
        except Exception as e:
            info["error"] = f"CI-V: {e}"
        try:
            _, name = _find_audio_out(cfg.get("tx_audio_out", ""))
            info["audio_out"] = name
        except Exception as e:
            info["error"] = (info["error"] + "; " if info["error"] else "") + f"Audio: {e}"
        info["ok"] = bool(info["port"] and info["civ_reply"] and info["audio_out"] and not miss)
        return info

    def abort(self):
        self.abort_flag = True

    def transmit(self, mode_key, rgb, cfg, on_update=None, civ=None):
        """Blocking transmit. Returns (ok, message). Runs in a worker thread (call from one).
        If civ (a shared CivLink) is given, PTT uses it instead of opening its own port."""
        with self.lock:
            if self.busy:
                return False, "A transmission is already running"
            self.busy = True
            self.abort_flag = False

        ptt = None
        use_shared = False
        try:
            import sounddevice as sd      # lazy: missing PortAudio returns a clean message
            import sstv_tx
            method = cfg.get("tx_ptt", "cat")
            addr = int(str(cfg.get("tx_civ_addr", "A2")), 16)
            baud = int(cfg.get("tx_civ_baud", 19200))
            timeout = float(cfg.get("tx_timeout", 360))
            level = max(5, min(100, int(cfg.get("tx_level", 80)))) / 100.0

            def upd(phase, pct=None, msg=""):
                self.state.update(tx=True, phase=phase, mode=mode_key, msg=msg)
                if pct is not None:
                    self.state["pct"] = int(pct)
                if on_update:
                    on_update(dict(self.state))

            # audio device + sample rate
            dev, dev_name = _find_audio_out(cfg.get("tx_audio_out", ""))
            try:
                sr = int(round(sd.query_devices(dev)["default_samplerate"])) or 48000
            except Exception:
                sr = 48000
            if sr not in (44100, 48000):
                sr = 48000

            upd("encoding", 0, f"Encoding {mode_key} at {sr} Hz")
            audio = sstv_tx.build(mode_key, rgb, sr=sr, level=level)
            secs = len(audio) / sr
            self.state["secs"] = round(secs, 1)
            # runaway cap: never refuse a legitimate mode; cut only if we overrun its expected length,
            # or a very long user-set safety timeout, whichever is larger.
            hard = max(timeout, secs + 20)

            # optionally set the radio's mode (FM / USB / USB-data) before keying
            rig_mode = cfg.get("tx_rig_mode", "none")
            if method == "cat" and civ is not None and rig_mode in ("fm", "usb", "usbd"):
                upd("mode", 0, f"Setting radio to {rig_mode.upper()}")
                try:
                    civ.set_mode(rig_mode)
                    time.sleep(0.2)
                except Exception:
                    pass

            # PTT up (CAT). VOX / manual: no CI-V keying.
            if method == "cat":
                if civ is not None:                 # reuse the shared follow link (port already open)
                    upd("keying", 0, f"Keying PTT on {civ.port}")
                    civ.set_ptt(True)
                    use_shared = True
                else:
                    port = cfg.get("tx_civ_port", "") or find_civ_port(baud, addr)
                    if not port:
                        return False, "No CI-V serial port found - check the IC-9700 USB cable"
                    upd("keying", 0, f"Keying PTT on {port}")
                    ptt = CivPtt(port, baud, addr)
                    ptt.key()
                time.sleep(0.15)   # let the PA settle before audio
            elif method == "manual":
                upd("waiting", 0, "Key your radio now - audio starts in 3s")
                for _ in range(30):
                    if self.abort_flag:
                        return False, "Cancelled"
                    time.sleep(0.1)

            # play, in blocks, honouring abort + timeout
            upd("transmitting", 0, "Transmitting")
            block = max(1, sr // 10)
            t0 = time.time()
            stream = sd.OutputStream(device=dev, samplerate=sr, channels=1, dtype="int16")
            stream.start()
            try:
                for i in range(0, len(audio), block):
                    if self.abort_flag:
                        break
                    if time.time() - t0 > hard:
                        break
                    stream.write(audio[i:i + block].reshape(-1, 1))
                    upd("transmitting", 100.0 * (i + block) / len(audio))
            finally:
                try:
                    stream.stop(); stream.close()
                except Exception:
                    pass

            if self.abort_flag:
                return False, "Cancelled"
            upd("done", 100, "Transmission complete")
            return True, f"Sent {mode_key} ({secs:.0f}s)"
        except Exception as e:
            return False, str(e)
        finally:
            if ptt is not None:
                ptt.close()          # guarantees PTT down
            elif use_shared and civ is not None:
                try:
                    civ.set_ptt(False)
                except Exception:
                    pass
            self.state.update(tx=False, phase="idle")
            if on_update:
                on_update(dict(self.state))
            self.busy = False
