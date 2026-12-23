"""winplay - a small stand-in for PulseAudio's `paplay` on Windows (AuRX by GM0OTB).

    python winplay.py --raw --format=s16le --rate=48000 --channels=1 [--device=NAME]   < raw PCM on stdin
    python winplay.py [--device=NAME] file.wav                                           plays a WAV file
    python winplay.py --list                                                             JSON list of outputs

Uses PortAudio through the `sounddevice` package. Other paplay options (--client-name,
--stream-name, --latency-msec ...) are accepted and ignored, so AuRX can call it exactly
like paplay.
"""
import json
import sys
import wave


def outputs(sd):
    out, seen = [], set()
    try:
        default_api = sd.query_hostapis(sd.default.hostapi)["name"] if sd.default.hostapi >= 0 else ""
    except Exception:
        default_api = ""
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] < 1:
            continue
        api = sd.query_hostapis(d["hostapi"])["name"]
        # MME lists every device once with friendly names; prefer the default host API's entries
        if default_api and api != default_api:
            continue
        name = d["name"]
        if name in seen:
            continue
        seen.add(name)
        out.append({"index": i, "name": name, "description": name})
    return out


def pick(sd, want):
    if not want:
        return None
    w = want.lower()
    devs = outputs(sd)
    for d in devs:
        if d["name"].lower() == w:
            return d["index"]
    for d in devs:
        if w in d["name"].lower():
            return d["index"]
    return None


def main(argv):
    opts, files = {}, []
    for a in argv:
        if a.startswith("--"):
            k, _, v = a[2:].partition("=")
            opts[k] = v
        else:
            files.append(a)
    import sounddevice as sd

    if "list" in opts:
        print(json.dumps(outputs(sd)))
        return 0
    dev = pick(sd, opts.get("device", ""))
    if files:
        with wave.open(files[0], "rb") as w:
            rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            data = w.readframes(w.getnframes())
        if width != 2:
            print("only 16-bit WAV files are supported", file=sys.stderr)
            return 1
        with sd.RawOutputStream(samplerate=rate, channels=ch, dtype="int16", device=dev) as s:
            s.write(data)
        return 0
    rate = int(float(opts.get("rate", 48000)))
    ch = int(opts.get("channels", 1))
    fmt = opts.get("format", "s16le")
    if fmt not in ("s16le", "s16"):
        print(f"unsupported format {fmt}", file=sys.stderr)
        return 1
    block = max(256, rate // 50) * 2 * ch                  # 20 ms
    latency = float(opts.get("latency-msec", 150)) / 1000.0
    inp = sys.stdin.buffer
    with sd.RawOutputStream(samplerate=rate, channels=ch, dtype="int16", device=dev,
                            latency=latency, blocksize=0) as s:
        rem = b""
        while True:
            data = inp.read(block)
            if not data:
                break
            data = rem + data
            n = len(data) // (2 * ch) * (2 * ch)
            rem = data[n:]
            if n:
                s.write(data[:n])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(0)
    except BrokenPipeError:
        sys.exit(0)
