"""
modeid.py - AuRX (by GM0OTB) signal mode analyser: works out what a signal on the tuned channel is.

Press "Mode ID" and AuRX records a few seconds of the ~200 kHz band around the tuned frequency,
then measures the signal the way you would by hand with a scope and a spectrum analyser:

  spectrum       occupied bandwidth, centre offset, level, other signals in view
  activity       how much of the time it is on, TDMA burst timing (DMR 30/60 ms, TETRA 14/57 ms)
  envelope       constant (FM / FSK / GMSK) or varying (PSK / QAM, e.g. TETRA's pi/4-DQPSK)
  FM content     unmodulated carrier, FFSK tones (MPT1327), speech + CTCSS tone (analogue FM)
  symbols        symbol rate (spectral line of the frequency changes), 2 or 4 FSK levels, deviation
  sync words     the frame sync of DMR (BS / MS / direct), P25, Fusion, D-STAR, NXDN, dPMR, M17,
                 POCSAG and MPT1327; TETRA training sequences through tetra.py

A sync word found again and again is proof of the mode ("confirmed"); without one the verdict
comes from the measurements ("likely" / "possible"), the way an experienced listener would
narrow it down. The result names the AuRX receive mode to use, when there is one.

Sync patterns are written as in DSD-FME: one character per symbol, '1' = positive deviation,
'3' = negative. Both polarities are searched (the sign of an FM discriminator depends on the
receiver's mixing), so a mode is found whichever way up it arrives.
"""
import math
import threading
import time

import numpy as np

from dmr_rx import firwin

FS = 48_000                       # analysis rate for the isolated channel
CTCSS = (67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5, 107.2,
         110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 151.4, 156.7, 159.8, 162.2,
         165.5, 167.9, 171.3, 173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8, 196.6, 199.5, 203.5,
         206.5, 210.7, 218.1, 225.7, 229.1, 233.6, 241.8, 250.3, 254.1)
BAUDS = (512, 1200, 2400, 3600, 4800, 6000, 9600)


def _dibits_to_syms(hexstr):
    """DMR / P25 / Fusion C4FM symbol mapping: dibit 01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3.
    Returns the DSD-FME style sign string ('1' positive, '3' negative)."""
    v = int(hexstr, 16)
    n = len(hexstr) * 2
    out = []
    for k in range(n - 1, -1, -1):
        d = (v >> (2 * k)) & 3
        out.append("1" if d in (0, 1) else "3")
    return "".join(out)


def _bits_to_syms(hexstr, nbits):
    """2-level FSK: bit 1 -> '1', bit 0 -> '3' (polarity is searched both ways anyway)."""
    v = int(hexstr, 16)
    return "".join("1" if (v >> (nbits - 1 - k)) & 1 else "3" for k in range(nbits))


# Long sync words: (mode, label, baud, pattern). Matched with at most one symbol error.
# Each data sync is the voice sync upside down, and both polarities are searched, so only the transmitter type
# (repeater / mobile / direct) can be told apart, not voice from data.
DMR_SYNCS = (
    ("Repeater (BS)", "755FD7DF75F7"), ("Repeater (BS)", "DFF57D75DF5D"),          # base station / repeater
    ("Mobile (MS)", "7F7D5DD57DFD"), ("Mobile (MS)", "D5D7F77FD757"),              # mobile into a repeater
    ("Direct TS1", "5D577F7757FF"), ("Direct TS1", "F7FDD5DDFD55"),
    ("Direct TS2", "7DFFD5F55D5F"), ("Direct TS2", "D7557F5FF7F5"),
)
LONG_SYNCS = [("dmr", lab, 4800, _dibits_to_syms(h)) for lab, h in DMR_SYNCS] + [
    ("p25", "frame sync", 4800, _dibits_to_syms("5575F5FF77FF")),
    ("ysf", "frame sync", 4800, _dibits_to_syms("D471C9634D")),
    ("dstar", "frame sync", 4800, "313131313133131113313111"),
    ("dstar", "header sync", 4800, "131313131333133113131111"),
] + [("pocsag", f"sync {b} baud", b, _bits_to_syms("7CD215D8", 32)) for b in (512, 1200, 2400)]

# Short sync words need the frame period as well: (mode, baud, frame period in symbols, patterns, frames needed per 2 s)
SHORT_SYNCS = (
    ("nxdn48", 2400, 192, ("3131331131", "3331331131", "3131331111"), 8),
    ("dpmr", 2400, 384, ("113333131331", "133131333311", "331111313113", "311313111133"), 5),
    ("nxdn96", 4800, 192, ("3131331131", "3331331131", "3131331111"), 8),
    ("m17", 4800, 192, ("33331131",), 10),
)
MPT_SYNC = ("1100010011010111", "0011101100101000")        # MPT1327 SYNC (control channel), SYNT (traffic)

NAMES = {"dmr": "DMR", "p25": "P25 Phase 1", "ysf": "Yaesu Fusion (C4FM)", "dstar": "D-STAR", "nxdn48": "NXDN48",
         "nxdn96": "NXDN96", "dpmr": "dPMR", "m17": "M17", "pocsag": "POCSAG pager", "tetra": "TETRA",
         "mpt1327": "MPT1327 trunking", "fm": "Analogue FM", "carrier": "Unmodulated carrier"}
# AuRX receive mode for each verdict (None: AuRX has no decoder for it)
AURX_MODE = {"dmr": "dmr", "p25": "p25", "ysf": "ysf", "dstar": "dstar", "nxdn48": "nxdn48", "nxdn96": "nxdn96",
             "dpmr": "dpmr", "m17": "m17", "pocsag": "pocsag", "tetra": "tetra", "fm": "fm", "mpt1327": "mpt1327"}


def _sym(p):
    return np.array([1 if c == "1" else 0 for c in p], np.int8)


# ------------------------------------------------------------------ helpers
def _psd(x, fs, df=100.0):
    """Averaged periodogram, normalised so the bins add up to the mean power. Returns (freqs, psd)."""
    n = int(2 ** math.ceil(math.log2(fs / df)))
    n = min(n, max(256, len(x) // 4))
    w = np.hanning(n).astype(np.float32)
    hop = n // 2
    segs = (len(x) - n) // hop + 1
    acc = np.zeros(n)
    for k in range(max(segs, 1)):
        s = x[k * hop:k * hop + n]
        if len(s) < n:
            break
        acc += np.abs(np.fft.fft(s * w)) ** 2
    acc /= max(segs, 1) * n * float(np.sum(w ** 2))
    return np.fft.fftshift(np.fft.fftfreq(n, 1 / fs)), np.fft.fftshift(acc)


def _smooth(y, n):
    if n <= 1:
        return y
    k = np.ones(n) / n
    return np.convolve(y, k, "same")


def _regions(f, p_db, floor, thr=6.0, gap_hz=2500.0, min_hz=300.0):
    """Contiguous stretches of spectrum above floor+thr dB (gaps under gap_hz bridged)."""
    df = f[1] - f[0]
    above = p_db > floor + thr
    out, start, last = [], None, None
    for i, a in enumerate(above):
        if a:
            if start is None:
                start = i
            elif (i - last) * df > gap_hz:
                out.append((start, last))
                start = i
            last = i
    if start is not None:
        out.append((start, last))
    out = [r for a, b in out for r in _split(p_db, a, b, df)]
    return [(a, b) for a, b in out if (b - a + 1) * df >= min_hz]


def _split(p_db, a, b, df, dip=10.0):
    """Split a stretch where two signals sit side by side (a strong signal's skirts can bridge to the next
    channel): at the point lying deepest below the highest peaks on both sides, when that is >= dip dB."""
    # smooth in power over 2.5 kHz: the fine structure of one signal's spectrum must not split it
    y = 10 * np.log10(_smooth(10 ** (p_db[a:b + 1] / 10), max(1, int(2500 / df))) + 1e-20)
    gap = int(3000 / df)                       # neighbouring channels are >= 6.25 kHz apart
    if len(y) < 2 * gap + 3:
        return [(a, b)]
    left = np.maximum.accumulate(y)
    right = np.maximum.accumulate(y[::-1])[::-1]
    depth = np.minimum(left, right) - y
    depth[:gap] = depth[-gap:] = 0
    for k in np.argsort(-depth):
        if depth[k] < dip:
            return [(a, b)]
        if k - int(np.argmax(y[:k])) >= gap and int(np.argmax(y[k:])) >= gap:
            break
    else:
        return [(a, b)]
    return _split(p_db, a, a + k, df, dip) + _split(p_db, a + k + 1, b, df, dip)


def _band_stats(f, p_lin, ps_db, noise_lin, a, b):
    """Power centroid, -26 dB bandwidth and peak of the stretch a..b (noise removed). The -26 dB width
    (as in ITU-R SM.1541) ignores the far skirts that a 99 % power width picks up on very strong signals."""
    df = f[1] - f[0]
    q = np.clip(p_lin[a:b + 1] - noise_lin, 0, None)
    tot = q.sum()
    if tot <= 0:
        return None
    fc = float(np.sum(q * f[a:b + 1]) / tot)
    y = ps_db[a:b + 1]
    above = np.flatnonzero(y >= y.max() - 26.0)
    bw = float((above[-1] - above[0] + 1) * df)
    return {"centre": fc, "obw": max(df, bw), "power": float(tot),
            "peak_db": float(10 * np.log10(p_lin[a:b + 1].max() / noise_lin))}


def _box(y, sps, start):
    """Integrate-and-dump over one symbol at fractional spacing sps, starting at sample 'start'."""
    c = np.concatenate(([0.0], np.cumsum(y, dtype=np.float64)))
    t = start + np.arange(0, (len(y) - start - sps - 1) / sps) * sps
    if len(t) == 0:
        return np.zeros(0)
    return np.interp(t + sps, np.arange(len(c)), c) - np.interp(t, np.arange(len(c)), c)


def _match(bits, pat, maxerr):
    """Start indices where bits match pat (or its inverse) with <= maxerr symbol errors."""
    L = len(pat)
    if len(bits) < L:
        return np.zeros(0, int), np.zeros(0, int)
    w = np.lib.stride_tricks.sliding_window_view(bits, L)
    err = np.count_nonzero(w != pat, axis=1)
    return np.flatnonzero(err <= maxerr), np.flatnonzero(L - err <= maxerr)


def _clusters(pos, tol):
    if len(pos) == 0:
        return 0
    pos = np.sort(np.asarray(pos, float))
    return int(1 + np.count_nonzero(np.diff(pos) > tol))


# ------------------------------------------------------------------ the analysis
def analyse(x, fs, dbm_k=0.0, afc=0.0):
    """x: complex IQ at fs with the tuned frequency at 0 Hz. Returns a dict for the UI."""
    t0 = time.time()
    x = np.asarray(x, np.complex64)
    dur = len(x) / fs
    res = {"secs": round(dur, 1), "notes": [], "evidence": [], "meas": {}, "sync": {}, "others": []}
    f, p = _psd(x, fs)
    df = f[1] - f[0]
    p_db = 10 * np.log10(p + 1e-20)
    floor = float(np.median(p_db))
    noise_lin = 10 ** (floor / 10)
    ps_db = 10 * np.log10(_smooth(p, max(1, int(600 / df))) + 1e-20)
    regs = []
    for a, b in _regions(f, ps_db, floor):
        st = _band_stats(f, p, ps_db, noise_lin, a, b)
        if st:
            regs.append(st)
    # spectrum around the channel for the UI plot (+-25 kHz, ~250 points)
    sel = np.abs(f) <= 25_000
    g = max(1, int(np.ceil(np.count_nonzero(sel) / 250)))
    ys = ps_db[sel][: np.count_nonzero(sel) // g * g].reshape(-1, g).max(axis=1)
    res["psd"] = {"f0": float(f[sel][0]), "df": float(df * g), "db": np.round(ys - floor, 1).tolist()}
    # the signal on the tuned channel: the strongest stretch whose centre is within 7.5 kHz of the dial
    tgt = None
    for r in regs:
        if abs(r["centre"]) <= 7500 and (tgt is None or r["power"] > tgt["power"]):
            tgt = r
    for r in sorted(regs, key=lambda r: -r["peak_db"]):
        if r is not tgt and abs(r["centre"]) > 3000:
            res["others"].append({"offset": round(r["centre"] + afc), "bw": round(r["obw"]), "snr": round(r["peak_db"], 1)})
    res["others"] = res["others"][:8]
    if tgt is None:
        res.update(mode=None, name="No signal on this channel", conf="none",
                   explain="Nothing rose more than 6 dB above the noise within ±7.5 kHz of the tuned frequency "
                           "during the capture." + (" Signals elsewhere in view are listed below – click one to tune "
                                                     "to it and analyse again." if res["others"] else ""))
        return res
    fc, obw = tgt["centre"], tgt["obw"]
    res["meas"].update(offset_hz=round(fc + afc), obw_hz=round(obw), snr_db=round(tgt["peak_db"], 1),
                       dbm=round(10 * np.log10(tgt["power"] + 1e-20) + dbm_k, 1))

    # ---- isolate the channel at 48 kHz
    dec = max(1, int(round(fs / FS)))
    n = np.arange(len(x))
    z = x * np.exp(-2j * np.pi * fc / fs * n).astype(np.complex64)
    if dec > 1:
        h = firwin(8 * dec + 1, 0.45 * FS, fs, beta=7.0).astype(np.float32)
        z = np.convolve(z, h, "same")[::dec]
    cut = float(min(14_000.0, max(3_000.0, 0.62 * obw + 800.0)))
    hc = firwin(193, cut, FS, beta=7.0).astype(np.float32)
    z = np.convolve(z, hc, "same").astype(np.complex64)
    noise_ch = noise_lin * (2 * cut / df)                      # noise power inside the channel filter

    # ---- activity: 1 ms power blocks
    nb = len(z) // 48
    pb = np.mean(np.abs(z[:nb * 48].reshape(nb, 48)) ** 2, axis=1)
    on = pb > noise_ch * 10 ** 0.6
    on = np.convolve(on.astype(float), np.ones(3) / 3, "same") > 0.5     # drop 1 ms specks
    duty = float(on.mean()) if nb else 0.0
    res["meas"]["duty"] = round(duty, 2)
    if duty < 0.02:
        res.update(mode=None, name="Signal too brief to analyse", conf="none",
                   explain="The channel was only on for a moment during the capture. Analyse again while it is active, "
                           "or use a longer capture.")
        return res
    tdma = _bursts(on)
    if tdma:
        res["meas"]["bursts"] = tdma
    # contiguous on-segments, each at least 20 ms (samples at 48 kHz)
    segs = []
    i = 0
    while i < nb:
        if on[i]:
            j = i
            while j < nb and on[j]:
                j += 1
            if j - i >= 20:
                segs.append(z[(i + 2) * 48:(j - 2) * 48])      # without the key-up / key-down ramps
            i = j
        else:
            i += 1
    if not segs:
        segs = [z]
    zon = np.concatenate(segs)
    p_on = float(np.mean(np.abs(zon) ** 2))
    snr_ch = max(0.1, (p_on - noise_ch) / noise_ch)
    res["meas"]["snr_ch_db"] = round(10 * math.log10(snr_ch), 1)

    # ---- envelope
    a = np.abs(zon)
    cv = float(np.std(a) / (np.mean(a) + 1e-12))
    cv_noise = 1 / math.sqrt(2 * snr_ch)                        # what the noise alone adds
    cv_sig = math.sqrt(max(0.0, cv ** 2 - cv_noise ** 2))
    res["meas"]["env_var"] = round(cv_sig, 2)
    const_env = cv_sig < 0.18
    if dur * duty > 0.3 and fs >= 2 * 14_000:
        tq, tsync = _tetra(x, fs, fc)
    else:
        tq, tsync = 0.0, 0
    res["meas"]["dqpsk_fit"] = round(tq, 2)

    # ---- FM discriminator, per segment
    discs = []
    for s in segs:
        if len(s) < 200:
            continue
        d = np.angle(s[1:] * np.conj(s[:-1])) * FS / (2 * np.pi)
        discs.append(d.astype(np.float32))
    dall = np.concatenate(discs) if discs else np.zeros(1, np.float32)
    off_fm = float(np.median(dall))
    discs = [d - off_fm for d in discs]
    dall = dall - off_fm
    dsm = _smooth(dall, 5)
    dev_rms = float(np.sqrt(np.mean(dsm ** 2)))
    dev_pk = float(np.percentile(np.abs(dsm), 99))
    res["meas"]["dev_rms_hz"] = round(dev_rms)
    res["meas"]["dev_pk_hz"] = round(dev_pk)
    audio = _audio(discs)
    ffsk = audio["ffsk"]

    # ---- symbol rate and FSK levels
    baud, line = _baud(discs) if dev_rms >= 120 else (None, 0.0)
    if audio["ctcss"] and not baud:
        res["meas"]["ctcss"] = audio["ctcss"]
    if baud:
        res["meas"]["baud"] = baud
        res["meas"]["baud_line"] = round(line, 1)
        lv = _levels(discs, baud)
        res["meas"].update(lv)

    # ---- sync words
    sync = _syncs(discs, sum(len(d) for d in discs) / FS) if dev_rms >= 120 else {}
    if ffsk > 0.75:
        nm = _mpt1327(discs)
        if nm:
            sync["mpt1327"] = {"hits": nm, "detail": {"SYNC/SYNT": nm}}
    if obw > 12_000 and not const_env:
        sync = {}                       # wide PSK (TETRA): its random phase data imitates short FSK sync words
    if tsync:
        sync["tetra"] = {"hits": tsync, "detail": {"sync bursts": tsync}, "need": 1}
    # keep only sync finds that compete with the best (a DMR sync contains shorter patterns, e.g. M17's)
    if sync:
        top = max(v["hits"] / v.get("need", 2) for v in sync.values())
        sync = {k: v for k, v in sync.items() if v["hits"] / v.get("need", 2) >= 0.25 * top}
    res["sync"] = sync
    res["analysis_ms"] = round(1000 * (time.time() - t0))
    _verdict(res, sync, const_env=const_env, cv=cv_sig, tq=tq, ffsk=ffsk, speech=audio["speech"],
             baud=baud, obw=obw, dev_rms=dev_rms, tdma=tdma)
    return res


def _bursts(on):
    """TDMA timing from the 1 ms on/off pattern: {'len_ms', 'period_ms', 'kind'} or None."""
    s = on.astype(float)
    if len(s) < 300 or not 0.15 < s.mean() < 0.9:
        return None
    runs, i = [], 0
    while i < len(s):
        if s[i]:
            j = i
            while j < len(s) and s[j]:
                j += 1
            runs.append(j - i)
            i = j
        else:
            i += 1
    if len(runs) < 4:
        return None
    y = s - s.mean()
    ac = np.correlate(y, y, "full")[len(y) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = 20, min(250, len(ac) - 1)
    k = lo + int(np.argmax(ac[lo:hi]))
    if ac[k] < 0.35:
        return None
    blen = float(np.median(runs))
    out = {"len_ms": round(blen, 1), "period_ms": k}
    if 50 <= k <= 70 and 20 <= blen <= 34:
        out["kind"] = "dmr"                 # 30 ms slot, 27.5 ms burst, every 60 ms
    elif 52 <= k <= 61 and 8 <= blen <= 18:
        out["kind"] = "tetra"               # 14.17 ms slot, 56.67 ms frame
    return out


def _audio(discs):
    """FM content: FFSK (MPT1327 1200/1800 Hz tones), speech-like audio, CTCSS tone."""
    d = np.concatenate(discs) if discs else np.zeros(0)
    out = {"ffsk": 0.0, "speech": 0.0, "ctcss": None}
    if len(d) < FS // 2:
        return out
    n = int(2 ** math.floor(math.log2(min(len(d), FS * 8))))
    seg = d[:n] - np.mean(d[:n])
    sp = np.abs(np.fft.rfft(seg * np.hanning(n))) ** 2
    fr = np.fft.rfftfreq(n, 1 / FS)

    def band(lo, hi):
        return float(sp[(fr >= lo) & (fr < hi)].sum())
    voice = band(300, 3000)
    tot = band(30, 8000) + 1e-12
    # FFSK (1200 / 1800 Hz tones keyed at 1200 baud) packs ~90 % of the audio into 1-2 kHz; speech ~35 %
    out["ffsk"] = round(band(1000, 2000) / (voice + 1e-12), 2)
    # speech: most of the energy in 300-3000 Hz, and the level changes syllable by syllable
    env = np.abs(_smooth(np.abs(seg), 480))[::480]
    mod = float(np.std(env) / (np.mean(env) + 1e-12)) if len(env) > 10 else 0.0
    out["speech"] = round((voice / tot) * min(1.0, mod / 0.35), 2)
    # CTCSS: a narrow peak between 60 and 260 Hz
    sel = (fr >= 60) & (fr <= 260)
    if np.any(sel):
        ss = sp[sel]
        k = int(np.argmax(ss))
        if ss[k] > 25 * np.median(ss) and ss[k] > 0.002 * tot:
            fpk = float(fr[sel][k])
            near = min(CTCSS, key=lambda c: abs(c - fpk))
            if abs(near - fpk) <= max(1.5, 1.5 * FS / n):
                out["ctcss"] = near
    return out


def _baud(discs):
    """Symbol rate from the spectral line in |d/dt| of the discriminator (one per symbol transition).
    Measured over 100 ms chunks whose powers are added, so a drifting or restarting symbol clock
    (transmitter clock error, TDMA bursts) does not smear the line away."""
    CH = FS // 10
    chunks = []
    for d in discs:
        if len(d) < FS // 50:
            continue
        for k in range(0, max(1, len(d) - CH // 2), CH):
            c = d[k:k + CH]
            if len(c) >= FS // 50:
                chunks.append(c)
    if not chunks:
        return None, 0.0
    chunks = chunks[:60]
    ratios = {}
    for b in BAUDS:
        num, den = 0.0, 0.0
        for d in chunks:
            y = np.abs(np.diff(_smooth(d, max(1, int(FS / b / 4)))))
            y = y - y.mean()
            t = np.arange(len(y)) / FS
            num += abs(np.sum(y * np.exp(-2j * np.pi * b * t))) ** 2
            den += np.mean([abs(np.sum(y * np.exp(-2j * np.pi * b * k * t))) ** 2 for k in (0.9, 0.93, 1.07, 1.1)])
        ratios[b] = num / (den + 1e-12)          # line power vs. the spectrum just beside it
    best = max(ratios, key=ratios.get)
    best_r = ratios[best]
    if best_r < 6.0:
        return None, best_r
    # a line at 2x or 4x the real rate (e.g. 2400 baud data with long runs) - take the lowest rate that has one
    for b in BAUDS:
        if b < best and best % b == 0 and ratios[b] >= max(6.0, 0.2 * best_r):
            return b, ratios[b]
    return best, best_r


def _levels(discs, baud):
    """FSK levels and deviation, from integrate-and-dump symbols at the best timing."""
    sps = FS / baud
    vals = []
    for d in discs:
        if len(d) < sps * 20:
            continue
        best = None
        for ph in np.arange(8) * sps / 8:
            v = _box(d, sps, ph) / sps
            score = float(np.mean(np.abs(v)))
            if best is None or score > best[0]:
                best = (score, v)
        vals.append(best[1])
    if not vals:
        return {}
    v = np.abs(np.concatenate(vals))
    o = float(np.percentile(v, 92))
    r = v / (o + 1e-9)
    inner = float(np.mean(r < 0.55))
    outer = v[r >= 0.65]
    out = {"levels": 4 if inner > 0.33 else 2, "inner_frac": round(inner, 2),
           "dev_outer_hz": round(float(np.median(outer))) if len(outer) else None}
    if out["levels"] == 4:
        inn = v[(r > 0.15) & (r < 0.55)]
        out["dev_inner_hz"] = round(float(np.median(inn))) if len(inn) else None
    return out


def _syncs(discs, on_secs):
    """Count sync words: long ones directly (<= 1 symbol error), short ones only when they repeat at the
    frame period (as autodetect.py does for Auto mode)."""
    found = {}
    sym_cache = {}

    def symbols(d, baud, ph):
        key = (id(d), baud, ph)
        if key not in sym_cache:
            sym_cache[key] = (_box(d, FS / baud, ph * FS / baud / 8) > 0).astype(np.int8)
        return sym_cache[key]

    groups = {}
    for mode, lab, baud, pat in LONG_SYNCS:
        groups.setdefault((mode, lab, baud), []).append(pat)
    for (mode, lab, baud), pats in groups.items():
        tol = 0.6 * FS / baud
        pos = []
        maxerr = 0                      # one allowed error lets random 4FSK data imitate a sync a few times
        base = 0
        for d in discs:
            for ph in range(8):
                s = symbols(d, baud, ph)
                for pat in pats:
                    a, b = _match(s, _sym(pat), maxerr)
                    for idx in np.concatenate((a, b)):
                        pos.append(base + ph * FS / baud / 8 + idx * FS / baud)
            base += len(d) + 10 * FS
        n = _clusters(pos, tol)
        if n:
            e = found.setdefault(mode, {"hits": 0, "detail": {}})
            e["hits"] += n
            e["detail"][lab] = e["detail"].get(lab, 0) + n
    for mode, baud, per, pats, need in SHORT_SYNCS:
        ps = [_sym(p) for p in pats]
        best = 0
        for d in discs:
            if len(d) < per * 3 * FS / baud:
                continue
            for ph in range(8):
                s = symbols(d, baud, ph)
                res = np.zeros(per, np.int32)
                for p in ps:
                    for inv in (False, True):
                        q = 1 - p if inv else p
                        a, _ = _match(s, q, 0)
                        np.add.at(res, (a + len(q)) % per, 1)
                best = max(best, int(np.max(res + np.roll(res, 1))))
        # a real signal repeats its sync in (nearly) every frame; chance matches in random 4FSK data stay
        # under ~8 on the best timing, so ask for a third of the frames that were on air, and at least 8
        frames_on = on_secs * baud / per
        need_here = max(8, int(round(0.3 * frames_on)))
        if best >= need_here:
            found[mode] = {"hits": best, "detail": {"frames on one timing": best}, "need": need_here}
    # a long sync must appear at least twice (once can be chance in a 4 s capture of noise)
    return {m: v for m, v in found.items() if v["hits"] >= 2}


def _mpt1327(discs):
    """MPT1327: FFSK 1200 baud (1200 Hz = 1, 1800 Hz = 0) -> 16-bit SYNC / SYNT codewords."""
    hits = 0
    sps = FS / 1200
    for d in discs:
        if len(d) < sps * 64:
            continue
        a = d - d.mean()
        t = np.arange(len(a)) / FS
        e = []
        for ftone in (1200.0, 1800.0):
            y = a * np.exp(-2j * np.pi * ftone * t)
            c = np.concatenate(([0], np.cumsum(y)))
            e.append(c)
        pos = []
        for ph in range(8):
            st = ph * sps / 8 + np.arange(0, (len(a) - sps - 2) / sps) * sps
            st = st[st + sps < len(a)]
            i0, i1 = st.astype(int), (st + sps).astype(int)
            p12 = np.abs(e[0][i1] - e[0][i0])
            p18 = np.abs(e[1][i1] - e[1][i0])
            bits = (p12 > p18).astype(np.int8)
            for pat in MPT_SYNC:
                m, _ = _match(bits, _sym(pat.replace("0", "3")), 0)
                pos += list(st[m])
        hits += _clusters(pos, 0.6 * sps)
    return hits if hits >= 3 else 0


def _tetra(x, fs, fc):
    """pi/4-DQPSK fit and TETRA sync bursts found by tetra.py (0, 0 if the module is missing)."""
    try:
        import tetra as tetralib
    except Exception:
        return 0.0, 0
    n = np.arange(len(x))
    y = x * np.exp(-2j * np.pi * fc / fs * n).astype(np.complex64)
    ch = tetralib.TetraChannel(fs)
    q = []
    step = int(fs * 0.25)
    for k in range(0, len(y), step):
        ch.feed(y[k:k + step])
        q.append(ch.demod.quality)
    return (float(np.median(q)) if q else 0.0), int(ch.demod.sync_count)


# ------------------------------------------------------------------ verdict
def _verdict(res, sync, const_env, cv, tq, ffsk, speech, baud, obw, dev_rms, tdma):
    m = res["meas"]
    ev = res["evidence"]
    if sync:                            # the symbol measurements only make sense for the FSK modes
        best = max(sync, key=lambda k: sync[k]["hits"] / sync[k].get("need", 2))
        if best in ("tetra", "mpt1327"):
            baud = None
            for k in ("baud", "baud_line", "levels", "inner_frac", "dev_outer_hz", "dev_inner_hz"):
                m.pop(k, None)
            if best == "mpt1327":
                m["baud"], m["levels"] = 1200, "FFSK"
        elif best == "pocsag":
            lab = max(sync["pocsag"]["detail"], key=sync["pocsag"]["detail"].get)
            baud = int(lab.split()[1])
            m["baud"], m["levels"] = baud, 2
            m.pop("dev_inner_hz", None)
    on_txt = "on all the time" if m["duty"] > 0.9 else "on {:.0f}% of the capture".format(m["duty"] * 100)
    ev.append(f"Bandwidth ≈ {obw / 1000:.1f} kHz, {m['snr_ch_db']:.0f} dB signal-to-noise in the channel, {on_txt}")
    if tdma:
        ev.append(f"Bursts of {tdma['len_ms']:.0f} ms every {tdma['period_ms']} ms"
                  + (" – DMR TDMA timing" if tdma.get("kind") == "dmr" else " – TETRA TDMA timing" if tdma.get("kind") == "tetra" else ""))
    ev.append("Constant envelope (FM / FSK)" if const_env else f"Varying envelope ({cv:.2f}) – phase / amplitude modulation")
    if baud:
        lv = m.get("levels")
        ev.append(("FFSK (1200/1800 Hz tones)" if lv == "FFSK" else f"{lv or '?'}-level FSK") + f" at {baud} baud" + (f", outer deviation ≈ ±{m['dev_outer_hz']} Hz" if m.get("dev_outer_hz") else ""))
    for k, v in sorted(sync.items(), key=lambda kv: -kv[1]["hits"]):
        det = ", ".join(f"{lab} ×{n}" for lab, n in sorted(v["detail"].items(), key=lambda kv: -kv[1]))
        ev.append(f"{NAMES.get(k, k)} sync found: {det}")

    def done(mode, conf, explain, name=None, extra=None):
        res.update(mode=AURX_MODE.get(mode), id=mode, name=name or NAMES.get(mode, mode), conf=conf, explain=explain)
        if extra:
            res["detail"] = extra

    # 1) sync words: proof
    if sync:
        best = max(sync, key=lambda k: sync[k]["hits"] / sync[k].get("need", 2))
        hits = sync[best]["hits"]
        det = sync[best]["detail"]
        if best == "dmr":
            bs = det.get("Repeater (BS)", 0)
            ms = det.get("Mobile (MS)", 0)
            dm = det.get("Direct TS1", 0) + det.get("Direct TS2", 0)
            role = max((bs, "a repeater / base station output"), (ms, "a mobile transmitting to a repeater (repeater input)"),
                       (dm, "direct mode (simplex, no repeater)"))[1]
            cont = m.get("duty", 0) > 0.9
            done("dmr", "confirmed", f"DMR frame sync found {hits} times – this is {role}." +
                 (" It transmits continuously: if nothing appears in Last Heard it is idle, or a Capacity Plus / "
                  "Connect Plus / Tier III control channel (voice goes out on other frequencies)." if cont and bs >= ms else ""),
                 extra={"role": role})
        elif best == "tetra":
            done("tetra", "confirmed", f"TETRA synchronisation bursts decoded ({hits}). AuRX's TETRA mode shows the network "
                 "(country, operator, cell); the traffic itself is usually encrypted.")
        elif best == "mpt1327":
            done("mpt1327", "confirmed", f"MPT1327 codeword sync found {hits} times in 1200 baud FFSK. This is an analogue "
                 "trunked radio control or traffic channel. AuRX's MPT1327 mode decodes it and can follow the calls; the voice is plain FM on the traffic channels.",
                 name="MPT1327 trunking (FFSK)")
        else:
            done(best, "confirmed", f"{NAMES[best]} sync word found {hits} times.")
        return
    # 2) features
    if dev_rms < 120 and const_env and not baud:
        done("carrier", "likely", "A steady carrier with almost no frequency or amplitude change – unmodulated (or a "
             "keyed-up transmitter with no audio, a beacon or a spur).")
        res["mode"] = None
        return
    if ffsk > 0.75:
        done("mpt1327", "likely", "Strong 1200 Hz and 1800 Hz tones in the FM audio – 1200 baud FFSK data. In the UK this "
             "is almost always MPT1327 trunking (business / utilities radio).", name="FFSK data – probably MPT1327")
        return
    if obw > 15_000 and (not const_env or tq >= 0.45) or (tdma and tdma.get("kind") == "tetra" and not const_env):
        done("tetra", "likely" if tq >= 0.45 and obw > 15_000 else "possible",
             f"Varying envelope, {obw / 1000:.0f} kHz wide" + (f", fits π/4-DQPSK ({tq:.2f})" if tq else "") +
             " – the TETRA signature (18 ksym/s π/4-DQPSK in 25 kHz). No sync burst decoded: try the TETRA mode or a longer capture.")
        return
    lv = m.get("levels")
    dv = m.get("dev_outer_hz") or 0
    if baud == 4800 and lv == 4:
        if tdma and tdma.get("kind") == "dmr":
            done("dmr", "likely", "4FSK at 4800 baud in 30 ms TDMA bursts – that is DMR (a mobile or direct-mode "
                 "transmitter). No sync word was read cleanly; the signal may be weak or distorted.")
        else:
            done("dmr", "possible", "4FSK at 4800 baud: the DMR / P25 / Fusion / NXDN96 / M17 family, but no sync word "
                 "was recognised. Try Auto mode, or improve the signal (gain, antenna) and analyse again.",
                 name="4FSK 4800 baud (DMR family)")
            res["mode"] = "auto"
        return
    if baud == 2400 and lv == 4:
        done("nxdn48", "possible", "4FSK at 2400 baud in a narrow channel: NXDN48 or dPMR (6.25 kHz digital). "
             "No sync word recognised – try Auto mode.", name="4FSK 2400 baud (NXDN48 / dPMR)")
        res["mode"] = "auto"
        return
    if baud == 4800 and lv == 2:
        done("dstar", "possible", "2-level (GMSK) at 4800 baud – the D-STAR signature, but no D-STAR sync was found.")
        return
    if baud in (512, 1200, 2400) and lv == 2 and dv > 2500:
        done("pocsag", "possible", f"2FSK at {baud} baud with wide (±{dv} Hz) deviation – looks like a POCSAG pager "
             "transmitter, but no POCSAG sync codeword was found.")
        return
    if speech > 0.35 and const_env:
        tone = f" with a {m['ctcss']} Hz CTCSS tone" if m.get("ctcss") else ""
        done("fm", "likely", f"Constant-envelope FM carrying speech-like audio{tone}, and no digital symbol clock – "
             "analogue FM voice.", name="Analogue FM voice" + (f" (CTCSS {m['ctcss']} Hz)" if m.get("ctcss") else ""))
        return
    if baud:
        done("unknown", "possible", f"A {lv or '?'}-level FSK data signal at {baud} baud that matches none of the modes "
             "AuRX knows.", name=f"{lv or '?'}FSK {baud} baud data (unidentified)")
        res["mode"] = None
        return
    if const_env and m.get("ctcss"):
        done("fm", "likely", f"Constant-envelope FM with a {m['ctcss']} Hz CTCSS tone – analogue FM (no speech during the capture).",
             name=f"Analogue FM (CTCSS {m['ctcss']} Hz)")
        return
    done("unknown", "none", "No symbol clock, sync word or speech pattern was found. The signal may be too weak, "
         "too short, or a mode AuRX doesn't know. Try a longer capture while it is active.", name="Unidentified")
    res["mode"] = None


# ------------------------------------------------------------------ capture front end for the app
class ModeAnalyser:
    """Collects the receiver's wide view for a few seconds on request, then analyses it on a worker thread.
    Emits 'modeid' events: {'state': 'capturing', 'progress'} ... {'state': 'done', 'result'} or {'state': 'error'}."""

    MAX_SECS = 10.0

    def __init__(self, emit, post_log):
        self.emit, self.post_log = emit, post_log
        self.lock = threading.Lock()
        self.want = 0.0
        self.busy = False
        self.last = None
        self._clear()

    def _clear(self):
        self.bufs, self.n, self.fs, self.freq, self.dbm_k, self.afc, self.t_push = [], 0, None, None, 0.0, 0.0, 0.0

    def start(self, secs=4.0):
        with self.lock:
            if self.busy:
                return False
            self._clear()
            self.want = float(min(self.MAX_SECS, max(1.0, secs)))
        self.emit("modeid", {"state": "capturing", "progress": 0.0, "secs": self.want})
        return True

    def cancel(self, why="Cancelled"):
        with self.lock:
            active = self.want > 0
            self.want = 0.0
            self._clear()
        if active:
            self.emit("modeid", {"state": "error", "error": why})

    def feed(self, wide, fs, freq, dbm_k=0.0, afc=0.0):
        if not self.want:
            return
        with self.lock:
            if not self.want:
                return
            if self.fs is None:
                self.fs, self.freq, self.dbm_k, self.afc = float(fs), float(freq), float(dbm_k), float(afc)
            retuned = float(fs) != self.fs or abs(float(freq) - self.freq) > 1.0
            if retuned:
                self.want = 0.0
                self._clear()
            else:
                self.bufs.append(np.asarray(wide, np.complex64).copy())
                self.n += len(wide)
                need = self.want * self.fs
                now = time.time()
                if self.n >= need:
                    x = np.concatenate(self.bufs)[: int(need)]
                    args = (x, self.fs, self.freq, self.dbm_k, self.afc)
                    self.want = 0.0
                    self.busy = True
                    self._clear()
                    threading.Thread(target=self._work, args=args, daemon=True).start()
                elif now - self.t_push > 0.25:
                    self.t_push = now
                    self.emit("modeid", {"state": "capturing", "progress": round(self.n / need, 2), "secs": self.want})
        if retuned:
            self.emit("modeid", {"state": "error", "error": "The frequency changed during the capture – analyse again."})

    def _work(self, x, fs, freq, dbm_k, afc):
        self.emit("modeid", {"state": "analysing"})
        try:
            r = analyse(x, fs, dbm_k, afc)
            r["freq"] = freq
            r["t"] = time.time()
            self.last = r
            self.emit("modeid", {"state": "done", "result": r})
            self.post_log(f"Mode ID {freq / 1e6:.5f} MHz: {r['name']} ({r['conf']})", "info")
        except Exception as e:
            self.emit("modeid", {"state": "error", "error": f"Analysis failed: {e}"})
        finally:
            self.busy = False
