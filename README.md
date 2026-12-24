# AuRX

A multi-mode SDR receiver with a single-page web UI, by GM0OTB.

A Python engine (`dmr_app.py`) serves a self-contained web interface (`index.html`) and
decodes a wide range of modes from an SDR (SDRplay RSP, RTL-SDR, SpyServer). It also
transmits SSTV through a connected radio (Icom IC-9700 via CI-V, Yaesu FTDX10 via CAT).

Current version: `20261223.1740`

## Screenshots

The multi-mode receiver: live spectrum and waterfall, tuner, S-meter and memories
(shown in Demo mode with simulated 70 cm signals).

![AuRX receiver](screenshots/receiver.png)

Light (grey) theme:

![AuRX light theme](screenshots/light-theme.png)

SSTV transmit — mode set, picture preview, radio presets (IC-9700 / FTDX10) and CAT control:

![AuRX SSTV transmit](screenshots/sstv-tx.png)

## Features

- **Voice / digital:** FM, WFM broadcast (with RDS), AM/SSB/CW, DMR, D-STAR, Fusion/C4FM,
  P25, NXDN, dPMR, M17, TETRA, MPT-1327.
- **Data:** POCSAG, ACARS, AIS, ADS-B, APRS, radiosonde, LoRa/MeshCore, RTTY, DSC, FT8/FT4/WSPR.
- **SSTV receive** — Martin, Scottie, Robot, Wraase, PD and Pasokon families, with a gallery,
  auto-slant, manual start and live tuning aid. Audio source selectable: the SDR, or the
  radio's USB sound card.
- **SSTV transmit** — the same mode set, encoded with a continuous-phase oscillator and sent
  through the radio: CI-V / CAT PTT, automatic mode set (FM / USB / USB-D), radio presets
  (IC-9700, FTDX10), and a frequency-mirror that follows the radio's VFO.
- Spectrum + waterfall with selectable palettes, brightness/gain, adjustable height and speed.
- Light and dark themes.

## Layout

| File | Purpose |
|------|---------|
| `dmr_app.py` | Engine: HTTP/SSE server, config, SDR capture, decode dispatch |
| `index.html` | Single-file web UI (inline CSS/JS) |
| `sstv.py` | SSTV decoder |
| `sstv_tx.py` | SSTV encoder (image → audio) |
| `sstv_txrig.py` | Rig control for TX: CI-V (Icom) and CAT (Yaesu), PTT, mode, PTT audio |
| `sstv_rxaudio.py` | Capture SSTV audio from the radio's USB sound card |
| `sdrplay_direct.py`, `rtlsdr_direct.py`, `spyserver.py` | SDR front-ends |
| `*.py` | One module per decoded mode |

## Running

Requires Python 3.11+ with `numpy`, `sounddevice`, `pyserial` (and SoapySDR/SDRplay or an
RTL-SDR for live input):

```
pip install numpy sounddevice pyserial
python3 dmr_app.py
```

Then open the UI it prints (default `http://127.0.0.1:8737`).

## Licence

© GM0OTB. All rights reserved (update as you prefer).
