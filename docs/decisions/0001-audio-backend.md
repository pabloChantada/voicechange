# 0001 — Audio backend: sounddevice over WASAPI

- Status: proposed
- Date: 2026-11-02
- Milestone: M0

## Context

We need full-duplex, low-latency audio on Windows (mic → processing → speakers / VB-Cable) driven by a callback, from Python. The internal format is mono float32 at 48 kHz (`SPEC.md` §2). Two decisions: which Python library, and which Windows host API.

## Options

### Library

| Option | Pros | Cons |
|---|---|---|
| **sounddevice** (PortAudio) | NumPy arrays in the callback, simple API, exposes latency, status flags and WASAPI settings, maintained | Needs the PortAudio shared library (bundled on Windows, `libportaudio2` on Linux) |
| PyAudio (PortAudio) | Well known | Bytes instead of NumPy, clunkier API, fewer WASAPI options |
| Native WASAPI (comtypes / pycaw / C extension) | Full control, exclusive mode | A lot of code, Windows-only, easy to get wrong |

### Host API (Windows)

| Option | Typical latency | Notes |
|---|---|---|
| **WASAPI shared** | ~10–30 ms | Modern default; goes through the Windows mixer, so the device rate is fixed by the system setting |
| WASAPI exclusive | lowest | Takes the device away from other apps (Discord, the game): bad for our use case |
| MME | 50–100+ ms | Legacy, always works, high latency |
| DirectSound | 30–60 ms | Legacy |
| WDM-KS | low | Fragile driver support |
| ASIO | very low | Needs an ASIO driver and a PortAudio build with ASIO; not bundled |

## Decision

- Use **sounddevice**.
- Prefer **WASAPI shared mode**. `voicechange devices` shows WASAPI devices by default (`--all` shows the rest).
- Input and output must belong to the same host API: PortAudio cannot open a duplex stream across host APIs. The CLI checks this before opening the stream (`audio/devices.py::validate_pair`).

## Consequences

- In WASAPI shared mode the stream sample rate must match the device's mixer rate. If a device is set to 44.1 kHz in Windows, opening it at 48 kHz fails. Options for the engine:
  1. `extra_settings=sd.WasapiSettings(auto_convert=True)`: Windows resamples for us (small extra latency/CPU).
  2. Fail with a clear message telling the user to set the device to 48 kHz in Windows sound settings.
  To be decided while writing `engine.py`; record the choice here.
- `sounddevice` is imported lazily outside the engine so tests and tooling run without PortAudio (WSL, CI).
- Exclusive mode and ASIO stay possible later via `WasapiSettings(exclusive=True)` or a custom PortAudio build, without changing the `AudioEngine` interface.
