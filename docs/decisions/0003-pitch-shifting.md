# 0003 — Pitch shifting: Rubber Band (real-time mode) instead of pedalboard

- Status: accepted
- Date: 2026-11-08
- Milestone: M1

## Context

`SPEC.md` planned `pitch` with pedalboard. Measured with pedalboard 0.9.26 at 48 kHz, streaming with `reset=False`:

- `PitchShift` returns **nothing for the first ~49 000 samples (~1 s)** and the number of samples per call varies with the block size. Fine offline, useless for a live voice changer.
- `Reverb` streams correctly (same length out as in, no added delay), so pedalboard is kept for reverb.

## Options

| Option | Latency added | Quality | Cost |
|---|---|---|---|
| pedalboard `PitchShift` | ~1 s | good | none (already planned) |
| **Rubber Band real-time mode via `pylibrb`** | 48–88 ms in ±12 st (see below) | good, optional formant preservation | GPLv2 dependency (pedalboard is GPLv3 anyway); Windows wheels available |
| Own delay-line pitch shifter (two crossfaded taps) | ~20 ms | warbly, no formant control | ~60 lines |
| Own phase vocoder | ~40–50 ms | phasey on voice | most code |

## Decision

Rubber Band through `pylibrb`, options `PROCESS_REALTIME | ENGINE_FASTER | WINDOW_SHORT` (+ `FORMANT_PRESERVED` when `preserve_formants: true`).

Rubber Band hands output back in irregular chunks, so `effects/pitch.py` puts it through a FIFO with a head start of zeros:

- Total latency per instance = Rubber Band start delay + FIFO head start. It depends on the shift, so `__init__` measures it by running a twin stretcher on silence with chunks of 1024 and 512 samples (the sizes that need the most buffering) and adds a 512-sample margin. Measured: 48 ms at 0 st, 55 ms at −5, 63 ms at +7, 66 ms at −12, 88 ms at +12.
- The value is declared in `latency_samples`; `process_audio` compensates it offline.
- Output is bit-identical for any block size (Rubber Band's output does not depend on how input is chunked); blocks larger than 1024 are fed in pieces.
- If the FIFO ever runs dry the effect outputs silence and counts it in `underruns`. Tests check it stays 0 for harmonic tones, noise and on/off bursts, block sizes 256–4096, shifts ±12.
- Range limited to ±12 semitones: at ±24 latency reaches 160–180 ms and the measured head start was occasionally a few samples short.

## Consequences

- Every pitch-based preset adds ~50–65 ms on top of the ~55 ms the WASAPI stream reports (ADR 0001). Acceptable for the DSP demo; worth keeping in mind for M3, where RVC adds its own latency.
- Creating a `pitch` effect takes ~50 ms (latency probe). Presets must be built before the stream starts, never inside the callback; the planned "switch preset by keyboard" preloads all presets.
- New dependencies: `pylibrb` (pitch), `pedalboard` (reverb), `librosa` (dev, pyin in tests).
