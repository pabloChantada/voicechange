"""Round-trip latency measurement: play probes on the output, record them on the input.

Wire the output back to the input, either digitally (output = CABLE Input,
input = CABLE Output with VB-Cable) or acoustically (speakers -> microphone).
The delay of each probe is found by cross-correlation, so it includes everything
the stream does not report: driver buffers, the Windows mixer, Bluetooth, etc.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

PROBE_S = 0.1  # length of each sweep
SPACING_S = 0.6  # distance between probes: must exceed the longest delay we expect
LEAD_S = 0.3  # silence before the first probe (stream start-up)
F_LOW, F_HIGH = 300.0, 6000.0  # within what any speaker, mic or voice codec passes
MIN_SCORE = 0.3  # normalized correlation below this = probe not found


class LatencyError(RuntimeError):
    """No probe came back: the output is not reaching the input."""


@dataclass(frozen=True)
class LatencyResult:
    delays: list[float]  # seconds, one per probe found
    probes: int  # probes played
    reported: tuple[float, float]  # (input, output) latency the stream reports, seconds
    missed_first: int = 0  # probes not found before the first one found

    @property
    def median(self) -> float:
        return float(np.median(self.delays))

    @property
    def longest_median(self) -> float:
        """The delay if the first probes were not lost but late.

        All probes are equal, so one that takes longer than SPACING_S is found in
        the place of the next one, SPACING_S too early, and the first is missing.
        """
        return self.median + self.missed_first * SPACING_S


def make_probe(sr: int, seconds: float = PROBE_S) -> np.ndarray:
    """Logarithmic sweep with short fades: a sharp, unambiguous correlation peak."""
    t = np.arange(int(seconds * sr)) / sr
    x = signal.chirp(t, F_LOW, seconds, F_HIGH, method="logarithmic")
    fade = int(0.005 * sr)
    ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    x[:fade] *= ramp
    x[-fade:] *= ramp[::-1]
    return (0.5 * x).astype(np.float32)


def make_playback(sr: int, repeats: int) -> tuple[np.ndarray, list[int]]:
    """Mono playback signal with `repeats` probes, and the sample where each starts."""
    probe = make_probe(sr)
    lead, spacing = int(LEAD_S * sr), int(SPACING_S * sr)
    starts = [lead + i * spacing for i in range(repeats)]
    out = np.zeros(lead + repeats * spacing, dtype=np.float32)
    for s in starts:
        out[s : s + len(probe)] = probe
    return out, starts


def find_delays(recorded: np.ndarray, starts: list[int], sr: int) -> list[float]:
    """Delay in seconds of each probe found in `recorded` (probes not found are skipped)."""
    return [d for d in _find_probes(recorded, starts, sr) if d is not None]


def _find_probes(recorded: np.ndarray, starts: list[int], sr: int) -> list[float | None]:
    """Delay in seconds of each probe, or None if it was not found."""
    probe = make_probe(sr).astype(np.float64)
    rec = np.asarray(recorded, dtype=np.float64).reshape(-1)
    window = int(SPACING_S * sr)
    energy = float(np.sum(probe**2))
    delays: list[float | None] = []
    for start in starts:
        seg = rec[start : start + window + len(probe)]
        if len(seg) < len(probe):
            delays.append(None)
            continue
        corr = signal.correlate(seg, probe, mode="valid", method="fft")
        # Normalize by the energy under the probe at each lag: 1.0 = perfect copy.
        seg_energy = np.convolve(seg**2, np.ones(len(probe)), mode="valid")
        score = corr / np.sqrt(energy * np.maximum(seg_energy, 1e-12))
        lag = int(np.argmax(score))
        delays.append(lag / sr if score[lag] >= MIN_SCORE else None)
    return delays


def record_roundtrip(
    input_device: int, output_device: int, playback: np.ndarray, sr: int, blocksize: int
) -> tuple[np.ndarray, tuple[float, float]]:
    """Play `playback` and record the input at the same time, with the same stream setup as `run`.

    Returns the recording (same length) and the latency the stream reports.
    """
    import threading

    import sounddevice as sd

    recorded = np.zeros_like(playback)
    pos = [0]
    done = threading.Event()

    def callback(indata, outdata, frames, time, status):
        # Real-time thread: only slicing into preallocated arrays.
        i = pos[0]
        n = max(0, min(frames, len(playback) - i))
        outdata[:n, 0] = playback[i : i + n]
        outdata[n:] = 0
        recorded[i : i + n] = indata[:n, 0]
        pos[0] = i + n
        if i + n >= len(playback):
            done.set()

    with sd.Stream(
        device=(input_device, output_device),
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        samplerate=sr,
        callback=callback,
    ) as stream:
        reported = tuple(stream.latency)
        done.wait(timeout=len(playback) / sr + 5)
    return recorded, reported


def measure(
    input_device: int, output_device: int, sr: int, blocksize: int, repeats: int = 5
) -> LatencyResult:
    playback, starts = make_playback(sr, repeats)
    recorded, reported = record_roundtrip(input_device, output_device, playback, sr, blocksize)
    found = _find_probes(recorded, starts, sr)
    delays = [d for d in found if d is not None]
    if not delays:
        raise LatencyError(
            "no probe came back. Route the output to the input (e.g. output = CABLE Input, "
            "input = CABLE Output) and check the volume is not muted."
        )
    missed_first = next(i for i, d in enumerate(found) if d is not None)
    return LatencyResult(
        delays=delays, probes=repeats, reported=reported, missed_first=missed_first
    )
