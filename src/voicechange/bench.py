"""Measure how long each preset takes per block, as in the audio callback."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from voicechange.effects import Effect
from voicechange.effects.base import SAMPLERATE

BUDGET_FRACTION = 0.25  # SPEC §6: mean time per block < 25 % of the block duration


@dataclass(frozen=True)
class BenchResult:
    name: str
    blocksize: int
    mean_ms: float
    p99_ms: float
    max_ms: float
    latency_ms: float

    @property
    def budget_ms(self) -> float:
        return 1000 * self.blocksize / SAMPLERATE

    @property
    def rtf(self) -> float:
        """Real-time factor: processing time / audio time. Must stay well below 1."""
        return self.mean_ms / self.budget_ms

    @property
    def ok(self) -> bool:
        return self.rtf < BUDGET_FRACTION


def synthetic_voice(seconds: float, f0: float = 150.0, seed: int = 0) -> np.ndarray:
    """Harmonic tone with slow vibrato plus a little noise, peak 0.5 (-6 dBFS)."""
    t = np.arange(int(seconds * SAMPLERATE)) / SAMPLERATE
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.03 * np.sin(2 * np.pi * 5 * t))) / SAMPLERATE
    x = sum(np.sin(k * phase) / k for k in range(1, 11))
    x = x + 0.02 * np.random.default_rng(seed).standard_normal(len(t))
    return (0.5 * x / np.abs(x).max()).astype(np.float32).reshape(-1, 1)


def bench_effect(
    name: str, effect: Effect, audio: np.ndarray, blocksize: int = 512, warmup: int = 10
) -> BenchResult:
    effect.reset()
    blocks = [audio[i : i + blocksize] for i in range(0, len(audio) - blocksize + 1, blocksize)]
    for block in blocks[:warmup]:
        effect.process(block)
    times = np.empty(len(blocks))
    for i, block in enumerate(blocks):
        start = time.perf_counter()
        effect.process(block)
        times[i] = time.perf_counter() - start
    times_ms = 1000 * times
    return BenchResult(
        name=name,
        blocksize=blocksize,
        mean_ms=float(times_ms.mean()),
        p99_ms=float(np.percentile(times_ms, 99)),
        max_ms=float(times_ms.max()),
        latency_ms=1000 * effect.latency_samples / SAMPLERATE,
    )


def format_results(results: list[BenchResult]) -> str:
    rows = [
        f"{'preset':<10} {'mean ms':>8} {'p99 ms':>8} {'max ms':>8} {'RTF':>6} "
        f"{'latency':>8}  ok (< {BUDGET_FRACTION:.0%} budget)"
    ]
    for r in results:
        rows.append(
            f"{r.name:<10} {r.mean_ms:>8.3f} {r.p99_ms:>8.3f} {r.max_ms:>8.3f} {r.rtf:>6.3f} "
            f"{r.latency_ms:>6.0f} ms  {'OK' if r.ok else 'SLOW'}"
        )
    return "\n".join(rows)
