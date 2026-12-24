"""Measure how long each preset takes per block, as in the audio callback."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from voicechange.effects import Effect
from voicechange.effects.base import SAMPLERATE

if TYPE_CHECKING:
    from voicechange.rvc.realtime import StreamingConverter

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


@dataclass(frozen=True)
class RVCBenchResult:
    chunk_ms: float
    margin_ms: float
    mean_ms: float
    p99_ms: float
    max_ms: float
    stages_ms: dict[str, float] = field(default_factory=dict)  # mean per chunk

    @property
    def rtf(self) -> float:
        return self.mean_ms / self.chunk_ms

    def ok(self, callback_ms: float) -> bool:
        """The output must be ready before the head start runs out (ADR 0005)."""
        return self.p99_ms + callback_ms <= self.margin_ms

    def format(self, callback_ms: float) -> str:
        verdict = "OK" if self.ok(callback_ms) else "SLOW: raise --margin-ms or --block-ms"
        stages = ", ".join(f"{name} {ms:.1f}" for name, ms in self.stages_ms.items())
        return (
            f"Chunk {self.chunk_ms:.0f} ms: {self.mean_ms:.1f} ms mean, {self.p99_ms:.1f} p99, "
            f"{self.max_ms:.1f} max (RTF {self.rtf:.2f}).\n"
            + (f"Mean per stage (ms): {stages}.\n" if stages else "")
            + f"Needs p99 + callback block ({callback_ms:.1f} ms) <= margin "
            f"({self.margin_ms:.0f} ms): {verdict}"
        )


def bench_rvc(sc: StreamingConverter, audio: np.ndarray, warmup: int = 3) -> RVCBenchResult:
    """Time `sc.process_chunk` over `audio`. Disable the silence gate to time the model."""
    from voicechange.rvc.realtime import STAGES

    sc.reset()
    x = audio[:, 0]
    chunks = [x[i : i + sc.chunk] for i in range(0, len(x) - sc.chunk + 1, sc.chunk)]
    if not chunks:
        raise ValueError(f"audio is shorter than one chunk ({sc.chunk} samples)")
    for chunk in chunks[:warmup]:
        sc.process_chunk(chunk)
    times = np.empty(len(chunks))
    sc.stage_s[:] = 0
    for i, chunk in enumerate(chunks):
        start = time.perf_counter()
        sc.process_chunk(chunk)
        times[i] = time.perf_counter() - start
    ms = 1000 * times
    return RVCBenchResult(
        chunk_ms=1000 * sc.chunk / SAMPLERATE,
        margin_ms=1000 * sc.stream.margin_s,
        mean_ms=float(ms.mean()),
        p99_ms=float(np.percentile(ms, 99)),
        max_ms=float(ms.max()),
        stages_ms=dict(zip(STAGES, (1000 * sc.stage_s / len(chunks)).tolist(), strict=True)),
    )
