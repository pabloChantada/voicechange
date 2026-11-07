"""Feedback delay (echo).

    D = round(time_ms * 48)                      # delay in samples at 48 kHz
    wet[n] = x[n - D] + feedback * wet[n - D]
    out[n] = (1 - mix) * x[n] + mix * wet[n]

The delay line stores `x + feedback * wet`, so `wet` is just the value read
from D samples ago. Within a chunk of at most D samples nothing depends on a
value written in the same chunk, so each chunk is computed with numpy.
"""

from __future__ import annotations

import numpy as np

from voicechange.effects.base import SAMPLERATE, Effect, register

MAX_TIME_MS = 2000.0


@register("delay")
class Delay(Effect):
    def __init__(self, time_ms: float, feedback: float = 0.0, mix: float = 0.5) -> None:
        if not 0 < time_ms <= MAX_TIME_MS:
            raise ValueError(f"time_ms must be between 0 and {MAX_TIME_MS:.0f}, got {time_ms}")
        if not 0 <= feedback < 1:
            raise ValueError(f"feedback must be in [0, 1), got {feedback}")
        if not 0 <= mix <= 1:
            raise ValueError(f"mix must be in [0, 1], got {mix}")
        self.time_ms = time_ms
        self.feedback = np.float32(feedback)
        self.mix = np.float32(mix)
        self.delay_samples = max(1, round(time_ms * SAMPLERATE / 1000))
        self.line = np.zeros(self.delay_samples, dtype=np.float32)  # circular buffer
        self.pos = 0  # next slot to read (oldest) and then overwrite

    def process(self, block: np.ndarray) -> np.ndarray:
        x = block[:, 0]
        out = np.empty_like(block)
        d = self.delay_samples
        start = 0
        while start < len(x):
            # Contiguous chunk: at most D samples and never past the end of the buffer.
            n = min(len(x) - start, d - self.pos)
            chunk = x[start : start + n]
            wet = self.line[self.pos : self.pos + n].copy()
            self.line[self.pos : self.pos + n] = chunk + self.feedback * wet
            out[start : start + n, 0] = (1 - self.mix) * chunk + self.mix * wet
            self.pos = (self.pos + n) % d
            start += n
        return out

    def reset(self) -> None:
        self.line[:] = 0
        self.pos = 0
