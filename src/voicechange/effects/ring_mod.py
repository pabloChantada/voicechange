"""Ring modulator: multiply the voice by a sine wave.

    out[n] = (1 - mix) * x[n] + mix * x[n] * sin(2 * pi * freq_hz * n / 48000)

Every input frequency F becomes F - f and F + f, which sounds metallic.
The modulator phase is kept between blocks (float64, wrapped to [0, 2 pi)),
so block boundaries do not click and the phase does not drift over hours.
"""

from __future__ import annotations

import numpy as np

from voicechange.effects.base import SAMPLERATE, Effect, register

TWO_PI = 2 * np.pi


@register("ring_mod")
class RingMod(Effect):
    def __init__(self, freq_hz: float, mix: float = 1.0) -> None:
        if not 0 < freq_hz < SAMPLERATE / 2:
            raise ValueError(f"freq_hz must be between 0 and {SAMPLERATE // 2}, got {freq_hz}")
        if not 0 <= mix <= 1:
            raise ValueError(f"mix must be in [0, 1], got {mix}")
        self.freq_hz = freq_hz
        self.mix = mix
        self.step = TWO_PI * freq_hz / SAMPLERATE  # radians per sample
        self.phase = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        n = len(block)
        phases = self.phase + self.step * np.arange(n)
        self.phase = (self.phase + self.step * n) % TWO_PI
        modulator = np.sin(phases).astype(np.float32).reshape(-1, 1)
        return (1 - self.mix) * block + self.mix * block * modulator

    def reset(self) -> None:
        self.phase = 0.0
