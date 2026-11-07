"""Reverb (pedalboard's Freeverb-style reverb), streamed block by block.

`dry_level` here is a plain gain: 1.0 leaves the voice as it was. pedalboard
(JUCE) multiplies its own dry level by 2, so we pass half of it.
"""

from __future__ import annotations

import numpy as np
from pedalboard import Reverb as _PedalboardReverb

from voicechange.effects.base import SAMPLERATE, Effect, register


def _check_unit(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@register("reverb")
class Reverb(Effect):
    def __init__(
        self,
        room_size: float = 0.5,
        damping: float = 0.5,
        wet_level: float = 0.33,
        dry_level: float = 1.0,
    ) -> None:
        for name, value in [
            ("room_size", room_size),
            ("damping", damping),
            ("wet_level", wet_level),
            ("dry_level", dry_level),
        ]:
            _check_unit(name, value)
        self.reverb = _PedalboardReverb(
            room_size=room_size, damping=damping, wet_level=wet_level, dry_level=dry_level / 2
        )

    def process(self, block: np.ndarray) -> np.ndarray:
        # pedalboard wants (channels, samples); reset=False keeps the tail between blocks.
        out = self.reverb(np.ascontiguousarray(block.T), SAMPLERATE, reset=False)
        return out.T.astype(np.float32, copy=False)

    def reset(self) -> None:
        self.reverb.reset()
