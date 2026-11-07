"""Gain in decibels."""

from __future__ import annotations

import numpy as np

from voicechange.effects.base import Effect, register


@register("gain")
class Gain(Effect):
    def __init__(self, db: float = 0.0) -> None:
        self.db = db
        self.factor = np.float32(10 ** (db / 20))

    def process(self, block: np.ndarray) -> np.ndarray:
        return block * self.factor
