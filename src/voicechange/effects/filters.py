"""Butterworth low-pass and high-pass filters (IIR, second-order sections).

The filter memory (`zi`) is carried from one block to the next, so processing
in blocks gives exactly the same result as processing the whole signal at once.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import signal

from voicechange.effects.base import SAMPLERATE, Effect, register

NYQUIST = SAMPLERATE / 2


class _Butterworth(Effect):
    btype: Literal["lowpass", "highpass"]

    def __init__(self, cutoff_hz: float, order: int = 2) -> None:
        if not 0 < cutoff_hz < NYQUIST:
            raise ValueError(f"cutoff_hz must be between 0 and {NYQUIST:.0f}, got {cutoff_hz}")
        if not 1 <= order <= 8:
            raise ValueError(f"order must be between 1 and 8, got {order}")
        self.cutoff_hz = cutoff_hz
        self.order = order
        self.sos = signal.butter(order, cutoff_hz, btype=self.btype, fs=SAMPLERATE, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))

    def process(self, block: np.ndarray) -> np.ndarray:
        y, self.zi = signal.sosfilt(self.sos, block[:, 0], zi=self.zi)
        return y.astype(np.float32).reshape(-1, 1)

    def reset(self) -> None:
        self.zi[:] = 0


@register("lowpass")
class LowPass(_Butterworth):
    btype = "lowpass"


@register("highpass")
class HighPass(_Butterworth):
    btype = "highpass"
