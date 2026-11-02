"""Shared fixtures: synthetic signals with known properties."""

from collections.abc import Callable

import numpy as np
import pytest

SR = 48_000


def make_sine(f0: float, seconds: float, sr: int = SR, amplitude: float = 0.5) -> np.ndarray:
    """Mono sine in the internal format: float32, shape (n, 1)."""
    t = np.arange(int(seconds * sr)) / sr
    return (amplitude * np.sin(2 * np.pi * f0 * t)).astype(np.float32).reshape(-1, 1)


@pytest.fixture
def sine() -> Callable[..., np.ndarray]:
    return make_sine
