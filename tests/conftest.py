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


def make_noise(seconds: float, sr: int = SR, amplitude: float = 0.5, seed: int = 0) -> np.ndarray:
    """White noise in the internal format, peak <= amplitude."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-amplitude, amplitude, int(seconds * sr))
    return noise.astype(np.float32).reshape(-1, 1)


def blockwise(effect, audio: np.ndarray, blocksize: int) -> np.ndarray:
    """Feed `audio` to `effect` in blocks, as the audio callback would."""
    out = [effect.process(audio[i : i + blocksize]) for i in range(0, len(audio), blocksize)]
    return np.concatenate(out)


def tone_gain_db(effect, freq: float, seconds: float = 0.5) -> float:
    """Steady-state gain of `effect` at `freq`, in dB (first half discarded as transient)."""
    x = make_sine(freq, seconds, amplitude=0.5)
    y = effect.process(x)
    half = len(x) // 2
    rms_in = np.sqrt(np.mean(x[half:] ** 2))
    rms_out = np.sqrt(np.mean(y[half:] ** 2))
    return float(20 * np.log10(rms_out / rms_in))


@pytest.fixture
def noise() -> Callable[..., np.ndarray]:
    return make_noise
