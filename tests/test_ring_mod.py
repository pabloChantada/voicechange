"""Tests for the hand-written `effects/ring_mod.py` (Chantada).

Expected interface (registered as "ring_mod" with `@register("ring_mod")`):

    RingMod(freq_hz: float, mix: float = 1.0)

    out[n] = (1 - mix) * x[n] + mix * x[n] * sin(2 * pi * freq_hz * n / 48000)

where n counts samples since creation or the last `reset()`: the modulator
phase must continue across blocks, otherwise every block boundary clicks.

Multiplying by a sine at f moves every input frequency F to F - f and F + f.
The generic contract (format, streaming = offline, reset, speed) is in
test_effects_contract.py.
"""

import numpy as np
import pytest
from conftest import blockwise

pytest.importorskip("voicechange.effects.ring_mod", reason="effects/ring_mod.py is not written yet")

from voicechange.effects import EffectError, create_effect  # noqa: E402

SR = 48_000


def spectrum(y: np.ndarray) -> np.ndarray:
    """Magnitude spectrum with 1 Hz bins (for a 1 s signal)."""
    return np.abs(np.fft.rfft(y[:, 0])) / len(y)


def test_matches_formula(sine):
    x = sine(440, 0.1)
    mix, f = 0.7, 50
    n = np.arange(len(x)).reshape(-1, 1)
    expected = (1 - mix) * x + mix * x * np.sin(2 * np.pi * f * n / SR)
    y = create_effect("ring_mod", {"freq_hz": f, "mix": mix}).process(x)
    np.testing.assert_allclose(y, expected, atol=1e-5)


def test_sidebands(sine):
    # 440 Hz x 50 Hz -> 390 Hz and 490 Hz; nothing left at 440 Hz with mix = 1.
    y = create_effect("ring_mod", {"freq_hz": 50, "mix": 1.0}).process(sine(440, 1.0))
    mag = spectrum(y)
    assert mag[390] > 0.1
    assert mag[490] > 0.1
    assert mag[440] < 1e-3


@pytest.mark.parametrize("blocksize", [1, 100, 333])
def test_phase_continues_across_blocks(sine, blocksize):
    x = sine(440, 0.1)
    offline = create_effect("ring_mod", {"freq_hz": 73, "mix": 1.0}).process(x)
    streamed = blockwise(create_effect("ring_mod", {"freq_hz": 73, "mix": 1.0}), x, blocksize)
    np.testing.assert_allclose(streamed, offline, atol=1e-5)


def test_phase_does_not_drift_over_a_long_time():
    # 10 minutes of blocks: a float32 phase counter would lose precision.
    effect = create_effect("ring_mod", {"freq_hz": 50, "mix": 1.0})
    block = np.ones((480, 1), dtype=np.float32)
    for _ in range(10 * 60 * 100):  # 100 blocks of 480 samples = 1 s
        effect.process(block)
    # The next block starts at exactly 600 s, where the 50 Hz modulator is back at phase 0.
    y = effect.process(block)
    expected = np.sin(2 * np.pi * 50 * np.arange(480) / SR).reshape(-1, 1)
    np.testing.assert_allclose(y, expected, atol=1e-3)


def test_mix_zero_is_passthrough(sine):
    x = sine(440, 0.1)
    y = create_effect("ring_mod", {"freq_hz": 50, "mix": 0.0}).process(x)
    np.testing.assert_allclose(y, x, atol=1e-7)


@pytest.mark.parametrize(
    "params",
    [
        {"freq_hz": 0},
        {"freq_hz": -50},
        {"freq_hz": 24_000},
        {"freq_hz": 50, "mix": 1.5},
        {"freq_hz": 50, "mix": -0.1},
    ],
)
def test_invalid_params_are_rejected(params):
    with pytest.raises(EffectError):
        create_effect("ring_mod", params)
