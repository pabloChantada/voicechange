"""Tests for the hand-written `effects/delay.py` (Chantada).

Expected interface (registered as "delay" with `@register("delay")`):

    Delay(time_ms: float, feedback: float = 0.0, mix: float = 0.5)

    D = round(time_ms * 48)                      # delay in samples at 48 kHz
    wet[n] = x[n - D] + feedback * wet[n - D]    # feedback delay line
    out[n] = (1 - mix) * x[n] + mix * wet[n]

So an impulse gives the dry part at 0 and echoes at D, 2D, 3D... with
amplitudes mix, mix*feedback, mix*feedback**2...

The generic contract (format, streaming = offline, reset, speed) is in
test_effects_contract.py.
"""

import numpy as np
import pytest
from conftest import blockwise

pytest.importorskip("voicechange.effects.delay", reason="effects/delay.py is not written yet")

from voicechange.effects import EffectError, create_effect  # noqa: E402

SR = 48_000


def impulse(n: int) -> np.ndarray:
    x = np.zeros((n, 1), dtype=np.float32)
    x[0] = 1.0
    return x


def test_impulse_response():
    mix, feedback, time_ms = 0.5, 0.5, 10
    d = round(time_ms * SR / 1000)  # 480
    effect = create_effect("delay", {"time_ms": time_ms, "feedback": feedback, "mix": mix})
    y = effect.process(impulse(5 * d))[:, 0]

    expected = np.zeros(5 * d)
    expected[0] = 1 - mix
    for k in range(1, 5):
        expected[k * d] = mix * feedback ** (k - 1)
    np.testing.assert_allclose(y, expected, atol=1e-6)


def test_no_feedback_gives_a_single_echo():
    effect = create_effect("delay", {"time_ms": 5, "feedback": 0.0, "mix": 1.0})
    y = effect.process(impulse(2000))[:, 0]
    assert y[240] == pytest.approx(1.0)
    assert np.count_nonzero(y) == 1


def test_mix_zero_is_passthrough(sine):
    x = sine(440, 0.1)
    effect = create_effect("delay", {"time_ms": 20, "feedback": 0.5, "mix": 0.0})
    np.testing.assert_allclose(effect.process(x), x, atol=1e-7)


@pytest.mark.parametrize("blocksize", [1, 64, 256])
def test_delay_longer_than_the_block(blocksize):
    # 500 ms = 24 000 samples: the echo arrives many blocks after the impulse.
    effect = create_effect("delay", {"time_ms": 500, "feedback": 0.3, "mix": 0.5})
    y = blockwise(effect, impulse(3 * 24_000), blocksize)[:, 0]
    assert y[24_000] == pytest.approx(0.5)
    assert y[48_000] == pytest.approx(0.15)
    assert np.count_nonzero(y) == 3


def test_echoes_decay_with_feedback_below_one():
    effect = create_effect("delay", {"time_ms": 1, "feedback": 0.9, "mix": 0.5})
    y = effect.process(impulse(48_000))
    assert np.all(np.isfinite(y))
    assert np.abs(y[-480:]).max() < 1e-6


@pytest.mark.parametrize(
    "params",
    [
        {"time_ms": 0},
        {"time_ms": -10},
        {"time_ms": 10, "feedback": 1.0},
        {"time_ms": 10, "feedback": -0.1},
        {"time_ms": 10, "mix": 1.5},
        {"time_ms": 10, "mix": -0.1},
    ],
)
def test_invalid_params_are_rejected(params):
    # Raise ValueError in __init__; create_effect turns it into EffectError.
    with pytest.raises(EffectError):
        create_effect("delay", params)
