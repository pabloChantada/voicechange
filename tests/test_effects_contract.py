"""Contract every registered effect must meet (SPEC.md §2 and §6).

Hand-written effects (delay, ring_mod) are tested here as soon as they exist.
"""

import time

import numpy as np
import pytest
from conftest import blockwise, make_noise

from voicechange.effects import REGISTRY, create_effect

EXAMPLE_PARAMS = {
    "gain": {"db": -6.0},
    "lowpass": {"cutoff_hz": 2000},
    "highpass": {"cutoff_hz": 300},
    "delay": {"time_ms": 30, "feedback": 0.4, "mix": 0.5},
    "ring_mod": {"freq_hz": 50, "mix": 0.7},
}

EFFECTS = sorted(EXAMPLE_PARAMS)


def make(name: str):
    if name not in REGISTRY:
        pytest.skip(f"effect {name!r} is not implemented yet")
    return create_effect(name, EXAMPLE_PARAMS[name])


def test_every_registered_effect_has_example_params():
    assert set(REGISTRY) <= set(EXAMPLE_PARAMS), "add example params for new effects"


@pytest.mark.parametrize("name", EFFECTS)
def test_output_format(name):
    effect = make(name)
    x = make_noise(0.2)
    y = effect.process(x)
    assert y.dtype == np.float32
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("name", EFFECTS)
def test_does_not_modify_input(name):
    effect = make(name)
    x = make_noise(0.1)
    original = x.copy()
    effect.process(x)
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("name", EFFECTS)
@pytest.mark.parametrize("blocksize", [1, 256, 333, 1024])
def test_streaming_equals_offline(name, blocksize):
    x = make_noise(0.25)
    offline = make(name).process(x)
    streamed = blockwise(make(name), x, blocksize)
    np.testing.assert_allclose(streamed, offline, atol=1e-5)


@pytest.mark.parametrize("name", EFFECTS)
def test_reset_gives_same_result(name):
    effect = make(name)
    x = make_noise(0.1)
    first = blockwise(effect, x, 512)
    effect.reset()
    second = blockwise(effect, x, 512)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("name", EFFECTS)
def test_silence_stays_silent(name):
    effect = make(name)
    y = effect.process(np.zeros((512, 1), dtype=np.float32))
    assert np.all(y == 0)


@pytest.mark.parametrize("name", EFFECTS)
def test_fast_enough_for_real_time(name):
    # SPEC §6: mean time per 512-sample block < 25 % of the 10.7 ms budget.
    effect = make(name)
    block = make_noise(512 / 48_000)
    for _ in range(20):
        effect.process(block)
    n = 500
    start = time.perf_counter()
    for _ in range(n):
        effect.process(block)
    per_block_ms = 1000 * (time.perf_counter() - start) / n
    assert per_block_ms < 2.7
