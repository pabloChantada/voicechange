import numpy as np
import pytest
from conftest import SR, blockwise

from voicechange.effects import EffectError, create_effect


def impulse(n: int) -> np.ndarray:
    x = np.zeros((n, 1), dtype=np.float32)
    x[0] = 1.0
    return x


def test_tail_keeps_ringing_after_the_input_stops():
    effect = create_effect("reverb", {"room_size": 0.8, "wet_level": 0.5})
    y = blockwise(effect, impulse(SR), 512)
    tail = y[SR // 10 : SR // 2]  # 100-500 ms after the impulse
    assert np.sqrt(np.mean(tail**2)) > 1e-4


def test_bigger_room_rings_longer():
    def energy_after_300ms(room_size: float) -> float:
        y = create_effect("reverb", {"room_size": room_size, "wet_level": 0.5}).process(impulse(SR))
        return float(np.sum(y[int(0.3 * SR) :] ** 2))

    assert energy_after_300ms(0.9) > 2 * energy_after_300ms(0.3)


def test_dry_only_keeps_the_voice_and_adds_no_tail():
    effect = create_effect("reverb", {"wet_level": 0.0, "dry_level": 1.0})
    y = effect.process(impulse(SR // 10))
    assert y[0, 0] == pytest.approx(1.0, abs=1e-3)  # dry_level 1.0 = unity gain
    assert np.abs(y[100:]).max() < 1e-6


@pytest.mark.parametrize(
    "params", [{"room_size": 1.5}, {"damping": -0.1}, {"wet_level": 2}, {"dry_level": -1}]
)
def test_invalid_params_are_rejected(params):
    with pytest.raises(EffectError):
        create_effect("reverb", params)
