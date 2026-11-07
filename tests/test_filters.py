import numpy as np
import pytest
from conftest import tone_gain_db

from voicechange.effects import EffectError, create_effect


@pytest.mark.parametrize("order", [2, 4])
def test_lowpass_response(order):
    lp = create_effect("lowpass", {"cutoff_hz": 1000, "order": order})
    assert tone_gain_db(lp, 100) == pytest.approx(0, abs=0.2)
    lp.reset()
    assert tone_gain_db(lp, 1000) == pytest.approx(-3.01, abs=0.2)
    lp.reset()
    # Butterworth rolls off at 6 dB/octave per order: 3 octaves above the cutoff.
    assert tone_gain_db(lp, 8000) < -6 * order * 3 + 3


@pytest.mark.parametrize("order", [2, 4])
def test_highpass_response(order):
    hp = create_effect("highpass", {"cutoff_hz": 1000, "order": order})
    assert tone_gain_db(hp, 10000) == pytest.approx(0, abs=0.2)
    hp.reset()
    assert tone_gain_db(hp, 1000) == pytest.approx(-3.01, abs=0.2)
    hp.reset()
    assert tone_gain_db(hp, 125) < -6 * order * 3 + 3


def test_filter_state_is_kept_between_blocks(sine):
    # Without carrying `zi`, every block boundary would restart the filter and click.
    x = sine(440, 0.05)
    lp = create_effect("lowpass", {"cutoff_hz": 1000})
    a = lp.process(x[:1000])
    b = lp.process(x[1000:])
    lp.reset()
    np.testing.assert_allclose(np.concatenate([a, b]), lp.process(x), atol=1e-6)


@pytest.mark.parametrize("name", ["lowpass", "highpass"])
@pytest.mark.parametrize("params", [{"cutoff_hz": 0}, {"cutoff_hz": 24000}, {"cutoff_hz": -5}])
def test_invalid_cutoff(name, params):
    with pytest.raises(EffectError, match="cutoff_hz"):
        create_effect(name, params)


def test_invalid_order():
    with pytest.raises(EffectError, match="order"):
        create_effect("lowpass", {"cutoff_hz": 1000, "order": 0})
