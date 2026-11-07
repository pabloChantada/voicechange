import numpy as np
import pytest

from voicechange.effects import EffectError, create_effect


@pytest.mark.parametrize(("db", "factor"), [(0, 1.0), (-6.0206, 0.5), (6.0206, 2.0), (-20, 0.1)])
def test_gain_scales_by_db(sine, db, factor):
    x = sine(440, 0.01)
    y = create_effect("gain", {"db": db}).process(x)
    np.testing.assert_allclose(y, x * factor, rtol=1e-4, atol=1e-7)


def test_gain_rejects_non_numbers():
    with pytest.raises(EffectError, match="db"):
        create_effect("gain", {"db": "loud"})
