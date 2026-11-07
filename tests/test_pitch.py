import numpy as np
import pytest
from conftest import SR, make_harmonic, make_noise, median_f0

from voicechange.audio.io import process_audio
from voicechange.effects import EffectError, create_effect

F0 = 150.0


@pytest.mark.parametrize("semitones", [-12, -5, -2, 0, 3, 7, 12])
@pytest.mark.parametrize("preserve_formants", [False, True])
def test_shifts_f0(semitones, preserve_formants):
    # SPEC §6: f0 of the output within ±3 % of the expected value.
    x = make_harmonic(F0, 1.5)
    params = {"semitones": semitones, "preserve_formants": preserve_formants}
    effect = create_effect("pitch", params)
    y = process_audio(effect, x, 512)
    expected = F0 * 2 ** (semitones / 12)
    measured = median_f0(y[SR // 4 :])
    assert measured == pytest.approx(expected, rel=0.03)


def test_output_is_aligned_and_same_length():
    # process_audio removes the declared latency: with no shift, output ~ input.
    x = make_harmonic(F0, 1.0)
    effect = create_effect("pitch", {"semitones": 0})
    y = process_audio(effect, x, 512)
    assert y.shape == x.shape
    middle = slice(SR // 4, 3 * SR // 4)
    assert np.corrcoef(x[middle, 0], y[middle, 0])[0, 1] > 0.95


@pytest.mark.parametrize("semitones", [-12, -5, 0, 7, 12])
def test_latency_is_reasonable(semitones):
    effect = create_effect("pitch", {"semitones": semitones})
    assert 0 < effect.latency_samples < 0.1 * SR  # < 100 ms


@pytest.mark.parametrize("semitones", [-12, -5, 7, 12])
@pytest.mark.parametrize("blocksize", [256, 333, 512, 1024, 4096])
@pytest.mark.parametrize("signal", ["harmonic", "noise", "bursts"])
def test_never_runs_out_of_output(semitones, blocksize, signal):
    # An underrun would mean silence (a click) in the middle of the voice.
    if signal == "harmonic":
        x = make_harmonic(F0, 1.0)
    else:
        x = make_noise(1.0)
        if signal == "bursts":
            x[(np.arange(len(x)) // 4800) % 2 == 0] = 0
    effect = create_effect("pitch", {"semitones": semitones})
    process_audio(effect, x, blocksize)
    assert effect.underruns == 0


def test_peak_stays_close_to_input():
    x = make_harmonic(F0, 1.0, amplitude=0.5)
    y = process_audio(create_effect("pitch", {"semitones": 7}), x, 512)
    assert np.abs(y).max() < 0.7


@pytest.mark.parametrize("semitones", [-13, 12.5, 24])
def test_rejects_shifts_beyond_an_octave(semitones):
    with pytest.raises(EffectError, match="semitones"):
        create_effect("pitch", {"semitones": semitones})
