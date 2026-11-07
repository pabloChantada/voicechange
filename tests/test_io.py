import numpy as np
import pytest
import soundfile as sf
from conftest import SR, make_noise, make_sine

from voicechange.audio.io import process_audio, process_file, read_wav, write_wav
from voicechange.effects import Effect, create_effect


def dominant_freq(x: np.ndarray, sr: int = SR) -> float:
    mag = np.abs(np.fft.rfft(x[:, 0]))
    return float(np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(mag)])


def test_write_then_read_roundtrip(tmp_path):
    x = make_sine(440, 0.5)
    path = tmp_path / "sub" / "a.wav"
    write_wav(path, x)
    info = sf.info(str(path))
    assert (info.samplerate, info.channels, info.subtype) == (SR, 1, "PCM_16")
    y = read_wav(path)
    assert y.dtype == np.float32 and y.shape == x.shape
    np.testing.assert_allclose(y, x, atol=1 / 2**15)


def test_read_downmixes_stereo(tmp_path):
    left = make_sine(440, 0.2)[:, 0]
    stereo = np.stack([left, np.zeros_like(left)], axis=1)
    sf.write(str(tmp_path / "s.wav"), stereo, SR, subtype="FLOAT")
    y = read_wav(tmp_path / "s.wav")
    assert y.shape == (len(left), 1)
    np.testing.assert_allclose(y[:, 0], left / 2, atol=1e-6)


@pytest.mark.parametrize("rate", [44_100, 16_000])
def test_read_resamples_to_48k(tmp_path, rate):
    x = make_sine(440, 1.0, sr=rate)
    sf.write(str(tmp_path / "r.wav"), x, rate, subtype="FLOAT")
    y = read_wav(tmp_path / "r.wav")
    assert len(y) == SR
    assert dominant_freq(y) == pytest.approx(440, abs=1)


class FakeLookahead(Effect):
    """Delays the signal by its declared latency, like a look-ahead effect would."""

    name = "fake_lookahead"

    def __init__(self, latency: int) -> None:
        self.latency_samples = latency
        self.buffer = np.zeros((latency, 1), dtype=np.float32)

    def process(self, block):
        joined = np.concatenate([self.buffer, block])
        self.buffer = joined[len(block) :]
        return joined[: len(block)]


@pytest.mark.parametrize("blocksize", [1, 256, 333, 1024])
def test_process_audio_compensates_latency(blocksize):
    x = make_noise(0.1)
    y = process_audio(FakeLookahead(700), x, blocksize)
    np.testing.assert_array_equal(y, x)


@pytest.mark.parametrize("blocksize", [256, 512, 1024])
def test_process_audio_matches_one_big_block(blocksize):
    x = make_noise(0.3)
    expected = create_effect("lowpass", {"cutoff_hz": 1000}).process(x)
    y = process_audio(create_effect("lowpass", {"cutoff_hz": 1000}), x, blocksize)
    assert y.shape == x.shape
    np.testing.assert_allclose(y, expected, atol=1e-6)


def test_process_file(tmp_path):
    write_wav(tmp_path / "in.wav", make_sine(440, 0.5))
    effect = create_effect("gain", {"db": -6.0206})
    effect.process(make_noise(0.01))  # dirty state must not matter: process_file resets
    out = process_file(tmp_path / "in.wav", tmp_path / "out" / "o.wav", effect)
    assert (tmp_path / "out" / "o.wav").is_file()
    assert len(out) == int(0.5 * SR)
    assert np.abs(out).max() == pytest.approx(0.25, abs=1e-3)
