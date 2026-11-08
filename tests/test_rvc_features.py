"""Tests with the real ContentVec and RMVPE weights (`voicechange rvc download`).

Skipped when the weights are missing (CI); they run on CPU, no GPU needed.
"""

import numpy as np
import pytest
import torch
from conftest import make_harmonic
from rvc_fakes import save_fake_model

from voicechange.audio.io import read_wav
from voicechange.rvc.converter import ConversionParams, VoiceConverter, resample
from voicechange.rvc.features import ContentVec, Rmvpe
from voicechange.rvc.model import load_model
from voicechange.rvc.weights import missing

pytestmark = pytest.mark.skipif(
    bool(missing()), reason="RVC base weights not downloaded (voicechange rvc download)"
)
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def contentvec():
    return ContentVec(CPU)


@pytest.fixture(scope="module")
def rmvpe():
    return Rmvpe(CPU)


def to16k(x):
    return resample(x[:, 0].astype(np.float64), 48_000, 16_000).astype(np.float32)


def test_contentvec_features_shape(contentvec):
    x = to16k(make_harmonic(150, 1.0))
    feats = contentvec(x)
    assert feats.shape == (1, 49, 768)  # one frame every 20 ms
    assert torch.isfinite(feats).all()
    assert contentvec(x, "v1").shape == (1, 49, 256)


@pytest.mark.parametrize("f0", [100.0, 150.0, 220.0, 330.0])
def test_rmvpe_finds_f0(rmvpe, f0):
    x = to16k(make_harmonic(f0, 1.0))
    est = rmvpe(x)
    assert len(est) == len(x) // 160 + 1
    voiced = est[est > 0]
    assert len(voiced) > 0.9 * len(est)
    assert float(np.median(voiced)) == pytest.approx(f0, rel=0.03)


def test_rmvpe_silence_is_unvoiced(rmvpe):
    est = rmvpe(np.zeros(16_000, dtype=np.float32))
    assert np.all(est == 0)


def test_full_pipeline_on_the_voice_fixture(tmp_path, contentvec, rmvpe):
    model = load_model(save_fake_model(tmp_path / "m.pth"), CPU)
    vc = VoiceConverter(model, contentvec, rmvpe)
    x = read_wav("tests/fixtures/voice.wav")[: 48_000 * 2]
    y = vc.convert(x, ConversionParams(pitch=3))
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.all(np.isfinite(y)) and np.abs(y).max() <= 1.0


@pytest.mark.gpu
def test_full_pipeline_on_gpu(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    path = save_fake_model(tmp_path / "m.pth")
    vc = VoiceConverter.from_files(path, device="cuda")
    assert vc.device.type == "cuda"
    x = make_harmonic(150, 2.0)
    assert vc.convert(x).shape == x.shape
