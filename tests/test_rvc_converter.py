import numpy as np
import pytest
import torch
from conftest import SR, make_harmonic, make_noise
from rvc_fakes import CONFIG_48K, ConstantPitch, FakeEmbedder, save_fake_model

from voicechange.rvc import converter as converter_module
from voicechange.rvc.converter import ConversionParams, FeatureIndex, VoiceConverter, coarse_f0
from voicechange.rvc.model import load_model

CONFIG_40K = CONFIG_48K[:12] + [[10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000]


@pytest.fixture(scope="module")
def model_48k(tmp_path_factory):
    return load_model(save_fake_model(tmp_path_factory.mktemp("rvc") / "m48.pth"), "cpu")


@pytest.fixture(scope="module")
def model_40k(tmp_path_factory):
    path = save_fake_model(tmp_path_factory.mktemp("rvc") / "m40.pth", CONFIG_40K)
    return load_model(path, "cpu")


def make_converter(model, **kwargs):
    return VoiceConverter(model, FakeEmbedder(), ConstantPitch(150.0), **kwargs)


@pytest.mark.parametrize("seconds", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("model_name", ["model_48k", "model_40k"])
def test_output_format_and_length(request, model_name, seconds):
    vc = make_converter(request.getfixturevalue(model_name))
    x = make_harmonic(150, seconds)
    y = vc.convert(x)
    assert y.dtype == np.float32
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
    assert np.abs(y).max() <= 0.99 + 1e-6


def test_empty_input(model_48k):
    y = make_converter(model_48k).convert(np.zeros((0, 1), dtype=np.float32))
    assert y.shape == (0, 1)


def test_long_input_is_split_and_keeps_its_length(model_48k, monkeypatch):
    # Shrink the segment sizes so a few seconds behave like a long file.
    monkeypatch.setattr(converter_module, "CENTER_S", 2)
    monkeypatch.setattr(converter_module, "QUERY_S", 1)
    monkeypatch.setattr(converter_module, "MAX_S", 3)
    vc = make_converter(model_48k)
    x = make_noise(7.3, amplitude=0.3)
    x[(np.arange(len(x)) // (SR // 2)) % 3 == 0] = 0  # some silence to cut at
    y = vc.convert(x)
    assert y.shape == x.shape
    assert vc.embedder.calls == 4  # cut points near 2, 4, 6 s -> 4 segments


def test_split_points_land_in_silence(model_48k, monkeypatch):
    monkeypatch.setattr(converter_module, "CENTER_S", 2)
    monkeypatch.setattr(converter_module, "QUERY_S", 1)
    monkeypatch.setattr(converter_module, "MAX_S", 3)
    x = np.random.default_rng(0).uniform(-0.3, 0.3, 16_000 * 6)
    x[int(16_000 * 2.4) : int(16_000 * 2.6)] = 0  # silence around 2.5 s
    points = make_converter(model_48k)._split_points(x)
    assert int(16_000 * 2.4) <= points[0] <= int(16_000 * 2.6)


def test_same_seed_same_output_and_different_seed_differs(model_48k):
    vc = make_converter(model_48k)
    x = make_harmonic(150, 0.5)
    a = vc.convert(x, ConversionParams(seed=1))
    b = vc.convert(x, ConversionParams(seed=1))
    c = vc.convert(x, ConversionParams(seed=2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("semitones", [-12, 0, 5])
def test_pitch_shift_reaches_the_model(model_48k, monkeypatch, semitones):
    seen = {}
    original = model_48k.net_g.infer

    def spy(feats, lengths, pitch, pitchf, sid, **kwargs):
        seen["pitchf"] = pitchf
        return original(feats, lengths, pitch, pitchf, sid, **kwargs)

    monkeypatch.setattr(model_48k.net_g, "infer", spy)
    make_converter(model_48k).convert(make_harmonic(150, 0.5), ConversionParams(pitch=semitones))
    expected = 150 * 2 ** (semitones / 12)
    assert float(seen["pitchf"].median()) == pytest.approx(expected, rel=1e-4)


def test_coarse_f0_buckets():
    f0 = np.array([0.0, 50.0, 150.0, 1100.0, 5000.0])
    c = coarse_f0(f0)
    assert c[0] == 1 and c[1] == 1  # unvoiced and the lowest pitch share bucket 1
    assert 1 < c[2] < 255
    assert c[3] == 255 and c[4] == 255


def test_index_blend(tmp_path):
    import faiss

    target = np.random.default_rng(0).standard_normal(768).astype(np.float32)
    index = faiss.IndexFlatL2(768)
    index.add(np.tile(target, (20, 1)))
    faiss.write_index(index, str(tmp_path / "t.index"))
    fi = FeatureIndex(tmp_path / "t.index")
    feats = torch.randn(1, 10, 768)
    full = fi.blend(feats, 1.0)
    torch.testing.assert_close(full[0], torch.from_numpy(np.tile(target, (10, 1))))
    torch.testing.assert_close(fi.blend(feats, 0.0), feats)


def test_converter_uses_the_index(model_48k, tmp_path):
    import faiss

    index = faiss.IndexFlatL2(768)
    index.add(np.random.default_rng(1).standard_normal((50, 768)).astype(np.float32))
    faiss.write_index(index, str(tmp_path / "i.index"))
    vc = make_converter(model_48k, index=FeatureIndex(tmp_path / "i.index"))
    x = make_harmonic(150, 0.5)
    with_index = vc.convert(x, ConversionParams(index_rate=0.75))
    without = vc.convert(x, ConversionParams(index_rate=0.0))
    assert not np.array_equal(with_index, without)


@pytest.mark.parametrize(
    "params",
    [{"pitch": 25}, {"index_rate": 1.5}, {"index_rate": -0.1}, {"protect": 0.6}],
)
def test_invalid_params(params):
    with pytest.raises(ValueError):
        ConversionParams(**params)
