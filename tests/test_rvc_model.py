import pytest
import torch
from rvc_fakes import save_fake_model

from voicechange.rvc.model import ModelError, load_model, pick_device


@pytest.fixture(scope="module")
def fake_model_path(tmp_path_factory):
    return save_fake_model(tmp_path_factory.mktemp("rvc") / "fake.pth")


def test_loads_applio_checkpoint(fake_model_path):
    model = load_model(fake_model_path, "cpu")
    assert model.sample_rate == 48_000
    assert model.version == "v2" and model.use_f0 and model.vocoder == "HiFi-GAN"
    assert model.n_speakers == 109
    assert not hasattr(model.net_g, "enc_q")
    assert not model.net_g.training


def test_legacy_weight_norm_names_are_loaded(fake_model_path):
    # Applio saves weight_g/weight_v; they must end up in the model, not be ignored.
    saved = torch.load(fake_model_path, weights_only=True)["weight"]
    key = next(k for k in saved if k.endswith(".weight_g"))
    module_path = key[: -len(".weight_g")]
    model = load_model(fake_model_path, "cpu")
    module = model.net_g.get_submodule(module_path)
    loaded = module.parametrizations.weight.original0
    torch.testing.assert_close(loaded, saved[key].float())


def test_missing_file(tmp_path):
    with pytest.raises(ModelError, match="not found"):
        load_model(tmp_path / "nope.pth", "cpu")


def test_not_a_checkpoint(tmp_path):
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"hello")
    with pytest.raises(ModelError, match="not a valid PyTorch checkpoint"):
        load_model(bad, "cpu")


def test_not_an_rvc_model(tmp_path):
    other = tmp_path / "other.pth"
    torch.save({"state_dict": {}}, other)
    with pytest.raises(ModelError, match="not an RVC model"):
        load_model(other, "cpu")


def test_incomplete_weights_are_rejected(fake_model_path, tmp_path):
    cpt = torch.load(fake_model_path, weights_only=True)
    del cpt["weight"]["dec.conv_pre.weight"]
    broken = tmp_path / "broken.pth"
    torch.save(cpt, broken)
    with pytest.raises(ModelError, match="weights missing"):
        load_model(broken, "cpu")


def test_pick_device():
    assert pick_device("cpu").type == "cpu"
    assert pick_device().type == ("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        with pytest.raises(ModelError, match="CUDA"):
            pick_device("cuda")


@pytest.mark.parametrize("name", ["foo", "gpu", "meta"])
def test_pick_device_refuses_what_is_not_a_device(name):
    from voicechange.rvc.model import pick_device

    with pytest.raises(ModelError, match="auto, cuda or cpu"):
        pick_device(name)
