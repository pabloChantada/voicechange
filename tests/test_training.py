import csv
import errno
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
import torch
import training_fakes as fakes
from conftest import make_harmonic
from rvc_fakes import ConstantPitch, FakeEmbedder
from training_fakes import parts, random_items, run_train, stop_after, tiny_trainer, write_clips

from voicechange.rvc.converter import FeatureIndex, VoiceConverter
from voicechange.rvc.model import load_model
from voicechange.rvc.training import files
from voicechange.rvc.training import run as run_module
from voicechange.rvc.training.config import Hyper, Stopped, TrainingError
from voicechange.rvc.training.export import index_bytes
from voicechange.rvc.training.run import Hooks, load_checkpoint
from voicechange.rvc.training.trainer import make_discriminator, make_generator, pick_precision
from voicechange.session import find_index, list_models


@pytest.fixture
def root(tmp_path):
    write_clips(tmp_path / "clips")
    return tmp_path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A finished training of 3 epochs, saved every 2."""
    root = tmp_path_factory.mktemp("trained")
    write_clips(root / "clips")
    return root, run_train(root, epochs=3, save_every=2)


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


# -- learning ------------------------------------------------------------------------------


def test_the_loss_goes_down():
    trainer = tiny_trainer(random_items(2), hyper=replace(fakes.HYPER, learning_rate=5e-3))
    trainer.run(epochs=30)
    mel = [row["mel"] for row in trainer.history]
    assert np.mean(mel[-5:]) < 0.6 * np.mean(mel[:5])
    assert trainer.history[-1]["lr"] == pytest.approx(5e-3 * 0.999875**29)


def test_invalid_numbers_stop_the_training_before_they_reach_the_weights():
    trainer = tiny_trainer(random_items(2))
    before = [p.clone() for p in trainer.net_g.parameters()]
    with torch.no_grad():
        trainer.net_d.last.weight.fill_(float("nan"))
    with pytest.raises(TrainingError, match="unstable at step 1"):
        trainer.run(epochs=1)
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.net_g.parameters(), strict=True))


def test_sampling_does_not_change_the_training():
    items = random_items(3)
    plain = tiny_trainer(items)
    plain.run(epochs=2)
    expected = plain.state()
    sampled = tiny_trainer(items)  # sets the seed again
    sampled.run(epochs=2, on_epoch=lambda: sampled.sample(items[0]))
    assert same(expected, sampled.state())


def test_bf16_gives_almost_the_same_losses():
    items = random_items(2)
    exact = tiny_trainer(items)
    exact.run(epochs=1)
    half = tiny_trainer(items, precision="bf16")  # the CPU can do it too, slowly
    half.run(epochs=1)
    assert half.history[0]["mel"] == pytest.approx(exact.history[0]["mel"], rel=0.05)
    assert half.history[0]["kl"] == pytest.approx(exact.history[0]["kl"], rel=0.05)
    assert all(p.dtype == torch.float32 for p in half.net_g.parameters())


def test_precision_is_fp32_without_a_gpu():
    cpu = torch.device("cpu")
    assert pick_precision("auto", cpu) == "fp32"
    with pytest.raises(TrainingError, match="fp32"):
        pick_precision("bf16", cpu)


def test_the_real_networks_have_the_size_of_applio():
    hyper = Hyper()
    with torch.device("meta"):
        net_g, net_d = make_generator(hyper), make_discriminator()
    assert hyper.segment_frames == 36
    assert net_g.dec.conv_pre.weight.shape == (512, 192, 7)
    assert len(net_d.discriminators) == 9


# -- resume --------------------------------------------------------------------------------


@pytest.mark.parametrize("steps", [3, 4], ids=["middle of an epoch", "end of an epoch"])
def test_resuming_gives_exactly_what_not_stopping_gives(root, tmp_path_factory, steps):
    whole = tmp_path_factory.mktemp("whole")
    write_clips(whole / "clips")
    run_train(whole, epochs=3)
    batches = 4  # per epoch, see the assertion
    first = run_train(root, stop_after(steps), epochs=3)
    middle = load_checkpoint(root / "models/training/v/checkpoint.pt")
    assert not first.finished
    assert (middle["epoch"], middle["next_batch"]) == (1 + steps // batches, steps % batches)
    assert run_train(root, epochs=None, batch_size=None, resume=True).finished

    a, b = (load_checkpoint(r / "models/training/v/checkpoint.pt") for r in (whole, root))
    assert a["step"] == 3 * batches
    a.pop("exported"), b.pop("exported")
    assert same(a, b)


def test_resuming_with_another_batch_size_repeats_the_epoch(root):
    run_train(root, stop_after(5), epochs=3)
    events = []
    run_train(root, Hooks(progress=events.append), batch_size=3, epochs=None, resume=True)
    assert (events[0].epoch, events[0].batch) == (2, 1)
    assert events[-1].epoch == 3 and events[-1].epoch_done


def test_a_finished_training_can_go_further(root):
    run_train(root, epochs=1)
    said = []
    run_train(root, Hooks(notify=said.append), epochs=1, resume=True)
    assert "already has 1 epochs" in "\n".join(said)
    assert run_train(root, epochs=2, resume=True).epochs == 2


def test_resume_refuses_other_clips(root):
    run_train(root, epochs=1)
    write_clips(root / "clips", (4.0, 5.0, 3.5))
    with pytest.raises(TrainingError, match="clips are not the ones"):
        run_train(root, epochs=2, resume=True)


def test_resume_needs_a_good_checkpoint(root):
    with pytest.raises(TrainingError, match="nothing to resume"):
        run_train(root, resume=True)
    path = root / "models/training/v/checkpoint.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(TrainingError, match="cannot be read"):
        run_train(root, resume=True)


def test_stopping_before_the_first_step_saves_nothing(root):
    with pytest.raises(Stopped):
        run_train(root, stop_after(0))
    assert not (root / "models/training/v/checkpoint.pt").exists()


# -- the files -----------------------------------------------------------------------------


def test_files_of_a_training(trained):
    root, result = trained
    folder = root / "models/training/v"
    assert sorted(p.name for p in folder.glob("*.pth")) == ["v_e0002.pth", "v_e0003.pth"]
    assert sorted(p.name for p in result.samples.iterdir()) == [
        "e0002.wav",
        "e0003.wav",
        "original.wav",
    ]
    assert list_models(root / "models") == ["v.pth"]
    assert find_index(result.model) == result.index
    assert not list(root.rglob("*.part"))
    with (folder / "losses.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["epoch"] for r in rows] == ["1", "2", "3"]
    assert all(float(r["mel"]) > 0 for r in rows)
    audio, sr = sf.read(result.samples / "e0003.wav")
    assert sr == 48_000 and np.isfinite(audio).all() and len(audio) == pytest.approx(5 * sr, abs=sr)


def test_the_exported_voice_converts(trained):
    root, result = trained
    model = load_model(result.model, "cpu")
    assert (model.sample_rate, model.version, model.n_speakers) == (48_000, "v2", 1)
    state = load_checkpoint(root / "models/training/v/checkpoint.pt")
    weights = {k: v for k, v in state["net_g"].items() if "enc_q" not in k}
    loaded = model.net_g.state_dict()
    assert weights.keys() == loaded.keys()
    assert all(torch.equal(weights[k].half().float(), loaded[k]) for k in weights)

    index = FeatureIndex(result.index)
    assert index.features.shape[1] == 768
    converter = VoiceConverter(model, FakeEmbedder(), ConstantPitch(), index)
    x = make_harmonic(200, 1.0)
    y = converter.convert(x)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()


@pytest.mark.parametrize("n", [5, 100, 3000])
def test_index_can_search_any_amount_of_features(tmp_path, n):
    vectors = np.random.default_rng(1).standard_normal((n, 16)).astype(np.float32)
    data = index_bytes(vectors)
    assert data == index_bytes(vectors)
    (tmp_path / "x.index").write_bytes(data)
    index = FeatureIndex(tmp_path / "x.index")
    assert index.index.ntotal == n
    score, _ = index.index.search(vectors[:1], 1)
    assert score[0, 0] == pytest.approx(0, abs=1e-5)


def test_big_index_is_reduced(monkeypatch):
    from voicechange.rvc.training import export

    monkeypatch.setattr(export, "KMEANS_ABOVE", 500)
    monkeypatch.setattr(export, "KMEANS_CLUSTERS", 50)
    import faiss

    vectors = np.random.default_rng(1).standard_normal((2000, 8)).astype(np.float32)
    data = np.frombuffer(index_bytes(vectors), np.uint8)
    assert faiss.deserialize_index(data).ntotal == 50


def full_disk(*args):
    raise OSError(errno.ENOSPC, "No space left on device")


def test_a_failed_save_keeps_the_previous_checkpoint(root, monkeypatch):
    run_train(root, epochs=1)
    path = root / "models/training/v/checkpoint.pt"
    before = path.read_bytes()

    def half(state, f):
        f.write(b"half")
        raise RuntimeError("PytorchStreamWriter failed writing file")

    good = torch.save
    monkeypatch.setattr(torch, "save", lambda o, f: half(o, f) if "net_d" in o else good(o, f))
    with pytest.raises(TrainingError, match="previous one is intact.*disk full"):
        run_train(root, epochs=2, resume=True)
    assert path.read_bytes() == before
    assert not list(root.rglob("*.part"))
    monkeypatch.undo()
    assert run_train(root, epochs=2, resume=True).finished


def test_a_file_open_in_another_program_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(files.time, "sleep", lambda s: None)
    real, failures = files.os.replace, [PermissionError("in use")] * 3

    def replace(a, b):
        if failures:
            raise failures.pop()
        real(a, b)

    monkeypatch.setattr(files.os, "replace", replace)
    files.write_bytes(tmp_path / "x", b"data")
    assert (tmp_path / "x").read_bytes() == b"data"


def test_samples_and_losses_that_cannot_be_written_do_not_stop_it(root, monkeypatch):
    monkeypatch.setattr(run_module, "write_wav", full_disk)
    (root / "models/training/v/losses.csv").mkdir(parents=True)
    said = []
    assert run_train(root, Hooks(notify=said.append), epochs=2).finished
    text = "\n".join(said)
    assert "could not write losses.csv" in text and "e0002.wav" in text


# -- nothing is replaced without asking ------------------------------------------------------


@pytest.mark.parametrize(
    "file", ["v.pth", "v.index", "training/v/checkpoint.pt", "training/v/v_e0010.pth"]
)
def test_existing_files_are_not_replaced(root, file):
    path = root / "models" / file
    path.parent.mkdir(parents=True)
    path.write_bytes(b"mine")
    with pytest.raises(TrainingError, match="--overwrite"):
        run_train(root)
    assert path.read_bytes() == b"mine"


def test_overwrite_replaces_only_when_there_is_something_new(root):
    run_train(root, epochs=2, save_every=1)
    folder = root / "models/training/v"
    (folder / "v_e0001 copy.pth").write_bytes(b"mine")
    before = {p: p.read_bytes() for p in (root / "models/v.pth", folder / "checkpoint.pt")}
    with pytest.raises(Stopped):
        run_train(root, stop_after(0), overwrite=True)
    assert all(p.read_bytes() == data for p, data in before.items())
    run_train(root, epochs=1, overwrite=True)
    assert all(p.read_bytes() != data for p, data in before.items())
    names = sorted(p.name for p in folder.glob("*.pth"))
    assert names == ["v_e0001 copy.pth", "v_e0001.pth"]


def test_resume_does_not_replace_a_model_of_someone_else(root):
    run_train(root, epochs=1)
    (root / "models/v.pth").write_bytes(b"another model")
    with pytest.raises(TrainingError, match="not made by this training"):
        run_train(root, epochs=2, resume=True)
    (root / "models/v.pth").unlink()
    assert run_train(root, epochs=2, resume=True).finished


# -- before starting -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options, message",
    [
        ({"epochs": 0}, "--epochs"),
        ({"batch_size": 0}, "--batch-size"),
        ({"precision": "fp16"}, "--precision"),
        ({"resume": True, "overwrite": True}, "only one"),
        ({"from_scratch": False}, "rvc download --training"),
    ],
)
def test_wrong_options(root, options, message):
    with pytest.raises(TrainingError, match=message):
        run_train(root, **options)


def test_starts_from_the_base_networks(root):
    folder = root / "models/pretrained_v2"
    folder.mkdir(parents=True)
    torch.manual_seed(99)
    base_g, base_d = make_generator(fakes.HYPER), fakes.TinyDiscriminator()
    many = {**base_g.state_dict(), "emb_g.weight": torch.zeros(109, 8)}  # 109 speakers
    torch.save({"model": many, "iteration": 1}, folder / "f0G48k.pth")
    torch.save({"model": base_d.state_dict(), "iteration": 1}, folder / "f0D48k.pth")
    run_train(root, stop_after(1), from_scratch=False)
    state = load_checkpoint(root / "models/training/v/checkpoint.pt")
    # One step moves each weight about 1e-4, the learning rate.
    for name, value in base_g.state_dict().items():
        if name != "emb_g.weight":
            assert (state["net_g"][name] - value).abs().max() < 1e-3, name
    assert state["net_g"]["emb_g.weight"].shape == (1, 8)

    torch.save({"model": {"x": torch.zeros(1)}}, folder / "f0G48k.pth")
    with pytest.raises(TrainingError, match="not a base network"):
        run_train(root, from_scratch=False, overwrite=True)


def test_out_of_memory_says_what_to_do(root, monkeypatch):
    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    broken = parts(make_discriminator=oom)
    with pytest.raises(TrainingError, match="--batch-size .now 2.*--low-memory.*start again"):
        run_train(root, parts_=broken)
    run_train(root, epochs=1)
    with pytest.raises(TrainingError, match="--resume"):
        run_train(root, parts_=broken, epochs=2, resume=True)
