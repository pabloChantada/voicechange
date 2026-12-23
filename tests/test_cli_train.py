import signal

import pytest
import torch
import training_fakes as fakes
from typer.testing import CliRunner

from voicechange import cli
from voicechange.rvc.training import run
from voicechange.rvc.weights import WEIGHTS, Weight

runner = CliRunner()


@pytest.fixture
def root(tmp_path, monkeypatch):
    fakes.write_clips(tmp_path / "clips")
    real = run.train

    def train(settings, hooks):
        return real(settings, hooks, fakes.parts(), tmp_path / "models", tmp_path / "out")

    monkeypatch.setattr(run, "train", train)
    return tmp_path


def invoke(root, *options):
    args = ["train", str(root / "clips"), "--name", "v", "--batch-size", "2", *options]
    return runner.invoke(cli.app, args)


CPU = ("--device", "cpu", "--from-scratch")


def test_train_makes_a_model(root):
    result = invoke(root, *CPU, "--epochs", "2", "--save-every", "1")
    assert result.exit_code == 0, result.output
    assert "Epoch 2/2, step 4/4 | total" in result.output
    assert "from scratch" in result.output and "Done: 2 complete epochs" in result.output
    assert (root / "models/v.pth").is_file() and (root / "models/v.index").is_file()
    assert (root / "models/training/v/v_e0001.pth").is_file()
    assert "\r" not in result.output  # not a terminal

    result = invoke(root, *CPU)
    assert result.exit_code == 1 and "--resume" in result.output


def interrupt_at(monkeypatch, steps: tuple[int, ...]) -> None:
    """Sends real Ctrl+C signals while those steps are being computed."""
    count = [0]
    real = fakes.TinyDiscriminator.forward

    def forward(self, y, y_hat):
        count[0] += 1
        if count[0] % 2 and (count[0] + 1) // 2 in steps:  # two calls per step
            signal.raise_signal(signal.SIGINT)
        return real(self, y, y_hat)

    monkeypatch.setattr(fakes.TinyDiscriminator, "forward", forward)


def test_ctrl_c_saves_and_resume_goes_on(root, monkeypatch):
    before = signal.getsignal(signal.SIGINT)
    interrupt_at(monkeypatch, (2,))
    result = invoke(root, *CPU, "--epochs", "2")
    assert result.exit_code == 0, result.output
    assert "Stopped: 0 complete epochs" in result.output and "--resume" in result.output
    assert signal.getsignal(signal.SIGINT) is before
    assert run.load_checkpoint(root / "models/training/v/checkpoint.pt")["next_batch"] == 2
    assert (root / "models/v.pth").is_file()

    monkeypatch.undo()
    monkeypatch.setattr(
        run,
        "train",
        lambda s, h, real=run.train: real(s, h, fakes.parts(), root / "models", root / "out"),
    )
    result = invoke(root, "--device", "cpu", "--resume")
    assert result.exit_code == 0, result.output
    assert (
        "Going on from epoch 1, step 2" in result.output
        and "Done: 2 complete epochs" in result.output
    )


def test_second_ctrl_c_stops_at_once(root, monkeypatch):
    def slow_save(f, *args):
        signal.raise_signal(signal.SIGINT)

    interrupt_at(monkeypatch, (2,))
    monkeypatch.setattr(run, "model_bytes", slow_save)
    result = invoke(root, *CPU)
    assert result.exit_code == 1
    assert "Stopped at once" in result.output
    assert "--resume" not in result.output  # there is nothing to go on with
    assert not (root / "models/v.pth").exists()


def test_second_ctrl_c_with_something_saved_says_how_to_go_on(root, monkeypatch):
    assert invoke(root, *CPU, "--epochs", "1").exit_code == 0
    interrupt_at(monkeypatch, (2,))
    monkeypatch.setattr(run, "model_bytes", lambda *a: signal.raise_signal(signal.SIGINT))
    result = invoke(root, "--device", "cpu", "--epochs", "2", "--resume")
    assert result.exit_code == 1
    assert "Stopped at once" in result.output and "--resume" in result.output


def test_after_overwrite_it_says_to_take_it_off(root, monkeypatch):
    assert invoke(root, *CPU, "--epochs", "1").exit_code == 0
    interrupt_at(monkeypatch, (1,))
    result = invoke(root, *CPU, "--overwrite")
    assert result.exit_code == 0 and "without --overwrite" in result.output


def test_without_a_gpu_it_says_how_to_use_the_cpu(root, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = invoke(root, "--from-scratch")
    assert result.exit_code == 1 and "--device cpu" in result.output


def test_without_base_networks_it_says_how_to_download_them(root):
    result = invoke(root, "--device", "cpu")
    assert result.exit_code == 1 and "rvc download --training" in result.output


def test_out_of_memory_is_explained(root, monkeypatch):
    def forward(self, y, y_hat):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(fakes.TinyDiscriminator, "forward", forward)
    result = invoke(root, *CPU)
    assert result.exit_code == 1
    assert "--low-memory" in result.output and "Traceback" not in result.output


@pytest.mark.parametrize("name", ["../x", "nul"])
def test_bad_name(root, name):
    args = ["train", str(root / "clips"), "--name", name, *CPU]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 1 and "name of a model" in result.output


def test_status_line_rewrites_itself_in_a_terminal(capsys, monkeypatch):
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True)
    line = cli._StatusLine()
    line.show("a long line")
    line.show("short")
    line.message("hello")
    assert capsys.readouterr().out == "\ra long line\rshort      \nhello\n"


@pytest.mark.parametrize("options, training", [([], False), (["--training"], True)])
def test_download_training_is_an_option(monkeypatch, options, training):
    from voicechange.rvc import weights

    asked = []
    monkeypatch.setattr(weights, "missing", lambda weights: asked.extend(weights) or [])
    assert runner.invoke(cli.app, ["rvc", "download", *options]).exit_code == 0
    assert asked[: len(WEIGHTS)] == WEIGHTS
    extra: list[Weight] = asked[len(WEIGHTS) :]
    assert [w.local for w in extra] == (
        ["pretrained_v2/f0G48k.pth", "pretrained_v2/f0D48k.pth"] if training else []
    )


def test_progress_shows_the_time_per_step():
    from voicechange.cli import _training_progress
    from voicechange.rvc.training.trainer import LOSSES, Progress

    losses = dict.fromkeys(LOSSES, 1.0)
    text = _training_progress(Progress(3, 200, 10, 56, 122, losses, 0.456, 5400, False))
    assert text.endswith("| 0.46 s/step, 1 h 30 min left")


def test_training_on_a_gpu_does_not_use_cudnn_benchmark(monkeypatch):
    import torch

    from voicechange.rvc.training import run

    # Only so that pytest puts back what `_speed_up` changes.
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda p: None)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    run._speed_up(torch.device("cuda"))
    assert torch.backends.cudnn.benchmark is False
