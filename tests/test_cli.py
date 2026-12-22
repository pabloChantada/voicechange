import sys

import pytest
import typer
from typer.testing import CliRunner

from voicechange import cli
from voicechange.audio.devices import DeviceError, DeviceInfo

runner = CliRunner()
REAL_LOAD_ENGINE = cli._load_engine

DEVICES = [
    DeviceInfo(0, "Mic (MME)", "MME", 2, 0, 44100.0),
    DeviceInfo(1, "Mic", "Windows WASAPI", 1, 0, 48000.0),
    DeviceInfo(2, "Speakers", "Windows WASAPI", 0, 2, 48000.0),
]


class FakeEngine:
    instances: list["FakeEngine"] = []

    def __init__(self, input_device, output_device, blocksize=512, samplerate=48_000, effect=None):
        self.args = (input_device, output_device, blocksize, samplerate)
        self.effect = effect
        self.switches = []
        self.latency = (0.010, 0.020)
        self.input_overflows = 3
        self.output_underflows = 1
        self.entered = self.exited = False
        FakeEngine.instances.append(self)

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True

    def set_effect(self, effect):
        self.effect = effect
        self.switches.append(None if effect is None else effect.voice_name)


class FakeKeys:
    """Scripted key presses; Ctrl+C when the script runs out."""

    script: list[str | None] = []

    def __enter__(self):
        self.keys = list(FakeKeys.script)
        return self

    def __exit__(self, *exc):
        pass

    def poll(self):
        if not self.keys:
            raise KeyboardInterrupt
        return self.keys.pop(0)


@pytest.fixture(autouse=True)
def fake_system(monkeypatch):
    FakeEngine.instances.clear()
    monkeypatch.setattr(cli, "list_devices", lambda: DEVICES)
    monkeypatch.setattr(cli, "_load_engine", lambda: FakeEngine)
    monkeypatch.setattr(cli, "_key_reader", FakeKeys)
    FakeKeys.script = []


def test_devices_shows_wasapi_only_by_default():
    result = runner.invoke(cli.app, ["devices"])
    assert result.exit_code == 0
    assert "Speakers" in result.output
    assert "Mic (MME)" not in result.output


def test_devices_all_shows_every_api():
    result = runner.invoke(cli.app, ["devices", "--all"])
    assert result.exit_code == 0
    assert "Mic (MME)" in result.output


def test_devices_reports_missing_backend(monkeypatch):
    def broken():
        raise DeviceError("PortAudio library not found")

    monkeypatch.setattr(cli, "list_devices", broken)
    result = runner.invoke(cli.app, ["devices"])
    assert result.exit_code == 1
    assert "PortAudio" in result.output


def test_run_passthrough_and_clean_ctrl_c():
    result = runner.invoke(cli.app, ["run", "--input", "1", "--output", "2", "--blocksize", "256"])
    assert result.exit_code == 0, result.output
    (engine,) = FakeEngine.instances
    assert engine.args == (1, 2, 256, 48_000)
    assert engine.entered and engine.exited
    assert "total 30.0 ms" in result.output
    assert "5.3 ms budget" in result.output
    assert "Input overflows: 3" in result.output
    assert "output underflows: 1" in result.output


def test_run_rejects_invalid_blocksize():
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2", "--blocksize", "300"])
    assert result.exit_code != 0
    assert not FakeEngine.instances


def test_run_rejects_mixed_host_apis():
    result = runner.invoke(cli.app, ["run", "-i", "0", "-o", "2"])
    assert result.exit_code == 1
    assert "same host API" in result.output
    assert not FakeEngine.instances


def test_run_starts_with_the_requested_preset():
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2", "--preset", "grave"])
    assert result.exit_code == 0, result.output
    (engine,) = FakeEngine.instances
    assert engine.effect.voice_name == "grave"
    assert "-> grave, +" in result.output


def test_run_without_preset_is_passthrough():
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2"])
    assert result.exit_code == 0, result.output
    assert FakeEngine.instances[0].effect is None
    assert "-> passthrough" in result.output


def test_run_switches_presets_with_keys():
    # Presets are listed alphabetically: 1 ardilla, 2 grave, 3 radio, 4 robot.
    FakeKeys.script = ["2", None, "x", "4", "0", "Q"]
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2"])
    assert result.exit_code == 0, result.output
    (engine,) = FakeEngine.instances
    assert engine.switches == ["grave", "robot", None]
    assert "1 ardilla" in result.output and "0 passthrough" in result.output
    assert "Stopped." in result.output


def test_run_resets_a_voice_before_switching_to_it(monkeypatch):
    from voicechange.presets import Voice

    resets = []
    monkeypatch.setattr(Voice, "reset", lambda self: resets.append(self.voice_name))
    FakeKeys.script = ["3", "q"]
    runner.invoke(cli.app, ["run", "-i", "1", "-o", "2"])
    assert resets == ["radio"]


def test_run_ignores_the_key_of_the_active_voice(monkeypatch):
    from voicechange.presets import Voice

    resets = []
    monkeypatch.setattr(Voice, "reset", lambda self: resets.append(self.voice_name))
    FakeKeys.script = ["2", "2", "0", "0", "q"]
    runner.invoke(cli.app, ["run", "-i", "1", "-o", "2"])
    assert FakeEngine.instances[0].switches == ["grave", None]
    assert resets == ["grave"]


def test_run_unknown_preset():
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2", "-p", "nope"])
    assert result.exit_code == 1
    assert "preset 'nope' not found" in result.output
    assert not FakeEngine.instances


def test_bench_reports_every_preset():
    result = runner.invoke(cli.app, ["bench", "--seconds", "1"])
    assert result.exit_code == 0, result.output
    for name in ("ardilla", "grave", "radio", "robot"):
        assert name in result.output
    assert "SLOW" not in result.output


def test_bench_single_preset_and_unknown():
    result = runner.invoke(cli.app, ["bench", "--seconds", "1", "-p", "radio"])
    assert result.exit_code == 0
    assert "robot" not in result.output
    result = runner.invoke(cli.app, ["bench", "--seconds", "1", "-p", "nope"])
    assert result.exit_code == 1


def test_load_engine_reports_missing_engine(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "voicechange.audio.engine", None)
    with pytest.raises(typer.Exit):
        REAL_LOAD_ENGINE()
    assert "engine.py is not implemented yet" in capsys.readouterr().err


def test_process_writes_the_output(tmp_path):
    from conftest import make_sine

    from voicechange.audio.io import read_wav, write_wav

    write_wav(tmp_path / "in.wav", make_sine(440, 0.5))
    result = runner.invoke(
        cli.app,
        ["process", str(tmp_path / "in.wav"), str(tmp_path / "out.wav"), "--preset", "radio"],
    )
    assert result.exit_code == 0, result.output
    assert "Wrote" in result.output
    assert read_wav(tmp_path / "out.wav").shape == (24_000, 1)


def test_process_unknown_preset(tmp_path):
    from conftest import make_sine

    from voicechange.audio.io import write_wav

    write_wav(tmp_path / "in.wav", make_sine(440, 0.1))
    result = runner.invoke(
        cli.app, ["process", str(tmp_path / "in.wav"), str(tmp_path / "o.wav"), "-p", "nope"]
    )
    assert result.exit_code == 1
    assert "preset 'nope' not found" in result.output
    assert not (tmp_path / "o.wav").exists()


def test_process_missing_input(tmp_path):
    result = runner.invoke(
        cli.app, ["process", str(tmp_path / "x.wav"), str(tmp_path / "o.wav"), "-p", "radio"]
    )
    assert result.exit_code == 1
    assert "input file not found" in result.output


def test_process_rejects_bad_blocksize(tmp_path):
    result = runner.invoke(
        cli.app,
        ["process", "a.wav", "b.wav", "-p", "radio", "--blocksize", "300"],
    )
    assert result.exit_code != 0


def test_process_needs_exactly_one_of_preset_or_model(tmp_path):
    result = runner.invoke(cli.app, ["process", "a.wav", "b.wav"])
    assert result.exit_code == 1 and "exactly one" in result.output
    result = runner.invoke(cli.app, ["process", "a.wav", "b.wav", "-p", "radio", "-m", "x.pth"])
    assert result.exit_code == 1 and "exactly one" in result.output


def _fake_rvc(monkeypatch):
    """Replace the RVC converter with one using fake features (no downloads)."""
    from rvc_fakes import ConstantPitch, FakeEmbedder

    from voicechange.rvc import converter as conv
    from voicechange.rvc.model import load_model

    def from_files(cls, model_path, index_path=None, device=None, models_dir=None):
        index = conv.FeatureIndex(index_path) if index_path else None
        return cls(load_model(model_path, "cpu"), FakeEmbedder(), ConstantPitch(), index)

    monkeypatch.setattr(conv.VoiceConverter, "from_files", classmethod(from_files))


def test_process_with_model(tmp_path, monkeypatch):
    from conftest import make_harmonic
    from rvc_fakes import save_fake_model

    from voicechange.audio.io import read_wav, write_wav

    _fake_rvc(monkeypatch)
    model = save_fake_model(tmp_path / "voice.pth")
    write_wav(tmp_path / "in.wav", make_harmonic(150, 0.5))
    result = runner.invoke(
        cli.app,
        ["process", str(tmp_path / "in.wav"), str(tmp_path / "out.wav"),
         "-m", str(model), "--pitch", "3", "--device", "cpu"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "model voice, cpu" in result.output
    assert read_wav(tmp_path / "out.wav").shape == (24_000, 1)


def test_process_model_picks_up_the_index_next_to_it(tmp_path, monkeypatch):
    import faiss
    import numpy as np
    from conftest import make_harmonic
    from rvc_fakes import save_fake_model

    from voicechange.audio.io import write_wav

    _fake_rvc(monkeypatch)
    model = save_fake_model(tmp_path / "voice.pth")
    index = faiss.IndexFlatL2(768)
    index.add(np.random.default_rng(0).standard_normal((20, 768)).astype(np.float32))
    faiss.write_index(index, str(tmp_path / "added_voice.index"))
    write_wav(tmp_path / "in.wav", make_harmonic(150, 0.3))
    result = runner.invoke(
        cli.app,
        ["process", str(tmp_path / "in.wav"), str(tmp_path / "o.wav"), "-m", str(model),
         "--device", "cpu"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Using index" in result.output and "added_voice.index" in result.output


def test_process_model_errors(tmp_path):
    from conftest import make_harmonic

    from voicechange.audio.io import write_wav

    write_wav(tmp_path / "in.wav", make_harmonic(150, 0.1))
    args = ["process", str(tmp_path / "in.wav"), str(tmp_path / "o.wav"), "--device", "cpu"]
    result = runner.invoke(cli.app, [*args, "-m", str(tmp_path / "nope.pth")])
    assert result.exit_code == 1 and "model file not found" in result.output
    result = runner.invoke(cli.app, [*args, "-m", "x.pth", "--index", str(tmp_path / "n.index")])
    assert result.exit_code == 1 and "index file not found" in result.output
    result = runner.invoke(cli.app, [*args, "-m", "x.pth", "--pitch", "30"])
    assert result.exit_code != 0


FAST_RVC = [
    *("--block-ms", "60", "--crossfade-ms", "20", "--extra-ms", "100"),
    *("--lookahead-ms", "20", "--device", "cpu"),
]


def test_run_with_model_starts_and_stops_the_worker(tmp_path, monkeypatch):
    from rvc_fakes import save_fake_model

    _fake_rvc(monkeypatch)
    model = save_fake_model(tmp_path / "voice.pth")
    FakeKeys.script = ["0", "m"]
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2", "-m", str(model), *FAST_RVC])
    assert result.exit_code == 0, result.output
    (engine,) = FakeEngine.instances
    rvc = engine.effect
    assert rvc.voice_name == "rvc voice"
    assert engine.switches == [None, "rvc voice"]
    assert rvc._thread is None  # closed on exit
    # 60 block + 60 margin + 20 crossfade + 10 search + 20 lookahead
    assert "RVC adds 170 ms" in result.output
    assert "m rvc voice, +170 ms" in result.output
    assert "RVC: 0 chunks" in result.output


def test_run_model_option_errors(tmp_path):
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2", "-p", "robot", "-m", "x.pth"])
    assert result.exit_code == 1 and "at most one" in result.output
    result = runner.invoke(
        cli.app, ["run", "-i", "1", "-o", "2", "-m", "x.pth", "--block-ms", "125"]
    )
    assert result.exit_code == 1 and "multiple of 10 ms" in result.output
    assert not FakeEngine.instances


def test_process_with_model_in_stream_mode(tmp_path, monkeypatch):
    from conftest import make_harmonic
    from rvc_fakes import save_fake_model

    from voicechange.audio.io import read_wav, write_wav

    _fake_rvc(monkeypatch)
    model = save_fake_model(tmp_path / "voice.pth")
    write_wav(tmp_path / "in.wav", make_harmonic(150, 0.5))
    result = runner.invoke(
        cli.app,
        ["process", str(tmp_path / "in.wav"), str(tmp_path / "out.wav"), "-m", str(model),
         "--stream", *FAST_RVC],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "chunks of 60 ms" in result.output
    out = read_wav(tmp_path / "out.wav")
    assert out.shape == (24_000, 1) and abs(out).max() > 0


def test_bench_with_model(tmp_path, monkeypatch):
    from itertools import count
    from types import SimpleNamespace

    from rvc_fakes import save_fake_model

    from voicechange import bench

    _fake_rvc(monkeypatch)
    # Each reading of the clock is 10 ms after the last one, so every chunk takes 10 ms
    # however busy the machine is. The verdict needs 10 + 10.7 (callback block) <= margin.
    ticks = count()
    clock = SimpleNamespace(perf_counter=lambda: 0.010 * next(ticks))
    monkeypatch.setattr(bench, "time", clock)
    model = save_fake_model(tmp_path / "voice.pth")
    args = ["bench", "-m", str(model), "--seconds", "1", *FAST_RVC]
    result = runner.invoke(cli.app, [*args, "--margin-ms", "21"])
    assert result.exit_code == 0, result.output
    assert "Chunk 60 ms: 10.0 ms mean, 10.0 p99, 10.0 max (RTF 0.17)" in result.output
    assert "OK" in result.output and "SLOW" not in result.output
    assert "Device: cpu (CPU), torch" in result.output
    assert "Mean per stage (ms): f0 " in result.output
    result = runner.invoke(cli.app, [*args, "--margin-ms", "20"])
    assert result.exit_code == 1 and "SLOW" in result.output


def test_run_reports_a_failing_model(tmp_path, monkeypatch):
    import time

    import numpy as np
    from conftest import make_harmonic
    from rvc_fakes import save_fake_model

    from voicechange.rvc.realtime import StreamingConverter

    _fake_rvc(monkeypatch)
    monkeypatch.setattr(StreamingConverter, "warmup", lambda self, graphs=True: None)

    def out_of_memory(self):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(StreamingConverter, "_synthesize", out_of_memory)

    class SpeakingKeys(FakeKeys):
        """Every poll also plays 100 ms of voice, as the audio callback would."""

        def poll(self):
            out = FakeEngine.instances[0].effect.process(make_harmonic(150, 0.1))
            assert not np.any(out)  # silence, never the untransformed voice
            time.sleep(0.05)
            return super().poll()

    monkeypatch.setattr(cli, "_key_reader", SpeakingKeys)
    FakeKeys.script = [None] * 6 + ["q"]
    model = save_fake_model(tmp_path / "voice.pth")
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2", "-m", str(model), *FAST_RVC])
    assert result.exit_code == 0, result.output
    assert result.output.count("rvc voice is failing (RuntimeError: CUDA out of memory)") == 1
    assert FakeEngine.instances[0].switches == []  # no automatic passthrough
    stats = result.output.split("Stopped.")[1]
    assert "chunks failed" in stats and "CUDA out of memory" in stats


@pytest.mark.parametrize("failed", [0, 2])
@pytest.mark.parametrize("underruns", [0, 5])
def test_rvc_stats_tell_failures_from_a_slow_gpu(failed, underruns):
    from types import SimpleNamespace

    from voicechange.rvc.realtime import RVCStats, StreamParams

    error = "RuntimeError: CUDA out of memory" if failed else None
    stats = RVCStats(chunks=100, failed=failed, underruns=underruns, busy_s=3.0, error=error)
    rvc = SimpleNamespace(
        session_stats=lambda: stats, converter=SimpleNamespace(stream=StreamParams())
    )
    text = cli._rvc_stats(rvc)
    assert ("2 chunks failed, last error: RuntimeError: CUDA out of memory" in text) == (failed > 0)
    assert ("GPU was late" in text) == (underruns > 0)


def test_run_stats_cover_every_activation(tmp_path, monkeypatch):
    from conftest import make_harmonic
    from rvc_fakes import save_fake_model

    _fake_rvc(monkeypatch)

    class DropoutKeys(FakeKeys):
        """The first poll finds the RVC voice active and makes it run dry."""

        def poll(self):
            if len(self.keys) == len(FakeKeys.script):
                FakeEngine.instances[0].effect.process(make_harmonic(150, 1.0))
            return super().poll()

    monkeypatch.setattr(cli, "_key_reader", DropoutKeys)
    FakeKeys.script = [None, "0", "m", "q"]
    model = save_fake_model(tmp_path / "voice.pth")
    result = runner.invoke(cli.app, ["run", "-i", "1", "-o", "2", "-m", str(model), *FAST_RVC])
    assert result.exit_code == 0, result.output
    assert "1 underruns, 1 overflows" in result.output
    assert "GPU was late" in result.output


def test_bench_with_model_needs_one_chunk_of_signal():
    # Checked before loading the model, which does not even exist here.
    result = runner.invoke(
        cli.app, ["bench", "-m", "x.pth", "--seconds", "0.5", "--block-ms", "1000"]
    )
    assert result.exit_code == 1
    assert "--seconds must be at least 1" in result.output


def test_run_tells_a_permanent_failure_after_a_passing_one(capsys):
    from session_fakes import FakeEngine as QuietEngine
    from session_fakes import FakeVoice

    from voicechange.session import FailureWatch, Session

    voice, now = FakeVoice("rvc x"), [0.0]
    # What happens before each poll: (seconds, error)
    story = [(0, "OOM"), (1, "OOM"), (30, None), (60, "OOM"), (61, "OOM"), (90, "device lost")]

    class Keys:
        def poll(self):
            if not story:
                return "q"
            now[0], error = story.pop(0)
            if error is not None:
                voice.failed += 1
                voice.error = error
            return None

    session = Session(QuietEngine, 1, 2, voice=voice)
    watch = FailureWatch(clock=lambda: now[0])
    cli._control_loop(session, {"m": voice}, Keys(), poll_s=0, watch=watch)
    lines = [line for line in capsys.readouterr().out.splitlines() if "is failing" in line]
    assert ["OOM" in line for line in lines] == [True, True, False]
    assert "device lost" in lines[-1]


def test_ui_without_tk_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "voicechange.ui.window", None)
    result = runner.invoke(cli.app, ["ui"])
    assert result.exit_code == 1 and "Tkinter" in result.output


def test_ui_without_a_screen_is_explained(monkeypatch):
    from types import SimpleNamespace

    def run():
        raise RuntimeError("no display name")

    monkeypatch.setitem(sys.modules, "voicechange.ui.window", SimpleNamespace(run=run))
    result = runner.invoke(cli.app, ["ui"])
    assert result.exit_code == 1 and "no display name" in result.output
