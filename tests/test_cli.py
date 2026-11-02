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

    def __init__(self, input_device, output_device, blocksize=512, samplerate=48_000):
        self.args = (input_device, output_device, blocksize, samplerate)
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


def _interrupt():
    raise KeyboardInterrupt


@pytest.fixture(autouse=True)
def fake_system(monkeypatch):
    FakeEngine.instances.clear()
    monkeypatch.setattr(cli, "list_devices", lambda: DEVICES)
    monkeypatch.setattr(cli, "_load_engine", lambda: FakeEngine)
    monkeypatch.setattr(cli, "_wait_until_interrupted", _interrupt)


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


def test_load_engine_reports_missing_engine(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "voicechange.audio.engine", None)
    with pytest.raises(typer.Exit):
        REAL_LOAD_ENGINE()
    assert "engine.py is not implemented yet" in capsys.readouterr().err
