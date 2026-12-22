"""Round-trip latency: delay detection on synthetic recordings and the CLI (no devices)."""

import numpy as np
import pytest
from typer.testing import CliRunner

from voicechange import cli
from voicechange.audio import latency
from voicechange.audio.devices import DeviceInfo
from voicechange.audio.latency import LatencyError, find_delays, make_playback, make_probe

SR = 48_000
runner = CliRunner()


def loop_back(playback: np.ndarray, delay: int, gain: float = 1.0, noise: float = 0.0):
    """What the input would record if the output came back `delay` samples later."""
    rec = np.zeros_like(playback)
    rec[delay:] = gain * playback[: len(playback) - delay]
    if noise:
        rec += np.random.default_rng(0).normal(0, noise, len(rec)).astype(np.float32)
    return rec


def test_probe_is_short_and_not_clipped():
    probe = make_probe(SR)
    assert probe.dtype == np.float32
    assert len(probe) == int(latency.PROBE_S * SR)
    assert np.abs(probe).max() <= 0.5
    assert abs(probe[0]) < 1e-3 and abs(probe[-1]) < 1e-3  # faded: no click


def test_playback_places_probes_at_starts():
    playback, starts = make_playback(SR, 3)
    assert len(starts) == 3
    assert np.all(playback[: starts[0]] == 0)
    np.testing.assert_array_equal(playback[starts[1] : starts[1] + 100], make_probe(SR)[:100])


@pytest.mark.parametrize("delay", [0, 1, 2_640, 9_600, 20_000])
def test_finds_exact_delay(delay):
    playback, starts = make_playback(SR, 4)
    delays = find_delays(loop_back(playback, delay), starts, SR)
    assert delays == [delay / SR] * 4


def test_finds_delay_with_quiet_noisy_loop():
    # Acoustic loop: much quieter and with background noise.
    playback, starts = make_playback(SR, 5)
    rec = loop_back(playback, 3_000, gain=0.05, noise=0.01)
    delays = find_delays(rec, starts, SR)
    assert len(delays) == 5
    assert all(abs(d * SR - 3_000) <= 1 for d in delays)


def test_silence_finds_no_probe():
    playback, starts = make_playback(SR, 3)
    rec = np.random.default_rng(1).normal(0, 0.01, len(playback)).astype(np.float32)
    assert find_delays(rec, starts, SR) == []


def test_measure_raises_when_nothing_comes_back(monkeypatch):
    monkeypatch.setattr(
        latency, "record_roundtrip", lambda i, o, p, sr, b: (np.zeros_like(p), (0.01, 0.02))
    )
    with pytest.raises(LatencyError, match="CABLE"):
        latency.measure(1, 2, SR, 512, repeats=2)


DEVICES = [
    DeviceInfo(1, "CABLE Output", "Windows WASAPI", 1, 0, 48000.0),
    DeviceInfo(2, "CABLE Input", "Windows WASAPI", 0, 2, 48000.0),
]


@pytest.fixture
def fake_loop(monkeypatch):
    monkeypatch.setattr(cli, "list_devices", lambda: DEVICES)
    calls = []

    def fake_record(i, o, playback, sr, blocksize):
        calls.append((i, o, blocksize))
        return loop_back(playback, 2_640), (0.022, 0.0327)

    monkeypatch.setattr(latency, "record_roundtrip", fake_record)
    return calls


def test_cli_reports_round_trip(fake_loop):
    result = runner.invoke(cli.app, ["latency", "-i", "1", "-o", "2", "--repeats", "3"])
    assert result.exit_code == 0, result.output
    assert fake_loop == [(1, 2, 512)]
    assert "Round trip: 55.0 ms median" in result.output
    assert "3/3 probes found" in result.output
    assert "22.0 + out 32.7 = 54.7 ms" in result.output


def test_cli_fails_without_loop(monkeypatch):
    monkeypatch.setattr(cli, "list_devices", lambda: DEVICES)
    monkeypatch.setattr(
        latency, "record_roundtrip", lambda i, o, p, sr, b: (np.zeros_like(p), (0.0, 0.0))
    )
    result = runner.invoke(cli.app, ["latency", "-i", "1", "-o", "2"])
    assert result.exit_code == 1
    assert "no probe came back" in result.output


def test_cli_rejects_bad_devices(fake_loop):
    result = runner.invoke(cli.app, ["latency", "-i", "2", "-o", "1"])
    assert result.exit_code == 1
    assert fake_loop == []


@pytest.mark.parametrize(
    ("delay_ms", "missed"), [(120, 0), (590, 0), (650, 1), (750, 1), (1300, 2)]
)
def test_delay_longer_than_the_spacing_is_flagged(monkeypatch, delay_ms, missed):
    # Beyond SPACING_S each probe is taken for the next one: 650 ms looks like 50.
    def record(i, o, playback, sr, blocksize):
        return loop_back(playback, delay_ms * SR // 1000, noise=1e-4), (0.01, 0.02)

    monkeypatch.setattr(latency, "record_roundtrip", record)
    result = latency.measure(1, 2, SR, 512, repeats=5)
    assert result.missed_first == missed
    assert 1000 * result.longest_median == pytest.approx(delay_ms, abs=1)


def test_a_lost_last_probe_is_not_flagged(monkeypatch):
    def record(i, o, playback, sr, blocksize):
        rec = loop_back(playback, 2_640)
        rec[-int(0.58 * SR) :] = 0  # cuts the last probe
        return rec, (0.01, 0.02)

    monkeypatch.setattr(latency, "record_roundtrip", record)
    result = latency.measure(1, 2, SR, 512, repeats=4)
    assert len(result.delays) == 3 and result.missed_first == 0


def test_cli_warns_when_the_delay_may_be_longer(monkeypatch, fake_loop):
    monkeypatch.setattr(
        latency,
        "record_roundtrip",
        lambda i, o, p, sr, b: (loop_back(p, 650 * SR // 1000), (0.022, 0.0327)),
    )
    result = runner.invoke(cli.app, ["latency", "-i", "1", "-o", "2"])
    assert result.exit_code == 0, result.output
    assert "Warning" in result.output and "650 ms" in result.output


def test_cli_does_not_warn_normally(fake_loop):
    result = runner.invoke(cli.app, ["latency", "-i", "1", "-o", "2"])
    assert "Warning" not in result.output
