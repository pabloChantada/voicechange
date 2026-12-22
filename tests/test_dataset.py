"""`voicechange dataset`: cutting, joining, safety of the user's files and detection."""

import csv
import hashlib

import numpy as np
import pytest
import soundfile as sf
from conftest import make_harmonic, make_noise
from dataset_signals import CHECK, SR, TUNE, mix, voice
from typer.testing import CliRunner

from voicechange import cli
from voicechange.dataset import (
    DatasetError,
    DatasetParams,
    build_dataset,
    find_phrases,
    judge,
    measure,
)

P = DatasetParams()
runner = CliRunner()


def phrase(seconds, f0=150):
    """Voice-like sound: the level goes up and down like syllables, the pitch moves."""
    t = np.arange(int(seconds * SR)) / SR
    f = f0 * (1 + 0.15 * np.sin(2 * np.pi * 0.9 * t))
    p = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(k * p) / k for k in range(1, 9)) * (0.05 + np.sin(2 * np.pi * 2 * t) ** 2)
    return (0.2 * x).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def write(path, *parts, sr=SR, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.concatenate(parts), sr, **kwargs)


def rows(out):
    with (out / "report.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def snapshot(folder):
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def dirs(tmp_path):
    (tmp_path / "in").mkdir()
    return tmp_path / "in", tmp_path / "out"


# -- phrases ---------------------------------------------------------------------------


def test_silence_has_no_phrases():
    assert find_phrases(silence(2), P) == []
    assert find_phrases(silence(0), P) == []
    assert find_phrases(1e-5 * make_noise(1.0)[:, 0], P) == []


def test_long_silences_are_removed_and_short_ones_kept():
    x = np.concatenate([silence(1), phrase(1), silence(0.2), phrase(1), silence(2), phrase(1)])
    found = [(a / SR, b / SR) for a, b in find_phrases(x, P)]
    assert np.allclose(found, [(0.85, 3.35), (5.05, 6.2)], atol=0.06)


def test_phrases_never_overlap_and_never_leave_the_file():
    x = np.concatenate([phrase(1), silence(0.45), phrase(1), silence(0.42), phrase(1)])
    found = find_phrases(x, P)
    flat = [t for piece in found for t in piece]
    assert len(found) == 3 and flat == sorted(flat)
    assert flat[0] >= 0 and flat[-1] <= len(x)


def test_long_phrases_are_cut_at_a_quiet_moment():
    x = phrase(20)
    found = find_phrases(x, P)
    assert found[0][0] == 0 and found[-1][1] == len(x)
    assert all(a[1] == b[0] for a, b in zip(found, found[1:], strict=False))  # nothing lost
    assert all(b - a <= (P.max_s - P.min_s) * SR for a, b in found)
    for _, cut in found[:-1]:
        around = np.sqrt(np.mean(x[cut - 480 : cut + 480] ** 2))
        assert around < 0.3 * np.sqrt(np.mean(x**2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_s": 0},
        {"min_s": 5, "max_s": 9},
        {"silence_db": 0},
        {"pad_s": -1},
        {"min_s": float("nan")},
    ],
)
def test_invalid_params(kwargs):
    with pytest.raises(DatasetError):
        DatasetParams(**kwargs)


# -- clips -----------------------------------------------------------------------------


def test_clips_have_the_right_length_and_format(dirs):
    src, out = dirs
    write(src / "long.wav", phrase(25), silence(1), phrase(2))
    write(src / "short.wav", phrase(1.2))
    summary = build_dataset(src, out)
    clips = sorted((out / "clips").glob("*.wav"))
    assert len(clips) == summary.kept_clips > 2
    for clip in clips:
        info = sf.info(clip)
        assert (info.samplerate, info.channels, info.subtype) == (SR, 1, "PCM_16")
        assert P.min_s <= info.duration <= P.max_s
    assert summary.kept_s == pytest.approx(28.2, abs=0.5)  # no phrase was lost
    assert not summary.rejected


def test_short_lines_of_a_folder_are_joined_but_folders_are_not_mixed(dirs):
    src, out = dirs
    for who in ("ahri", "garen"):
        for i in range(4):
            write(src / who / f"line{i}.wav", phrase(1.0))
    build_dataset(src, out)
    sources = {}
    for row in rows(out):
        sources.setdefault(row["clip"], set()).add(row["source"].split("/")[0])
    assert len(sources) >= 2 and all(len(who) == 1 for who in sources.values())


def test_without_joining_files_short_ones_are_rejected(dirs):
    src, out = dirs
    for i in range(4):
        write(src / f"line{i}.wav", phrase(1.0))
    summary = build_dataset(src, out, join_files=False)
    assert summary.kept_clips == 0 and summary.rejected == {"too short": 4}


def test_any_rate_and_channels_are_converted(dirs):
    src, out = dirs
    x = make_harmonic(150, 4)[:, 0]
    x = x[::2] * (0.05 + np.sin(2 * np.pi * np.arange(len(x[::2])) / 24_000) ** 2)
    write(src / "stereo.flac", np.stack([x, x], axis=1), sr=24_000)
    build_dataset(src, out, DatasetParams(max_steady=1))
    (clip,) = (out / "clips").glob("*.wav")
    assert sf.info(clip).samplerate == SR and sf.info(clip).channels == 1


def test_rejected_pieces_are_saved_and_listed_with_the_reason(dirs):
    src, out = dirs
    write(src / "a.wav", phrase(4), silence(1), 0.3 * make_noise(2.0)[:, 0], silence(1), phrase(4))
    summary = build_dataset(src, out)
    assert summary.rejected == {"no voice": 1} and summary.kept_clips == 2
    (row,) = [r for r in rows(out) if r["result"] == "rejected"]
    assert row["reason"] == "no voice" and row["source"] == "a.wav"
    assert float(row["start_s"]) == pytest.approx(4.85, abs=0.05)
    saved, _ = sf.read(out / row["clip"])
    assert row["clip"].startswith("rejected/") and len(saved) == pytest.approx(2.3 * SR, abs=5000)


# -- the user's files ------------------------------------------------------------------


def mixed_folder(src):
    write(src / "b" / "voice.wav", voice())
    write(src / "a.wav", phrase(12), silence(1), make_noise(1.0)[:, 0])
    (src / "broken.wav").write_bytes(b"RIFF not really audio")
    (src / "empty.wav").write_bytes(b"")
    write(src / "silent.wav", silence(1))
    write(src / "nan.wav", np.full(4800, np.nan, dtype=np.float32), subtype="FLOAT")
    (src / "video.mp4").write_bytes(b"x")
    (src / "notes.txt").write_text("hello")


def test_input_files_are_never_touched(dirs):
    src, out = dirs
    mixed_folder(src)
    before = snapshot(src)
    build_dataset(src, out)
    build_dataset(src, out, overwrite=True)
    assert snapshot(src) == before


def test_same_input_same_output(dirs, tmp_path):
    src, out = dirs
    mixed_folder(src)
    build_dataset(src, out)
    build_dataset(src, tmp_path / "again")
    assert snapshot(out) == snapshot(tmp_path / "again") != {}


def test_problem_files_are_explained_and_the_rest_goes_on(dirs):
    src, out = dirs
    mixed_folder(src)
    summary = build_dataset(src, out)
    problems = dict(summary.problems)
    assert set(problems) == {"broken.wav", "empty.wav", "silent.wav", "nan.wav", "video.mp4"}
    assert "convert it to wav" in problems["video.mp4"]
    assert "silent" in problems["silent.wav"] and "invalid" in problems["nan.wav"]
    assert summary.kept_clips > 0 and summary.ignored == 1
    listed = {r["source"] for r in rows(out) if r["result"] == "not used"}
    assert listed == set(problems)


def test_a_non_empty_output_is_refused(dirs):
    src, out = dirs
    write(src / "a.wav", phrase(4))
    out.mkdir()
    (out / "mine.txt").write_text("important")
    for overwrite in (False, True):  # it was not made by this command
        with pytest.raises(DatasetError):
            build_dataset(src, out, overwrite=overwrite)
    assert snapshot(out).keys() == {"mine.txt"}


def test_overwrite_replaces_only_what_the_command_made(dirs):
    src, out = dirs
    write(src / "a.wav", phrase(12))
    build_dataset(src, out)
    with pytest.raises(DatasetError, match="--overwrite"):
        build_dataset(src, out)
    (out / "clips" / "recorded by me.wav").write_bytes(b"mine")
    write(src / "a.wav", phrase(4))
    summary = build_dataset(src, out, overwrite=True)
    assert summary.kept_clips == 1
    names = {p.name for p in (out / "clips").iterdir()}
    assert names == {"clip_0001.wav", "recorded by me.wav"}


def test_overwrite_keeps_the_pieces_the_user_recovered(dirs):
    src, out = dirs
    write(src / "a.wav", phrase(4), silence(1), 0.3 * make_noise(1.0)[:, 0])
    build_dataset(src, out)
    (out / "rejected" / "no_voice_0001.wav").rename(out / "clips" / "no_voice_0001.wav")
    (out / "clips" / "clip_12345.wav").write_bytes(b"from a very long run")
    build_dataset(src, out, overwrite=True)
    names = {p.name for p in (out / "clips").iterdir()}
    assert names == {"clip_0001.wav", "no_voice_0001.wav"}


@pytest.mark.parametrize("out", ["in", "in/out", "."])
def test_input_and_output_cannot_contain_each_other(tmp_path, out):
    write(tmp_path / "in" / "a.wav", phrase(4))
    with pytest.raises(DatasetError, match="inside"):
        build_dataset(tmp_path / "in", tmp_path / out)


def test_input_must_be_a_folder(tmp_path):
    with pytest.raises(DatasetError, match="folder"):
        build_dataset(tmp_path / "nope", tmp_path / "out")
    assert not (tmp_path / "out").exists()


# -- detection (measured in scripts/measure_dataset.py, see ADR 0007) -------------------


def reasons(x):
    return [judge(measure(x[a:b]), P) for a, b in find_phrases(x, P)]


def test_the_clean_voice_is_kept():
    assert reasons(voice()) == [None]


@pytest.mark.parametrize("make", [*TUNE["music"], *CHECK["music"]], ids=lambda f: f.__name__)
@pytest.mark.parametrize("snr_db", [5, 10])
def test_clear_music_under_the_voice_is_rejected(make, snr_db):
    assert None not in reasons(mix(voice(), make(len(voice()), 50), snr_db))


@pytest.mark.parametrize("make", [*TUNE["noise"], *CHECK["noise"]], ids=lambda f: f.__name__)
@pytest.mark.parametrize("snr_db", [5, 10])
def test_clear_noise_under_the_voice_is_rejected(make, snr_db):
    assert None not in reasons(mix(voice(), make(len(voice()), 50), snr_db))


def test_limits_can_be_changed():
    noisy = mix(voice(), TUNE["noise"][0](len(voice()), 0), 10)
    m = measure(noisy)
    assert judge(m, P) == "background"
    assert judge(m, DatasetParams(max_background_db=-5)) is None


# -- command ---------------------------------------------------------------------------


def test_cli_prints_a_summary(dirs):
    src, out = dirs
    mixed_folder(src)
    result = runner.invoke(cli.app, ["dataset", str(src), str(out)])
    assert result.exit_code == 0, result.output
    assert "clips" in result.output and "no voice" in result.output
    assert "broken.wav" in result.output and "report.csv" in result.output
    result = runner.invoke(cli.app, ["dataset", str(src), str(out)])
    assert result.exit_code == 1 and "--overwrite" in result.output
    result = runner.invoke(cli.app, ["dataset", str(src), str(out), "--overwrite"])
    assert result.exit_code == 0, result.output


def test_cli_fails_when_nothing_can_be_used(dirs):
    src, out = dirs
    (src / "notes.txt").write_text("hello")
    result = runner.invoke(cli.app, ["dataset", str(src), str(out)])
    assert result.exit_code == 1 and "no usable" in result.output


def test_cli_options_reach_the_limits(dirs):
    src, out = dirs
    write(src / "a.wav", mix(voice(), TUNE["noise"][0](len(voice()), 0), 10))
    args = ["dataset", str(src), str(out)]
    assert runner.invoke(cli.app, args).exit_code == 1
    result = runner.invoke(cli.app, [*args, "--overwrite", "--max-background-db", "-5"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(cli.app, [*args, "--overwrite", "--min-s", "6"])
    assert result.exit_code == 1 and "twice" in result.output
