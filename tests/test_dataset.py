"""`voicechange dataset`: cutting, joining, safety of the user's files and detection."""

import csv
import hashlib
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import make_harmonic, make_noise
from dataset_signals import CHECK, SR, TUNE, mix, voice
from typer.testing import CliRunner

from voicechange import cli
from voicechange import dataset_output as output_module
from voicechange.dataset import (
    DatasetError,
    DatasetParams,
    build_dataset,
    find_phrases,
    frame_levels,
    judge,
    measure,
    stream_levels,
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
    build_dataset(src, out, overwrite=True)
    names = {p.name for p in (out / "clips").iterdir()}
    assert names == {"clip_0001.wav", "no_voice_0001.wav"}


# -- `--overwrite` may only remove what an earlier run made ----------------------------


@pytest.fixture
def made(dirs):
    """An earlier run with clips and rejected pieces, plus files of the user."""
    src, out = dirs
    write(src / "a.wav", phrase(12), silence(1), 0.3 * make_noise(1.0)[:, 0])
    build_dataset(src, out)
    (out / "clips" / "clip_2023.wav").write_bytes(b"mine")
    (out / "rejected" / "my_take_2024.wav").write_bytes(b"mine")
    return src, out


def refuses(src, out, match=None):
    """Nothing changes in either folder, and no temporary files stay."""
    before = snapshot(src), snapshot(out)
    with pytest.raises(DatasetError, match=match):
        build_dataset(src, out, overwrite=True)
    assert (snapshot(src), snapshot(out)) == before
    assert {p.name for p in out.iterdir()} <= {"clips", "rejected", "report.csv", "real"}


def relist(out, name, result="kept"):
    """Add a row to the report, as if the command had written `name`."""
    with (out / "report.csv").open("a", encoding="utf-8", newline="") as f:
        f.write(f"{result},{name},,x.wav,0,1,0,0,0,,1,{'0' * 64}\r\n")


def test_overwrite_keeps_unlisted_files_with_names_like_ours(made):
    src, out = made
    build_dataset(src, out, overwrite=True)
    assert (out / "clips" / "clip_2023.wav").read_bytes() == b"mine"
    assert (out / "rejected" / "my_take_2024.wav").read_bytes() == b"mine"
    assert {p.name for p in out.iterdir()} == {"clips", "rejected", "report.csv"}


@pytest.mark.parametrize(
    "report", [b"", b"name,notes\r\nx,y\r\n", b"\xff\xfe\x00bad", b"result;clip;reason\r\n"]
)
def test_a_report_that_is_not_ours_is_refused(made, report):
    src, out = made
    (out / "report.csv").write_bytes(report)
    refuses(src, out, "report.csv")


@pytest.mark.parametrize(
    "name",
    [
        "../in/a.wav",
        "clips/../../in/a.wav",
        "/etc/passwd",
        "C:/x/clip_0001.wav",
        "clips\\clip_0001.wav",
        "clips/mine.wav",
        "rejected/my_take_2024.wav",
        "rejected/clip_0001.wav",
        "clips/clip_0001.wav\n",
        "",
    ],
)
def test_a_report_that_lists_strange_names_is_refused(made, name):
    src, out = made
    relist(out, f'"{name}"')
    refuses(src, out, "report.csv")


def test_a_clip_the_user_edited_is_not_replaced(made):
    src, out = made
    clip = out / "clips" / "clip_0002.wav"
    x, rate = sf.read(clip)
    sf.write(clip, x[: len(x) // 2], rate)  # trimmed in an editor
    refuses(src, out, "clip_0002.wav")
    sf.write(clip, x[::-1], rate)  # the same size
    refuses(src, out, "clip_0002.wav")


def test_a_report_of_an_older_version_is_refused(made):
    src, out = made
    with (out / "report.csv").open(encoding="utf-8-sig", newline="") as f:
        old = [row[:10] for row in csv.reader(f)]
    with (out / "report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(old)
    refuses(src, out, "older version")


def test_a_report_created_by_the_user_during_a_first_run_is_kept(dirs):
    src, out = dirs
    write(src / "a.wav", phrase(4))
    with pytest.raises(DatasetError, match="report.csv"):
        build_dataset(src, out, notify=lambda _: (out / "report.csv").write_bytes(b"mine"))
    assert (out / "report.csv").read_bytes() == b"mine"
    assert {p.name for p in out.iterdir()} == {"report.csv"}


def interrupt_moves(monkeypatch, *calls):
    """Ctrl+C right after these moves (1 = the first)."""
    real, count = output_module.os.rename, [0]

    def rename(a, b):
        real(a, b)
        count[0] += 1
        if count[0] in calls:
            raise KeyboardInterrupt

    monkeypatch.setattr(output_module.os, "rename", rename)


@pytest.mark.parametrize("call", range(1, 9))
def test_interrupting_any_move_puts_everything_back(made, monkeypatch, call):
    src, out = made
    before = snapshot(out)
    assert len(before) == 6  # 3 listed files, the report and 2 of the user: 8 moves
    interrupt_moves(monkeypatch, call)
    with pytest.raises(KeyboardInterrupt):
        build_dataset(src, out, overwrite=True)
    assert snapshot(out) == before


def test_a_second_interruption_during_the_undo_loses_nothing(made, monkeypatch):
    src, out = made
    before = snapshot(out)
    interrupt_moves(monkeypatch, 4, 5)
    with pytest.raises(DatasetError, match="old"):
        build_dataset(src, out, overwrite=True)
    (temp,) = out.glob(".dataset-*")
    saved = {name: digest for name, digest in snapshot(out).items() if "/new/" not in name}
    assert sorted(saved.values()) == sorted(before.values())
    assert any((temp / "old").rglob("*.wav"))


def test_a_listed_name_that_is_not_a_regular_file_is_refused(made):
    src, out = made
    clip = out / "clips" / "clip_0001.wav"
    clip.unlink()
    clip.symlink_to(src / "a.wav")
    refuses(src, out, "clip_0001.wav")
    clip.unlink()
    clip.mkdir()
    refuses(src, out, "clip_0001.wav")


@pytest.mark.parametrize("folder", ["clips", "rejected"])
@pytest.mark.parametrize("seen_as_link", [True, False])  # False: a Windows junction
def test_linked_folders_are_refused(made, monkeypatch, folder, seen_as_link):
    src, out = made
    (out / folder).rename(src / "sub")
    (out / folder).symlink_to(src / "sub", target_is_directory=True)
    if not seen_as_link:
        monkeypatch.setattr(output_module, "_is_link", lambda path: False)
    refuses(src, out, folder)


def test_a_linked_report_is_refused(made):
    src, out = made
    (out / "report.csv").rename(src / "report.csv")
    (out / "report.csv").symlink_to(src / "report.csv")
    refuses(src, out, "report.csv")


def test_windows_junctions_are_links(monkeypatch, tmp_path):
    from types import SimpleNamespace

    mode = tmp_path.lstat().st_mode
    for tag, link in ((0xA0000003, True), (0xA000000C, True), (0, False), (0x9000001A, False)):
        # The last one is a OneDrive folder.
        info = SimpleNamespace(st_mode=mode, st_reparse_tag=tag)
        monkeypatch.setattr(output_module.os, "lstat", lambda path, info=info: info)
        assert output_module._is_link(tmp_path) is link


def test_a_new_clip_never_replaces_a_file_of_the_user(made):
    src, out = made
    (out / "clips" / "clip_0003.wav").write_bytes(b"mine")
    write(src / "a.wav", phrase(30))
    refuses(src, out, "clip_0003.wav")


@pytest.mark.parametrize("locked", ["report.csv", "clip_0002.wav", "no_voice_0001.wav"])
def test_a_file_open_in_another_program_loses_nothing(made, monkeypatch, locked):
    src, out = made
    real = os.rename

    def rename(a, b):  # as Windows does
        if ".dataset-" not in str(a) and Path(a).name == locked:
            raise PermissionError(13, "in use", str(a))
        if locked == "report.csv" and Path(b).name == locked:
            raise PermissionError(13, "in use", str(b))
        real(a, b)

    monkeypatch.setattr(output_module.os, "rename", rename)
    refuses(src, out, "in use")


def test_a_locked_report_is_noticed_before_working(made, monkeypatch):
    src, out = made
    real = Path.open

    def locked(self, mode="r", *args, **kwargs):
        if self == out / "report.csv" and mode != "r":
            raise PermissionError(13, "in use")
        return real(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", locked)
    said = []
    with pytest.raises(DatasetError, match="report.csv"):
        build_dataset(src, out, overwrite=True, notify=said.append)
    assert said == []


@pytest.mark.parametrize("overwrite", [False, True])
def test_an_interrupted_run_leaves_everything_as_it_was(made, overwrite):
    src, out = made
    if not overwrite:
        out = out.with_name("fresh")
        out.mkdir()
    before = snapshot(out)
    write(src / "b.wav", phrase(4))

    def stop(source):
        if source == "b.wav":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        build_dataset(src, out, overwrite=overwrite, notify=stop)
    assert snapshot(out) == before


# -- long files ------------------------------------------------------------------------


def test_long_files_do_not_fill_the_memory(dirs):
    src, out = dirs
    x = np.concatenate([silence(1), phrase(12), silence(1)])
    with sf.SoundFile(src / "long.wav", "w", 44_100, 2) as f:
        f.write(np.stack([x, x], axis=1))
        for _ in range(180):
            f.write(np.zeros((44_100, 2), dtype=np.float32))
        f.write(np.stack([x, x], axis=1))
    build_dataset(src, out)  # imports and caches first
    tracemalloc.start()
    try:
        summary = build_dataset(src, out, overwrite=True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert summary.input_s > 180 and len(rows(out)) >= 2
    assert peak < 60e6  # the whole file is 64 MB as mono float64 before resampling


def test_levels_in_blocks_are_the_same():
    x = np.concatenate([phrase(3), silence(1), phrase(2.123)])
    expected = frame_levels(x)
    for size in (100, 480, 12_345, len(x)):
        blocks = [x[i : i + size] for i in range(0, len(x), size)]
        n, levels = stream_levels(blocks)
        assert n == len(x)
        np.testing.assert_allclose(levels, expected, atol=1e-6)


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


def test_cli_survives_names_the_output_cannot_show(dirs):
    src, out = dirs
    write(src / "\u30a2\u30fc\u30ea.wav", phrase(4))
    code = "from voicechange.cli import app; app()"
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    args = [sys.executable, "-c", code, "dataset", str(src), str(out)]
    result = subprocess.run(args, env=env, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert b"???.wav" in result.stdout and b"Kept: 1 clips" in result.stdout
    assert rows(out)[0]["source"] == "\u30a2\u30fc\u30ea.wav"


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
