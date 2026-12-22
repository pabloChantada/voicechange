"""Turn a folder of audio into clips to train an RVC voice (`voicechange dataset`, ADR 0007).

Each file: find the phrases (what is louder than silence) -> cut the long ones -> measure
each piece -> reject those with music, noise or no voice -> join the good ones into clips.
Input files are only read. The same input always gives the same output.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from voicechange.audio.io import read_wav, write_wav
from voicechange.effects.base import SAMPLERATE

HOP = SAMPLERATE // 100  # 10 ms
FRAME = 3 * HOP  # level is measured over 30 ms
ANALYSIS_RATE = 16_000
SILENT_DBFS = -70.0  # a file whose loud parts are below this has nothing in it
FADE_S = 0.005  # at each cut, so joins do not click

READABLE = {".wav", ".flac", ".ogg", ".oga", ".opus", ".mp3", ".aif", ".aiff", ".w64", ".caf"}
CONVERT_FIRST = {".m4a", ".mp4", ".aac", ".wma", ".mkv", ".webm", ".mov", ".avi", ".wem", ".bnk"}

CLIPS, REJECTED, REPORT = "clips", "rejected", "report.csv"
COLUMNS = (
    "result", "clip", "reason", "source", "start_s", "end_s",
    "background_db", "steady_tones", "voiced", "detail",
)  # fmt: skip


class DatasetError(ValueError):
    """The folders or the options cannot be used; the message is for the user."""


@dataclass(frozen=True)
class DatasetParams:
    min_s: float = 3.0
    max_s: float = 10.0
    silence_db: float = 30.0  # this much below the loud parts of the file is silence
    pause_s: float = 0.4  # longer silences are removed
    pad_s: float = 0.15  # silence kept at each side of a phrase
    max_background_db: float = -22.0  # quietest moments vs loud parts: higher = noise or music
    max_steady: float = 0.28  # share of time with a tone that does not move: music
    min_voiced: float = 0.25  # share of loud frames that have a voice pitch

    def __post_init__(self) -> None:
        if not 0 < 2 * self.min_s <= self.max_s:  # written so that nan is refused too
            raise DatasetError("the longest clip must be at least twice the shortest one")
        if not (self.silence_db > 0 and self.pause_s >= 0 and self.pad_s >= 0):
            raise DatasetError("silence, pause and padding cannot be negative")


@dataclass(frozen=True)
class Measures:
    background_db: float
    steady_tones: float
    voiced: float


@dataclass(frozen=True)
class Piece:
    """Part of an input file."""

    source: str
    start: int  # samples at 48 kHz
    end: int
    measures: Measures

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / SAMPLERATE


@dataclass
class Summary:
    files: int = 0  # audio files read
    ignored: int = 0  # files that are not audio
    input_s: float = 0.0
    kept_clips: int = 0
    kept_s: float = 0.0
    rejected: Counter = field(default_factory=Counter)  # reason -> pieces
    rejected_s: Counter = field(default_factory=Counter)  # reason -> seconds
    problems: list[tuple[str, str]] = field(default_factory=list)  # (file, why)


# -- levels and cuts ---------------------------------------------------------------------


def frame_levels(x: np.ndarray) -> np.ndarray:
    """Level in dBFS of 30 ms around every 10 ms of `x` (1-D)."""
    power = np.concatenate([[0.0], np.cumsum(np.square(x, dtype=np.float64))])
    centers = np.arange(0, len(x), HOP) + HOP // 2
    low = np.clip(centers - FRAME // 2, 0, len(x))
    high = np.clip(centers + FRAME // 2, 0, len(x))
    mean = (power[high] - power[low]) / np.maximum(high - low, 1)
    return 10 * np.log10(np.maximum(mean, 1e-12))


def find_phrases(x: np.ndarray, p: DatasetParams) -> list[tuple[int, int]]:
    """(start, end) of what is not silence, with padding, long phrases already cut."""
    if len(x) == 0:
        return []
    levels = frame_levels(x)
    loud = np.percentile(levels, 95)
    if loud < SILENT_DBFS:
        return []
    active = np.flatnonzero(levels > loud - p.silence_db)
    gaps = np.flatnonzero(np.diff(active) * HOP > p.pause_s * SAMPLERATE)
    starts = active[np.concatenate([[0], gaps + 1])] * HOP
    ends = (active[np.concatenate([gaps, [len(active) - 1]])] + 1) * HOP
    pad = round(p.pad_s * SAMPLERATE)
    phrases = []
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        # Two phrases share the pause between them: no audio is used twice.
        before = (ends[i - 1] + start) // 2 if i > 0 else 0
        after = (end + starts[i + 1]) // 2 if i + 1 < len(starts) else len(x)
        phrases.append((max(before, start - pad), min(after, end + pad)))
    # A piece this long can still be joined to one that is too short to be a clip.
    longest = round((p.max_s - p.min_s) * SAMPLERATE)
    return [cut for start, end in phrases for cut in _cut(levels, int(start), int(end), longest)]


def _cut(levels: np.ndarray, start: int, end: int, longest: int) -> list[tuple[int, int]]:
    """Cut at the quietest moment of the second half of each `longest` samples."""
    cuts = []
    while end - start > longest:
        first, last = (start + longest // 2) // HOP + 1, (start + longest) // HOP
        at = (first + int(np.argmin(levels[first:last]))) * HOP
        cuts.append((start, at))
        start = at
    return [*cuts, (start, end)]


# -- what is in a piece --------------------------------------------------------------------


def measure(x: np.ndarray) -> Measures:
    """Clues of music, noise and voice in a piece (1-D, 48 kHz). See ADR 0007 for the limits."""
    levels = frame_levels(x)
    low, high = np.percentile(levels, [5, 95])
    y = signal.resample_poly(np.asarray(x, dtype=np.float64), 1, SAMPLERATE // ANALYSIS_RATE)
    return Measures(float(low - high), _steady_tones(y), _voiced(y))


def _steady_tones(y: np.ndarray, frames: int = 8) -> float:
    """Share of time with a spectral peak that stays put for ~250 ms: notes do, voices move."""
    size, hop = 2048, 512
    if len(y) < size:
        y = np.pad(y, (0, size - len(y)))
    _, _, z = signal.stft(y, ANALYSIS_RATE, nperseg=size, noverlap=size - hop)
    power = np.abs(z[8:500]) ** 2  # 60 Hz - 3.9 kHz
    floor = signal.medfilt2d(power, (31, 1))
    peak = (power > np.roll(power, 1, 0)) & (power > np.roll(power, -1, 0)) & (power > 8 * floor)
    peak &= power > power.max() * 1e-7  # rounding noise in digital silence is not a tone
    run = np.zeros(power.shape[0], dtype=int)
    steady = np.zeros(power.shape[1], dtype=bool)
    for i in range(power.shape[1]):
        run = np.where(peak[:, i], run + 1, 0)
        if (run >= frames).any():
            steady[i - frames + 1 : i + 1] = True
    return float(steady.mean())


def _voiced(y: np.ndarray, threshold: float = 0.6) -> float:
    """Share of the loud frames that repeat themselves at a voice pitch (70-500 Hz)."""
    size, hop, n_fft = 640, 160, 2048
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (0, size)), size)[::hop]
    levels = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    frames = frames[levels > np.percentile(levels, 95) - 20]
    window = np.hanning(size)
    shortest, longest = ANALYSIS_RATE // 500, ANALYSIS_RATE // 70

    def autocorrelation(v: np.ndarray) -> np.ndarray:
        r = np.fft.irfft(np.abs(np.fft.rfft(v, n_fft)) ** 2)[..., : longest + 1]
        return r / (r[..., :1] + 1e-12)

    r = autocorrelation((frames - frames.mean(axis=1, keepdims=True)) * window)
    r = r / autocorrelation(window)
    return float(np.mean(r[:, shortest:].max(axis=1) > threshold))


def judge(m: Measures, p: DatasetParams) -> str | None:
    """Why a piece is rejected, or None."""
    if m.steady_tones > p.max_steady:
        return "music"
    if m.voiced < p.min_voiced:
        return "no voice"
    if m.background_db > p.max_background_db:
        return "background"
    return None


# -- writing -----------------------------------------------------------------------------


def _fade(x: np.ndarray) -> np.ndarray:
    n = min(round(FADE_S * SAMPLERATE), len(x) // 2)
    x = x.copy()
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    x[:n] *= ramp
    x[len(x) - n :] *= ramp[::-1]
    return x


class _Writer:
    """Joins the good pieces into clips and writes clips, rejected pieces and report."""

    def __init__(self, out: Path, params: DatasetParams, summary: Summary) -> None:
        self.out = out
        self.p = params
        self.summary = summary
        self.rows: list[dict] = []
        self._numbers: Counter = Counter()
        self._waiting: list[tuple[Piece, np.ndarray]] = []  # not enough for a clip yet
        self._last: list[tuple[Piece, np.ndarray]] = []  # a clip that may still get a leftover

    def add(self, piece: Piece, audio: np.ndarray) -> None:
        self._waiting.append((piece, audio))
        if self._seconds(self._waiting) >= self.p.min_s:
            self._write_last()
            self._last, self._waiting = self._waiting, []

    def end_group(self) -> None:
        """No later piece may be joined to the ones so far."""
        if self._waiting and self._last:
            if self._seconds(self._last + self._waiting) <= self.p.max_s:
                self._last += self._waiting
                self._waiting = []
        self._write_last()
        for piece, audio in self._waiting:
            self.reject(piece, audio, "too short")
        self._waiting = []

    def reject(self, piece: Piece, audio: np.ndarray, reason: str) -> None:
        name = self._save(REJECTED, reason.replace(" ", "_"), audio)
        self.summary.rejected[reason] += 1
        self.summary.rejected_s[reason] += piece.seconds
        self._list("rejected", name, piece, reason)

    def problem(self, source: str, why: str) -> None:
        self.summary.problems.append((source, why))
        self.rows.append({"result": "not used", "source": source, "detail": why})

    @staticmethod
    def _seconds(pieces: list[tuple[Piece, np.ndarray]]) -> float:
        return sum(piece.seconds for piece, _ in pieces)

    def _write_last(self) -> None:
        if not self._last:
            return
        name = self._save(CLIPS, "clip", np.concatenate([_fade(audio) for _, audio in self._last]))
        self.summary.kept_clips += 1
        self.summary.kept_s += self._seconds(self._last)
        for piece, _ in self._last:
            self._list("kept", name, piece)
        self._last = []

    def _save(self, folder: str, prefix: str, audio: np.ndarray) -> str:
        self._numbers[prefix] += 1
        name = f"{folder}/{prefix}_{self._numbers[prefix]:04d}.wav"
        write_wav(self.out / name, audio)
        return name

    def _list(self, result: str, name: str, piece: Piece, reason: str = "") -> None:
        m = piece.measures
        self.rows.append(
            {
                "result": result,
                "clip": name,
                "reason": reason,
                "source": piece.source,
                "start_s": f"{piece.start / SAMPLERATE:.2f}",
                "end_s": f"{piece.end / SAMPLERATE:.2f}",
                "background_db": f"{m.background_db:.1f}",
                "steady_tones": f"{m.steady_tones:.2f}",
                "voiced": f"{m.voiced:.2f}",
            }
        )

    def write_report(self) -> None:
        # utf-8-sig: Excel needs the mark to show accents.
        with (self.out / REPORT).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)


def _prepare_output(in_dir: Path, out_dir: Path, overwrite: bool) -> None:
    if not in_dir.is_dir():
        raise DatasetError(f"the input must be an existing folder: {in_dir}")
    src, out = in_dir.resolve(), out_dir.resolve()
    if src == out or src in out.parents or out in src.parents:
        raise DatasetError("the input and output folders cannot be one inside the other")
    if out_dir.exists() and not out_dir.is_dir():
        raise DatasetError(f"the output is a file, not a folder: {out_dir}")
    if out_dir.is_dir() and any(out_dir.iterdir()):
        if not overwrite:
            raise DatasetError(f"{out_dir} is not empty: choose another folder or --overwrite")
        if not (out_dir / REPORT).is_file():
            raise DatasetError(f"{out_dir} was not made by this command: choose another folder")
        for path in _own_files(out_dir):
            path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)


def _own_files(out_dir: Path) -> Iterator[Path]:
    """What an earlier run wrote. Anything else belongs to the user, including the
    rejected pieces copied to `clips/`."""
    for folder, name in ((CLIPS, r"clip_\d{4,}\.wav"), (REJECTED, r"[a-z_]+_\d{4,}\.wav")):
        if (out_dir / folder).is_dir():
            files = list((out_dir / folder).iterdir())
            yield from (path for path in files if re.fullmatch(name, path.name))


def _read(path: Path) -> np.ndarray:
    """1-D audio at 48 kHz, or DatasetError with the reason."""
    try:
        x = read_wav(path)[:, 0]
    except (sf.SoundFileError, OSError) as exc:
        raise DatasetError(f"cannot be read ({exc})") from exc
    if len(x) == 0:
        raise DatasetError("is empty")
    if not np.isfinite(x).all():
        raise DatasetError("has invalid samples")
    return x


def build_dataset(
    in_dir: Path,
    out_dir: Path,
    params: DatasetParams | None = None,
    join_files: bool = True,
    overwrite: bool = False,
    notify: Callable[[str], None] = lambda message: None,
) -> Summary:
    """Write `clips/`, `rejected/` and `report.csv` in `out_dir`. `in_dir` is only read.

    `join_files`: short lines of the same folder may share a clip, in order of file name.
    """
    p = params or DatasetParams()
    _prepare_output(in_dir, out_dir, overwrite)
    summary = Summary()
    writer = _Writer(out_dir, p, summary)
    writer.write_report()  # marks the folder as ours even if this run is interrupted

    paths = sorted((q for q in in_dir.rglob("*") if q.is_file()), key=lambda q: q.parts)
    folder = None
    for path in paths:
        source, kind = path.relative_to(in_dir).as_posix(), path.suffix.lower()
        if kind in CONVERT_FIRST:
            writer.problem(source, f"{kind} files are not supported: convert it to wav first")
            continue
        if kind not in READABLE:
            summary.ignored += 1
            continue
        if not join_files or path.parent != folder:
            writer.end_group()
            folder = path.parent
        notify(source)
        try:
            x = _read(path)
        except DatasetError as exc:
            writer.problem(source, str(exc))
            continue
        summary.files += 1
        summary.input_s += len(x) / SAMPLERATE
        phrases = find_phrases(x, p)
        if not phrases:
            writer.problem(source, "is silent")
        for start, end in phrases:
            audio = x[start:end]
            piece = Piece(source, start, end, measure(audio))
            reason = judge(piece.measures, p)
            if reason is None:
                writer.add(piece, audio)
            else:
                writer.reject(piece, audio, reason)
    writer.end_group()
    writer.write_report()
    return summary
