"""Read the training clips and cut them as Applio does (rvc/train/preprocess/preprocess.py)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from voicechange.audio.io import read_wav
from voicechange.dataset import READABLE
from voicechange.effects.base import SAMPLERATE
from voicechange.rvc.training.config import TrainingError

SLICE_S, OVERLAP_S = 3.0, 0.3
MIN_CLIP_S = 0.5
MIN_TOTAL_S = 10.0
GOOD_TOTAL_S = 300.0
REFERENCE_S = 10.0
SILENCE_PEAK = 1e-3  # -60 dBFS
MAX_AMPLITUDE, ALPHA = 0.9, 0.75


@dataclass(frozen=True)
class Clips:
    slices: list[np.ndarray]  # 1-D float32 at 48 kHz, up to 3.3 s each
    reference: np.ndarray  # up to 10 s of one clip, to hear the progress
    files: int
    seconds: float


def normalize(audio: np.ndarray) -> np.ndarray:
    """Applio's "post" normalization: most of the way to a peak of 0.9."""
    return (audio / np.abs(audio).max() * (MAX_AMPLITUDE * ALPHA)) + (1 - ALPHA) * audio


def cut(audio: np.ndarray) -> list[np.ndarray]:
    """Pieces of 3 s that overlap 0.3 s; the last one takes what is left, up to 3.3 s."""
    step, longest = int(SAMPLERATE * (SLICE_S - OVERLAP_S)), (SLICE_S + OVERLAP_S) * SAMPLERATE
    pieces, start = [], 0
    while len(audio) - start > longest:
        pieces.append(audio[start : start + int(SLICE_S * SAMPLERATE)])
        start += step
    return [*pieces, audio[start:]]


def _problem(audio: np.ndarray) -> str | None:
    if len(audio) == 0:
        return "is empty"
    if not np.isfinite(audio).all():
        return "has invalid samples"
    if len(audio) < MIN_CLIP_S * SAMPLERATE:
        return f"is shorter than {MIN_CLIP_S:g} s"
    if np.abs(audio).max() < SILENCE_PEAK:
        return "is silent"
    if np.abs(audio).max() > 2.5:
        return "is far too loud (peak over 2.5)"
    return None


def load_clips(clips_dir: Path, notify: Callable[[str], None]) -> Clips:
    """Only the files directly in `clips_dir`. Skips, with a warning, what cannot be used."""
    if not clips_dir.is_dir():
        raise TrainingError(f"folder not found: {clips_dir}")
    paths = sorted(p for p in clips_dir.iterdir() if p.is_file() and p.suffix.lower() in READABLE)
    if not paths:
        inner = clips_dir / "clips"
        hint = f". Did you mean {inner}?" if inner.is_dir() else ""
        raise TrainingError(f"no audio files in {clips_dir}{hint}")

    slices, reference, files, samples = [], np.zeros(0, np.float32), 0, 0
    for path in paths:
        try:
            audio = read_wav(path)[:, 0]
            problem = _problem(audio)
        except (sf.LibsndfileError, OSError, ValueError) as exc:
            problem = f"cannot be read ({exc})"
        if problem:
            notify(f"Skipped {path.name}: it {problem}.")
            continue
        files += 1
        samples += len(audio)
        for piece in cut(audio):
            if np.abs(piece).max() < SILENCE_PEAK:  # nothing to learn, and it would be amplified
                notify(f"Skipped a silent part of {path.name}.")
                continue
            slices.append(normalize(piece).astype(np.float32))
        sound = audio[np.argmax(np.abs(audio) >= SILENCE_PEAK) :]  # from the first sound on
        if len(reference) < REFERENCE_S * SAMPLERATE and len(sound) > len(reference):
            reference = sound[: int(REFERENCE_S * SAMPLERATE)]

    seconds = samples / SAMPLERATE
    if not files:
        raise TrainingError(f"none of the {len(paths)} files in {clips_dir} can be used")
    if seconds < MIN_TOTAL_S:
        raise TrainingError(
            f"only {seconds:.1f} s of usable audio in {clips_dir}: at least {MIN_TOTAL_S:.0f} s "
            "are needed, and 10 minutes or more for a good voice"
        )
    if seconds < GOOD_TOTAL_S:
        notify(
            f"Warning: only {seconds / 60:.1f} minutes of audio. The voice will probably be poor: "
            "10 minutes or more are advised."
        )
    return Clips(slices, normalize(reference).astype(np.float32), files, seconds)
