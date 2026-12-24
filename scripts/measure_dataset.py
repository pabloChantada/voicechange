"""Measure how well `voicechange dataset` detects music, noise and effects (ADR 0007).

    uv run python scripts/measure_dataset.py

The voice is `tests/fixtures/voice.wav` as it is and shifted 3 semitones down and up. The
sounds are synthetic: real music and game effects can give very different numbers.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from dataset_signals import CHECK, SR, TUNE, mix, voice  # noqa: E402

from voicechange.audio.io import process_audio  # noqa: E402
from voicechange.dataset import DatasetParams, find_phrases, judge, measure  # noqa: E402
from voicechange.effects import create_effect  # noqa: E402

P = DatasetParams()
SEEDS = range(100, 110)
SNRS = (0, 5, 10, 15, 20, 25)


def shifted(semitones: float) -> np.ndarray:
    if semitones == 0:
        return voice()
    effect = create_effect("pitch", {"semitones": semitones})
    return process_audio(effect, voice().reshape(-1, 1))[:, 0]


def reasons(x: np.ndarray) -> list[str | None]:
    return [judge(measure(x[a:b]), P) for a, b in find_phrases(x, P)]


def rate(files: list[np.ndarray]) -> str:
    """Share of files with every piece rejected, and the reasons."""
    found = [reasons(x) for x in files]
    caught = sum(None not in r for r in found)
    why = Counter(reason for r in found for reason in r if reason)
    return f"{100 * caught / len(files):4.0f} %  (n={len(files)}) {dict(why)}"


def clean_phrases() -> list[np.ndarray]:
    """Windows of the voice between silences, as separate lines of dialogue."""
    gap = np.zeros(SR // 2, dtype=np.float32)
    lines = []
    for semitones in (-5, -4, -3, -2, 0, 2, 3, 4, 5):
        x = shifted(semitones)
        for seconds in (0.8, 1.5, 2.5, 4.0):
            for start in np.arange(0.3, 4.3 - seconds, 0.3):
                part = x[int(start * SR) : int((start + seconds) * SR)]
                lines.append(np.concatenate([gap, part, gap]))
    return lines


def main() -> None:
    voices = [shifted(s) for s in (-3, 0, 3)]
    print("Clean voice wrongly rejected:", rate(clean_phrases()))
    for title, family in (("TUNE (limits set with these)", TUNE), ("CHECK (new)", CHECK)):
        print(f"\n== {title}")
        for kind in ("music", "noise"):
            for make in family[kind]:
                for snr in SNRS:
                    files = [mix(v, make(len(v), s), snr) for v in voices for s in SEEDS]
                    print(f"{kind:7} {make.__name__:15} voice {snr:2} dB louder: {rate(files)}")
        for make in family["effect"]:
            alone = [np.pad(0.1 * make(int(0.8 * SR), s), SR // 2) for s in SEEDS]
            print(f"effect  {make.__name__:15} alone:              {rate(alone)}")
            over = []
            for v in voices:
                for s in SEEDS:
                    sound = np.zeros(len(v))
                    at = int(np.random.default_rng(s).uniform(0.7, 3.0) * SR)
                    hit = make(int(0.8 * SR), s)
                    sound[at : at + len(hit)] = hit * np.abs(v).max() / np.abs(hit).max()
                    over.append((v + sound).astype(np.float32))
            print(f"effect  {make.__name__:15} over the voice:     {rate(over)}")


if __name__ == "__main__":
    main()
