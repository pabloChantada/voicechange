"""Synthetic music, noise and game-like effects to mix with the voice fixture.

Two families of each. The limits of `voicechange dataset` were set with `TUNE` and the clean
voice, and then not touched; the detection rates are measured on `CHECK`. (Only the pitch
values of `CHECK` were seen before setting the limits.)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

from voicechange.audio.io import read_wav

SR = 48_000
FIXTURE = Path(__file__).parent / "fixtures" / "voice.wav"


def voice() -> np.ndarray:
    return read_wav(FIXTURE)[:, 0]


def _bandpass(x: np.ndarray, low: float, high: float) -> np.ndarray:
    return signal.sosfilt(signal.butter(2, (low, high), "band", fs=SR, output="sos"), x)


# -- music: chords that last, chords that fade, chords with drums, melody, bass line ------


def _notes(n: int, seed: int, chord, partials: int, beat_s, fade: float, attack_s: float):
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    beat = int(SR * rng.uniform(*beat_s))
    for start in range(0, n, beat):
        t = np.arange(min(beat, n - start)) / SR
        root = 110 * 2 ** (rng.integers(0, 12) / 12)
        envelope = np.minimum(1, t / attack_s) * np.exp(-fade * t)
        for ratio in chord:
            for k in range(1, partials + 1):
                phase = rng.uniform(0, 2 * np.pi)
                out[start : start + len(t)] += (
                    envelope * np.sin(2 * np.pi * root * ratio * k * t + phase) / k
                )
    return out


def _drums(n: int, seed: int, beat_s: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros(n)
    hit = rng.standard_normal(SR // 5) * np.exp(-np.arange(SR // 5) / (0.03 * SR))
    for start in range(0, n, int(beat_s * SR)):
        m = min(len(hit), n - start)
        out[start : start + m] += hit[:m]
    return out


def pad(n, seed):
    return _notes(n, seed, (1, 1.26, 1.5, 2), 5, (0.8, 1.5), 0.0, 0.05)


def plucked(n, seed):
    return _notes(n, seed, (1, 1.5, 2), 6, (0.3, 0.6), 2.0, 0.005)


def song(n, seed):
    return plucked(n, seed) + 3 * _drums(n, seed, 0.45)


def melody(n, seed):
    """One instrument, one note at a time, with vibrato: the most voice-like music here."""
    rng = np.random.default_rng(seed)
    beat = int(0.35 * SR)
    notes = 330 * 2 ** (rng.choice([0, 2, 4, 5, 7, 9, 11, 12], n // beat + 1) / 12)
    f = np.repeat(notes, beat)[:n]
    f = f * (1 + 0.005 * np.sin(2 * np.pi * 5.5 * np.arange(n) / SR))
    phase = 2 * np.pi * np.cumsum(f) / SR
    return sum(np.sin(k * phase) / k**1.5 for k in range(1, 7))


def bass_and_drums(n, seed):
    return _notes(n, seed, (0.5,), 8, (0.2, 0.4), 4.0, 0.005) + 2 * _drums(n, seed, 0.3)


# -- steady noise --------------------------------------------------------------------------


def white(n, seed):
    return np.random.default_rng(seed).standard_normal(n)


def hum(n, seed):
    return _bandpass(white(n, seed), 60, 400)


def crowd(n, seed):
    """Wind or crowd: mid-band noise that swells slowly."""
    t = np.arange(n) / SR
    return _bandpass(white(n, seed), 200, 2500) * (1 + 0.6 * np.sin(2 * np.pi * 0.7 * t + seed))


# -- single effects, without a voice --------------------------------------------------------


def explosion(n, seed):
    return _bandpass(white(n, seed), 30, 500) * np.exp(-np.arange(n) / (0.4 * SR))


def whoosh(n, seed):
    return _bandpass(white(n, seed), 500, 6000) * np.sin(np.linspace(0, np.pi, n)) ** 2


def sword(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    ring = sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(1500, 7000, 6))
    return ring * np.exp(-t * 4) + 4 * white(n, seed) * np.exp(-t * 60)


def laser(n, seed):
    t = np.arange(n) / SR
    low = 200 + 40 * (seed % 5)
    return signal.chirp(t, 3000, n / SR, low, "logarithmic") * np.exp(-t * 2)


def steps(n, seed):
    return _drums(n, seed, 0.5)


TUNE = {"music": (pad, song), "noise": (white,), "effect": (explosion, whoosh)}
CHECK = {
    "music": (plucked, melody, bass_and_drums),
    "noise": (hum, crowd),
    "effect": (sword, laser, steps),
}


def mix(speech: np.ndarray, background: np.ndarray, snr_db: float) -> np.ndarray:
    """`background` under `speech`, `snr_db` below the level of its loud parts."""
    frames = speech[: len(speech) // 1440 * 1440].reshape(-1, 1440)
    loud = np.percentile(np.sqrt(np.mean(frames**2, axis=1)), 75)
    level = np.sqrt(np.mean(background**2))
    out = speech + background * loud / level * 10 ** (-snr_db / 20)
    return (out / max(1.0, 1.01 * np.abs(out).max())).astype(np.float32)
