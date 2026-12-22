"""Read/write wav files and process audio offline, block by block like in real time.

This is a format edge: files of any rate and channel count become the internal
format (mono float32, 48 kHz, shape (n, 1)) here and nowhere else.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import ceil, gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from voicechange.effects.base import SAMPLERATE, Effect


def to_internal(audio: np.ndarray, samplerate: int) -> np.ndarray:
    """Downmix to mono and resample to 48 kHz. Returns float32 (n, 1)."""
    audio = np.asarray(audio, dtype=np.float64)
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if samplerate != SAMPLERATE:
        g = gcd(SAMPLERATE, samplerate)
        mono = signal.resample_poly(mono, SAMPLERATE // g, samplerate // g)
    return mono.astype(np.float32).reshape(-1, 1)


def read_wav(path: str | Path) -> np.ndarray:
    audio, samplerate = sf.read(str(path), dtype="float32", always_2d=True)
    return to_internal(audio, samplerate)


def read_blocks(path: str | Path, seconds: float = 10.0) -> Iterator[np.ndarray]:
    """The same samples as `read_wav`, in 1-D blocks: a long file is never whole in memory."""
    with sf.SoundFile(str(path)) as f:
        g = gcd(SAMPLERATE, f.samplerate)
        up, down = SAMPLERATE // g, f.samplerate // g
        # Input samples that `resample_poly` looks at on each side (its filter has
        # 10 * max(up, down) taps per side). Every cut is a multiple of `down`, so that it
        # falls on an output sample.
        context = down * ceil(10 * max(up, down) / up / down) if up != down else 0
        size = max(1, round(seconds * f.samplerate))
        buffer, done = np.zeros(0), 0  # `done`: samples of the buffer already converted
        while len(new := f.read(size, dtype="float32", always_2d=True)):
            buffer = np.concatenate([buffer, new.mean(axis=1, dtype=np.float64)])
            ready = (len(buffer) - context) // down * down
            if ready > done:
                out = to_internal(buffer[: ready + context], f.samplerate)[:, 0]
                yield out[done * up // down : ready * up // down]
                keep = max(0, ready - context)
                buffer, done = buffer[keep:], ready - keep
        if len(buffer) > done:
            yield to_internal(buffer, f.samplerate)[done * up // down :, 0]


def write_wav(path: str | Path, audio: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SAMPLERATE, subtype="PCM_16")


def process_audio(effect: Effect, audio: np.ndarray, blocksize: int = 512) -> np.ndarray:
    """Run `effect` over `audio` in blocks of `blocksize` samples (the last one may be shorter).

    If the effect declares `latency_samples`, the input is padded with that many zeros
    and the head of the output is dropped, so the result is aligned with the input
    and has the same length.
    """
    if blocksize < 1:
        raise ValueError("blocksize must be >= 1")
    latency = effect.latency_samples
    padded = np.concatenate([audio, np.zeros((latency, 1), dtype=np.float32)]) if latency else audio
    out = np.empty_like(padded)
    for start in range(0, len(padded), blocksize):
        block = padded[start : start + blocksize]
        out[start : start + len(block)] = effect.process(block)
    return out[latency:]


def process_file(
    in_path: str | Path, out_path: str | Path, effect: Effect, blocksize: int = 512
) -> np.ndarray:
    """Read `in_path`, process it with `effect` and write `out_path`. Returns the output."""
    audio = read_wav(in_path)
    effect.reset()
    out = process_audio(effect, audio, blocksize)
    write_wav(out_path, out)
    return out
