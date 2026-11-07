"""Pitch shift with Rubber Band in real-time mode (via pylibrb). See ADR 0003.

Rubber Band takes audio in and hands processed audio back in irregular
chunks, so its output goes through a FIFO that starts with some zeros. The
total delay (Rubber Band's own start delay + those zeros) is fixed per
instance and declared in `latency_samples`, which keeps the output identical
whatever the block size. It depends on the shift (~37 ms at 0 semitones,
~80 ms at +12), so it is measured in `__init__` by running a twin stretcher
on silence with the largest chunk sizes, which need the most buffering.
"""

from __future__ import annotations

import numpy as np
from pylibrb import Option, RubberBandStretcher

from voicechange.effects.base import SAMPLERATE, Effect, register

MAX_SEMITONES = 12
MAX_CHUNK = 1024  # larger blocks are fed to Rubber Band in pieces of this size
SAFETY_MARGIN = 512  # extra samples on top of the measured latency (~11 ms)
PROBE_SECONDS = 1.0


def _make_stretcher(scale: float, preserve_formants: bool) -> RubberBandStretcher:
    options = Option.PROCESS_REALTIME | Option.ENGINE_FASTER | Option.WINDOW_SHORT
    if preserve_formants:
        options |= Option.FORMANT_PRESERVED
    stretcher = RubberBandStretcher(
        sample_rate=SAMPLERATE, channels=1, options=options, initial_pitch_scale=scale
    )
    stretcher.set_max_process_size(MAX_CHUNK)
    pad = stretcher.get_preferred_start_pad()
    stretcher.process(np.zeros((1, pad), dtype=np.float32))
    return stretcher


def _measure_latency(scale: float, preserve_formants: bool) -> int:
    """Smallest FIFO head start (in samples, incl. start delay) that never runs dry."""
    worst = 0
    for chunk in (MAX_CHUNK, MAX_CHUNK // 2):
        stretcher = _make_stretcher(scale, preserve_formants)
        silence = np.zeros((1, chunk), dtype=np.float32)
        owed = 0  # samples requested by the caller minus samples Rubber Band has produced
        for _ in range(int(PROBE_SECONDS * SAMPLERATE) // chunk):
            stretcher.process(silence)
            owed += chunk
            if stretcher.available() > 0:
                owed -= stretcher.retrieve_available().shape[1]
            worst = max(worst, owed)
        start_delay = stretcher.get_start_delay()
    return worst + start_delay + SAFETY_MARGIN


@register("pitch")
class Pitch(Effect):
    def __init__(self, semitones: float, preserve_formants: bool = False) -> None:
        if not -MAX_SEMITONES <= semitones <= MAX_SEMITONES:
            raise ValueError(
                f"semitones must be between -{MAX_SEMITONES} and {MAX_SEMITONES}, got {semitones}"
            )
        self.semitones = semitones
        self.preserve_formants = preserve_formants
        scale = 2 ** (semitones / 12)
        self.latency_samples = _measure_latency(scale, preserve_formants)
        self.stretcher = _make_stretcher(scale, preserve_formants)
        self.fifo = np.zeros(4 * (self.latency_samples + MAX_CHUNK), dtype=np.float32)
        self.underruns = 0  # samples we had to output as silence; should stay 0
        self._prime()

    def _prime(self) -> None:
        """FIFO head start: latency minus the delay Rubber Band already adds itself."""
        prefill = self.latency_samples - self.stretcher.get_start_delay()
        self.fifo[:prefill] = 0
        self.read = 0
        self.write = prefill

    def _push(self, samples: np.ndarray) -> None:
        n = len(samples)
        if self.write + n > len(self.fifo):  # compact: move unread samples to the front
            unread = self.write - self.read
            self.fifo[:unread] = self.fifo[self.read : self.write]
            self.read, self.write = 0, unread
        self.fifo[self.write : self.write + n] = samples
        self.write += n

    def _pop(self, out: np.ndarray) -> None:
        n = min(len(out), self.write - self.read)
        out[:n] = self.fifo[self.read : self.read + n]
        out[n:] = 0
        self.underruns += len(out) - n
        self.read += n

    def process(self, block: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(block[:, 0], dtype=np.float32)
        out = np.empty_like(block)
        for start in range(0, len(x), MAX_CHUNK):
            chunk = x[start : start + MAX_CHUNK]
            self.stretcher.process(chunk.reshape(1, -1))
            if self.stretcher.available() > 0:
                self._push(self.stretcher.retrieve_available()[0])
            self._pop(out[start : start + len(chunk), 0])
        return out

    def reset(self) -> None:
        self.stretcher.reset()
        pad = self.stretcher.get_preferred_start_pad()
        self.stretcher.process(np.zeros((1, pad), dtype=np.float32))
        self.underruns = 0
        self._prime()
