"""Full-duplex audio stream: microphone -> effect -> output, driven by a callback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import sounddevice as sd

if TYPE_CHECKING:
    from voicechange.effects import Effect


class AudioEngine:
    def __init__(
        self,
        input_device: int,
        output_device: int,
        blocksize: int = 512,
        samplerate: int = 48000,
        effect: Effect | None = None,
    ):
        self.stream: sd.Stream | None = None
        self.effect = effect  # None = passthrough
        self.input_device = input_device
        self.output_device = output_device
        self.blocksize = blocksize
        self.samplerate = samplerate
        self.input_overflows = 0
        self.output_underflows = 0

    def __enter__(self) -> AudioEngine:
        # Open the duplex stream and start calling _callback
        self.stream = sd.Stream(
            device=(self.input_device, self.output_device),
            channels=1,
            dtype="float32",
            blocksize=self.blocksize,
            samplerate=self.samplerate,
            callback=self._callback,
        )
        self.stream.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # stop() lets pending buffers play out; close() releases the devices
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def set_effect(self, effect: Effect | None) -> None:
        """Switch effect without stopping the stream.

        Build and `reset()` the effect beforehand: here we only swap a reference,
        which is atomic in Python, so the callback never waits for a lock. The
        callback uses either the old or the new effect for a whole block.
        """
        self.effect = effect

    @property
    def latency(self) -> tuple[float, float]:
        # (input, output) latency in seconds, as reported by the open stream
        if self.stream is None:
            raise RuntimeError("latency is only available while the stream is open")
        input_latency, output_latency = self.stream.latency
        return (input_latency, output_latency)

    def _callback(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        time,
        status: sd.CallbackFlags,
    ):
        # Real-time thread: no I/O, locks or heavy allocation here (see CLAUDE.md).
        effect = self.effect  # read once so a switch never splits a block
        if effect is None:
            outdata[:] = indata
        else:
            outdata[:] = effect.process(indata)

        if not status:
            return

        if status.input_overflow:
            self.input_overflows += 1
        if status.output_underflow:
            self.output_underflows += 1
