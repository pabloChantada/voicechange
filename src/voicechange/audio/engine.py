"""Full-duplex audio stream: microphone -> effect -> output, driven by a callback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import sounddevice as sd

if TYPE_CHECKING:
    from voicechange.effects import Effect


PEAK_DECAY = 0.9  # per block: a slow reader still sees peaks between two of its reads
FADE = 384  # samples (8 ms) to change between the effect and the real voice without a click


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
        self.bypass = False  # True: the effect keeps running, but the input comes out as it is
        self.peak = 0.0  # input level for a meter; only the callback writes it
        # Weight of the effect in the output at each step of a fade: 0 = only the real voice.
        t = np.linspace(0, np.pi / 2, FADE + 1, dtype=np.float32)
        self._weights = (np.sin(t) ** 2).reshape(-1, 1)
        self._step: int | None = None  # where the fade is (0 to FADE); None = no block yet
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
        try:
            self.stream.start()
        except BaseException:
            stream, self.stream = self.stream, None
            stream.close()  # nobody calls __exit__ when __enter__ fails
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # stop() lets pending buffers play out; close() releases the devices
        if self.stream is not None:
            stream, self.stream = self.stream, None
            try:
                stream.stop()
            finally:
                stream.close()

    def set_effect(self, effect: Effect | None) -> None:
        """Switch effect without stopping the stream.

        Build and `reset()` the effect beforehand: here we only swap a reference,
        which is atomic in Python, so the callback never waits for a lock. The
        callback uses either the old or the new effect for a whole block.
        """
        self.effect = effect

    @property
    def active(self) -> bool:
        """False if the stream is closed or stopped by itself (e.g. device unplugged)."""
        return self.stream is not None and self.stream.active

    @property
    def latency(self) -> tuple[float, float]:
        # (input, output) latency in seconds, as reported by the open stream
        if self.stream is None:
            raise RuntimeError("latency is only available while the stream is open")
        input_latency, output_latency = self.stream.latency
        return (input_latency, output_latency)

    def _mix(self, dry: np.ndarray, wet: np.ndarray, outdata: np.ndarray, target: int) -> None:
        """Write the effect (`wet`) or the real voice (`dry`), fading for FADE samples if it
        has just changed. Turning the effect on, the real voice is heard, fading out, for
        those 8 ms and no longer. The first block never fades.
        """
        step = target if self._step is None else self._step
        outdata[:] = wet if target else dry
        n = min(len(dry), abs(target - step))
        if n:
            if target:
                weights = self._weights[step + 1 : step + n + 1]
                self._step = step + n
            else:
                weights = self._weights[step - n : step][::-1]
                self._step = step - n
            # In place, without temporary arrays: dry + (wet - dry) * weight.
            part = outdata[:n]
            np.subtract(wet[:n], dry[:n], out=part)
            part *= weights
            part += dry[:n]
        else:
            self._step = step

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
            self._mix(indata, effect.process(indata), outdata, 0 if self.bypass else FADE)
        peak = max(float(indata.max()), -float(indata.min()))
        self.peak = max(peak, self.peak * PEAK_DECAY)

        if not status:
            return

        if status.input_overflow:
            self.input_overflows += 1
        if status.output_underflow:
            self.output_underflows += 1
