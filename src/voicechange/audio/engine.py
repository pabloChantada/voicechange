# HAND-WRITTEN: Chantada

from __future__ import annotations

import numpy as np
import sounddevice as sd


class AudioEngine:
    def __init__(
        self, input_device: int, output_device: int, blocksize: int = 512, samplerate: int = 48000
    ):
        self.stream: sd.Stream | None = None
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
        # This is the callback function that will be called by the audio stream periodically
        outdata[:] = indata  # For now, just pass the input directly to output

        if not status:
            return

        if status.input_overflow:
            self.input_overflows += 1
        if status.output_underflow:
            self.output_underflows += 1
