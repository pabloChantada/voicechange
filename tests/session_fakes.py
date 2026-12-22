"""Stand-ins shared by the session and window tests (no devices, no models)."""

import numpy as np

from voicechange.effects.base import Effect


class FakeEngine:
    """Like AudioEngine, but the test plays the role of the audio callback."""

    fail: Exception | None = None  # raised when the stream opens

    def __init__(self, input_device, output_device, blocksize=512, samplerate=48_000, effect=None):
        self.devices = (input_device, output_device)
        self.effect = effect
        self.bypass = False
        self.peak = 0.0
        self.active = False
        self.latency = (0.010, 0.020)
        self.input_overflows = self.output_underflows = 0
        self.switches = []

    def __enter__(self):
        if self.fail is not None:
            raise self.fail
        self.active = True
        return self

    def __exit__(self, *exc):
        self.active = False

    def set_effect(self, effect):
        self.switches.append(effect)
        self.effect = effect

    def play(self, block):
        out = self.effect.process(block)
        return block if self.bypass else out


class FakeVoice(Effect):
    """An effect that records what the session does with it."""

    def __init__(self, name="fake", latency_samples=0):
        self.voice_name = name
        self.latency_samples = latency_samples
        self.log = []
        self.failed = 0
        self.error = None

    def process(self, block):
        return np.zeros_like(block)

    def reset(self):
        self.log.append("reset")

    def start(self):
        self.log.append("start")

    def close(self):
        self.log.append("close")

    def set_pitch(self, pitch):
        self.log.append(f"pitch {pitch:g}")
