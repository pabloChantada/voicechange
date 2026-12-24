"""What `voicechange run` and the window share: load voices, run them and switch between them."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from voicechange.effects.base import SAMPLERATE, Effect

if TYPE_CHECKING:
    from voicechange.rvc.converter import ConversionParams, VoiceConverter
    from voicechange.rvc.realtime import RVCEffect, StreamParams

Notify = Callable[[str], None]


# Devices are slower than they report: on Chantada's PC the round trip was 124 ms against 55
# reported (ADR 0005). It is not known how much of that is the input, so all of it counts.
TAIL_MARGIN_S = 0.070


class SessionError(RuntimeError):
    """A voice cannot be loaded; the message is for the user."""


def _silent(message: str) -> None:
    pass


# -- RVC models ------------------------------------------------------------------------


# Folders of `voicechange train` in models/: their .pth are not voices to choose.
NOT_VOICES = ("training", "pretrained_v2")


def list_models(directory: Path) -> list[str]:
    """RVC models in `directory`, as paths inside it with `/`."""
    found = (p.relative_to(directory) for p in directory.rglob("*.pth"))
    return sorted(p.as_posix() for p in found if p.parts[0] not in NOT_VOICES)


def find_index(model_path: Path) -> Path | None:
    """The .index next to the .pth: the one with its name, or else the only one.

    Never the one of another model: those that have a .pth with their name do not count.
    """
    same_name = model_path.with_suffix(".index")
    if same_name.is_file():
        return same_name
    found = model_path.parent.glob("*.index")
    candidates = [p for p in found if not p.with_suffix(".pth").exists()]
    return candidates[0] if len(candidates) == 1 else None


def load_converter(
    model: Path, index: Path | None = None, device: str = "auto", notify: Notify = _silent
) -> VoiceConverter:
    """Load an RVC model (+ index, ContentVec, RMVPE). Raises SessionError."""
    from voicechange.rvc.converter import VoiceConverter
    from voicechange.rvc.features import WeightsMissingError
    from voicechange.rvc.model import ModelError, pick_device

    if index is None:
        index = find_index(model)
        if index is not None:
            notify(f"Using index {index}")
    elif not index.is_file():
        raise SessionError(f"index file not found: {index}")
    try:
        dev = pick_device(None if device == "auto" else device)
        if dev.type == "cpu":
            notify("No CUDA GPU in use: converting on CPU (slow).")
        return VoiceConverter.from_files(model, index, device=str(dev))
    except (ModelError, WeightsMissingError) as exc:
        raise SessionError(str(exc)) from exc


def load_rvc(
    model: Path,
    index: Path | None = None,
    device: str = "auto",
    params: ConversionParams | None = None,
    stream: StreamParams | None = None,
    cuda_graphs: bool = True,
    notify: Notify = _silent,
    cancelled: Callable[[], bool] = lambda: False,
) -> RVCEffect:
    """Load and warm up a real-time RVC voice. Slow (seconds): never call it from the callback."""
    from voicechange.rvc.realtime import RVCEffect, StreamingConverter

    converter = load_converter(model, index, device, notify)
    if cancelled():
        raise SessionError("loading cancelled")
    effect = RVCEffect(
        StreamingConverter(converter, params, stream), voice_name=f"rvc {model.stem}"
    )
    notify("Warming up the model...")
    effect.converter.warmup(graphs=cuda_graphs)
    if converter.device.type == "cuda":
        notify(effect.converter.graph_status())
    return effect


# -- running ---------------------------------------------------------------------------


class Session:
    """An audio stream with one active voice. Control it from one thread.

    `enabled` is the exception: any thread may set it (e.g. the global key).
    """

    def __init__(
        self,
        engine_cls: Callable,
        input_device: int,
        output_device: int,
        blocksize: int = 512,
        voice: Effect | None = None,
        enabled: bool = True,
    ) -> None:
        self.engine = engine_cls(
            input_device=input_device,
            output_device=output_device,
            blocksize=blocksize,
            samplerate=SAMPLERATE,
            effect=voice,
        )
        self.blocksize = blocksize
        self.running = False
        self.enabled = enabled
        self.device_latency = (0.0, 0.0)  # (input, output) reported by the stream when it opens

    @property
    def voice(self) -> Effect | None:
        return self.engine.effect

    @property
    def enabled(self) -> bool:
        """False: your real voice comes out, but the voice keeps running, ready to come back."""
        return not self.engine.bypass

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.engine.bypass = not value

    @property
    def latency_s(self) -> float:
        """Reported by the stream + added by the voice. Real devices add more (ADR 0005)."""
        added = self.voice.latency_samples if self.voice is not None else 0
        return sum(self.device_latency) + added / SAMPLERATE

    @property
    def tail_s(self) -> float:
        """How long after a push-to-talk key is released its last word is still coming out.

        What is said at that moment has yet to cross the input (slower than reported:
        `TAIL_MARGIN_S`), the voice and up to two blocks. Too long only means a bit more
        effect; too short lets the real voice out.
        """
        added = self.voice.latency_samples if self.voice is not None else 0
        blocks = 2 * self.blocksize
        return self.device_latency[0] + TAIL_MARGIN_S + (added + blocks) / SAMPLERATE

    def start(self) -> None:
        if self.voice is not None:
            self.voice.start()
        try:
            self.engine.__enter__()
        except BaseException:
            if self.voice is not None:
                self.voice.close()
            raise
        self.device_latency = tuple(self.engine.latency)
        self.running = True

    def stop(self) -> None:
        if not self.running:
            return
        try:
            self.stop_audio()
        finally:
            self.close_voice()

    def stop_audio(self) -> None:
        """Close the stream at once. `close_voice` must follow, on any thread."""
        if self.running:
            self.running = False
            self.engine.__exit__(None, None, None)

    def close_voice(self) -> None:
        """Stop the voice's worker. It may wait for the chunk being converted."""
        if self.voice is not None:
            self.voice.close()

    def __enter__(self) -> Session:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def select(self, voice: Effect | None) -> bool:
        """Switch voices without stopping the stream. False if it was already the active one.

        The new voice sounds before this returns: then it waits for the old one's worker.
        """
        old = self.voice
        if voice is old:
            return False  # resetting it here would race with the callback
        if voice is not None:
            voice.reset()  # before the swap: the callback is not using it yet
            if self.running:
                voice.start()
        self.engine.set_effect(voice)
        if old is not None:
            old.close()
        return True


class FailureWatch:
    """Decides when to tell the user that a voice fails. Call `check` every few milliseconds.

    It tells the first failure, one that comes back after `quiet_s` without any, and a
    different error; never more often than every `every_s`, but nothing is forgotten.
    """

    def __init__(
        self,
        quiet_s: float = 2.0,
        every_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.quiet_s = quiet_s
        self.every_s = every_s
        self._clock = clock
        self._start(None)

    def _start(self, voice: Effect | None) -> None:
        self._voice = voice
        self._seen = 0  # failures already looked at
        self._failed_at: float | None = None
        self._told_at: float | None = None
        self._told: str | None = None
        self._due = False

    @property
    def failing(self) -> bool:
        """Whether the voice failed in the last `quiet_s` seconds."""
        return self._failed_at is not None and self._clock() - self._failed_at < self.quiet_s

    def check(self, voice: Effect | None) -> str | None:
        """The error to show now, if any."""
        failed = voice.failed if voice is not None else 0
        if voice is not self._voice or failed < self._seen:  # another voice, or a reset
            self._start(voice)
        if failed > self._seen:
            if not self.failing or voice.error != self._told:
                self._due = True
            self._seen, self._failed_at = failed, self._clock()
        now = self._clock()
        if not self._due or (self._told_at is not None and now - self._told_at < self.every_s):
            return None
        self._due, self._told_at, self._told = False, now, voice.error
        return voice.error
