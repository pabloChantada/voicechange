"""What `voicechange run` and the window share: load voices, run them and switch between them."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from voicechange.effects.base import SAMPLERATE, Effect

if TYPE_CHECKING:
    from voicechange.rvc.converter import ConversionParams, VoiceConverter
    from voicechange.rvc.realtime import RVCEffect, StreamParams

Notify = Callable[[str], None]


class SessionError(RuntimeError):
    """A voice cannot be loaded; the message is for the user."""


def _silent(message: str) -> None:
    pass


# -- RVC models ------------------------------------------------------------------------


def list_models(directory: Path) -> list[str]:
    """RVC models in `directory`, as paths inside it with `/`."""
    return sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*.pth"))


def find_index(model_path: Path) -> Path | None:
    """Applio writes the .index next to the .pth: use it if there is exactly one."""
    candidates = sorted(model_path.parent.glob("*.index"))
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
        self.running = False
        self.enabled = enabled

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
        return sum(self.engine.latency) + added / SAMPLERATE

    def start(self) -> None:
        if self.voice is not None:
            self.voice.start()
        try:
            self.engine.__enter__()
        except BaseException:
            if self.voice is not None:
                self.voice.close()
            raise
        self.running = True

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        try:
            self.engine.__exit__(None, None, None)
        finally:
            if self.voice is not None:
                self.voice.close()

    def __enter__(self) -> Session:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def select(self, voice: Effect | None) -> bool:
        """Switch voices without stopping the stream. False if it was already the active one."""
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
