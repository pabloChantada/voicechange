"""Everything the window does, without a window, so it can be tested without a screen.

All methods belong to the window's thread. Three other threads exist: one loads models
and leaves the result in a queue that `poll` reads; one switches and closes voices, which
can wait for a chunk on the GPU; and one watches the global key and only sets `enabled`.
What the window shows is always read from the engine, never from what was asked for.
"""

from __future__ import annotations

import enum
import queue
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np

from voicechange.audio.devices import (
    PREFERRED_HOSTAPI,
    DeviceError,
    DeviceInfo,
    list_devices,
    validate_pair,
)
from voicechange.effects.base import SAMPLERATE, Effect
from voicechange.hotkey import KEYS, Hotkey, HotkeyError, Mode, windows_key_reader
from voicechange.presets import PresetError, list_presets, load_preset
from voicechange.rvc.weights import MODELS_DIR
from voicechange.session import FailureWatch, Session, list_models, load_rvc
from voicechange.settings import DeviceRef, load_settings, save_settings

MAX_PITCH = 24
METER_FLOOR_DB = -60.0


class State(enum.Enum):
    STOPPED = "stopped"  # no audio: nobody hears anything
    LOADING = "loading"  # will start when the model is ready; still no audio
    ON = "on"  # others hear the voice
    OFF = "off"  # others hear the real voice
    FAILING = "failing"  # the voice raises errors: silence


@dataclass(frozen=True)
class Device:
    label: str
    info: DeviceInfo


@dataclass(frozen=True)
class VoiceChoice:
    id: str  # "preset:<name>" or "model:<path inside models/>"
    label: str


@dataclass(frozen=True)
class View:
    """What the window shows right now."""

    state: State
    headline: str
    detail: str
    message: str  # last problem or hint, if any
    status: str
    level: float  # input level, 0-1
    busy: bool  # a model is loading


def _load_engine() -> type:
    from voicechange.audio.engine import AudioEngine  # needs PortAudio

    return AudioEngine


def _load_model(path: Path, params, notify, cancelled) -> Effect:
    return load_rvc(path, params=params, notify=notify, cancelled=cancelled)


class _Switcher:
    """Runs what may wait for a voice's worker, one job at a time, off the window's thread."""

    def __init__(self, report: Callable[[str], None]) -> None:
        self._report = report
        self._jobs: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="voice-switcher", daemon=True)
        self._thread.start()

    @property
    def idle(self) -> bool:
        return self._jobs.unfinished_tasks == 0

    def add(self, job: Callable[[], object]) -> None:
        self._jobs.put(job)

    def finish(self) -> None:
        self._jobs.put(None)

    def join(self, timeout: float) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self) -> None:
        while (job := self._jobs.get()) is not None:
            try:
                job()
            except Exception as exc:
                self._report(str(exc) or type(exc).__name__)
            self._jobs.task_done()


def _is_model(voice_id: str) -> bool:
    return voice_id.startswith("model:")


def _name(voice_id: str) -> str:
    return voice_id.partition(":")[2]


class Controller:
    def __init__(
        self,
        settings_path: Path,
        list_devices: Callable[[], list[DeviceInfo]] = list_devices,
        load_engine: Callable[[], type] = _load_engine,
        load_model: Callable[..., Effect] = _load_model,
        key_reader: Callable[[], Callable[[int], bool]] = windows_key_reader,
        models_dir: Path = MODELS_DIR,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = settings_path
        self._list_devices = list_devices
        self._load_engine = load_engine
        self._load_model = load_model
        self._key_reader = key_reader
        self._models_dir = models_dir
        self._clock = clock

        self.session: Session | None = None
        self.hotkey: Hotkey | None = None
        self._watch = FailureWatch(clock=clock)
        self._ids: weakref.WeakKeyDictionary[Effect, str] = weakref.WeakKeyDictionary()
        self._target_id: str | None = None  # last voice given to the session
        self._switch_errors: queue.SimpleQueue = queue.SimpleQueue()
        self._switcher = _Switcher(self._switch_errors.put)
        self._start_when_loaded = False
        self._model: tuple[str, Effect] | None = None  # last model loaded, kept in memory
        self._loading: str | None = None
        self._loader: threading.Thread | None = None
        self._progress = ""
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = threading.Event()

        self.settings, message = load_settings(settings_path)
        self._messages = [message] if message else []
        self.voices = [VoiceChoice(f"preset:{n}", n) for n in list_presets()] + [
            VoiceChoice(f"model:{m}", f"{m.removesuffix('.pth')} (model)")
            for m in list_models(models_dir)
        ]
        self.voice_id = self.settings.voice
        if self.voice_id is not None and self.voice_id not in {v.id for v in self.voices}:
            self._say(f"The last voice, {_name(self.voice_id)}, is not there any more.")
            self.voice_id = None
        self._read_devices()
        self._watch_key()

    # -- messages and settings ---------------------------------------------------------

    def _say(self, message: str) -> None:
        self._messages.append(message)

    def _save(self) -> None:
        try:
            save_settings(self.settings, self._path)
        except OSError as exc:
            self._say(f"Could not save the settings: {exc}")

    # -- devices -----------------------------------------------------------------------

    def refresh_devices(self) -> None:
        self._messages.clear()
        self._read_devices()

    def _read_devices(self) -> None:
        self.inputs: list[Device] = []
        self.outputs: list[Device] = []
        try:
            found = self._list_devices()
        except DeviceError as exc:
            self._say(str(exc))
            found = []
        found = [d for d in found if d.hostapi == PREFERRED_HOSTAPI] or found
        self.inputs = self._label([d for d in found if d.is_input])
        self.outputs = self._label([d for d in found if d.is_output])
        self.input = self._find(self.inputs, self.settings.input, "input")
        self.output = self._find(self.outputs, self.settings.output, "output")

    @staticmethod
    def _label(infos: list[DeviceInfo]) -> list[Device]:
        devices, used = [], set()
        for info in infos:
            label = info.name if info.name not in used else f"{info.name} (device {info.index})"
            used.add(info.name)
            devices.append(Device(label, info))
        return devices

    def _find(self, devices: list[Device], ref: DeviceRef | None, kind: str) -> Device | None:
        if ref is None:
            return None
        same = [d for d in devices if (d.info.name, d.info.hostapi) == (ref.name, ref.hostapi)]
        if len(same) == 1:
            return same[0]
        if same:
            self._say(f"There are {len(same)} {kind} devices called {ref.name}: choose one.")
        else:
            self._say(f"The last {kind} device, {ref.name}, is not connected.")
        return None

    def select_device(self, kind: Literal["input", "output"], device: Device) -> None:
        """Takes effect on the next start (the window locks the lists while running)."""
        self._messages.clear()
        setattr(self, kind, device)
        ref = DeviceRef(name=device.info.name, hostapi=device.info.hostapi)
        setattr(self.settings, kind, ref)
        self._save()

    # -- voices ------------------------------------------------------------------------

    def select_voice(self, voice_id: str) -> None:
        self._messages.clear()
        self.voice_id = self.settings.voice = voice_id
        self._save()
        if self.session is not None or self._start_when_loaded:
            self._use_voice()

    def _use_voice(self) -> None:
        """Bring the selected voice to the session; if it is a model, load it first."""
        voice_id = self.voice_id
        if voice_id is None or voice_id == self._target_id:
            return
        if self.session is None and not self._switcher.idle:
            return  # the last voice is still stopping; `poll` tries again
        if self._model is not None and self._model[0] == voice_id:
            voice = self._model[1]
        elif _is_model(voice_id):
            if self._loading is None:
                self._load(voice_id)
            return  # `poll` comes back here when the model is ready
        else:
            try:
                voice = load_preset(_name(voice_id))
            except PresetError as exc:
                self._voice_failed(str(exc))
                return
        self._ids[voice] = voice_id
        if self.session is not None:
            self._target_id = voice_id
            self._switcher.add(partial(self.session.select, voice))
        elif self._start_when_loaded:
            self._open(voice_id, voice)

    def _voice_failed(self, reason: str) -> None:
        self._say(f"Could not load {_name(self.voice_id or '')}: {reason}")
        self._start_when_loaded = False
        if self._target_id is not None:  # keep what is playing
            self.voice_id = self.settings.voice = self._target_id
            self._save()

    @property
    def _active_id(self) -> str | None:
        """The voice that sounds now, whatever is on its way."""
        voice = self.session.voice if self.session is not None else None
        return self._ids.get(voice) if voice is not None else None

    def _check_switches(self) -> None:
        try:
            reason = self._switch_errors.get_nowait()
        except queue.Empty:
            return
        self._say(f"Could not change the voice: {reason}")
        if self.session is not None:
            self._target_id = self.voice_id = self.settings.voice = self._active_id

    def _load(self, voice_id: str) -> None:
        pitch = self._pitch_of(voice_id)
        path = self._models_dir / _name(voice_id)
        self._loading, self._progress = voice_id, "Reading the model..."

        def notify(message: str) -> None:
            self._progress = message

        def load() -> None:
            try:
                from voicechange.rvc.converter import ConversionParams  # torch: seconds

                params = ConversionParams(pitch=pitch)
                result = self._load_model(
                    path, params, notify=notify, cancelled=self._closed.is_set
                )
            except Exception as exc:  # anything can go wrong with a model file or a GPU
                result = str(exc) or type(exc).__name__
            self._results.put((voice_id, result))

        self._loader = threading.Thread(target=load, name="model-loader", daemon=True)
        self._loader.start()

    def _collect_model(self) -> None:
        try:
            voice_id, result = self._results.get_nowait()
        except queue.Empty:
            return
        self._loading = None
        if self._closed.is_set():
            return
        wanted = self.voice_id == voice_id
        if isinstance(result, str):
            if wanted:
                self._voice_failed(result)
        elif wanted:
            result.set_pitch(self._pitch_of(voice_id))  # it may have changed meanwhile
            self._model = (voice_id, result)
        if self.session is not None:
            self._use_voice()

    @property
    def can_pitch(self) -> bool:
        return self.voice_id is not None and _is_model(self.voice_id)

    @property
    def pitch(self) -> float:
        return self._pitch_of(self.voice_id) if self.voice_id is not None else 0.0

    def _pitch_of(self, voice_id: str) -> float:
        value = self.settings.pitch.get(voice_id, 0.0)
        return min(MAX_PITCH, max(-MAX_PITCH, value))

    def set_pitch(self, semitones: float) -> None:
        if not self.can_pitch:
            return
        self._messages.clear()
        self.settings.pitch[self.voice_id] = min(MAX_PITCH, max(-MAX_PITCH, semitones))
        self._save()
        if self._model is not None and self._model[0] == self.voice_id:
            self._model[1].set_pitch(self.pitch)

    # -- audio -------------------------------------------------------------------------

    def start(self) -> None:
        self._messages.clear()
        if self.session is not None or self._start_when_loaded:
            return
        missing = [
            name
            for name, value in (
                ("an input device", self.input),
                ("an output device", self.output),
                ("a voice", self.voice_id),
            )
            if value is None
        ]
        if missing:
            self._say(f"Choose {', '.join(missing)} first.")
            return
        infos = [d.info for d in (*self.inputs, *self.outputs)]
        try:
            validate_pair(infos, self.input.info.index, self.output.info.index, SAMPLERATE)
        except DeviceError as exc:
            self._say(str(exc))
            return
        # The stream opens only with the voice ready, so the real voice never goes out first.
        self._start_when_loaded = True
        self._use_voice()

    def _open(self, voice_id: str, voice: Effect) -> None:
        self._start_when_loaded = False
        if self.mode == "push_to_talk" and self.hotkey is None:
            self._say("Push-to-talk needs a key: the effect stays on until you choose one.")
        voice.reset()  # it may have old audio from the last time
        try:
            session = Session(
                self._load_engine(),
                self.input.info.index,
                self.output.info.index,
                voice=voice,
                enabled=self._starts_enabled(),
            )
            session.start()
        except Exception as exc:  # PortAudio has its own exceptions
            self._say(f"Could not open the audio devices: {exc}")
            return
        self._target_id = voice_id
        self.session = session

    def stop(self) -> None:
        self._start_when_loaded = False
        session, self.session, self._target_id = self.session, None, None
        if session is not None:
            try:
                session.stop_audio()
            except Exception as exc:  # e.g. the device was unplugged
                self._say(f"The audio device did not close cleanly: {exc}")
            self._switcher.add(session.close_voice)  # after any switch still in the queue

    @property
    def enabled(self) -> bool:
        session = self.session
        return session is not None and session.enabled

    def _set_enabled(self, value: bool) -> None:
        """Also called from the thread of the global key."""
        session = self.session
        if session is not None:
            session.enabled = value

    def toggle(self) -> None:
        self._set_enabled(not self.enabled)

    # -- global key --------------------------------------------------------------------

    @property
    def key(self) -> str | None:
        return self.settings.key

    @property
    def mode(self) -> Mode:
        return self.settings.mode

    def set_key(self, name: str | None) -> None:
        self._messages.clear()
        self.settings.key = name
        self._save()
        self._watch_key()
        if self.mode == "push_to_talk":
            self._set_enabled(self._starts_enabled())

    def set_mode(self, mode: Mode) -> None:
        self._messages.clear()
        self.settings.mode = mode
        self._save()
        self._watch_key()
        self._set_enabled(self._starts_enabled())

    def _starts_enabled(self) -> bool:
        """On, unless there is a push-to-talk key to hold."""
        return self.mode != "push_to_talk" or self.hotkey is None

    def _tail_s(self) -> float:
        session = self.session
        return session.tail_s if session is not None else 0.0

    def _watch_key(self) -> None:
        if self.hotkey is not None:
            self.hotkey.stop()
            self.hotkey = None
        if self.key is None:
            return
        try:
            is_down = self._key_reader()
        except (HotkeyError, OSError, AttributeError) as exc:
            self._say(f"Global key disabled: {exc}.")
            return
        self.hotkey = Hotkey(
            KEYS[self.key],
            self.mode,
            is_down,
            get_enabled=lambda: self.enabled,
            set_enabled=self._set_enabled,
            tail_s=self._tail_s,
            clock=self._clock,
        )
        self.hotkey.start()

    # -- what the window shows -----------------------------------------------------------

    def poll(self) -> View:
        """Finish pending work and describe the current state. Call it ~20 times per second."""
        self._collect_model()
        self._check_switches()
        if self._start_when_loaded:
            self._use_voice()
        if self.session is not None and not self.session.engine.active:
            self.stop()
            self._say("The audio stopped: was a device disconnected?")
        voice = self.session.voice if self.session is not None else None
        self._watch.check(voice)
        failure = [f"The voice is failing: {voice.error}"] if self._watch.failing else []
        state, headline, detail = self._describe()
        return View(
            state=state,
            headline=headline,
            detail=detail,
            message="\n".join(self._messages + failure),
            status=self._status(),
            level=self._level(),
            busy=self._loading is not None or not self._switcher.idle,
        )

    def _describe(self) -> tuple[State, str, str]:
        if self.session is None:
            if self._start_when_loaded:
                text = f"Loading {_name(self.voice_id or '')}..."
                return State.LOADING, text, f"{self._progress} Nobody hears you yet."
            return State.STOPPED, "Audio stopped", "Nobody hears you."
        name = _name(self._active_id or "").removesuffix(".pth")
        loading = ""
        if self._loading is not None and self._loading == self.voice_id:
            loading = f" Loading {_name(self._loading)}: {self._progress}"
        if not self.session.enabled:
            return State.OFF, "EFFECT OFF: others hear your REAL voice", f"Ready: {name}.{loading}"
        if self._watch.failing:
            detail = "The parts that fail are silent; it keeps retrying."
            return State.FAILING, f"{name} is FAILING", detail
        return State.ON, f"EFFECT ON: {name}", f"Others hear the voice, not yours.{loading}"

    def _status(self) -> str:
        if self.session is None:
            return ""
        engine, voice = self.session.engine, self.session.voice
        cuts = engine.output_underflows + getattr(voice, "underruns", 0)
        text = f"Latency: at least {1000 * self.session.latency_s:.0f} ms. Cuts: {cuts}."
        return text + (f" Failed parts: {voice.failed}." if voice.failed else "")

    def _level(self) -> float:
        peak = self.session.engine.peak if self.session is not None else 0.0
        if peak <= 0:
            return 0.0
        return float(np.clip(1 - 20 * np.log10(peak) / METER_FLOOR_DB, 0, 1))

    # -- closing -----------------------------------------------------------------------

    def close(self) -> None:
        """Stop the audio and the key at once. What is loading or stopping ends by itself."""
        self._closed.set()
        self.stop()
        self._switcher.finish()
        if self.hotkey is not None:
            self.hotkey.stop()
            self.hotkey = None

    def wait_closed(self, timeout: float) -> bool:
        """Wait for what uses the GPU: leaving in the middle can crash the exit."""
        if self._loader is not None:
            self._loader.join(timeout)
        stopped = self._switcher.join(timeout)
        return stopped and (self._loader is None or not self._loader.is_alive())
