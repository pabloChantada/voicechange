"""Everything the window decides, without a window: states, loading, settings, global key."""

import threading
import time

import numpy as np
import pytest
from conftest import make_sine
from session_fakes import FakeEngine, FakeVoice

from voicechange.audio.devices import DeviceError, DeviceInfo
from voicechange.hotkey import KEYS, HotkeyError
from voicechange.settings import DeviceRef, Settings, load_settings, save_settings
from voicechange.ui import controller as controller_module
from voicechange.ui.controller import Controller, State

API = "Windows WASAPI"
DEVICES = [
    DeviceInfo(0, "Mic", "MME", 2, 0, 44100.0),
    DeviceInfo(1, "Mic", API, 1, 0, 48000.0),
    DeviceInfo(2, "CABLE Input", API, 0, 2, 48000.0),
    DeviceInfo(3, "Headset", API, 1, 2, 44100.0),
]
AHRI, B = "model:ahri/ahri.pth", "model:b.pth"


class Rig:
    """A controller whose devices, models, key and clock belong to the test."""

    def __init__(self, tmp_path, settings=None):
        self.path = tmp_path / "settings.json"
        if settings is not None:
            save_settings(settings, self.path)
        self.models = tmp_path / "models"
        for name in ("ahri/ahri.pth", "b.pth"):
            (self.models / name).parent.mkdir(parents=True, exist_ok=True)
            (self.models / name).touch()
        self.devices = DEVICES
        self.gate = threading.Event()  # model loading waits here
        self.gate.set()
        self.load_threads, self.loaded, self.load_error = [], {}, None
        self.down = False
        self.now = 0.0
        self.c = self.controller()

    def controller(self):
        return Controller(
            self.path,
            list_devices=self.list_devices,
            load_engine=lambda: FakeEngine,
            load_model=self.load_model,
            key_reader=lambda: lambda vk: self.down,
            models_dir=self.models,
            clock=lambda: self.now,
        )

    def list_devices(self):
        if isinstance(self.devices, Exception):
            raise self.devices
        return self.devices

    def load_model(self, path, params, notify, cancelled):
        self.load_threads.append(threading.current_thread())
        notify("Warming up the model...")
        assert self.gate.wait(5)
        if self.load_error is not None:
            raise self.load_error
        voice = FakeVoice(f"rvc {path.stem}", latency_samples=12_000)
        voice.log.append(f"loaded at {params.pitch:g}")
        self.loaded[path.stem] = voice
        return voice

    def ready(self, voice="preset:robot"):
        self.c.select_device("input", self.c.inputs[0])
        self.c.select_device("output", self.c.outputs[0])
        self.c.select_voice(voice)
        return self.c

    def settle(self, until=lambda view: view.state is not State.LOADING and not view.busy):
        deadline = time.monotonic() + 5
        while not until(view := self.c.poll()):
            assert time.monotonic() < deadline, view
            time.sleep(0.005)
        return view

    def saved(self):
        return load_settings(self.path)[0]


@pytest.fixture
def make_rig(tmp_path):
    rigs = []

    def make(settings=None):
        rigs.append(Rig(tmp_path, settings))
        return rigs[-1]

    yield make
    for rig in rigs:
        rig.gate.set()
        rig.c.close()
        assert rig.c.wait_closed(5)


@pytest.fixture
def rig(make_rig):
    return make_rig()


def wait_for(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


# -- choices ---------------------------------------------------------------------------


def test_lists_wasapi_devices_presets_and_models(rig):
    assert [d.label for d in rig.c.inputs] == ["Mic", "Headset"]
    assert [d.label for d in rig.c.outputs] == ["CABLE Input", "Headset"]
    ids = [v.id for v in rig.c.voices]
    assert ids[0].startswith("preset:") and "preset:robot" in ids
    assert ids[-2:] == [AHRI, B]


def test_devices_with_the_same_name_can_be_told_apart(rig):
    rig.devices = [DEVICES[1], DeviceInfo(7, "Mic", API, 1, 0, 48000.0), DEVICES[2]]
    rig.c.refresh_devices()
    assert [d.label for d in rig.c.inputs] == ["Mic", "Mic (device 7)"]


def test_other_apis_are_offered_only_without_wasapi(rig):
    rig.devices = [DEVICES[0]]
    rig.c.refresh_devices()
    assert [d.label for d in rig.c.inputs] == ["Mic"]


def test_without_an_audio_backend_the_window_still_opens(rig):
    rig.devices = DeviceError("Could not load the audio backend")
    rig.c.refresh_devices()
    assert rig.c.inputs == [] and "audio backend" in rig.c.poll().message


def test_first_run_has_nothing_selected(rig):
    view = rig.c.poll()
    assert view.state is State.STOPPED
    assert (rig.c.input, rig.c.output, rig.c.voice_id) == (None, None, None)
    rig.c.start()
    view = rig.c.poll()
    assert view.state is State.STOPPED and "Choose" in view.message


# -- on and off ------------------------------------------------------------------------


def test_starts_with_the_effect_on(rig):
    rig.ready().start()
    view = rig.c.poll()
    assert view.state is State.ON and "robot" in view.headline
    assert rig.c.session.engine.devices == (1, 2)
    assert rig.c.session.voice.voice_name == "robot"


def test_off_says_that_the_real_voice_is_heard(rig):
    rig.ready().start()
    rig.c.toggle()
    view = rig.c.poll()
    assert view.state is State.OFF and "REAL voice" in view.headline
    assert rig.c.session.engine.bypass
    rig.c.toggle()
    assert rig.c.poll().state is State.ON


def test_a_new_start_never_begins_with_the_effect_off(rig):
    rig.ready().start()
    rig.c.toggle()
    rig.c.stop()
    assert rig.c.poll().state is State.STOPPED
    rig.c.toggle()  # nothing to toggle while stopped
    rig.c.start()
    assert rig.settle().state is State.ON


def test_switching_presets_while_running(rig):
    rig.ready().start()
    rig.c.select_voice("preset:grave")
    assert "grave" in rig.settle().headline
    assert rig.c.session.voice.voice_name == "grave"


def test_device_problems_are_explained(rig):
    rig.ready()
    rig.c.select_device("input", rig.c.inputs[1])  # 44 100 Hz
    rig.c.start()
    view = rig.c.poll()
    assert view.state is State.STOPPED and "48000 Hz" in view.message


def test_a_stream_that_does_not_open_is_reported(rig, monkeypatch):
    monkeypatch.setattr(FakeEngine, "fail", RuntimeError("device busy"))
    rig.ready().start()
    view = rig.c.poll()
    assert view.state is State.STOPPED and "device busy" in view.message
    assert rig.c.session is None


def test_a_device_that_disappears_stops_the_audio(rig):
    rig.ready().start()
    rig.c.session.engine.active = False
    view = rig.c.poll()
    assert view.state is State.STOPPED and "stopped" in view.message
    assert rig.c.session is None


def test_a_disconnected_device_that_also_fails_to_close(rig, monkeypatch):
    rig.ready().start()
    engine = rig.c.session.engine
    engine.active = False

    def broken(self, *exc):
        raise RuntimeError("device is gone")

    monkeypatch.setattr(FakeEngine, "__exit__", broken)
    view = rig.c.poll()
    assert view.state is State.STOPPED and rig.c.session is None
    assert "device is gone" in view.message and "disconnected" in view.message


def test_opening_the_window_and_choosing_a_model_does_not_import_torch():
    # It takes seconds: only the loading thread may do it.
    import subprocess
    import sys

    code = (
        "import sys, threading, pathlib, tempfile\n"
        "from voicechange.ui.controller import Controller\n"
        "main = []\n"
        "class Spy:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' and threading.current_thread() is threading.main_thread():\n"
        "            main.append(name)\n"
        "sys.meta_path.insert(0, Spy())\n"
        "d = pathlib.Path(tempfile.mkdtemp()); (d / 'x.pth').touch()\n"
        "c = Controller(d / 's.json', list_devices=list, models_dir=d,\n"
        "               load_model=lambda *a, **k: None)\n"
        "c.voice_id = 'model:x.pth'; c._start_when_loaded = True; c._use_voice()\n"
        "c.wait_closed(60); sys.exit(len(main))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_level_goes_from_0_to_1(rig):
    rig.ready().start()
    levels = []
    for peak in (0.0, 0.001, 0.03, 1.0, 1.5):
        rig.c.session.engine.peak = peak
        levels.append(rig.c.poll().level)
    assert levels[0] == 0 and levels[1] == pytest.approx(0)
    assert 0.4 < levels[2] < 0.6 and levels[3] == levels[4] == 1
    rig.c.stop()
    assert rig.c.poll().level == 0


# -- models ----------------------------------------------------------------------------


def test_model_loads_outside_the_window_thread_and_then_starts(rig):
    rig.gate.clear()
    rig.ready(AHRI).start()
    view = rig.settle(lambda v: "Warming up" in v.detail)
    assert view.state is State.LOADING
    assert rig.c.session is None  # no stream yet: the real voice must not go out
    rig.gate.set()
    view = rig.settle()
    assert view.state is State.ON and "ahri" in view.headline
    assert rig.load_threads[0] is not threading.current_thread()
    assert "start" in rig.loaded["ahri"].log


def test_the_old_voice_stays_while_a_model_loads(rig):
    rig.ready().start()
    rig.gate.clear()
    rig.c.select_voice(AHRI)
    view = rig.c.poll()
    assert view.state is State.ON and view.busy
    assert "robot" in view.headline and "ahri" in view.detail
    rig.gate.set()
    assert "ahri" in rig.settle().headline


def test_choosing_another_voice_while_loading_wins(rig):
    rig.gate.clear()
    rig.ready(AHRI).start()
    rig.c.select_voice(B)
    rig.gate.set()
    rig.settle()
    assert rig.c.session.voice is rig.loaded["b"]
    assert "start" not in rig.loaded["ahri"].log
    assert len(rig.load_threads) == 2  # one after the other, never two on the GPU


def test_going_back_to_a_preset_while_loading_ignores_the_model(rig):
    rig.gate.clear()
    rig.ready(AHRI).start()
    rig.c.select_voice("preset:robot")
    assert rig.c.poll().state is State.ON  # no need to wait for the model
    rig.gate.set()
    rig.settle()
    assert rig.c.session.voice.voice_name == "robot" and rig.c.voice_id == "preset:robot"


def test_a_model_already_loaded_is_not_loaded_again(rig):
    rig.ready(AHRI).start()
    rig.settle()
    rig.c.select_voice("preset:robot")
    rig.c.select_voice(AHRI)
    assert "ahri" in rig.settle().headline and len(rig.load_threads) == 1


def test_stopping_and_starting_again_resets_the_voice(rig):
    rig.ready(AHRI).start()
    rig.settle()
    rig.c.stop()
    rig.c.start()
    rig.settle()
    log = rig.loaded["ahri"].log
    assert log[-2:] == ["reset", "start"]  # no old audio left in its buffers


def test_a_model_that_fails_to_load_does_not_start_the_audio(rig):
    rig.load_error = RuntimeError("CUDA out of memory")
    rig.ready(AHRI).start()
    view = rig.settle()
    assert view.state is State.STOPPED and "CUDA out of memory" in view.message
    assert rig.c.session is None
    rig.load_error = None
    rig.c.start()  # trying again loads it again
    assert rig.settle().state is State.ON


def test_a_model_that_fails_to_load_keeps_the_running_voice(rig):
    rig.ready().start()
    rig.load_error = RuntimeError("bad file")
    rig.c.select_voice(AHRI)
    view = rig.settle()
    assert view.state is State.ON and "robot" in view.headline and "bad file" in view.message
    assert rig.c.voice_id == rig.saved().voice == "preset:robot"


def test_stop_cancels_a_start_that_waits_for_a_model(rig):
    rig.gate.clear()
    rig.ready(AHRI).start()
    rig.c.stop()
    rig.gate.set()
    rig.settle()
    assert rig.c.poll().state is State.STOPPED and rig.c.session is None


def test_pitch_is_remembered_per_model_and_applied_live(rig):
    rig.ready(AHRI)
    assert rig.c.pitch == 0 and rig.c.can_pitch
    rig.c.set_pitch(12)
    rig.c.start()
    rig.settle()
    rig.c.set_pitch(7)
    assert rig.loaded["ahri"].log[-1] == "pitch 7"
    rig.c.select_voice("preset:robot")
    assert not rig.c.can_pitch
    rig.c.select_voice(B)
    assert rig.c.pitch == 0
    assert rig.saved().pitch == {AHRI: 7}


def test_pitch_changed_while_loading_is_not_lost(rig):
    rig.gate.clear()
    rig.ready(AHRI).start()
    rig.c.set_pitch(5)
    rig.gate.set()
    rig.settle()
    assert "pitch 5" in rig.loaded["ahri"].log


def test_pitch_out_of_range_is_limited(make_rig):
    rig = make_rig(Settings(voice=AHRI, pitch={AHRI: 400}))
    assert rig.c.pitch == 24
    rig.c.set_pitch(-99)
    assert rig.c.pitch == -24


# -- a voice that is slow to stop (its worker can be in the middle of a chunk) ------------


@pytest.fixture
def slow(rig):
    """A running model whose worker takes as long as the test wants to stop."""
    rig.ready(AHRI).start()
    rig.settle()
    voice = rig.loaded["ahri"]
    rig.release = threading.Event()

    def close():
        voice.log.append("closing")
        assert rig.release.wait(5)
        voice.log.append("close")

    voice.close = close
    yield rig
    rig.release.set()


def test_switching_voices_does_not_wait_for_the_old_one(slow):
    start = time.monotonic()
    slow.c.select_voice("preset:robot")
    view = slow.settle(lambda v: "robot" in v.headline)
    assert view.state is State.ON and view.busy
    assert time.monotonic() - start < 1
    assert "close" not in slow.loaded["ahri"].log


def test_the_banner_is_true_while_the_old_voice_stops(slow):
    slow.c.select_voice("preset:robot")
    slow.settle(lambda v: "robot" in v.headline)
    slow.c._set_enabled(False)  # the global key
    assert slow.c.poll().state is State.OFF


def test_the_banner_names_the_voice_that_sounds_until_the_change(rig):
    rig.ready().start()
    rig.settle()
    hold = threading.Event()
    rig.c._switcher.add(lambda: hold.wait(5))  # something slow is before it in the queue
    rig.c.select_voice("preset:grave")
    assert "robot" in rig.c.poll().headline and rig.c.session.voice.voice_name == "robot"
    hold.set()
    assert "grave" in rig.settle().headline


def test_stop_silences_at_once_even_if_the_voice_is_slow(slow):
    engine = slow.c.session.engine
    start = time.monotonic()
    slow.c.stop()
    assert time.monotonic() - start < 1 and not engine.active
    assert slow.c.poll().state is State.STOPPED


def test_starting_again_waits_for_the_old_worker(slow):
    # Two workers on the same model would mix their audio.
    slow.c.stop()
    slow.c.start()
    assert slow.c.poll().state is State.LOADING and slow.c.session is None
    slow.release.set()
    assert slow.settle().state is State.ON
    log = slow.loaded["ahri"].log
    assert log.index("close") < len(log) - 1 and log[-2:] == ["reset", "start"]


def test_closing_the_window_does_not_wait_for_the_voice(slow):
    start = time.monotonic()
    slow.c.close()
    assert time.monotonic() - start < 1
    assert not slow.c.wait_closed(0.01)
    slow.release.set()
    assert slow.c.wait_closed(5)


def test_a_switch_that_goes_wrong_is_reported(rig, monkeypatch):
    rig.ready().start()

    def broken(voice):
        raise RuntimeError("cannot start new thread")

    monkeypatch.setattr(rig.c.session, "select", broken)
    rig.c.select_voice("preset:grave")
    view = rig.settle()
    assert "cannot start new thread" in view.message and "robot" in view.headline
    assert rig.c.voice_id == "preset:robot"


# -- a voice that fails ----------------------------------------------------------------


def test_a_failing_voice_is_shown_and_never_becomes_the_real_voice(rig):
    rig.ready(AHRI).start()
    rig.settle()
    voice = rig.loaded["ahri"]
    voice.failed, voice.error = 3, "RuntimeError: CUDA out of memory"
    view = rig.c.poll()
    assert view.state is State.FAILING and "silent" in view.detail
    assert "CUDA out of memory" in view.message
    assert not rig.c.session.engine.bypass and rig.c.session.voice is voice
    rig.now += 5  # no new failures: it works again
    view = rig.c.poll()
    assert view.state is State.ON and view.message == ""
    assert "Failed parts: 3" in view.status  # but it is not hidden
    rig.now += 60
    voice.failed, voice.error = 4, "RuntimeError: device lost"
    view = rig.c.poll()
    assert view.state is State.FAILING and "device lost" in view.message
    rig.c.toggle()
    assert rig.c.poll().state is State.OFF  # what others hear now is the real voice


# -- settings --------------------------------------------------------------------------


def test_choices_are_remembered(rig):
    rig.ready("preset:grave")
    rig.c.set_mode("push_to_talk")
    rig.c.set_key("F8")
    again = rig.controller()
    assert (again.input.info.index, again.output.info.index) == (1, 2)
    assert (again.voice_id, again.key, again.mode) == ("preset:grave", "F8", "push_to_talk")
    again.close()


def test_devices_are_found_by_name_when_windows_renumbers_them(make_rig):
    rig = make_rig(Settings(input=DeviceRef(name="Mic", hostapi=API)))
    rig.devices = [DeviceInfo(9, "Mic", API, 1, 0, 48000.0)]
    rig.c.refresh_devices()
    assert rig.c.input.info.index == 9


def test_two_devices_with_the_remembered_name_are_not_guessed(make_rig):
    rig = make_rig(Settings(input=DeviceRef(name="Mic", hostapi=API)))
    rig.devices = [DEVICES[1], DeviceInfo(7, "Mic", API, 1, 0, 48000.0), DEVICES[2]]
    rig.c.refresh_devices()
    assert rig.c.input is None
    message = rig.c.poll().message
    assert "Mic" in message and "2" in message
    rig.c.start()
    assert "an input device" in rig.c.poll().message


def test_missing_device_and_voice_are_reported_and_kept(make_rig):
    settings = Settings(input=DeviceRef(name="Gone", hostapi=API), voice="model:gone.pth")
    rig = make_rig(settings)
    message = rig.c.poll().message
    assert "Gone" in message and "gone.pth" in message
    assert rig.c.input is None and rig.c.voice_id is None
    rig.c.set_mode("push_to_talk")
    assert rig.saved().input == settings.input  # it may only be unplugged


def test_a_voice_id_cannot_point_outside_the_models_folder(make_rig):
    rig = make_rig(Settings(voice="model:../../other.pth"))
    assert rig.c.voice_id is None


def test_damaged_settings_do_not_prevent_startup(tmp_path, make_rig):
    (tmp_path / "settings.json").write_text("{", encoding="utf-8")
    assert "damaged" in make_rig().c.poll().message


def test_settings_that_cannot_be_saved_do_not_stop_anything(rig, monkeypatch):
    def full(settings, path):
        raise OSError("disk full")

    rig.ready().start()
    monkeypatch.setattr(controller_module, "save_settings", full)
    rig.c.select_voice("preset:grave")
    view = rig.settle()
    assert view.state is State.ON and "grave" in view.headline and "disk full" in view.message


# -- global key ------------------------------------------------------------------------


def test_no_key_is_watched_until_one_is_chosen(rig):
    assert rig.c.key is None and rig.c.hotkey is None
    rig.c.set_key("F8")
    assert rig.c.hotkey.vk == KEYS["F8"]
    rig.c.set_key(None)
    assert rig.c.hotkey is None and rig.saved().key is None


def test_key_toggles_the_running_session(rig):
    rig.ready().start()
    rig.c.set_key("F8")
    rig.down = True
    wait_for(lambda: rig.c.poll().state is State.OFF)


def test_push_to_talk_starts_off_and_is_on_while_held(rig):
    rig.c.set_mode("push_to_talk")
    rig.c.set_key("F8")
    rig.ready().start()
    assert rig.c.poll().state is State.OFF
    rig.down = True
    wait_for(lambda: rig.c.poll().state is State.ON)
    rig.down = False
    wait_for(lambda: rig.c.hotkey._off_at is not None or not rig.c.enabled)
    tail = rig.c.session.tail_s
    assert tail > 0.05  # `robot` adds ~50 ms; the devices and two blocks come on top
    rig.now += tail - 0.001
    time.sleep(0.05)
    assert rig.c.enabled  # what was said while holding has not come out yet
    rig.now += 1
    wait_for(lambda: rig.c.poll().state is State.OFF)


def test_push_to_talk_without_a_key_starts_on(rig):
    rig.c.set_mode("push_to_talk")
    rig.ready().start()
    view = rig.c.poll()
    assert view.state is State.ON and "key" in view.message


def test_key_problems_do_not_stop_the_window(rig):
    def unavailable():
        raise HotkeyError("the global key only works on Windows")

    rig.c._key_reader = unavailable
    rig.c.set_key("F8")
    assert rig.c.hotkey is None and "only works on Windows" in rig.c.poll().message
    assert rig.c.key == "F8"


def test_changing_the_mode_while_running(rig):
    rig.ready().start()
    rig.c.set_key("F8")
    assert rig.c.enabled
    rig.c.set_mode("push_to_talk")
    assert not rig.c.enabled  # the key is up
    rig.c.set_key(None)
    assert rig.c.enabled  # there is no key to hold any more
    rig.c.toggle()
    rig.c.set_mode("toggle")
    assert rig.c.enabled


def test_changing_the_key_in_toggle_mode_leaves_the_effect_as_it_is(rig):
    rig.ready().start()
    rig.c.toggle()
    rig.c.set_key("F8")
    assert not rig.c.enabled


# -- closing ---------------------------------------------------------------------------


def test_close_while_running_stops_everything(rig):
    rig.ready().start()
    rig.c.set_key("F8")
    engine = rig.c.session.engine
    rig.c.close()
    assert not engine.active and rig.c.session is None and rig.c.hotkey is None
    rig.c.close()  # twice is fine


def test_close_while_a_model_loads(rig):
    rig.gate.clear()
    rig.ready(AHRI).start()
    start = time.monotonic()
    rig.c.close()
    assert time.monotonic() - start < 1  # the window goes away at once
    assert not rig.c.wait_closed(0.01)
    rig.gate.set()
    assert rig.c.wait_closed(5)
    rig.c.poll()
    assert rig.c.session is None and "start" not in rig.loaded["ahri"].log


def test_real_rvc_voice_is_ready_the_moment_the_effect_comes_on(rig):
    """With the effect off the worker keeps converting, so push-to-talk loses no first word."""
    from test_rvc_realtime import IdentityConverter

    from voicechange.rvc.realtime import RVCEffect

    effect = RVCEffect(IdentityConverter())
    rig.c._load_model = lambda *args, **kwargs: effect
    rig.ready(AHRI).start()
    rig.settle()
    rig.c.toggle()
    engine, x = rig.c.session.engine, make_sine(220, 1.0)
    for i in range(0, len(x) // 2, 512):
        np.testing.assert_array_equal(engine.play(x[i : i + 512]), x[i : i + 512])
        time.sleep(512 / 48_000)
    rig.c.toggle()
    assert np.abs(engine.play(x[:512])).max() > 0.3  # converted voice at once, no silence
    rig.c.stop()
    wait_for(lambda: effect._thread is None)
