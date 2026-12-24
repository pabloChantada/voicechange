"""Smoke check of the real window. Skipped where there is no Tk or no screen (e.g. CI)."""

import threading
import time

import pytest

tk = pytest.importorskip("tkinter")

from session_fakes import FakeEngine, FakeVoice  # noqa: E402

from voicechange.audio.devices import DeviceInfo  # noqa: E402
from voicechange.settings import load_settings  # noqa: E402
from voicechange.ui.controller import Controller, State  # noqa: E402
from voicechange.ui.window import COLORS, Window  # noqa: E402

API = "Windows WASAPI"


@pytest.fixture
def root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display: {exc}")
    errors = []
    root.report_callback_exception = lambda *exc: errors.append(exc)
    yield root
    assert errors == []


@pytest.fixture
def window(root, tmp_path):
    (tmp_path / "models").mkdir()
    for name in ("ahri.pth", "garen.pth"):
        (tmp_path / "models" / name).touch()

    def slow_load(path, params, notify, cancelled):
        time.sleep(0.2)
        return FakeVoice(f"rvc {path.stem}")

    controller = Controller(
        tmp_path / "settings.json",
        list_devices=lambda: [
            DeviceInfo(1, "Mic", API, 1, 0, 48000.0),
            DeviceInfo(2, "CABLE Input", API, 0, 2, 48000.0),
        ],
        load_engine=lambda: FakeEngine,
        load_model=slow_load,
        key_reader=lambda: lambda vk: False,
        models_dir=tmp_path / "models",
    )
    window = Window(root, controller)
    yield window
    window.close()
    assert controller.wait_closed(5)


def pump(window, until, seconds=5):
    deadline = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < deadline, window.headline["text"]
        window.root.update()
        time.sleep(0.01)


def choose(window, box, label):
    box.set(label)
    box.event_generate("<<ComboboxSelected>>")
    window.root.update()


def ready(window, voice="robot"):
    window.root.update()
    choose(window, window.input_box, "Mic")
    choose(window, window.output_box, "CABLE Input")
    choose(window, window.voice_box, voice)


def test_opens_with_the_audio_stopped(window):
    window.root.update()
    assert window.headline["text"] == "Audio stopped"
    assert str(window.effect_button["state"]) == "disabled"
    assert str(window.pitch_box["state"]) == "disabled"


def test_start_and_switch_the_effect_off_and_on(window, tmp_path):
    ready(window)
    window.start_button.invoke()
    pump(window, lambda: "EFFECT ON" in window.headline["text"])
    assert window.headline["background"] == COLORS[State.ON]
    assert str(window.input_box["state"]) == "disabled"  # devices cannot change while running
    window.effect_button.invoke()
    pump(window, lambda: "REAL voice" in window.headline["text"])
    assert window.headline["background"] == COLORS[State.OFF]
    window.effect_button.invoke()
    pump(window, lambda: "EFFECT ON" in window.headline["text"])
    window.start_button.invoke()
    pump(window, lambda: window.headline["text"] == "Audio stopped")
    assert load_settings(tmp_path / "settings.json")[0].voice == "preset:robot"


def test_window_answers_while_a_model_loads(window):
    ready(window, "ahri (model)")
    window.start_button.invoke()
    pump(window, lambda: "Loading" in window.headline["text"], seconds=0.15)
    pump(window, lambda: "EFFECT ON: ahri" in window.headline["text"])


def test_pitch_key_and_mode_reach_the_controller(window):
    ready(window, "ahri (model)")
    window.pitch.set("7")
    window.apply_pitch()
    assert window.controller.pitch == 7
    window.pitch.set("seven")  # not a number: back to the last good value
    window.apply_pitch()
    assert window.pitch.get() == "7"
    choose(window, window.key_box, "F8")
    window.mode.set("push_to_talk")
    window.apply_mode()
    assert (window.controller.key, window.controller.mode) == ("F8", "push_to_talk")
    choose(window, window.key_box, window.key_box["values"][0])
    assert window.controller.key is None


def test_pitch_never_goes_to_another_model(window):
    c = window.controller
    ready(window, "ahri (model)")
    window.pitch_box.focus_force()
    window.pitch.set("12")
    window.apply_pitch()
    window.pitch.set("13")  # typed, Enter not pressed
    choose(window, window.voice_box, "garen (model)")  # with the wheel: the box keeps the focus
    assert window.pitch.get() == "0"
    window.apply_pitch()
    assert c.settings.pitch == {"model:ahri.pth": 13}


def test_pitch_box_follows_a_voice_that_goes_back(window):
    c = window.controller
    ready(window, "ahri (model)")
    window.pitch.set("12")
    window.apply_pitch()
    window.start_button.invoke()
    pump(window, lambda: "EFFECT ON: ahri" in window.headline["text"])

    fail = threading.Event()

    def broken(*args, **kwargs):
        fail.wait(5)
        raise RuntimeError("bad file")

    c._load_model = broken
    window.pitch_box.focus_force()
    choose(window, window.voice_box, "garen (model)")
    window.pitch.set("5")
    window.apply_pitch()
    fail.set()
    pump(window, lambda: "bad file" in window.message["text"])
    assert window.voice_box.get() == "ahri (model)" and window.pitch.get() == "12"
    window.apply_pitch()
    assert c.settings.pitch["model:ahri.pth"] == 12


def test_closing_while_a_model_loads(window):
    ready(window, "ahri (model)")
    window.start_button.invoke()
    window.root.update()
    window.close()
    assert window.controller.wait_closed(5)
    assert window.controller.session is None


def test_closing_while_running(window):
    ready(window)
    window.start_button.invoke()
    pump(window, lambda: "EFFECT ON" in window.headline["text"])
    engine = window.controller.session.engine
    window.close()
    assert not engine.active


def test_no_screen_becomes_a_clear_error(monkeypatch):
    from voicechange.ui import window as window_module

    def no_screen():
        raise tk.TclError("no display name")

    monkeypatch.setattr(window_module.tk, "Tk", no_screen)
    with pytest.raises(RuntimeError, match="no display name"):
        window_module.run()


def test_drawing_survives_an_open_list(window):
    ready(window)
    window.voice_box.event_generate("<Button-1>")
    window.voice_box.tk.call("ttk::combobox::Post", window.voice_box)
    window.root.update()
    window._drawn = None
    window._draw()
    window.voice_box.tk.call("ttk::combobox::Unpost", window.voice_box)
