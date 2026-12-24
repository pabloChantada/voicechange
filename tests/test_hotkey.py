"""Global key: toggle and push-to-talk logic, without a keyboard or Windows."""

import sys
import time

import pytest

from voicechange.hotkey import KEYS, Hotkey, HotkeyError, windows_key_reader


class Rig:
    """A key, a clock and an on/off state driven by the test."""

    def __init__(self, mode, enabled=True, tail_s=0.0, down=False):
        self.down, self.now, self.enabled = down, 0.0, enabled
        self.hotkey = Hotkey(
            KEYS["F8"],
            mode,
            is_down=lambda vk: self.down and vk == 0x77,
            get_enabled=lambda: self.enabled,
            set_enabled=lambda value: setattr(self, "enabled", value),
            tail_s=lambda: tail_s,
            clock=lambda: self.now,
        )

    def step(self, down, after=0.015):
        self.down = down
        self.now += after
        self.hotkey.step()
        return self.enabled


def test_toggle_changes_once_per_press():
    rig = Rig("toggle")
    assert [rig.step(d) for d in (0, 1, 1, 1, 0, 0, 1, 0)] == [1, 0, 0, 0, 0, 0, 1, 1]


def test_toggle_ignores_a_key_already_held_when_it_starts():
    rig = Rig("toggle", down=True)
    assert rig.step(True) and rig.step(True) and rig.step(False)
    assert not rig.step(True)


def test_toggle_follows_changes_made_with_the_button():
    rig = Rig("toggle")
    rig.step(False)
    rig.enabled = False  # the button
    assert rig.step(True)


def test_push_to_talk_is_on_only_while_held():
    rig = Rig("push_to_talk", enabled=False)
    assert [rig.step(d) for d in (0, 1, 1, 0, 0, 1)] == [0, 1, 1, 0, 0, 1]


def test_push_to_talk_lets_the_delayed_end_of_the_phrase_out():
    # The voice comes out `tail_s` late: cutting at the release would lose the last word.
    rig = Rig("push_to_talk", enabled=False, tail_s=0.25)
    rig.step(True)
    assert rig.step(False)
    assert rig.step(False, after=0.2)
    assert not rig.step(False, after=0.06)


def test_push_to_talk_pressed_again_during_the_tail_stays_on():
    rig = Rig("push_to_talk", enabled=False, tail_s=0.25)
    rig.step(True)
    rig.step(False)
    rig.step(True, after=0.1)
    assert rig.step(True, after=0.3)


def test_push_to_talk_does_not_undo_the_button_while_idle():
    rig = Rig("push_to_talk", enabled=False)
    rig.step(False)
    rig.enabled = True
    assert rig.step(False)


def test_thread_starts_and_stops():
    rig = Rig("toggle")
    rig.hotkey.start()
    time.sleep(0.05)
    rig.down = True
    deadline = time.monotonic() + 2
    while rig.enabled and time.monotonic() < deadline:
        time.sleep(0.005)
    rig.hotkey.stop()
    assert not rig.enabled
    assert rig.hotkey._thread is None
    rig.hotkey.stop()  # twice is fine


def test_key_names():
    assert KEYS["F1"] == 0x70 and KEYS["V"] == 0x56 and KEYS["Mouse 4"] == 0x05
    assert "Esc" not in KEYS
    assert len(set(KEYS.values())) == len(KEYS)


@pytest.mark.skipif(sys.platform == "win32", reason="the real key reader works there")
def test_no_global_key_outside_windows():
    with pytest.raises(HotkeyError, match="Windows"):
        windows_key_reader()


def test_windows_reader_uses_only_the_pressed_now_bit(monkeypatch):
    # GetAsyncKeyState returns a signed 16-bit value: the high bit means "down now", the low
    # bit "pressed since the last call", which must be ignored.
    import ctypes

    class Function:
        value = 0

        def __call__(self, vk):
            return self.value

    class User32:
        GetAsyncKeyState = Function()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: User32, raising=False)
    is_down = windows_key_reader()
    for value, expected in ((0, False), (1, False), (-32768, True), (-32767, True)):
        User32.GetAsyncKeyState.value = value
        assert is_down(0x77) is expected
