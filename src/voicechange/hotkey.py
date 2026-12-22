"""Global key to turn the effect on and off while another program has the focus (ADR 0006).

It only *reads* whether one key is down, a few dozen times per second. No keyboard
hooks, no simulated input, and nothing that touches the program with the focus.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import Literal

POLL_S = 0.015
Mode = Literal["toggle", "push_to_talk"]

# Name shown to the user -> Windows virtual-key code.
KEYS: dict[str, int] = {
    **{f"F{n}": 0x6F + n for n in range(1, 13)},
    "Mouse 4": 0x05,
    "Mouse 5": 0x06,
    "Caps Lock": 0x14,
    "Pause": 0x13,
    "Scroll Lock": 0x91,
    "Insert": 0x2D,
    "Delete": 0x2E,
    "Home": 0x24,
    "End": 0x23,
    "Page Up": 0x21,
    "Page Down": 0x22,
    "Right Ctrl": 0xA3,
    "Right Shift": 0xA1,
    **{f"Numpad {n}": 0x60 + n for n in range(10)},
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
}


class HotkeyError(RuntimeError):
    """The global key cannot be read on this system."""


def windows_key_reader() -> Callable[[int], bool]:
    """Function that says whether a virtual key is down right now."""
    if sys.platform != "win32":
        raise HotkeyError("the global key only works on Windows")
    import ctypes

    get_state = ctypes.WinDLL("user32").GetAsyncKeyState
    get_state.argtypes = [ctypes.c_int]
    get_state.restype = ctypes.c_short
    return lambda vk: bool(get_state(vk) & 0x8000)


class Hotkey:
    """Watches one key in a thread and turns the effect on and off.

    `toggle`: each press changes the state. `push_to_talk`: on while the key is held,
    plus `tail_s()` seconds, because the voice comes out that much later than it goes in.
    """

    def __init__(
        self,
        vk: int,
        mode: Mode,
        is_down: Callable[[int], bool],
        get_enabled: Callable[[], bool],
        set_enabled: Callable[[bool], None],
        tail_s: Callable[[], float] = lambda: 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.vk = vk
        self.mode = mode
        self._is_down = is_down
        self._get_enabled = get_enabled
        self._set_enabled = set_enabled
        self._tail_s = tail_s
        self._clock = clock
        self._was_down = is_down(vk)  # a key already held is not a new press
        self._off_at: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def step(self) -> None:
        down = self._is_down(self.vk)
        pressed, released = down and not self._was_down, self._was_down and not down
        self._was_down = down
        if self.mode == "toggle":
            if pressed:
                self._set_enabled(not self._get_enabled())
            return
        if down:
            self._off_at = None
            self._set_enabled(True)
        elif released:
            self._off_at = self._clock() + self._tail_s()
        if self._off_at is not None and self._clock() >= self._off_at:
            self._off_at = None
            self._set_enabled(False)

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            self.step()

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="hotkey", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
