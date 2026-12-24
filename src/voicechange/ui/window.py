"""The window: draws what `Controller` says and passes clicks on. No decisions here."""

from __future__ import annotations

import signal
import tkinter as tk
from tkinter import ttk

from voicechange.hotkey import KEYS
from voicechange.settings import default_path
from voicechange.ui.controller import MAX_PITCH, Controller, State, View

POLL_MS = 50
WIDTH = 460
METER_HEIGHT = 14
NO_KEY = "(none)"
COLORS = {
    State.STOPPED: "#555555",
    State.LOADING: "#1f5fa8",
    State.ON: "#1b7f3b",
    State.OFF: "#b3261e",
    State.FAILING: "#8f5200",
}


class Window:
    def __init__(self, root: tk.Tk, controller: Controller) -> None:
        self.root = root
        self.controller = controller
        self._drawn: tuple | None = None
        self._pitch_of: str | None = None  # voice whose pitch the box shows
        self._timer: str | None = None
        root.title("voicechange")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._build()
        self._tick()

    # -- widgets -----------------------------------------------------------------------

    def _build(self) -> None:
        c = self.controller
        frame = ttk.Frame(self.root, padding=12)
        frame.grid()
        frame.columnconfigure(1, weight=1)

        self.headline = tk.Label(frame, fg="white", font=("Segoe UI", 14, "bold"), pady=10)
        self.headline.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.detail = ttk.Label(frame, wraplength=WIDTH)
        self.detail.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 8))

        self.effect_button = ttk.Button(frame, command=self._toggle)
        self.effect_button.grid(row=2, column=0, columnspan=2, sticky="ew", ipady=8)

        self.meter = tk.Canvas(
            frame, width=WIDTH, height=METER_HEIGHT, bg="#dddddd", highlightthickness=0
        )
        self.meter.grid(row=3, column=0, columnspan=2, pady=8)
        self._bar = self.meter.create_rectangle(0, 0, 0, METER_HEIGHT, fill="#1b7f3b", width=0)

        self.input_box = self._list(frame, 4, "Microphone", [d.label for d in c.inputs])
        self.output_box = self._list(frame, 5, "Output", [d.label for d in c.outputs])
        self.voice_box = self._list(frame, 6, "Voice", [v.label for v in c.voices])
        self.input_box.bind("<<ComboboxSelected>>", lambda _: self._device("input"))
        self.output_box.bind("<<ComboboxSelected>>", lambda _: self._device("output"))
        self.voice_box.bind("<<ComboboxSelected>>", lambda _: self._voice())
        if c.input is not None:
            self.input_box.set(c.input.label)
        if c.output is not None:
            self.output_box.set(c.output.label)

        ttk.Label(frame, text="Pitch (semitones)").grid(row=7, column=0, sticky="w", pady=2)
        self.pitch = tk.StringVar()
        self.pitch_box = ttk.Spinbox(
            frame,
            from_=-MAX_PITCH,
            to=MAX_PITCH,
            textvariable=self.pitch,
            width=6,
            command=self.apply_pitch,
        )
        self.pitch_box.grid(row=7, column=1, sticky="w")
        self.pitch_box.bind("<Return>", lambda _: self.apply_pitch())
        self.pitch_box.bind("<FocusOut>", lambda _: self.apply_pitch())

        self.key_box = self._list(frame, 8, "Global key", [NO_KEY, *KEYS])
        self.key_box.set(c.key or NO_KEY)
        self.key_box.bind("<<ComboboxSelected>>", lambda _: self._key())
        self.mode = tk.StringVar(value=c.mode)
        modes = ttk.Frame(frame)
        modes.grid(row=9, column=1, sticky="w")
        for text, value in (("Press to switch", "toggle"), ("Hold to talk", "push_to_talk")):
            ttk.Radiobutton(
                modes, text=text, value=value, variable=self.mode, command=self.apply_mode
            ).pack(side="left", padx=(0, 12))

        self.start_button = ttk.Button(frame, command=self._start_stop)
        self.start_button.grid(row=10, column=0, columnspan=2, sticky="ew", pady=(10, 4))
        self.message = ttk.Label(frame, wraplength=WIDTH, foreground="#b3261e")
        self.message.grid(row=11, column=0, columnspan=2, sticky="w")
        self.status = ttk.Label(frame, foreground="#555555")
        self.status.grid(row=12, column=0, columnspan=2, sticky="w")

    @staticmethod
    def _list(frame: ttk.Frame, row: int, text: str, values: list[str]) -> ttk.Combobox:
        ttk.Label(frame, text=text).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=2)
        box = ttk.Combobox(frame, values=values, state="readonly", width=48)
        box.grid(row=row, column=1, sticky="ew")
        return box

    # -- clicks ------------------------------------------------------------------------

    def _toggle(self) -> None:
        self.controller.toggle()
        self._draw()

    def _start_stop(self) -> None:
        if self._drawn is not None and self._drawn[0] is State.STOPPED:
            self.controller.start()
        else:
            self.controller.stop()
        self._draw()

    def _device(self, kind: str) -> None:
        c = self.controller
        box, devices = (
            (self.input_box, c.inputs) if kind == "input" else (self.output_box, c.outputs)
        )
        c.select_device(kind, devices[box.current()])

    def _voice(self) -> None:
        chosen = self.controller.voices[self.voice_box.current()].id
        self.apply_pitch()  # what is typed in the box belongs to the voice so far
        self.controller.select_voice(chosen)
        self._draw()

    def apply_pitch(self) -> None:
        try:
            value = float(self.pitch.get().replace(",", "."))
        except ValueError:
            value = self.controller.pitch
        if value == value and value != self.controller.pitch:  # not NaN, and changed
            self.controller.set_pitch(value)
        self.pitch.set(f"{self.controller.pitch:g}")

    def _key(self) -> None:
        name = self.key_box.get()
        self.controller.set_key(None if name == NO_KEY else name)

    def apply_mode(self) -> None:
        self.controller.set_mode(self.mode.get())

    # -- drawing -----------------------------------------------------------------------

    def _tick(self) -> None:
        self._timer = self.root.after(POLL_MS, self._tick)  # first: an error must not stop it
        self._draw()

    def _draw(self) -> None:
        view = self.controller.poll()
        self.meter.coords(self._bar, 0, 0, round(WIDTH * view.level), METER_HEIGHT)
        now = (view.state, view.headline, view.detail, view.message, view.status)
        now += (self.controller.voice_id,)
        if now != self._drawn:
            self._drawn = now
            self._draw_state(view)

    def _draw_state(self, view: View) -> None:
        c = self.controller
        stopped = view.state is State.STOPPED
        self.headline.configure(text=view.headline, background=COLORS[view.state])
        self.detail.configure(text=view.detail)
        self.message.configure(text=view.message)
        self.status.configure(text=view.status)
        self.start_button.configure(text="Start audio" if stopped else "Stop audio")
        running = view.state not in (State.STOPPED, State.LOADING)
        self.effect_button.configure(
            text="Turn the effect ON" if view.state is State.OFF else "Turn the effect OFF",
            state="normal" if running else "disabled",
        )
        for box in (self.input_box, self.output_box):
            box.configure(state="readonly" if stopped else "disabled")
        self.voice_box.set(next((v.label for v in c.voices if v.id == c.voice_id), ""))
        self.pitch_box.configure(state="normal" if c.can_pitch else "disabled")
        if self._pitch_of != c.voice_id:  # always, or it would be saved for the new voice
            self._pitch_of = c.voice_id
            self.pitch.set(f"{c.pitch:g}")
        # Not `focus_get()`: it raises KeyError while the list of a Combobox is open.
        if str(self.root.tk.call("focus")) != str(self.pitch_box):  # not while the user types
            self.pitch.set(f"{c.pitch:g}")

    # -- closing -----------------------------------------------------------------------

    def close(self) -> None:
        if self._timer is None:
            return
        self.root.after_cancel(self._timer)
        self._timer = None
        self.controller.close()
        self.root.destroy()


def run() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(str(exc)) from exc
    controller = Controller(default_path())
    window = Window(root, controller)
    signal.signal(signal.SIGINT, lambda *_: root.after_idle(window.close))
    root.mainloop()
    controller.wait_closed(timeout=60)
