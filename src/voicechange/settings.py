"""Settings the window remembers: devices, last voice and global key (ADR 0006).

A JSON file in %APPDATA%\\voicechange. A damaged or old file never stops the
program: what cannot be read goes back to its default.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Literal

import pydantic

from voicechange.hotkey import KEYS


class DeviceRef(pydantic.BaseModel):
    """A device by name and API: Windows can change the index at any time."""

    name: str
    hostapi: str


class Settings(pydantic.BaseModel):
    input: DeviceRef | None = None
    output: DeviceRef | None = None
    voice: str | None = None  # "preset:<name>" or "model:<path inside models/>"
    key: str | None = None  # name in `hotkey.KEYS`; None = no global key
    mode: Literal["toggle", "push_to_talk"] = "toggle"
    pitch: dict[str, float] = pydantic.Field(default_factory=dict)  # semitones per model

    @pydantic.field_validator("key")
    @classmethod
    def _known_key(cls, value: str | None) -> str | None:
        if value is not None and value not in KEYS:
            raise ValueError(f"unknown key {value!r}")
        return value


def default_path() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / ".config"
    return base / "voicechange" / "settings.json"


def load_settings(path: Path) -> tuple[Settings, str | None]:
    """Read the settings. Returns them and, if something was lost, a message for the user."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except FileNotFoundError:
        return Settings(), None
    except OSError as exc:
        return Settings(), f"Could not read the settings ({exc}): using the defaults."
    except ValueError:  # bad JSON or bad encoding
        bad = path.with_name(path.name + ".bad")
        with contextlib.suppress(OSError):
            os.replace(path, bad)
        return Settings(), f"The settings file was damaged: using the defaults. Copy in {bad}."
    try:
        return Settings.model_validate(data), None
    except pydantic.ValidationError as exc:
        wrong = sorted({str(error["loc"][0]) for error in exc.errors()})
        good = {name: value for name, value in data.items() if name not in wrong}
        return Settings.model_validate(good), f"Some settings were not valid: {', '.join(wrong)}."


def save_settings(settings: Settings, path: Path) -> None:
    """Write to a temporary file and swap it in, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(settings.model_dump_json(indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
