"""Remembered settings: round trip, atomic writes and damaged files."""

import json
import os

import pytest

from voicechange import settings as settings_module
from voicechange.settings import DeviceRef, Settings, default_path, load_settings, save_settings

FULL = Settings(
    input=DeviceRef(name="Mic", hostapi="Windows WASAPI"),
    output=DeviceRef(name="CABLE Input", hostapi="Windows WASAPI"),
    voice="model:ahri/ahri.pth",
    key="F8",
    mode="push_to_talk",
    pitch={"model:ahri/ahri.pth": 12},
)


def test_round_trip(tmp_path):
    path = tmp_path / "new" / "settings.json"
    save_settings(FULL, path)
    assert load_settings(path) == (FULL, None)
    assert os.listdir(path.parent) == ["settings.json"]  # no temporary files left


def test_defaults_are_safe():
    s = Settings()
    assert (s.input, s.output, s.voice, s.key, s.mode) == (None, None, None, None, "toggle")


def test_missing_file_gives_defaults_without_a_message(tmp_path):
    assert load_settings(tmp_path / "settings.json") == (Settings(), None)


@pytest.mark.parametrize("content", [b"", b"{", b"\xff\xfe\x00", b"[1, 2]", b"null"])
def test_corrupt_file_gives_defaults_and_is_kept_aside(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_bytes(content)
    settings, message = load_settings(path)
    assert settings == Settings()
    assert "settings" in message
    assert (tmp_path / "settings.json.bad").read_bytes() == content


def test_bad_fields_are_dropped_and_the_rest_kept(tmp_path):
    path = tmp_path / "settings.json"
    data = json.loads(FULL.model_dump_json())
    data |= {"mode": "telepathy", "key": "Hyper", "input": {"index": 3}, "from_the_future": 1}
    path.write_text(json.dumps(data), encoding="utf-8")
    settings, message = load_settings(path)
    assert settings == FULL.model_copy(update={"mode": "toggle", "key": None, "input": None})
    assert all(name in message for name in ("mode", "key", "input"))


def test_old_file_without_newer_fields(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"voice": "preset:robot"}', encoding="utf-8")
    assert load_settings(path) == (Settings(voice="preset:robot"), None)


def test_unreadable_path_gives_defaults(tmp_path):
    settings, message = load_settings(tmp_path)  # a directory
    assert settings == Settings() and message


def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    save_settings(FULL, path)

    def broken(src, dst):
        raise PermissionError("in use")

    monkeypatch.setattr(settings_module.os, "replace", broken)
    with pytest.raises(OSError):
        save_settings(Settings(), path)
    monkeypatch.undo()
    assert load_settings(path) == (FULL, None)
    assert os.listdir(tmp_path) == ["settings.json"]


def test_default_path_uses_appdata(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert default_path() == tmp_path / "voicechange" / "settings.json"
    monkeypatch.delenv("APPDATA")
    assert default_path().name == "settings.json"
