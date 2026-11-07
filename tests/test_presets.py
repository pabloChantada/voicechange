from pathlib import Path

import numpy as np
import pytest
from conftest import make_noise

from voicechange.effects import REGISTRY
from voicechange.presets import PRESETS_DIR, PresetError, Voice, list_presets, load_preset


def write_preset(tmp_path: Path, text: str, name: str = "test") -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


VALID = """
name: test
description: Test voice
chain:
  - effect: highpass
    cutoff_hz: 200
  - effect: gain
    db: -3
"""


def test_load_by_path(tmp_path):
    voice = load_preset(write_preset(tmp_path, VALID))
    assert isinstance(voice, Voice)
    assert voice.voice_name == "test"
    assert voice.description == "Test voice"
    assert [e.name for e in voice.chain.effects] == ["highpass", "gain"]


def test_load_by_name(tmp_path):
    write_preset(tmp_path, VALID, name="mine")
    assert load_preset("mine", directory=tmp_path).voice_name == "test"
    assert list_presets(tmp_path) == ["mine"]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("name: x\nchain:\n  - effect: wobble\n", r"chain\[0\] \(wobble\): unknown effect"),
        (
            "name: x\nchain:\n  - effect: gain\n    db: 1\n    volume: 2\n",
            r"chain\[0\] \(gain\): volume: Extra inputs",
        ),
        ("name: x\nchain:\n  - effect: gain\n    db: loud\n", r"chain\[0\] \(gain\): db:"),
        ("name: x\nchain:\n  - effect: lowpass\n", r"cutoff_hz: Field required"),
        (
            "name: x\nchain:\n  - effect: gain\n  - effect: lowpass\n    cutoff_hz: 99999\n",
            r"chain\[1\] \(lowpass\): cutoff_hz must be",
        ),
        ("name: x\nchain: []\n", r"chain"),
        ("chain:\n  - effect: gain\n", r"name: Field required"),
        ("name: x\ncolor: red\nchain:\n  - effect: gain\n", r"color: Extra inputs"),
        ("name: x\nchain: [effect: gain\n", r"invalid YAML"),
        ("- just\n- a list\n", r"test\.yaml"),
    ],
)
def test_invalid_presets_explain_the_problem(tmp_path, text, match):
    path = write_preset(tmp_path, text)
    with pytest.raises(PresetError, match=match) as info:
        load_preset(path)
    assert str(path) in str(info.value)


def test_missing_preset_lists_the_available_ones(tmp_path):
    write_preset(tmp_path, VALID, name="mine")
    with pytest.raises(PresetError, match="not found. Available: mine"):
        load_preset("nope", directory=tmp_path)


def test_voice_clips_to_full_scale(tmp_path):
    path = write_preset(tmp_path, "name: loud\nchain:\n  - effect: gain\n    db: 20\n")
    voice = load_preset(path)
    y = voice.process(make_noise(0.1, amplitude=0.5))
    assert np.abs(y).max() == pytest.approx(1.0)
    assert y.dtype == np.float32


def _uses_missing_effects(path: Path) -> list[str]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [item["effect"] for item in data["chain"] if item["effect"] not in REGISTRY]


@pytest.mark.parametrize("name", list_presets())
def test_shipped_presets(name):
    missing = _uses_missing_effects(PRESETS_DIR / f"{name}.yaml")
    if missing:
        pytest.skip(f"preset {name!r} needs effects not implemented yet: {missing}")
    voice = load_preset(name)
    assert voice.voice_name == name
    # SPEC §6: with input at -6 dBFS the chain itself should not saturate
    # (the clip in Voice is a safety net, not part of the sound).
    x = make_noise(1.0, amplitude=0.5)
    y = voice.chain.process(x)
    assert np.all(np.isfinite(y))
    assert np.abs(y).max() <= 1.0
