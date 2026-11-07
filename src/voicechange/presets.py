"""Load voice presets from YAML and build a `Voice` (a validated Chain)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import yaml

from voicechange.effects import Chain, Effect, EffectError, create_effect
from voicechange.effects.base import format_validation_error

PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"


class PresetError(ValueError):
    """A preset file is missing or invalid."""


class EffectSpec(pydantic.BaseModel):
    """One item of `chain`: `effect: <name>` plus that effect's parameters."""

    model_config = pydantic.ConfigDict(extra="allow")

    effect: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class PresetFile(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    name: str
    description: str = ""
    chain: list[EffectSpec] = pydantic.Field(min_length=1)


class Voice(Effect):
    """A named preset. Clips the output to [-1, 1] so it never goes past full scale."""

    name = "voice"

    def __init__(self, name: str, chain: Chain, description: str = "") -> None:
        self.voice_name = name
        self.description = description
        self.chain = chain

    @property
    def latency_samples(self) -> int:  # type: ignore[override]
        return self.chain.latency_samples

    def process(self, block: np.ndarray) -> np.ndarray:
        return np.clip(self.chain.process(block), -1.0, 1.0)

    def reset(self) -> None:
        self.chain.reset()


def list_presets(directory: Path = PRESETS_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.yaml"))


def resolve_preset_path(name_or_path: str | Path, directory: Path = PRESETS_DIR) -> Path:
    """A path to a .yaml file, or the name of a preset in `directory`."""
    candidate = Path(name_or_path)
    if candidate.suffix in (".yaml", ".yml"):
        path = candidate
    else:
        path = directory / f"{name_or_path}.yaml"
    if not path.is_file():
        available = ", ".join(list_presets(directory)) or "none"
        raise PresetError(f"preset {str(name_or_path)!r} not found. Available: {available}")
    return path


def load_preset(name_or_path: str | Path, directory: Path = PRESETS_DIR) -> Voice:
    path = resolve_preset_path(name_or_path, directory)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PresetError(f"{path}: invalid YAML: {exc}") from None

    try:
        preset = PresetFile.model_validate(data)
    except pydantic.ValidationError as exc:
        raise PresetError(f"{path}: {format_validation_error(exc)}") from None

    effects = []
    for i, spec in enumerate(preset.chain):
        try:
            effects.append(create_effect(spec.effect, spec.params))
        except EffectError as exc:
            raise PresetError(f"{path}: chain[{i}] ({spec.effect}): {exc}") from None

    return Voice(preset.name, Chain(effects), preset.description)
