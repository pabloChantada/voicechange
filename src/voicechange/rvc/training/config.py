"""Settings, fixed parameters and files of a training. Does not import torch."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

PRECISIONS = ("auto", "bf16", "fp32")
_RESERVED = re.compile(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?", re.IGNORECASE)


class TrainingError(RuntimeError):
    """The training cannot start or go on; the message is for the user."""


class Stopped(Exception):
    """The user stopped it and nothing new was saved."""

    def __init__(self, at_once: bool = False, can_resume: bool = False) -> None:
        super().__init__("stopped")
        self.at_once = at_once  # the second Ctrl+C
        self.can_resume = can_resume  # an earlier save of this training is there


@dataclass(frozen=True)
class Hyper:
    """Applio's rvc/configs/48000.json. The base networks only fit with these values."""

    sample_rate: int = 48_000
    filter_length: int = 2048
    hop_length: int = 480
    win_length: int = 2048
    n_mel_channels: int = 128
    mel_fmin: float = 0.0
    mel_fmax: float | None = None
    segment_size: int = 17_280
    learning_rate: float = 1e-4
    betas: tuple[float, float] = (0.8, 0.99)
    eps: float = 1e-9
    lr_decay: float = 0.999875
    c_mel: float = 45
    c_kl: float = 1.0
    seed: int = 1234
    model: dict[str, Any] = field(
        default_factory=lambda: {
            "inter_channels": 192,
            "hidden_channels": 192,
            "filter_channels": 768,
            "n_heads": 2,
            "n_layers": 6,
            "kernel_size": 3,
            "p_dropout": 0,
            "resblock": "1",
            "resblock_kernel_sizes": [3, 7, 11],
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "upsample_rates": [12, 10, 2, 2],
            "upsample_initial_channel": 512,
            "upsample_kernel_sizes": [24, 20, 4, 4],
            "spk_embed_dim": 1,
            "gin_channels": 256,
        }
    )

    @property
    def segment_frames(self) -> int:
        return self.segment_size // self.hop_length


@dataclass(frozen=True)
class Settings:
    """What the user asks for. None: as in the training being resumed, or the default."""

    clips_dir: Path
    name: str
    epochs: int | None = None
    batch_size: int | None = None
    save_every: int | None = None
    precision: str | None = None
    low_memory: bool | None = None
    from_scratch: bool = False
    resume: bool = False
    overwrite: bool = False
    device: str = "auto"

    DEFAULTS = {
        "epochs": 200,
        "batch_size": 4,
        "save_every": 10,
        "precision": "auto",
        "low_memory": False,
    }

    def resolve(self, earlier: dict[str, Any]) -> Settings:
        given = {k: getattr(self, k) for k in self.DEFAULTS}
        values = {k: v for k, v in given.items() if v is not None}
        return replace(self, **{**self.DEFAULTS, **earlier, **values})

    def kept(self) -> dict[str, Any]:
        """What a checkpoint remembers."""
        return {k: getattr(self, k) for k in self.DEFAULTS}


@dataclass(frozen=True)
class Paths:
    name: str
    models_dir: Path
    out_dir: Path

    @property
    def model(self) -> Path:
        return self.models_dir / f"{self.name}.pth"

    @property
    def index(self) -> Path:
        return self.models_dir / f"{self.name}.index"

    @property
    def folder(self) -> Path:
        return self.models_dir / "training" / self.name

    @property
    def checkpoint(self) -> Path:
        return self.folder / "checkpoint.pt"  # not .pth: it is not a voice

    @property
    def cache(self) -> Path:
        return self.folder / "cache"

    @property
    def own_index(self) -> Path:
        return self.folder / f"{self.name}.index"

    @property
    def losses(self) -> Path:
        return self.folder / "losses.csv"

    @property
    def samples(self) -> Path:
        return self.out_dir / "training" / self.name

    @property
    def lock(self) -> Path:
        return self.folder / "lock"

    def epoch_model(self, epoch: int) -> Path:
        return self.folder / f"{self.name}_e{epoch:04d}.pth"

    def epoch_models(self) -> list[Path]:
        """The models of single epochs that a training with this name left."""
        return _matching(self.folder, re.escape(self.name) + r"_e\d{4,}\.pth")

    def epoch_samples(self) -> list[Path]:
        return _matching(self.samples, r"e\d{4,}(_stopped)?\.wav")


def _matching(folder: Path, pattern: str) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if re.fullmatch(pattern, p.name))


def check_name(name: str) -> str:
    """Refuse what is not a safe file name on Windows, or is outside ASCII (FAISS fails)."""
    ok = re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,79}", name)
    if not ok or name[-1] in ". " or _RESERVED.fullmatch(name):
        raise TrainingError(
            f"{name!r} cannot be the name of a model: use letters (a-z), digits, '_' and '-'"
        )
    return name
