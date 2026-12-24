"""Tiny networks and fake extractors to test the training on a CPU in seconds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from conftest import SR, make_harmonic
from rvc_fakes import ConstantPitch

from voicechange.rvc.training.config import Hyper, Settings
from voicechange.rvc.training.features import Item, make_item
from voicechange.rvc.training.run import Hooks, Parts, train
from voicechange.rvc.training.trainer import Trainer, make_generator

HYPER = Hyper(
    segment_size=12 * 480,
    model={
        "inter_channels": 16,
        "hidden_channels": 16,
        "filter_channels": 32,
        "n_heads": 2,
        "n_layers": 1,
        "kernel_size": 3,
        "p_dropout": 0,
        "resblock": "1",
        "resblock_kernel_sizes": [3],
        "resblock_dilation_sizes": [[1, 3, 5]],
        "upsample_rates": [12, 10, 2, 2],
        "upsample_initial_channel": 32,
        "upsample_kernel_sizes": [24, 20, 4, 4],
        "spk_embed_dim": 1,
        "gin_channels": 8,
    },
)


class TinyDiscriminator(torch.nn.Module):
    """The interface of Applio's MultiPeriodDiscriminator."""

    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Conv1d(1, 4, 15, 4, 7)
        self.last = torch.nn.Conv1d(4, 1, 5, 4, 2)

    def _one(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        a = torch.nn.functional.leaky_relu(self.first(x), 0.1)
        b = self.last(a)
        return b.flatten(1), [a, b]

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        (r, fr), (g, fg) = self._one(y), self._one(y_hat)
        return [r], [g], [fr], [fg]


class CountingEmbedder:
    """Features that depend on the audio, like ContentVec's: 768 numbers every 320 samples."""

    calls = 0

    def __call__(self, audio: np.ndarray, version: str = "v2") -> torch.Tensor:
        type(self).calls += 1
        frames = max(1, (len(audio) - 80) // 320)
        rms = [np.sqrt(np.mean(audio[i * 320 : i * 320 + 400] ** 2)) for i in range(frames)]
        base = np.sin(np.arange(768) / 7)[None, :] * np.array(rms)[:, None]
        return torch.from_numpy(base.astype(np.float32))[None]


def parts(**changes) -> Parts:
    defaults = {
        "hyper": HYPER,
        "make_discriminator": lambda low_memory: TinyDiscriminator(),
        "make_extractors": lambda device: (CountingEmbedder(), ConstantPitch(150.0)),
    }
    return Parts(**{**defaults, **changes})


def write_clips(folder: Path, seconds: tuple[float, ...] = (4.0, 5.0, 3.0)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(seconds):
        audio = make_harmonic(120 + 20 * i, s)[:, 0]
        audio = audio * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * np.arange(len(audio)) / SR))
        sf.write(folder / f"clip{i}.wav", audio, SR)
    return folder


def run_train(root: Path, hooks: Hooks | None = None, parts_: Parts | None = None, **options):
    options = {"name": "v", "epochs": 2, "batch_size": 2, "from_scratch": True, **options}
    settings = Settings(root / "clips", device="cpu", **options)
    return train(settings, hooks, parts_ or parts(), root / "models", root / "out")


def stop_after(steps: int, notify=lambda m: None) -> Hooks:
    """Ctrl+C once `steps` steps are done."""
    seen = [0]

    def progress(event) -> None:
        seen[0] = seen[0] + 1

    return Hooks(notify=notify, progress=progress, should_stop=lambda: seen[0] >= steps)


def random_items(n: int = 3, frames: int = 40, seed: int = 0) -> list[Item]:
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        audio = make_harmonic(150 + 30 * i, (frames + 2) * 480 / SR)[:, 0]
        phone = rng.standard_normal((frames // 2, 768)).astype(np.float32)
        items.append(make_item(audio, phone, np.full(frames + 2, 150.0 + 30 * i), HYPER))
    return items


def tiny_trainer(
    items: list[Item], batch_size: int = 2, hyper: Hyper = HYPER, precision: str = "fp32"
) -> Trainer:
    torch.manual_seed(hyper.seed)
    net_g = make_generator(hyper)
    return Trainer(
        net_g, TinyDiscriminator(), items, hyper, batch_size, torch.device("cpu"), precision
    )
