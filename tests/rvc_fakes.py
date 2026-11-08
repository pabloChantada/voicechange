"""Fake RVC pieces for tests that must run without downloads or a GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

# Applio's 48 kHz v2 config, in the order it stores it in the .pth.
CONFIG_48K = [
    1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
    [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    [12, 10, 2, 2], 512, [24, 20, 4, 4], 109, 256, 48000,
]  # fmt: skip


def save_fake_model(path: Path, config: list | None = None, seed: int = 0) -> Path:
    """Random-weight model saved exactly like Applio's extract_model.py does."""
    from voicechange.rvc.vendor.algorithm.synthesizers import Synthesizer

    config = list(config or CONFIG_48K)
    torch.manual_seed(seed)
    net = Synthesizer(*config, use_f0=True, text_enc_hidden_dim=768, vocoder="HiFi-GAN")
    weight = {k: v.half() for k, v in net.state_dict().items() if "enc_q" not in k}
    renamed = {}
    for k, v in weight.items():
        k = k.replace(".parametrizations.weight.original1", ".weight_v")
        k = k.replace(".parametrizations.weight.original0", ".weight_g")
        renamed[k] = v
    torch.save(
        {"weight": renamed, "config": config, "f0": 1, "version": "v2", "vocoder": "HiFi-GAN"},
        path,
    )
    return path


class FakeEmbedder:
    """Deterministic 'content' features: 768 dims every 320 samples (like ContentVec)."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.calls = 0

    def __call__(self, audio: np.ndarray, version: str = "v2") -> torch.Tensor:
        self.calls += 1
        frames = max(1, (len(audio) - 80) // 320)
        rng = np.random.default_rng(len(audio))
        return torch.from_numpy(rng.standard_normal((1, frames, self.dim)).astype(np.float32))


class ConstantPitch:
    """Pretends the input is always voiced at `f0` Hz (one value per 160 samples)."""

    def __init__(self, f0: float = 150.0) -> None:
        self.f0 = f0

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        return np.full(len(audio) // 160 + 1, self.f0)
