"""Load an RVC model (.pth from Applio / RVC WebUI) into a ready-to-run synthesizer."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import torch

with warnings.catch_warnings():  # vendored code uses torch.jit.script (deprecated, harmless)
    warnings.simplefilter("ignore", FutureWarning)
    from voicechange.rvc.vendor.algorithm.synthesizers import Synthesizer

SUPPORTED_VOCODERS = ("HiFi-GAN", "MRF HiFi-GAN", "RefineGAN")


class ModelError(ValueError):
    """The file is not a usable RVC model."""


@dataclass
class RVCModel:
    net_g: Synthesizer
    sample_rate: int  # output rate of the model: 32 000, 40 000 or 48 000
    version: str  # "v1" (256-dim features) or "v2" (768-dim)
    use_f0: bool
    vocoder: str
    n_speakers: int

    @property
    def device(self) -> torch.device:
        return next(self.net_g.parameters()).device


def pick_device(requested: str | None = None) -> torch.device:
    """`None`/"auto": CUDA if available, else CPU."""
    if requested in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(requested)
    except RuntimeError:
        device = None
    if device is None or device.type not in ("cuda", "cpu"):
        raise ModelError(f"{requested!r} is not a device: use auto, cuda or cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ModelError("CUDA was requested but no CUDA GPU is available")
    return device


def load_model(path: str | Path, device: torch.device | str | None = None) -> RVCModel:
    path = Path(path)
    if not path.is_file():
        raise ModelError(f"model file not found: {path}")
    try:
        cpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises many different types for bad files
        raise ModelError(f"{path}: not a valid PyTorch checkpoint ({exc})") from None
    if not isinstance(cpt, dict) or "config" not in cpt or "weight" not in cpt:
        raise ModelError(f"{path}: not an RVC model (missing 'config' or 'weight')")

    config = list(cpt["config"])
    weights = cpt["weight"]
    version = cpt.get("version", "v1")
    use_f0 = bool(cpt.get("f0", 1))
    vocoder = cpt.get("vocoder", "HiFi-GAN")
    if vocoder not in SUPPORTED_VOCODERS:
        raise ModelError(f"{path}: unknown vocoder {vocoder!r}")
    n_speakers = weights["emb_g.weight"].shape[0]
    config[-3] = n_speakers  # same fix as Applio: trust the weights over the config

    net_g = Synthesizer(
        *config,
        use_f0=use_f0,
        text_enc_hidden_dim=768 if version == "v2" else 256,
        vocoder=vocoder,
    )
    del net_g.enc_q  # posterior encoder is only used for training
    result = net_g.load_state_dict(weights, strict=False)
    if result.missing_keys:  # strict=False would otherwise silently keep random weights
        shown = ", ".join(result.missing_keys[:5])
        raise ModelError(f"{path}: {len(result.missing_keys)} weights missing ({shown}...)")
    target = device if isinstance(device, torch.device) else pick_device(device)
    net_g = net_g.float().to(target)
    net_g.eval()
    return RVCModel(
        net_g=net_g,
        sample_rate=int(config[-1]),
        version=version,
        use_f0=use_f0,
        vocoder=vocoder,
        n_speakers=n_speakers,
    )
