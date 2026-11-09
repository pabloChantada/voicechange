"""Feature extractors RVC needs: ContentVec (what is said) and RMVPE (pitch).

Both work on 16 kHz mono audio with a 160-sample hop (100 frames per second).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from voicechange.rvc.cudagraph import Graphed
from voicechange.rvc.weights import MODELS_DIR

FEATURE_RATE = 16_000
HOP = 160


class WeightsMissingError(FileNotFoundError):
    """Base weights are not downloaded. Run `voicechange rvc download`."""


def _require(path: Path) -> Path:
    if not path.exists():
        raise WeightsMissingError(f"{path} not found. Run `voicechange rvc download` first.")
    return path


class ContentVec:
    """HuBERT-style content encoder. `__call__(audio16k) -> (1, frames, 768)` features.

    Frames are 20 ms (320 samples); the pipeline upsamples them x2 to match the f0 hop.
    """

    def __init__(self, device: torch.device, models_dir: Path = MODELS_DIR) -> None:
        from transformers import HubertModel
        from transformers.utils import logging as hf_logging

        class HubertModelWithFinalProj(HubertModel):
            def __init__(self, config):
                super().__init__(config)
                # Projection to 256 dims, only used by v1 models.
                self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

        path = _require(models_dir / "embedders" / "contentvec")
        _require(path / "pytorch_model.bin")
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = HubertModelWithFinalProj.from_pretrained(str(path))
        self.model = self.model.float().to(device).eval()
        self.device = device
        self.graphed = Graphed(lambda x: self.model(x)["last_hidden_state"], "features")

    @torch.no_grad()
    def __call__(self, audio: np.ndarray, version: str = "v2") -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).view(1, -1)
        feats = self.graphed(x.to(self.device))
        if version == "v1":
            feats = self.model.final_proj(feats[0]).unsqueeze(0)
        return feats


class Rmvpe:
    """Pitch estimator for voice: `__call__(audio16k)` -> f0 in Hz every 10 ms, 0 = unvoiced."""

    def __init__(self, device: torch.device, models_dir: Path = MODELS_DIR) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            from voicechange.rvc.vendor.predictors.RMVPE import RMVPE0Predictor

        path = _require(models_dir / "predictors" / "rmvpe.pt")
        logging.getLogger("librosa").setLevel(logging.ERROR)
        self.predictor = RMVPE0Predictor(str(path), device=str(device))
        # The predictor calls `self.model(mel)`: route that call through a graph.
        self.graphed = Graphed(self.predictor.model, "f0")
        self.predictor.model = self.graphed

    def __call__(self, audio: np.ndarray, threshold: float = 0.03) -> np.ndarray:
        return self.predictor.infer_from_audio(audio.astype(np.float32), thred=threshold)
