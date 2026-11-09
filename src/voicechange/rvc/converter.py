"""Offline RVC voice conversion (adapted from Applio's rvc/infer/pipeline.py, MIT).

Input and output use the internal format: mono float32 at 48 kHz, shape (n, 1).
Inside: 48 kHz -> 16 kHz for ContentVec and RMVPE, the model synthesizes at its
own rate (32/40/48 kHz) and the result is resampled back to 48 kHz.

Long files are split at quiet points (as Applio does) so GPU memory stays bounded;
f0 is computed once for the whole file so pitch is continuous across splits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

from voicechange.effects.base import SAMPLERATE
from voicechange.rvc.cudagraph import Graphed
from voicechange.rvc.features import FEATURE_RATE, HOP, ContentVec, Rmvpe
from voicechange.rvc.model import RVCModel, load_model, pick_device
from voicechange.rvc.weights import MODELS_DIR

# Segmenting (seconds), Applio's values for GPUs with >= 6 GB.
PAD_S, QUERY_S, CENTER_S, MAX_S = 1, 6, 38, 41
F0_MIN, F0_MAX = 50.0, 1100.0
F0_MEL_MIN = 1127 * np.log(1 + F0_MIN / 700)
F0_MEL_MAX = 1127 * np.log(1 + F0_MAX / 700)
_HIGHPASS = signal.butter(5, 48, btype="high", fs=FEATURE_RATE)  # remove DC / rumble

Embedder = Callable[[np.ndarray, str], torch.Tensor]  # (audio16k, version) -> (1, frames, dim)
PitchEstimator = Callable[[np.ndarray], np.ndarray]  # audio16k -> f0 Hz per HOP


@dataclass(frozen=True)
class ConversionParams:
    pitch: float = 0.0  # semitones added to the input pitch
    index_rate: float = 0.75  # 0 = ignore .index, 1 = only features retrieved from it
    protect: float = 0.33  # < 0.5 keeps original features on unvoiced sounds (s, t, breaths)
    seed: int | None = 0  # the model adds random noise; fix it for reproducible output

    def __post_init__(self) -> None:
        if not -24 <= self.pitch <= 24:
            raise ValueError(f"pitch must be between -24 and 24 semitones, got {self.pitch}")
        if not 0 <= self.index_rate <= 1:
            raise ValueError(f"index_rate must be in [0, 1], got {self.index_rate}")
        if not 0 <= self.protect <= 0.5:
            raise ValueError(f"protect must be in [0, 0.5], got {self.protect}")


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return audio
    g = gcd(src, dst)
    return signal.resample_poly(audio, dst // g, src // g)


def coarse_f0(f0: np.ndarray) -> np.ndarray:
    """Quantize f0 (Hz) to the 1..255 mel buckets the model's pitch embedding expects."""
    f0_mel = 1127 * np.log(1 + f0 / 700)
    voiced = f0_mel > 0
    f0_mel[voiced] = (f0_mel[voiced] - F0_MEL_MIN) * 254 / (F0_MEL_MAX - F0_MEL_MIN) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    return np.rint(f0_mel).astype(np.int64)


class FeatureIndex:
    """FAISS index of the training features: pulls converted features towards the target voice."""

    def __init__(self, path: str | Path) -> None:
        import faiss

        self.index = faiss.read_index(str(path))
        self.features = self.index.reconstruct_n(0, self.index.ntotal)

    def blend(self, feats: torch.Tensor, rate: float) -> torch.Tensor:
        npy = feats[0].cpu().numpy()
        score, ix = self.index.search(npy, k=8)
        weight = np.square(1 / np.maximum(score, 1e-12))
        weight /= weight.sum(axis=1, keepdims=True)
        retrieved = np.sum(self.features[ix] * weight[..., None], axis=1).astype(np.float32)
        return torch.from_numpy(retrieved).unsqueeze(0).to(feats.device) * rate + (1 - rate) * feats


class VoiceConverter:
    """Keeps the model, embedder, pitch estimator and index loaded; converts many inputs."""

    def __init__(
        self,
        model: RVCModel,
        embedder: Embedder,
        pitch_estimator: PitchEstimator,
        index: FeatureIndex | None = None,
    ) -> None:
        if not model.use_f0:
            raise ValueError("models without pitch guidance are not supported")
        self.model = model
        self.embedder = embedder
        self.pitch_estimator = pitch_estimator
        self.index = index
        self.device = model.device
        self._sid = torch.zeros(1, dtype=torch.long, device=self.device)
        self._generator = Graphed(self._generate, "synthesis")

    @classmethod
    def from_files(
        cls,
        model_path: str | Path,
        index_path: str | Path | None = None,
        device: str | None = None,
        models_dir: Path = MODELS_DIR,
    ) -> VoiceConverter:
        dev = pick_device(device)
        model = load_model(model_path, dev)
        index = FeatureIndex(index_path) if index_path else None
        return cls(model, ContentVec(dev, models_dir), Rmvpe(dev, models_dir), index)

    # -- pipeline -----------------------------------------------------------------

    def _f0(self, audio16k: np.ndarray, pitch: float) -> tuple[torch.Tensor, torch.Tensor]:
        x = audio16k.astype(np.float32)
        scale = np.quantile(np.abs(x), 0.999)
        if scale > 0:
            x = x / scale
        f0 = np.asarray(self.pitch_estimator(x), dtype=np.float64)
        f0 = f0 * 2 ** (pitch / 12)
        coarse = torch.from_numpy(coarse_f0(f0.copy())).unsqueeze(0).to(self.device)
        fine = torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(self.device)
        return coarse, fine

    @torch.no_grad()
    def _prepare(
        self,
        audio16k: np.ndarray,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        params: ConversionParams,
        frames: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Content features aligned with the f0 frames: (feats, pitch, pitchf).

        `frames=None` trims everything to the shortest (offline). With `frames`, the
        features are padded by repeating the last one, so the newest audio of a
        real-time window is not dropped (ContentVec returns ~1 frame less).
        """
        feats = self.embedder(audio16k, self.model.version)
        feats0 = feats.clone()
        if self.index is not None and params.index_rate > 0:
            feats = self.index.blend(feats, params.index_rate)
        # ContentVec frames are 20 ms, f0 frames 10 ms: upsample features x2.
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if frames is None:
            p_len = min(len(audio16k) // HOP, feats.shape[1], pitch.shape[1])
        else:
            p_len = frames
            missing = p_len - feats.shape[1]
            if missing > 0:
                feats = torch.cat([feats, feats[:, -1:].expand(-1, missing, -1)], dim=1)
                feats0 = torch.cat([feats0, feats0[:, -1:].expand(-1, missing, -1)], dim=1)
        feats, feats0 = feats[:, :p_len], feats0[:, :p_len]
        pitch, pitchf = pitch[:, :p_len], pitchf[:, :p_len]
        if params.protect < 0.5:
            # Unvoiced frames (f0 = 0): keep mostly the original features so consonants
            # and breaths are not smeared by the index.
            mask = torch.where(pitchf > 0, 1.0, params.protect).unsqueeze(-1)
            feats = feats * mask + feats0 * (1 - mask)
        return feats.float(), pitch, pitchf

    @torch.no_grad()
    def _synthesize(
        self,
        feats: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        skip_head: int | None = None,
    ) -> np.ndarray:
        """Run the generator. `skip_head` frames give context but are not synthesized."""
        out = self._generator(feats, pitch, pitchf, skip_head=skip_head)
        return out[0, 0].float().cpu().numpy()

    def _generate(
        self,
        feats: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        skip_head: int | None = None,
    ) -> torch.Tensor:
        lengths = torch.full((1,), feats.shape[1], dtype=torch.long, device=feats.device)
        net_g = self.model.net_g
        return net_g.infer(feats, lengths, pitch, pitchf, self._sid, skip_head=skip_head)[0]

    @property
    def graphed(self) -> list[Graphed]:
        """The networks that can run as CUDA graphs: f0, features, synthesis."""
        parts = [getattr(x, "graphed", None) for x in (self.pitch_estimator, self.embedder)]
        return [g for g in (*parts, self._generator) if g is not None]

    def _convert_segment(
        self,
        audio16k: np.ndarray,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        params: ConversionParams,
    ) -> np.ndarray:
        return self._synthesize(*self._prepare(audio16k, pitch, pitchf, params))

    def _split_points(self, audio16k: np.ndarray) -> list[int]:
        """Cut points near every CENTER_S seconds, at the quietest spot within ±QUERY_S."""
        t_center, t_query, t_max = (FEATURE_RATE * s for s in (CENTER_S, QUERY_S, MAX_S))
        if len(audio16k) + HOP <= t_max:
            return []
        padded = np.pad(audio16k, (HOP // 2, HOP // 2), mode="reflect")
        # Moving sum over one hop: a smoothed envelope to find silence.
        envelope = np.abs(np.convolve(padded, np.ones(HOP), mode="valid")[: len(audio16k)])
        points = []
        for t in range(t_center, len(audio16k), t_center):
            window = envelope[t - t_query : t + t_query]
            points.append(t - t_query + int(np.argmin(window)))
        return points

    def convert(self, audio: np.ndarray, params: ConversionParams | None = None) -> np.ndarray:
        """Convert 48 kHz (n, 1) float32 audio. Returns the same shape and rate."""
        params = params or ConversionParams()
        n = len(audio)
        if n == 0:
            return audio.copy()
        if params.seed is not None:
            torch.manual_seed(params.seed)

        x = resample(audio[:, 0].astype(np.float64), SAMPLERATE, FEATURE_RATE)
        x = signal.filtfilt(*_HIGHPASS, x)
        t_pad = FEATURE_RATE * PAD_S
        tgt_sr = self.model.sample_rate
        t_pad_tgt = tgt_sr * PAD_S
        points = self._split_points(x)
        x_pad = np.pad(x, (t_pad, t_pad), mode="reflect")
        p_total = len(x_pad) // HOP
        pitch, pitchf = self._f0(x_pad, params.pitch)
        pitch, pitchf = pitch[:, :p_total], pitchf[:, :p_total]

        pieces = []
        start = 0
        for t in points:
            t = t // HOP * HOP
            seg = x_pad[start : t + 2 * t_pad + HOP]
            frames = slice(start // HOP, (t + 2 * t_pad) // HOP)
            out = self._convert_segment(seg, pitch[:, frames], pitchf[:, frames], params)
            pieces.append(out[t_pad_tgt:-t_pad_tgt])
            start = t
        frames = slice(start // HOP, None)
        out = self._convert_segment(x_pad[start:], pitch[:, frames], pitchf[:, frames], params)
        pieces.append(out[t_pad_tgt:-t_pad_tgt])

        y = resample(np.concatenate(pieces), tgt_sr, SAMPLERATE)
        y = np.pad(y, (0, max(0, n - len(y))))[:n]  # same length as the input
        peak = np.abs(y).max() / 0.99
        if peak > 1:
            y = y / peak
        return y.astype(np.float32).reshape(-1, 1)
