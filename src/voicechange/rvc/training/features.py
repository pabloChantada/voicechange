"""What the model learns from: audio, content features and pitch of each slice.

Follows Applio's rvc/train/extract/extract.py and `get_audio_text_pair` in data_utils.py.
"""

from __future__ import annotations

import gc
import hashlib
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from voicechange.rvc.converter import Embedder, PitchEstimator, coarse_f0, resample
from voicechange.rvc.features import FEATURE_RATE, ContentVec, Rmvpe
from voicechange.rvc.training.clips import Clips
from voicechange.rvc.training.config import Hyper, Stopped, TrainingError
from voicechange.rvc.training.files import write_atomic

CACHE_VERSION = 1  # change it when the features of the same audio change
MAX_FRAMES = 900  # Applio's limit
SILENCES, SILENCE_S = 2, 3.0  # Applio's "mute" files: teach the model to be silent

Extractors = Callable[[torch.device], tuple[Embedder, PitchEstimator]]


@dataclass(frozen=True)
class Item:
    audio: torch.Tensor  # (samples,) at 48 kHz
    phone: torch.Tensor  # (frames, 768)
    pitch: torch.Tensor  # (frames,) coarse, 1-255
    pitchf: torch.Tensor  # (frames,) Hz, 0 = unvoiced

    @property
    def frames(self) -> int:
        return len(self.phone)


@dataclass(frozen=True)
class Dataset:
    items: list[Item]  # includes the silences
    reference: Item
    vectors: np.ndarray  # content features (n, 768) for the index, without silences
    fingerprint: str
    seconds: float


def rvc_extractors(device: torch.device, models_dir: Path) -> tuple[Embedder, PitchEstimator]:
    return ContentVec(device, models_dir), Rmvpe(device, models_dir)


def free_memory(device: torch.device) -> None:
    """Give back to the GPU what nothing uses now."""
    gc.collect()  # networks have cycles: without this their memory would stay taken
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _key(audio: np.ndarray) -> str:
    return hashlib.sha256(audio.tobytes()).hexdigest()


def _load(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            phone, f0 = data["phone"], data["f0"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None  # absent or damaged
    if phone.ndim != 2 or f0.ndim != 1 or not (np.isfinite(phone).all() and np.isfinite(f0).all()):
        return None
    return phone, f0


def make_item(audio: np.ndarray, phone: np.ndarray, f0: np.ndarray, hyper: Hyper) -> Item:
    """Align the 20 ms content features with the 10 ms pitch and spectrogram frames."""
    phone = np.repeat(phone, 2, axis=0)
    n = min(len(phone), MAX_FRAMES, len(f0), len(audio) // hyper.hop_length)
    f0 = f0[:n].astype(np.float32)
    return Item(
        audio=torch.from_numpy(audio),
        phone=torch.from_numpy(phone[:n].astype(np.float32)),
        pitch=torch.from_numpy(coarse_f0(f0.astype(np.float64))),
        pitchf=torch.from_numpy(f0),
    )


def build_dataset(
    clips: Clips,
    cache: Path,
    hyper: Hyper,
    device: torch.device,
    make_extractors: Extractors,
    notify: Callable[[str], None],
    progress: Callable[[int, int], None],
    should_stop: Callable[[], bool],
) -> Dataset:
    """Extract the features, or take them from `cache`: an interrupted run goes on there."""
    silence = np.zeros(int(SILENCE_S * hyper.sample_rate), np.float32)
    audios = [*clips.slices, silence, clips.reference]
    paths = [cache / f"v{CACHE_VERSION}-{_key(a)}.npz" for a in audios]
    found = [_load(p) for p in paths]
    todo = [i for i, f in enumerate(found) if f is None]
    if todo:
        notify(f"Analyzing {len(todo)} pieces of audio...")
        embedder, pitch_estimator = make_extractors(device)
        for done, i in enumerate(todo):
            if should_stop():
                raise Stopped
            progress(done, len(todo))
            audio16k = resample(audios[i].astype(np.float64), hyper.sample_rate, FEATURE_RATE)
            audio16k = audio16k.astype(np.float32)
            phone = embedder(audio16k, "v2")[0].float().cpu().numpy()
            f0 = np.asarray(pitch_estimator(audio16k), dtype=np.float32)
            if not (np.isfinite(phone).all() and np.isfinite(f0).all()):
                raise TrainingError("the analysis of the audio gave invalid numbers")
            found[i] = (phone, f0)
            try:
                write_atomic(
                    paths[i], lambda f, phone=phone, f0=f0: np.savez(f, phone=phone, f0=f0)
                )
            except OSError as exc:
                raise TrainingError(f"cannot write {paths[i]}: {exc}") from exc
        progress(len(todo), len(todo))
        del embedder, pitch_estimator
        free_memory(device)

    *voiced, (mute_phone, mute_f0), reference = found
    items, too_short = [], 0
    for audio, (phone, f0) in zip(clips.slices, voiced, strict=True):
        item = make_item(audio, phone, f0, hyper)
        if item.frames < hyper.segment_frames:
            too_short += 1
        else:
            items.append(item)
    if too_short:
        notify(f"{too_short} pieces are too short to train with and are left out.")
    if not items:
        raise TrainingError("no piece of audio is long enough to train with")
    mute = make_item(silence, mute_phone, np.zeros_like(mute_f0), hyper)
    digest = hashlib.sha256()
    for path in paths[:-1]:
        digest.update(path.name.encode())
    return Dataset(
        items=[*items, *[mute] * SILENCES],
        reference=make_item(clips.reference, *reference, hyper),
        vectors=np.concatenate([phone for phone, _ in voiced]).astype(np.float32),
        fingerprint=digest.hexdigest(),
        seconds=clips.seconds,
    )
