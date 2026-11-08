"""Download the base weights RVC needs (ContentVec embedder, RMVPE pitch estimator).

They come from Applio's Hugging Face repo (ADR 0004), are checked against a
pinned SHA-256 and live in `models/`, which is never committed.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
BASE_URL = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources"
CHUNK = 1 << 20


class WeightsError(RuntimeError):
    """A download failed or a file does not match its checksum."""


@dataclass(frozen=True)
class Weight:
    remote: str  # path under BASE_URL
    local: str  # path under the models dir
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.remote}"


WEIGHTS = [
    Weight(
        "embedders/contentvec/config.json",
        "embedders/contentvec/config.json",
        1388,
        "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b",
    ),
    Weight(
        "embedders/contentvec/pytorch_model.bin",
        "embedders/contentvec/pytorch_model.bin",
        378_342_945,
        "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e",
    ),
    Weight(
        "predictors/rmvpe.pt",
        "predictors/rmvpe.pt",
        181_184_272,
        "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
    ),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(weight: Weight, path: Path) -> bool:
    if not path.is_file() or path.stat().st_size != weight.size:
        return False
    return sha256_of(path) == weight.sha256


def download(
    weight: Weight,
    models_dir: Path = MODELS_DIR,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Download one weight unless a valid copy exists. Returns its local path."""
    dest = models_dir / weight.local
    if is_valid(weight, dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(weight.url, timeout=60) as response, part.open("wb") as f:
            while chunk := response.read(CHUNK):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, weight.size)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise WeightsError(f"could not download {weight.url}: {exc}") from None

    if done != weight.size or digest.hexdigest() != weight.sha256:
        part.unlink(missing_ok=True)
        raise WeightsError(f"{weight.remote}: downloaded file does not match the expected checksum")
    part.replace(dest)
    return dest


def missing(models_dir: Path = MODELS_DIR) -> list[Weight]:
    return [w for w in WEIGHTS if not is_valid(w, models_dir / w.local)]
