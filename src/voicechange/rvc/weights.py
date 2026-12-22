"""Download the base weights RVC needs (ContentVec embedder, RMVPE pitch estimator).

They come from Applio's Hugging Face repo (ADR 0004), are checked against a
pinned SHA-256 and live in `models/`, which is never committed.

The two networks that training starts from have no pinned hash: no trustworthy source for
it was at hand (ADR 0008). They are checked against the hash that Hugging Face announces.
"""

from __future__ import annotations

import hashlib
import http.client
import re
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
    size: int | None = None  # None: not pinned
    sha256: str | None = None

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

TRAINING_WEIGHTS = [
    Weight("pretrained_v2/f0G48k.pth", "pretrained_v2/f0G48k.pth"),
    Weight("pretrained_v2/f0D48k.pth", "pretrained_v2/f0D48k.pth"),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(weight: Weight, path: Path) -> bool:
    if not path.is_file():
        return False
    if weight.sha256 is None:  # it was checked when it was downloaded
        return path.stat().st_size > 0
    if path.stat().st_size != weight.size:
        return False
    return sha256_of(path) == weight.sha256


class _LinkedHeaders(urllib.request.HTTPRedirectHandler):
    """Hugging Face announces the size and SHA-256 of a file in the redirect to it."""

    def __init__(self) -> None:
        self.sha256: str | None = None
        self.size: int | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        etag = (headers.get("X-Linked-Etag") or "").strip('"').lower()
        if re.fullmatch(r"[0-9a-f]{64}", etag):
            self.sha256 = etag
        size = headers.get("X-Linked-Size") or ""
        if size.isdigit():
            self.size = int(size)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(weight: Weight):
    """(response, size, sha256): what is pinned or, if nothing is, what the server announces."""
    if weight.sha256 is not None:
        return urllib.request.urlopen(weight.url, timeout=60), weight.size, weight.sha256
    linked = _LinkedHeaders()
    response = urllib.request.build_opener(linked).open(weight.url, timeout=60)
    length = response.headers.get("Content-Length") or ""
    size = linked.size if linked.size is not None else int(length) if length.isdigit() else None
    return response, size, linked.sha256


def download(
    weight: Weight,
    models_dir: Path = MODELS_DIR,
    progress: Callable[[int, int], None] | None = None,
    notify: Callable[[str], None] | None = None,
) -> Path:
    """Download one weight unless a valid copy exists. Returns its local path.

    `notify` gets how a file without a pinned hash was checked.
    """
    dest = models_dir / weight.local
    if is_valid(weight, dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    done = 0
    try:
        response, size, sha256 = _open(weight)
        with response, part.open("wb") as f:
            if size is None and sha256 is None:
                raise WeightsError(
                    f"{weight.remote}: the server gives neither a size nor a hash to check it"
                )
            while chunk := response.read(CHUNK):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress and size:
                    progress(done, size)
    except (OSError, http.client.HTTPException) as exc:
        part.unlink(missing_ok=True)
        raise WeightsError(f"could not download {weight.url}: {exc}") from None
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    got = digest.hexdigest()
    if (size is not None and done != size) or (sha256 is not None and got != sha256):
        part.unlink(missing_ok=True)
        raise WeightsError(f"{weight.remote}: downloaded file does not match the expected checksum")
    part.replace(dest)
    if notify and weight.sha256 is None:
        checked = (
            "matches the SHA-256 that the server announces"
            if sha256 is not None
            else "only the size could be checked, the server gave no hash"
        )
        notify(f"{checked}. SHA-256: {got}")
    return dest


def missing(models_dir: Path = MODELS_DIR, weights: list[Weight] | None = None) -> list[Weight]:
    """Those of `weights` (the ones to convert, if not given) that are absent or corrupt."""
    weights = WEIGHTS if weights is None else weights
    return [w for w in weights if not is_valid(w, models_dir / w.local)]
