"""The files that voicechange and Applio load: the model (.pth) and the index.

Follow Applio's rvc/train/process/extract_model.py and extract_index.py.
"""

from __future__ import annotations

import datetime
import hashlib
import io
from collections import OrderedDict

import numpy as np
import torch

from voicechange.rvc.training.config import Hyper

KMEANS_ABOVE, KMEANS_CLUSTERS = 200_000, 10_000


def model_bytes(
    net_g: torch.nn.Module, hyper: Hyper, name: str, epoch: int, step: int, seconds: float
) -> bytes:
    """The voice as Applio exports it: half precision, without the posterior encoder."""
    m, sr, version = hyper.model, hyper.sample_rate, "v2"
    weight = {}
    for key, value in net_g.state_dict().items():
        if "enc_q" not in key:
            key = key.replace(".parametrizations.weight.original1", ".weight_v")
            key = key.replace(".parametrizations.weight.original0", ".weight_g")
            weight[key] = value.detach().half().cpu()
    config = [
        hyper.filter_length // 2 + 1,
        32,
        m["inter_channels"],
        m["hidden_channels"],
        m["filter_channels"],
        m["n_heads"],
        m["n_layers"],
        m["kernel_size"],
        m["p_dropout"],
        m["resblock"],
        m["resblock_kernel_sizes"],
        m["resblock_dilation_sizes"],
        m["upsample_rates"],
        m["upsample_initial_channel"],
        m["upsample_kernel_sizes"],
        m["spk_embed_dim"],
        m["gin_channels"],
        sr,
    ]
    whole = int(seconds)
    opt = OrderedDict(
        weight=weight,
        config=config,
        epoch=epoch,
        step=step,
        sr=sr,
        f0=True,
        version=version,
        creation_date=datetime.datetime.now().isoformat(),
        model_hash=hashlib.sha256(
            f"{name}-{epoch}-{step}-{sr}-{version}-{config}".encode()
        ).hexdigest(),
        dataset_length=f"{whole // 3600:02}:{whole % 3600 // 60:02}:{whole % 60:02}",
        model_name=name,
        author=None,
        embedder_model="contentvec",
        speakers_id=1,
        vocoder="HiFi-GAN",
    )
    buffer = io.BytesIO()
    torch.save(opt, buffer)
    return buffer.getvalue()


def index_bytes(vectors: np.ndarray) -> bytes:
    """FAISS index of the content features. The same features always give the same index."""
    import faiss

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    vectors = vectors[np.random.default_rng(0).permutation(len(vectors))]
    dim = vectors.shape[1]
    if len(vectors) > KMEANS_ABOVE:
        kmeans = faiss.Kmeans(dim, KMEANS_CLUSTERS, niter=20, seed=0)
        kmeans.train(vectors)
        vectors = np.ascontiguousarray(kmeans.centroids, dtype=np.float32)
    n = len(vectors)
    if n < 39:
        index = faiss.IndexFlatL2(dim)
    else:
        index = faiss.index_factory(dim, f"IVF{max(1, min(int(16 * np.sqrt(n)), n // 39))},Flat")
        faiss.extract_index_ivf(index).nprobe = 1
        index.train(vectors)
    index.add(vectors)
    return faiss.serialize_index(index).tobytes()
