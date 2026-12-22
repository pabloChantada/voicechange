"""Group the slices in batches, as Applio's rvc/train/data_utils.py does."""

from __future__ import annotations

import torch

from voicechange.rvc.training.config import Hyper
from voicechange.rvc.training.features import MAX_FRAMES, Item
from voicechange.rvc.vendor.train.mel_processing import spectrogram_torch


def epoch_batches(
    lengths: list[int], batch_size: int, epoch: int, min_frames: int
) -> list[list[int]]:
    """Indices of each batch of `epoch`, always the same for the same arguments.

    Slices of similar length go together (`DistributedBucketSampler`); in every group some
    are repeated until the last batch is full. Lengths are frames, `min_frames` or more.
    """
    bounds = [b for b in range(100, MAX_FRAMES + 1, 100) if b >= min_frames]
    groups: dict[int, list[int]] = {}
    for i, length in enumerate(lengths):
        groups.setdefault(next(b for b in bounds if length <= b), []).append(i)
    buckets = [groups[b] for b in sorted(groups)]

    g = torch.Generator()
    g.manual_seed(epoch)
    orders = [torch.randperm(len(bucket), generator=g).tolist() for bucket in buckets]
    batches = []
    for bucket, order in zip(buckets, orders, strict=True):
        missing = -len(bucket) % batch_size
        order = order + order * (missing // len(bucket)) + order[: missing % len(bucket)]
        for j in range(0, len(order), batch_size):
            batches.append([bucket[k] for k in order[j : j + batch_size]])
    return [batches[i] for i in torch.randperm(len(batches), generator=g).tolist()]


def collate(items: list[Item], hyper: Hyper, device: torch.device) -> tuple[torch.Tensor, ...]:
    """(phone, lengths, pitch, pitchf, spec, lengths, wave, wave lengths, sid), zero padded."""
    order = torch.sort(torch.LongTensor([i.frames for i in items]), dim=0, descending=True)[1]
    items = [items[i] for i in order.tolist()]
    b, frames = len(items), items[0].frames
    phone = torch.zeros(b, frames, items[0].phone.shape[1], device=device)
    pitch = torch.zeros(b, frames, dtype=torch.long, device=device)
    pitchf = torch.zeros(b, frames, device=device)
    spec = torch.zeros(b, hyper.filter_length // 2 + 1, frames, device=device)
    wave = torch.zeros(b, 1, frames * hyper.hop_length, device=device)
    lengths = torch.LongTensor([i.frames for i in items]).to(device)
    for row, item in enumerate(items):
        n = item.frames
        audio = item.audio.to(device)
        phone[row, :n] = item.phone.to(device)
        pitch[row, :n] = item.pitch.to(device)
        pitchf[row, :n] = item.pitchf.to(device)
        # Of the whole slice, before cutting it: the last frames see what follows them.
        whole = spectrogram_torch(
            audio[None], hyper.filter_length, hyper.hop_length, hyper.win_length, center=False
        )
        spec[row, :, :n] = whole[0, :, :n]
        wave[row, 0, : n * hyper.hop_length] = audio[: n * hyper.hop_length]
    sid = torch.zeros(b, dtype=torch.long, device=device)
    return phone, lengths, pitch, pitchf, spec, lengths, wave, lengths * hyper.hop_length, sid
