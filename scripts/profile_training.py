"""Why a training step takes what it takes: seconds and GPU memory with several settings.

    uv run python scripts/profile_training.py

Real-size networks with random weights and audio: it needs no clips or downloads, and
saves nothing. Close `voicechange train` first. It takes about 3 minutes on a GPU.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time

import torch

from voicechange.rvc.training.batches import collate
from voicechange.rvc.training.config import Hyper
from voicechange.rvc.training.features import Item
from voicechange.rvc.training.trainer import Trainer, make_discriminator, make_generator

FULL = 298  # frames of a slice of 3 s
# (name, precision, cudnn.benchmark, frames of each step). Without benchmark first: what it
# finds stays for the rest of the program.
CASES = [
    ("bf16", "bf16", False, [FULL]),
    ("bf16, lengths change", "bf16", False, [140, 170, 200, 230, 260]),
    ("fp32", "fp32", False, [FULL]),
    ("bf16 + benchmark", "bf16", True, [FULL]),
    ("bf16 + benchmark, lengths change (voicechange train)", "bf16", True, [150, 180, 210, 240]),
]


def make_item(frames: int) -> Item:
    return Item(
        audio=0.1 * torch.randn(frames * 480),
        phone=torch.randn(frames, 768),
        pitch=torch.randint(1, 255, (frames,)),
        pitchf=torch.full((frames,), 200.0),
    )


def gb(size: int) -> float:
    return size / 2**30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8, help="measured steps per case, at most")
    parser.add_argument("--max-seconds", type=float, default=30, help="per case")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device, hyper = torch.device(args.device), Hyper()
    cuda = device.type == "cuda"
    print(f"torch {torch.__version__}, batches of {args.batch_size}")
    if cuda:
        torch.set_float32_matmul_precision("high")
        free, total = torch.cuda.mem_get_info(device)
        print(f"{torch.cuda.get_device_name(device)}: {gb(free):.1f} of {gb(total):.1f} GB free")

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    net_g, net_d = make_generator(hyper), make_discriminator()
    trainer = Trainer(net_g, net_d, [], hyper, args.batch_size, device)
    net_g.train()
    net_d.train()

    def step(frames: int) -> float:
        sync()
        start = time.perf_counter()
        items = [make_item(frames) for _ in range(args.batch_size)]
        trainer.train_step(collate(items, hyper, device))
        sync()
        return time.perf_counter() - start

    print(f"\n{'case':<54}{'first':>8}{'median':>8}{'worst':>8}{'peak GB':>9}{'taken GB':>9}")
    for name, precision, benchmark, lengths in CASES:
        if not cuda and precision == "bf16":
            continue
        trainer.bf16 = precision == "bf16"
        torch.backends.cudnn.benchmark = benchmark
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        first = step(lengths[0])
        times = []
        for i in range(args.steps):
            times.append(step(lengths[(i + 1) % len(lengths)]))
            if time.perf_counter() - started > args.max_seconds:
                break
        peak = gb(torch.cuda.max_memory_allocated(device)) if cuda else 0
        taken = gb(torch.cuda.max_memory_reserved(device)) if cuda else 0
        print(
            f"{name:<54}{first:>7.2f}s{statistics.median(times):>7.2f}s{max(times):>7.2f}s"
            f"{peak:>9.1f}{taken:>9.1f}",
            flush=True,
        )

    if cuda:
        from torch.profiler import ProfilerActivity, profile

        trainer.bf16, torch.backends.cudnn.benchmark = True, False
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            step(FULL)
        print("\nOne step (bf16), slowest operations on the GPU:")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
        free, _ = torch.cuda.mem_get_info(device)
        print(f"{gb(free):.1f} GB of GPU memory free at the end")


if __name__ == "__main__":
    main()
