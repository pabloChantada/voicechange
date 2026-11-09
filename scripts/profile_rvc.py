"""Find out where the time of one real-time RVC chunk goes on this machine.

    uv run python scripts/profile_rvc.py models/<voice>.pth [--index X.index]

Prints (1) the cost of launching a tiny GPU operation, (2) the time of every
sub-stage of a chunk, (3) the total with a few candidate optimizations and
(4) the slowest operations. Diagnostic only: nothing here is used by the app.
"""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parametrize

from voicechange.bench import synthetic_voice
from voicechange.effects.base import SAMPLERATE
from voicechange.rvc.converter import VoiceConverter, resample
from voicechange.rvc.features import FEATURE_RATE
from voicechange.rvc.realtime import STAGES, StreamingConverter, StreamParams

RUNS = 20
WARMUP = 5


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, fn, runs: int = RUNS, warmup: int = WARMUP) -> float:
    """Mean milliseconds of `fn()`, waiting for the GPU to finish."""
    for _ in range(warmup):
        fn()
    sync(device)
    start = time.perf_counter()
    for _ in range(runs):
        fn()
    sync(device)
    return 1000 * (time.perf_counter() - start) / runs


def environment(device: torch.device) -> None:
    print(f"Python {platform.python_version()}, {platform.platform()}")
    print(f"CPU: {platform.processor()}, torch threads {torch.get_num_threads()}")
    print(f"torch {torch.__version__}, device {device}")
    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(device)}, CUDA {torch.version.cuda}, "
            f"cuDNN {torch.backends.cudnn.version()}, "
            f"cudnn.benchmark={torch.backends.cudnn.benchmark}"
        )


def op_overhead(device: torch.device) -> None:
    """How long launching one small operation takes: the floor for any model."""
    x = torch.zeros(8, device=device)

    def adds():
        y = x
        for _ in range(1000):
            y = y + 1
        return y

    conv = torch.nn.Conv1d(64, 64, 3, padding=1).to(device)
    signal = torch.zeros(1, 64, 200, device=device)

    def convs():
        y = signal
        for _ in range(200):
            y = conv(y)
        return y

    print(f"Tiny add:    {timed(device, adds, 5, 2):6.1f} us each")
    print(f"Small conv1d:{5 * timed(device, convs, 5, 2):6.1f} us each")


def substages(sc: StreamingConverter) -> None:
    vc = sc.vc
    dev = vc.device
    net_g = vc.model.net_g
    rmvpe = vc.pitch_estimator.predictor
    x16 = resample(sc.window.astype(np.float64), SAMPLERATE, FEATURE_RATE)
    x32 = x16.astype(np.float32)
    rows: list[tuple[str, float]] = []

    def row(name: str, fn):
        rows.append((name, timed(dev, fn)))
        return fn()

    row("resample 48k->16k (CPU)", lambda: resample(sc.window.astype(np.float64), 48000, 16000))
    audio_t = torch.from_numpy(x32).to(dev).unsqueeze(0)
    mel = row("f0: mel spectrogram", lambda: rmvpe.mel_extractor(audio_t, center=True))
    hidden = row("f0: RMVPE network", lambda: rmvpe.mel2hidden(mel))
    hidden_np = row("f0: copy to CPU", lambda: hidden.squeeze(0).cpu().numpy())
    row("f0: decode (CPU)", lambda: rmvpe.decode(hidden_np, thred=0.03))
    pitch, pitchf = vc._f0(x16, 0.0)

    feats = row("features: ContentVec", lambda: vc.embedder(x16, vc.model.version))
    if vc.index is not None:
        row("features: index search (CPU)", lambda: vc.index.blend(feats, 0.75))
    row(
        "features: all of _prepare",
        lambda: vc._prepare(x16, pitch, pitchf, sc.conversion, sc.frames),
    )
    feats, pitch, pitchf = vc._prepare(x16, pitch, pitchf, sc.conversion, sc.frames)

    sid = torch.zeros(1, dtype=torch.long, device=dev)
    lengths = torch.tensor([feats.shape[1]], device=dev)
    skip = sc.stream.extra_frames
    row("synthesis: text encoder", lambda: net_g.enc_p(feats, pitch, lengths))
    latent = row(
        "synthesis: encoder + flow",
        lambda: net_g.infer_latent(feats, lengths, pitch, pitchf, sid, skip_head=skip),
    )
    z, nsff0, g = latent[0], latent[1], latent[2]
    out = row("synthesis: decoder (vocoder)", lambda: net_g.dec(z, nsff0, g=g))
    y = row("synthesis: copy to CPU", lambda: out[0, 0].float().cpu().numpy())
    row("resample out (CPU)", lambda: resample(y, vc.model.sample_rate, SAMPLERATE))

    for name, ms in rows:
        print(f"  {name:32s} {ms:7.2f} ms")


def chunk_time(sc: StreamingConverter, fp16: bool = False) -> str:
    dev = sc.vc.device

    def run():
        with torch.autocast(dev.type, dtype=torch.float16, enabled=fp16):
            return sc._synthesize()

    try:
        for _ in range(WARMUP):
            run()
        sc.stage_s[:] = 0
        total = timed(dev, run, warmup=0)
    except Exception as exc:  # a variant may simply not work: report it and go on
        return f"failed ({type(exc).__name__}: {exc})"
    per_stage = zip(STAGES, sc.stage_s, strict=True)
    stages = ", ".join(f"{n} {1000 * s / RUNS:.1f}" for n, s in per_stage)
    return f"{total:6.1f} ms  ({stages})"


def remove_weight_norm(module: torch.nn.Module) -> int:
    """Bake the weight-norm parametrizations into plain weights. Same output."""
    count = 0
    for m in module.modules():
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
            count += 1
    return count


def variants(sc: StreamingConverter) -> None:
    print(f"  baseline                 {chunk_time(sc)}")
    torch.backends.cudnn.benchmark = True
    print(f"  cudnn.benchmark          {chunk_time(sc)}")
    torch.backends.cudnn.benchmark = False
    print(f"  fp16 autocast            {chunk_time(sc, fp16=True)}")
    removed = remove_weight_norm(sc.vc.model.net_g)
    print(f"  weight norm removed x{removed:<3d} {chunk_time(sc)}")
    torch.backends.cudnn.benchmark = True
    print(f"  + cudnn.benchmark        {chunk_time(sc)}")
    print(f"  + fp16 autocast          {chunk_time(sc, fp16=True)}")
    torch.backends.cudnn.benchmark = False
    sc.warmup(graphs=True)  # what the app does (rvc/cudagraph.py)
    print(f"  {sc.graph_status()}")
    print(f"  CUDA graphs              {chunk_time(sc)}")


def slowest_ops(sc: StreamingConverter) -> None:
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if sc.vc.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        for _ in range(3):
            sc._synthesize()
        sync(sc.vc.device)
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    index = args.index
    if index is None:
        found = sorted(args.model.parent.glob("*.index"))
        index = found[0] if len(found) == 1 else None

    vc = VoiceConverter.from_files(args.model, index, device=args.device)
    sc = StreamingConverter(vc, stream=StreamParams(gate_db=-200))
    sc.window[:] = synthetic_voice(len(sc.window) / SAMPLERATE + 0.1)[: len(sc.window), 0]

    with torch.inference_mode():
        print("== Environment ==")
        environment(vc.device)
        sc.warmup(graphs=False)
        sc.window[:] = synthetic_voice(len(sc.window) / SAMPLERATE + 0.1)[: len(sc.window), 0]
        print("\n== Cost of launching one small operation ==")
        op_overhead(vc.device)
        print("\n== Sub-stages of one chunk (mean of 20) ==")
        substages(sc)
        print("\n== Slowest operations (3 chunks) ==")
        slowest_ops(sc)
        print("\n== Whole chunk with candidate optimizations ==")
        variants(sc)


if __name__ == "__main__":
    main()
