"""Check that `voicechange train` computes the same as Applio, running Applio's own code.

    git clone https://github.com/IAHispano/Applio PATH
    git -C PATH checkout 6d5d9511b7e719b1f613362bc767e841ad72fa72
    uv run python scripts/compare_applio_training.py --applio PATH

Both cut the same audio, group it in the same batches and train the same networks (a tiny
generator and the real discriminator) for a few steps on the CPU in fp32. The functions of
Applio's scripts are taken from their source, because importing them starts the script; what
they use to draw, log and save is replaced by stubs. Takes about a minute.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import os
import sys
import tempfile
import types
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from training_fakes import HYPER, CountingEmbedder, write_clips

from voicechange.rvc.training.clips import load_clips
from voicechange.rvc.training.config import Hyper
from voicechange.rvc.training.export import model_bytes
from voicechange.rvc.training.features import build_dataset
from voicechange.rvc.training.trainer import LOSSES, Trainer, make_discriminator, make_generator

EPOCHS, BATCH_SIZE, SR = 2, 2, 48_000
CPU = torch.device("cpu")


class VariedPitch:
    """A pitch that moves over the whole range, with unvoiced parts."""

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        n = len(audio) // 160 + 1
        f0 = 60 * 2 ** (4 * np.abs(np.sin(np.arange(n) / 40)))
        return np.where(np.arange(n) % 50 < 10, 0.0, f0)


def take(path: Path, names: set[str], namespace: dict) -> None:
    """Define in `namespace` only those functions, classes and constants of a script."""
    body = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
        if getattr(node, "name", None) in names or names & set(targets):
            body.append(node)
    exec(compile(ast.Module(body, type_ignores=[]), str(path), "exec"), namespace)


def stub_modules() -> None:
    for name in ("matplotlib", "matplotlib.pyplot", "torchaudio"):
        sys.modules.setdefault(name, types.ModuleType(name))


class Report:
    def __init__(self) -> None:
        self.failed = False

    def check(self, what: str, difference: float, limit: float) -> None:
        ok = difference <= limit
        self.failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} {what}: {difference:.3g} (limit {limit:g})")


def applio_slices(applio: Path, clips_dir: Path, work: Path) -> list[np.ndarray]:
    from scipy.io import wavfile

    class NoSlicer:  # it removes silences; our clips have none left
        def __init__(self, **options) -> None: ...

        def slice(self, audio):
            return [audio]

    ns = {
        "np": np, "os": os, "signal": signal, "wavfile": wavfile, "Slicer": NoSlicer,
        "load_audio_ta": lambda path, sr: sf.read(path, dtype="float32")[0],
        "librosa": types.SimpleNamespace(get_duration=lambda y, sr: len(y) / sr),
    }  # fmt: skip
    names = {"PreProcess", "OVERLAP", "PERCENTAGE", "MAX_AMPLITUDE", "ALPHA", "HIGH_PASS_CUTOFF"}
    take(applio / "rvc/train/preprocess/preprocess.py", names, ns)
    pre = ns["PreProcess"](SR, str(work / "pre"))
    slices = []
    for i, path in enumerate(sorted(clips_dir.iterdir())):
        pre.process_audio(str(path), i, 0, "Automatic", False, 3.0, 0.3, "post")
        made = (work / "pre/sliced_audios").glob(f"0_{i}_*.wav")
        for wav in sorted(made, key=lambda p: int(p.stem.split("_")[2])):
            slices.append(sf.read(wav, dtype="float32")[0])
    return slices


def applio_coarse(applio: Path, f0: np.ndarray) -> np.ndarray:
    ns = {"np": np, "torch": torch}
    take(applio / "rvc/train/extract/extract.py", {"FeatureInput"}, ns)
    features = object.__new__(ns["FeatureInput"])
    features.f0_bin, features.f0_min, features.f0_max = 256, 50.0, 1100.0
    features.f0_mel_min = 1127 * np.log(1 + features.f0_min / 700)
    features.f0_mel_max = 1127 * np.log(1 + features.f0_max / 700)
    return features.coarse_f0(f0)


def applio_config(hyper: Hyper):
    from rvc.train.utils import HParams

    return HParams(
        train={
            "learning_rate": hyper.learning_rate, "betas": list(hyper.betas), "eps": hyper.eps,
            "segment_size": hyper.segment_size, "c_mel": hyper.c_mel, "c_kl": hyper.c_kl,
        },
        data={
            "max_wav_value": 32768.0, "sample_rate": hyper.sample_rate,
            "filter_length": hyper.filter_length, "hop_length": hyper.hop_length,
            "win_length": hyper.win_length, "n_mel_channels": hyper.n_mel_channels,
            "mel_fmin": hyper.mel_fmin, "mel_fmax": hyper.mel_fmax,
        },
        model=dict(hyper.model),
    )  # fmt: skip


def applio_loader(applio: Path, config, data, audios, work: Path):
    """Applio's dataset, collate and sampler on files with the same audio and features."""
    from rvc.train.data_utils import (
        DistributedBucketSampler,
        TextAudioCollateMultiNSFsid,
        TextAudioLoaderMultiNSFsid,
    )

    lines = []
    for i, audio in enumerate(audios):
        audio16k = signal.resample_poly(audio.astype(np.float64), 1, 3).astype(np.float32)
        f0 = VariedPitch()(audio16k) if np.abs(audio).max() > 0 else np.zeros(len(audio16k) // 160)
        f0 = f0.astype(np.float32).astype(np.float64)
        stem = work / f"item{i}"
        sf.write(f"{stem}.wav", audio, SR, subtype="FLOAT")
        np.save(f"{stem}.phone.npy", CountingEmbedder()(audio16k)[0].numpy())
        np.save(f"{stem}.coarse.npy", applio_coarse(applio, f0))
        np.save(f"{stem}.f0.npy", f0)
        lines.append(f"{stem}.wav|{stem}.phone.npy|{stem}.coarse.npy|{stem}.f0.npy|0")
    (work / "filelist.txt").write_text("\n".join(lines), encoding="utf-8")
    config.data.training_files = str(work / "filelist.txt")
    dataset = TextAudioLoaderMultiNSFsid(config.data)
    # Applio guesses the length from the file size and so changes the groups; and it drops
    # what has 37 frames or less. We use the real length: the only difference in the batches.
    dataset.lengths = [i.frames for i in data.items]
    bounds = [35, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    sampler = DistributedBucketSampler(dataset, BATCH_SIZE, bounds, num_replicas=1, rank=0)
    return torch.utils.data.DataLoader(
        dataset,
        collate_fn=TextAudioCollateMultiNSFsid(),
        batch_sampler=sampler,
        generator=torch.Generator(),  # not the global one, that the networks use
    )


def no_bar(**options):
    return contextlib.nullcontext(types.SimpleNamespace(update=lambda n: None))


def applio_train(applio: Path, config, net_g, net_d, loader) -> dict[str, list[float]]:
    """The loop of `run`, with Applio's `train_and_evaluate`."""
    from rvc.lib.algorithm import commons
    from rvc.train import losses, mel_processing

    kept = ("grad_d", "grad_g", "disc_loss", "adv_loss", "fm_loss", "kl_loss", "mel_loss")
    averages = {f"{k}_50": deque(maxlen=1000) for k in (*kept, "gen_loss")}
    ns = {
        "torch": torch, "os": os, "tqdm": no_bar, "commons": commons, "config": config,
        **{k: getattr(losses, k) for k in
           ("discriminator_loss", "generator_loss", "feature_loss", "kl_loss")},
        "mel_spectrogram_torch": mel_processing.mel_spectrogram_torch,
        "spec_to_mel_torch": mel_processing.spec_to_mel_torch,
        "train_dtype": torch.float32, "cache_data_in_gpu": False, "randomized": True,
        "multiscale_mel_loss": False, "d_step_per_g_step": 1, "global_step": 0,
        "avg_losses": averages, "model_name": "x", "save_every_epoch": 10**9,
        "save_only_latest": True, "summarize": lambda **k: None,
        "plot_spectrogram_to_numpy": lambda x: None, "shuffle": None,
        "EpochRecorder": lambda: types.SimpleNamespace(record=lambda: ""),
        "print": lambda *a, **k: None,
    }  # fmt: skip
    take(applio / "rvc/train/train.py", {"train_and_evaluate"}, ns)
    options = {"betas": config.train.betas, "eps": config.train.eps}
    optims = [
        torch.optim.AdamW(n.parameters(), config.train.learning_rate, **options)
        for n in (net_g, net_d)
    ]
    schedulers = [torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.999875) for o in optims]
    for epoch in range(1, EPOCHS + 1):
        ns["train_and_evaluate"](
            0, epoch, config, [net_g, net_d], optims, [loader, None], [None], [], False,
            10**9, CPU, 0, None, torch.nn.L1Loss(),
            torch.amp.GradScaler(enabled=False),
        )  # fmt: skip
        for scheduler in schedulers:
            scheduler.step()
    names = {
        "total": "gen_loss", "mel": "mel_loss", "kl": "kl_loss", "fm": "fm_loss",
        "gen": "adv_loss", "disc": "disc_loss", "grad_g": "grad_g", "grad_d": "grad_d",
    }  # fmt: skip
    return {ours: [float(x) for x in averages[f"{k}_50"]] for ours, k in names.items()}


def applio_export(applio: Path, config, net_g, step: int, work: Path) -> dict:
    import datetime
    import hashlib
    import json

    ns = {
        "torch": torch, "os": os, "json": json, "hashlib": hashlib, "datetime": datetime,
        "OrderedDict": OrderedDict, "load_config": dict, "print": lambda *a: print(*a),
    }  # fmt: skip
    take(
        applio / "rvc/train/process/extract_model.py", {"extract_model", "replace_keys_in_dict"}, ns
    )
    info = {"total_dataset_duration": "00:00:12", "embedder_model": "contentvec", "speakers_id": 1}
    (work / "model_info.json").write_text(json.dumps(info))
    path = work / "applio.pth"
    ns["extract_model"](
        net_g.state_dict(), SR, "x", str(path), EPOCHS, step, config, vocoder="HiFi-GAN"
    )
    return torch.load(path, weights_only=True)


def biggest_difference(a: dict, b: dict) -> float:
    if a.keys() != b.keys():
        return float("inf")
    return max(float((a[k].double() - b[k].double()).abs().max()) for k in a)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--applio", type=Path, required=True)
    applio = parser.parse_args().applio.resolve()
    if not (applio / "rvc/train/train.py").is_file():
        parser.error(f"{applio} is not a clone of Applio")
    stub_modules()
    sys.path.insert(0, str(applio))
    from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
    from rvc.lib.algorithm.synthesizers import Synthesizer

    report, hyper = Report(), HYPER
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        clips = load_clips(write_clips(work / "clips", (3.8, 6.3, 2.0)), lambda m: None)
        theirs = applio_slices(applio, work / "clips", work)
        same = [len(a) for a in theirs] == [len(a) for a in clips.slices]
        gaps = [np.abs(a - b).max() for a, b in zip(theirs, clips.slices, strict=False)]
        report.check(f"audio of the {len(theirs)} slices", max(gaps) if same else np.inf, 1e-6)

        data = build_dataset(
            clips, work / "cache", hyper, CPU, lambda d: (CountingEmbedder(), VariedPitch()),
            lambda m: None, lambda a, b: None, lambda: False,
        )  # fmt: skip
        silence = np.zeros(3 * SR, np.float32)
        config = applio_config(hyper)
        loader = applio_loader(applio, config, data, [*clips.slices, silence, silence], work)

        from voicechange.rvc.training.batches import collate, epoch_batches

        lengths, worst, count = [i.frames for i in data.items], 0.0, 0
        for epoch in range(1, 4):
            loader.batch_sampler.set_epoch(epoch)
            ours = epoch_batches(lengths, BATCH_SIZE, epoch, hyper.segment_frames)
            for theirs_, chosen in zip(loader, ours, strict=True):
                batch = collate([data.items[i] for i in chosen], hyper, CPU)
                count += 1
                for a, b in zip(theirs_, batch, strict=True):
                    gap = (a.double() - b.double()).abs().max().item() if a.shape == b.shape else 9
                    worst = max(worst, gap)
        report.check(f"contents of {count} batches", worst, 1e-6)

        torch.manual_seed(0)
        net_g = Synthesizer(
            hyper.filter_length // 2 + 1, hyper.segment_frames, **config.model.__dict__,
            use_f0=True, sr=SR, vocoder="HiFi-GAN", checkpointing=False, randomized=True,
        )  # fmt: skip
        net_d = MultiPeriodDiscriminator(False, version="v2")
        our_g, our_d = make_generator(hyper), make_discriminator()
        our_g.load_state_dict(net_g.state_dict())
        our_d.load_state_dict(net_d.state_dict())

        torch.manual_seed(1)
        expected = applio_train(applio, config, net_g, net_d, loader)
        trainer = Trainer(our_g, our_d, data.items, hyper, BATCH_SIZE, CPU)
        steps, step = [], trainer.train_step
        trainer.train_step = lambda batch: steps.append(step(batch)) or steps[-1]
        torch.manual_seed(1)
        trainer.run(EPOCHS)

        n = len(expected["total"])
        for name in LOSSES:
            gaps = [
                abs(a - s[name]) / max(1e-9, abs(a))
                for a, s in zip(expected[name], steps, strict=True)
            ]
            report.check(f"{name} in {n} steps, relative", max(gaps), 1e-5)
        report.check(
            "weights of the generator", biggest_difference(net_g.state_dict(), our_g.state_dict()),
            1e-6,
        )  # fmt: skip
        report.check(
            "weights of the discriminator",
            biggest_difference(net_d.state_dict(), our_d.state_dict()),
            1e-6,
        )

        theirs_pth = applio_export(applio, config, our_g, n, work)
        ours_pth = torch.load(
            io.BytesIO(model_bytes(our_g, hyper, "x", EPOCHS, n, 12.0)), weights_only=True
        )
        report.check(
            ".pth: weights", biggest_difference(theirs_pth["weight"], ours_pth["weight"]), 0
        )
        other = [
            k
            for k in theirs_pth.keys() | ours_pth.keys()
            if k not in ("weight", "creation_date") and theirs_pth.get(k) != ours_pth.get(k)
        ]
        report.check(f".pth: other fields that differ {other}", len(other), 0)
        loaded = Synthesizer(
            *ours_pth["config"], use_f0=True, text_enc_hidden_dim=768, vocoder="HiFi-GAN"
        )
        del loaded.enc_q
        loaded.load_state_dict(ours_pth["weight"])  # strict: every weight must fit
        print("OK   Applio's Synthesizer loads our .pth")
    sys.exit(report.failed)


if __name__ == "__main__":
    main()
