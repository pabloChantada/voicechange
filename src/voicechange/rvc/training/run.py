"""`voicechange train` from the clips to the model: checks, features, loop and files."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from voicechange.audio.io import write_wav
from voicechange.rvc.features import WeightsMissingError
from voicechange.rvc.model import ModelError, pick_device
from voicechange.rvc.training import trainer as loop
from voicechange.rvc.training.clips import load_clips
from voicechange.rvc.training.config import (
    PRECISIONS,
    Hyper,
    Paths,
    Settings,
    Stopped,
    TrainingError,
    check_name,
)
from voicechange.rvc.training.export import index_bytes, model_bytes
from voicechange.rvc.training.features import (
    Dataset,
    Extractors,
    build_dataset,
    free_memory,
    rvc_extractors,
)
from voicechange.rvc.training.files import exclusive, interrupted, write_atomic, write_bytes
from voicechange.rvc.training.trainer import Progress, Trainer
from voicechange.rvc.weights import MODELS_DIR, TRAINING_WEIGHTS, missing, sha256_of

FORMAT = 1  # of checkpoint.pt
OUT_DIR = MODELS_DIR.parent / "out"


@dataclass(frozen=True)
class Parts:
    """What tests replace with tiny networks and fake extractors."""

    hyper: Hyper = field(default_factory=Hyper)
    make_discriminator: Callable[[bool], torch.nn.Module] = loop.make_discriminator
    make_extractors: Extractors | None = None  # None: ContentVec and RMVPE


@dataclass(frozen=True)
class Hooks:
    notify: Callable[[str], None] = lambda message: None
    progress: Callable[[Progress], None] = lambda p: None
    analyzed: Callable[[int, int], None] = lambda done, total: None
    should_stop: Callable[[], bool] = lambda: False


@dataclass(frozen=True)
class Result:
    finished: bool
    epochs: int  # complete ones
    model: Path
    index: Path
    samples: Path


def train(
    settings: Settings,
    hooks: Hooks | None = None,
    parts: Parts | None = None,
    models_dir: Path = MODELS_DIR,
    out_dir: Path = OUT_DIR,
) -> Result:
    """Raises TrainingError, or Stopped if it was stopped and nothing new was saved."""
    run = _Run(settings, hooks or Hooks(), parts or Parts(), models_dir, out_dir)
    try:
        return _start(run)
    except Stopped as exc:
        exc.can_resume = run.can_resume
        raise
    except (KeyboardInterrupt, Exception) as exc:
        if interrupted(exc):
            raise Stopped(at_once=True, can_resume=run.can_resume) from exc
        raise


def _start(run: _Run) -> Result:
    try:
        with exclusive(run.paths.lock):
            return run.start()
    except BlockingIOError:
        raise TrainingError(
            f"{run.paths.name} is already being trained in another window"
        ) from None
    except torch.OutOfMemoryError:
        raise TrainingError(run.out_of_memory()) from None
    except (WeightsMissingError, ModelError, OSError) as exc:
        raise TrainingError(str(exc)) from exc


class _Run:
    def __init__(
        self, settings: Settings, hooks: Hooks, parts: Parts, models_dir: Path, out_dir: Path
    ) -> None:
        self.settings, self.hooks, self.parts = settings, hooks, parts
        self.models_dir = models_dir
        self.paths = Paths(check_name(settings.name), models_dir, out_dir)
        self.can_resume = False  # whether checkpoint.pt belongs to this training
        # SHA-256 that models/NAME.pth and models/NAME.index may have if they are ours.
        self.exported: dict[str, list[str]] = {"model": [], "index": []}
        self.saved_step: int | None = None  # of the last save of this run
        self.published = False  # whether models/ has what was saved
        self.trainer: Trainer
        self.data: Dataset
        self.index = b""

    # -- before training ------------------------------------------------------------------

    def start(self) -> Result:
        state = self._check_files()
        self.settings = s = self.settings.resolve(state["settings"] if state else {})
        self._check_settings()
        device = self._device()
        precision = loop.pick_precision(s.precision, device)
        if state is None:
            self._check_base_weights()
        elif state["epoch"] > s.epochs:
            self.hooks.notify(
                f"This training already has {state['epoch'] - 1} epochs. "
                "To go further, use a larger --epochs."
            )
        _speed_up(device)

        clips = load_clips(s.clips_dir, self.hooks.notify)
        self.hooks.notify(f"{clips.files} clips, {clips.seconds / 60:.1f} minutes.")
        make = self.parts.make_extractors or (lambda d: rvc_extractors(d, self.models_dir))
        self.data = build_dataset(
            clips,
            self.paths.cache,
            self.parts.hyper,
            device,
            make,
            self.hooks.notify,
            self.hooks.analyzed,
            self.hooks.should_stop,
        )
        if state is not None and state["fingerprint"] != self.data.fingerprint:
            raise TrainingError(
                "the clips are not the ones this training started with. Put them back to go on, "
                "use --overwrite to start again, or another --name"
            )
        self.hooks.notify("Building the index...")
        self.index = index_bytes(self.data.vectors)
        if self.hooks.should_stop():
            raise Stopped

        self.trainer = self._make_trainer(device, precision, state)
        del state
        self.hooks.notify(
            f"Training on {device} with {precision}, batches of {s.batch_size}, "
            f"{s.epochs} epochs. Ctrl+C stops and saves."
        )
        return self._train()

    def _check_files(self) -> dict[str, Any] | None:
        """The checkpoint to resume, or None. Nothing existing is replaced without asking."""
        s, p = self.settings, self.paths
        if s.resume and s.overwrite:
            raise TrainingError("use only one of --resume and --overwrite")
        if s.resume:
            if not p.checkpoint.is_file():
                raise TrainingError(f"nothing to resume: {p.checkpoint} does not exist")
            state = load_checkpoint(p.checkpoint)
            self.exported = {k: list(v) for k, v in state["exported"].items()}
            self._check_ours(p.model, self.exported["model"], p.epoch_models())
            self._check_ours(p.index, self.exported["index"], [])
            self.can_resume = True
            return state
        candidates = [p.model, p.index, p.checkpoint, *p.epoch_models()]
        existing = [q for q in candidates if q.exists()]
        if existing and not s.overwrite:
            how = "--resume to go on with it, " if p.checkpoint in existing else ""
            raise TrainingError(
                f"{existing[0]} already exists. Use {how}--overwrite to replace it, "
                "or another --name"
            )
        return None

    def _check_ours(self, path: Path, known: list[str], copies: list[Path]) -> None:
        """Refuse to replace a file that is neither ours nor a copy of one of `copies`."""
        try:
            if not path.is_file() or (sha := sha256_of(path)) in known:
                return
            if any(sha256_of(copy) == sha for copy in copies):
                known.append(sha)
                return
        except OSError as exc:
            raise TrainingError(
                f"cannot read {path} or its copies ({exc}). Is another program using them?"
            ) from exc
        raise TrainingError(
            f"{path} was not made by this training: move it to another folder first"
        )

    def _check_settings(self) -> None:
        s = self.settings
        for option in ("epochs", "batch_size", "save_every"):
            if getattr(s, option) < 1:
                raise TrainingError(f"--{option.replace('_', '-')} must be 1 or more")
        if s.precision not in PRECISIONS:
            raise TrainingError(f"--precision must be one of: {', '.join(PRECISIONS)}")

    def _device(self) -> torch.device:
        if self.settings.device == "auto" and not torch.cuda.is_available():
            raise TrainingError(
                "no CUDA GPU is available. Training on the CPU takes days or weeks: "
                "if you really want it, use --device cpu"
            )
        return pick_device(self.settings.device)

    def _check_base_weights(self) -> None:
        if self.settings.from_scratch:
            self.hooks.notify(
                "Warning: training from scratch, without the base networks. The voice will be "
                "bad unless you have many hours of audio and train for days."
            )
        elif absent := missing(self.models_dir, TRAINING_WEIGHTS):
            raise TrainingError(
                f"{self.models_dir / absent[0].local} not found. "
                "Run `voicechange rvc download --training` first"
            )

    def _make_trainer(
        self, device: torch.device, precision: str, state: dict[str, Any] | None
    ) -> Trainer:
        s, hyper = self.settings, self.parts.hyper
        torch.manual_seed(hyper.seed)
        net_g = loop.make_generator(hyper, s.low_memory)
        net_d = self.parts.make_discriminator(s.low_memory)
        if state is None and not s.from_scratch:
            for net, weight in zip((net_g, net_d), TRAINING_WEIGHTS, strict=True):
                load_base(net, self.models_dir / weight.local)
        trainer = Trainer(net_g, net_d, self.data.items, hyper, s.batch_size, device, precision)
        if state is not None:
            try:
                trainer.restore(state)
            except (KeyError, RuntimeError, ValueError) as exc:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                raise TrainingError(f"{self.paths.checkpoint} does not fit: {exc}") from exc
            self.hooks.notify(f"Going on from epoch {trainer.epoch}, step {trainer.step}.")
        return trainer

    # -- training -------------------------------------------------------------------------

    def _train(self) -> Result:
        trainer, s = self.trainer, self.settings
        first_step = trainer.step

        def on_epoch() -> None:
            if self.can_resume or not s.overwrite:  # until the first save the old ones stay
                self._write_losses()
            if trainer.epochs_done % s.save_every == 0 and trainer.epochs_done < s.epochs:
                self._save(last=False)

        finished = trainer.run(s.epochs, self.hooks.should_stop, self.hooks.progress, on_epoch)
        if not finished and trainer.step == first_step:
            raise Stopped
        if trainer.step != self.saved_step:
            if not finished:
                self.hooks.notify("Stopping: saving...")
            self._save(last=True)
        elif not self.published:
            self._publish(self._model(), last=True)
        p = self.paths
        return Result(finished, trainer.epochs_done, p.model, p.index, p.samples)

    def _model(self) -> bytes:
        t = self.trainer
        return model_bytes(
            t.net_g, t.hyper, self.paths.name, t.epochs_done, t.step, self.data.seconds
        )

    def _save(self, last: bool) -> None:
        """Checkpoint first: if anything later fails, the training is not lost."""
        t, p = self.trainer, self.paths
        model = self._model()
        # A crash before the models are replaced leaves the old ones: they are ours too.
        for path, data, key in ((p.model, model, "model"), (p.index, self.index, "index")):
            new = hashlib.sha256(data).hexdigest()
            self.exported[key] = [*_sha_now(path, self.exported[key]), new]
        state = {
            "format": FORMAT,
            "settings": self.settings.kept(),
            "fingerprint": self.data.fingerprint,
            "exported": self.exported,
            **t.state(),
        }
        try:
            write_atomic(p.checkpoint, lambda f: torch.save(state, f))
        except OSError as exc:
            before = "The previous one is intact. " if self.can_resume else ""
            raise TrainingError(
                f"cannot save {p.checkpoint}: {exc}. {before}Is the disk full? "
                "Each save needs about 1.5 GB free"
            ) from exc
        first = not self.can_resume
        self.can_resume, self.saved_step = True, t.step
        if first:  # the training that this one replaces is gone now
            for old in [*p.epoch_models(), *p.epoch_samples()]:
                self._try(f"remove {old.name}", old.unlink)
            self._write_sample(self.data.reference.audio, "original")
            if t.history:
                self._write_losses()

        if _sha_now(p.own_index, []) != self.exported["index"][-1:]:
            self._try(f"write {p.own_index}", lambda: write_bytes(p.own_index, self.index))

        name, complete = f"e{t.epochs_done:04d}", t.next_batch == 0
        if complete:
            path = p.epoch_model(t.epochs_done)
            self._try(f"write {path}", lambda: write_bytes(path, model))
        self._publish(model, last)
        self._sample(name if complete else f"{name}_stopped")

    def _publish(self, model: bytes, last: bool) -> None:
        """The voice in models/. If it fails there may be another chance, except in the last."""
        self.published = False
        try:
            self._write(self.paths.model, model)
            self._write(self.paths.index, self.index)
            self.published = True
        except TrainingError as exc:
            if last:
                raise
            self.hooks.notify(f"Warning: {exc}")

    # -- files ----------------------------------------------------------------------------

    def _write(self, path: Path, data: bytes) -> None:
        try:
            write_bytes(path, data)
        except OSError as exc:
            kept = "The training is saved: free it and use --resume" if self.can_resume else ""
            raise TrainingError(f"cannot write {path}: {exc}. {kept}".rstrip(" .")) from exc

    def _try(self, what: str, action: Callable[[], Any]) -> None:
        """For files the training can go on without."""
        try:
            action()
        except (OSError, RuntimeError) as exc:  # soundfile's errors are RuntimeError
            if interrupted(exc):
                raise
            self.hooks.notify(f"Warning: could not {what}: {exc}")

    def _sample(self, name: str) -> None:
        """The voice as it is now. Whatever goes wrong here is no reason to stop training."""
        made: list[torch.Tensor] = []
        self._try(
            f"make the sample {name}",
            lambda: made.append(self.trainer.sample(self.data.reference)),
        )
        free_memory(self.trainer.device)
        if made:
            self._write_sample(made[0], name)

    def _write_sample(self, audio: torch.Tensor, name: str) -> None:
        path = self.paths.samples / f"{name}.wav"
        self._try(f"write {path}", lambda: write_wav(path, audio.numpy().reshape(-1, 1)))

    def _write_losses(self) -> None:
        rows = self.trainer.history
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\r\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if k != "step" else v for k, v in row.items()})
        path = self.paths.losses
        self._try(f"write {path.name}", lambda: write_atomic(path, _writer(text), attempts=1))

    def out_of_memory(self) -> str:
        s = self.settings
        tips = ["close games and other programs that use the GPU"]
        if s.batch_size and s.batch_size > 1:
            tips.append(f"use a smaller --batch-size (now {s.batch_size})")
        if not s.low_memory:
            tips.append("add --low-memory (slower)")
        how = "add --resume to go on from the last save" if self.can_resume else "start again"
        return f"the GPU ran out of memory. To fix it, {', '.join(tips)}. Then {how}"


def _sha_now(path: Path, known: list[str]) -> list[str]:
    """The SHA-256 of `path` as a list; if another program has it locked, the `known` ones."""
    try:
        return [sha256_of(path)] if path.is_file() else []
    except OSError:
        return known


def _writer(text: io.StringIO) -> Callable[[Any], Any]:
    return lambda f: f.write(text.getvalue().encode())


def _speed_up(device: torch.device) -> None:
    """The same as Applio, but without cudnn.benchmark.

    It stops ~3 s at every new length of the audio, in every run, and the steps are not
    faster (RTX 3060 on Windows, scripts/profile_training.py: 0.48 s against 0.46 s).
    """
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != FORMAT:
            raise ValueError("it is of another version of voicechange")
        return state
    except Exception as exc:  # torch raises many different types for bad files
        raise TrainingError(
            f"{path} cannot be read ({exc}). Use --overwrite to start again"
        ) from exc


def load_base(net: torch.nn.Module, path: Path) -> None:
    """Start from a base network. Every weight must fit; only the speaker is new."""
    try:
        weights = dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        if hasattr(net, "emb_g"):
            weights["emb_g.weight"] = net.emb_g.weight.detach().clone()
        net.load_state_dict(weights)
    except Exception as exc:  # torch raises many different types for bad files
        shown = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise TrainingError(
            f"{path} is damaged or is not a base network for 48 kHz ({shown}). "
            "Delete it and run `voicechange rvc download --training`"
        ) from exc
