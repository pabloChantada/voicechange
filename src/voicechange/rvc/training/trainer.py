"""The training loop. One step is Applio's `train_and_evaluate` (rvc/train/train.py)."""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from voicechange.rvc.training.batches import collate, epoch_batches
from voicechange.rvc.training.config import Hyper, TrainingError
from voicechange.rvc.training.features import Item
from voicechange.rvc.vendor.train.losses import (
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
)
from voicechange.rvc.vendor.train.mel_processing import mel_spectrogram_torch

with warnings.catch_warnings():  # vendored code uses torch.jit.script (deprecated, harmless)
    warnings.simplefilter("ignore", FutureWarning)
    from voicechange.rvc.vendor.algorithm.commons import grad_norm, slice_segments
    from voicechange.rvc.vendor.algorithm.discriminators import MultiPeriodDiscriminator
    from voicechange.rvc.vendor.algorithm.synthesizers import Synthesizer

LOSSES = ("total", "mel", "kl", "fm", "gen", "disc", "grad_g", "grad_d")


@dataclass(frozen=True)
class Progress:
    epoch: int
    epochs: int
    batch: int  # batches of this epoch already done
    batches: int
    step: int
    losses: dict[str, float]  # mean of this epoch so far
    step_s: float  # mean seconds per step since this run started
    remaining_s: float
    epoch_done: bool


def make_generator(hyper: Hyper, low_memory: bool = False) -> Synthesizer:
    return Synthesizer(
        hyper.filter_length // 2 + 1,
        hyper.segment_frames,
        **hyper.model,
        use_f0=True,
        sr=hyper.sample_rate,
        vocoder="HiFi-GAN",
        checkpointing=low_memory,
    )


def make_discriminator(low_memory: bool = False) -> torch.nn.Module:
    return MultiPeriodDiscriminator(False, checkpointing=low_memory, version="v2")


def pick_precision(requested: str, device: torch.device) -> str:
    supported = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    if requested == "bf16" and not supported:
        raise TrainingError("this device cannot train with bf16: use --precision fp32")
    if requested == "auto":
        return "bf16" if supported else "fp32"
    return requested


class Trainer:
    """Networks, optimizers and position in the training. `state()` is all it needs to go on."""

    def __init__(
        self,
        net_g: torch.nn.Module,
        net_d: torch.nn.Module,
        items: list[Item],
        hyper: Hyper,
        batch_size: int,
        device: torch.device,
        precision: str = "fp32",
    ) -> None:
        self.net_g, self.net_d = net_g.to(device), net_d.to(device)
        self.items, self.hyper, self.device = items, hyper, device
        self.batch_size = batch_size
        self.bf16 = precision == "bf16"
        options = {"lr": hyper.learning_rate, "betas": hyper.betas, "eps": hyper.eps}
        self.optim_g = torch.optim.AdamW(self.net_g.parameters(), **options)
        self.optim_d = torch.optim.AdamW(self.net_d.parameters(), **options)
        self.sched_g, self.sched_d = (
            torch.optim.lr_scheduler.ExponentialLR(o, gamma=hyper.lr_decay)
            for o in (self.optim_g, self.optim_d)
        )
        self.epoch = 1  # the one being trained, or the next one
        self.next_batch = 0
        self.step = 0
        self.sums = dict.fromkeys(LOSSES, 0.0)  # of the batches done in this epoch
        self.history: list[dict[str, float]] = []  # one row per finished epoch

    # -- one step -------------------------------------------------------------------------

    def _autocast(self) -> torch.amp.autocast:
        return torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16)

    def _mel(self, wave: torch.Tensor) -> torch.Tensor:
        h = self.hyper
        return mel_spectrogram_torch(
            wave.float().squeeze(1),
            h.filter_length,
            h.n_mel_channels,
            h.sample_rate,
            h.hop_length,
            h.win_length,
            h.mel_fmin,
            h.mel_fmax,
        )

    def _update(self, loss: torch.Tensor, net: torch.nn.Module, optimizer) -> float:
        """Backward and step. Refuses invalid numbers before they reach the weights."""
        optimizer.zero_grad()
        loss.backward()
        norm = grad_norm(net.parameters())
        if not (math.isfinite(loss.item()) and math.isfinite(norm)):
            raise TrainingError(
                f"the training became unstable at step {self.step + 1} (invalid numbers) and "
                "stopped without saving it. Try --precision fp32, and check the clips"
            )
        optimizer.step()
        return norm

    def train_step(self, batch: tuple[torch.Tensor, ...]) -> dict[str, float]:
        phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, _, sid = batch
        h = self.hyper
        with self._autocast():
            y_hat, ids_slice, _, z_mask, (_, z_p, m_p, logs_p, _, logs_q) = self.net_g(
                phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid
            )
        wave = slice_segments(wave, ids_slice * h.hop_length, h.segment_size, dim=3)

        with self._autocast():
            d_real, d_fake, _, _ = self.net_d(wave, y_hat.detach())
        loss_disc, _, _ = discriminator_loss(d_real, d_fake)
        norm_d = self._update(loss_disc, self.net_d, self.optim_d)

        self.net_d.requires_grad_(False)
        try:
            with self._autocast():
                _, d_fake, fmap_real, fmap_fake = self.net_d(wave, y_hat)
            loss_mel = torch.nn.functional.l1_loss(self._mel(wave), self._mel(y_hat)) * h.c_mel
            # With bf16 the networks give half precision: the losses are always computed in fp32.
            loss_kl = kl_loss(*(t.float() for t in (z_p, logs_q, m_p, logs_p, z_mask))) * h.c_kl
            loss_fm = feature_loss(_floats(fmap_real), _floats(fmap_fake))
            loss_gen, _ = generator_loss(d_fake)
            loss = loss_gen + loss_fm + loss_mel + loss_kl
            norm_g = self._update(loss, self.net_g, self.optim_g)
        finally:
            self.net_d.requires_grad_(True)
        self.step += 1
        values = torch.stack([loss, loss_mel, loss_kl, loss_fm, loss_gen, loss_disc]).tolist()
        return dict(zip(LOSSES, [*values, norm_g, norm_d], strict=True))

    # -- the loop -------------------------------------------------------------------------

    @property
    def epochs_done(self) -> int:
        return self.epoch - 1

    def run(
        self,
        epochs: int,
        should_stop: Callable[[], bool] = lambda: False,
        on_progress: Callable[[Progress], None] = lambda p: None,
        on_epoch: Callable[[], None] = lambda: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> bool:
        """Train until `epochs` are done. False if `should_stop` ended it before."""
        self.net_g.train()
        self.net_d.train()
        lengths = [i.frames for i in self.items]
        started, first_step = None, self.step
        while self.epoch <= epochs:
            batches = epoch_batches(lengths, self.batch_size, self.epoch, self.hyper.segment_frames)
            for chosen in batches[self.next_batch :]:
                if should_stop():
                    return False
                items = [self.items[i] for i in chosen]
                losses = self.train_step(collate(items, self.hyper, self.device))
                self.next_batch += 1
                for key, value in losses.items():
                    self.sums[key] += value
                if started is None:  # the first step is much slower: do not count it
                    started, first_step = clock(), self.step
                pace = (clock() - started) / max(1, self.step - first_step)
                left = (epochs - self.epoch + 1) * len(batches) - self.next_batch
                event = Progress(
                    epoch=self.epoch,
                    epochs=epochs,
                    batch=self.next_batch,
                    batches=len(batches),
                    step=self.step,
                    losses={k: v / self.next_batch for k, v in self.sums.items()},
                    step_s=pace,
                    remaining_s=pace * left,
                    epoch_done=self.next_batch == len(batches),
                )
                if event.epoch_done:
                    self._end_epoch(event.losses)
                on_progress(event)
            on_epoch()
        return True

    def _end_epoch(self, means: dict[str, float]) -> None:
        lr = self.optim_g.param_groups[0]["lr"]
        self.history.append({"epoch": self.epoch, "step": self.step, "lr": lr, **means})
        self.sched_g.step()
        self.sched_d.step()
        self.epoch += 1
        self.next_batch = 0
        self.sums = dict.fromkeys(LOSSES, 0.0)

    # -- save and go on -------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        """Only tensors and plain types: it is loaded with `weights_only`."""
        cuda = self.device.type == "cuda"
        return {
            "net_g": self.net_g.state_dict(),
            "net_d": self.net_d.state_dict(),
            "optim_g": self.optim_g.state_dict(),
            "optim_d": self.optim_d.state_dict(),
            "sched_g": self.sched_g.state_dict(),
            "sched_d": self.sched_d.state_dict(),
            "epoch": self.epoch,
            "next_batch": self.next_batch,
            "batch_size": self.batch_size,
            "step": self.step,
            "sums": dict(self.sums),
            "history": list(self.history),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(self.device) if cuda else None,
        }

    def restore(self, state: dict[str, Any]) -> None:
        for part in ("net_g", "net_d", "optim_g", "optim_d", "sched_g", "sched_d"):
            getattr(self, part).load_state_dict(state[part])
        self.epoch, self.step = state["epoch"], state["step"]
        self.history = list(state["history"])
        if state["batch_size"] == self.batch_size:
            self.next_batch, self.sums = state["next_batch"], dict(state["sums"])
        # else: other batches, so the unfinished epoch starts again
        torch.set_rng_state(state["rng_cpu"])
        if self.device.type == "cuda" and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state(state["rng_cuda"], self.device)

    @torch.no_grad()
    def sample(self, item: Item) -> torch.Tensor:
        """`item` said by the voice as it is now. Does not change how the training goes on."""
        cuda = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(0)
            self.net_g.eval()
            try:
                with self._autocast():
                    out, *_ = self.net_g.infer(
                        item.phone[None].to(self.device),
                        torch.LongTensor([item.frames]).to(self.device),
                        item.pitch[None].to(self.device),
                        item.pitchf[None].to(self.device),
                        torch.zeros(1, dtype=torch.long, device=self.device),
                    )
            finally:
                self.net_g.train()
        return out[0, 0].float().cpu()


def _floats(maps: list[list[torch.Tensor]]) -> list[list[torch.Tensor]]:
    return [[t.float() for t in layers] for layers in maps]
