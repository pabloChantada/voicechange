"""Real-time RVC: convert the microphone in fixed chunks without blocking the audio callback.

Two pieces (design in docs/decisions/0005-realtime-rvc.md):

- `StreamingConverter`: pure, no threads. Takes one chunk of 48 kHz audio and
  returns the converted chunk. It keeps a window of past audio as context, only
  synthesizes the new part (`skip_head`) and stitches chunks with SOLA + crossfade.
- `RVCEffect`: the `Effect` the audio callback sees. The callback only copies
  into and out of two lock-free ring buffers; a worker thread runs the converter.

Timeline of one chunk (16 kHz frames of 10 ms, oldest on the left):

    | extra (context only) | crossfade | search | block | lookahead |
                           └────── synthesized ──────┘

The crossfade tail of each chunk is held back and blended with the start of the
next one, at the offset (within `search`) where both match best. The lookahead
is the newest audio: the models see it, but it is only played in the next chunk,
so every played frame was converted with some audio after it.
"""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy import signal

from voicechange.audio.ringbuffer import RingBuffer
from voicechange.effects.base import SAMPLERATE, Effect
from voicechange.rvc.converter import ConversionParams, VoiceConverter, resample
from voicechange.rvc.cudagraph import GPU_LOCK
from voicechange.rvc.features import FEATURE_RATE, HOP

FRAME_S = HOP / FEATURE_RATE  # 10 ms: every length is a whole number of frames
FRAME_48K = int(SAMPLERATE * FRAME_S)  # 480 samples
SEARCH_FRAMES = 1  # SOLA search window: 10 ms, as Applio and RVC WebUI
STAGES = ("f0", "features", "synthesis")  # what `StreamingConverter.stage_s` times


@dataclass(frozen=True)
class StreamParams:
    block_s: float = 0.1  # new audio per chunk; the main latency/robustness knob
    crossfade_s: float = 0.03  # overlap blended between chunks
    extra_s: float = 1.5  # past audio given as context (costs GPU, not latency)
    lookahead_s: float = 0.05  # future audio given as context (costs latency)
    margin_s: float = 0.08  # output head start that absorbs processing time
    gate_db: float = -55.0  # chunks quieter than this (RMS, dBFS) are silent
    awake_s: float = 0.1  # in silence, give the GPU work this often (0 = never)

    def __post_init__(self) -> None:
        for name in ("block_s", "crossfade_s", "extra_s", "lookahead_s"):
            value = getattr(self, name)
            if value < 0 or abs(value / FRAME_S - round(value / FRAME_S)) > 1e-6:
                raise ValueError(f"{name} must be a multiple of 10 ms, got {value}")
        if self.block_s <= 0:
            raise ValueError("block_s must be > 0")
        if not 0 < self.crossfade_s <= self.block_s:
            raise ValueError("crossfade_s must be > 0 and <= block_s")
        if self.margin_s < 0:
            raise ValueError("margin_s must be >= 0")
        if self.awake_s < 0:
            raise ValueError("awake_s must be >= 0")

    @property
    def block_frames(self) -> int:
        return round(self.block_s / FRAME_S)

    @property
    def crossfade_frames(self) -> int:
        return round(self.crossfade_s / FRAME_S)

    @property
    def extra_frames(self) -> int:
        return round(self.extra_s / FRAME_S)

    @property
    def lookahead_frames(self) -> int:
        return round(self.lookahead_s / FRAME_S)

    @property
    def chunk(self) -> int:
        """New samples (48 kHz) per chunk."""
        return self.block_frames * FRAME_48K


class StreamingConverter:
    """Chunk-by-chunk conversion with context, SOLA and crossfade. Not thread-safe."""

    def __init__(
        self,
        converter: VoiceConverter,
        conversion: ConversionParams | None = None,
        stream: StreamParams | None = None,
    ) -> None:
        self.vc = converter
        self.conversion = conversion or ConversionParams()
        self.stream = stream or StreamParams()
        s = self.stream
        self.chunk = s.chunk
        self.cf = s.crossfade_frames * FRAME_48K
        self.search = SEARCH_FRAMES * FRAME_48K
        self.look = s.lookahead_frames * FRAME_48K
        self.frames = (
            s.extra_frames
            + s.crossfade_frames
            + SEARCH_FRAMES
            + s.block_frames
            + s.lookahead_frames
        )
        self.gate = 10 ** (s.gate_db / 20)
        t = np.linspace(0, 1, self.cf, dtype=np.float32)
        self.fade_in = np.sin(0.5 * np.pi * t) ** 2  # fade_in + fade_out = 1
        self.fade_out = 1 - self.fade_in
        self._highpass = signal.butter(5, 48, btype="high", fs=SAMPLERATE, output="sos")
        self.reset()

    @property
    def delay_samples(self) -> int:
        """Delay added here: the held-back crossfade, the search window and the lookahead."""
        return self.cf + self.search + self.look

    def reset(self) -> None:
        self.window = np.zeros(self.frames * FRAME_48K, dtype=np.float32)
        self.tail = np.zeros(self.cf, dtype=np.float32)  # held back for the next crossfade
        self._hp_state = np.zeros((len(self._highpass), 2))
        self.gated = False  # whether the last chunk was skipped as silence
        self.stage_s = np.zeros(len(STAGES))  # seconds spent in each stage since reset
        if self.conversion.seed is not None:
            torch.manual_seed(self.conversion.seed)

    def _synthesize(self) -> np.ndarray:
        """Convert the window; returns 48 kHz audio for crossfade + search + block.

        The lookahead at the end of the window is synthesized too and thrown away.
        """
        s = self.stream
        t0 = time.perf_counter()
        x = resample(self.window.astype(np.float64), SAMPLERATE, FEATURE_RATE)
        pitch, pitchf = self.vc._f0(x, self.conversion.pitch)
        t1 = time.perf_counter()
        feats, pitch, pitchf = self.vc._prepare(x, pitch, pitchf, self.conversion, self.frames)
        t2 = time.perf_counter()
        y = self.vc._synthesize(feats, pitch, pitchf, skip_head=s.extra_frames)
        y = resample(y, self.vc.model.sample_rate, SAMPLERATE)
        n = self.cf + self.search + self.chunk
        y = np.pad(y, (0, max(0, n - len(y))))[:n].astype(np.float32)
        # On CUDA each stage ends by copying to the CPU, which waits for the GPU
        # (features only when there is an index; otherwise its time lands in synthesis).
        self.stage_s += (t1 - t0, t2 - t1, time.perf_counter() - t2)
        return y

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Convert exactly `self.chunk` new samples (1-D float32). Returns as many."""
        if len(chunk) != self.chunk:
            raise ValueError(f"expected {self.chunk} samples, got {len(chunk)}")
        x, self._hp_state = signal.sosfilt(self._highpass, chunk, zi=self._hp_state)
        self.window[: -self.chunk] = self.window[self.chunk :]
        self.window[-self.chunk :] = x

        # Audio from earlier chunks that is still to be played: the end of a word may be there.
        # Its loudest 10 ms count: an average would hide a short ending among silence.
        unplayed = self.window[-self.chunk - self.delay_samples : -self.chunk]
        frames = unplayed.reshape(-1, FRAME_48K)
        loudest = np.sqrt(np.mean(frames**2, axis=1).max())
        if max(np.sqrt(np.mean(x**2)), loudest) < self.gate:
            # Silence: skip the GPU, let the held-back tail fade out.
            self.gated = True
            return self.silent_chunk()

        self.gated = False

        y = self._synthesize()
        # SOLA: shift the new audio (up to `search` samples) to where it best matches the tail.
        head = y[: self.cf + self.search].astype(np.float64)
        corr = np.correlate(head, self.tail.astype(np.float64), mode="valid")
        energy = np.convolve(head**2, np.ones(self.cf), mode="valid")
        offset = int(np.argmax(corr / np.sqrt(energy + 1e-8)))
        out = y[offset : offset + self.chunk].copy()
        out[: self.cf] = out[: self.cf] * self.fade_in + self.tail * self.fade_out
        self.tail = y[offset + self.chunk : offset + self.chunk + self.cf].copy()
        np.clip(out, -1.0, 1.0, out=out)
        return out

    def keep_awake(self) -> None:
        """Convert the window and throw the result away. Call it in silence.

        An idle GPU slows down, and the first chunk of the next phrase then took ~240 ms
        instead of ~45: a burst of cuts (RTX 3060 on Windows, ADR 0005).
        """
        if self.vc.device.type == "cuda":
            self._synthesize()

    def silent_chunk(self) -> np.ndarray:
        """One chunk of silence that starts by fading out the held-back tail."""
        out = np.zeros(self.chunk, dtype=np.float32)
        out[: self.cf] = self.tail * self.fade_out
        self.tail = np.zeros(self.cf, dtype=np.float32)
        return out

    def warmup(self, graphs: bool = True) -> None:
        """Run the models before the stream starts, so the first chunk is not slow.

        On CUDA, with `graphs`, also record each network as a CUDA graph for this
        window size (`rvc/cudagraph.py`): several times faster per chunk on Windows.
        """
        self._synthesize()
        if graphs and self.vc.device.type == "cuda":
            self._synthesize()
            for graphed in self.vc.graphed:
                graphed.arm()
            self._synthesize()  # records
            self._synthesize()  # first replay
        self.reset()

    def graph_status(self) -> str:
        """Which networks run as CUDA graphs, for the CLI."""
        parts = []
        for g in self.vc.graphed:
            state = "on" if g.active else f"off ({g.error})" if g.error else "off"
            parts.append(f"{g.name} {state}")
        return "CUDA graphs: " + ", ".join(parts) + "."


@dataclass(frozen=True)
class RVCStats:
    chunks: int = 0
    gated: int = 0  # chunks skipped as silence
    late: int = 0  # chunks that took longer than the margin
    failed: int = 0  # chunks that raised
    underruns: int = 0
    overflows: int = 0
    busy_s: float = 0.0  # total processing time
    worst_s: float = 0.0  # slowest chunk
    error: str | None = None  # last failure

    @property
    def mean_ms(self) -> float:
        """Of the converted chunks: the silent ones take nothing and would hide a slow GPU."""
        converted = self.chunks - self.gated
        return 1000 * self.busy_s / converted if converted else 0.0

    @property
    def worst_ms(self) -> float:
        return 1000 * self.worst_s

    def __add__(self, later: RVCStats) -> RVCStats:
        return RVCStats(
            chunks=self.chunks + later.chunks,
            gated=self.gated + later.gated,
            late=self.late + later.late,
            failed=self.failed + later.failed,
            underruns=self.underruns + later.underruns,
            overflows=self.overflows + later.overflows,
            busy_s=self.busy_s + later.busy_s,
            worst_s=max(self.worst_s, later.worst_s),
            error=later.error or self.error,
        )


class RVCEffect(Effect):
    """RVC voice for the audio callback.

    `threaded=True` (real time): a worker thread converts chunks; `process` never
    waits and outputs silence if the worker is late (counted in `underruns`). A chunk
    that raises comes out silent too (`failed`, `error`) and the worker goes on with
    the next one, so a passing problem such as a full GPU does not end the voice.
    `threaded=False` (files, tests): chunks are converted inside `process`, so the
    result does not depend on the block size, and errors are raised.

    Call `start()` before the stream and `close()` after (or use `with`).
    """

    name = "rvc"

    def __init__(
        self,
        converter: StreamingConverter,
        threaded: bool = True,
        max_block: int = 8192,
        voice_name: str = "rvc",
    ) -> None:
        self.converter = converter
        self.voice_name = voice_name
        self.threaded = threaded
        chunk = converter.chunk
        margin = round(converter.stream.margin_s * SAMPLERATE) if threaded else 0
        # Output head start: one chunk (its input must arrive before it can be
        # converted) plus, in real time, the margin for the processing time.
        self.head_start = chunk + margin
        self.latency_samples = self.head_start + converter.delay_samples
        # The input ring holds more than the head start, so by the time it is full the
        # output has run dry and `_deficit` covers any input dropped (see `process`).
        self._in = RingBuffer(self.head_start + 3 * chunk + max_block)
        self._out = RingBuffer(self.head_start + 4 * chunk + max_block)
        self._chunk_in = np.zeros(chunk, dtype=np.float32)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._earlier = RVCStats()  # activations before the last reset
        self._clear_stats()
        self.reset()

    # -- control thread -------------------------------------------------------------

    def reset(self) -> None:
        """Clear all state. Stops and restarts the worker if it was running.

        The counters start again from 0; `session_stats` still adds them up.
        """
        running = self._thread is not None
        self.close()
        self.converter.reset()
        self._in.clear()
        self._out.clear()
        self._out.write(np.zeros(self.head_start, dtype=np.float32))
        self._deficit = 0
        self._idle_s = 0.0  # silence since the GPU last had work
        self._earlier = self.session_stats()
        self._clear_stats()
        if running:
            self.start()

    def _clear_stats(self) -> None:
        self.chunks = self.gated = self.late = self.underruns = self.overflows = self.failed = 0
        self.busy_s = self.worst_s = 0.0
        self.error: str | None = None  # last chunk failure, for the control thread to report

    def start(self) -> None:
        if self.threaded and self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._worker, name="rvc-worker", daemon=True)
            self._thread.start()

    def close(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None

    def __enter__(self) -> RVCEffect:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def set_pitch(self, pitch: float) -> None:
        """Change the pitch shift (semitones) from the next chunk on."""
        self.converter.conversion = replace(self.converter.conversion, pitch=pitch)

    def stats(self) -> RVCStats:
        """Counters since the last `reset`."""
        return RVCStats(
            chunks=self.chunks,
            gated=self.gated,
            late=self.late,
            failed=self.failed,
            underruns=self.underruns,
            overflows=self.overflows,
            busy_s=self.busy_s,
            worst_s=self.worst_s,
            error=self.error,
        )

    def session_stats(self) -> RVCStats:
        """Counters since the effect was created, over every activation."""
        return self._earlier + self.stats()

    def processing_ms(self) -> tuple[float, float]:
        """(mean, max) milliseconds per chunk since the last `reset`."""
        stats = self.stats()
        return stats.mean_ms, stats.worst_ms

    # -- worker -----------------------------------------------------------------------

    def _convert_ready_chunks(self) -> None:
        while self._in.available() >= self.converter.chunk:
            self._in.read_into(self._chunk_in)
            start = time.perf_counter()
            try:
                with GPU_LOCK:  # while another model records its graphs: silence, then recover
                    out = self.converter.process_chunk(self._chunk_in)
            except Exception as exc:
                if not self.threaded:
                    raise
                # Keep only text: the exception would hold on to GPU tensors.
                message = (str(exc).splitlines() or [""])[0]
                self.error = f"{type(exc).__name__}: {message}"
                self.failed += 1
                out = self.converter.silent_chunk()
            elapsed = time.perf_counter() - start
            self.busy_s += elapsed
            self.worst_s = max(self.worst_s, elapsed)
            self.gated += self.converter.gated
            self.late += elapsed > self.converter.stream.margin_s
            self.chunks += 1
            self._out.write(out)
            if self.threaded:
                self._keep_awake()

    def _keep_awake(self) -> None:
        """After the chunk is delivered, so that it is never late because of this."""
        stream = self.converter.stream
        self._idle_s = self._idle_s + stream.block_s if self.converter.gated else 0.0
        if not stream.awake_s or self._idle_s < stream.awake_s - 1e-6:
            return
        if self._in.available() >= self.converter.chunk:
            return  # behind: the next chunk is more urgent
        self._idle_s = 0.0
        # Nobody hears this: if the GPU fails, the next phrase will tell.
        with contextlib.suppress(Exception), GPU_LOCK:
            self.converter.keep_awake()

    def _worker(self) -> None:
        with torch.inference_mode():
            while not self._stop.is_set():
                if self._in.available() >= self.converter.chunk:
                    self._convert_ready_chunks()
                else:
                    time.sleep(0.002)

    # -- audio callback -------------------------------------------------------------

    def process(self, block: np.ndarray) -> np.ndarray:
        n = len(block)
        dropped = n - self._in.write(block[:, 0])
        if dropped:
            self.overflows += 1  # worker far behind: drop input rather than wait
            self._deficit -= dropped  # its output will never come: do not skip it later
        if not self.threaded:
            self._convert_ready_chunks()
        out = np.empty(n, dtype=np.float32)  # small; a reused buffer would alias between calls
        got = self._out.read_into(out)
        if got < n:
            out[got:] = 0
            self.underruns += 1
            self._deficit += n - got
        if self._deficit > 0:
            # After an underrun the output is late: drop audio to get the latency back.
            self._deficit -= self._out.skip(self._deficit)
        return out.reshape(-1, 1)
