"""Replay a network as one CUDA graph instead of thousands of small GPU launches.

One real-time RVC chunk launches ~2 700 small GPU operations. On Windows each
launch costs ~20 µs of CPU, so a chunk takes ~120 ms although the GPU itself
only works ~30 ms (measured on an RTX 3060, see ADR 0005). A CUDA graph records
those operations once and replays them with a single launch. That only works
when every call has the same input shapes, which is the case in real time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import torch

# Held while a graph is recorded and while the worker converts a chunk. PyTorch allows one
# recording at a time, and with its default capture mode GPU work in other threads is an
# error; recording also empties the cache of the whole process.
GPU_LOCK = threading.RLock()


class Graphed:
    """Wraps `fn(*tensors, **static) -> tensor`.

    It behaves exactly like `fn` until `arm()` is called. The next call on a CUDA
    device then records a graph for those input shapes and `static` arguments.
    Later calls with the same shapes replay the graph; any other call (offline
    conversion, CPU) runs `fn` as usual. If recording fails, `error` says why and
    everything keeps running through `fn`.
    """

    def __init__(self, fn: Callable[..., torch.Tensor], name: str = "") -> None:
        self.fn = fn
        self.name = name
        self.error: str | None = None
        self._armed = False
        self._graph: Any = None
        self._inputs: tuple[torch.Tensor, ...] = ()
        self._static: dict[str, Any] = {}
        self._output: torch.Tensor | None = None

    @property
    def active(self) -> bool:
        return self._graph is not None

    def arm(self) -> None:
        """Record a graph on the next CUDA call (run `fn` a few times before, to warm up)."""
        self.release()
        self._armed = True

    def release(self) -> None:
        self._graph = self._output = None
        self._inputs = ()
        self._armed = False
        self.error = None

    def _matches(self, inputs: tuple[torch.Tensor, ...], static: dict[str, Any]) -> bool:
        return (
            len(inputs) == len(self._inputs)
            and static == self._static
            and all(
                a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                for a, b in zip(inputs, self._inputs, strict=True)
            )
        )

    def _record(self, inputs: tuple[torch.Tensor, ...], static: dict[str, Any]) -> None:
        self._armed = False
        graph = torch.cuda.CUDAGraph()
        try:
            with GPU_LOCK, torch.inference_mode():
                held = tuple(t.clone() for t in inputs)
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    output = self.fn(*held, **static)
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"expected one tensor, got {type(output).__name__}")
        except Exception as exc:  # anything the graph cannot record: stay on the normal path
            self.error = f"{type(exc).__name__}: {exc}".splitlines()[0]
            return
        self._graph, self._inputs, self._static, self._output = graph, held, dict(static), output

    def __call__(self, *inputs: torch.Tensor, **static: Any) -> torch.Tensor:
        if self._armed and inputs and all(t.is_cuda for t in inputs):
            self._record(inputs, static)
        if self._graph is None or not self._matches(inputs, static):
            return self.fn(*inputs, **static)
        with torch.inference_mode():
            for held, new in zip(self._inputs, inputs, strict=True):
                held.copy_(new)
            self._graph.replay()
            # The graph always writes to the same tensor: hand out a copy.
            return self._output.clone()
