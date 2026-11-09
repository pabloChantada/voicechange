"""Single-producer, single-consumer ring buffer of float32 samples, without locks.

One thread only writes, another only reads. Each side owns one counter
(`_written` / `_read`, both ever-growing) and updates it *after* copying the
data, so the other side never sees samples that are not there yet. Under the
GIL a Python int assignment is atomic, so no lock is needed: the audio callback
never waits for the worker thread, and the other way round.
"""

from __future__ import annotations

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._data = np.zeros(capacity, dtype=np.float32)
        self._written = 0  # only the producer changes it
        self._read = 0  # only the consumer changes it

    def available(self) -> int:
        """Samples ready to read."""
        return self._written - self._read

    def free(self) -> int:
        return self.capacity - self.available()

    # -- producer ---------------------------------------------------------------

    def write(self, samples: np.ndarray) -> int:
        """Copy as many samples as fit. Returns how many were written."""
        n = min(len(samples), self.free())
        start = self._written % self.capacity
        first = min(n, self.capacity - start)
        self._data[start : start + first] = samples[:first]
        self._data[: n - first] = samples[first:n]
        self._written += n
        return n

    # -- consumer ---------------------------------------------------------------

    def read_into(self, out: np.ndarray) -> int:
        """Fill `out` with up to `len(out)` samples. Returns how many were read."""
        n = min(len(out), self.available())
        start = self._read % self.capacity
        first = min(n, self.capacity - start)
        out[:first] = self._data[start : start + first]
        out[first:n] = self._data[: n - first]
        self._read += n
        return n

    def clear(self) -> None:
        """Empty the buffer. Only safe while neither side is running."""
        self._read = self._written = 0

    def skip(self, n: int) -> int:
        """Drop up to `n` samples without reading them. Returns how many were dropped."""
        n = min(n, self.available())
        self._read += n
        return n
