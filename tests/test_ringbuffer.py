import threading

import numpy as np
import pytest

from voicechange.audio.ringbuffer import RingBuffer


def test_write_then_read_in_order():
    rb = RingBuffer(8)
    assert rb.write(np.arange(5, dtype=np.float32)) == 5
    assert rb.available() == 5 and rb.free() == 3
    out = np.zeros(5, dtype=np.float32)
    assert rb.read_into(out) == 5
    np.testing.assert_array_equal(out, np.arange(5))
    assert rb.available() == 0


def test_write_stops_when_full_and_read_when_empty():
    rb = RingBuffer(4)
    assert rb.write(np.ones(6, dtype=np.float32)) == 4
    assert rb.write(np.ones(1, dtype=np.float32)) == 0
    out = np.full(6, 9.0, dtype=np.float32)
    assert rb.read_into(out) == 4
    np.testing.assert_array_equal(out[4:], [9, 9])  # untouched beyond what was read
    assert rb.read_into(out) == 0


def test_wraps_around_many_times():
    rb = RingBuffer(7)
    expected = np.arange(1000, dtype=np.float32)
    got = []
    pos = 0
    rng = np.random.default_rng(0)
    while pos < len(expected) or rb.available():
        pos += rb.write(expected[pos : pos + int(rng.integers(1, 6))])
        out = np.zeros(int(rng.integers(1, 6)), dtype=np.float32)
        got.append(out[: rb.read_into(out)].copy())
    np.testing.assert_array_equal(np.concatenate(got), expected)


def test_skip_and_clear():
    rb = RingBuffer(8)
    rb.write(np.arange(6, dtype=np.float32))
    assert rb.skip(2) == 2
    assert rb.skip(10) == 4
    rb.write(np.ones(3, dtype=np.float32))
    rb.clear()
    assert rb.available() == 0 and rb.free() == 8


def test_invalid_capacity():
    with pytest.raises(ValueError):
        RingBuffer(0)


def test_two_threads_lose_nothing():
    rb = RingBuffer(64)
    data = np.arange(200_000, dtype=np.float32)
    got = np.zeros_like(data)

    def producer():
        pos = 0
        while pos < len(data):
            pos += rb.write(data[pos : pos + 37])

    thread = threading.Thread(target=producer)
    thread.start()
    pos = 0
    while pos < len(data):
        pos += rb.read_into(got[pos : pos + 50])
    thread.join()
    np.testing.assert_array_equal(got, data)
