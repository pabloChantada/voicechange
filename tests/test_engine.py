"""Contract tests for `audio/engine.py`.

These call `AudioEngine._callback` directly with fake buffers, so they need no
audio device. The whole module is skipped until engine.py exists.
"""

import time

import numpy as np
import pytest

try:
    from voicechange.audio import engine as engine_module
    from voicechange.audio.engine import FADE, AudioEngine
except ModuleNotFoundError as exc:
    if exc.name != "voicechange.audio.engine":
        raise
    pytest.skip("audio/engine.py is not written yet", allow_module_level=True)
except OSError as exc:  # PortAudio missing (e.g. WSL without libportaudio2)
    pytest.skip(f"audio backend not available: {exc}", allow_module_level=True)


class FakeStatus:
    """Stand-in for sounddevice.CallbackFlags."""

    def __init__(self, input_overflow: bool = False, output_underflow: bool = False) -> None:
        self.input_overflow = input_overflow
        self.output_underflow = output_underflow
        self.input_underflow = False
        self.output_overflow = False
        self.priming_output = False

    def __bool__(self) -> bool:
        return self.input_overflow or self.output_underflow


def make_engine(blocksize: int = 512) -> AudioEngine:
    return AudioEngine(input_device=0, output_device=1, blocksize=blocksize, samplerate=48_000)


def call(engine: AudioEngine, indata: np.ndarray, status: FakeStatus | None = None) -> np.ndarray:
    outdata = np.full_like(indata, 9.0)  # garbage: the callback must overwrite all of it
    engine._callback(indata, outdata, len(indata), None, status or FakeStatus())
    return outdata


def test_init_does_not_open_a_stream(monkeypatch):
    import sounddevice as sd

    def forbidden(*args, **kwargs):
        raise AssertionError("AudioEngine.__init__ must not open a stream")

    for name in ("Stream", "InputStream", "OutputStream", "RawStream"):
        monkeypatch.setattr(sd, name, forbidden)
        if hasattr(engine_module, name):
            monkeypatch.setattr(engine_module, name, forbidden)
    make_engine()


def test_counters_start_at_zero():
    engine = make_engine()
    assert engine.input_overflows == 0
    assert engine.output_underflows == 0


def test_callback_is_passthrough(sine):
    engine = make_engine()
    indata = sine(440, 512 / 48_000)
    outdata = call(engine, indata)
    np.testing.assert_array_equal(outdata, indata)
    assert outdata.dtype == np.float32
    assert outdata.shape == (512, 1)


@pytest.mark.parametrize("frames", [256, 512, 1024, 333, 1])
def test_callback_handles_any_block_size(frames):
    engine = make_engine(blocksize=512)
    indata = np.linspace(-1, 1, frames, dtype=np.float32).reshape(-1, 1)
    np.testing.assert_array_equal(call(engine, indata), indata)


def test_callback_does_not_keep_a_reference_to_indata():
    # PortAudio reuses its buffers: copy the samples, don't alias the array.
    engine = make_engine()
    indata = np.ones((256, 1), dtype=np.float32)
    outdata = call(engine, indata)
    indata[:] = 0
    assert np.all(outdata == 1)


def test_callback_counts_overflows_and_underflows():
    engine = make_engine()
    block = np.zeros((256, 1), dtype=np.float32)
    call(engine, block, FakeStatus(input_overflow=True))
    call(engine, block, FakeStatus(input_overflow=True, output_underflow=True))
    call(engine, block, FakeStatus())
    call(engine, block, FakeStatus(output_underflow=True))
    assert engine.input_overflows == 2
    assert engine.output_underflows == 2


def test_callback_is_fast():
    # Budget for 256 samples at 48 kHz is 5.3 ms; a passthrough should be far below.
    engine = make_engine()
    block = np.zeros((256, 1), dtype=np.float32)
    out = np.zeros_like(block)
    n = 2000
    start = time.perf_counter()
    for _ in range(n):
        engine._callback(block, out, 256, None, FakeStatus())
    per_block_ms = 1000 * (time.perf_counter() - start) / n
    assert per_block_ms < 0.1


class Halve:
    """Minimal effect for engine tests: multiplies by 0.5."""

    latency_samples = 0

    def __init__(self):
        self.calls = 0

    def process(self, block):
        self.calls += 1
        return block * np.float32(0.5)


def test_callback_applies_the_effect(sine):
    effect = Halve()
    engine = AudioEngine(0, 1, blocksize=512, samplerate=48_000, effect=effect)
    indata = sine(440, 512 / 48_000)
    np.testing.assert_allclose(call(engine, indata), indata * 0.5)
    assert effect.calls == 1


def test_set_effect_switches_between_blocks(sine):
    engine = make_engine()
    indata = sine(440, 256 / 48_000)
    np.testing.assert_array_equal(call(engine, indata), indata)
    engine.set_effect(Halve())
    np.testing.assert_allclose(call(engine, indata), indata * 0.5)
    engine.set_effect(None)
    np.testing.assert_array_equal(call(engine, indata), indata)


@pytest.mark.parametrize("name", ["radio", "robot", "grave", "ardilla"])
def test_callback_with_presets_is_fast_and_safe(name):
    from voicechange.presets import load_preset

    engine = AudioEngine(0, 1, blocksize=512, samplerate=48_000, effect=load_preset(name))
    block = np.random.default_rng(0).uniform(-0.5, 0.5, (512, 1)).astype(np.float32)
    out = np.zeros_like(block)
    n = 300
    start = time.perf_counter()
    for _ in range(n):
        engine._callback(block, out, 512, None, FakeStatus())
    per_block_ms = 1000 * (time.perf_counter() - start) / n
    assert per_block_ms < 2.7  # SPEC §6
    assert out.dtype == np.float32 and np.all(np.isfinite(out)) and np.abs(out).max() <= 1.0


@pytest.mark.audio_device
def test_real_stream_with_default_devices():
    import sounddevice as sd

    inp, out = sd.default.device
    engine = AudioEngine(input_device=inp, output_device=out, blocksize=512, samplerate=48_000)
    with engine:
        lat_in, lat_out = engine.latency
        time.sleep(1.0)
    assert lat_in >= 0 and lat_out > 0  # some backends (ALSA on WSL) report 0 input latency
    assert engine.input_overflows >= 0 and engine.output_underflows >= 0


class Double:
    """Effect that doubles the signal and remembers how many blocks it got."""

    blocks = 0

    def process(self, block):
        self.blocks += 1
        return 2 * block


def test_bypass_lets_the_voice_through_but_keeps_feeding_the_effect(sine):
    engine = make_engine()
    engine.effect = Double()
    indata = sine(440, 512 / 48_000)
    np.testing.assert_array_equal(call(engine, indata), 2 * indata)
    engine.bypass = True
    np.testing.assert_array_equal(call(engine, indata)[FADE:], indata[FADE:])
    np.testing.assert_array_equal(call(engine, indata), indata)
    assert engine.effect.blocks == 3  # an RVC voice is ready the moment bypass ends


class Constant:
    """An effect whose output has nothing to do with the input."""

    def __init__(self, value):
        self.value = value

    def process(self, block):
        return np.full_like(block, self.value)


@pytest.mark.parametrize("frames", [1, 100, 256, 512, 1024])
def test_switching_the_effect_on_and_off_does_not_click(frames):
    engine = make_engine()
    engine.effect = Constant(-0.5)
    indata = np.full((frames, 1), 0.5, dtype=np.float32)  # the real voice: as far as it gets
    blocks = 2000 // frames + 1
    out = [call(engine, indata) for _ in range(blocks)]
    for engine.bypass in (True, False):
        out += [call(engine, indata) for _ in range(blocks)]
    y = np.concatenate(out)[:, 0]
    assert np.abs(np.diff(y)).max() < 0.01  # was 1.0
    n = blocks * frames
    assert np.all(y[:n] == -0.5) and np.all(y[n + FADE : 2 * n] == 0.5)
    # Going on, the real voice only fades out, and is gone after FADE samples.
    assert np.all(np.diff(y[2 * n - 1 :]) <= 0) and np.all(y[2 * n + FADE :] == -0.5)


def test_fade_is_a_few_milliseconds():
    assert 5 <= 1000 * FADE / 48_000 <= 10


@pytest.mark.parametrize("bypass", [True, False])
def test_the_first_block_has_no_fade(bypass):
    # Otherwise starting with the effect on would let the real voice out for a moment.
    engine = make_engine()
    engine.effect, engine.bypass = Constant(-0.5), bypass
    out = call(engine, np.full((64, 1), 0.5, dtype=np.float32))
    assert np.all(out == (0.5 if bypass else -0.5))


def test_changing_its_mind_in_the_middle_of_a_fade():
    engine = make_engine()
    engine.effect = Constant(-0.5)
    indata = np.full((100, 1), 0.5, dtype=np.float32)
    out = [call(engine, indata)]
    for engine.bypass in (True, False, True, False):
        out.append(call(engine, indata))
    out += [call(engine, indata) for _ in range(5)]
    y = np.concatenate(out)[:, 0]
    assert np.abs(np.diff(y)).max() < 0.01 and y[-1] == -0.5


def test_peak_follows_the_input_and_falls_slowly():
    engine = make_engine()
    assert engine.peak == 0.0
    loud = np.zeros((512, 1), dtype=np.float32)
    loud[100] = -0.8  # negative peaks count too
    call(engine, loud)
    assert type(engine.peak) is float and engine.peak == pytest.approx(0.8)
    quiet = np.zeros((512, 1), dtype=np.float32)
    call(engine, quiet)
    assert 0.5 < engine.peak < 0.8  # a slow reader still sees the last word
    for _ in range(100):
        call(engine, quiet)
    assert engine.peak < 0.001


def test_active_is_false_without_a_stream():
    assert make_engine().active is False


def test_stream_is_closed_even_if_stopping_it_fails():
    # A device unplugged while running can make stop() raise.
    class Stream:
        closed = False

        def stop(self):
            raise RuntimeError("device is gone")

        def close(self):
            self.closed = True

    engine = make_engine()
    engine.stream = stream = Stream()
    with pytest.raises(RuntimeError):
        engine.__exit__(None, None, None)
    assert stream.closed and engine.stream is None


def test_a_stream_that_does_not_start_is_closed(monkeypatch):
    streams = []

    class Stream:
        def __init__(self, **kwargs):
            self.closed = False
            streams.append(self)

        def start(self):
            raise RuntimeError("device busy")

        def close(self):
            self.closed = True

    monkeypatch.setattr(engine_module.sd, "Stream", Stream)
    engine = make_engine()
    for _ in range(3):
        with pytest.raises(RuntimeError, match="device busy"):
            engine.__enter__()
        assert engine.stream is None and not engine.active
    assert [s.closed for s in streams] == [True] * 3
