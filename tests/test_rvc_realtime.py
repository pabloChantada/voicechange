"""Real-time RVC: chunking, SOLA/crossfade, latency and the threaded effect (CPU, fake models)."""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import SR, blockwise, make_harmonic, make_sine
from rvc_fakes import ConstantPitch, FakeEmbedder, save_fake_model
from scipy import signal

from voicechange.audio.io import process_audio, read_wav
from voicechange.rvc.converter import ConversionParams, VoiceConverter
from voicechange.rvc.model import load_model
from voicechange.rvc.realtime import RVCEffect, StreamingConverter, StreamParams

FIXTURE = Path(__file__).parent / "fixtures" / "voice.wav"
FAST = StreamParams(
    block_s=0.06, crossfade_s=0.02, extra_s=0.1, lookahead_s=0.02, margin_s=0.03, gate_db=-60
)


@pytest.fixture(scope="module")
def vc(tmp_path_factory):
    model = load_model(save_fake_model(tmp_path_factory.mktemp("rvc") / "m48.pth"), "cpu")
    return VoiceConverter(model, FakeEmbedder(), ConstantPitch(150.0))


class IdentityConverter(StreamingConverter):
    """'Converts' by returning the input itself: shows what chunking and stitching do.

    `jitter` delays each chunk's output by a random amount, like a model whose
    output is not perfectly aligned from one chunk to the next.
    """

    def __init__(self, stream=FAST, jitter=0, delay_s=0.0):
        self.jitter = jitter
        self.delay_s = delay_s
        self.rng = np.random.default_rng(0)
        super().__init__(None, ConversionParams(seed=None), stream)  # type: ignore[arg-type]

    def _synthesize(self):
        if self.delay_s:
            time.sleep(self.delay_s)
        n = self.cf + self.search + self.chunk
        d = self.look + int(self.rng.integers(0, self.jitter + 1))  # the lookahead is not played
        return self.window[len(self.window) - n - d : len(self.window) - d].copy()


def highpassed(x):
    sos = signal.butter(5, 48, btype="high", fs=SR, output="sos")
    return signal.sosfilt(sos, x[:, 0]).astype(np.float32)


# -- params ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_s": 0.125},  # not a multiple of 10 ms
        {"block_s": 0.0},
        {"crossfade_s": 0.0},
        {"crossfade_s": 0.2, "block_s": 0.1},
        {"extra_s": -0.1},
        {"lookahead_s": 0.025},
        {"lookahead_s": -0.01},
        {"margin_s": -1},
    ],
)
def test_invalid_stream_params(kwargs):
    with pytest.raises(ValueError):
        StreamParams(**kwargs)


def test_stream_params_sizes():
    p = StreamParams(block_s=0.12, crossfade_s=0.04, extra_s=0.5, lookahead_s=0.05)
    assert (p.block_frames, p.crossfade_frames, p.extra_frames) == (12, 4, 50)
    assert p.lookahead_frames == 5
    assert p.chunk == 5760


def test_default_rvc_latency():
    # 100 block + 80 margin + 30 crossfade + 10 search + 50 lookahead (ADR 0005).
    effect = RVCEffect(IdentityConverter(stream=StreamParams()))
    assert effect.latency_samples / SR == pytest.approx(0.27)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_graph_gives_the_same_audio(tmp_path):
    model = load_model(save_fake_model(tmp_path / "m48.pth"), "cuda")
    embedder = FakeEmbedder()
    vc = VoiceConverter(model, lambda audio, version: embedder(audio).cuda(), ConstantPitch(150.0))
    x = make_harmonic(150, 1.0)[:, 0]

    def convert(graphs):
        sc = StreamingConverter(vc, stream=FAST)
        for graphed in vc.graphed:
            graphed.release()
        sc.warmup(graphs=graphs)
        status = sc.graph_status()
        chunks = range(0, len(x) - sc.chunk + 1, sc.chunk)
        return np.concatenate([sc.process_chunk(x[i : i + sc.chunk]) for i in chunks]), status

    plain, status = convert(False)
    assert status == "CUDA graphs: synthesis off."
    graphed, status = convert(True)
    assert status == "CUDA graphs: synthesis on."
    assert np.abs(plain).max() > 0
    np.testing.assert_allclose(graphed, plain, atol=1e-5)


def test_lookahead_reaches_the_model_but_is_not_played(vc, monkeypatch):
    sc = StreamingConverter(vc, stream=FAST)
    seen = {}

    def spy(feats, pitch, pitchf, skip_head=None):
        seen["frames"], seen["skip"] = feats.shape[1], skip_head
        return np.zeros((feats.shape[1] - skip_head) * 480, dtype=np.float32)

    monkeypatch.setattr(vc, "_synthesize", spy)
    out = sc.process_chunk(make_harmonic(150, 0.06)[:, 0])
    # 10 extra + 2 crossfade + 1 search + 6 block + 2 lookahead frames of 10 ms.
    assert seen == {"frames": 21, "skip": 10}
    assert out.shape == (sc.chunk,)


# -- StreamingConverter with the fake model ------------------------------------------


def test_chunk_format(vc):
    sc = StreamingConverter(vc, stream=FAST)
    x = make_harmonic(150, 1.0)[:, 0]
    for i in range(0, len(x) - sc.chunk + 1, sc.chunk):
        y = sc.process_chunk(x[i : i + sc.chunk])
        assert y.dtype == np.float32 and y.shape == (sc.chunk,)
        assert np.isfinite(y).all() and np.abs(y).max() <= 1.0


def test_wrong_chunk_size(vc):
    sc = StreamingConverter(vc, stream=FAST)
    with pytest.raises(ValueError, match="expected"):
        sc.process_chunk(np.zeros(sc.chunk + 1, dtype=np.float32))


def test_silence_skips_the_model(vc, monkeypatch):
    sc = StreamingConverter(vc, stream=FAST)
    calls = []
    monkeypatch.setattr(sc, "_synthesize", lambda: calls.append(1))
    out = sc.process_chunk(np.zeros(sc.chunk, dtype=np.float32))
    assert calls == [] and sc.gated
    assert not out.any()


def test_gate_fades_out_the_held_back_tail():
    # -30 dB: the highpass rings a little after the sine stops, still well below that.
    sc = IdentityConverter(stream=replace(FAST, gate_db=-30))
    x = make_sine(220, 0.5)[:, 0]
    x[4 * sc.chunk :] *= 0.02  # -43 dBFS: under the gate, but not zero
    for i in range(0, 5 * sc.chunk, sc.chunk):
        sc.process_chunk(x[i : i + sc.chunk])
        assert not sc.gated  # chunk 5 is quiet, but the end of the loud part is still unplayed
    tail = sc.tail.copy()
    assert np.abs(tail).max() > 0.005
    out = sc.process_chunk(x[5 * sc.chunk : 6 * sc.chunk])
    assert sc.gated
    np.testing.assert_allclose(out[: sc.cf], tail * sc.fade_out)
    assert not out[sc.cf :].any()


@pytest.mark.parametrize("end_ms", range(600, 700, 10))
@pytest.mark.parametrize("stream", [FAST, StreamParams()], ids=["fast", "default"])
def test_gate_does_not_cut_the_end_of_speech(stream, end_ms):
    # A quiet voice (-40 dBFS) that stops at any point of a chunk must sound the same as
    # without the gate.
    x = 0.02 * make_sine(220, 1.0) / 0.5 * 0.707
    end = end_ms * SR // 1000
    x[end - 960 : end, 0] *= np.linspace(1, 0, 960, dtype=np.float32)
    x[end:] = 0
    outs = []
    for gate_db in (-55.0, -200.0):
        effect = RVCEffect(IdentityConverter(replace(stream, gate_db=gate_db)), threaded=False)
        outs.append(process_audio(effect, x)[:, 0])
    assert np.abs(outs[1][end - 1440 : end - 960]).max() > 0.01  # the ending is there to be cut
    np.testing.assert_allclose(outs[0], outs[1], atol=0.0018)  # the gate level, -55 dBFS


@pytest.mark.parametrize("end_ms", [600, 612, 625, 650, 688])
@pytest.mark.parametrize("lookahead_s", [0.05, 0.2, 0.5])
def test_gate_keeps_a_short_quiet_ending(lookahead_s, end_ms):
    # -50 dBFS, just over the gate: averaged over a long unplayed region it would look silent.
    x = 0.00894 * make_sine(220, 1.5)
    x[end_ms * SR // 1000 :] = 0
    last = []
    for gate_db in (-55.0, -200.0):
        stream = StreamParams(lookahead_s=lookahead_s, gate_db=gate_db)
        effect = RVCEffect(IdentityConverter(stream), threaded=False)
        y = process_audio(effect, x)[:, 0]
        last.append(np.nonzero(np.abs(y) > 0.003)[0][-1])
    assert last[1] - last[0] <= 0.005 * SR


def test_gate_still_mutes_the_room_noise_of_the_fixture():
    # The pauses of Chantada's recording (-59 to -80 dBFS) must keep skipping the GPU.
    x = read_wav(FIXTURE)[:, 0]
    sc = IdentityConverter(StreamParams())
    gated = []
    for i in range(0, len(x) - sc.chunk + 1, sc.chunk):
        sc.process_chunk(x[i : i + sc.chunk])
        gated.append(sc.gated)
    assert [i for i, g in enumerate(gated) if g and i > 0] == [1, 2, 3, 4, 45, 46]


def test_gate_still_mutes_the_pause_after_speech():
    sc = IdentityConverter(stream=StreamParams())
    x = 0.03 * make_sine(220, 2.0)[:, 0]  # voice level: a loud tone makes the highpass ring
    x[len(x) // 2 :] = 0
    gated = []
    for i in range(0, len(x), sc.chunk):
        sc.process_chunk(x[i : i + sc.chunk])
        gated.append(sc.gated)
    assert gated == [False] * 11 + [True] * 9  # one chunk later than the speech, no more


def test_warmup_leaves_a_clean_state(vc):
    sc = StreamingConverter(vc, stream=FAST)
    sc.warmup()
    assert not sc.window.any() and not sc.tail.any()


def test_crossfade_weights_sum_to_one():
    sc = IdentityConverter()
    np.testing.assert_allclose(sc.fade_in + sc.fade_out, 1.0, atol=1e-6)


# -- chunking + stitching: an identity "model" must come out unchanged ----------------


def test_identity_comes_out_delayed_by_the_declared_latency():
    effect = RVCEffect(IdentityConverter(), threaded=False)
    x = make_sine(220, 1.0)
    y = process_audio(effect, x, blocksize=512)  # aligned using latency_samples
    expected = highpassed(x)
    settled = 2 * effect.converter.chunk
    np.testing.assert_allclose(y[settled:, 0], expected[settled:], atol=1e-4)


def test_sola_hides_misaligned_chunks():
    # Each chunk arrives up to 5 ms late: without SOLA the joins would jump.
    sc = IdentityConverter(jitter=240)
    x = highpassed(make_sine(110, 2.0))
    out = np.concatenate(
        [sc.process_chunk(x[i : i + sc.chunk]) for i in range(0, len(x) - sc.chunk + 1, sc.chunk)]
    )
    steady = out[2 * sc.chunk :]
    max_step = 2 * np.pi * 110 / SR * 0.5  # largest sample-to-sample change of the sine
    assert np.abs(np.diff(steady)).max() < 1.5 * max_step


# -- RVCEffect ------------------------------------------------------------------------


def test_effect_same_output_for_any_block_size(vc):
    effect = RVCEffect(StreamingConverter(vc, stream=FAST), threaded=False)
    x = make_harmonic(150, 0.8)
    effect.reset()
    a = blockwise(effect, x, 256)
    effect.reset()
    b = blockwise(effect, x, 1024)
    assert a.dtype == np.float32 and a.shape == x.shape
    assert np.abs(a).max() > 0  # something was converted
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert effect.underruns == 0


def test_effect_declares_latency():
    sc = IdentityConverter()
    stitch = sc.cf + sc.search + sc.look
    assert sc.look == round(FAST.lookahead_s * SR)
    assert RVCEffect(sc, threaded=False).latency_samples == sc.chunk + stitch
    margin = round(FAST.margin_s * SR)
    assert RVCEffect(sc).latency_samples == sc.chunk + margin + stitch


def test_threaded_effect_keeps_up_without_underruns():
    effect = RVCEffect(IdentityConverter())
    x = make_sine(220, 1.0)
    out = []
    with effect:
        for i in range(0, len(x), 512):
            out.append(effect.process(x[i : i + 512]).copy())
            time.sleep(512 / SR)  # the callback's pace
    y = np.concatenate(out)
    assert effect.underruns == 0 and effect.overflows == 0
    assert effect.chunks >= len(x) // effect.converter.chunk - 2
    assert np.abs(y[effect.latency_samples :]).max() > 0.4


def test_callback_never_waits_for_a_slow_worker():
    effect = RVCEffect(IdentityConverter(delay_s=0.2))  # far slower than real time
    x = make_sine(220, 1.0)
    worst = 0.0
    with effect:
        for i in range(0, len(x), 512):
            start = time.perf_counter()
            effect.process(x[i : i + 512])
            worst = max(worst, time.perf_counter() - start)
            time.sleep(512 / SR)
    assert worst < 0.005
    assert effect.underruns > 0


def test_reset_restarts_the_worker():
    effect = RVCEffect(IdentityConverter())
    with effect:
        effect.process(make_sine(220, 0.2))
        effect.reset()
        assert effect._thread is not None and effect._thread.is_alive()
        assert effect.chunks == 0
    assert effect._thread is None


def test_processing_stats():
    effect = RVCEffect(IdentityConverter(), threaded=False)
    assert effect.processing_ms() == (0.0, 0.0)
    effect.process(make_sine(220, 0.3))
    mean, worst = effect.processing_ms()
    assert effect.chunks == 5 and 0 <= mean <= worst


# -- recovery after a stall ------------------------------------------------------------


@pytest.mark.parametrize("margin_s", [0.03, 1.0])
@pytest.mark.parametrize("stall_s", [0.3, 0.7, 1.5])
def test_latency_and_audio_come_back_after_a_long_stall(stall_s, margin_s):
    # The worker is driven by hand (never started), so the stall is exact and repeatable.
    effect = RVCEffect(IdentityConverter(stream=replace(FAST, margin_s=margin_s)))
    # Not periodic within the test: a wrong delay cannot look right by chance.
    t = np.arange(int(5 * SR)) / SR
    x = (0.5 * signal.chirp(t, 200, 5, 2000)).astype(np.float32).reshape(-1, 1)
    stall = range(int(0.5 * SR), int((0.5 + stall_s) * SR))
    out, underruns_at_resume = [], None
    for i in range(0, len(x) - 511, 512):
        out.append(effect.process(x[i : i + 512]))
        if i not in stall:
            effect._convert_ready_chunks()
            if i >= stall.stop and underruns_at_resume is None:
                underruns_at_resume = effect.underruns
    y = np.concatenate(out)[:, 0]
    if stall_s == 1.5:
        assert effect.overflows > 0  # longer than the input ring: input was dropped
    assert effect.underruns <= underruns_at_resume + 1  # no cuts once the worker is back
    settled = stall.stop + 2 * effect.latency_samples + SR // 2
    delayed = highpassed(x)[settled - effect.latency_samples : len(y) - effect.latency_samples]
    np.testing.assert_allclose(y[settled:], delayed, atol=2e-3)


# -- a chunk that fails ------------------------------------------------------------------


def fail_chunks(monkeypatch, converter, failing):
    """Make `converter` raise on the chunk numbers in `failing` (counting from 0)."""
    synthesize, calls = converter._synthesize, []

    def flaky():
        calls.append(1)
        if len(calls) - 1 in failing:
            raise RuntimeError("CUDA out of memory\nmore details")
        return synthesize()

    monkeypatch.setattr(converter, "_synthesize", flaky)


def test_worker_survives_a_failed_chunk(monkeypatch):
    effect = RVCEffect(IdentityConverter())
    fail_chunks(monkeypatch, effect.converter, {5, 6})
    x = make_sine(220, 1.5)
    out = []
    with effect:
        for i in range(0, len(x), 512):
            out.append(effect.process(x[i : i + 512]))
            time.sleep(512 / SR)
        assert effect._thread.is_alive()
    assert effect.failed == 2
    assert effect.error == "RuntimeError: CUDA out of memory"
    assert np.abs(np.concatenate(out)[-SR // 4 :]).max() > 0.4  # the voice is back


def test_failed_chunk_is_silent_and_keeps_the_latency(monkeypatch):
    effect = RVCEffect(IdentityConverter())
    fail_chunks(monkeypatch, effect.converter, {5, 6})
    x = make_sine(220, 1.0)
    out = []
    for i in range(0, len(x) - 511, 512):
        out.append(effect.process(x[i : i + 512]))
        effect._convert_ready_chunks()
    y = np.concatenate(out)[:, 0]
    assert effect.underruns == 0
    first = effect.head_start + 5 * effect.converter.chunk
    last = first + 2 * effect.converter.chunk
    assert not y[first + effect.converter.cf : last].any()
    assert np.abs(np.diff(y)).max() < 0.03  # fades out and in: no click
    late = slice(last + effect.converter.chunk, None)
    delayed = np.concatenate([np.zeros(effect.latency_samples), highpassed(x)])[: len(y)]
    np.testing.assert_allclose(y[late], delayed[late], atol=1e-4)


def test_offline_mode_raises_errors(monkeypatch):
    effect = RVCEffect(IdentityConverter(), threaded=False)
    fail_chunks(monkeypatch, effect.converter, {0})
    with pytest.raises(RuntimeError, match="out of memory"):
        effect.process(make_sine(220, 0.2))


def test_reset_forgets_the_error(monkeypatch):
    effect = RVCEffect(IdentityConverter())
    fail_chunks(monkeypatch, effect.converter, {0})
    effect.process(make_sine(220, 0.1))
    effect._convert_ready_chunks()
    assert effect.error is not None
    effect.reset()
    assert effect.error is None and effect.failed == 0


def test_session_stats_add_up_all_activations(monkeypatch):
    effect = RVCEffect(IdentityConverter())
    fail_chunks(monkeypatch, effect.converter, {0})
    block = make_sine(220, 1.0)
    effect.process(block)  # more than both rings hold: one overflow and one underrun
    effect._convert_ready_chunks()
    first = effect.session_stats()
    assert (first.underruns, first.overflows, first.failed) == (1, 1, 1)
    assert first.chunks == effect.chunks > 0 and first.worst_ms >= first.mean_ms > 0

    effect.reset()  # what pressing 0 and then m does
    assert effect.session_stats() == first
    effect.process(block)
    effect._convert_ready_chunks()
    total = effect.session_stats()
    assert (total.underruns, total.overflows, total.failed) == (2, 2, 1)
    assert total.chunks == first.chunks + effect.chunks
    assert total.error == "RuntimeError: CUDA out of memory"


def test_voice_is_silent_while_another_model_records_its_graphs_and_then_recovers():
    from voicechange.rvc.cudagraph import GPU_LOCK

    effect = RVCEffect(IdentityConverter())
    x = make_sine(220, 3.0)
    out = []
    with effect:
        for i in range(0, len(x) - 511, 512):
            if i == 94 * 512:  # ~1.0 s
                GPU_LOCK.acquire()
            if i == 160 * 512:  # ~1.7 s
                GPU_LOCK.release()
            out.append(effect.process(x[i : i + 512]))
            time.sleep(512 / SR)
    y = np.concatenate(out)[:, 0]
    paused = y[int(1.4 * SR) : 160 * 512]
    assert not paused.any()  # silence, not the real voice
    assert effect.failed == 0
    assert np.sqrt(np.mean(y[-SR // 2 :] ** 2)) > 0.3


def test_silent_chunks_do_not_lower_the_mean_time():
    from voicechange.rvc.realtime import RVCStats

    # Chantada's first live session: it said 19 ms, and the GPU needed 51.
    stats = RVCStats(chunks=948, gated=587, busy_s=0.0193 * 948)
    assert stats.mean_ms == pytest.approx(50.7, abs=0.1)
    assert RVCStats(chunks=5, gated=5).mean_ms == 0


def test_stats_count_the_chunks_over_the_margin():
    slow, fast = (
        RVCEffect(IdentityConverter(StreamParams(margin_s=margin)), threaded=False)
        for margin in (0.0, 10.0)
    )
    for effect in (slow, fast):
        effect.process(make_sine(220, 0.3))
        effect.reset()
    assert slow.session_stats().late == slow.session_stats().chunks > 0
    assert fast.session_stats().late == 0


# -- keeping the GPU awake in silence --------------------------------------------------


class AwakeConverter(IdentityConverter):
    wakes = 0

    def keep_awake(self):
        self.wakes += 1


def run_worker_on(effect, x):
    """What the worker does with `x`, without its thread."""
    out = []
    for i in range(0, len(x), effect.converter.chunk):
        out.append(effect.process(x[i : i + effect.converter.chunk]))
        effect._convert_ready_chunks()
    return np.concatenate(out)


@pytest.mark.parametrize("awake_s, wakes", [(0.06, 10), (0.18, 3), (0.0, 0)])
def test_the_gpu_gets_work_in_silence_and_nothing_is_heard(awake_s, wakes):
    effect = RVCEffect(AwakeConverter(replace(FAST, awake_s=awake_s)))
    out = run_worker_on(effect, np.zeros((10 * effect.converter.chunk, 1), dtype=np.float32))
    assert effect.gated == 10 and effect.converter.wakes == wakes
    assert not out.any() and effect.late == 0


def test_no_extra_gpu_work_while_there_is_voice():
    effect = RVCEffect(AwakeConverter())
    run_worker_on(effect, make_sine(220, 0.6))
    assert effect.gated == 0 and effect.converter.wakes == 0


def test_files_do_not_keep_the_gpu_awake():
    effect = RVCEffect(AwakeConverter(), threaded=False)
    run_worker_on(effect, np.zeros((SR, 1), dtype=np.float32))
    assert effect.gated > 0 and effect.converter.wakes == 0


def test_a_failure_while_keeping_awake_does_not_end_the_voice(monkeypatch):
    effect = RVCEffect(AwakeConverter())

    def fail():
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(effect.converter, "keep_awake", fail)
    run_worker_on(effect, np.zeros((SR // 2, 1), dtype=np.float32))
    out = run_worker_on(effect, make_sine(220, 0.5))
    assert np.abs(out).max() > 0.4 and effect.failed == 0


def test_keep_awake_runs_the_model_only_on_a_gpu(vc, monkeypatch):
    from types import SimpleNamespace

    converter = StreamingConverter(vc, stream=FAST)
    calls = []
    monkeypatch.setattr(converter, "_synthesize", lambda: calls.append(1))
    converter.keep_awake()
    assert not calls
    converter.vc = SimpleNamespace(device=torch.device("cuda"))
    converter.keep_awake()
    assert calls == [1]
