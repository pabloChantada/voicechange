import numpy as np
import pytest

from voicechange.bench import BenchResult, bench_effect, format_results, synthetic_voice
from voicechange.effects import create_effect


def test_synthetic_voice_format():
    x = synthetic_voice(1.0)
    assert x.dtype == np.float32 and x.shape == (48_000, 1)
    assert np.abs(x).max() == pytest.approx(0.5)


def test_bench_effect_measures_something():
    r = bench_effect("lp", create_effect("lowpass", {"cutoff_hz": 1000}), synthetic_voice(1.0))
    assert 0 < r.mean_ms <= r.p99_ms <= r.max_ms
    assert r.budget_ms == pytest.approx(10.667, abs=1e-3)
    assert r.ok


def test_rtf_and_verdict():
    fast = BenchResult("a", 512, mean_ms=1.0, p99_ms=1, max_ms=1, latency_ms=0)
    slow = BenchResult("b", 512, mean_ms=3.0, p99_ms=3, max_ms=3, latency_ms=0)
    assert fast.rtf == pytest.approx(0.09375)
    assert fast.ok and not slow.ok
    table = format_results([fast, slow])
    assert "OK" in table and "SLOW" in table


def test_bench_rvc_needs_at_least_one_chunk():
    from test_rvc_realtime import IdentityConverter

    from voicechange.bench import bench_rvc

    sc = IdentityConverter()
    with pytest.raises(ValueError, match="shorter than one chunk"):
        bench_rvc(sc, synthetic_voice(1.0)[: sc.chunk - 1])
    assert bench_rvc(sc, synthetic_voice(1.0)[: sc.chunk]).max_ms > 0
