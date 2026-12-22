"""Session: the logic shared by `voicechange run` and the window."""

import pytest
from session_fakes import FakeEngine, FakeVoice

from voicechange import session as session_module
from voicechange.session import Session, SessionError, list_models, load_rvc


def test_start_and_stop_run_the_voice_worker():
    voice = FakeVoice()
    session = Session(FakeEngine, 1, 2, voice=voice)
    assert not session.running
    with session:
        assert session.running and session.engine.active
        assert voice.log == ["start"]
    assert not session.running and voice.log == ["start", "close"]
    session.stop()  # twice is fine
    assert voice.log == ["start", "close"]


def test_a_stream_that_does_not_open_leaves_no_worker_running(monkeypatch):
    monkeypatch.setattr(FakeEngine, "fail", RuntimeError("device busy"))
    voice = FakeVoice()
    session = Session(FakeEngine, 1, 2, voice=voice)
    with pytest.raises(RuntimeError, match="device busy"):
        session.start()
    assert voice.log == ["start", "close"] and not session.running


def test_select_prepares_the_new_voice_before_the_swap_and_stops_the_old_one_after():
    old, new = FakeVoice("old"), FakeVoice("new")
    order = []
    with Session(FakeEngine, 1, 2, voice=old) as session:
        session.engine.set_effect = lambda e: order.append((list(new.log), list(old.log)))
        assert session.select(new)
    assert order == [(["reset", "start"], ["start"])]


def test_selecting_the_active_voice_does_nothing():
    voice = FakeVoice()
    with Session(FakeEngine, 1, 2, voice=voice) as session:
        assert not session.select(voice)
        assert session.engine.switches == [] and "reset" not in voice.log


def test_select_none_is_passthrough():
    voice = FakeVoice()
    with Session(FakeEngine, 1, 2, voice=voice) as session:
        assert session.select(None)
        assert session.voice is None and voice.log[-1] == "close"


def test_switching_the_effect_off_keeps_the_voice_running():
    voice = FakeVoice()
    with Session(FakeEngine, 1, 2, voice=voice, enabled=False) as session:
        assert session.engine.bypass and not session.enabled
        session.enabled = True
        assert not session.engine.bypass and session.enabled
        session.enabled = False
        assert voice.log == ["start"]  # neither reset nor closed


def test_latency_adds_devices_and_voice():
    session = Session(FakeEngine, 1, 2, voice=FakeVoice(latency_samples=12_000))
    with session:
        assert session.latency_s == pytest.approx(0.28)


def test_list_models(tmp_path):
    for name in ("b.pth", "ahri/ahri.pth", "ahri/ahri.index", "predictors/rmvpe.pt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    assert list_models(tmp_path) == ["ahri/ahri.pth", "b.pth"]
    assert list_models(tmp_path / "missing") == []


def test_load_rvc_reports_a_missing_model(tmp_path):
    with pytest.raises(SessionError, match="model file not found"):
        load_rvc(tmp_path / "nope.pth", device="cpu")


def test_load_rvc_builds_a_threaded_effect_and_tells_its_steps(tmp_path, monkeypatch):
    from rvc_fakes import ConstantPitch, FakeEmbedder, save_fake_model

    from voicechange.rvc import converter as conv
    from voicechange.rvc.converter import ConversionParams
    from voicechange.rvc.model import load_model

    def from_files(cls, model_path, index_path=None, device=None, models_dir=None):
        return cls(load_model(model_path, "cpu"), FakeEmbedder(), ConstantPitch(), None)

    monkeypatch.setattr(conv.VoiceConverter, "from_files", classmethod(from_files))
    steps = []
    effect = load_rvc(
        save_fake_model(tmp_path / "voice.pth"),
        device="cpu",
        params=ConversionParams(pitch=3),
        notify=steps.append,
    )
    assert effect.threaded and effect.voice_name == "rvc voice"
    assert effect.converter.conversion.pitch == 3
    assert steps == ["No CUDA GPU in use: converting on CPU (slow).", "Warming up the model..."]
    effect.set_pitch(12)
    assert effect.converter.conversion.pitch == 12
    with pytest.raises(ValueError):
        effect.set_pitch(99)


def test_load_rvc_can_be_cancelled_before_the_warm_up(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "load_converter", lambda *a, **k: object())
    with pytest.raises(SessionError, match="cancelled"):
        load_rvc(tmp_path / "x.pth", cancelled=lambda: True)
