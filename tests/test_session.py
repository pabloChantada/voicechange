"""Session: the logic shared by `voicechange run` and the window."""

import pytest
from session_fakes import FakeEngine, FakeVoice

from voicechange import session as session_module
from voicechange.session import (
    TAIL_MARGIN_S,
    FailureWatch,
    Session,
    SessionError,
    find_index,
    list_models,
    load_rvc,
)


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


def test_tail_covers_the_input_delay_the_voice_and_two_blocks():
    # Push-to-talk keeps the effect on this long after the key is released.
    voice = FakeVoice(latency_samples=4800)
    session = Session(FakeEngine, 1, 2, blocksize=512, voice=voice)
    assert session.tail_s >= 0.1  # also before the stream is open
    with session:
        assert session.tail_s == pytest.approx(0.1 + 0.010 + 2 * 512 / 48_000 + TAIL_MARGIN_S)
        engine = session.engine
        del engine.latency  # asked once, at the start: a closing stream cannot break the key
        assert session.tail_s > 0.1


def test_tail_covers_devices_slower_than_they_report():
    # ADR 0005: 124 ms measured for the round trip, 55 reported. All of the difference may
    # be in the input: what is said when the key is released is that late.
    with Session(FakeEngine, 1, 2, voice=FakeVoice(latency_samples=0)) as session:
        assert session.tail_s >= session.device_latency[0] + (0.124 - 0.055)


def test_the_audio_stops_before_waiting_for_the_voice():
    voice = FakeVoice()
    session = Session(FakeEngine, 1, 2, voice=voice)
    session.start()
    session.stop_audio()
    assert not session.engine.active and "close" not in voice.log
    session.close_voice()
    assert voice.log[-1] == "close"


def test_list_models_leaves_out_the_files_of_training(tmp_path):
    for name in ("ahri.pth", "training/ahri/ahri_e0010.pth", "pretrained_v2/f0G48k.pth"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    assert list_models(tmp_path) == ["ahri.pth"]


def test_find_index_prefers_the_one_with_the_name_of_the_model(tmp_path):
    for name in ("ahri.pth", "ahri.index", "lux.pth", "lux.index", "other.pth"):
        (tmp_path / name).touch()
    assert find_index(tmp_path / "lux.pth") == tmp_path / "lux.index"
    assert find_index(tmp_path / "other.pth") is None  # two candidates: none is taken


def test_find_index_never_takes_the_one_of_another_model(tmp_path):
    for name in ("goku.pth", "v.pth", "v.index"):
        (tmp_path / name).touch()
    assert find_index(tmp_path / "goku.pth") is None
    (tmp_path / "mv_200e.pth").touch()
    (tmp_path / "mv.index").touch()  # as Applio names them
    assert find_index(tmp_path / "mv_200e.pth") == tmp_path / "mv.index"


def test_find_index_for_one_epoch_of_a_training(tmp_path):
    for name in ("v_e0010.pth", "v_e0020.pth", "v.index"):
        (tmp_path / name).touch()
    assert find_index(tmp_path / "v_e0010.pth") == tmp_path / "v.index"


def test_find_index_takes_the_only_one(tmp_path):
    (tmp_path / "added_IVF.index").touch()
    assert find_index(tmp_path / "ahri.pth") == tmp_path / "added_IVF.index"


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


# -- telling the user about a voice that fails -------------------------------------------


class Watched:
    """A FailureWatch with a voice and a clock driven by the test."""

    def __init__(self):
        self.now = 0.0
        self.voice = FakeVoice()
        self.watch = FailureWatch(clock=lambda: self.now)

    def at(self, now, error=None):
        self.now = now
        if error is not None:
            self.voice.failed += 1
            self.voice.error = error
        return self.watch.check(self.voice)


def test_a_failure_is_told_once_while_it_lasts():
    w = Watched()
    assert w.at(0) is None and not w.watch.failing
    assert w.at(1, "OOM") == "OOM" and w.watch.failing
    assert [w.at(1 + 0.1 * i, "OOM") for i in range(1, 300)] == [None] * 299


def test_a_failure_that_comes_back_is_told_again():
    w = Watched()
    assert w.at(0, "OOM") == "OOM"
    assert w.at(5) is None and not w.watch.failing  # it works again
    assert w.at(60, "OOM") == "OOM" and w.watch.failing


def test_a_different_error_is_told():
    w = Watched()
    w.at(0, "OOM")
    assert w.at(20, "OOM") == "OOM"  # resumed
    assert w.at(20.1, "device lost") is None  # too soon after the last one...
    assert w.at(29.9, "device lost") is None
    assert w.at(30, "device lost") == "device lost"  # ...but not forgotten


def test_errors_that_alternate_do_not_flood():
    w = Watched()
    told = [w.at(0.1 * i, "AB"[i % 2]) for i in range(600)]  # one minute
    assert sum(t is not None for t in told) == 6


def test_a_late_message_carries_the_newest_error():
    w = Watched()
    w.at(0, "OOM")
    w.at(3, "device lost")
    assert w.at(12) == "device lost"


def test_choosing_a_voice_again_starts_from_zero():
    w = Watched()
    w.at(0, "OOM")
    w.watch.check(None)  # passthrough
    w.voice.failed, w.voice.error = 0, None  # reset() when it is chosen again
    assert w.at(1) is None
    assert w.at(2, "OOM") == "OOM"


def test_a_healthy_voice_without_counters_is_fine():
    from voicechange.presets import load_preset

    watch = FailureWatch()
    assert watch.check(load_preset("radio")) is None and not watch.failing
