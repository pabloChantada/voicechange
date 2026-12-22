import numpy as np
import pytest
import soundfile as sf
import torch
from conftest import SR, make_harmonic
from training_fakes import HYPER, CountingEmbedder, parts, write_clips

from voicechange.rvc.training.batches import collate, epoch_batches
from voicechange.rvc.training.clips import cut, load_clips, normalize
from voicechange.rvc.training.config import Hyper, Stopped, TrainingError, check_name
from voicechange.rvc.training.features import build_dataset, make_item

CPU = torch.device("cpu")


def build(clips, cache, notify=lambda m: None, should_stop=lambda: False):
    return build_dataset(
        clips,
        cache,
        HYPER,
        CPU,
        parts().make_extractors,
        notify,
        lambda done, total: None,
        should_stop,
    )


# -- names ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ahri", "Ahri_2", "my voice", "a.b"])
def test_good_names(name):
    assert check_name(name) == name


@pytest.mark.parametrize(
    "name", ["", " ", "..", "../x", "a/b", "a\\b", "C:x", "nul", "COM1", "con.x", "a.", "a ", "ñ"]
)
def test_bad_names(name):
    with pytest.raises(TrainingError, match="name of a model"):
        check_name(name)


# -- clips ---------------------------------------------------------------------------------


@pytest.mark.parametrize("seconds", [0.6, 3.0, 3.3, 3.4, 6.0, 9.7, 10.0])
def test_cut_loses_nothing_and_overlaps(seconds):
    audio = np.arange(round(seconds * SR), dtype=np.float64)
    pieces = cut(audio)
    assert pieces[0][0] == 0 and pieces[-1][-1] == len(audio) - 1
    for a, b in zip(pieces, pieces[1:], strict=False):
        assert len(a) == 3 * SR
        assert a[-1] - b[0] + 1 == pytest.approx(0.3 * SR, abs=1)
    assert len(pieces[-1]) <= round(3.3 * SR)
    assert len(pieces) == 1 or len(pieces[-1]) > 0.5 * SR


def test_normalize_is_like_applio():
    x = np.array([0.0, 0.1, -0.5])
    assert normalize(x) == pytest.approx(x / 0.5 * 0.675 + 0.25 * x)


def test_bad_clips_are_named_and_skipped(tmp_path):
    folder = write_clips(tmp_path / "clips", (6.0, 6.0))
    (folder / "broken.wav").write_bytes(b"RIFF nothing")
    sf.write(folder / "empty.wav", np.zeros(0), SR)
    sf.write(folder / "silent.wav", np.zeros(SR * 4), SR)
    sf.write(folder / "short.wav", make_harmonic(100, 0.2), SR)
    bad = make_harmonic(100, 4.0)
    bad[100] = np.nan
    sf.write(folder / "nan.wav", bad, SR, subtype="FLOAT")
    (folder / "notes.txt").write_text("hello")
    said = []
    clips = load_clips(folder, said.append)
    assert clips.files == 2 and clips.seconds == pytest.approx(12)
    text = "\n".join(said)
    for name in ("broken", "empty", "silent", "short", "nan"):
        assert f"{name}.wav" in text
    assert "notes" not in text
    assert "10 minutes" in text  # little audio


def test_a_silent_part_of_a_clip_is_not_amplified(tmp_path):
    (tmp_path / "c").mkdir()
    audio = np.concatenate([make_harmonic(100, 9.0)[:, 0], np.zeros(4 * SR)])
    sf.write(tmp_path / "c" / "a.wav", audio, SR)
    said = []
    clips = load_clips(tmp_path / "c", said.append)
    assert "silent part of a.wav" in "\n".join(said)
    assert all(np.abs(s).max() > 0.5 for s in clips.slices)


def test_not_enough_audio(tmp_path):
    with pytest.raises(TrainingError, match="only 4.0 s"):
        load_clips(write_clips(tmp_path / "a", (4.0,)), lambda m: None)
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "x.wav").write_bytes(b"no")
    with pytest.raises(TrainingError, match="none of the 1 files"):
        load_clips(tmp_path / "b", lambda m: None)
    with pytest.raises(TrainingError, match="folder not found"):
        load_clips(tmp_path / "c", lambda m: None)


def test_the_parent_folder_of_dataset_is_not_used(tmp_path):
    write_clips(tmp_path / "clips")
    write_clips(tmp_path / "rejected")
    with pytest.raises(TrainingError, match="Did you mean .*clips"):
        load_clips(tmp_path, lambda m: None)


# -- features ------------------------------------------------------------------------------


def test_features_are_cached_and_a_damaged_entry_is_made_again(tmp_path):
    clips = load_clips(write_clips(tmp_path / "clips"), lambda m: None)
    CountingEmbedder.calls = 0
    first = build(clips, tmp_path / "cache")
    pieces = CountingEmbedder.calls
    assert pieces == len(clips.slices) + 2  # the silence and the sample
    again = build(clips, tmp_path / "cache")
    assert CountingEmbedder.calls == pieces
    victim = next((tmp_path / "cache").iterdir())
    victim.write_bytes(victim.read_bytes()[:100])
    fixed = build(clips, tmp_path / "cache")
    assert CountingEmbedder.calls == pieces + 1
    for other in (again, fixed):
        assert other.fingerprint == first.fingerprint
        for a, b in zip(first.items, other.items, strict=True):
            assert torch.equal(a.phone, b.phone) and torch.equal(a.pitchf, b.pitchf)


def test_stopping_while_analyzing_keeps_what_was_done(tmp_path):
    clips = load_clips(write_clips(tmp_path / "clips"), lambda m: None)
    CountingEmbedder.calls = 0
    with pytest.raises(Stopped):
        build(clips, tmp_path / "cache", should_stop=lambda: CountingEmbedder.calls == 2)
    build(clips, tmp_path / "cache")
    assert CountingEmbedder.calls == len(clips.slices) + 2


def test_silences_teach_the_model_but_are_not_in_the_index(tmp_path):
    clips = load_clips(write_clips(tmp_path / "clips"), lambda m: None)
    data = build(clips, tmp_path / "cache")
    silences = [i for i in data.items if i.audio.abs().max() == 0]
    assert len(silences) == 2 and len(data.items) == len(clips.slices) + 2
    assert (silences[0].pitch == 1).all() and (silences[0].pitchf == 0).all()
    assert len(data.vectors) == sum((round(len(s) / 3) - 80) // 320 for s in clips.slices)
    assert np.abs(data.vectors).max(axis=1).min() > 0  # the fake gives zeros for silence


def test_the_fingerprint_changes_with_the_clips(tmp_path):
    folder = write_clips(tmp_path / "clips")
    first = build(load_clips(folder, lambda m: None), tmp_path / "cache")
    write_clips(folder, (4.0, 5.0, 3.5))
    second = build(load_clips(folder, lambda m: None), tmp_path / "cache")
    assert first.fingerprint != second.fingerprint


def test_item_is_aligned_like_applio():
    # 3 s: ContentVec gives 149 frames of 20 ms, the spectrogram 300 of 10 ms and RMVPE 301.
    item = make_item(np.ones(3 * SR, np.float32), np.ones((149, 768)), np.full(301, 200.0), HYPER)
    assert item.frames == len(item.pitch) == len(item.pitchf) == 298
    assert item.pitch.dtype == torch.int64


# -- batches -------------------------------------------------------------------------------


def test_every_piece_is_in_every_epoch_and_batches_are_full():
    lengths = [298, 290, 60, 330, 310, 298, 298, 36, 899]
    for epoch in range(1, 5):
        batches = epoch_batches(lengths, 4, epoch, 36)
        assert {i for b in batches for i in b} == set(range(len(lengths)))
        assert all(len(b) == 4 for b in batches)
    assert epoch_batches(lengths, 4, 1, 36) == epoch_batches(lengths, 4, 1, 36)
    assert epoch_batches(lengths, 4, 1, 36) != epoch_batches(lengths, 4, 2, 36)


def test_collate_pads_with_zeros():
    def item(seconds):
        n = round(seconds * 100)
        audio = make_harmonic(200, seconds)[:, 0]
        return make_item(audio, np.ones((n // 2, 768)), np.full(n + 1, 200.0), Hyper())

    phone, lengths, pitch, pitchf, spec, _, wave, _, sid = collate([item(1), item(2)], Hyper(), CPU)
    assert lengths.tolist() == [200, 100]  # longest first
    assert phone.shape == (2, 200, 768) and spec.shape == (2, 1025, 200)
    assert wave.shape == (2, 1, 200 * 480) and sid.tolist() == [0, 0]
    for x in (
        phone[1, 100:],
        pitch[1, 100:],
        pitchf[1, 100:],
        spec[1, :, 100:],
        wave[1, 0, 48000:],
    ):
        assert (x == 0).all()
    assert (spec[1, :, 99] != 0).any()
