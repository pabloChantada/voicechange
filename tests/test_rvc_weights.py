import hashlib
import io

import pytest

from voicechange.rvc import weights
from voicechange.rvc.weights import Weight, WeightsError, download, missing

PAYLOAD = b"fake weights " * 1000
GOOD = Weight("x/w.bin", "x/w.bin", len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())


@pytest.fixture
def fake_url(monkeypatch):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(PAYLOAD)

    monkeypatch.setattr(weights.urllib.request, "urlopen", urlopen)
    return calls


def test_download_writes_and_verifies(tmp_path, fake_url):
    seen = []
    path = download(GOOD, tmp_path, progress=lambda d, t: seen.append((d, t)))
    assert path == tmp_path / "x" / "w.bin"
    assert path.read_bytes() == PAYLOAD
    assert seen[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert fake_url == [f"{weights.BASE_URL}/x/w.bin"]


def test_valid_file_is_not_downloaded_again(tmp_path, fake_url):
    download(GOOD, tmp_path)
    download(GOOD, tmp_path)
    assert len(fake_url) == 1


def test_checksum_mismatch_leaves_nothing_behind(tmp_path, fake_url):
    bad = Weight("x/w.bin", "x/w.bin", len(PAYLOAD), "0" * 64)
    with pytest.raises(WeightsError, match="checksum"):
        download(bad, tmp_path)
    assert list((tmp_path / "x").iterdir()) == []


def test_network_error_is_reported(tmp_path, monkeypatch):
    def urlopen(url, timeout):
        raise OSError("no network")

    monkeypatch.setattr(weights.urllib.request, "urlopen", urlopen)
    with pytest.raises(WeightsError, match="no network"):
        download(GOOD, tmp_path)


def test_missing_lists_absent_or_corrupt_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "WEIGHTS", [GOOD])
    assert missing(tmp_path) == [GOOD]
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "w.bin").write_bytes(b"corrupt")
    assert missing(tmp_path) == [GOOD]
    (tmp_path / "x" / "w.bin").write_bytes(PAYLOAD)
    assert missing(tmp_path) == []


def test_pinned_weights_have_sha256():
    for w in weights.WEIGHTS:
        assert len(w.sha256) == 64 and w.size > 0
