import hashlib
import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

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


# -- training weights: no pinned hash, checked against what the server says ------------

UNPINNED = Weight("x/f0G.pth", "x/f0G.pth")
SHA = hashlib.sha256(PAYLOAD).hexdigest()


@pytest.fixture
def server(monkeypatch):
    """Answers like Hugging Face: a redirect with the X-Linked headers, then the file."""

    class Handler(BaseHTTPRequestHandler):
        redirect_headers = {}
        length = len(PAYLOAD)

        def do_GET(self):
            if self.path.startswith("/cdn"):
                self.send_response(200)
                if self.length is not None:
                    self.send_header("Content-Length", str(self.length))
                self.end_headers()
                self.wfile.write(PAYLOAD)
                return
            self.send_response(302)
            for name, value in self.redirect_headers.items():
                self.send_header(name, value)
            self.send_header("Location", "/cdn/file")
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(weights, "BASE_URL", f"http://127.0.0.1:{httpd.server_port}")
    yield Handler
    httpd.shutdown()
    httpd.server_close()


def test_unpinned_file_is_checked_against_the_hash_of_the_server(tmp_path, server):
    server.redirect_headers = {"X-Linked-Etag": f'"{SHA}"', "X-Linked-Size": str(len(PAYLOAD))}
    said = []
    path = download(UNPINNED, tmp_path, notify=said.append)
    assert path.read_bytes() == PAYLOAD
    assert "SHA-256" in said[0] and SHA in said[0]


@pytest.mark.parametrize(
    "headers",
    [{"X-Linked-Etag": f'"{"0" * 64}"'}, {"X-Linked-Size": "5"}],
    ids=["hash", "size"],
)
def test_unpinned_file_that_does_not_match_is_not_kept(tmp_path, server, headers):
    server.redirect_headers = headers
    with pytest.raises(WeightsError, match="does not match"):
        download(UNPINNED, tmp_path)
    assert list((tmp_path / "x").iterdir()) == []


def test_unpinned_file_without_a_hash_says_that_only_the_size_was_checked(tmp_path, server):
    server.redirect_headers = {"X-Linked-Etag": '"abc-12"'}  # not a SHA-256
    said = []
    download(UNPINNED, tmp_path, notify=said.append)
    assert "only the size" in said[0] and SHA in said[0]


def test_unpinned_file_cut_short_is_refused(tmp_path, server):
    server.length = len(PAYLOAD) + 10
    with pytest.raises(WeightsError):
        download(UNPINNED, tmp_path)
    assert list((tmp_path / "x").iterdir()) == []


def test_unpinned_file_that_cannot_be_checked_is_refused(tmp_path, server):
    server.length = None
    with pytest.raises(WeightsError, match="neither"):
        download(UNPINNED, tmp_path)


def test_training_weights_are_separate(tmp_path, monkeypatch):
    assert not set(weights.WEIGHTS) & set(weights.TRAINING_WEIGHTS)
    todo = missing(tmp_path, weights.TRAINING_WEIGHTS)
    assert [w.local for w in todo] == ["pretrained_v2/f0G48k.pth", "pretrained_v2/f0D48k.pth"]
    path = tmp_path / todo[0].local
    path.parent.mkdir()
    path.write_bytes(b"x")
    assert missing(tmp_path, weights.TRAINING_WEIGHTS) == todo[1:]
