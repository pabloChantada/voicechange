import io
import sys

from voicechange.keyboard import KeyReader


def test_without_a_terminal_poll_returns_none(monkeypatch):
    # Piped stdin (CI, tests): no raw mode, no keys, and it must not block.
    monkeypatch.setattr(sys, "stdin", io.StringIO("1q"))
    if sys.platform == "win32":
        return  # msvcrt reads the console, not stdin
    with KeyReader() as keys:
        assert keys.poll() is None
