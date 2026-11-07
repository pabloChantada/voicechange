"""Non-blocking single-key reads from the console (Windows and POSIX)."""

from __future__ import annotations

import sys
from types import TracebackType


class KeyReader:
    """Context manager; `poll()` returns the key pressed since the last call, or None."""

    def __enter__(self) -> KeyReader:
        self._restore = None
        if sys.platform != "win32" and sys.stdin.isatty():
            import termios
            import tty

            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            tty.setcbreak(fd)  # keys arrive one by one, without Enter; Ctrl+C still works
            self._restore = lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._restore is not None:
            self._restore()

    def poll(self) -> str | None:
        if sys.platform == "win32":
            import msvcrt

            return msvcrt.getwch() if msvcrt.kbhit() else None
        if not sys.stdin.isatty():
            return None
        import select

        ready, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1) if ready else None
