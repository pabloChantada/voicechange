"""Write files so that a crash, a full disk or Ctrl+C never leaves half of one."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO


def write_atomic(path: Path, write: Callable[[BinaryIO], None], attempts: int = 10) -> None:
    """`write(file)` into a temporary file and then put it in place of `path`.

    If anything fails, `path` stays as it was and OSError is raised.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        with part.open("wb") as f:
            try:
                write(f)
            except RuntimeError as exc:  # how torch.save reports a full disk
                if interrupted(exc):
                    raise KeyboardInterrupt from exc
                raise OSError(str(exc)) from exc
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(attempts):
            try:
                os.replace(part, path)
                break
            except PermissionError:  # Windows: an antivirus or another program has it open
                if attempt == attempts - 1:
                    raise
                time.sleep(0.2)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def write_bytes(path: Path, data: bytes) -> None:
    write_atomic(path, lambda f: f.write(data))


def interrupted(exc: BaseException) -> bool:
    """Whether Ctrl+C is behind `exc`: inside `torch.save`, PyTorch turns it into another error."""
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, KeyboardInterrupt):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


@contextlib.contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Only one program at a time. BlockingIOError if another one is inside.

    The system frees it when the program ends, however it ends; the empty file stays.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BlockingIOError(f"{path} is in use") from exc
        yield
