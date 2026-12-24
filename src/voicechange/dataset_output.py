"""The output folder of `voicechange dataset`: replace an earlier run without risk.

A run writes everything in a temporary folder inside the output folder. Only when it has
finished are the old files moved away and the new ones moved in; if a step fails (a file
open in Excel or in a player), all goes back. What to remove comes only from the report of
the earlier run, checked name by name and with the content of each file, so a clip that
was edited is never lost. If anything looks strange, nothing is touched.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

CLIPS, REJECTED, REPORT = "clips", "rejected", "report.csv"
COLUMNS = (
    "result", "clip", "reason", "source", "start_s", "end_s",
    "background_db", "steady_tones", "voiced", "detail",
    "size", "sha256",
)  # fmt: skip
_OLD_COLUMNS = COLUMNS[:-2]
REASONS = ("music", "no voice", "background", "too short")
_NAMES = {
    "kept": re.compile(rf"{CLIPS}/clip_[0-9]{{4,}}\.wav"),
    "rejected": re.compile(
        rf"{REJECTED}/({'|'.join(r.replace(' ', '_') for r in REASONS)})_[0-9]{{4,}}\.wav"
    ),
}
# Windows: symbolic link and junction. Other tags are normal files, e.g. those of OneDrive.
_LINK_TAGS = (0xA000000C, 0xA0000003)


class DatasetError(ValueError):
    """The folders or the options cannot be used; the message is for the user."""


def _is_link(path: Path) -> bool:
    """Symbolic links and Windows junctions, for which `Path.is_symlink` is False."""
    info = os.lstat(path)
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) in _LINK_TAGS


def fingerprint(path: Path) -> tuple[str, str]:
    """Size and SHA-256 of a clip, as written in the report."""
    data = path.read_bytes()
    return str(len(data)), hashlib.sha256(data).hexdigest()


class Output:
    """Use `new` as the folder to write to, then call `commit`; `discard` in any case."""

    def __init__(self, in_dir: Path, out_dir: Path, overwrite: bool) -> None:
        self.out = out_dir
        _check_folders(in_dir, out_dir)
        self.old: list[str] = []
        self._replacing = False  # whether there was an earlier run
        if out_dir.is_dir() and any(out_dir.iterdir()):
            if not overwrite:
                raise DatasetError(f"{out_dir} is not empty: choose another folder or --overwrite")
            self.old = _made_by_us(out_dir)
            self._replacing = True
            try:  # now, not after minutes of work
                with (out_dir / REPORT).open("r+b"):
                    pass
            except OSError as exc:
                raise DatasetError(
                    f"{out_dir / REPORT} cannot be replaced: is it open in another program? ({exc})"
                ) from exc
        out_dir.mkdir(parents=True, exist_ok=True)
        self._temp = Path(tempfile.mkdtemp(prefix=".dataset-", dir=out_dir))
        self._removed = self._temp / "old"
        self.new = self._temp / "new"
        self.new.mkdir()
        self._keep_temp = False

    def commit(self, names: list[str]) -> None:
        """Replace the earlier run with `names` and the report, all of them in `new`."""
        if self._replacing:
            if _made_by_us(self.out) != self.old:
                raise DatasetError(f"{self.out} changed during the run: nothing was replaced")
        elif os.path.lexists(self.out / REPORT):
            raise DatasetError(f"{self.out / REPORT} appeared during the run: it was not replaced")
        for folder in (CLIPS, REJECTED):
            _check_real_folder(self.out, folder)
        for name in names:
            if os.path.lexists(self.out / name) and name not in self.old:
                raise DatasetError(
                    f"{self.out / name} is not from an earlier run: move it to another folder"
                )
        old = [*self.old, REPORT] if self._replacing else []
        moves = [(self.out / name, self._removed / name) for name in old]
        moves += [(self.new / name, self.out / name) for name in [*names, REPORT]]
        done: list[tuple[Path, Path]] = []
        self._keep_temp = True  # from here on it can hold the only copy of the old clips
        try:
            for source, target in moves:
                target.parent.mkdir(parents=True, exist_ok=True)
                if os.path.lexists(target):
                    raise FileExistsError(f"{target} appeared during the run")
                done.append((source, target))
                os.rename(source, target)  # on Windows it never replaces a file
        except BaseException as exc:
            self._undo(done)
            self._keep_temp = False
            if isinstance(exc, OSError):
                raise DatasetError(
                    f"the earlier run could not be replaced: is a file open in another "
                    f"program? Nothing was changed ({exc})"
                ) from exc
            raise
        self._keep_temp = False

    def _undo(self, done: list[tuple[Path, Path]]) -> None:
        try:
            for source, target in reversed(done):
                if not os.path.lexists(source):  # else this move did not happen
                    os.rename(target, source)
        except BaseException as exc:  # also a second Ctrl+C
            raise DatasetError(
                f"some files of the earlier run could not be put back "
                f"({exc or type(exc).__name__}): they are in {self._removed}"
            ) from exc

    def discard(self) -> None:
        """Remove the temporary folder, with what `commit` replaced."""
        if not self._keep_temp:
            shutil.rmtree(self._temp, ignore_errors=True)  # it does not follow links


def _check_folders(in_dir: Path, out_dir: Path) -> None:
    if not in_dir.is_dir():
        raise DatasetError(f"the input must be an existing folder: {in_dir}")
    src, out = in_dir.resolve(), out_dir.resolve()
    if src == out or src in out.parents or out in src.parents:
        raise DatasetError("the input and output folders cannot be one inside the other")
    if out_dir.exists() and not out_dir.is_dir():
        raise DatasetError(f"the output is a file, not a folder: {out_dir}")


def _check_real_folder(out_dir: Path, name: str) -> None:
    folder = out_dir / name
    if not os.path.lexists(folder):
        return
    # Two checks: a link that the first one does not know still leads to another place.
    if _is_link(folder) or folder.resolve() != out_dir.resolve() / name or not folder.is_dir():
        raise DatasetError(f"{folder} is a link or not a folder: nothing was touched")


def _made_by_us(out_dir: Path) -> list[str]:
    """Clips of the earlier run that are still there, or DatasetError at the first doubt."""
    report = out_dir / REPORT
    if not os.path.lexists(report):
        raise DatasetError(f"{out_dir} was not made by this command: choose another folder")
    if _is_link(report) or not report.is_file():
        raise DatasetError(f"{report} is not a normal file: choose another folder")
    for folder in (CLIPS, REJECTED):
        _check_real_folder(out_dir, folder)
    unknown = DatasetError(
        f"{report} is not as this command writes it (edited, or from another program): "
        "choose another folder"
    )
    try:
        with report.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f, strict=True))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise unknown from exc
    if rows and tuple(rows[0]) == _OLD_COLUMNS:
        raise DatasetError(
            f"{report} is from an older version, which did not record the content of the "
            "clips: choose another folder"
        )
    if not rows or tuple(rows[0]) != COLUMNS:
        raise unknown
    names = []
    for row in rows[1:]:
        if len(row) != len(COLUMNS):
            raise unknown
        result, name = row[:2]
        if result == "not used" and not name:
            continue
        if result not in _NAMES or not _NAMES[result].fullmatch(name):
            raise unknown
        path = out_dir / name
        if name in names or not os.path.lexists(path):
            continue  # listed twice, or moved by the user
        if _is_link(path) or not stat.S_ISREG(os.lstat(path).st_mode):
            raise DatasetError(f"{path} is not a normal file: nothing was touched")
        try:
            same = fingerprint(path) == tuple(row[-2:])
        except OSError as exc:
            raise DatasetError(f"{path} cannot be read ({exc}): nothing was touched") from exc
        if not same:
            raise DatasetError(
                f"{path} was changed after the earlier run: move it to another folder to keep it, "
                "or choose another output folder"
            )
        names.append(name)
    return names
