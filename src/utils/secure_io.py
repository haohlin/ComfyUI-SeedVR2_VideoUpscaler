"""Symlink-resistant helpers for cache, model, and media writes."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import weakref
from pathlib import Path
from typing import Any


def _unlink_staging(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


class StagedPath(str):
    """String path that removes an unpublished stage when its owner exits."""

    __slots__ = ("_finalizer", "__weakref__")

    def __new__(cls, value: str):
        instance = super().__new__(cls, value)
        instance._finalizer = weakref.finalize(instance, _unlink_staging, value)
        return instance


def ensure_safe_directory(directory: str | os.PathLike[str]) -> Path:
    # Canonicalize platform-owned aliases such as macOS /var -> /private/var.
    # Final entries are still published with atomic rename, so a prepositioned
    # destination symlink is replaced rather than followed.
    path = Path(directory).resolve()
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            current.mkdir(mode=0o700)
            mode = os.lstat(current).st_mode
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise RuntimeError("Unsafe symlink or non-directory path component")
        if mode & (stat.S_IWGRP | stat.S_IWOTH) and not mode & stat.S_ISVTX:
            raise RuntimeError("Unsafe shared writable directory component")
    return path


def staging_path(destination: str | os.PathLike[str]) -> StagedPath:
    requested = Path(destination).absolute()
    parent = ensure_safe_directory(requested.parent)
    target = parent / requested.name
    fd, name = tempfile.mkstemp(
        prefix=f".{target.stem}.",
        suffix=target.suffix or ".tmp",
        dir=parent,
    )
    os.close(fd)
    return StagedPath(name)


def atomic_publish(staged: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
    requested = Path(destination).absolute()
    parent = ensure_safe_directory(requested.parent)
    target = parent / requested.name
    staged_path = Path(staged).resolve()
    if staged_path.parent != target.parent:
        raise RuntimeError("Staging file must share destination directory")
    mode = os.lstat(staged_path).st_mode
    if not stat.S_ISREG(mode):
        raise RuntimeError("Staging path is not a regular file")
    os.replace(staged_path, target)


def atomic_write_json(destination: str | os.PathLike[str], value: Any) -> None:
    staged = staging_path(destination)
    try:
        with open(staged, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_publish(staged, destination)
    finally:
        try:
            os.unlink(staged)
        except FileNotFoundError:
            pass
