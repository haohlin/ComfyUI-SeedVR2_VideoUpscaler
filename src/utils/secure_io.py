"""Symlink-resistant helpers for cache, model, and media writes."""

from __future__ import annotations

import errno
import json
import os
import secrets
import stat
import sys
import weakref
from pathlib import Path
from typing import Any, IO


_DIRECTORY_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)
_FILE_NOFOLLOW_FLAGS = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_HAS_DESCRIPTOR_RELATIVE_IO = all(
    operation in os.supports_dir_fd for operation in (os.open, os.mkdir, os.stat, os.unlink)
)


def _unsafe_component(mode: int) -> bool:
    return bool(mode & (stat.S_IWGRP | stat.S_IWOTH) and not mode & stat.S_ISVTX)


def _is_link_or_reparse(file_stat: os.stat_result) -> bool:
    attributes = getattr(file_stat, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return stat.S_ISLNK(file_stat.st_mode) or bool(attributes & reparse_flag)


def _walk_safe_directory_path(path: Path, *, create: bool) -> None:
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            current_stat = os.lstat(current)
        except FileNotFoundError:
            if not create:
                raise
            current.mkdir(mode=0o700)
            current_stat = os.lstat(current)
        if _is_link_or_reparse(current_stat) or not stat.S_ISDIR(current_stat.st_mode):
            raise RuntimeError("Unsafe symlink or non-directory path component")
        if _unsafe_component(current_stat.st_mode):
            raise RuntimeError("Unsafe shared writable directory component")


def _open_safe_directory(
    directory: str | os.PathLike[str],
    *,
    create: bool = True,
) -> tuple[Path, int | None]:
    """Open an absolute directory by walking each component without symlink following."""
    path = Path(os.path.abspath(os.fspath(directory)))
    # macOS exposes root-owned compatibility aliases (/var, /tmp, /etc).
    # Rewrite those fixed platform aliases lexically; never resolve user path
    # components.
    if sys.platform == "darwin" and len(path.parts) > 1 and path.parts[1] in {"var", "tmp", "etc"}:
        path = Path("/private", *path.parts[1:])
    parts = path.parts
    if not parts or not path.is_absolute():
        raise RuntimeError("Safe directory path must be absolute")

    if not _HAS_DESCRIPTOR_RELATIVE_IO:
        _walk_safe_directory_path(path, create=create)
        return path, None

    descriptor = os.open(parts[0], _DIRECTORY_FLAGS)
    try:
        for component in parts[1:]:
            if component in ("", "."):
                continue
            try:
                next_descriptor = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
                try:
                    next_descriptor = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
                except OSError as exc:
                    raise RuntimeError("Unsafe symlink or non-directory path component") from exc
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise RuntimeError("Unsafe symlink or non-directory path component") from exc
                raise

            current_stat = os.fstat(next_descriptor)
            if not stat.S_ISDIR(current_stat.st_mode):
                os.close(next_descriptor)
                raise RuntimeError("Unsafe symlink or non-directory path component")
            if _unsafe_component(current_stat.st_mode):
                os.close(next_descriptor)
                raise RuntimeError("Unsafe shared writable directory component")
            os.close(descriptor)
            descriptor = next_descriptor
        return path, descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _cleanup_stage(directory_descriptor: int | None, parent: str, name: str) -> None:
    try:
        if directory_descriptor is None:
            os.unlink(os.path.join(parent, name))
        else:
            os.unlink(name, dir_fd=directory_descriptor)
    except FileNotFoundError:
        pass
    finally:
        if directory_descriptor is not None:
            os.close(directory_descriptor)


class StagedPath(str):
    """String-compatible stage retaining verified parent-directory identity."""

    __slots__ = ("_directory_descriptor", "_name", "_parent_identity", "_finalizer", "__weakref__")

    def __new__(cls, value: str, directory_descriptor: int | None, name: str):
        instance = super().__new__(cls, value)
        instance._directory_descriptor = directory_descriptor
        instance._name = name
        parent = os.path.dirname(value)
        parent_stat = (
            os.fstat(directory_descriptor)
            if directory_descriptor is not None
            else os.stat(parent, follow_symlinks=False)
        )
        instance._parent_identity = (parent_stat.st_dev, parent_stat.st_ino)
        instance._finalizer = weakref.finalize(
            instance,
            _cleanup_stage,
            directory_descriptor,
            parent,
            name,
        )
        return instance


def ensure_safe_directory(directory: str | os.PathLike[str]) -> Path:
    path, descriptor = _open_safe_directory(directory)
    if descriptor is not None:
        os.close(descriptor)
    return path


def open_regular_file_nofollow(path: str | os.PathLike[str]) -> IO[bytes]:
    requested = Path(os.path.abspath(os.fspath(path)))
    _parent, directory_descriptor = _open_safe_directory(requested.parent, create=False)
    try:
        if directory_descriptor is None:
            descriptor = os.open(requested, os.O_RDONLY | _FILE_NOFOLLOW_FLAGS)
        else:
            descriptor = os.open(
                requested.name,
                os.O_RDONLY | _FILE_NOFOLLOW_FLAGS,
                dir_fd=directory_descriptor,
            )
    finally:
        if directory_descriptor is not None:
            os.close(directory_descriptor)
    file_stat = os.fstat(descriptor)
    if not stat.S_ISREG(file_stat.st_mode):
        os.close(descriptor)
        raise RuntimeError("Path is not a regular file")
    return os.fdopen(descriptor, "rb")


def stat_regular_file_nofollow(path: str | os.PathLike[str]) -> os.stat_result:
    requested = Path(os.path.abspath(os.fspath(path)))
    _parent, directory_descriptor = _open_safe_directory(requested.parent, create=False)
    try:
        if directory_descriptor is None:
            file_stat = os.lstat(requested)
        else:
            file_stat = os.stat(
                requested.name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
    finally:
        if directory_descriptor is not None:
            os.close(directory_descriptor)
    if not stat.S_ISREG(file_stat.st_mode):
        raise RuntimeError("Path is not a regular file")
    return file_stat


def _file_identity(file_stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def unlink_regular_file_nofollow(path: str | os.PathLike[str]) -> bool:
    """Delete only an identity-verified regular final entry under a safe parent."""
    requested = Path(os.path.abspath(os.fspath(path)))
    parent, directory_descriptor = _open_safe_directory(requested.parent, create=False)
    descriptor = None
    try:
        try:
            if directory_descriptor is None:
                parent_before = os.stat(parent, follow_symlinks=False)
                entry_before = os.lstat(requested)
                descriptor = os.open(requested, os.O_RDONLY | _FILE_NOFOLLOW_FLAGS)
            else:
                parent_before = os.fstat(directory_descriptor)
                entry_before = os.stat(
                    requested.name,
                    dir_fd=directory_descriptor,
                    follow_symlinks=False,
                )
                descriptor = os.open(
                    requested.name,
                    os.O_RDONLY | _FILE_NOFOLLOW_FLAGS,
                    dir_fd=directory_descriptor,
                )
        except FileNotFoundError:
            return False

        opened = os.fstat(descriptor)
        if not stat.S_ISREG(entry_before.st_mode) or not stat.S_ISREG(opened.st_mode):
            raise RuntimeError("Cleanup path is not a regular file")
        if _file_identity(entry_before) != _file_identity(opened):
            raise RuntimeError("Cleanup file identity changed")

        if directory_descriptor is None:
            entry_current = os.lstat(requested)
            parent_current = os.stat(parent, follow_symlinks=False)
            if _file_identity(entry_current) != _file_identity(opened):
                raise RuntimeError("Cleanup file identity changed")
            if (parent_before.st_dev, parent_before.st_ino) != (
                parent_current.st_dev,
                parent_current.st_ino,
            ):
                raise RuntimeError("Cleanup directory identity changed")
            os.unlink(requested)
        else:
            entry_current = os.stat(
                requested.name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if _file_identity(entry_current) != _file_identity(opened):
                raise RuntimeError("Cleanup file identity changed")
            os.unlink(requested.name, dir_fd=directory_descriptor)
        return True
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if directory_descriptor is not None:
            os.close(directory_descriptor)


def staging_path(destination: str | os.PathLike[str]) -> StagedPath:
    requested = Path(os.path.abspath(os.fspath(destination)))
    parent, descriptor = _open_safe_directory(requested.parent)
    suffix = requested.suffix or ".tmp"
    for _ in range(128):
        name = f".{requested.stem}.{secrets.token_hex(12)}{suffix}"
        try:
            stage_target = parent / name
            if descriptor is None:
                stage_descriptor = os.open(
                    stage_target,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_NOFOLLOW_FLAGS,
                    0o600,
                )
            else:
                stage_descriptor = os.open(
                    name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_NOFOLLOW_FLAGS,
                    0o600,
                    dir_fd=descriptor,
                )
        except FileExistsError:
            continue
        os.close(stage_descriptor)
        return StagedPath(str(parent / name), descriptor, name)
    if descriptor is not None:
        os.close(descriptor)
    raise FileExistsError("Unable to allocate private staging file")


def open_staged_file(staged: StagedPath, mode: str) -> IO[Any]:
    if not isinstance(staged, StagedPath):
        raise TypeError("Expected a verified staged path")
    flags = _FILE_NOFOLLOW_FLAGS
    if mode == "wb":
        flags |= os.O_WRONLY | os.O_TRUNC
    elif mode == "w":
        flags |= os.O_WRONLY | os.O_TRUNC
    else:
        raise ValueError("Unsupported staged file mode")
    if staged._directory_descriptor is None:
        descriptor = os.open(staged, flags)
    else:
        descriptor = os.open(
            staged._name,
            flags,
            dir_fd=staged._directory_descriptor,
        )
    return os.fdopen(descriptor, mode, encoding=None if "b" in mode else "utf-8")


def discard_staged(staged: str | os.PathLike[str]) -> None:
    if isinstance(staged, StagedPath) and staged._finalizer.alive:
        staged._finalizer()
        return
    try:
        os.unlink(staged)
    except FileNotFoundError:
        pass


def atomic_publish(staged: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
    requested = Path(os.path.abspath(os.fspath(destination)))
    _parent, destination_descriptor = _open_safe_directory(requested.parent)
    close_stage_descriptor = False
    if isinstance(staged, StagedPath):
        stage_descriptor = staged._directory_descriptor
        stage_name = staged._name
        stage_identity = staged._parent_identity
    else:
        staged_path = Path(os.path.abspath(os.fspath(staged)))
        _stage_parent, stage_descriptor = _open_safe_directory(staged_path.parent, create=False)
        stage_name = staged_path.name
        stage_stat = (
            os.fstat(stage_descriptor)
            if stage_descriptor is not None
            else os.stat(staged_path.parent, follow_symlinks=False)
        )
        stage_identity = (stage_stat.st_dev, stage_stat.st_ino)
        close_stage_descriptor = True

    try:
        destination_stat = (
            os.fstat(destination_descriptor)
            if destination_descriptor is not None
            else os.stat(requested.parent, follow_symlinks=False)
        )
        destination_identity = (destination_stat.st_dev, destination_stat.st_ino)
        if stage_identity != destination_identity:
            raise RuntimeError("Staging file must share destination directory")
        staged_stat = (
            os.stat(stage_name, dir_fd=stage_descriptor, follow_symlinks=False)
            if stage_descriptor is not None
            else os.lstat(staged)
        )
        if not stat.S_ISREG(staged_stat.st_mode):
            raise RuntimeError("Staging path is not a regular file")
        if stage_descriptor is None or destination_descriptor is None:
            os.replace(staged, requested)
        else:
            os.replace(
                stage_name,
                requested.name,
                src_dir_fd=stage_descriptor,
                dst_dir_fd=destination_descriptor,
            )
        if isinstance(staged, StagedPath) and staged._finalizer.alive:
            staged._finalizer.detach()
            if stage_descriptor is not None:
                os.close(stage_descriptor)
    finally:
        if destination_descriptor is not None:
            os.close(destination_descriptor)
        if close_stage_descriptor and stage_descriptor is not None:
            os.close(stage_descriptor)


def atomic_write_json(destination: str | os.PathLike[str], value: Any) -> None:
    staged = staging_path(destination)
    try:
        with open_staged_file(staged, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_publish(staged, destination)
    finally:
        discard_staged(staged)
