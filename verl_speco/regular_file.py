# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Descriptor-based access to regular files in trusted directory trees."""

import os
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path


@contextmanager
def regular_parent(path, *, root=None, identity=None):
    path = Path(os.path.abspath(path))
    root_verified = root is None
    with ExitStack() as stack:
        if os.open in os.supports_dir_fd:
            fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, fd)
            if not root_verified:
                info = os.fstat(fd)
                root_verified = (info.st_dev, info.st_ino) == identity
            for part in path.parent.parts[1:]:
                fd = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
                )
                stack.callback(os.close, fd)
                if not root_verified:
                    info = os.fstat(fd)
                    root_verified = (info.st_dev, info.st_ino) == identity
            # Match the actual opened ancestry, including bind-mount aliases.
            # A spelling mismatch must never silently disable root validation.
            if not root_verified:
                raise ValueError(
                    "Configured shared file root changed or is outside the file ancestry"
                )
            yield path, fd
        else:
            if any(parent.is_symlink() for parent in (path, *path.parents)):
                raise ValueError("Regular file paths must not contain symlinks")
            if not root_verified and not any(
                (info.st_dev, info.st_ino) == identity
                for info in (
                    parent.stat(follow_symlinks=False) for parent in path.parents
                )
            ):
                raise ValueError(
                    "Configured shared file root changed or is outside the file ancestry"
                )
            yield path, None


@contextmanager
def regular_file(path, *, root=None, identity=None, writable=False):
    with regular_parent(path, root=root, identity=identity) as (path, parent):
        kwargs = {"dir_fd": parent} if parent is not None else {}
        before = os.stat(
            path.name if parent is not None else path, follow_symlinks=False, **kwargs
        )
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Expected a regular file")
        access = os.O_RDWR if writable else os.O_RDONLY
        fd = os.open(
            path.name if parent is not None else path,
            access | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
            **kwargs,
        )
        with os.fdopen(fd, "r+b" if writable else "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                raise ValueError("Regular file identity changed or is a symlink")
            yield stream


@contextmanager
def regular_path(path, *, root=None, identity=None):
    with regular_file(path, root=root, identity=identity) as stream:
        with regular_file_path(stream, path) as pinned:
            yield pinned


@contextmanager
def regular_file_path(stream, path):
    """Expose an already validated open file to path-only readers without reopening its name."""
    if os.name == "posix" and Path("/proc/self/fd").is_dir():
        yield Path(f"/proc/self/fd/{stream.fileno()}")
    else:
        original = os.fstat(stream.fileno())
        current = Path(path).stat(follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (original.st_dev, original.st_ino):
            raise ValueError("Regular file identity changed before reading")
        yield Path(path)
        current = Path(path).stat(follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (original.st_dev, original.st_ino):
            raise ValueError("Regular file identity changed during reading")


def unlink_regular(path, *, root=None, identity=None):
    with regular_parent(path, root=root, identity=identity) as (path, parent):
        kwargs = {"dir_fd": parent} if parent is not None else {}
        try:
            info = os.stat(
                path.name if parent is not None else path,
                follow_symlinks=False,
                **kwargs,
            )
        except FileNotFoundError:
            return
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Refusing to remove a non-regular file")
        os.unlink(path.name if parent is not None else path, **kwargs)
