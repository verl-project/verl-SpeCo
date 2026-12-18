# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Version-stable timeout handling for ``concurrent.futures`` results."""

from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from typing import TypeVar

T = TypeVar("T")


def result_with_timeout(future: Future[T], timeout: float | None, message: str) -> T:
    """Wait for ``future``, normalizing only an actual wait timeout.

    Before Python 3.11, ``concurrent.futures.TimeoutError`` is a distinct class
    from the builtin ``TimeoutError``. ``Future.result()`` also re-raises an
    exception raised by the task itself, which may legitimately be a
    ``TimeoutError`` on Python 3.11+ (where the two classes are aliases). Only
    replace the error for a future still pending at the timeout boundary;
    completed futures keep their own result or exception unchanged.
    """
    try:
        return future.result(timeout=timeout)
    except FutureTimeoutError as exc:
        if future.done():
            return future.result()
        raise TimeoutError(message) from exc
