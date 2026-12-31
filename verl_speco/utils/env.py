# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Shared environment flag semantics."""

import os
from collections.abc import Collection

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes"})
_FALSEY_ENV_VALUES = frozenset({"0", "false", "no"})


def env_flag(
    name: str,
    default: bool = False,
    *,
    truthy: Collection[str] = _TRUTHY_ENV_VALUES,
    falsey: Collection[str] = _FALSEY_ENV_VALUES,
) -> bool:
    """Parse a boolean environment flag with optional default and token sets."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in falsey:
        return False
    if value in truthy:
        return True
    return default
