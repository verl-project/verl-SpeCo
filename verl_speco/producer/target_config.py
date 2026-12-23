# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Canonical target-model depth resolution shared by standalone TQ components.

The standalone TQ Producer, the standalone TQ training launcher, and the
standalone hidden-feature capture all need a target model's transformer depth.
Historically each one parsed the local ``config.json`` differently, so a config
that exposes both a top-level ``num_hidden_layers`` and a nested
``text_config.num_hidden_layers`` could yield different depths and therefore a
different final layer / capture plan (see issue #169).

This module owns the single canonical rule. It deliberately imports neither
``torch`` nor ``transformers`` so torch-free contract checks and the standalone
launch/producer paths can share it without extra dependencies or import cycles.
"""

from __future__ import annotations

import json
import math
import numbers
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# The nested language-backbone sub-config that takes precedence over the
# top-level ``num_hidden_layers``. ``text_config`` is the documented HF
# convention for wrapped models (e.g. DeepSeek-V4.1); RFC #169 keeps the rule
# model-agnostic, so no model-name or extra wrapper-key branching is added.
_NESTED_CONFIG_KEY = "text_config"

# Container types that must never be traversed with ``getattr``: doing so would
# turn a stray string/list value into a bogus "config" and read attributes such
# as ``str.num_hidden_layers`` off it.
_LEAF_TYPES: tuple[type, ...] = (
    str,
    bytes,
    bytearray,
    numbers.Number,
    list,
    tuple,
    set,
    frozenset,
)


def _as_positive_int(candidate: Any) -> int | None:
    """Return ``candidate`` as a positive ``int``, or ``None`` when unusable.

    ``bool`` is rejected even though it is an ``int`` subclass. Integral
    floats such as ``36.0`` are accepted for backward compatibility, and
    fractional floats such as ``36.5`` are rejected rather than truncated.
    Strings are accepted only when they are plain decimal digits, which keeps
    JSON quirks such as ``"40"`` working.
    """
    if candidate is None or isinstance(candidate, bool):
        return None
    if isinstance(candidate, numbers.Integral):
        value = int(candidate)
        return value if value > 0 else None
    if isinstance(candidate, numbers.Real):
        real_value = float(candidate)
        if math.isfinite(real_value) and real_value > 0 and real_value.is_integer():
            return int(real_value)
        return None
    if isinstance(candidate, str):
        stripped = candidate.strip()
        if stripped.isascii() and stripped.isdecimal():
            value = int(stripped)
            return value if value > 0 else None
    return None


def _get_field(container: Any, name: str) -> Any:
    """Read ``name`` from a mapping or config object without raising."""
    if isinstance(container, Mapping):
        return container.get(name)
    if container is None or isinstance(container, _LEAF_TYPES):
        return None
    return getattr(container, name, None)


def resolve_num_hidden_layers_from_config(config: Any) -> int | None:
    """Resolve the target depth from a config mapping or HF config object.

    Canonical precedence (RFC #169 §5.1):

    1. ``text_config.num_hidden_layers`` when ``text_config`` is a container and
       exposes a usable depth.
    2. The top-level ``num_hidden_layers``.

    Missing, unparseable, non-integer, or non-positive candidates are skipped.
    Returns ``None`` when nothing usable is found.

    For GLM Loop, hidden-state indices count executions of shared layers.
    """
    if config is None or isinstance(config, _LEAF_TYPES):
        return None

    nested = _get_field(config, _NESTED_CONFIG_KEY)
    if nested is not None and not isinstance(nested, _LEAF_TYPES):
        depth = _as_positive_int(_get_field(nested, "num_hidden_layers"))
        if depth is not None:
            return _hidden_state_depth(nested, depth)

    depth = _as_positive_int(_get_field(config, "num_hidden_layers"))
    return _hidden_state_depth(config, depth) if depth is not None else None


def _hidden_state_depth(config: Any, depth: int) -> int:
    if _get_field(config, "model_type") != "glm_loop_text":
        return depth
    cycles = _as_positive_int(_get_field(config, "loop_cycles"))
    shared = _as_positive_int(_get_field(config, "loop_layers"))
    prelude = _as_positive_int(_get_field(config, "loop_prelude_layers"))
    coda = _as_positive_int(_get_field(config, "loop_coda_layers"))
    if not (cycles and shared and prelude and coda) or prelude + shared + coda != depth:
        raise ValueError("Invalid glm_loop_text loop layout for num_hidden_layers")
    return depth + (cycles - 1) * shared


def resolve_local_num_hidden_layers(
    model_path: str | os.PathLike[str] | None,
) -> int | None:
    """Resolve the target depth from ``<model_path>/config.json``.

    Precedence and validation are delegated to
    :func:`resolve_num_hidden_layers_from_config`. Returns ``None`` when
    ``model_path`` is empty, is not a local directory holding a ``config.json``,
    or the file is unreadable, malformed, not a JSON object, or has no usable
    depth. Components that must fail closed on an existing local snapshot use
    :func:`resolve_strict_local_num_hidden_layers` instead; this resolver stays
    lenient for callers that have a separate non-local fallback.
    """
    if not model_path:
        return None
    try:
        path_str = os.fspath(model_path)
    except TypeError:
        return None
    if not isinstance(path_str, str) or not path_str.strip():
        return None

    config_path = Path(path_str) / "config.json"
    try:
        if not config_path.is_file():
            return None
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        # ValueError covers JSONDecodeError; a malformed local config is a
        # "no local depth" signal, not a hard failure.
        return None
    if not isinstance(raw, Mapping):
        return None
    return resolve_num_hidden_layers_from_config(raw)


def resolve_strict_local_num_hidden_layers(
    model_path: str | os.PathLike[str] | None,
) -> int | None:
    """Resolve a local target depth and fail closed on broken local snapshots.

    Returns the depth when the canonical local resolver succeeds and ``None``
    for non-local inputs (hub ids, empty paths) so callers can use their
    non-local fallback. Raises ``ValueError`` when:

    - the path is an existing directory without a ``config.json``;
    - ``config.json`` exists but exposes no usable positive depth;
    - the path is an absolute local path that does not exist.
    """
    depth = resolve_local_num_hidden_layers(model_path)
    if depth is not None:
        return depth
    if not model_path:
        return None
    try:
        path_str = os.fspath(model_path)
    except TypeError:
        return None
    if not isinstance(path_str, str) or not path_str.strip():
        return None

    model_dir = Path(path_str)
    config_path = model_dir / "config.json"
    if config_path.is_file():
        raise ValueError(
            "Target model config %s exists but exposes no usable positive "
            "num_hidden_layers (a positive integer under text_config or at the "
            "top level is required)" % config_path
        )
    if model_dir.is_dir():
        raise ValueError("Target model directory %s has no config.json" % model_dir)
    if model_dir.is_absolute() and not model_dir.exists():
        raise ValueError(
            "Absolute local target model path %s does not exist; refusing the "
            "non-local fallback" % model_dir
        )
    return None


__all__ = [
    "resolve_local_num_hidden_layers",
    "resolve_num_hidden_layers_from_config",
    "resolve_strict_local_num_hidden_layers",
]
