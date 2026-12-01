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
"""Target-model config helpers shared by standalone TQ components.

This module intentionally avoids importing ``torch`` or ``transformers`` so
torch-free contract checks and standalone launch/producer paths share one
canonical ``num_hidden_layers`` resolution rule without import cycles.
"""

from __future__ import annotations

import json
import numbers
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Canonical nested language-backbone sub-config precedence before falling back
# to top-level ``num_hidden_layers``.
_NESTED_TEXT_CONFIG_KEYS: tuple[str, ...] = (
    "text_config",
    "llm_config",
    "language_config",
)

_NON_CONTAINER_TYPES = (
    str,
    bytes,
    bytearray,
    numbers.Number,
    list,
    tuple,
    set,
    frozenset,
)


def _parse_positive_int(candidate: Any) -> int | None:
    """Return ``candidate`` as a positive ``int``, skipping bools/floats/invalid values."""
    if isinstance(candidate, bool) or candidate is None:
        return None
    if isinstance(candidate, numbers.Integral):
        value = int(candidate)
        return value if value > 0 else None
    if isinstance(candidate, str):
        stripped = candidate.strip()
        if stripped.isascii() and stripped.isdigit():
            value = int(stripped)
            return value if value > 0 else None
    return None


def _get_field(container: Any, name: str) -> Any:
    if isinstance(container, Mapping):
        return container.get(name)
    if container is None or isinstance(container, _NON_CONTAINER_TYPES):
        return None
    return getattr(container, name, None)


def resolve_num_hidden_layers_from_config(config: Any) -> int | None:
    """Resolve target ``num_hidden_layers`` from a mapping or config object.

    Canonical model-agnostic precedence:
    1. Nested language-backbone config ``num_hidden_layers`` in order:
       ``text_config``, ``llm_config``, ``language_config``.
    2. Top-level ``num_hidden_layers``.

    Missing, boolean, non-integer, unparseable, or non-positive candidates are
    skipped. Returns ``None`` when no usable positive integer is found.
    """
    if config is None or isinstance(config, _NON_CONTAINER_TYPES):
        return None

    for nested_key in _NESTED_TEXT_CONFIG_KEYS:
        nested = _get_field(config, nested_key)
        if nested is None:
            continue
        depth = _parse_positive_int(_get_field(nested, "num_hidden_layers"))
        if depth is not None:
            return depth

    return _parse_positive_int(_get_field(config, "num_hidden_layers"))


def resolve_local_num_hidden_layers(
    model_path: str | os.PathLike[str] | None,
) -> int | None:
    """Resolve target ``num_hidden_layers`` from ``<model_path>/config.json``.

    Delegates precedence and validation to
    :func:`resolve_num_hidden_layers_from_config`. Returns ``None`` when
    ``model_path`` is empty, non-local, unreadable, malformed JSON, not a JSON
    object, or contains no usable positive integer.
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
        return None
    if not isinstance(raw, Mapping):
        return None
    return resolve_num_hidden_layers_from_config(raw)


__all__ = [
    "resolve_local_num_hidden_layers",
    "resolve_num_hidden_layers_from_config",
]
