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
from copy import deepcopy
from pathlib import Path
from typing import Any

# The nested language-backbone sub-config that takes precedence over the
# top-level ``num_hidden_layers``. ``text_config`` is the documented HF
# convention for wrapped models (e.g. DeepSeek-V4.1); RFC #169 keeps the rule
# model-agnostic, so no model-name or extra wrapper-key branching is added.
_NESTED_CONFIG_KEY = "text_config"

# Target model families that emit post-mixer decoder hidden states directly to
# ``lm_head`` without a trailing final RMSNorm/LayerNorm (e.g. Qwen4 terminates
# in ``hyper_connection_mixer``). Applying an RMSNorm before the frozen target
# head would rescale every hidden state and corrupt teacher logits.
NO_FINAL_NORM_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen4",
        "qwen4_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
    }
)

_NESTED_SUBCONFIG_KEYS: frozenset[str] = frozenset(
    {
        _NESTED_CONFIG_KEY,
        "vision_config",
    }
)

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

    The rule is intentionally model-agnostic: there is no ``model_type`` or
    model-name branching, and no additional wrapper keys are consulted.
    """
    if config is None or isinstance(config, _LEAF_TYPES):
        return None

    nested = _get_field(config, _NESTED_CONFIG_KEY)
    if nested is not None and not isinstance(nested, _LEAF_TYPES):
        depth = _as_positive_int(_get_field(nested, "num_hidden_layers"))
        if depth is not None:
            return depth

    return _as_positive_int(_get_field(config, "num_hidden_layers"))


def _read_local_config_dict(
    model_path: str | os.PathLike[str] | None,
) -> dict[str, Any] | None:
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
        # "no local config" signal, not a hard failure.
        return None
    return dict(raw) if isinstance(raw, Mapping) else None


class LocalTargetConfig:
    """Lightweight attribute-accessible view of a local target ``config.json``.

    Used as a fallback when the installed Transformers version does not
    register a target checkpoint's ``model_type`` (e.g. ``qwen4_moe`` or
    ``qwen4_exp``), while preserving ``text_config`` attribute access,
    ``get()``, and ``to_dict()`` compatibility with HF ``PretrainedConfig``.
    """

    def __init__(self, data: Mapping[str, Any]):
        self._raw = deepcopy(dict(data))
        for key, value in self._raw.items():
            if key in _NESTED_SUBCONFIG_KEYS and isinstance(value, Mapping):
                setattr(self, key, LocalTargetConfig(value))
            else:
                setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        return deepcopy(self._raw)


def load_local_target_config(
    model_path: str | os.PathLike[str] | None,
) -> LocalTargetConfig | None:
    """Load ``<model_path>/config.json`` into a :class:`LocalTargetConfig`."""
    raw = _read_local_config_dict(model_path)
    return LocalTargetConfig(raw) if raw is not None else None


def extract_target_text_config(config: Any) -> Any:
    """Return the text sub-config as an attribute-accessible object when present."""
    if config is None:
        return None
    if isinstance(config, Mapping):
        nested = config.get(_NESTED_CONFIG_KEY)
        if isinstance(nested, Mapping):
            return LocalTargetConfig(nested)
        return LocalTargetConfig(config)
    nested = getattr(config, _NESTED_CONFIG_KEY, None)
    if nested is None:
        return config
    if isinstance(nested, Mapping):
        return LocalTargetConfig(nested)
    return nested


def extract_target_model_types(target_config_or_path: Any) -> tuple[str, ...]:
    """Return normalized ``model_type`` strings from top-level and ``text_config``."""
    config = target_config_or_path
    if isinstance(config, (str, os.PathLike)):
        config = _read_local_config_dict(config)
    if config is None or isinstance(config, _LEAF_TYPES):
        return ()

    model_types: list[str] = []
    for container in (config, _get_field(config, _NESTED_CONFIG_KEY)):
        if container is None or isinstance(container, _LEAF_TYPES):
            continue
        raw_type = _get_field(container, "model_type")
        if isinstance(raw_type, str):
            normalized = raw_type.strip().lower()
            if normalized and normalized not in model_types:
                model_types.append(normalized)
    return tuple(model_types)


def target_uses_final_norm(target_config_or_path: Any) -> bool:
    """Return whether the target applies a final norm before ``lm_head``.

    Returns ``False`` for architectures in :data:`NO_FINAL_NORM_MODEL_TYPES`
    (such as Qwen4, which ends in ``hyper_connection_mixer`` with no trailing
    RMSNorm) and ``True`` otherwise.
    """
    return not any(
        model_type in NO_FINAL_NORM_MODEL_TYPES
        for model_type in extract_target_model_types(target_config_or_path)
    )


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
    raw = _read_local_config_dict(model_path)
    if raw is None:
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
    "NO_FINAL_NORM_MODEL_TYPES",
    "LocalTargetConfig",
    "extract_target_model_types",
    "extract_target_text_config",
    "load_local_target_config",
    "resolve_local_num_hidden_layers",
    "resolve_num_hidden_layers_from_config",
    "resolve_strict_local_num_hidden_layers",
    "target_uses_final_norm",
]
