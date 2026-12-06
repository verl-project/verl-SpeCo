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
"""Shared transformers-v4/v5 RoPE config resolution."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["is_mrope_config", "resolve_rope_config", "strip_mrope_config"]

DEFAULT_ROPE_THETA = 10000.0
_LAYER_TYPE_KEYS = ("full_attention", "sliding_attention")


def _lookup(source: Any, key: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _as_mapping(value: Any) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        return converted if isinstance(converted, Mapping) else None
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, Mapping):
        return attributes
    return None


def _select_layer_type(value: Any) -> Any:
    """Flatten a per-layer-type RoPE block to one usable config.

    Laguna-style configs nest separate full/sliding RoPE settings. A draft
    transformer has one RoPE module, so prefer the global ``full_attention``
    variant and fall back to ``sliding_attention`` when that is all the target
    provides.
    """

    mapping = _as_mapping(value)
    if mapping is None:
        return value
    if not any(key in mapping for key in _LAYER_TYPE_KEYS):
        return mapping
    for key in _LAYER_TYPE_KEYS:
        selected = mapping.get(key)
        if selected is not None:
            return _select_layer_type(selected)
    return None


def _scaling_from_parameters(parameters: Any) -> dict[str, Any] | None:
    mapping = _as_mapping(parameters)
    if mapping is None:
        return None
    # transformers v5 stores the scaling type alongside rope_theta. A block that
    # only carries rope_theta is a base-only config, not a scaling mode.
    if not any(key in mapping for key in ("rope_type", "type", "scaling_type")):
        return None
    return dict(mapping)


def resolve_rope_config(
    source: Any, default_base: float = DEFAULT_ROPE_THETA
) -> tuple[float, dict[str, Any] | None]:
    """Return ``(rope_theta, rope_scaling)`` for v4 and v5 configs.

    Priority: top-level ``rope_theta`` (an overlay-written config must round-trip
    unchanged), then the selected v5 ``rope_parameters.rope_theta``. Scaling comes
    from v5 ``rope_parameters`` or the legacy ``rope_scaling`` field.
    """

    rope_parameters = _select_layer_type(_lookup(source, "rope_parameters"))
    parameters_mapping = _as_mapping(rope_parameters)
    base = _lookup(source, "rope_theta")
    if base is None and parameters_mapping is not None:
        base = parameters_mapping.get("rope_theta")
    base = float(default_base if base is None else base)

    scaling = _scaling_from_parameters(parameters_mapping)
    if scaling is None:
        legacy = _select_layer_type(_lookup(source, "rope_scaling"))
        legacy_mapping = _as_mapping(legacy)
        if legacy_mapping is not None:
            scaling = dict(legacy_mapping)
    return base, scaling


def _contains_mrope(value: Any) -> bool:
    mapping = _as_mapping(value)
    if mapping is None:
        return False
    if any(key in mapping for key in ("mrope_section", "mrope_interleaved")):
        return True
    scaling_type = str(
        mapping.get("rope_type", mapping.get("type", mapping.get("scaling_type", "")))
    ).lower()
    if "mrope" in scaling_type or "mrope" in scaling_type.replace("_", ""):
        return True
    for key in _LAYER_TYPE_KEYS:
        if key in mapping and _contains_mrope(mapping[key]):
            return True
    return False


def is_mrope_config(source: Any) -> bool:
    return _contains_mrope(_lookup(source, "rope_parameters")) or _contains_mrope(
        _lookup(source, "rope_scaling")
    )


def strip_mrope_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove multimodal RoPE fields from a text-only draft config dict.

    A text-only EAGLE3 draft receives 2-D position ids; selecting
    ``LlamaMutiRotaryEmbedding`` from a copied VL target config would expect
    3-D mRoPE positions and either crash or silently mis-encode. Preserve the
    selected RoPE base as a plain default config so Qwen-style ``theta=1e6`` is
    not lost with the mRoPE block.
    """

    rope_parameters = config.get("rope_parameters")
    rope_scaling = config.get("rope_scaling")
    if not (_contains_mrope(rope_parameters) or _contains_mrope(rope_scaling)):
        return config
    selected = _select_layer_type(rope_parameters)
    if selected is None:
        selected = _select_layer_type(rope_scaling)
    selected_mapping = _as_mapping(selected)
    base = _lookup(selected_mapping, "rope_theta")
    if base is None:
        base = config.get("rope_theta")
    config.pop("rope_parameters", None)
    config.pop("rope_scaling", None)
    if base is not None:
        config["rope_parameters"] = {
            "rope_theta": float(base),
            "rope_type": "default",
        }
    return config
