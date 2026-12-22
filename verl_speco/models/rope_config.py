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

__all__ = [
    "collect_rope_scaling_types",
    "is_mrope_config",
    "resolve_rope_config",
    "strip_mrope_config",
]

DEFAULT_ROPE_THETA = 10000.0
_LAYER_TYPE_KEYS = ("full_attention", "sliding_attention")
_SCALING_TYPE_KEYS = ("rope_type", "type", "scaling_type")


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


def _normalize_scaling_type(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    compact = text.replace("_", "").replace("-", "")
    if compact == "mrope":
        return "mrope"
    return text


def _canonical_scaling_type(mapping: Mapping[str, Any]) -> str | None:
    values = [_normalize_scaling_type(mapping.get(key)) for key in _SCALING_TYPE_KEYS]
    values = [value for value in values if value is not None]
    if not values:
        return None
    non_default = [value for value in values if value != "default"]
    non_mrope = [value for value in non_default if value != "mrope"]
    if non_mrope:
        return non_mrope[0]
    if "mrope" in non_default:
        return "mrope"
    return values[0]


def _select_layer_type(value: Any) -> Any:
    """Flatten a per-layer-type RoPE block to one usable config.

    Laguna-style configs nest separate full/sliding RoPE settings. A draft
    transformer has one RoPE module, so prefer the global ``full_attention``
    variant and fall back to ``sliding_attention`` when that is all the target
    provides. Empty layer blocks are skipped so they cannot shadow a valid
    sibling.
    """

    mapping = _as_mapping(value)
    if mapping is None:
        return value
    if not any(key in mapping for key in _LAYER_TYPE_KEYS):
        return mapping
    for key in _LAYER_TYPE_KEYS:
        selected = mapping.get(key)
        if selected is None:
            continue
        selected_mapping = _as_mapping(selected)
        if isinstance(selected_mapping, Mapping) and not selected_mapping:
            continue
        return _select_layer_type(selected)
    return None


def _scaling_from_parameters(parameters: Any) -> dict[str, Any] | None:
    mapping = _as_mapping(parameters)
    if mapping is None:
        return None
    # transformers v5 stores the scaling type alongside rope_theta. A block that
    # only carries rope_theta is a base-only config, not a scaling mode.
    canonical = _canonical_scaling_type(mapping)
    if any(
        key in mapping for key in ("mrope_section", "mrope_interleaved")
    ) and canonical in (None, "default"):
        # mRoPE markers identify the positional scheme, but must not discard an
        # explicit non-default scaling type (for example YaRN + mRoPE).
        canonical = "mrope"
    if canonical is None:
        return None
    result = dict(mapping)
    result["rope_type"] = canonical
    return result


def _resolve_base_value(source: Any) -> float | None:
    base = _lookup(source, "rope_theta")
    if base is not None:
        return float(base)
    for field in ("rope_parameters", "rope_scaling"):
        selected = _as_mapping(_select_layer_type(_lookup(source, field)))
        if selected is None:
            continue
        value = selected.get("rope_theta")
        if value is not None:
            return float(value)
    text_config = _lookup(source, "text_config")
    if text_config is not None and text_config is not source:
        return _resolve_base_value(text_config)
    return None


def _resolve_scaling(
    source: Any, default_base: float = DEFAULT_ROPE_THETA
) -> dict[str, Any] | None:
    parameters_mapping = _as_mapping(
        _select_layer_type(_lookup(source, "rope_parameters"))
    )
    scaling = _scaling_from_parameters(parameters_mapping)
    if scaling is None:
        legacy_mapping = _as_mapping(
            _select_layer_type(_lookup(source, "rope_scaling"))
        )
        scaling = _scaling_from_parameters(legacy_mapping)
    if scaling is None:
        text_config = _lookup(source, "text_config")
        if text_config is not None and text_config is not source:
            _, scaling = resolve_rope_config(text_config, default_base=default_base)
    return scaling


def resolve_rope_config(
    source: Any, default_base: float = DEFAULT_ROPE_THETA
) -> tuple[float, dict[str, Any] | None]:
    """Return ``(rope_theta, rope_scaling)`` for v4 and v5 configs.

    Priority: top-level ``rope_theta`` (an overlay-written config must round-trip
    unchanged), then the selected v5 ``rope_parameters.rope_theta``, then the
    selected legacy ``rope_scaling.rope_theta``. Scaling comes from v5
    ``rope_parameters`` or the legacy ``rope_scaling`` field.
    """

    raw_base = _resolve_base_value(source)
    base = float(default_base if raw_base is None else raw_base)
    scaling = _resolve_scaling(source, default_base=base)
    return base, scaling


def _contains_mrope(value: Any) -> bool:
    mapping = _as_mapping(value)
    if mapping is None:
        return False
    if any(key in mapping for key in ("mrope_section", "mrope_interleaved")):
        return True
    if any(
        _normalize_scaling_type(mapping.get(key)) == "mrope"
        for key in _SCALING_TYPE_KEYS
    ):
        return True
    for key in _LAYER_TYPE_KEYS:
        if key in mapping and _contains_mrope(mapping[key]):
            return True
    return False


def _selected_rope_mapping(source: Any) -> Mapping[str, Any] | None:
    for field in ("rope_parameters", "rope_scaling"):
        candidate = _as_mapping(_select_layer_type(_lookup(source, field)))
        if candidate is None or not candidate:
            continue
        if _scaling_from_parameters(candidate) is not None or _contains_mrope(
            candidate
        ):
            return candidate
    return None


def is_mrope_config(source: Any) -> bool:
    """Return whether the selected RoPE layer configuration is mRoPE.

    Sibling layer blocks that are not selected by ``_select_layer_type`` do not
    make a linear/default selected configuration mRoPE. Composite configs fall
    back to their ``text_config``.
    """

    selected = _selected_rope_mapping(source)
    if selected is not None:
        return _contains_mrope(selected)
    text_config = _lookup(source, "text_config")
    return (
        text_config is not None
        and text_config is not source
        and is_mrope_config(text_config)
    )


def _collect_scaling_types(value: Any, result: list[str]) -> None:
    mapping = _as_mapping(value)
    if mapping is None:
        return
    for key in _SCALING_TYPE_KEYS:
        normalized = _normalize_scaling_type(mapping.get(key))
        if normalized is not None:
            result.append(normalized)
    for key in _LAYER_TYPE_KEYS:
        if key in mapping:
            _collect_scaling_types(mapping[key], result)


def collect_rope_scaling_types(source: Any) -> list[str]:
    """Return distinct normalized scaling types configured anywhere in source."""

    collected: list[str] = []
    for field in ("rope_parameters", "rope_scaling"):
        _collect_scaling_types(_lookup(source, field), collected)
    text_config = _lookup(source, "text_config")
    if text_config is not None and text_config is not source:
        collected.extend(collect_rope_scaling_types(text_config))
    result: list[str] = []
    seen: set[str] = set()
    for scaling_type in collected:
        if scaling_type not in seen:
            seen.add(scaling_type)
            result.append(scaling_type)
    return result


def strip_mrope_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove multimodal RoPE fields from a text-only draft config dict.

    A text-only EAGLE3 draft receives 2-D position ids; selecting
    ``LlamaMutiRotaryEmbedding`` from a copied VL target config would expect
    3-D mRoPE positions and either crash or silently mis-encode. Preserve the
    selected RoPE base as a plain default config so Qwen-style ``theta=1e6`` is
    not lost with the mRoPE block.
    """

    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        strip_mrope_config(text_config)

    rope_parameters = config.get("rope_parameters")
    rope_scaling = config.get("rope_scaling")
    if not (_contains_mrope(rope_parameters) or _contains_mrope(rope_scaling)):
        return config
    base = _resolve_base_value(config)
    selected_scaling = _resolve_scaling(
        config, default_base=DEFAULT_ROPE_THETA if base is None else base
    )
    config.pop("rope_parameters", None)
    config.pop("rope_scaling", None)
    for key in ("mrope_section", "mrope_interleaved"):
        config.pop(key, None)
    if base is not None and config.get("rope_theta") is not None:
        config["rope_theta"] = float(base)
    if selected_scaling is not None and selected_scaling.get("rope_type") != "mrope":
        flattened = dict(selected_scaling)
        for key in ("mrope_section", "mrope_interleaved"):
            flattened.pop(key, None)
        for key in ("type", "scaling_type"):
            if _normalize_scaling_type(flattened.get(key)) == "mrope":
                flattened.pop(key, None)
        if base is not None:
            flattened["rope_theta"] = float(base)
        config["rope_parameters"] = flattened
    elif base is not None:
        config["rope_parameters"] = {
            "rope_theta": float(base),
            "rope_type": "default",
        }
    return config
