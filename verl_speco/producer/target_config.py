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
import re
from collections.abc import Container, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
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

# Explicit auxiliary hidden-state extraction locations, intentionally decoupled
# from ``NO_FINAL_NORM_MODEL_TYPES`` so target families can independently define
# (1) whether they apply a trailing final norm before ``lm_head`` and
# (2) which per-layer hidden state and layer-index offset vLLM captures.
DEFAULT_AUX_HIDDEN_STATE = "block_output"
BLOCK_INPUT_AUX_HIDDEN_STATE = "block_input"


@dataclass(frozen=True)
class TargetAuxExtractionSpec:
    """Target-specific auxiliary hidden-state extraction location contract.

    Attributes:
        aux_hidden_state: Which hidden state vLLM extracts for each target layer
            (e.g. ``"block_output"`` or ``"block_input"``). Layer-ID indexing
            remains governed by the fixed standalone ``+1`` convention in
            ``verl_speco.standalone_layer_ids``.
    """

    aux_hidden_state: str = DEFAULT_AUX_HIDDEN_STATE


DEFAULT_AUX_EXTRACTION_SPEC = TargetAuxExtractionSpec(
    aux_hidden_state=DEFAULT_AUX_HIDDEN_STATE,
)

_BLOCK_INPUT_AUX_EXTRACTION_SPEC = TargetAuxExtractionSpec(
    aux_hidden_state=BLOCK_INPUT_AUX_HIDDEN_STATE,
)

TARGET_AUX_EXTRACTION_SPECS: Mapping[str, TargetAuxExtractionSpec] = MappingProxyType(
    {
        "qwen4": _BLOCK_INPUT_AUX_EXTRACTION_SPEC,
        "qwen4_text": _BLOCK_INPUT_AUX_EXTRACTION_SPEC,
        "qwen4_exp": _BLOCK_INPUT_AUX_EXTRACTION_SPEC,
        "qwen4_exp_text": _BLOCK_INPUT_AUX_EXTRACTION_SPEC,
        "qwen4_moe": _BLOCK_INPUT_AUX_EXTRACTION_SPEC,
        "qwen4_moe_text": _BLOCK_INPUT_AUX_EXTRACTION_SPEC,
    }
)


@dataclass(frozen=True)
class TargetFeatureSpec:
    """Resolved target-architecture contract separating final norm and aux capture.

    When target architecture metadata cannot be resolved (for example an
    uncached Hub repo ID, missing/unreadable local ``config.json``, or a config
    without ``model_type``), ``model_types`` is empty, ``is_resolved`` is
    ``False``, and both ``uses_final_norm`` and ``aux_extraction`` are ``None``.
    """

    model_types: tuple[str, ...]
    uses_final_norm: bool | None
    aux_extraction: TargetAuxExtractionSpec | None

    @property
    def aux_hidden_state(self) -> str | None:
        return (
            self.aux_extraction.aux_hidden_state
            if self.aux_extraction is not None
            else None
        )

    @property
    def is_resolved(self) -> bool:
        return bool(self.model_types)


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


def _is_explicit_local_path(path_str: str) -> bool:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return True
    return path_str.startswith((".", "/", "~", "\\"))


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


def _cached_hub_config_path(model_id: str) -> Path | None:
    """Return the cached Hub ``config.json`` path, or ``None`` on cache miss."""
    if not model_id or not model_id.strip() or _is_explicit_local_path(model_id):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=model_id, filename="config.json")
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(cached, str) or not cached:
        return None
    return Path(cached)


def _read_cached_hub_config_dict(
    model_id: str,
    *,
    strict: bool = False,
) -> dict[str, Any] | None:
    """Read ``config.json`` from the local HuggingFace cache without network I/O."""
    cached_path = _cached_hub_config_path(model_id)
    if cached_path is None:
        return None
    try:
        raw = json.loads(cached_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        if strict:
            raise ValueError(
                f"Cached target config {cached_path} for {model_id!r} is unreadable "
                f"or not a valid JSON object: {exc}"
            ) from exc
        return None
    if not isinstance(raw, Mapping):
        if strict:
            raise ValueError(
                f"Cached target config {cached_path} for {model_id!r} is not a JSON object"
            )
        return None
    return dict(raw)


def _find_invalid_depth_in_raw_config(
    raw: Mapping[str, Any], source_desc: str
) -> str | None:
    """Return an error reason when ``num_hidden_layers`` is explicitly invalid."""
    nested = raw.get(_NESTED_CONFIG_KEY)
    if isinstance(nested, Mapping) and "num_hidden_layers" in nested:
        if _as_positive_int(nested.get("num_hidden_layers")) is None:
            return (
                f"{source_desc} declares an invalid text_config.num_hidden_layers="
                f"{nested.get('num_hidden_layers')!r}"
            )
    if (
        "num_hidden_layers" in raw
        and resolve_num_hidden_layers_from_config(raw) is None
    ):
        return (
            f"{source_desc} declares an invalid num_hidden_layers="
            f"{raw.get('num_hidden_layers')!r}"
        )
    return None


def find_broken_cached_hub_target_config(
    model_path: str | os.PathLike[str] | None,
) -> str | None:
    """Return an error reason when a cached Hub ``config.json`` is unreadable/malformed."""
    if not model_path:
        return None
    try:
        path_str = os.fspath(model_path)
    except TypeError:
        return None
    if not isinstance(path_str, str) or not path_str.strip():
        return None
    cached_path = _cached_hub_config_path(path_str)
    if cached_path is None:
        return None
    try:
        raw = _read_cached_hub_config_dict(path_str, strict=True)
    except ValueError as exc:
        return str(exc)
    if raw is not None:
        return _find_invalid_depth_in_raw_config(
            raw, f"Cached target config {cached_path} for {path_str!r}"
        )
    return None


def has_local_or_cached_target_config(
    model_path: str | os.PathLike[str] | None,
) -> bool:
    """Return ``True`` when ``model_path`` has a local or cached Hub ``config.json``."""
    if not model_path:
        return False
    try:
        path_str = os.fspath(model_path)
    except TypeError:
        return False
    if not isinstance(path_str, str) or not path_str.strip():
        return False
    if (Path(path_str) / "config.json").is_file():
        return True
    return _cached_hub_config_path(path_str) is not None


def _read_target_config_dict(
    model_path: str | os.PathLike[str] | None,
    *,
    allow_hf_cache: bool = True,
) -> dict[str, Any] | None:
    raw = _read_local_config_dict(model_path)
    if raw is not None or not allow_hf_cache or not model_path:
        return raw
    try:
        path_str = os.fspath(model_path)
    except TypeError:
        return None
    if not isinstance(path_str, str) or not path_str.strip():
        return None
    return _read_cached_hub_config_dict(path_str)


def resolve_cached_hub_num_hidden_layers(
    model_path: str | os.PathLike[str] | None,
    *,
    strict: bool = True,
) -> int | None:
    """Resolve target depth from a cached Hub ``config.json`` without network I/O.

    Returns ``None`` on a genuine cache miss. When ``strict=True`` (default),
    malformed cached JSON or a cached config lacking a positive
    ``num_hidden_layers`` fails closed with ``ValueError`` instead of collapsing
    into a cache miss.
    """
    if not model_path:
        return None
    try:
        path_str = os.fspath(model_path)
    except TypeError:
        return None
    if not isinstance(path_str, str) or not path_str.strip():
        return None
    cached_path = _cached_hub_config_path(path_str)
    if cached_path is None:
        return None
    cached = _read_cached_hub_config_dict(path_str, strict=strict)
    if cached is None:
        return None
    depth = resolve_num_hidden_layers_from_config(cached)
    if depth is None and strict:
        raise ValueError(
            f"Cached target config {cached_path} for {path_str!r} exists but exposes "
            "no usable positive num_hidden_layers"
        )
    return depth


def resolve_local_or_cached_num_hidden_layers(
    model_path: str | os.PathLike[str] | None,
    *,
    allow_hf_cache: bool = True,
) -> int | None:
    """Resolve target depth from local ``config.json`` or local HF cache."""
    raw = _read_target_config_dict(model_path, allow_hf_cache=allow_hf_cache)
    if raw is None:
        return None
    return resolve_num_hidden_layers_from_config(raw)


def target_tie_word_embeddings(
    target_config_or_path: Any,
    *,
    allow_hf_cache: bool = True,
) -> bool | None:
    """Return ``tie_word_embeddings`` when explicitly declared as a bool, else ``None``."""
    config = target_config_or_path
    if isinstance(config, (str, os.PathLike)):
        config = _read_target_config_dict(config, allow_hf_cache=allow_hf_cache)
    if config is None or isinstance(config, _LEAF_TYPES):
        return None

    for container in (_get_field(config, _NESTED_CONFIG_KEY), config):
        if container is None or isinstance(container, _LEAF_TYPES):
            continue
        raw_value = _get_field(container, "tie_word_embeddings")
        if isinstance(raw_value, bool):
            return raw_value
    return None


def find_broken_local_target_config(
    model_path: str | os.PathLike[str] | None,
) -> str | None:
    """Return an error reason for a broken local snapshot path, or ``None``.

    Flags three local-path failures so callers fail closed consistently:
    an existing ``config.json`` that is unreadable or not a valid JSON object,
    an existing directory with no ``config.json``, or a missing absolute path.
    """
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
        raw_local = _read_local_config_dict(model_path)
        if raw_local is None:
            return (
                f"Target model config {config_path} exists but is unreadable or not a "
                "valid JSON object"
            )
        invalid_depth = _find_invalid_depth_in_raw_config(
            raw_local, f"Target model config {config_path}"
        )
        if invalid_depth is not None:
            return invalid_depth
    if model_dir.is_dir() and not config_path.is_file():
        return f"Target model directory {model_dir} has no config.json"
    if model_dir.is_absolute() and not model_dir.exists():
        return f"Absolute local target model path {model_dir} does not exist"
    return None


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


def extract_target_model_types(
    target_config_or_path: Any,
    *,
    allow_hf_cache: bool = True,
) -> tuple[str, ...]:
    """Return normalized ``model_type`` strings from top-level and ``text_config``.

    Accepts an already-loaded target HF config object, mapping, local model
    directory path, or (when ``allow_hf_cache=True``) a cached Hub repo ID.
    Returns ``()`` whenever the target architecture cannot be resolved.
    """
    config = target_config_or_path
    if isinstance(config, (str, os.PathLike)):
        config = _read_target_config_dict(config, allow_hf_cache=allow_hf_cache)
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


def _uses_final_norm_for_model_types(model_types: tuple[str, ...]) -> bool | None:
    if not model_types:
        return None
    return not any(
        model_type in NO_FINAL_NORM_MODEL_TYPES for model_type in model_types
    )


def _aux_extraction_spec_for_model_types(
    model_types: tuple[str, ...],
) -> TargetAuxExtractionSpec | None:
    if not model_types:
        return None
    matched = {
        TARGET_AUX_EXTRACTION_SPECS[model_type]
        for model_type in model_types
        if model_type in TARGET_AUX_EXTRACTION_SPECS
    }
    if len(matched) > 1:
        raise ValueError(
            "Conflicting target auxiliary hidden-state extraction specs for "
            f"model_types={model_types!r}: {matched!r}"
        )
    if len(matched) == 1:
        return next(iter(matched))
    return DEFAULT_AUX_EXTRACTION_SPEC


def target_uses_final_norm(
    target_config_or_path: Any,
    *,
    allow_hf_cache: bool = True,
) -> bool | None:
    """Return whether the target applies a final norm before ``lm_head``.

    Distinguishes three states explicitly:

    - ``True``: ``model_type`` was identified and is not listed in
      :data:`NO_FINAL_NORM_MODEL_TYPES` (standard trailing-norm assumption).
    - ``False``: ``model_type`` was identified and is in
      :data:`NO_FINAL_NORM_MODEL_TYPES` (e.g. Qwen4, which terminates in
      ``hyper_connection_mixer`` without a trailing RMSNorm).
    - ``None``: target architecture could not be identified (e.g. uncached Hub
      repo ID, unreadable/malformed local ``config.json``, or missing
      ``model_type``).
    """
    return _uses_final_norm_for_model_types(
        extract_target_model_types(target_config_or_path, allow_hf_cache=allow_hf_cache)
    )


def target_aux_extraction_spec(
    target_config_or_path: Any,
    *,
    allow_hf_cache: bool = True,
) -> TargetAuxExtractionSpec | None:
    """Return the target's auxiliary hidden-state extraction spec, or ``None``.

    Resolved independently from :func:`target_uses_final_norm` via
    :data:`TARGET_AUX_EXTRACTION_SPECS`. Returns ``None`` when the target
    architecture cannot be identified.
    """
    return _aux_extraction_spec_for_model_types(
        extract_target_model_types(target_config_or_path, allow_hf_cache=allow_hf_cache)
    )


def target_aux_hidden_state_mode(
    target_config_or_path: Any,
    *,
    allow_hf_cache: bool = True,
) -> str | None:
    """Return the auxiliary hidden-state mode (e.g. ``'block_input'``), or ``None``."""
    spec = target_aux_extraction_spec(
        target_config_or_path, allow_hf_cache=allow_hf_cache
    )
    return spec.aux_hidden_state if spec is not None else None


def resolve_target_feature_spec(
    target_config_or_path: Any,
    *,
    allow_hf_cache: bool = True,
) -> TargetFeatureSpec:
    """Resolve both final-norm presence and auxiliary extraction independently."""
    model_types = extract_target_model_types(
        target_config_or_path, allow_hf_cache=allow_hf_cache
    )
    return TargetFeatureSpec(
        model_types=model_types,
        uses_final_norm=_uses_final_norm_for_model_types(model_types),
        aux_extraction=_aux_extraction_spec_for_model_types(model_types),
    )


_AUTO_CONFIG_DISPATCH_MODULE = "transformers.models.auto.configuration_auto"


def _message_mentions_model_type(message: str, model_type: str) -> bool:
    return (
        re.search(rf"(?<![a-z0-9_.-]){re.escape(model_type)}(?![a-z0-9_.-])", message)
        is not None
    )


def _has_remote_auto_config(raw_config: Mapping[str, Any]) -> bool:
    auto_map = raw_config.get("auto_map")
    return isinstance(auto_map, Mapping) and bool(auto_map.get("AutoConfig"))


def _innermost_traceback_module(exc: BaseException) -> str | None:
    tb = exc.__traceback__
    if tb is None:
        return None
    while tb.tb_next is not None:
        tb = tb.tb_next
    module_name = tb.tb_frame.f_globals.get("__name__")
    return module_name if isinstance(module_name, str) else None


def _originated_in_auto_config_dispatch(exc: BaseException) -> bool:
    for candidate in (exc, exc.__cause__, exc.__context__):
        if candidate is None:
            continue
        if _innermost_traceback_module(candidate) == _AUTO_CONFIG_DISPATCH_MODULE:
            return True
    return False


def _originated_in_model_config_implementation(exc: BaseException) -> bool:
    module_name = _innermost_traceback_module(exc)
    if not module_name:
        return False
    if module_name == _AUTO_CONFIG_DISPATCH_MODULE:
        return False
    return module_name.startswith(
        (
            "transformers.models.",
            "transformers.configuration_utils",
            "transformers.modeling_rope_utils",
        )
    )


def _matches_unregistered_architecture_value_error(
    message: str, model_type: str
) -> bool:
    escaped = re.escape(model_type)
    if "transformers does not recognize this architecture" in message:
        return _message_mentions_model_type(message, model_type)
    if re.fullmatch(
        rf"\s*unrecognized\s+model[_ ]type(?:\s*[:=]\s*|\s+)['\"`]?{escaped}['\"`]?\s*\.?\s*",
        message,
    ):
        return True
    if re.fullmatch(
        rf"\s*unrecognized\s+(?:configuration\s+class|model\s+identifier)(?:\s+for)?(?:\s*[:=]\s*|\s+)['\"`]?{escaped}['\"`]?\s*\.?\s*",
        message,
    ):
        return True
    return False


def is_unregistered_model_type_error(
    exc: BaseException,
    raw_config: Mapping[str, Any],
    registered_model_types: Container[str],
    *,
    trust_remote_code: bool = False,
) -> bool:
    """Return ``True`` only when ``exc`` indicates an unregistered ``model_type``.

    Prevents ``LocalTargetConfig`` fallback from swallowing JSON parse errors,
    missing ``model_type`` keys, remote-code ``auto_map.AutoConfig`` errors
    under ``trust_remote_code=True``, or field-validation errors raised by
    known Transformers config classes (including registered outer architectures
    whose nested ``text_config`` raises non-dispatch errors).
    """
    if isinstance(exc, json.JSONDecodeError):
        return False
    if not isinstance(exc, (ValueError, KeyError)):
        return False
    if trust_remote_code and _has_remote_auto_config(raw_config):
        return False
    if _originated_in_model_config_implementation(exc):
        return False

    top_level_type = raw_config.get("model_type")
    if not isinstance(top_level_type, str) or not top_level_type.strip():
        return False
    top_level_clean = top_level_type.strip()
    top_level_registered = (
        top_level_clean in registered_model_types
        or top_level_clean.lower() in registered_model_types
    )

    nested_clean: str | None = None
    nested = raw_config.get(_NESTED_CONFIG_KEY)
    if isinstance(nested, Mapping):
        nested_type = nested.get("model_type")
        if isinstance(nested_type, str) and nested_type.strip():
            nested_clean = nested_type.strip()
    nested_unregistered = (
        nested_clean is not None
        and nested_clean not in registered_model_types
        and nested_clean.lower() not in registered_model_types
    )

    if isinstance(exc, KeyError):
        # Require the matching KeyError itself (not an unrelated chained
        # __context__/__cause__) to originate from Transformers AutoConfig
        # dispatch and reference one of the unregistered model_types.
        if _innermost_traceback_module(exc) != _AUTO_CONFIG_DISPATCH_MODULE:
            return False
        if top_level_registered:
            if not nested_unregistered:
                return False
            assert nested_clean is not None
            key_targets = {nested_clean.lower()}
        else:
            key_targets = {top_level_clean.lower()}
            if nested_unregistered and nested_clean is not None:
                key_targets.add(nested_clean.lower())
        return (
            len(exc.args) == 1
            and isinstance(exc.args[0], str)
            and exc.args[0].strip().lower() in key_targets
        )

    from_auto_dispatch = _originated_in_auto_config_dispatch(exc)
    if top_level_registered:
        # When the outer architecture IS registered in Transformers, only a
        # genuine CONFIG_MAPPING / AutoConfig dispatch error for an unregistered
        # nested text_config model_type may fall back; any error raised inside
        # the outer config class (or without auto-dispatch provenance) must
        # propagate unmodified.
        if not nested_unregistered or not from_auto_dispatch:
            return False
        assert nested_clean is not None
        target_unregistered = {nested_clean.lower()}
    else:
        target_unregistered = {top_level_clean.lower()}
        if nested_unregistered and nested_clean is not None and from_auto_dispatch:
            target_unregistered.add(nested_clean.lower())

    message = str(exc).lower()
    return any(
        _matches_unregistered_architecture_value_error(message, model_type)
        for model_type in target_unregistered
    )


def resolve_target_local_files_only(
    config: Any,
    target_model_config: Any = None,
) -> bool:
    """Return whether backend target-config loading must stay strictly offline.

    Respects an explicit ``local_files_only`` flag on ``target_model_config`` or
    ``rollout.drafter.training`` first, then enables offline cache-only loading
    whenever ``rollout.drafter.training.mode == "offline"`` or standard HF
    offline environment flags are active.
    """
    explicit = _get_field(target_model_config, "local_files_only")
    if explicit is not None:
        return bool(explicit)

    root = _get_field(config, "actor_rollout_ref") or config
    rollout = _get_field(root, "rollout")
    drafter = _get_field(rollout, "drafter")
    training = _get_field(drafter, "training")
    explicit_training = _get_field(training, "local_files_only")
    if explicit_training is not None:
        return bool(explicit_training)
    mode = _get_field(training, "mode")
    if isinstance(mode, str) and mode.strip().lower() == "offline":
        return True

    for env_key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        raw = os.environ.get(env_key, "").strip().lower()
        if raw in {"1", "true", "yes"}:
            return True
    return False


def load_target_config(
    model_path: str | os.PathLike[str],
    *,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
    auto_config_cls: Any = None,
) -> Any:
    """Load target config via ``AutoConfig``, falling back only on unregistered ``model_type``.

    When ``local_files_only=True``, refuses to invoke ``AutoConfig`` for
    uncached non-local Hub IDs and enforces cache-only loading so offline paths
    never perform network I/O. Any JSON corruption, missing ``model_type``,
    remote-code ``AutoConfig`` validation error, or validation error on a
    registered architecture is re-raised unmodified.
    """
    if local_files_only:
        raw_offline = _read_local_config_dict(model_path)
        if raw_offline is None:
            try:
                path_str = os.fspath(model_path)
            except TypeError:
                path_str = ""
            if isinstance(path_str, str) and path_str.strip():
                raw_offline = _read_cached_hub_config_dict(path_str, strict=True)
        if raw_offline is None and find_broken_local_target_config(model_path) is None:
            raise ValueError(
                f"Cannot resolve target config offline for {model_path!r}: "
                "pass a local snapshot directory, warm the local HF cache, "
                "or provide an already-loaded target_config."
            )

    if auto_config_cls is None:
        from transformers import AutoConfig

        auto_config_cls = AutoConfig

    loader_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if local_files_only:
        loader_kwargs["local_files_only"] = True

    try:
        return auto_config_cls.from_pretrained(model_path, **loader_kwargs)
    except (ValueError, KeyError) as exc:
        raw = _read_target_config_dict(model_path, allow_hf_cache=True)
        if raw is None:
            raise
        try:
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        except ImportError:
            raise exc from None
        if is_unregistered_model_type_error(
            exc,
            raw,
            CONFIG_MAPPING,
            trust_remote_code=trust_remote_code,
        ):
            return LocalTargetConfig(raw)
        raise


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
    "BLOCK_INPUT_AUX_HIDDEN_STATE",
    "DEFAULT_AUX_EXTRACTION_SPEC",
    "DEFAULT_AUX_HIDDEN_STATE",
    "NO_FINAL_NORM_MODEL_TYPES",
    "TARGET_AUX_EXTRACTION_SPECS",
    "LocalTargetConfig",
    "TargetAuxExtractionSpec",
    "TargetFeatureSpec",
    "extract_target_model_types",
    "extract_target_text_config",
    "find_broken_cached_hub_target_config",
    "find_broken_local_target_config",
    "is_unregistered_model_type_error",
    "load_local_target_config",
    "load_target_config",
    "resolve_cached_hub_num_hidden_layers",
    "resolve_local_num_hidden_layers",
    "resolve_local_or_cached_num_hidden_layers",
    "resolve_num_hidden_layers_from_config",
    "resolve_strict_local_num_hidden_layers",
    "resolve_target_feature_spec",
    "resolve_target_local_files_only",
    "target_aux_extraction_spec",
    "target_aux_hidden_state_mode",
    "target_tie_word_embeddings",
    "target_uses_final_norm",
]
