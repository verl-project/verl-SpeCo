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
"""Canonical input embedding parameter keys and backend initialization helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CANONICAL_EMBEDDING_PARAM_NAMES: tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "model.text_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)

CANONICAL_EMBEDDING_MODULE_NAMES: tuple[str, ...] = tuple(
    name.removesuffix(".weight") for name in CANONICAL_EMBEDDING_PARAM_NAMES
)


def is_embedding_param_name(name: str) -> bool:
    """Return whether ``name`` refers to an input ``embed_tokens.weight`` tensor."""
    return name == "embed_tokens.weight" or name.endswith(".embed_tokens.weight")


def is_embedding_module_name(name: str) -> bool:
    """Return whether ``name`` refers to an input ``embed_tokens`` module path."""
    return name == "embed_tokens" or name.endswith(".embed_tokens")


def loaded_embedding_from_loading_info(
    loading_info: Mapping[str, Any] | None,
) -> bool:
    """Return whether HuggingFace ``output_loading_info`` loaded ``embed_tokens``."""
    if not isinstance(loading_info, Mapping) or (
        "missing_keys" not in loading_info and "mismatched_keys" not in loading_info
    ):
        return False
    missing_keys = {str(k) for k in loading_info.get("missing_keys", ())}
    mismatched_keys = {
        str(item[0] if isinstance(item, (tuple, list)) else item)
        for item in loading_info.get("mismatched_keys", ())
    }
    return not any(
        is_embedding_param_name(key) for key in (missing_keys | mismatched_keys)
    )


_LEGACY_SPECO_METADATA_KEYS = frozenset(
    {"step", "complete", "serialization", "buffer_state_file"}
)


def is_speco_drafter_checkpoint_metadata(
    spec_model_path: str | None,
    metadata: Mapping[str, Any] | None,
) -> bool:
    """Return whether ``metadata`` proves SpeCo drafter checkpoint provenance.

    Recognizes current SpeCo checkpoints (``format='pretrained_drafter_checkpoint'``),
    format-less metadata carrying positive SpeCo-specific embedding-sync markers
    (``has_ever_applied_target_embedding is True`` or a non-negative integer
    ``applied_target_embedding_weight_step`` without ``has_ever_applied_target_embedding=False``),
    and legacy SpeCo managed checkpoints (``draft_step_<N>/metadata.json`` containing
    a matching integer ``step`` without third-party keys). Explicit unrelated formats,
    generic training counters, and generic DCP optimizer manifests return ``False``.
    """
    if not isinstance(metadata, Mapping) or not metadata:
        return False
    if metadata.get("complete", True) is not True:
        return False
    raw_format = metadata.get("format")
    if raw_format is not None:
        return raw_format == "pretrained_drafter_checkpoint"
    trainer_state = metadata.get("trainer_state")
    if isinstance(trainer_state, Mapping):
        has_applied = trainer_state.get("has_ever_applied_target_embedding")
        if has_applied is True:
            return True
        if has_applied is None:
            applied_step = trainer_state.get("applied_target_embedding_weight_step")
            if type(applied_step) is int and applied_step >= 0:
                return True
    if spec_model_path:
        from verl_speco.trainer.checkpoint import _managed_checkpoint_step

        managed_step = _managed_checkpoint_step(str(spec_model_path))
        raw_step = metadata.get("step")
        if (
            managed_step is not None
            and type(raw_step) is int
            and raw_step == managed_step
            and set(metadata.keys()).issubset(_LEGACY_SPECO_METADATA_KEYS)
        ):
            return True
    return False


def should_preserve_checkpoint_embedding(
    spec_model_path: str | None,
    *,
    loaded_from_checkpoint: bool,
    trains_draft_embeddings: bool = False,
    used_released_weights: bool = False,
) -> bool:
    """Return whether a checkpoint's loaded ``embed_tokens`` should be kept.

    External initial checkpoints without verified SpeCo checkpoint metadata still
    seed frozen draft embeddings from ``target_model_path``.  SpeCo-managed
    checkpoints (which persist synced embeddings alongside recognized
    ``metadata.json``), released weights with embedded tables, and backends that
    fine-tune draft embeddings (P-EAGLE) keep the loaded checkpoint tensor.
    """
    if not loaded_from_checkpoint:
        return False
    if trains_draft_embeddings or used_released_weights:
        return True
    if not spec_model_path:
        return False
    from verl_speco.trainer.checkpoint import get_drafter_checkpoint_metadata

    metadata = get_drafter_checkpoint_metadata(spec_model_path)
    return is_speco_drafter_checkpoint_metadata(spec_model_path, metadata)


def initialize_draft_embeddings(
    backend: Any,
    draft_model: Any,
    *,
    target_model_path: str,
    spec_model_path: str | None,
    loaded_from_checkpoint: bool,
    trains_draft_embeddings: bool | None = None,
    used_released_weights: bool = False,
    skip_loading: bool = False,
    freeze: bool | None = None,
) -> bool:
    """Seed/preserve and optionally freeze draft embeddings uniformly across backends."""
    trains = (
        bool(getattr(backend, "trains_draft_embeddings", False))
        if trains_draft_embeddings is None
        else bool(trains_draft_embeddings)
    )
    preserve = should_preserve_checkpoint_embedding(
        spec_model_path,
        loaded_from_checkpoint=loaded_from_checkpoint,
        trains_draft_embeddings=trains,
        used_released_weights=used_released_weights,
    )
    backend._embedding_loaded_from_checkpoint_preserved = preserve
    if not skip_loading and not preserve:
        draft_model.load_embedding(target_model_path)
    should_freeze = (not trains) if freeze is None else bool(freeze)
    if should_freeze:
        draft_model.freeze_embedding()
    return preserve
