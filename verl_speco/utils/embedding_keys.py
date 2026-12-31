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
_MISSING = object()


def _cfg_lookup(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        if key not in cfg:
            return default
        try:
            return cfg.get(key, default)
        except Exception:  # noqa: BLE001
            return default
    getter = getattr(cfg, "get", None)
    if callable(getter):
        try:
            value = getter(key, _MISSING)
            return default if value is _MISSING else value
        except TypeError:
            pass
    value = getattr(cfg, key, _MISSING)
    return default if value is _MISSING else value


def _cfg_lookup_path(cfg: Any, path: tuple[str, ...]) -> Any:
    cur = cfg
    for key in path:
        cur = _cfg_lookup(cur, key, _MISSING)
        if cur is _MISSING or cur is None:
            return None
    return cur


def _resolve_backend_drafter_training_configs(backend: Any) -> list[Any]:
    if backend is None:
        return []
    configs: list[Any] = []
    train_cfg = getattr(backend, "train_config", None)
    if train_cfg is not None:
        configs.append(train_cfg)
    cfg = getattr(backend, "config", None)
    if cfg is not None:
        for path in (
            ("rollout", "drafter", "training"),
            ("actor_rollout_ref", "rollout", "drafter", "training"),
            ("drafter", "training"),
            ("training",),
        ):
            found = _cfg_lookup_path(cfg, path)
            if found is not None:
                if found is not train_cfg:
                    configs.append(found)
                break
    return configs


def _parse_optional_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    from verl_speco.trainer.standalone_resume import parse_bool_setting

    return parse_bool_setting(value, default=default)


def resolve_checkpoint_embedding_policy(backend: Any) -> tuple[bool, bool]:
    """Resolve ``(sync_target_embeddings, resume_trainer_state)`` from backend config.

    Mirrors ``DrafterBaseTrainer`` resume semantics: checks ``backend.train_config``
    first and falls back per key to ``backend.config``'s drafter training subtree,
    reading ``resume_trainer_state_from_checkpoint`` and falling back to
    ``resume_lr_scheduler_from_checkpoint`` (default ``True`` when unset).
    """
    configs = _resolve_backend_drafter_training_configs(backend)
    raw_sync: Any = None
    for cfg in configs:
        val = _cfg_lookup(cfg, "sync_target_embeddings", _MISSING)
        if val is not _MISSING and val is not None:
            raw_sync = val
            break
    sync_enabled = _parse_optional_bool(raw_sync, default=False)

    resume_setting: Any = _MISSING
    for cfg in configs:
        val = _cfg_lookup(cfg, "resume_trainer_state_from_checkpoint", _MISSING)
        if val is not _MISSING and val is not None:
            resume_setting = val
            break
    if resume_setting is _MISSING:
        for cfg in configs:
            val = _cfg_lookup(cfg, "resume_lr_scheduler_from_checkpoint", _MISSING)
            if val is not _MISSING:
                resume_setting = val
                break
    if resume_setting is _MISSING:
        resume_setting = True
    resume_enabled = (
        False
        if resume_setting is None
        else _parse_optional_bool(resume_setting, default=False)
    )
    return sync_enabled, resume_enabled


def has_synced_target_embedding_metadata(
    metadata: Mapping[str, Any] | None,
) -> bool:
    """Return whether ``metadata`` explicitly records an applied embedding sync."""
    if not isinstance(metadata, Mapping):
        return False
    trainer_state = metadata.get("trainer_state")
    if not isinstance(trainer_state, Mapping):
        return False
    has_applied = trainer_state.get("has_ever_applied_target_embedding")
    if has_applied is True:
        return True
    if has_applied is False:
        return False
    if has_applied is None:
        applied_step = trainer_state.get("applied_target_embedding_weight_step")
        return type(applied_step) is int and applied_step >= 0
    return False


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
    a matching integer ``step`` without third-party keys). Explicit unrelated or null
    formats, generic training counters, and generic DCP optimizer manifests return
    ``False``.
    """
    if not isinstance(metadata, Mapping) or not metadata:
        return False
    if metadata.get("complete", True) is not True:
        return False
    if "format" in metadata:
        return metadata["format"] == "pretrained_drafter_checkpoint"
    if has_synced_target_embedding_metadata(metadata):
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
    sync_target_embeddings: bool | str | None = None,
    resume_trainer_state: bool | str | None = None,
) -> bool:
    """Return whether a checkpoint's loaded ``embed_tokens`` should be kept.

    Backends that fine-tune draft embeddings (P-EAGLE) and released weights with
    embedded tables always keep the loaded checkpoint tensor.  For frozen-embedding
    backends, checkpoint ``embed_tokens`` is preserved only when all four conditions
    hold:
    1. ``loaded_from_checkpoint`` is ``True``;
    2. ``sync_target_embeddings`` is ``True``;
    3. ``resume_trainer_state`` is ``True``;
    4. ``metadata.json`` proves verified SpeCo checkpoint provenance AND explicitly
       records that target embedding synchronization was applied.

    Otherwise ``False`` is returned so the backend re-seeds frozen draft embeddings
    from ``target_model_path``.
    """
    if not loaded_from_checkpoint:
        return False
    if trains_draft_embeddings or used_released_weights:
        return True
    sync_enabled = _parse_optional_bool(sync_target_embeddings, default=False)
    resume_enabled = _parse_optional_bool(resume_trainer_state, default=True)
    if not sync_enabled or not resume_enabled:
        return False
    if not spec_model_path:
        return False
    from verl_speco.trainer.checkpoint import get_drafter_checkpoint_metadata

    metadata = get_drafter_checkpoint_metadata(spec_model_path)
    return is_speco_drafter_checkpoint_metadata(
        spec_model_path, metadata
    ) and has_synced_target_embedding_metadata(metadata)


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
    sync_target_embeddings: bool | str | None = None,
    resume_trainer_state: bool | str | None = None,
) -> bool:
    """Seed/preserve and optionally freeze draft embeddings uniformly across backends."""
    trains = (
        bool(getattr(backend, "trains_draft_embeddings", False))
        if trains_draft_embeddings is None
        else bool(trains_draft_embeddings)
    )
    if (
        loaded_from_checkpoint
        and not trains
        and not used_released_weights
        and (sync_target_embeddings is None or resume_trainer_state is None)
    ):
        cfg_sync, cfg_resume = resolve_checkpoint_embedding_policy(backend)
    else:
        cfg_sync, cfg_resume = False, True
    effective_sync = (
        cfg_sync
        if sync_target_embeddings is None
        else _parse_optional_bool(sync_target_embeddings, default=False)
    )
    effective_resume = (
        cfg_resume
        if resume_trainer_state is None
        else _parse_optional_bool(resume_trainer_state, default=True)
    )
    preserve = should_preserve_checkpoint_embedding(
        spec_model_path,
        loaded_from_checkpoint=loaded_from_checkpoint,
        trains_draft_embeddings=trains,
        used_released_weights=used_released_weights,
        sync_target_embeddings=effective_sync,
        resume_trainer_state=effective_resume,
    )
    backend._embedding_loaded_from_checkpoint_preserved = preserve
    if not skip_loading and not preserve:
        draft_model.load_embedding(target_model_path)
    should_freeze = (not trains) if freeze is None else bool(freeze)
    if should_freeze:
        draft_model.freeze_embedding()
    return preserve
