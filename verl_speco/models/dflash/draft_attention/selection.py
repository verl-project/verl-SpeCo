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
"""Resolve a draft architecture without importing a serving engine."""

import logging
from collections import Counter

from .base import DraftAttentionKind, DraftAttentionSpec, positive_dimension
from .gqa import GQAAttentionKind
from .mla_config import MLAAttentionKind
from .profile import TargetAttentionProfile

logger = logging.getLogger(__name__)

_GQA = GQAAttentionKind()
_MLA = MLAAttentionKind()
ATTENTION_KINDS: tuple[DraftAttentionKind, ...] = (_GQA, _MLA)

MLA_PRESETS = {
    "default": dict(_MLA.defaults, rope_interleave=True),
    "glm5": dict(
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        rope_interleave=True,
    ),
}


class _ConflictingLayers(ValueError):
    """A single draft type cannot represent distinct layer parameters."""


def _resolve(
    resolver: DraftAttentionKind,
    profile: TargetAttentionProfile,
    indices: list[int],
    *,
    mla_rank_overrides=None,
) -> DraftAttentionSpec:
    def resolve(index):
        if isinstance(resolver, MLAAttentionKind):
            return resolver.resolve_layer(
                profile, index, rank_overrides=mla_rank_overrides
            )
        return resolver.resolve_layer(profile, index)

    first = indices[0]
    params = resolve(first)
    for index in indices[1:]:
        other = resolve(index)
        if other != params:
            fields = sorted(
                k for k in params.keys() | other.keys() if other.get(k) != params.get(k)
            )
            raise _ConflictingLayers(
                f"Inconsistent {resolver.name} parameters at layers {first} and {index}: {fields}"
            )
    return DraftAttentionSpec(resolver.name, params)


def select_draft_attention(
    profile: TargetAttentionProfile | None,
    *,
    draft_model: str,
    draft_attn: str | None = None,
    mla_preset: str | None = None,
    mla_q_lora_rank: int | None = None,
    mla_kv_lora_rank: int | None = None,
    mode: str | None = None,
) -> DraftAttentionSpec:
    """Resolve scratch training, optionally inheriting target attention structure.

    ``mode`` is the deprecated target_aware_attn spelling. Checkpoint callers
    must use the saved config directly and never run this resolver.
    """
    if draft_model not in _GQA.draft_models:
        raise ValueError(f"Unsupported draft model: {draft_model!r}")
    rank_overrides = {
        name: value
        for name, value in (
            ("q_lora_rank", mla_q_lora_rank),
            ("kv_lora_rank", mla_kv_lora_rank),
        )
        if value is not None
    }
    if mla_preset is not None and (
        draft_attn == "target" or (draft_attn is None and mode == "target")
    ):
        raise ValueError(
            "draft_attn=target inherits target dimensions; use draft_attn=mla for mla_preset"
        )
    if draft_attn == "target":
        spec = _select_target(
            profile, draft_model=draft_model, mla_rank_overrides=rank_overrides
        )
    elif draft_attn is not None:
        if not isinstance(draft_attn, str) or draft_attn not in {
            k.name for k in ATTENTION_KINDS
        }:
            raise ValueError(f"Invalid draft_attn={draft_attn!r}")
        resolver = next(k for k in ATTENTION_KINDS if k.name == draft_attn)
        if draft_model not in resolver.draft_models:
            raise ValueError(f"{draft_attn} is unavailable for {draft_model}")
        if draft_attn == "mla":
            preset = "default" if mla_preset is None else mla_preset
            if not isinstance(preset, str) or preset not in MLA_PRESETS:
                raise ValueError(
                    f"Invalid mla_preset={preset!r}. Expected default or glm5"
                )
            spec = DraftAttentionSpec("mla", dict(MLA_PRESETS[preset]))
        else:
            if profile is None or not profile.layers:
                raise ValueError(f"{draft_attn} requires draft dimensions")
            # No layer matching or consistency checks for explicit choices.
            spec = DraftAttentionSpec(draft_attn, resolver.resolve_layer(profile, 0))
    else:
        spec = _select_legacy(
            profile,
            draft_model=draft_model,
            mode=mode,
            mla_rank_overrides=rank_overrides,
        )
        if spec.name == "mla" and mla_preset is not None:
            if not isinstance(mla_preset, str) or mla_preset not in MLA_PRESETS:
                raise ValueError(f"Invalid mla_preset={mla_preset!r}")
            spec = DraftAttentionSpec("mla", dict(MLA_PRESETS[mla_preset]))
    kwargs = dict(spec.config_kwargs)
    if spec.name == "mla":
        for name, value in (
            ("q_lora_rank", mla_q_lora_rank),
            ("kv_lora_rank", mla_kv_lora_rank),
        ):
            if value is not None:
                kwargs[name] = positive_dimension(f"mla_{name}", value)
    logger.info(
        "Draft model=%s selected=%s explicit=%s params=%s",
        draft_model,
        spec.name,
        draft_attn,
        kwargs,
    )
    return DraftAttentionSpec(spec.name, kwargs)


def _select_target(profile, *, draft_model, mla_rank_overrides=None):
    if profile is None or not profile.layers:
        raise ValueError("Empty target attention profile")
    labels = Counter(layer.base_type for layer in profile.layers)
    if set(labels) == {"unknown"}:
        logger.warning("All target attention layers are unknown. Falling back to gqa")
        return _resolve(_GQA, profile, list(range(len(profile.layers))))
    candidates = []
    skipped = []
    handled = set()
    for resolver in ATTENTION_KINDS:
        indices = [
            i
            for i, layer in enumerate(profile.layers)
            if layer.base_type in resolver.target_attention_types
        ]
        if not indices:
            continue
        handled.update(resolver.target_attention_types)
        if draft_model not in resolver.draft_models:
            skipped.append(f"{resolver.name} is unavailable for {draft_model}")
            continue
        # Inconsistent or malformed target dimensions must not silently select
        # a different architecture. Explicit gqa / mla remain available.
        candidates.append(
            _resolve(resolver, profile, indices, mla_rank_overrides=mla_rank_overrides)
        )
    skipped.extend(
        f"{label}: no matching type" for label in labels if label not in handled
    )
    logger.info(
        "Draft model=%s target layers=%s candidates=%s skipped=%s",
        draft_model,
        dict(labels),
        [spec.name for spec in candidates],
        skipped,
    )
    if len(candidates) != 1:
        raise ValueError(
            f"draft_attn=target requires one compatible attention type for {draft_model}; "
            f"candidates={[spec.name for spec in candidates]}, skipped={skipped}. "
            "Set draft_attn=gqa or draft_attn=mla explicitly instead"
        )
    return candidates[0]


def _select_legacy(profile, *, draft_model, mode, mla_rank_overrides=None):
    if mode not in (None, "target", "mla"):
        raise ValueError(
            f"Invalid target_aware_attn={mode!r}. Expected null, 'target' or 'mla'"
        )
    if profile is None or not profile.layers:
        raise ValueError("Empty target attention profile")
    if mode is not None:
        logger.warning(
            "target_aware_attn=%s is deprecated; set draft_attn explicitly", mode
        )
    if mode == "target":
        return _select_target(
            profile, draft_model=draft_model, mla_rank_overrides=mla_rank_overrides
        )
    labels = Counter(layer.base_type for layer in profile.layers)
    skipped = []
    if mode is None:
        spec = _resolve(_GQA, profile, list(range(len(profile.layers))))
    elif mode == "mla":
        if draft_model not in _MLA.draft_models:
            raise ValueError(f"mla is unavailable for {draft_model}")
        indices = [
            i for i, layer in enumerate(profile.layers) if layer.base_type == "mla"
        ]
        if indices:
            try:
                spec = _resolve(
                    _MLA, profile, indices, mla_rank_overrides=mla_rank_overrides
                )
            except ValueError as exc:
                logger.warning(
                    "Cannot reuse legacy target MLA dimensions: %s. Using default MLA",
                    exc,
                )
                spec = DraftAttentionSpec("mla", dict(MLA_PRESETS["default"]))
        else:
            spec = DraftAttentionSpec("mla", {**_MLA.defaults, "rope_interleave": True})
    logger.info(
        "Draft model=%s mode=%s target layers=%s selected=%s skipped=%s",
        draft_model,
        mode,
        dict(labels),
        spec.name,
        skipped,
    )
    return spec
