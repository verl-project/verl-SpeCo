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

from .base import DraftAttentionKind, DraftAttentionSpec
from .gqa import GQAAttentionKind
from .mla import MLAAttentionKind
from .profile import TargetAttentionProfile

logger = logging.getLogger(__name__)

_GQA = GQAAttentionKind()
_MLA = MLAAttentionKind()
ATTENTION_KINDS: tuple[DraftAttentionKind, ...] = (_GQA, _MLA)


class _ConflictingLayers(ValueError):
    """A single draft type cannot represent distinct layer parameters."""


def _resolve(
    resolver: DraftAttentionKind, profile: TargetAttentionProfile, indices: list[int]
) -> DraftAttentionSpec:
    first = indices[0]
    params = resolver.resolve_layer(profile, first)
    for index in indices[1:]:
        other = resolver.resolve_layer(profile, index)
        if other != params:
            fields = sorted(
                k for k in params.keys() | other.keys() if other.get(k) != params.get(k)
            )
            raise _ConflictingLayers(
                f"Inconsistent {resolver.name} parameters at layers {first} and {index}: {fields}"
            )
    return DraftAttentionSpec(resolver.name, params)


def select_draft_attention(
    profile: TargetAttentionProfile, *, draft_model: str, mode: str | None = None
) -> DraftAttentionSpec:
    """Resolve the from-scratch training option, never a checkpoint's draft_attn."""
    if mode not in (None, "target", "mla"):
        raise ValueError(
            f"Invalid target_aware_attn={mode!r}. Expected null, 'target' or 'mla'"
        )
    if draft_model not in _GQA.draft_models:
        raise ValueError(f"Unsupported draft model: {draft_model!r}")
    if not profile.layers:
        raise ValueError("Empty target attention profile")
    labels = Counter(layer.base_type for layer in profile.layers)
    skipped = []
    if mode is None or (mode == "target" and set(labels) == {"unknown"}):
        if mode == "target":
            logger.warning(
                "All target attention layers are unknown. Falling back to gqa"
            )
        spec = _resolve(_GQA, profile, list(range(len(profile.layers))))
    elif mode == "mla":
        if draft_model not in _MLA.draft_models:
            raise ValueError(f"mla is unavailable for {draft_model}")
        indices = [
            i for i, layer in enumerate(profile.layers) if layer.base_type == "mla"
        ]
        if indices:
            spec = _resolve(_MLA, profile, indices)
        else:
            spec = DraftAttentionSpec("mla", {**_MLA.defaults, "rope_interleave": True})
    else:
        candidates = []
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
            try:
                candidates.append(_resolve(resolver, profile, indices))
            except _ConflictingLayers:
                raise
            except ValueError as exc:
                skipped.append(f"{resolver.name}: {exc}")
        skipped.extend(
            f"{label}: no matching type" for label in labels if label not in handled
        )
        if not candidates:
            hint = " Leave target_aware_attn unset for gqa."
            if "dsv4" in labels:
                hint += " Alternatively use DSV4-DSpark."
            raise ValueError(
                f"No draft attention for {draft_model}: {', '.join(skipped)}.{hint}"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"Ambiguous draft attention {[c.name for c in candidates]}. Select manually"
            )
        spec = candidates[0]
    logger.info(
        "Draft model=%s mode=%s target layers=%s selected=%s skipped=%s",
        draft_model,
        mode,
        dict(labels),
        spec.name,
        skipped,
    )
    return spec
