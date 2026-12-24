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
from .base import DraftAttentionKind, DraftAttentionSpec
from .profile import LayerAttention, TargetAttentionProfile, inspect_target_attention
from .selection import ATTENTION_KINDS, select_draft_attention

__all__ = [
    "DraftAttentionKind",
    "DraftAttentionSpec",
    "LayerAttention",
    "TargetAttentionProfile",
    "detect_draft_attention",
    "draft_attention_fields",
    "get_draft_attention",
    "inspect_target_attention",
    "select_draft_attention",
]

_KINDS = {kind.name: kind for kind in ATTENTION_KINDS}


def draft_attention_fields(draft_model: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            field
            for kind in ATTENTION_KINDS
            if draft_model in kind.draft_models
            for field in kind.config_fields
        )
    )


def detect_draft_attention(fields: dict) -> str:
    if any(
        key.startswith("mamba_") and value is not None for key, value in fields.items()
    ):
        raise ValueError(
            "Mamba Block draft attention has been removed; use a GQA or MLA checkpoint"
        )
    matches = [name for name, kind in _KINDS.items() if kind.detect(fields)]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous checkpoint draft_attn: {matches}")
    return matches[0] if matches else "gqa"


def get_draft_attention(name: str) -> DraftAttentionKind:
    if not isinstance(name, str) or name not in _KINDS:
        raise ValueError(
            f"Unknown draft_attn={name!r}. Supported types: {', '.join(_KINDS)}"
        )
    return _KINDS[name]
