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
"""Canonical input embedding parameter keys shared across models and trainers."""

from __future__ import annotations

CANONICAL_EMBEDDING_PARAM_NAMES: tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "model.text_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)


def is_embedding_param_name(name: str) -> bool:
    """Return whether ``name`` refers to an input ``embed_tokens.weight`` tensor."""
    return name == "embed_tokens.weight" or name.endswith(".embed_tokens.weight")


def should_preserve_checkpoint_embedding(
    spec_model_path: str | None,
    *,
    loaded_from_checkpoint: bool,
    trains_draft_embeddings: bool = False,
    used_released_weights: bool = False,
) -> bool:
    """Return whether a checkpoint's loaded ``embed_tokens`` should be kept.

    External initial checkpoints without SpeCo trainer metadata still seed frozen
    draft embeddings from ``target_model_path``.  SpeCo-managed checkpoints
    (which persist synced embeddings alongside ``metadata.json``), released
    weights with embedded tables, and backends that fine-tune draft embeddings
    (P-EAGLE) must keep the loaded checkpoint tensor instead of overwriting it
    back to the step-0 target checkpoint.
    """
    if not loaded_from_checkpoint:
        return False
    if trains_draft_embeddings or used_released_weights:
        return True
    if not spec_model_path:
        return False
    from verl_speco.trainer.checkpoint import get_drafter_checkpoint_metadata

    return bool(get_drafter_checkpoint_metadata(spec_model_path))
