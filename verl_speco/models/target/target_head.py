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
"""Minimal target lm-head loader for SPECO drafter training."""

from pathlib import Path
from typing import Any

import torch
from torch import nn

from verl_speco.checkpoint_tensor import (
    _load_checkpoint_tensor,
    resolve_checkpoint_path,
)
from verl_speco.producer.target_config import (
    find_broken_local_target_config,
    target_tie_word_embeddings,
)


class TargetHead(nn.Module):
    """Frozen linear target head loaded from a Hugging Face checkpoint."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        if weight.dim() != 2:
            raise ValueError(
                f"TargetHead weight must be rank-2, got shape={tuple(weight.shape)}"
            )
        vocab_size, hidden_size = weight.shape
        self.fc = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(weight.detach())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc(hidden_states)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        lm_head_key: str = "lm_head.weight",
        tied_embedding_key: str = "model.embed_tokens.weight",
        *,
        target_config: Any = None,
    ) -> "TargetHead":
        # Resolve the checkpoint snapshot once before inspecting tying metadata
        # so cold-cache Hub IDs never evaluate tie_word_embeddings=None before
        # download and fall back to embeddings on explicitly untied targets.
        resolved_model_path = str(resolve_checkpoint_path(model_path))
        if (Path(resolved_model_path) / "config.json").is_file():
            broken_reason = find_broken_local_target_config(resolved_model_path)
            if broken_reason is not None:
                raise ValueError(broken_reason)

        # Prefer the validated snapshot config before any in-memory fallback.
        tied_embeddings = target_tie_word_embeddings(
            resolved_model_path, allow_hf_cache=False
        )
        if tied_embeddings is None and target_config is not None:
            tied_embeddings = target_tie_word_embeddings(target_config)

        # DeepSeek-V4 packs the target head/embedding as top-level
        # ``head.weight``/``embed.weight`` rather than the Llama-style keys, so
        # try those too before failing. When the target explicitly declares
        # ``tie_word_embeddings=False``, refuse to fall back to embeddings so a
        # missing LM head fails closed instead of silently loading wrong weights.
        if tied_embeddings is False:
            keys: tuple[str, ...] = (lm_head_key, "head.weight")
        else:
            keys = (lm_head_key, tied_embedding_key, "head.weight", "embed.weight")

        last_error: Exception | None = None
        for key in keys:
            try:
                return cls(_load_checkpoint_tensor(resolved_model_path, key))
            except KeyError as exc:
                last_error = exc
        assert last_error is not None
        if tied_embeddings is False:
            raise KeyError(
                f"Target {model_path!r} declares tie_word_embeddings=False; "
                f"missing {lm_head_key!r} and refusing embedding fallback"
            ) from last_error
        raise last_error
