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

import torch
from torch import nn

from verl_speco.checkpoint_tensor import _load_checkpoint_tensor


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

    def restrict_vocab(self, t2d: torch.Tensor) -> None:
        """Keep the same ascending vocabulary rows as logits[..., t2d]."""
        t2d = t2d.to(device="cpu", dtype=torch.bool)
        if t2d.ndim != 1 or t2d.numel() != self.fc.out_features:
            raise ValueError("t2d must match the full target vocabulary")
        target_token_ids = t2d.nonzero(as_tuple=True)[0]
        if target_token_ids.numel() == 0:
            raise ValueError("t2d must select at least one vocabulary row")
        with torch.no_grad():
            selected_weight = self.fc.weight.index_select(
                0, target_token_ids.to(device=self.fc.weight.device)
            ).contiguous()
        self.fc.weight = nn.Parameter(selected_weight, requires_grad=False)
        self.fc.out_features = int(target_token_ids.numel())

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        lm_head_key: str = "lm_head.weight",
        tied_embedding_key: str = "model.embed_tokens.weight",
    ) -> "TargetHead":
        # DeepSeek-V4 packs the target head/embedding as top-level
        # ``head.weight``/``embed.weight`` rather than the Llama-style keys, so
        # try those too before failing.
        last_error: Exception | None = None
        for key in (lm_head_key, tied_embedding_key, "head.weight", "embed.weight"):
            try:
                return cls(_load_checkpoint_tensor(model_path, key))
            except (KeyError, FileNotFoundError) as exc:
                last_error = exc
        assert last_error is not None
        raise last_error
