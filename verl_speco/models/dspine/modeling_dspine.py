# Copyright 2026 The verl-SpeCo contributors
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
"""Differentiable DSpine independent writes and exact-sender refinement."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..dflash.modeling_dflash import DFlashDraftModel
from .configuration_dspine import DSpineConfig


@dataclass
class DSpineOutput:
    hidden_states: Tensor
    pre_injection: Tensor
    layer_features: Tensor
    refined_hidden: Tensor | None = None


class DSpineCodeBridge(nn.Module):
    """Trainable bridge in the layout consumed by Tencent's DSPINE worker."""

    def __init__(self, config: DSpineConfig):
        super().__init__()
        spec = config.dflash_config
        bridge = spec["selected_prefix_code_bridge"]
        code_size, rank = bridge["code_size"], bridge["rank"]
        width, depth = config.hidden_size, config.num_hidden_layers
        self.eps = bridge["eps"]
        self.code_scale = math.sqrt(code_size)
        self.active_layers = frozenset(
            i - 1 for i in spec["selected_prefix_feature_layers"]
        )

        self.prev = nn.Linear(code_size, rank, bias=False)
        self.gate = nn.Linear(code_size, rank)
        self.predecessor_gate = nn.Linear(code_size, rank, bias=False)
        self.read_weight = nn.Parameter(torch.empty(code_size, width))
        self.early_read_weights = nn.Parameter(torch.empty(depth - 1, code_size, width))
        self.feature_write_weights = nn.Parameter(torch.empty(depth, width, rank))
        nn.init.normal_(self.read_weight, std=width**-0.5)
        nn.init.normal_(self.early_read_weights, std=width**-0.5)
        nn.init.zeros_(self.feature_write_weights)
        # These belong to the fixed transfer space or disabled terminal branch.
        # Preserve all four on export, including the serving format markers.
        self.register_buffer("codebook", torch.zeros(config.vocab_size, code_size))
        self.out = nn.Module()
        self.out.register_buffer("weight", torch.zeros(code_size, rank))
        self.register_buffer("independent_write_version", torch.tensor(1))
        self.register_buffer("terminal_disabled_version", torch.tensor(1))

    def token_codes(self, ids: Tensor) -> Tensor:
        return F.embedding(ids, self.codebook) * self.code_scale

    def feature(self, hidden: Tensor, layer: int) -> Tensor:
        # Keep the normalization order and epsilon placement of the DSPINE
        # prepare_read and normalize_codes kernels, including the BF16 GEMM.
        rms = self._rms(hidden)
        normalized = (hidden.float() / (rms + self.eps)).to(hidden.dtype)
        weight = (
            self.read_weight
            if layer == len(self.early_read_weights)
            else self.early_read_weights[layer]
        )
        projected = F.linear(normalized, weight).float()
        norm = torch.linalg.vector_norm(projected, dim=-1, keepdim=True)
        return (self.code_scale * projected / (norm + self.eps)).to(hidden.dtype)

    @staticmethod
    def _rms(hidden: Tensor) -> Tensor:
        return torch.linalg.vector_norm(
            hidden.float(), dim=-1, keepdim=True
        ) / math.sqrt(hidden.shape[-1])

    def write(
        self, hidden: Tensor, receiver: Tensor, sender: Tensor, layer: int
    ) -> Tensor:
        sender = sender.to(receiver.dtype)
        query = F.linear(receiver, self.gate.weight)
        key = self.predecessor_gate(sender)
        gate = torch.sigmoid(query.float() + key.float() + self.gate.bias.float())
        message = (gate * self.prev(sender).float()).to(receiver.dtype)
        delta = F.linear(message, self.feature_write_weights[layer])
        return (hidden.float() + self._rms(hidden) * delta.float()).to(hidden.dtype)

    def inject(
        self, hidden: Tensor, token_ids: Tensor, layer: int, replace: Tensor | None
    ) -> Tensor:
        # hidden is [B, blocks, slots, H]. The first slot is an observed anchor
        # and each write can see only the previous slot in its own block.
        if layer not in self.active_layers:
            return hidden
        codes = self.feature(hidden, layer)
        anchor = self.token_codes(token_ids[..., :1]).to(codes.dtype)
        sender = torch.cat((anchor, codes[..., 1:-1, :]), dim=-2)
        if replace is not None:
            exact = self.token_codes(token_ids[..., :-1]).to(sender.dtype)
            sender = torch.where(replace[..., None, None], exact, sender)
        updated = self.write(hidden[..., 1:, :], codes[..., 1:, :], sender, layer)
        return torch.cat((hidden[..., :1, :], updated), dim=-2)


class DSpineDraftModel(DFlashDraftModel):
    config_class: type[DSpineConfig] = DSpineConfig

    def __init__(self, config: DSpineConfig):
        super().__init__(config)
        self.selected_prefix_bridge = DSpineCodeBridge(config)
        self.register_buffer("draft_block_causal_version", torch.tensor(1))
        self.register_buffer("last_write_refine_version", torch.tensor(1))

    def token_codes(self, ids: Tensor) -> Tensor:
        return self.selected_prefix_bridge.token_codes(ids)

    def refine(self, pre_injection: Tensor, predecessor_ids: Tensor) -> Tensor:
        """Recompute a successor's last write using its exact predecessor."""
        if predecessor_ids.shape != pre_injection.shape[:-1]:
            raise ValueError(
                "Exact predecessor IDs must align with pre-injection states"
            )
        bridge = self.selected_prefix_bridge
        layer = self.num_layers - 1
        updated = bridge.write(
            pre_injection,
            bridge.feature(pre_injection, layer),
            self.token_codes(predecessor_ids),
            layer,
        )
        return self.norm(updated)

    def forward(
        self,
        draft_input_ids: Tensor | None,
        context_feature: Tensor,
        draft_position_ids: Tensor,
        context_position_ids: Tensor,
        block_mask=None,
        dense_attention_mask=None,
        noise_embedding: Tensor | None = None,
        *,
        context_valid: Tensor | None = None,
        block_token_ids: Tensor | None = None,
        replace_masks: dict[int, Tensor] | None = None,
        return_dspine_output: bool = False,
        refine_predecessor_ids: Tensor | None = None,
    ) -> DSpineOutput | Tensor:
        """Run block-causal draft layers; supplied masks also isolate packed documents.

        For unpacked inputs without an explicit attention mask, pass
        context_valid [batch, context length] to exclude padded context keys.
        Omitting it treats all context rows as valid. Explicit masks must
        already include the checkpoint's sliding window, if enabled.

        replace_masks maps one-based layer numbers to boolean [batch, blocks].
        Exact IDs can be supplied during training. Without replacement, only
        each block's anchor ID enters the learned bridge.
        """
        batch, slots = draft_position_ids.shape
        size = self.config.block_size
        if slots == 0 or slots % size:
            raise ValueError("DSpine requires whole draft blocks")
        shape = (batch, slots // size, size)
        tokens = draft_input_ids if block_token_ids is None else block_token_ids
        if (
            tokens is None
            or tokens.shape not in (shape, (batch, slots))
            or tokens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "DSpine needs integer token IDs aligned to the draft blocks"
            )
        if replace_masks and block_token_ids is None:
            raise ValueError(
                "Teacher replacement requires ground-truth block_token_ids"
            )
        replace_masks = replace_masks or {}
        if any(
            not 1 <= i <= self.num_layers
            or m.shape != shape[:2]
            or m.dtype != torch.bool
            for i, m in replace_masks.items()
        ):
            raise ValueError(
                "Each replacement mask must be boolean [batch, blocks] for a one-based layer"
            )
        tokens = tokens.reshape(shape)
        hidden = (
            self.embed_tokens(draft_input_ids)
            if noise_embedding is None
            else noise_embedding
        )
        hidden = hidden.to(context_feature.dtype)
        if block_mask is None and dense_attention_mask is None:
            # Standalone unpacked input. The training backend supplies its
            # packed/context-aware causal mask for the real training path.
            row = torch.arange(slots, device=hidden.device)
            anchors = draft_position_ids[:, ::size].repeat_interleave(size, dim=1)
            context = context_position_ids[:, None, :] < anchors[..., None]
            if context_valid is not None:
                if context_valid.shape != context_position_ids.shape:
                    raise ValueError(
                        "context_valid must align with context_position_ids"
                    )
                context = context & context_valid[:, None, :].bool()
            same_block = row[:, None] // size == row[None, :] // size
            draft = same_block & (row[:, None] >= row[None, :])
            draft = draft.expand(batch, -1, -1)
            if self.config.sliding_window is not None:
                left = draft_position_ids[..., None] - self.config.sliding_window
                context = context & (context_position_ids[:, None, :] > left)
                draft = draft & (draft_position_ids[:, None, :] > left)
            dense_attention_mask = torch.cat((context, draft), dim=-1)[:, None]
        features = []
        for i, layer in enumerate(self.layers):
            pre_injection = layer(
                hidden,
                context_feature,
                draft_position_ids,
                context_position_ids,
                block_mask[i] if isinstance(block_mask, (tuple, list)) else block_mask,
                dense_attention_mask[i]
                if isinstance(dense_attention_mask, (tuple, list))
                else dense_attention_mask,
            )
            blocks = pre_injection.reshape(*shape, self.hidden_size)
            written = self.selected_prefix_bridge.inject(
                blocks, tokens, i, replace_masks.get(i + 1)
            )
            hidden = written.reshape_as(pre_injection)
            if return_dspine_output:
                features.append(self.selected_prefix_bridge.feature(hidden, i))
        hidden = self.norm(hidden)
        if not return_dspine_output:
            return hidden
        refined = None
        if refine_predecessor_ids is not None:
            refined = self.refine(pre_injection, refine_predecessor_ids)
        return DSpineOutput(hidden, pre_injection, torch.stack(features), refined)
