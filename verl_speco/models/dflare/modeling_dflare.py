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
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from transformers import PretrainedConfig

from verl_speco.models.dflash.configuration_dflash import DFlashConfig
from verl_speco.models.dflash.flex_attention import compile_friendly_flex_attention
from verl_speco.models.dflash.modeling_dflash import (
    DFlashAttention,
    DFlashDecoderLayer,
    DFlashDraftModel,
    DFlashRMSNorm,
    repeat_kv,
    rotate_half,
)

from .configuration_dflare import DFlareConfig


class DFlareAttention(DFlashAttention):
    """Dual-source attention with heterogeneous target-context vs. draft KV projections.

    Target context features are projected via ``k_proj_target`` / ``v_proj_target``
    while anchor + mask draft states use ``k_proj`` / ``v_proj``. Both sources
    share ``k_norm`` and RoPE before attention, following the DFlare formulation.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__(config)
        self.use_heterogeneous_kv = bool(getattr(config, "use_heterogeneous_kv", True))
        if self.use_heterogeneous_kv:
            kv_dim = self.num_kv_heads * self.head_dim
            self.k_proj_target = nn.Linear(self.hidden_size, kv_dim, bias=False)
            self.v_proj_target = nn.Linear(self.hidden_size, kv_dim, bias=False)
        else:
            self.k_proj_target = None
            self.v_proj_target = None

    def _compute_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if block_mask is not None:
            if dense_attention_mask is not None:
                raise ValueError(
                    "DFlare attention received both block_mask and dense_attention_mask"
                )
            return compile_friendly_flex_attention(
                q,
                k.contiguous(),
                v.contiguous(),
                block_mask=block_mask,
                enable_gqa=True,
            )
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=dense_attention_mask,
            is_causal=False,
            dropout_p=0.0,
        )

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, draft_len, _ = draft_hidden.shape
        ctx_len = context_hidden.shape[1]

        q = self.q_proj(draft_hidden).view(
            bsz, draft_len, self.num_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)

        if self.use_heterogeneous_kv:
            k_ctx = self.k_proj_target(context_hidden)
            v_ctx = self.v_proj_target(context_hidden)
        else:
            k_ctx = self.k_proj(context_hidden)
            v_ctx = self.v_proj(context_hidden)
        k_draft = self.k_proj(draft_hidden)
        v_draft = self.v_proj(draft_hidden)
        k = torch.cat([k_ctx, k_draft], dim=1)
        v = torch.cat([v_ctx, v_draft], dim=1)

        total_len = ctx_len + draft_len
        k = k.view(bsz, total_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.view(bsz, total_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
        cos, sin = self.rotary_emb(q, seq_len=total_len)
        cos = cos.to(q.device).squeeze(1).squeeze(0)
        sin = sin.to(q.device).squeeze(1).squeeze(0)

        cos_q = cos[draft_position_ids].unsqueeze(1)
        sin_q = sin[draft_position_ids].unsqueeze(1)
        q = (q * cos_q) + (rotate_half(q) * sin_q)

        cos_k = cos[full_position_ids].unsqueeze(1)
        sin_k = sin[full_position_ids].unsqueeze(1)
        k = (k * cos_k) + (rotate_half(k) * sin_k)

        attn_output = self._compute_attention(
            q,
            k,
            v,
            block_mask=block_mask,
            dense_attention_mask=dense_attention_mask,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(
            bsz, draft_len, self.num_heads * self.head_dim
        )
        return self.o_proj(attn_output)


class DFlareDecoderLayer(DFlashDecoderLayer):
    """DFlare decoder layer using heterogeneous KV attention."""

    def _build_attention(self, config: PretrainedConfig) -> nn.Module:
        return DFlareAttention(config)


class DFlareDraftModel(DFlashDraftModel):
    """DFlare block-diffusion draft model with adaptive per-layer target fusion.

    Instead of concatenating target hidden states through a shared ``fc`` linear
    layer, DFlare learns a lightweight ``[num_layers, num_context_layers]``
    matrix ``layer_fusion_weights`` so each draft layer constructs its own
    softmax-weighted target context passed through ``hidden_norm``.
    """

    config_class: type[DFlashConfig] = DFlareConfig
    _no_split_modules = ["DFlareDecoderLayer"]

    def __init__(self, config: PretrainedConfig):
        if int(getattr(config, "target_hidden_size", config.hidden_size)) != int(
            config.hidden_size
        ):
            raise ValueError(
                "DFlare requires target_hidden_size == hidden_size (no FC projection): "
                f"target_hidden_size={getattr(config, 'target_hidden_size', None)} "
                f"!= hidden_size={config.hidden_size}"
            )
        self.fusion_init_mode = str(
            getattr(config, "fusion_init_mode", "distance_prior")
        ).lower()
        self.fusion_init_alpha = float(getattr(config, "fusion_init_alpha", 2.0))
        self.use_fusion_softmax = bool(getattr(config, "use_fusion_softmax", True))
        self.activation_checkpointing = bool(
            getattr(config, "activation_checkpointing", False)
        )
        super().__init__(config)

    def _init_fusion_weights(self) -> torch.Tensor:
        if self.num_context_layers is None:
            raise ValueError("DFlareDraftModel requires num_context_layers to be set")
        num_layers = int(self.num_layers)
        num_context_layers = int(self.num_context_layers)
        weights = torch.zeros(num_layers, num_context_layers, dtype=torch.float32)
        if self.fusion_init_mode == "distance_prior" and num_layers > 1:
            for d in range(num_layers):
                center = round(d * (num_context_layers - 1) / (num_layers - 1))
                for t in range(num_context_layers):
                    weights[d, t] = -self.fusion_init_alpha * abs(t - center)
        return weights

    def _build_context_projector(self, config: PretrainedConfig) -> None:
        self.layer_fusion_weights = nn.Parameter(self._init_fusion_weights())
        self.hidden_norm = DFlashRMSNorm(self.hidden_size, eps=config.rms_norm_eps)

    def _build_layers(self, config: PretrainedConfig) -> nn.ModuleList:
        return nn.ModuleList(
            [DFlareDecoderLayer(config) for _ in range(self.num_layers)]
        )

    def get_fusion_probabilities(self) -> torch.Tensor:
        raw = self.layer_fusion_weights.float()
        if self.use_fusion_softmax:
            return F.softmax(raw, dim=-1)
        return raw

    def extract_context_feature(
        self, all_hidden_states: list[torch.Tensor]
    ) -> torch.Tensor:
        if len(all_hidden_states) != self.num_context_layers:
            raise ValueError(
                f"DFlare expected {self.num_context_layers} hidden-state tensors, "
                f"got {len(all_hidden_states)}"
            )
        target_dtype = self.hidden_norm.weight.dtype
        return torch.stack(all_hidden_states, dim=2).to(target_dtype)

    def _normalize_context_tensor(self, context_feature: torch.Tensor) -> torch.Tensor:
        if context_feature.ndim == 4:
            if context_feature.shape[2] != self.num_context_layers:
                raise ValueError(
                    f"DFlare expected {self.num_context_layers} context layers at dim 2, "
                    f"got shape {tuple(context_feature.shape)}"
                )
            return context_feature
        if context_feature.ndim == 3:
            expected_dim = self.num_context_layers * self.hidden_size
            if context_feature.shape[-1] != expected_dim:
                raise ValueError(
                    f"DFlare expected concatenated context dim {expected_dim}, "
                    f"got shape {tuple(context_feature.shape)}"
                )
            bsz, seq_len, _ = context_feature.shape
            return context_feature.view(
                bsz, seq_len, self.num_context_layers, self.hidden_size
            )
        raise ValueError(
            "DFlare context_feature must be 3D [B, S, T*H] or 4D [B, S, T, H], "
            f"got shape {tuple(context_feature.shape)}"
        )

    def _fuse_layer_context(
        self, context_feature: torch.Tensor, layer_weights: torch.Tensor
    ) -> torch.Tensor:
        # Explicit broadcast-sum instead of torch.einsum for universal backend
        # compatibility and zero extra transpose copies.
        weights = layer_weights.to(
            device=context_feature.device, dtype=context_feature.dtype
        ).view(1, 1, -1, 1)
        fused = (context_feature * weights).sum(dim=2)
        return self.hidden_norm(fused)

    def forward(
        self,
        draft_input_ids: Optional[torch.Tensor],
        context_feature: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        context_4d = self._normalize_context_tensor(context_feature)
        if noise_embedding is not None:
            draft_hidden = noise_embedding.to(context_4d.dtype)
        else:
            draft_hidden = self.embed_tokens(draft_input_ids).to(context_4d.dtype)

        fusion_probs = self.get_fusion_probabilities()
        block_masks = block_mask if isinstance(block_mask, list) else None
        dense_masks = (
            dense_attention_mask if isinstance(dense_attention_mask, list) else None
        )
        use_ckpt = (
            self.activation_checkpointing and self.training and torch.is_grad_enabled()
        )
        for index, layer in enumerate(self.layers):
            layer_block_mask = (
                block_masks[index] if block_masks is not None else block_mask
            )
            layer_dense_mask = (
                dense_masks[index] if dense_masks is not None else dense_attention_mask
            )
            layer_probs = fusion_probs[index]
            if use_ckpt:

                def _run_layer(
                    h: torch.Tensor,
                    ctx: torch.Tensor,
                    probs: torch.Tensor,
                    _layer=layer,
                    _bm=layer_block_mask,
                    _dm=layer_dense_mask,
                ) -> torch.Tensor:
                    layer_ctx = self._fuse_layer_context(ctx, probs)
                    return _layer(
                        draft_hidden=h,
                        context_hidden=layer_ctx,
                        draft_position_ids=draft_position_ids,
                        context_position_ids=context_position_ids,
                        block_mask=_bm,
                        dense_attention_mask=_dm,
                    )

                draft_hidden = activation_checkpoint(
                    _run_layer,
                    draft_hidden,
                    context_4d,
                    layer_probs,
                    use_reentrant=False,
                )
            else:
                layer_ctx = self._fuse_layer_context(context_4d, layer_probs)
                draft_hidden = layer(
                    draft_hidden=draft_hidden,
                    context_hidden=layer_ctx,
                    draft_position_ids=draft_position_ids,
                    context_position_ids=context_position_ids,
                    block_mask=layer_block_mask,
                    dense_attention_mask=layer_dense_mask,
                )
        return self.norm(draft_hidden)


__all__ = [
    "DFlareAttention",
    "DFlareConfig",
    "DFlareDecoderLayer",
    "DFlareDraftModel",
]
