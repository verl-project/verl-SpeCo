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
import json
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import PretrainedConfig, PreTrainedModel

from ..eagle.base import resolve_embedding_key
from .configuration_dflash import DFlashConfig, resolve_rope_theta
from .flex_attention import compile_friendly_flex_attention


class DFlashRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class DFlashRotaryEmbedding(nn.Module):
    def __init__(
        self, dim: int, max_position_embeddings: int = 32768, base: float = 10000.0
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2).float() / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(
            max_position_embeddings + 20, self.inv_freq.device, torch.float32
        )

    def _set_cos_sin_cache(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False
        )

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def build_target_layer_ids(num_target_layers: int, num_hidden_layers: int) -> list[int]:
    """Select uniformly spaced target layers following the TorchSpec DFlash convention.

    The TorchSpec window (``1 .. num_hidden_layers - 3``) only exists for deep
    targets. A shallow (mostly tiny-test) target would otherwise produce a
    negative or repeated id there, so keep the historical spacing when it is a
    valid decoder-indexed plan and spread over every layer only when it is not.
    """
    if num_target_layers < 1:
        raise ValueError("num_target_layers must be >= 1")
    if num_hidden_layers < 1:
        raise ValueError("num_hidden_layers must be >= 1")
    if num_target_layers == 1:
        return [num_hidden_layers // 2]
    start = 1
    end = num_hidden_layers - 3
    span = end - start
    layer_ids = [
        int(round(start + (i * span) / (num_target_layers - 1)))
        for i in range(num_target_layers)
    ]
    if all(0 <= layer_id < num_hidden_layers for layer_id in layer_ids) and len(
        set(layer_ids)
    ) == len(layer_ids):
        return layer_ids
    span = num_hidden_layers - 1
    return [
        int(round((i * span) / (num_target_layers - 1)))
        for i in range(num_target_layers)
    ]


def validate_target_layer_ids(
    target_layer_ids: list[int],
    target_num_hidden_layers: int,
) -> list[int]:
    """Validate decoder-indexed target layers before they build the FC input.

    Duplicate IDs silently concatenate the same hidden state twice, while an
    out-of-range decoder ID reads the wrong layer or fails much later. The final
    transformer layer is decoder ID ``num_hidden_layers - 1``; vLLM's output ID
    for that layer is ``num_hidden_layers`` and must be shifted before it
    reaches this function.
    """

    if not target_layer_ids:
        raise ValueError("target_layer_ids must not be empty")
    if any(layer_id < 0 for layer_id in target_layer_ids):
        raise ValueError("target_layer_ids must contain non-negative decoder IDs")
    if len(set(target_layer_ids)) != len(target_layer_ids):
        raise ValueError(
            "target_layer_ids must not contain duplicate decoder IDs, got "
            f"{target_layer_ids}"
        )
    if target_num_hidden_layers < 1:
        raise ValueError("target_num_hidden_layers must be positive")
    if max(target_layer_ids) >= target_num_hidden_layers:
        raise ValueError(
            "target_layer_ids must be decoder IDs in "
            f"[0, {target_num_hidden_layers - 1}] for a "
            f"{target_num_hidden_layers}-layer target model, got {target_layer_ids}"
        )
    return target_layer_ids


class DFlashAttention(nn.Module):
    """Dual-source KV attention.

    Query comes from draft hidden states. Key/value are concatenated from
    target-context features and draft hidden states, so a draft block can see
    target context before its anchor and its own block tokens under the training
    mask generated by the backend.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )
        self.q_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = DFlashRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=getattr(config, "max_position_embeddings", 32768),
            base=resolve_rope_theta(config),
        )

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
        cp_layout=None,
    ) -> torch.Tensor:
        if cp_layout is not None:
            if cp_layout["method"] == "split_kv":
                return self._forward_split_kv(draft_hidden, context_hidden, cp_layout)
            return self._forward_ulysses(
                draft_hidden,
                context_hidden,
                cp_layout,
                block_mask,
                dense_attention_mask,
            )
        bsz, draft_len, _ = draft_hidden.shape
        ctx_len = context_hidden.shape[1]

        q = self.q_proj(draft_hidden).view(
            bsz, draft_len, self.num_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)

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

        if block_mask is not None:
            if dense_attention_mask is not None:
                raise ValueError(
                    "DFlash attention received both block_mask and dense_attention_mask"
                )
            attn_output = compile_friendly_flex_attention(
                q,
                k.contiguous(),
                v.contiguous(),
                block_mask=block_mask,
                enable_gqa=True,
            )
        else:
            k = repeat_kv(k, self.num_kv_groups)
            v = repeat_kv(v, self.num_kv_groups)
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=dense_attention_mask,
                is_causal=False,
                dropout_p=0.0,
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(
            bsz, draft_len, self.num_heads * self.head_dim
        )
        return self.o_proj(attn_output)

    def _forward_split_kv(self, draft_hidden, context_hidden, layout):
        import torch.distributed as dist
        import torch.distributed.nn.functional as dist_nn

        from .split_kv import split_kv_attention

        group = layout["group"]
        bsz, local_q, _ = draft_hidden.shape
        local_c = context_hidden.shape[1]
        q = self.q_norm(
            self.q_proj(draft_hidden).view(bsz, local_q, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        kc = self.k_proj(context_hidden).view(
            bsz, local_c, self.num_kv_heads, self.head_dim
        )
        kd = self.k_proj(draft_hidden).view(
            bsz, local_q, self.num_kv_heads, self.head_dim
        )
        vc = self.v_proj(context_hidden).view(
            bsz, local_c, self.num_kv_heads, self.head_dim
        )
        vd = self.v_proj(draft_hidden).view(
            bsz, local_q, self.num_kv_heads, self.head_dim
        )
        k = self.k_norm(torch.cat((kc, kd), dim=1)).transpose(1, 2)
        v = torch.cat((vc, vd), dim=1).transpose(1, 2)
        anchors = layout["global_anchor_positions"]
        block_size = layout["block_size"]
        positions = (
            anchors.unsqueeze(-1) + torch.arange(block_size, device=q.device)
        ).flatten(1)
        start = layout["block_start"] * block_size
        local_positions = positions[:, start : start + local_q]
        ctx_indices = layout["context_indices"]
        key_positions = torch.cat((ctx_indices.clamp_min(0), local_positions), dim=1)
        rope_len = max(int(positions.max().item()), int(key_positions.max().item())) + 1
        cos, sin = self.rotary_emb(q, seq_len=rope_len)
        cos, sin = cos.to(q.device)[0, 0], sin.to(q.device)[0, 0]
        q = q * cos[local_positions].unsqueeze(1) + rotate_half(q) * sin[
            local_positions
        ].unsqueeze(1)
        k = k * cos[key_positions].unsqueeze(1) + rotate_half(k) * sin[
            key_positions
        ].unsqueeze(1)
        q = torch.cat(dist_nn.all_gather(q, group=group), dim=2)
        k, v = repeat_kv(k, self.num_kv_groups), repeat_kv(v, self.num_kv_groups)
        q_blocks = torch.arange(positions.shape[1], device=q.device) // block_size
        query_anchor = anchors.index_select(1, q_blocks)
        keep = layout["global_anchor_keep_mask"].index_select(1, q_blocks)
        context_allowed = (ctx_indices.unsqueeze(1) >= 0) & (
            ctx_indices.unsqueeze(1) < query_anchor.unsqueeze(-1)
        )
        window = layout.get("window")
        if window is not None:
            context_allowed &= ctx_indices.unsqueeze(1) >= (
                query_anchor - window
            ).unsqueeze(-1)
        docs = layout["document_ids"]
        context_doc = docs.gather(1, ctx_indices.clamp(min=0, max=docs.shape[1] - 1))
        query_doc = docs.gather(1, query_anchor)
        context_allowed &= (context_doc.unsqueeze(1) == query_doc.unsqueeze(-1)) & (
            context_doc.unsqueeze(1) >= 0
        )
        local_blocks = (
            torch.arange(local_q, device=q.device) // block_size + layout["block_start"]
        )
        draft_allowed = q_blocks.view(1, -1, 1) == local_blocks.view(1, 1, -1)
        allowed = torch.cat(
            (context_allowed, draft_allowed.expand(bsz, -1, -1)), dim=-1
        )
        allowed = allowed & keep.unsqueeze(-1)
        # Dummy queries retain their own draft key on the owning rank.
        local_rows = torch.arange(local_q, device=q.device) + start
        safe = torch.arange(positions.shape[1], device=q.device).view(
            -1, 1
        ) == local_rows.view(1, -1)
        allowed[:, :, local_c:] |= (~keep).unsqueeze(-1) & safe.unsqueeze(0)
        output = split_kv_attention(q, k, v, allowed.unsqueeze(1), group)
        local_output = (
            output[:, :, start : start + local_q].transpose(1, 2).contiguous()
        )
        return self.o_proj(
            local_output.reshape(bsz, local_q, self.num_heads * self.head_dim)
        )

    def _forward_ulysses(
        self, draft_hidden, context_hidden, layout, block_mask, dense_attention_mask
    ):
        from .ulysses import exchange
        import torch.distributed as dist

        if layout["method"] != "ulysses":
            raise NotImplementedError(
                "Only Ulysses context parallel attention is implemented"
            )
        group = layout["group"]
        size = dist.get_world_size(group)
        if self.num_heads % size or self.num_heads % self.num_kv_heads:
            raise ValueError(
                "Ulysses requires query heads divisible by CP size and KV heads"
            )
        bsz, draft_len, _ = draft_hidden.shape
        ctx_len = context_hidden.shape[1]
        q = self.q_norm(
            self.q_proj(draft_hidden).view(
                bsz, draft_len, self.num_heads, self.head_dim
            )
        )
        kc = self.k_proj(context_hidden).view(
            bsz, ctx_len, self.num_kv_heads, self.head_dim
        )
        vc = self.v_proj(context_hidden).view(
            bsz, ctx_len, self.num_kv_heads, self.head_dim
        )
        kd = self.k_proj(draft_hidden).view(
            bsz, draft_len, self.num_kv_heads, self.head_dim
        )
        vd = self.v_proj(draft_hidden).view(
            bsz, draft_len, self.num_kv_heads, self.head_dim
        )
        if self.num_kv_heads % size:
            repeats = self.num_heads // self.num_kv_heads
            kc, vc, kd, vd = (
                x.repeat_interleave(repeats, dim=2) for x in (kc, vc, kd, vd)
            )
        q, kc, vc, kd, vd = (exchange(x, 2, 1, group) for x in (q, kc, vc, kd, vd))
        k = self.k_norm(torch.cat((kc, kd), dim=1)).transpose(1, 2)
        v = torch.cat((vc, vd), dim=1).transpose(1, 2)
        q = q.transpose(1, 2)
        anchors = layout["global_anchor_positions"]
        offsets = torch.arange(layout["block_size"], device=q.device)
        draft_pos = (anchors.unsqueeze(-1) + offsets).flatten(1)
        context_pos = (
            torch.arange(kc.shape[1], device=q.device).unsqueeze(0).expand(bsz, -1)
        )
        positions = torch.cat((context_pos, draft_pos), dim=1)
        rope_len = max(k.shape[2], int(positions.max().item()) + 1)
        cos, sin = self.rotary_emb(q, seq_len=rope_len)
        cos, sin = cos.to(q.device)[0, 0], sin.to(q.device)[0, 0]
        q = q * cos[draft_pos].unsqueeze(1) + rotate_half(q) * sin[draft_pos].unsqueeze(
            1
        )
        k = k * cos[positions].unsqueeze(1) + rotate_half(k) * sin[positions].unsqueeze(
            1
        )
        if block_mask is not None:
            output = compile_friendly_flex_attention(
                q,
                k.contiguous(),
                v.contiguous(),
                block_mask=block_mask,
                enable_gqa=True,
            )
        else:
            repeat = q.shape[1] // k.shape[1]
            output = F.scaled_dot_product_attention(
                q,
                repeat_kv(k, repeat),
                repeat_kv(v, repeat),
                attn_mask=dense_attention_mask,
                dropout_p=0.0,
            )
        output = exchange(output.transpose(1, 2).contiguous(), 1, 2, group)
        return self.o_proj(
            output.reshape(bsz, draft_len, self.num_heads * self.head_dim)
        )


class DFlashMLP(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlashDecoderLayer(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.self_attn = DFlashAttention(config)
        self.mlp = DFlashMLP(config)
        self.input_layernorm = DFlashRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = DFlashRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # Optional dynamic-convolution hooks, populated only by DFlash2. Every
        # other DFlash-family drafter leaves them None, so their forward is
        # unchanged.
        self.attention_conv = None
        self.mlp_conv = None

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
        cp_layout=None,
    ) -> torch.Tensor:
        residual = draft_hidden
        draft_hidden = self.input_layernorm(draft_hidden)
        attention_kernel = None
        if self.attention_conv is not None:
            draft_hidden, attention_kernel = self.attention_conv.prepare(draft_hidden)
        draft_hidden = self.self_attn(
            draft_hidden=draft_hidden,
            context_hidden=context_hidden,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
            dense_attention_mask=dense_attention_mask,
            **({"cp_layout": cp_layout} if cp_layout is not None else {}),
        )
        if attention_kernel is not None:
            draft_hidden = self.attention_conv.finish(draft_hidden, attention_kernel)
        draft_hidden = residual + draft_hidden

        residual = draft_hidden
        draft_hidden = self.post_attention_layernorm(draft_hidden)
        mlp_kernel = None
        if self.mlp_conv is not None:
            draft_hidden, mlp_kernel = self.mlp_conv.prepare(draft_hidden)
        draft_hidden = self.mlp(draft_hidden)
        if mlp_kernel is not None:
            draft_hidden = self.mlp_conv.finish(draft_hidden, mlp_kernel)
        return residual + draft_hidden


class DFlashDraftModel(PreTrainedModel):
    """DFlash draft model with target-context feature injection."""

    config_class = DFlashConfig
    _no_split_modules = ["DFlashDecoderLayer"]
    _tied_weights_keys: list[str] = []
    all_tied_weights_keys: list[str] = []

    def __init__(self, config: PretrainedConfig):
        super().__init__(config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        target_num_hidden = int(
            getattr(
                config,
                "target_num_hidden_layers",
                getattr(config, "num_target_layers", 36),
            )
        )
        self.num_target_layers = int(
            getattr(config, "num_target_layers", target_num_hidden)
        )
        self.target_hidden_size = getattr(
            config, "target_hidden_size", config.hidden_size
        )
        self.mask_token_id = getattr(config, "mask_token_id", config.vocab_size - 1)
        self.target_layer_ids = getattr(config, "target_layer_ids", None)
        self.num_context_layers = getattr(config, "num_context_layers", None)
        if self.target_layer_ids is not None:
            self.target_layer_ids = [
                int(layer_id) for layer_id in self.target_layer_ids
            ]
            if self.num_context_layers is None:
                self.num_context_layers = len(self.target_layer_ids)
        else:
            if self.num_context_layers is None:
                self.num_context_layers = (
                    self.num_target_layers
                    if self.num_target_layers != target_num_hidden
                    else 5
                )
            self.target_layer_ids = build_target_layer_ids(
                int(self.num_context_layers), target_num_hidden
            )
        self.num_context_layers = int(self.num_context_layers)
        if len(self.target_layer_ids) != self.num_context_layers:
            raise ValueError(
                f"DFlash expected {self.num_context_layers} target layer ids, got {len(self.target_layer_ids)}"
            )
        validate_target_layer_ids(self.target_layer_ids, target_num_hidden)
        self.fc = nn.Linear(
            self.num_context_layers * self.target_hidden_size,
            self.hidden_size,
            bias=False,
        )
        self.hidden_norm = DFlashRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DFlashDecoderLayer(config) for _ in range(self.num_layers)]
        )
        self.norm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def extract_context_feature(
        self, all_hidden_states: torch.Tensor | list[torch.Tensor]
    ) -> torch.Tensor:
        """Project auxiliary target-layer features into the draft hidden space.

        ``all_hidden_states`` is either the already concatenated tensor of
        shape ``[batch, context_tokens, num_context_layers * target_hidden_size]``
        or the legacy list of per-layer tensors. The Tensor path validates rank
        and width and avoids the split-plus-concatenate round trip; the list
        path keeps the existing layer-count contract.
        """
        if isinstance(all_hidden_states, torch.Tensor):
            if (
                all_hidden_states.ndim != 3
                or all_hidden_states.shape[-1] != self.fc.in_features
            ):
                raise ValueError(
                    "Expected concatenated auxiliary hidden states with shape "
                    f"[batch, context_tokens, {self.fc.in_features}], "
                    f"got {tuple(all_hidden_states.shape)}"
                )
            features = all_hidden_states.contiguous()
        else:
            if len(all_hidden_states) != self.num_context_layers:
                raise ValueError(
                    f"DFlash expected {self.num_context_layers} hidden-state tensors, got {len(all_hidden_states)}"
                )
            features = torch.cat(all_hidden_states, dim=-1)
        return self.hidden_norm(self.fc(features.to(self.fc.weight.dtype)))

    def forward(
        self,
        draft_input_ids: Optional[torch.Tensor],
        context_feature: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        cp_layout=None,
    ) -> torch.Tensor:
        if noise_embedding is not None:
            draft_hidden = noise_embedding.to(context_feature.dtype)
        else:
            draft_hidden = self.embed_tokens(draft_input_ids).to(context_feature.dtype)

        block_masks = block_mask if isinstance(block_mask, list) else None
        dense_masks = (
            dense_attention_mask if isinstance(dense_attention_mask, list) else None
        )
        for index, layer in enumerate(self.layers):
            layer_cp_layout = (
                {**cp_layout, "window": cp_layout["windows"][index]}
                if cp_layout is not None and cp_layout.get("method") == "split_kv"
                else cp_layout
            )
            draft_hidden = layer(
                draft_hidden=draft_hidden,
                context_hidden=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_masks[index]
                if block_masks is not None
                else block_mask,
                dense_attention_mask=(
                    dense_masks[index]
                    if dense_masks is not None
                    else dense_attention_mask
                ),
                **(
                    {"cp_layout": layer_cp_layout}
                    if layer_cp_layout is not None
                    else {}
                ),
            )
        return self.norm(draft_hidden)

    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad = False

    @torch.no_grad()
    def load_embedding(
        self, model_path: str, embedding_key: str = "model.embed_tokens.weight"
    ) -> None:
        if not os.path.exists(model_path):
            model_path = snapshot_download(repo_id=model_path)
        # Multimodal / MoE targets nest the text embedding under a different key.
        embedding_key = resolve_embedding_key(model_path, embedding_key)

        import glob as glob_mod

        index_json_path = glob_mod.glob(os.path.join(model_path, "*.index.json"))
        if len(index_json_path) == 0:
            safetensors_path = os.path.join(model_path, "model.safetensors")
            if os.path.exists(safetensors_path):
                with safe_open(safetensors_path, framework="pt") as f:
                    self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
                return
            pytorch_model_path = os.path.join(model_path, "pytorch_model.bin")
            if os.path.exists(pytorch_model_path):
                state_dict = torch.load(
                    pytorch_model_path, map_location="cpu", weights_only=True
                )
                self.embed_tokens.weight.copy_(state_dict[embedding_key])
                return
            raise FileNotFoundError(
                f"No index.json, model.safetensors or pytorch_model.bin found in {model_path}"
            )
        if len(index_json_path) > 1:
            raise FileNotFoundError(f"Multiple index.json files found in {model_path}")

        with open(index_json_path[0], "r") as f:
            index_json = json.load(f)
        ckpt_file = index_json["weight_map"][embedding_key]
        if ckpt_file.endswith(".safetensors"):
            with safe_open(os.path.join(model_path, ckpt_file), framework="pt") as f:
                self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
        else:
            state_dict = torch.load(
                os.path.join(model_path, ckpt_file),
                map_location="cpu",
                weights_only=True,
            )
            self.embed_tokens.weight.copy_(state_dict[embedding_key])
