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
"""SpeCo MLA training attention adapted from verl-project/verl-SpeCo#162."""

from copy import deepcopy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from ..flex_attention import compile_friendly_flex_attention
from ..rope import (
    DEFAULT_ROPE_THETA,
    DFlashRotaryEmbedding,
    _apply_rotary_interleaved,
    _apply_rotary_neox,
    _yarn_apply_mscale,
)

from .base import positive_dimension
from .cache import cache_shape, dimension
from .profile import TargetAttentionProfile, read_field


class MLAAttentionKind:
    name = "mla"
    target_attention_types = ("mla",)
    draft_models = frozenset({"dflash", "dspark"})
    defaults = {
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
    }

    config_fields = (*defaults, "rope_interleave", "rope_parameters")

    def window_config(self, window, num_layers):
        if window is not None:
            raise ValueError("mla does not support sliding_window")
        return {}

    def validate_serving(self, config):
        for key in (
            "num_hidden_layers",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            if type(config.get(key)) is not int or config[key] <= 0:
                raise ValueError(f"MLA requires positive {key}")
        if (
            config["qk_rope_head_dim"] % 2
            or config["v_head_dim"]
            > config["qk_rope_head_dim"] + config["qk_nope_head_dim"]
        ):
            raise ValueError("Invalid MLA rotary or value head dimension")
        ids = config.get("target_layer_ids")
        if (
            not isinstance(ids, (list, tuple))
            or not ids
            or len(ids) != config.get("num_context_layers", len(ids))
        ):
            raise ValueError("MLA target_layer_ids must match num_context_layers")
        if config.get("rope_interleave", True) is not True:
            raise ValueError("MLA serving requires interleaved RoPE")

    def cache_bytes(self, config, context_len, dtype_bytes, tp_size):
        layers, _ = cache_shape(config, tp_size)
        if read_field(config, "sliding_window") is not None:
            raise ValueError("MLA does not support sliding_window")
        width = dimension(config, "kv_lora_rank") + dimension(
            config, "qk_rope_head_dim"
        )
        return dtype_bytes * layers * width * context_len

    def detect(self, fields: dict) -> bool:
        return fields.get("kv_lora_rank") is not None

    def validate(self, config: PretrainedConfig) -> None:
        if config.sliding_window is not None or "sliding_attention" in (
            config.layer_types or []
        ):
            raise ValueError("MLA does not support sliding-window attention")
        for name in self.defaults:
            value = getattr(config, name, None)
            if name == "q_lora_rank" and value is None:
                continue  # Legacy uncompressed query projection.
            positive_dimension(name, value)
        if config.qk_rope_head_dim % 2:
            raise ValueError("qk_rope_head_dim must be even")
        if config.v_head_dim > config.qk_nope_head_dim + config.qk_rope_head_dim:
            raise ValueError("v_head_dim must not exceed qk_head_dim")
        if not isinstance(getattr(config, "rope_interleave", True), bool):
            raise ValueError("rope_interleave must be a boolean")
        config.num_key_value_heads = config.num_attention_heads
        config.head_dim = config.qk_rope_head_dim

    def build_attention(self, config: PretrainedConfig, layer_idx: int) -> nn.Module:
        return DFlashMLAAttention(config)

    def resolve_layer(self, profile: TargetAttentionProfile, index: int) -> dict:
        kwargs = {}
        for name in self.defaults:
            value = profile.dimension(name, index)
            if name == "qk_rope_head_dim" and type(value) is int and value == 0:
                value = self.defaults[name]
            kwargs[name] = positive_dimension(name, value)
        if kwargs["qk_rope_head_dim"] % 2:
            raise ValueError("qk_rope_head_dim must be even")
        if (
            kwargs["v_head_dim"]
            > kwargs["qk_nope_head_dim"] + kwargs["qk_rope_head_dim"]
        ):
            raise ValueError("v_head_dim must not exceed qk_head_dim")
        interleave = read_field(profile.text_config, "rope_interleave")
        if interleave is not None and not isinstance(interleave, bool):
            raise ValueError("rope_interleave must be a boolean")
        kwargs["rope_interleave"] = True if interleave is None else interleave
        params = read_field(profile.text_config, "rope_parameters")
        if params is not None:
            kwargs["rope_parameters"] = deepcopy(params)
        return kwargs


class DFlashMLAAttention(nn.Module):
    """Dual-source KV attention with DeepSeek-style multi-head latent attention.

    GLM-5 / DeepSeek targets compress Q and KV into low-rank latents. The draft
    expands the KV latent back to every query head, applies rotary only to the
    rope channels, and keeps the same context/draft KV concatenation and block
    mask protocol as :class:`DFlashAttention`.
    """

    def __init__(self, config: PretrainedConfig):
        from ..modeling_dflash import DFlashRMSNorm

        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.q_lora_rank = getattr(config, "q_lora_rank", None)
        self.rope_interleave = bool(getattr(config, "rope_interleave", True))
        rope_parameters = getattr(config, "rope_parameters", None)
        self.rope_parameters = (
            dict(rope_parameters) if isinstance(rope_parameters, dict) else None
        )
        if self.v_head_dim > self.qk_head_dim:
            raise ValueError(
                "v_head_dim must not exceed qk_head_dim, got "
                f"{self.v_head_dim} > {self.qk_head_dim}"
            )

        if self.q_lora_rank:
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = DFlashRMSNorm(
                self.q_lora_rank, eps=config.rms_norm_eps
            )
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
            )
        else:
            self.q_proj = nn.Linear(
                self.hidden_size, self.num_heads * self.qk_head_dim, bias=False
            )
        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
        )
        self.kv_a_layernorm = DFlashRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, self.hidden_size, bias=False
        )

        base = getattr(config, "rope_theta", None)
        if base is None and self.rope_parameters is not None:
            base = self.rope_parameters.get("rope_theta")
        base = float(base) if base is not None else DEFAULT_ROPE_THETA
        self.rotary_emb = DFlashRotaryEmbedding(
            self.qk_rope_head_dim,
            max_position_embeddings=getattr(config, "max_position_embeddings", 32768),
            base=base,
            rope_parameters=self.rope_parameters,
        )
        self.scaling = _yarn_apply_mscale(self.rope_parameters, self.qk_head_dim**-0.5)

    def _apply_rotary(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        if self.rope_interleave:
            return _apply_rotary_interleaved(x, cos, sin)
        return _apply_rotary_neox(x, cos, sin)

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
        total_len = ctx_len + draft_len

        if self.q_lora_rank:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(draft_hidden)))
        else:
            q = self.q_proj(draft_hidden)
        q = q.view(bsz, draft_len, self.num_heads, self.qk_head_dim)
        q_nope, q_rot = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_nope = q_nope.transpose(1, 2)
        q_rot = q_rot.transpose(1, 2)

        kv = self.kv_a_proj_with_mqa(torch.cat([context_hidden, draft_hidden], dim=1))
        kv_lora, k_rot = kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_b_proj(self.kv_a_layernorm(kv_lora))
        kv = kv.view(
            bsz,
            total_len,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_nope = k_nope.transpose(1, 2)
        v = v.transpose(1, 2)
        k_rot = k_rot.view(bsz, total_len, 1, self.qk_rope_head_dim).transpose(1, 2)

        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
        cos, sin = self.rotary_emb.at_positions(q_rot, full_position_ids)
        q_rot = self._apply_rotary(q_rot, cos[:, :, ctx_len:], sin[:, :, ctx_len:])
        # The rotary key is shared by all heads. Rotate it once before expansion.
        k_rot = self._apply_rotary(k_rot, cos, sin).expand(-1, self.num_heads, -1, -1)

        q = torch.cat([q_nope, q_rot], dim=-1)
        k = torch.cat([k_nope, k_rot], dim=-1)
        if self.v_head_dim < self.qk_head_dim:
            v = F.pad(v, (0, self.qk_head_dim - self.v_head_dim))

        if block_mask is not None:
            if dense_attention_mask is not None:
                raise ValueError(
                    "DFlash MLA attention received both block_mask and "
                    "dense_attention_mask"
                )
            kernel_kwargs = {}
            if (
                q.device.type == "cuda"
                and q.dtype == torch.float32
                and self.qk_head_dim > 128
            ):
                # Wide FP32 heads can exceed Blackwell's per-block shared
                # memory limit with the default tiles (192-dim: 144 KiB).
                # Bound both forward and backward tiles; BF16 is unchanged.
                kernel_kwargs["kernel_options"] = {
                    "BLOCK_M": 32,
                    "BLOCK_N": 32,
                    "BLOCK_M1": 16,
                    "BLOCK_N1": 16,
                    "BLOCK_M2": 16,
                    "BLOCK_N2": 16,
                    "num_stages": 1,
                }
            attn_output = compile_friendly_flex_attention(
                q,
                k.contiguous(),
                v.contiguous(),
                block_mask=block_mask,
                enable_gqa=False,
                scale=self.scaling,
                **kernel_kwargs,
            )
        else:
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=dense_attention_mask,
                is_causal=False,
                dropout_p=0.0,
                scale=self.scaling,
            )

        attn_output = attn_output[..., : self.v_head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(
            bsz, draft_len, self.num_heads * self.v_head_dim
        )
        return self.o_proj(attn_output)
