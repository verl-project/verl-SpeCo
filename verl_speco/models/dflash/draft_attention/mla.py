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
"""Transformers MLA with SpeCo dual-source training adapters."""

from copy import deepcopy
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig

from ..flex_attention import compile_friendly_flex_attention
from transformers import DeepseekV3Config
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3RotaryEmbedding,
)

from .mla_config import MLAAttentionKind as MLAAttentionKind


def _draft_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling,
    speco_context_len=0,
    speco_block_mask=None,
    **kwargs,
):
    """Adapt HF's attention dispatch to draft-only queries and packed masks."""
    query = query[:, :, speco_context_len:]
    value = F.pad(value, (0, module.qk_head_dim - module.v_head_dim))
    if speco_block_mask is not None:
        kernel_kwargs = {}
        # Wide-head BF16 backward can also exceed the 99 KiB Ada limit.
        if query.device.type == "cuda" and module.qk_head_dim > 128:
            kernel_kwargs["kernel_options"] = {
                "BLOCK_M": 32,
                "BLOCK_N": 32,
                "BLOCK_M1": 16,
                "BLOCK_N1": 16,
                "BLOCK_M2": 16,
                "BLOCK_N2": 16,
                "num_stages": 1,
            }
        output = compile_friendly_flex_attention(
            query,
            key.contiguous(),
            value.contiguous(),
            block_mask=speco_block_mask,
            enable_gqa=False,
            scale=scaling,
            **kernel_kwargs,
        )
    else:
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            is_causal=False,
            dropout_p=0.0,
            scale=scaling,
        )
    output = output[..., : module.v_head_dim].transpose(1, 2).contiguous()
    # HF reshapes/projects the full input sequence. Context outputs are unused.
    prefix = output.new_zeros(output.shape[0], speco_context_len, *output.shape[2:])
    return torch.cat((prefix, output), dim=1), None


ALL_ATTENTION_FUNCTIONS.register("speco_mla", _draft_attention)


class DFlashMLAAttention(DeepseekV3Attention):
    """Reuse HF MLA forward; adapt dual-source inputs and draft block masks.

    Projection, normalization, rotary application and attention scaling belong
    to Transformers. Only draft query selection and kernel dispatch are local.
    Parameter names remain compatible with existing SpeCo MLA checkpoints.
    """

    def __init__(self, config: PretrainedConfig, layer_idx: int = 0):
        rope = deepcopy(getattr(config, "rope_parameters", None)) or {
            "rope_type": "default"
        }
        if any(isinstance(value, dict) for value in rope.values()):
            layer_types = getattr(config, "layer_types", None)
            layer_type = layer_types[layer_idx] if layer_types else "full_attention"
            selected = rope.get(layer_type)
            if not isinstance(selected, dict):
                raise ValueError(
                    f"Missing MLA rope_parameters for layer type {layer_type!r}"
                )
            rope = deepcopy(selected)
        rope["rope_type"] = rope.get("rope_type") or rope.get("type") or "default"
        rope.setdefault("rope_theta", getattr(config, "rope_theta", None) or 10000.0)
        hf_config = DeepseekV3Config(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_attention_heads,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            rms_norm_eps=config.rms_norm_eps,
            max_position_embeddings=config.max_position_embeddings,
            rope_interleave=getattr(config, "rope_interleave", True),
            rope_parameters=rope,
            attention_bias=False,
            attention_dropout=0.0,
        )
        if hf_config.v_head_dim > hf_config.qk_head_dim:
            raise ValueError("v_head_dim must not exceed qk_head_dim")
        hf_config._attn_implementation = "speco_mla"
        super().__init__(hf_config, layer_idx=layer_idx)
        # HF's attention constructor uses RMSNorm's default epsilon.
        for name in ("q_a_layernorm", "kv_a_layernorm"):
            if hasattr(self, name):
                getattr(self, name).variance_epsilon = config.rms_norm_eps
        self.rotary_emb = DeepseekV3RotaryEmbedding(hf_config)
        self.is_causal = False

    def forward(
        self,
        draft_hidden,
        context_hidden,
        draft_position_ids,
        context_position_ids,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
    ):
        if block_mask is not None and dense_attention_mask is not None:
            raise ValueError(
                "DFlash MLA attention received both block_mask and dense_attention_mask"
            )
        hidden = torch.cat((context_hidden, draft_hidden), dim=1)
        positions = torch.cat((context_position_ids, draft_position_ids), dim=1)
        output, _ = super().forward(
            hidden_states=hidden,
            position_embeddings=self.rotary_emb(hidden, positions),
            attention_mask=dense_attention_mask,
            speco_context_len=context_hidden.shape[1],
            speco_block_mask=block_mask,
        )
        return output[:, context_hidden.shape[1] :]
