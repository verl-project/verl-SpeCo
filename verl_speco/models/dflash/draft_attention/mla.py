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
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from ..flex_attention import compile_friendly_flex_attention
from transformers import DeepseekV3Config
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3RotaryEmbedding,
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
        if (
            query.device.type == "cuda"
            and query.dtype == torch.float32
            and module.qk_head_dim > 128
        ):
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

    def __init__(self, config: PretrainedConfig):
        rope = deepcopy(getattr(config, "rope_parameters", None)) or {
            "rope_type": "default"
        }
        rope.setdefault("rope_type", "default")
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
        super().__init__(hf_config, layer_idx=0)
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
