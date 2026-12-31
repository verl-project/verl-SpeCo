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
"""MLA configuration and selection without importing the optional HF model."""

from copy import deepcopy

from packaging.version import Version
from torch import nn
from transformers import PretrainedConfig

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
        import transformers

        if not Version("5.10.4") <= Version(transformers.__version__) < Version("6"):
            raise ImportError(
                "MLA requires transformers>=5.10.4,<6; install verl-speco[mla]"
            )
        try:
            from .mla import DFlashMLAAttention
        except ImportError as exc:
            raise ImportError(
                "Cannot import Transformers MLA implementation; install verl-speco[mla]"
            ) from exc
        return DFlashMLAAttention(config, layer_idx=layer_idx)

    def resolve_layer(
        self, profile: TargetAttentionProfile, index: int, *, rank_overrides=None
    ) -> dict:
        kwargs = {}
        for name in self.defaults:
            value = (
                rank_overrides[name]
                if rank_overrides and name in rank_overrides
                else profile.dimension(name, index)
            )
            if name == "q_lora_rank" and value is None:
                kwargs[name] = None  # Uncompressed query projection.
                continue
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
