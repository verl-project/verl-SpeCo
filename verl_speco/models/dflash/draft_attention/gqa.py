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
from torch import nn
from transformers import PretrainedConfig

from .base import positive_dimension
from .cache import cache_shape, dimension
from .profile import TargetAttentionProfile, read_field


class GQAAttentionKind:
    name = "gqa"
    config_fields = (
        "num_key_value_heads",
        "head_dim",
        "sliding_window",
        "layer_types",
        "use_sliding_window",
    )
    target_attention_types = ("gqa",)
    draft_models = frozenset({"dflash", "dspark", "dflash2", "domino"})

    def window_config(self, window, num_layers):
        if window is None:
            return {}
        return dict(
            sliding_window=positive_dimension("sliding_window", window),
            use_sliding_window=True,
            layer_types=["sliding_attention"] * num_layers,
        )

    def validate_serving(self, config):
        pass  # Existing GQA runtime contracts are validated by the integration.

    def detect(self, fields: dict) -> bool:
        return False  # Legacy default when no specialized type matches.

    def validate(self, config: PretrainedConfig) -> None:
        # Preserve the existing GQA constructor's validation and defaults.
        pass

    def cache_bytes(self, config, context_len, dtype_bytes, tp_size):
        layers, heads = cache_shape(config, tp_size)
        window = read_field(config, "sliding_window")
        kv = dimension(config, "num_key_value_heads")
        if heads % kv or max(kv, tp_size) % min(kv, tp_size):
            raise ValueError(
                "KV heads must divide query heads and shard or replicate evenly across TP"
            )
        dim = read_field(config, "head_dim")
        if dim is None:
            hidden = dimension(config, "hidden_size")
            if hidden % heads:
                raise ValueError(
                    "Cannot derive head_dim from hidden_size and num_attention_heads"
                )
            dim = hidden // heads
        width = 2 * max(1, kv // tp_size) * positive_dimension("head_dim", dim)
        tokens = layers * context_len
        if window is not None and read_field(config, "use_sliding_window") is True:
            types = read_field(config, "layer_types")
            if types is not None and len(types) != layers:
                raise ValueError("layer_types length must match num_hidden_layers")
            count = (
                layers
                if types is None
                else sum(t == "sliding_attention" for t in types)
            )
            tokens -= count * max(
                0, context_len - positive_dimension("sliding_window", window)
            )
        return dtype_bytes * width * tokens

    def resolve_layer(self, profile: TargetAttentionProfile, index: int) -> dict:
        heads = profile.dimension("num_attention_heads", index)
        kv = profile.dimension("num_key_value_heads", index)
        if kv is None:
            kv = heads
        kwargs = {}
        if kv is not None:
            kwargs["num_key_value_heads"] = positive_dimension(
                "num_key_value_heads", kv
            )
            if (
                heads is not None
                and positive_dimension("num_attention_heads", heads) % kv
            ):
                raise ValueError(
                    "num_attention_heads must be divisible by num_key_value_heads"
                )
        head_dim = profile.dimension("head_dim", index)
        # Some MLA configs alias head_dim to the rotary width. A zero rotary
        # width is not a GQA head size. Let DFlash derive hidden_size / heads.
        if head_dim == 0 and profile.dimension("qk_rope_head_dim", index) == 0:
            head_dim = None
        if head_dim is not None:
            kwargs["head_dim"] = positive_dimension("head_dim", head_dim)
        return kwargs

    def build_attention(self, config: PretrainedConfig, layer_idx: int) -> nn.Module:
        # Keep the original class and import path without a registry import cycle.
        from ..modeling_dflash import DFlashAttention

        return DFlashAttention(config)
