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
from .configuration_dflash import DFlashConfig, resolve_rope_theta
from .modeling_dflash import (
    DFlashAttention,
    DFlashDecoderLayer,
    DFlashDraftModel,
    DFlashMLP,
    DFlashRMSNorm,
    DFlashRotaryEmbedding,
    build_target_layer_ids,
    validate_target_layer_ids,
)
from .npu_attention import (
    DFlashSplitAttentionSpec,
    build_dflash_split_attention_spec,
    build_dflash_split_attention_specs,
    dflash_split_attention,
    should_use_dflash_split_attention,
)

__all__ = [
    "DFlashConfig",
    "DFlashDraftModel",
    "DFlashAttention",
    "DFlashDecoderLayer",
    "DFlashMLP",
    "DFlashRMSNorm",
    "DFlashRotaryEmbedding",
    "DFlashSplitAttentionSpec",
    "build_dflash_split_attention_spec",
    "build_dflash_split_attention_specs",
    "build_target_layer_ids",
    "dflash_split_attention",
    "resolve_rope_theta",
    "should_use_dflash_split_attention",
    "validate_target_layer_ids",
]
