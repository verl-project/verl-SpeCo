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
"""Logical draft KV payload per TP rank, excluding allocator/page overhead."""

from .base import positive_dimension
from .profile import normalize_checkpoint_fields, read_field


def dimension(config, name):
    return positive_dimension(name, read_field(config, name))


def cache_bytes(
    config, context_len: int, dtype_bytes: int = 2, tp_size: int = 1
) -> int:
    """Bytes for one sequence across all draft layers on a single rank."""
    from . import detect_draft_attention, get_draft_attention

    config = normalize_checkpoint_fields(config)
    positive_dimension("context_len", context_len)
    positive_dimension("dtype_bytes", dtype_bytes)
    positive_dimension("tp_size", tp_size)
    kind = read_field(config, "draft_attn")
    if kind is None:
        kind = detect_draft_attention(
            config if isinstance(config, dict) else vars(config)
        )
    return get_draft_attention(kind).cache_bytes(
        config, context_len, dtype_bytes, tp_size
    )


def cache_shape(config, tp_size):
    layers = dimension(config, "num_hidden_layers")
    heads = dimension(config, "num_attention_heads")
    if heads % tp_size:
        raise ValueError("num_attention_heads must be divisible by TP")
    return layers, heads
