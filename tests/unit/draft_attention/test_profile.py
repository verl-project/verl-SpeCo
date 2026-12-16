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
from types import SimpleNamespace

import pytest

from verl_speco.models.dflash.draft_attention import inspect_target_attention


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"num_key_value_heads": 8}, "gqa"),
        ({"num_key_value_heads": 8, "kv_lora_rank": 512}, "mla"),
        ({"num_key_value_heads": 8, "kv_lora_rank": None}, "gqa"),
        ({"num_attention_heads": 8}, "unknown"),
        ({"compress_ratios": [0, 4], "kv_lora_rank": 512}, "dsv4"),
        (
            {
                "model_type": "deepseek_v4",
                "layer_types": ["sliding_attention", "compressed_sparse_attention"],
                "num_key_value_heads": 1,
            },
            "dsv4",
        ),
    ],
)
def test_target_signals(fields, expected):
    text = SimpleNamespace(num_hidden_layers=2, **fields)
    profile = inspect_target_attention({"text_config": text, "num_hidden_layers": 42})
    assert profile.text_config is text
    assert [layer.base_type for layer in profile.layers] == [expected, expected]


def test_hybrid_preserves_explicit_layer_names():
    names = [
        "linear_attention",
        "full_attention",
        "sliding_attention",
        "deepseek_sparse_attention",
        "future_attention",
    ]
    cfg = {"layer_types": names, "num_key_value_heads": 4}
    profile = inspect_target_attention(SimpleNamespace(text_config=cfg))
    assert [layer.raw_type for layer in profile.layers] == names
    assert [layer.base_type for layer in profile.layers] == [
        "linear",
        "gqa",
        "gqa",
        "mla",
        "unknown",
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"num_hidden_layers": 0},
        {"layer_types": "full_attention"},
        {"num_hidden_layers": 2, "layer_types": ["full_attention"]},
        {"num_hidden_layers": 2, "kv_lora_rank": [512]},
    ],
)
def test_invalid_layer_layout(fields):
    with pytest.raises(ValueError):
        inspect_target_attention(fields)
