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
import pytest

from verl_speco.models.dflash import (
    DFlashAttention,
    DFlashConfig,
    DFlashDecoderLayer,
    DFlashDraftModel,
)
from verl_speco.models.dflash.draft_attention import get_draft_attention


@pytest.mark.parametrize("name", ["", "unknown", "target", ["gqa"]])
def test_invalid_attention_is_not_silently_replaced(name):
    with pytest.raises(ValueError, match="draft_attn"):
        DFlashConfig(draft_attn=name)


def test_decoder_passes_layer_index(monkeypatch):
    config = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
        target_hidden_size=16,
        draft_attn="gqa",
    )
    indices = []

    def build(received, layer_idx):
        assert received is config
        indices.append(layer_idx)
        return DFlashAttention(received)

    monkeypatch.setattr(get_draft_attention("gqa"), "build_attention", build)
    DFlashDraftModel(config)
    assert indices == [0, 1, 2]

    # External callers can still supply a pre-registry config and omit layer_idx.
    del config.draft_attn
    DFlashDecoderLayer(config)
    assert indices == [0, 1, 2, 0]
