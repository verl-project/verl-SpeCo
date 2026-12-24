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
import logging

import pytest

from verl_speco.models.dflash.draft_attention import (
    get_draft_attention,
    inspect_target_attention,
    select_draft_attention,
)


def select(mode="target", draft="dspark", **fields):
    profile = inspect_target_attention({"num_hidden_layers": 2, **fields})
    return select_draft_attention(profile, draft_model=draft, mode=mode)


GLM = dict(
    q_lora_rank=2048,
    kv_lora_rank=512,
    qk_nope_head_dim=192,
    qk_rope_head_dim=64,
    v_head_dim=256,
)


@pytest.mark.parametrize("draft", ["dspark", "dflash", "dflash2", "domino"])
def test_default_and_target_gqa(draft):
    gqa = dict(num_key_value_heads=8, head_dim=128)
    default = select(None, draft, **GLM, **gqa)
    assert default.name == "gqa"
    assert default.config_kwargs == gqa
    assert select("target", draft, **gqa, sliding_window=1024) == default


def test_legacy_unknown_falls_back(caplog):
    spec = select(num_attention_heads=16)
    assert spec.name == "gqa"
    assert spec.config_kwargs == {"num_key_value_heads": 16}
    assert "unknown" in caplog.text
    with pytest.raises(ValueError, match="one compatible attention type"):
        select(
            layer_types=["linear_attention", "future_attention"], num_key_value_heads=8
        )
    with pytest.raises(ValueError, match="dsv4"):
        select(compress_ratios=[0, 128])


def test_glm_flash_skips_linear_and_adds_position_encoding(caplog):
    caplog.set_level(logging.INFO)
    fields = {
        **GLM,
        "qk_rope_head_dim": 0,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"],
    }
    spec = select(**fields)
    assert spec.name == "mla"
    assert spec.config_kwargs == {**GLM, "rope_interleave": True}
    assert spec == select("mla", **fields)
    assert "linear" in caplog.text
    assert fields["qk_rope_head_dim"] == 0


def test_default_gqa_does_not_use_zero_rotary_width_as_head_size():
    fields = {**GLM, "head_dim": 0, "qk_rope_head_dim": 0, "num_attention_heads": 64}
    assert select(None, **fields).config_kwargs == {"num_key_value_heads": 64}


def test_target_mla_preserves_rope_settings():
    rope = {"rope_type": "yarn", "factor": 4.0}
    spec = select(**GLM, rope_interleave=False, rope_parameters=rope, index_topk=2048)
    assert spec.config_kwargs == {
        **GLM,
        "rope_interleave": False,
        "rope_parameters": rope,
    }
    assert spec.config_kwargs["rope_parameters"] is not rope


def test_manual_mla_without_mla_layers():
    spec = select("mla", num_key_value_heads=8)
    assert spec.name == "mla"
    assert spec.config_kwargs == dict(
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        rope_interleave=True,
    )
    assert get_draft_attention(spec.name).draft_models == {"dflash", "dspark"}


@pytest.mark.parametrize("draft", ["dflash2", "domino"])
def test_mla_requires_supported_algorithm(draft):
    with pytest.raises(ValueError, match=draft):
        select("mla", draft, **GLM)
    with pytest.raises(ValueError, match=draft):
        select("target", draft, **GLM)


@pytest.mark.parametrize("mode", ["gqa", "", "auto", True])
def test_bad_switch(mode):
    with pytest.raises(ValueError, match="target_aware_attn"):
        select(mode)


def test_ambiguous_or_inconsistent_layers():
    with pytest.raises(ValueError, match="candidates=.*gqa.*mla"):
        select(**{**GLM, "kv_lora_rank": [None, 512]}, num_key_value_heads=4)
    with pytest.raises(ValueError, match="Inconsistent mla"):
        select(**{**GLM, "kv_lora_rank": [256, 512]})
    with pytest.raises(ValueError, match="Inconsistent gqa"):
        select(num_key_value_heads=8, head_dim=[64, 128])


def test_legacy_manual_malformed_mla_uses_defaults():
    assert select("mla", kv_lora_rank=512).name == "mla"
    assert select("mla", **{**GLM, "qk_rope_head_dim": 63}).name == "mla"


def test_legacy_target_malformed_mla_reports_error():
    with pytest.raises(ValueError, match="q_lora_rank"):
        select("target", kv_lora_rank=512)
    with pytest.raises(ValueError, match="even"):
        select("target", **{**GLM, "qk_rope_head_dim": 63})
