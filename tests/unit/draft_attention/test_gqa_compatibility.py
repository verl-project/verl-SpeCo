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
"""Compare each shared decoder against its pre-registry construction."""

import json

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel, modeling_dflash
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
from verl_speco.models.domino import DominoConfig, DominoDraftModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


class _LegacyDecoder(modeling_dflash.DFlashDecoderLayer):
    """Freeze the old module order without storing version-specific weight dumps."""

    def __init__(self, config, layer_idx=0):
        torch.nn.Module.__init__(self)
        self.self_attn = modeling_dflash.DFlashAttention(config)
        self.mlp = modeling_dflash.DFlashMLP(config)
        self.input_layernorm = modeling_dflash.DFlashRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = modeling_dflash.DFlashRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attention_conv = None
        self.mlp_conv = None


@pytest.mark.parametrize(
    "config_cls,model_cls,extra",
    [
        (DFlashConfig, DFlashDraftModel, {}),
        (DSparkConfig, DSparkDraftModel, {"markov_rank": 8}),
        (DFlash2Config, DFlash2DraftModel, {"block_size": 4, "selector_rank": 8}),
        (DominoConfig, DominoDraftModel, {"emb_dim": 8, "gru_hidden_dim": 16}),
    ],
)
def test_legacy_gqa_checkpoint(monkeypatch, config_cls, model_cls, extra):
    config = config_cls(
        hidden_size=32,
        target_hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        num_context_layers=2,
        target_layer_ids=[1, 3],
        vocab_size=64,
        mask_token_id=63,
        **extra,
    )
    legacy = json.loads(config.to_json_string())
    legacy.pop("draft_attn", None)
    restored = config_cls.from_dict(legacy)
    assert restored.draft_attn == "gqa"
    assert json.loads(restored.to_json_string())["draft_attn"] == "gqa"
    assert restored.to_diff_dict() == config.to_diff_dict()

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        with monkeypatch.context() as patch:
            patch.setattr(modeling_dflash, "DFlashDecoderLayer", _LegacyDecoder)
            torch.random.default_generator.manual_seed(42)
            reference = model_cls(config).eval()
        torch.random.default_generator.manual_seed(42)
        actual = model_cls(restored).eval()
        expected = reference.state_dict()
        assert list(actual.state_dict()) == list(expected)
        torch.testing.assert_close(actual.state_dict(), expected, rtol=0, atol=0)
        actual.load_state_dict(expected, strict=True)

        inputs = dict(
            draft_input_ids=torch.tensor([[5, 63, 63, 63]]),
            context_feature=torch.randn(1, 3, 32),
            draft_position_ids=torch.arange(3, 7)[None],
            context_position_ids=torch.arange(3)[None],
            dense_attention_mask=torch.ones(1, 1, 4, 7, dtype=torch.bool),
        )
        inputs["dense_attention_mask"][..., 0] = False
        torch.testing.assert_close(
            actual(**inputs), reference(**inputs), rtol=0, atol=0
        )

        # Exercise real block masking on CPU without requiring a compiler backend.
        monkeypatch.setattr(
            modeling_dflash, "compile_friendly_flex_attention", flex_attention
        )
        inputs.pop("dense_attention_mask")
        inputs["block_mask"] = create_block_mask(
            lambda b, h, q, kv: kv > 0, 1, 1, 4, 7, device="cpu"
        )
        torch.testing.assert_close(
            actual(**inputs), reference(**inputs), rtol=0, atol=0
        )


def test_dsv4_keeps_backbone_config():
    pytest.importorskip("verl")
    from verl_speco.models.dsv4_dspark import DSV4DSparkConfig

    config = DSV4DSparkConfig()
    exported = json.loads(config.to_json_string())
    assert "draft_attn" not in config.to_dict()
    assert "draft_attn" not in exported
    assert exported["architectures"] == config.architectures
