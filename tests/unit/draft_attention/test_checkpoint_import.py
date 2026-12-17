# SPDX-License-Identifier: Apache-2.0
"""One-way external JSON/weight fixtures authored locally, without external code."""

from copy import deepcopy

import pytest
import torch

from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


def source():
    return dict(
        speculators_model_type="dspark",
        speculators_config={"algorithm": "dspark"},
        aux_hidden_state_layer_ids=[2],
        num_context_layers=1,
        target_hidden_size=16,
        block_size=2,
        num_anchors=2,
        mask_token_id=31,
        markov_rank=4,
        transformer_layer_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=32,
            max_position_embeddings=32,
            q_lora_rank=6,
            kv_lora_rank=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            qk_head_dim=8,
            v_head_dim=4,
            rope_parameters={"rope_type": "default", "rope_theta": 50000.0},
            rope_interleave=True,
        ),
    )


def test_local_external_import_and_speco_reload_logits(tmp_path):
    raw = source()
    original = deepcopy(raw)
    config = DSparkConfig.from_dspark_dict(raw)
    assert config.target_layer_ids == [1] and config.rope_theta == 50000.0
    assert raw == original
    torch.manual_seed(17)
    model = DSparkDraftModel(config).eval()
    model.save_pretrained(tmp_path)
    reloaded = DSparkDraftModel(DSparkConfig.from_dspark_pretrained(tmp_path)).eval()
    from safetensors.torch import load_file

    reloaded.load_state_dict(load_file(tmp_path / "model.safetensors"), strict=True)
    assert reloaded.config.model_type == "dspark"
    inputs = dict(
        draft_input_ids=torch.tensor([[1, 31]]),
        context_feature=torch.randn(1, 3, 16),
        draft_position_ids=torch.tensor([[10, 11]]),
        context_position_ids=torch.tensor([[7, 8, 9]]),
    )
    head = torch.randn(32, 16)

    def logits(draft):
        hidden = draft(**inputs)
        return draft.apply_markov_logits(
            torch.nn.functional.linear(hidden, head),
            prev_token_ids=inputs["draft_input_ids"],
            draft_hidden=hidden,
        )

    torch.testing.assert_close(logits(reloaded), logits(model), rtol=0, atol=0)


def test_external_overwritten_rotary_dimension_is_recovered():
    raw = source()
    raw["transformer_layer_config"]["qk_rope_head_dim"] = 8
    assert DSparkConfig.from_dspark_dict(raw).qk_rope_head_dim == 4


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("attention_bias", True, "attention_bias"),
        ("attention_dropout", 0.1, "attention_dropout"),
        ("hidden_act", "gelu", "hidden_act"),
        ("sliding_window", 8, "sliding_window"),
        ("is_causal", True, "Causal"),
        ("draft_vocab_size", 16, "vocabulary"),
        ("target_layer_ids", [2], "auxiliary"),
    ],
)
def test_unsupported_external_semantics_fail_explicitly(key, value, error):
    raw = source()
    raw[key] = value
    with pytest.raises(ValueError, match=error):
        DSparkConfig.from_dspark_dict(raw)
