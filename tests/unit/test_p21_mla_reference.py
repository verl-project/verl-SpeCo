# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from mla_test_utils import make_mla_training_model
from verl_speco.models.dspark.mla_reference import DSparkMLAReference


@pytest.mark.parametrize("shape", ["tiny", "glm_rope", "glm_zero_rope"])
@pytest.mark.parametrize("interleaved", [False, True])
def test_latent_cache_matches_dense_blocks_and_rollback(shape, interleaved):
    torch.manual_seed(91)
    model = make_mla_training_model(shape).draft_model.eval()
    for layer in model.layers:
        layer.self_attn.config.rope_interleave = interleaved
    reference = DSparkMLAReference(model)
    features = torch.randn(2, 7, 8)
    context_positions = torch.arange(80, 87).expand(2, -1)
    reference.append_context([features[:, :3]], context_positions[:, :3])
    reference.append_context([features[:, 3:]], context_positions[:, 3:])
    inputs = torch.tensor([[1, 15, 15], [3, 15, 15]])
    positions = torch.arange(87, 90).expand(2, -1)
    head = torch.randn(16, 8)
    for length in (7, 4, 0):
        reference.truncate_context(length)
        mask = torch.ones(2, 1, 3, length + 3, dtype=torch.bool)
        if length:
            mask[0, :, :, 0] = False
        # The whole speculative block is visible, including future positions.
        dense = model(
            inputs,
            model.extract_context_feature([features[:, :length]]),
            positions,
            context_positions[:, :length],
            dense_attention_mask=mask,
        )
        expected_logits = model.apply_markov_logits(
            torch.nn.functional.linear(dense, head),
            prev_token_ids=inputs,
            draft_hidden=dense,
        )
        torch.testing.assert_close(
            reference.forward_block(inputs, positions, mask=mask),
            dense,
            rtol=1e-4,
            atol=1e-5,
        )
        torch.testing.assert_close(
            reference.logits(inputs, positions, head, mask=mask),
            expected_logits,
            rtol=1e-4,
            atol=1e-5,
        )
        # Unaccepted draft tokens must never become committed context.
        assert reference.context_length == length
        for latent, rotary in reference.cache:
            assert latent.shape[1] == rotary.shape[2] == length
            assert (
                latent.shape[-1] + rotary.shape[-1]
                == model.config.kv_lora_rank + model.config.qk_rope_head_dim
            )
    reference.append_context([features[:, :2]], context_positions[:, :2])
    assert reference.context_length == 2
    reference.reset()
    assert not reference.cache and reference.context_length == 0


def test_reference_multilayer_yarn_and_empty_mask():
    from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel

    base = make_mla_training_model().draft_model.config.to_dict()
    base.update(
        num_hidden_layers=2,
        rope_parameters=dict(
            rope_type="yarn",
            rope_theta=10000.0,
            factor=2.0,
            original_max_position_embeddings=16,
            mscale_all_dim=1.0,
        ),
    )
    model = DSparkDraftModel(DSparkConfig.from_dict(base)).eval()
    reference = DSparkMLAReference(model)
    features = torch.randn(1, 3, 8)
    reference.append_context([features], torch.arange(100, 103)[None])
    tokens, positions = torch.tensor([[1, 15]]), torch.tensor([[103, 104]])
    mask = torch.tensor([[[[True, False, True, True, True], [False] * 5]]])
    dense = model(
        tokens,
        model.extract_context_feature([features]),
        positions,
        torch.arange(100, 103)[None],
        dense_attention_mask=mask,
    )
    torch.testing.assert_close(
        reference.forward_block(tokens, positions, mask=mask),
        dense,
        rtol=1e-4,
        atol=1e-5,
    )
