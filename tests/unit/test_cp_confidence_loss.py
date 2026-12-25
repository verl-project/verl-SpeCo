# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare the actual DSpark confidence loss on full and sharded inputs."""

from copy import deepcopy

import pytest
import torch

from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.trainer import context_parallel_loss as cp


@pytest.mark.parametrize("mode", ["greedy", "probabilistic"])
@pytest.mark.parametrize("with_markov", [False, True])
@pytest.mark.parametrize("split", [0, 1, 4])
def test_confidence_shards_match_full_loss_and_gradients(monkeypatch, mode, with_markov, split):
    torch.manual_seed(9)
    config = DSparkConfig(
        hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        vocab_size=16, num_target_layers=1, num_context_layers=1,
        target_hidden_size=8, target_num_hidden_layers=2, target_layer_ids=[1],
        mask_token_id=15, markov_rank=4, enable_confidence_head=True,
        confidence_head_with_markov=with_markov,
    )
    model = DSparkTrainingModel(
        DSparkDraftModel(config), block_size=2, num_anchors=2,
        l1_loss_alpha=0.7, confidence_head_alpha=0.5,
        confidence_target_mode=mode, distribution_loss_impl="eager",
    )
    reference = deepcopy(model)
    hidden = torch.randn(4, 8, requires_grad=True)
    ref_hidden = hidden.detach().clone().requires_grad_()
    prev = torch.tensor([1, 2, 3, 4])
    target = torch.randn(4, 8)
    weights = torch.tensor([1.0, 0.5, 0.25, 0.75])
    head = torch.randn(16, 8)

    def terms(current, h, sl):
        return current._compute_distribution_losses_for_active(
            active_hidden=h[sl], active_prev_tokens=prev[sl],
            active_target_hidden=target[sl], active_weights=weights[sl],
            lm_head_weight=head, use_fused=False,
        )

    full = terms(reference, ref_hidden, slice(None))
    expected = 0.7 * full[0] / full[1] + 0.5 * full[2] / full[3]
    expected.backward()
    chunks = [terms(model, hidden, slice(0, split)), terms(model, hidden, slice(split, 4))]
    denominators = torch.stack([weights.sum(), full[1].detach(), full[3].detach()])
    monkeypatch.setattr(cp.dist, "all_reduce", lambda tensor, **kwargs: tensor.copy_(denominators))
    results = [
        cp.cp_loss_sum(
            (part[0] * 0, part[0], part[2]),
            (weights.sum(), part[1], part[3]), (0.0, 0.7, 0.5), object(),
        ) / weights.sum()
        for part in chunks
    ]
    result = sum(results)
    result.backward()
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad)
    actual = dict(model.named_parameters())
    for name, ref in reference.named_parameters():
        if ref.grad is not None:
            torch.testing.assert_close(actual[name].grad, ref.grad, msg=name)
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    torch.optim.SGD(reference.parameters(), lr=0.01).step()
    for name, ref in reference.named_parameters():
        torch.testing.assert_close(actual[name], ref, msg=name)
