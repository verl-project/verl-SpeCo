# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare the DSpark model's D-PACE loss on full and sharded blocks."""

from copy import deepcopy
from types import MethodType

import pytest
import torch

from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.backends.target_hidden import gather_aligned_target_hidden
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.trainer import context_parallel_loss as cp


@pytest.mark.parametrize("empty_rank", ["none", "first", "all"])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("invalid_target", ["none", "partial", "all"])
@pytest.mark.parametrize("confidence", [False, True])
@pytest.mark.parametrize("invalid_ce", [False, True])
@pytest.mark.parametrize("lk_type", ["alpha", "adaptive_hybrid"])
@pytest.mark.parametrize("position_weight", ["fixed_exp_decay", "dpace"])
def test_dspark_dpace_forward_matches_full_packed_batch(
    monkeypatch,
    empty_rank,
    alpha,
    invalid_target,
    confidence,
    invalid_ce,
    lk_type,
    position_weight,
):
    torch.manual_seed(43)
    config = DSparkConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=16,
        num_target_layers=1,
        num_context_layers=1,
        target_hidden_size=8,
        target_num_hidden_layers=2,
        target_layer_ids=[1],
        mask_token_id=15,
        markov_rank=4,
        enable_confidence_head=confidence,
    )
    model = DSparkTrainingModel(
        DSparkDraftModel(config),
        block_size=2,
        num_anchors=4,
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.7,
        lk_loss_alpha=0.3,
        l1_chunk_size=2,
        confidence_head_alpha=0.5 if confidence else 0.0,
        per_position_loss_weight=position_weight,
        lk_loss_type=lk_type,
        dpace_alpha=alpha,
        distribution_loss_impl="eager",
    )
    reference = deepcopy(model)

    # Isolate the real loss/target code; Ulysses attention is covered separately.
    def draft_blocks(
        self, input_ids, context_feature, anchor_positions, block_keep_mask, **kwargs
    ):
        ids = input_ids.gather(1, anchor_positions)
        return self.draft_model.embed_tokens(ids).repeat_interleave(2, dim=1)

    model._forward_anchor_blocks = MethodType(draft_blocks, model)
    reference._forward_anchor_blocks = MethodType(draft_blocks, reference)
    tokens = torch.randint(0, 14, (1, 12))
    if invalid_ce:
        tokens[0, 3:5] = 14
        nll_loss = torch.nn.functional.nll_loss

        def with_nonfinite_rows(log_probs, labels, **kwargs):
            values = nll_loss(log_probs, labels, **kwargs)
            return torch.where(
                labels == 14, torch.full_like(values, float("inf")), values
            )

        monkeypatch.setattr(torch.nn.functional, "nll_loss", with_nonfinite_rows)
    features = torch.randn(1, 12, 8)
    target = torch.randn(1, 12, 8)
    if invalid_target == "partial":
        target[0, 4] = float("nan")
    elif invalid_target == "all":
        target.fill_(float("nan"))
    head = torch.randn(16, 8)
    docs = torch.tensor([[0] * 6 + [1] * 6])
    anchors = torch.tensor([[1, 2, 3, 6]])
    keep = torch.ones_like(anchors, dtype=torch.bool)
    if empty_rank == "first":
        keep[:, :2] = False
    elif empty_rank == "all":
        keep.zero_()
    common = {
        "input_ids": tokens,
        "loss_mask": torch.ones_like(tokens),
        "lm_head_weight": head,
        "document_ids": docs,
    }
    expected = reference(
        **common,
        hidden_states_list=[features],
        target_last_hidden_states=target,
        preselected_anchor_positions=anchors,
        preselected_anchor_keep_mask=keep,
    )
    packets = []

    def collect(tensor, **kwargs):
        packets.append(tensor.detach().clone())

    monkeypatch.setattr(cp.dist, "all_reduce", collect)

    def forward(rank):
        start = rank * 2
        owned = anchors[:, start : start + 2]
        active = keep[:, start : start + 2]
        labels = owned.unsqueeze(-1) + torch.arange(2) + 1
        aligned = gather_aligned_target_hidden(target, labels, active)
        layout = {
            "group": object(),
            "document_ids": docs,
            "global_anchor_positions": anchors,
            "global_anchor_keep_mask": keep,
            "block_start": start,
        }
        return model(
            **common,
            hidden_states_list=[features],
            preselected_anchor_positions=owned,
            preselected_anchor_keep_mask=active,
            cp_prepared=True,
            cp_aligned_target_hidden=aligned,
            cp_group=layout["group"],
            cp_layout=layout,
        )

    for rank in (0, 1):
        forward(rank)
    assert len(packets) == 2
    total_packet = sum(packets)
    monkeypatch.setattr(
        cp.dist, "all_reduce", lambda tensor, **kwargs: tensor.copy_(total_packet)
    )
    outputs = [forward(rank) for rank in (0, 1)]
    denominator = sum(result[5]["ce_weighted_token_count"] for result in outputs)
    actual = sum(result[0] for result in outputs) / denominator.clamp_min(1e-6)
    torch.testing.assert_close(actual, expected[0])
    actual.backward()
    expected[0].backward()
    params = dict(model.named_parameters())
    for name, ref in reference.named_parameters():
        if ref.grad is not None:
            torch.testing.assert_close(params[name].grad, ref.grad, msg=name)
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    torch.optim.SGD(reference.parameters(), lr=0.01).step()
    for name, ref in reference.named_parameters():
        torch.testing.assert_close(params[name], ref, msg=name)
