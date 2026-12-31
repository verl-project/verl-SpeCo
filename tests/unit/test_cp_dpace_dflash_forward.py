# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare DFlash D-PACE CE and LK on full and sharded blocks."""

from copy import deepcopy
from types import MethodType

import pytest
import torch

from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
from verl_speco.backends.target_hidden import gather_aligned_target_hidden
from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
from verl_speco.trainer import context_parallel_loss as cp


@pytest.mark.parametrize("empty_rank", ["none", "first", "all"])
@pytest.mark.parametrize("lk_type", ["alpha", "neg_log_overlap", "adaptive_hybrid"])
@pytest.mark.parametrize("invalid_target", ["none", "partial", "all"])
@pytest.mark.parametrize("position_weight", ["fixed_exp_decay", "dpace"])
def test_dflash_dpace_forward_matches_full_packed_batch(
    monkeypatch, empty_rank, lk_type, invalid_target, position_weight
):
    torch.manual_seed(44)
    config = DFlashConfig(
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
    )
    model = DFlashTrainingModel(
        DFlashDraftModel(config),
        block_size=2,
        num_anchors=4,
        ce_loss_alpha=1.0,
        lk_loss_alpha=0.4,
        lk_loss_type=lk_type,
        lk_chunk_size=1,
        per_position_loss_weight=position_weight,
    )
    reference = deepcopy(model)

    def draft_forward(self, *, noise_embedding, **kwargs):
        return noise_embedding

    model.draft_model.forward = MethodType(draft_forward, model.draft_model)
    reference.draft_model.forward = MethodType(draft_forward, reference.draft_model)
    tokens = torch.randint(0, 15, (1, 12))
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
    monkeypatch.setattr(
        cp.dist,
        "all_reduce",
        lambda tensor, **kwargs: packets.append(tensor.detach().clone()),
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    def forward(rank):
        start = rank * 2
        owned = anchors[:, start : start + 2]
        active = keep[:, start : start + 2]
        labels = owned.unsqueeze(-1) + torch.arange(2)
        aligned = gather_aligned_target_hidden(target, labels, active)
        layout = {
            "group": object(),
            "document_ids": docs,
            "global_anchor_positions": anchors,
            "global_anchor_keep_mask": keep,
            "block_start": start,
            "context_indices": torch.arange(rank * 6, (rank + 1) * 6).unsqueeze(0),
        }
        return model(
            **common,
            hidden_states_list=[features[:, rank * 6 : (rank + 1) * 6]],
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
