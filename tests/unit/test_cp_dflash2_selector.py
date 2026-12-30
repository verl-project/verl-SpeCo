# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare DFlash2 CE and selector loss on full and sharded blocks."""

from copy import deepcopy
from types import MethodType

import pytest
import torch

from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
from verl_speco.backends.target_hidden import gather_aligned_target_hidden
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
from verl_speco.trainer import context_parallel_loss as cp


def test_dflash2_rejects_vat_weighting():
    with pytest.raises(ValueError, match="DFlash2 does not yet support VAT"):
        DFlash2TrainingModel(per_position_loss_weight="vat")


@pytest.mark.parametrize("coverage", ["normal", "full", "none", "uneven"])
@pytest.mark.parametrize("empty_rank", ["none", "first", "all"])
@pytest.mark.parametrize("tiny_weight", [False, True])
@pytest.mark.parametrize("position_weight", ["fixed_exp_decay", "dpace"])
@pytest.mark.parametrize("lk_type", ["none", "alpha", "adaptive_hybrid"])
@pytest.mark.parametrize("invalid_target", ["none", "partial", "all"])
@pytest.mark.parametrize("raw_target", [False, True])
def test_dflash2_selector_matches_full_batch(
    monkeypatch,
    coverage,
    empty_rank,
    tiny_weight,
    position_weight,
    lk_type,
    invalid_target,
    raw_target,
    selector_weight=0.7,
):
    torch.manual_seed(52)
    config = DFlash2Config(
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
        block_size=2,
        conv_group_size=4,
        selector_rank=4,
        selector_top_k=16 if coverage == "full" else (4 if coverage == "normal" else 2),
    )
    model = DFlash2TrainingModel(
        DFlash2DraftModel(config),
        block_size=2,
        num_anchors=4,
        selector_loss_weight=selector_weight,
        per_position_loss_weight=position_weight,
        lk_loss_alpha=0.4 if lk_type != "none" else 0.0,
        lk_loss_type=lk_type if lk_type != "none" else "alpha",
        lk_chunk_size=1,
        verifier_norm=torch.nn.LayerNorm(8) if raw_target else None,
        front_position_count=1 if tiny_weight else 0,
        front_position_weight=1e-8 if tiny_weight else 1.0,
    )
    reference = deepcopy(model)

    # Keep the real DFlash2 convolutions and selector; replace only attention
    # so this CPU test isolates loss aggregation from distributed exchange.
    def attention(self, draft_hidden, **kwargs):
        return self.o_proj(self.q_proj(draft_hidden))

    for current in (model, reference):
        layer = current.draft_model.layers[0].self_attn
        layer.forward = MethodType(attention, layer)

    tokens = torch.randint(0, 15, (1, 12))
    features = torch.randn(1, 12, 8)
    target = torch.randn(1, 12, 8)
    if invalid_target == "partial":
        target[:, 3:5] = float("nan")
    elif invalid_target == "all":
        target.fill_(float("nan"))
    head = torch.randn(16, 8)
    if coverage in {"none", "uneven"}:
        head.zero_()
        candidates = torch.zeros(16).topk(2, sorted=False).indices.tolist()
        hit = candidates[0]
        miss = next(token for token in range(16) if token not in candidates)
        tokens.fill_(miss)
        if coverage == "uneven":
            tokens[0, 4] = hit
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
    if raw_target:
        common.update(
            target_hidden_is_raw=True, hidden_source="standalone_vllm_reference"
        )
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
        local_anchors = anchors[:, start : start + 2]
        local_keep = keep[:, start : start + 2]
        labels = local_anchors.unsqueeze(-1) + torch.arange(2)
        aligned = gather_aligned_target_hidden(target, labels, local_keep)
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
            preselected_anchor_positions=local_anchors,
            preselected_anchor_keep_mask=local_keep,
            cp_aligned_target_hidden=aligned,
            cp_prepared=True,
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
    if selector_weight > 0 and empty_rank == "none" and (not raw_target or invalid_target == "none"):
        if coverage == "full":
            assert all(result[5]["selector_coverage_count"] == 2 for result in outputs)
        elif coverage == "none":
            assert all(result[5]["selector_coverage_count"] == 0 for result in outputs)
        elif coverage == "uneven":
            assert outputs[0][5]["selector_coverage_count"] == 0
            assert outputs[1][5]["selector_coverage_count"] == 1
    denominator = sum(result[5]["ce_weighted_token_count"] for result in outputs)
    training_den = torch.where(
        denominator > 0, denominator, torch.ones_like(denominator)
    )
    actual = sum(result[0] for result in outputs) / training_den
    torch.testing.assert_close(actual, expected[0])
    actual.backward()
    expected[0].backward()
    params = dict(model.named_parameters())
    if (
        coverage == "full"
        and selector_weight > 0
        and empty_rank == "none"
        and not tiny_weight
        and (not raw_target or invalid_target == "none")
    ):
        assert (
            model.draft_model.candidate_selector.hidden_projection.weight.grad.abs().sum()
            > 0
        )
        assert model.draft_model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    for name, ref in reference.named_parameters():
        if ref.grad is not None:
            torch.testing.assert_close(params[name].grad, ref.grad, msg=name)
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    torch.optim.SGD(reference.parameters(), lr=0.01).step()
    for name, ref in reference.named_parameters():
        torch.testing.assert_close(params[name], ref, msg=name)


@pytest.mark.parametrize("position_weight", ["fixed_exp_decay", "dpace"])
@pytest.mark.parametrize("lk_type", ["alpha", "adaptive_hybrid"])
def test_dflash2_lk_without_selector(monkeypatch, position_weight, lk_type):
    test_dflash2_selector_matches_full_batch(
        monkeypatch, "normal", "none", False, position_weight, lk_type, "partial", False,
        selector_weight=0.0,
    )
