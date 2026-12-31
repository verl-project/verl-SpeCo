# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""D-PACE per-document reduction matches a full packed batch."""

import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl_speco.backends.dpace_loss import dpace_position_weights
from verl_speco.trainer import context_parallel_loss as cp


@pytest.mark.parametrize(
    "case", ["uneven", "empty_rank", "empty_document", "all_empty", "tiny_weights"]
)
def test_dpace_packed_one_collective_matches_full_loss_and_gradients(monkeypatch, case):
    anchors = torch.tensor([[1, 3, 6, 8]])
    docs = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]])
    keep = torch.ones_like(anchors, dtype=torch.bool)
    mask = torch.tensor(
        [[[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 1]]], dtype=torch.float32
    )
    if case == "empty_rank":
        mask[:, :2] = 0
    elif case == "empty_document":
        mask[:, 2:] = 0
    elif case == "all_empty":
        mask.zero_()
    # Include a non-finite CE row: the caller excludes it before weighting.
    if case == "uneven":
        mask[0, 1, 0] = 0
    ce = torch.tensor(
        [[[0.2, 0.5, 0.9], [0.7, 0.3, 0.4], [1.2, 0.2, 0.5], [0.6, 0.8, 1.1]]],
        requires_grad=True,
    )
    if case == "tiny_weights":
        ce = torch.full_like(ce, 30.0, requires_grad=True)
    lk = ce * 0.4 + 0.1
    lk_mask = mask.clone()
    lk_mask[0, 3, 0] = 0
    raw = dpace_position_weights(
        ce,
        mask,
        sequence_anchor_count=1,
        dpace_alpha=0.0 if case == "tiny_weights" else 0.5,
    )
    valid = mask.bool().any(dim=-1).flatten().float()
    ce_den = raw.sum(dim=-1).flatten()
    lk_den = (raw * lk_mask).sum(dim=-1).flatten()
    extras = torch.tensor([2.0, 5.0])
    global_stats = torch.cat((valid, ce_den, lk_den, extras))
    calls = []

    def reduce(tensor, **kwargs):
        calls.append(1)
        tensor.copy_(global_stats)

    monkeypatch.setattr(cp.dist, "all_reduce", reduce)
    pieces = []
    local_den = []
    for start in (0, 2):
        selection = slice(start, start + 2)
        layout = {
            "group": object(),
            "global_anchor_positions": anchors,
            "global_anchor_keep_mask": keep,
            "document_ids": docs,
            "block_start": start,
        }
        scale, totals = cp.cp_dpace_totals(
            layout,
            valid[selection].bool(),
            (ce_den[selection], lk_den[selection]),
            (extras[0] / 2, extras[1] / 2),
        )
        local_ce = (ce[:, selection] * raw[:, selection] * scale.view(1, -1, 1)).sum()
        local_lk = (
            lk[:, selection]
            * raw[:, selection]
            * lk_mask[:, selection]
            * scale.view(1, -1, 1)
        ).sum()
        local_den.append((ce_den[selection] * scale).sum())
        training_den = torch.where(totals[0] > 0, totals[0], torch.ones_like(totals[0]))
        pieces.append(
            cp.cp_loss_sum(
                (local_ce, local_lk),
                (local_den[-1], lk_den[selection].sum()),
                (1.0, 0.6),
                layout["group"],
                totals=totals[:2],
            )
            / training_den
        )
        torch.testing.assert_close(totals[2:], extras)
    counts = torch.tensor(
        [valid[:2].sum(), valid[:2].sum(), valid[2:].sum(), valid[2:].sum()]
    ).clamp_min(1)
    full_weights = raw / counts.view(1, -1, 1)
    expected = (ce * full_weights).sum() / full_weights.sum().clamp_min(1e-6) + 0.6 * (
        lk * full_weights * lk_mask
    ).sum() / (full_weights * lk_mask).sum().clamp_min(1e-6)
    actual = sum(pieces)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(sum(local_den), full_weights.sum())
    actual_grad = torch.autograd.grad(actual, ce, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, ce)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert len(calls) == 2  # one collective per simulated rank


def _distributed_dpace_worker(rank, store_path):
    dist.init_process_group(
        "gloo", init_method=Path(store_path).as_uri(), rank=rank, world_size=2
    )
    try:
        layout = {
            "group": dist.group.WORLD,
            "global_anchor_positions": torch.tensor([[1, 3, 6, 8]]),
            "global_anchor_keep_mask": torch.ones((1, 4), dtype=torch.bool),
            "document_ids": torch.tensor([[0] * 5 + [1] * 5]),
            "block_start": rank * 2,
        }
        valid = (torch.tensor([True, False]), torch.tensor([True, True]))[rank]
        ce_den = (torch.tensor([2.0, 0.0]), torch.tensor([3.0, 4.0]))[rank]
        lk_den = (torch.tensor([1.0, 0.0]), torch.tensor([2.0, 2.0]))[rank]
        scale, totals = cp.cp_dpace_totals(
            layout, valid, (ce_den, lk_den), (torch.tensor(2.0 + rank),)
        )
        torch.testing.assert_close(
            scale, (torch.tensor([1.0, 1.0]), torch.tensor([0.5, 0.5]))[rank]
        )
        torch.testing.assert_close(totals, torch.tensor([5.5, 3.0, 5.0]))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32" or not dist.is_gloo_available(),
    reason="requires Gloo on Linux",
)
def test_dpace_reduces_one_packet_across_two_ranks(tmp_path):
    mp.spawn(
        _distributed_dpace_worker, args=(str(tmp_path / "store"),), nprocs=2, join=True
    )
