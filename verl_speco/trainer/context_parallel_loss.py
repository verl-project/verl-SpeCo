# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Loss normalization for block-sharded context parallel batches."""

import torch
import torch.distributed as dist


def validate_cp_loss_model(model):
    """Restrict CP to the loss modes currently supported by the sharded path."""
    if getattr(model, "loss_mode", None) != "full_vocab":
        raise ValueError("CP currently requires full_vocab CE")
    if getattr(model, "per_position_loss_weight", None) not in {
        "fixed_exp_decay",
        "dpace",
    }:
        raise ValueError(
            "CP currently requires fixed_exp_decay or dpace loss weighting"
        )
    if getattr(model, "opd_objective", None) is not None:
        raise ValueError("CP does not yet support OPD")
    if getattr(model, "vat_objective", None) is not None:
        raise ValueError("CP does not yet support VAT")
    if getattr(model, "response_window_sampling", False):
        raise ValueError("CP does not yet support response window sampling")


def cp_loss_sum(sums, denominators, coefficients, group, *, totals=None):
    """Return the local differentiable numerator for the global token mean."""
    if group is None:
        raise ValueError("Context parallel loss requires a process group")
    if totals is None:
        totals = torch.stack([value.detach().float() for value in denominators])
        dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=group)
    return totals[0] * sum(
        coefficient * numerator / denominator.clamp_min(1e-6)
        for numerator, denominator, coefficient in zip(
            sums, totals, coefficients, strict=True
        )
    )


def cp_reduce_totals(values, group):
    """Reduce detached loss statistics together."""
    totals = torch.stack([value.detach().float() for value in values])
    dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=group)
    return totals


def cp_dpace_totals(layout, local_valid, local_denominators, extra_denominators):
    """Reduce anchor counts and unnormalized denominators in one collective."""
    group = layout["group"]
    anchors = layout["global_anchor_positions"]
    keep = layout["global_anchor_keep_mask"]
    documents = layout["document_ids"]
    if anchors.ndim != 2 or anchors.shape[0] != 1 or documents is None:
        raise ValueError("CP D-PACE requires one packed row with document IDs")
    count = anchors.shape[1]
    start = layout["block_start"]
    width = local_valid.numel()
    if start < 0 or start + width > count:
        raise ValueError("CP D-PACE anchor range is invalid")
    stats = torch.zeros(
        (1 + len(local_denominators), count), device=anchors.device, dtype=torch.float32
    )
    stats[0, start : start + width] = local_valid.detach().float()
    for index, denominator in enumerate(local_denominators, 1):
        stats[index, start : start + width] = denominator.detach().float()
    extra = (
        torch.stack([v.detach().float() for v in extra_denominators])
        if extra_denominators
        else stats.new_empty(0)
    )
    packed = torch.cat((stats.flatten(), extra))
    dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=group)
    stats = packed[: stats.numel()].reshape_as(stats)
    docs = documents.gather(1, anchors.clamp(0, documents.shape[1] - 1)).flatten()
    same_doc = (
        (docs[:, None] == docs[None, :])
        & keep.flatten()[None, :]
        & (docs[:, None] >= 0)
    )
    doc_counts = (same_doc * stats[0].unsqueeze(0)).sum(dim=1).clamp_min(1)
    inverse = torch.where(
        keep.flatten() & (docs >= 0),
        doc_counts.reciprocal(),
        torch.zeros_like(doc_counts),
    )
    totals = (stats[1:] * inverse).sum(dim=1)
    return inverse[start : start + width], torch.cat((totals, packed[stats.numel() :]))


def cp_dpace_block_sums(
    base_loss_mask, active_mask, finite_loss, active_weights, active_loss
):
    """Return valid anchors and unnormalized CE sums and weights per block."""
    blocks = base_loss_mask.numel() // base_loss_mask.shape[-1]
    indices = active_mask.nonzero(as_tuple=True)[0] // base_loss_mask.shape[-1]
    valid = torch.zeros_like(base_loss_mask, dtype=torch.bool).reshape(-1)
    valid[active_mask] = finite_loss
    denominator = active_weights.new_zeros(blocks).scatter_add(
        0, indices, active_weights
    )
    numerator = active_weights.new_zeros(blocks).scatter_add(
        0, indices, active_loss * active_weights
    )
    return (
        valid.view(-1, base_loss_mask.shape[-1]).any(dim=-1),
        numerator,
        denominator,
        indices,
    )
