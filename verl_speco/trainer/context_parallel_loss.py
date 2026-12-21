# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Loss normalization for block-sharded context parallel batches."""

import torch
import torch.distributed as dist


def validate_cp_loss_model(model):
    """Restrict CP to the loss modes currently supported by the sharded path."""
    if getattr(model, "loss_mode", None) != "full_vocab":
        raise ValueError("CP currently requires full_vocab CE")
    if getattr(model, "per_position_loss_weight", None) != "fixed_exp_decay":
        raise ValueError("CP currently requires fixed_exp_decay loss weighting")
    if getattr(model, "lk_loss_alpha", 0) > 0 and getattr(model, "lk_loss_type", None) == "adaptive_hybrid":
        raise ValueError("CP does not yet support adaptive_hybrid LK")
    if getattr(model, "opd_objective", None) is not None:
        raise ValueError("CP does not yet support OPD")
    if getattr(model, "vat_objective", None) is not None:
        raise ValueError("CP does not yet support VAT")
    if getattr(model, "confidence_loss_enabled", False):
        raise ValueError("CP does not yet support confidence loss")
    if getattr(model, "selector_loss_weight", 0) > 0:
        raise ValueError("CP does not yet support DFlash2 selector loss")


def cp_loss_sum(sums, denominators, coefficients, group):
    """Return the local differentiable numerator for the global token mean."""
    if group is None:
        raise ValueError("Context parallel loss requires a process group")
    totals = torch.stack([value.detach().float() for value in denominators])
    dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=group)
    return totals[0] * sum(
        coefficient * numerator / denominator.clamp_min(1e-6)
        for numerator, denominator, coefficient in zip(
            sums, totals, coefficients, strict=True
        )
    )
