# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Trace anchors and first-rejection objectives shared by DFlash and DSpark."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from verl_speco.integration.verify_trace import TRACE_KEY, validate_verify_trace


def preprocess_trace(
    item,
    *,
    start,
    end,
    layout,
    capacity,
    device,
    aligned_next_tokens=False,
    allow_missing=False,
):
    """Map an item's verification trace to ``[end - start, 3]`` window rows.

    Rows hold ``[accepted, visible, rejected]`` at verified anchors and ``-1``
    elsewhere. With ``allow_missing`` an absent trace yields an all ``-1`` plan;
    a malformed trace always fails.
    """
    trace = item.get(TRACE_KEY)
    plan = torch.full((end - start, 3), -1, dtype=torch.long, device=device)
    if trace is None:
        if allow_missing:
            return plan
        raise ValueError(
            "Trace-consuming objective requires a captured verification trace"
        )
    origin = (
        int(item.get("_verl_feature_start", item.get("feature_start", 0)))
        + start
        - trace.get("token_offset", 0)
    )
    turns = trace["turns"] if "turns" in trace else [trace]
    last_end = -1
    for turn in turns:
        validate_verify_trace(turn, layout=layout, capacity=capacity)
        if turn["prompt_length"] < last_end:
            raise ValueError("Verification turn traces overlap")
        last_end = turn["prompt_length"] + turn["response_length"]
        for step in turn["steps"]:
            anchor = step["anchor"] - origin
            if step["drafts"] and step["commit"] and 0 <= anchor < end - start:
                visible = min(
                    step["commit"],
                    step["drafts"],
                    end - start - anchor - 1 + int(aligned_next_tokens),
                )
                plan[anchor] = torch.tensor(
                    [step["accepted"], visible, int(step["accepted"] < step["drafts"])],
                    device=device,
                )
    return plan


def plan_trace_anchors(anchors, keep, trace, *, planner, random_ratio, rows=None):
    """Fill a fixed ``[B, N]`` anchor budget from the sampler and the trace.

    ``mixed`` keeps ``ceil(N * random_ratio)`` uniformly chosen sampler anchors;
    ``trace`` and the rest of ``mixed`` sample verified anchors (``visible > 0``)
    without replacement and never repeat a random anchor. ``random`` returns
    the sampler output. Missing trace slots stay unused rather than backfilled.
    Rows where ``rows`` is False are returned unchanged and draw no randomness.
    Batched random priorities replace per-row permutations; exact seeded draws
    differ from the former planner, while sampling remains without replacement.

    Returns ``(anchors, keep, accepted, visible, reject)``; ``accepted`` and
    ``visible`` are ``-1`` outside trace slots.
    """
    bsz, budget = anchors.shape
    random_count = (
        budget
        if planner == "random"
        else 0
        if planner == "trace"
        else min(budget, math.ceil(budget * random_ratio))
    )
    result = anchors.clone()
    result_keep = keep.clone()
    accepted = torch.full_like(anchors, -1)
    visible = torch.full_like(anchors, -1)
    reject = torch.zeros_like(keep)
    if planner == "random":
        return result, result_keep, accepted, visible, reject
    if budget == 0:
        return result, result_keep, accepted, visible, reject
    # Compact selected rows once. No per-row nonzero(), Python loop or tolist()
    # is needed, and excluded rows never enter a random draw.
    selected_rows = (
        torch.arange(bsz, device=anchors.device)
        if rows is None
        else torch.nonzero(rows, as_tuple=True)[0]
    )
    active_anchors = anchors if rows is None else anchors.index_select(0, selected_rows)
    active_keep = keep if rows is None else keep.index_select(0, selected_rows)
    active_trace = trace if rows is None else trace.index_select(0, selected_rows)
    active_bsz, trace_len = active_trace.shape[:2]

    def sample(mask, count):
        count = min(count, mask.size(1))
        if count == 0:
            return torch.empty((active_bsz, 0), dtype=torch.long, device=anchors.device)
        priorities = torch.rand(mask.shape, device=anchors.device)
        return (
            priorities.masked_fill(~mask, float("inf"))
            .topk(count, dim=1, largest=False)
            .indices
        )

    random_slots = sample(active_keep, random_count)
    random_valid = active_keep.gather(1, random_slots)
    taken = active_anchors.gather(1, random_slots)
    random_counts = random_valid.sum(1, keepdim=True)
    candidates = active_trace[:, :, 1] > 0
    if trace_len and random_count:
        # Use an extra sentinel column for invalid/padded sampler coordinates.
        used = torch.zeros(
            (active_bsz, trace_len + 1), dtype=torch.bool, device=anchors.device
        )
        in_range = random_valid & (taken >= 0) & (taken < trace_len)
        used.scatter_(1, torch.where(in_range, taken, trace_len), True)
        candidates = candidates & ~used[:, :trace_len]
    trace_slots = sample(candidates, budget - random_count)
    trace_valid = candidates.gather(1, trace_slots)
    trace_counts = trace_valid.sum(1, keepdim=True)

    positions = torch.arange(budget, device=anchors.device).expand(active_bsz, -1)
    is_random = positions < random_counts
    is_trace = (positions >= random_counts) & (positions < random_counts + trace_counts)
    planned = active_anchors.clone()
    if random_count:
        random_indices = positions.clamp(max=random_count - 1)
        planned = torch.where(is_random, taken.gather(1, random_indices), planned)
    if trace_slots.size(1):
        trace_indices = (positions - random_counts).clamp(
            min=0, max=trace_slots.size(1) - 1
        )
        coordinates = trace_slots.gather(1, trace_indices)
        planned = torch.where(is_trace, coordinates, planned)
        metadata = active_trace.gather(1, coordinates.unsqueeze(-1).expand(-1, -1, 3))
        accepted[selected_rows] = torch.where(is_trace, metadata[:, :, 0], -1)
        visible[selected_rows] = torch.where(is_trace, metadata[:, :, 1], -1)
        reject[selected_rows] = is_trace & metadata[:, :, 2].bool()
    result[selected_rows] = planned
    result_keep[selected_rows] = is_random | is_trace
    return result, result_keep, accepted, visible, reject


class DraftOPDObjective(nn.Module):
    def __init__(
        self, config, *, layout, loss_mode, per_position_loss_weight, temperature=1.0
    ):
        """``config`` is a resolved ``RolloutFeedbackConfig`` with ``mode=opd``."""
        super().__init__()
        self.layout = layout
        self.temperature = float(temperature)
        self.planner = config.anchor_planner
        self.random_ratio = float(config.random_anchor_ratio)
        self.loss_type = config.opd_loss
        self.reject_weight = float(config.first_reject_weight)
        self.chunk_size = int(config.chunk_size)
        if self.planner not in {"random", "trace", "mixed"} or self.loss_type not in {
            "ce",
            "e2e_tv",
        }:
            raise ValueError("Invalid Draft-OPD anchor planner or loss")
        if (
            not 0 <= self.random_ratio <= 1
            or not math.isfinite(self.reject_weight)
            or self.reject_weight <= 0
            or self.chunk_size <= 0
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Invalid Draft-OPD ratio, rejection weight or chunk size")
        if loss_mode != "full_vocab" or per_position_loss_weight not in {
            "fixed_exp_decay",
            "vat",
        }:
            raise ValueError("Draft-OPD requires full_vocab and fixed_exp_decay or vat")

    def plan(self, anchors, keep, trace):
        if trace is None:
            raise ValueError("Draft-OPD requires preprocessed trace coordinates")
        result, result_keep, accepted, visible, reject = plan_trace_anchors(
            anchors,
            keep,
            trace,
            planner=self.planner,
            random_ratio=self.random_ratio,
        )
        # mask() leaves random blocks untruncated.
        visible = torch.where(accepted >= 0, visible, torch.iinfo(torch.long).max)
        return result, result_keep, accepted, visible, reject

    def mask(self, base_mask, visible):
        offset = int(self.layout == "dflash")
        j = torch.arange(base_mask.shape[-1], device=base_mask.device) - offset
        return base_mask * (j < visible.unsqueeze(-1))

    def weights(self, weights, accepted, reject, gamma=None):
        offset = int(self.layout == "dflash")
        j = torch.arange(weights.shape[-1], device=weights.device) - offset
        first = (j == accepted.unsqueeze(-1)) & reject.unsqueeze(-1)
        weights = weights * torch.where(first, self.reject_weight, 1.0)
        if gamma is not None and gamma > 0:
            decay = torch.exp(-j.clamp_min(0).float() / gamma)
            weights = weights * torch.where(accepted.unsqueeze(-1) < 0, decay, 1.0)
        return weights

    def _tv(self, logits, target_hidden, weight):
        with torch.no_grad():
            target_probs = F.softmax(
                F.linear(target_hidden, weight).float() / self.temperature, -1
            )
        draft_probs = F.softmax(logits.float() / self.temperature, -1)
        return (target_probs - draft_probs).abs().sum(-1) * 0.5

    def forward(
        self,
        logits,
        target_hidden,
        weight,
        base_mask,
        active_mask,
        *,
        position_weights,
    ):
        if target_hidden is None:
            raise ValueError("Draft-OPD E2E TV requires final target hidden states")
        tv = torch.zeros_like(base_mask)
        terms = []
        for start in range(0, logits.shape[0], self.chunk_size):
            terms.append(
                checkpoint(
                    self._tv,
                    logits[start : start + self.chunk_size],
                    target_hidden[start : start + self.chunk_size],
                    weight,
                    use_reentrant=False,
                )
            )
        if terms:
            tv.reshape(-1)[active_mask] = torch.cat(terms)
        offset = int(self.layout == "dflash")
        valid = base_mask[..., offset:].bool().long().cumprod(-1)
        survival = (1.0 - tv[..., offset:]).clamp(0, 1).cumprod(-1) * valid
        counts = valid.sum(-1)
        blocks = counts > 0
        # Weight prefix failures, not the TV probabilities inside the product.
        # Keep the count denominator so a single first rejection is amplified too.
        failures = (valid - survival) * position_weights[..., offset:]
        losses = failures.sum(-1) / counts.clamp_min(1)
        return (losses * blocks).sum() / blocks.sum().clamp_min(1) + logits[:0].sum()

    def metrics(self, loss, accepted, base_mask):
        valid = base_mask.bool().any(-1)
        traced = valid & (accepted >= 0)
        return {
            "opd/batch_count": loss.new_tensor(1.0),
            "opd/loss": loss.detach(),
            "opd/trace_blocks": traced.sum().float(),
            "opd/random_blocks": (valid & ~traced).sum().float(),
            "opd/visible_tokens": base_mask.sum().detach(),
        }
