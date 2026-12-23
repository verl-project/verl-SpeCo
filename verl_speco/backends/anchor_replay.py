# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Rollout Anchor Replay (RAR) anchor selection for block drafters.

RAR samples drafter training anchors from the draft-block anchors recorded
during rollout (the L1 verification trace) instead of uniformly over the
sequence. It changes only the anchor *distribution*; the training loss is
unchanged (this is what separates RAR from the Draft-OPD objective).

Trace preprocessing and the core planner are shared with Draft-OPD
(``preprocess_trace`` / ``plan_trace_anchors``). This module keeps only the
RAR-specific missing-trace policy, input validation and diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from verl_speco.backends.drafter_opd import plan_trace_anchors


@dataclass(frozen=True)
class AnchorSelection:
    anchors: torch.Tensor  # [B, N] long
    keep: torch.Tensor  # [B, N] bool
    accepted: torch.Tensor  # [B, N] long (-1 for uniform slots)
    visible: torch.Tensor  # [B, N] long (-1 for uniform slots)
    reject: torch.Tensor  # [B, N] bool
    missing_rows: int = 0  # rows with no usable trace (honored by policy)
    skipped_rows: int = 0  # rows dropped via skip_sample


def _validate_selected_anchors(
    anchors: torch.Tensor,
    keep: torch.Tensor,
    *,
    seq_len: Optional[int],
) -> None:
    """Fail closed on anchors the DSpark label builder cannot consume."""
    if seq_len is None:
        return
    active = keep
    if bool((active & ((anchors < 0) | (anchors >= seq_len))).any()):
        raise ValueError(
            f"RAR selected an anchor outside the [0, {seq_len}) training window"
        )
    ordered = torch.where(active, anchors, -1).sort(dim=1).values
    if ordered.size(1) > 1 and bool(
        ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
    ):
        raise ValueError("RAR anchors must be unique within a row")


def select_replay_anchors(
    *,
    anchors: torch.Tensor,
    keep: torch.Tensor,
    trace_plan: Optional[torch.Tensor],
    feedback=None,
    cfg=None,
    seq_len: Optional[int] = None,
    candidate_mask: Optional[torch.Tensor] = None,
) -> AnchorSelection:
    """Override uniform anchors with recorded rollout anchors.

    ``anchors``/``keep`` are the uniform sampler output ``[B, N]``.
    ``trace_plan`` is ``[B, seq, 3]`` or None. The returned anchors keep the
    same ``[B, N]`` budget; unused slots have ``keep=False``. When a row has
    fewer usable trace anchors than its quota, the remaining slots stay unused;
    RAR never backfills them with uniform anchors.

    ``candidate_mask`` optionally restricts trace candidates by position, e.g.
    to drop anchors whose first DSpark label is masked before sampling.
    """
    if anchors.ndim != 2 or keep.shape != anchors.shape:
        raise ValueError("RAR anchors and keep mask must both be [B, num_anchors]")
    if anchors.dtype != torch.long or keep.dtype != torch.bool:
        raise ValueError("RAR anchors must be long and the keep mask must be bool")
    if anchors.device != keep.device:
        raise ValueError("RAR anchors and keep mask must share a device")
    if feedback is None:
        feedback = cfg
    if feedback is None:
        raise ValueError("RAR requires a resolved rollout_feedback config")
    bsz, budget = anchors.shape
    if budget <= 0:
        raise ValueError("RAR requires at least one anchor per sample")
    device = anchors.device
    planner = feedback.anchor_planner
    random_ratio = feedback.random_anchor_ratio
    if planner == "random":
        # Naive baseline: keep the uniform sampler output unchanged.
        _validate_selected_anchors(anchors, keep, seq_len=seq_len)
        return AnchorSelection(
            anchors=anchors.clone(),
            keep=keep.clone(),
            accepted=torch.full_like(anchors, -1),
            visible=torch.full_like(anchors, -1),
            reject=torch.zeros_like(keep),
        )

    trace_for_plan = trace_plan
    trace_width: Optional[int] = None
    if trace_plan is not None:
        if trace_plan.ndim != 3 or trace_plan.size(0) != bsz or trace_plan.size(2) != 3:
            raise ValueError("RAR trace plan must be [B, seq, 3]")
        if trace_plan.device != device:
            raise ValueError("RAR trace plan must share the anchors' device")
        trace_width = int(trace_plan.size(1))
        if seq_len is not None and trace_width != seq_len:
            raise ValueError(
                "RAR trace plan width must match the training sequence: "
                f"trace={trace_width}, sequence={seq_len}"
            )
        if candidate_mask is not None:
            if (
                candidate_mask.shape != (bsz, trace_width)
                or candidate_mask.dtype != torch.bool
                or candidate_mask.device != device
            ):
                raise ValueError(
                    "RAR candidate mask must be bool [B, trace_width] on the anchors' device"
                )
            trace_for_plan = trace_plan.clone()
            trace_for_plan[..., 1] = trace_for_plan[..., 1].masked_fill(
                ~candidate_mask, -1
            )
    elif candidate_mask is not None:
        raise ValueError("RAR candidate mask requires a trace plan")

    if seq_len is None:
        seq_len = trace_width
    if trace_for_plan is not None:
        has_trace = (trace_for_plan[..., 1] > 0).any(dim=1)
    else:
        has_trace = torch.zeros(bsz, dtype=torch.bool, device=device)

    policy = feedback.missing_trace_policy
    if policy == "error" and not bool(has_trace.all()):
        raise ValueError(
            "RAR: a participating sample has no usable verification trace; set "
            "rollout_feedback.missing_trace_policy to 'uniform' or 'skip_sample' "
            "to tolerate it"
        )
    if trace_for_plan is None:
        # No trace at all: only valid when the policy tolerates missing rows.
        result = anchors.clone()
        result_keep = keep.clone()
        accepted = torch.full_like(anchors, -1)
        visible = torch.full_like(anchors, -1)
        reject = torch.zeros_like(keep)
        missing_rows = bsz
        skipped_rows = bsz if policy == "skip_sample" else 0
        if policy == "skip_sample":
            result_keep[~has_trace] = False
        _validate_selected_anchors(result, result_keep, seq_len=seq_len)
        return AnchorSelection(
            anchors=result,
            keep=result_keep,
            accepted=accepted,
            visible=visible,
            reject=reject,
            missing_rows=missing_rows,
            skipped_rows=skipped_rows,
        )

    result, result_keep, accepted, visible, reject = plan_trace_anchors(
        anchors,
        keep,
        trace_for_plan,
        planner=planner,
        random_ratio=random_ratio,
        rows=has_trace,
    )
    if policy == "skip_sample":
        result_keep = result_keep.clone()
        result_keep[~has_trace] = False
    missing_rows = int((~has_trace).sum())
    skipped_rows = missing_rows if policy == "skip_sample" else 0
    _validate_selected_anchors(result, result_keep, seq_len=seq_len)
    return AnchorSelection(
        anchors=result,
        keep=result_keep,
        accepted=accepted,
        visible=visible,
        reject=reject,
        missing_rows=missing_rows,
        skipped_rows=skipped_rows,
    )


__all__ = [
    "AnchorSelection",
    "select_replay_anchors",
]
