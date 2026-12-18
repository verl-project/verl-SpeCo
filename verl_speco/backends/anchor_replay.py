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

The trace plan has the same shape produced by
``verl_speco.backends.drafter_opd.preprocess_trace``: a dense
``[window, 3]`` tensor of ``[accepted, visible, is_reject]`` with ``-1`` at
positions where no verification occurred. Its indices are already mapped into
the cropped training window; anchors outside that window are absent from the
plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch

from verl_speco.backends.drafter_opd import preprocess_trace
from verl_speco.integration.verify_trace import TRACE_KEY

_PLANNERS = ("trace", "mixed", "random")
_MISSING_POLICIES = ("error", "uniform", "skip_sample")


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


@dataclass(frozen=True)
class RarConfig:
    """Anchor-replay policy.

    ``planner``:
      - ``trace``: sample anchors exclusively from recorded rollout anchors.
      - ``mixed``: ``ceil(num_anchors * random_ratio)`` random anchors plus the
        rest from recorded rollout anchors.
      - ``random``: keep the uniform sampler output (naive baseline).

    ``missing_trace_policy`` controls rows without a usable trace:
      - ``error`` (default): fail closed.
      - ``uniform``: fall back to the uniform sampler for that row.
      - ``skip_sample``: drop the row's anchors (keep all False).
    """

    planner: str = "trace"
    random_ratio: float = 0.0
    missing_trace_policy: str = "error"

    def __post_init__(self) -> None:
        planner = str(self.planner).lower()
        policy = str(self.missing_trace_policy).lower()
        if planner not in _PLANNERS:
            raise ValueError(
                f"rar.anchor_planner must be one of {_PLANNERS}, got {self.planner!r}"
            )
        if policy not in _MISSING_POLICIES:
            raise ValueError(
                "rar.missing_trace_policy must be one of "
                f"{_MISSING_POLICIES}, got {self.missing_trace_policy!r}"
            )
        ratio = float(self.random_ratio)
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError(
                f"rar.random_anchor_ratio must be in [0, 1], got {self.random_ratio!r}"
            )
        object.__setattr__(self, "planner", planner)
        object.__setattr__(self, "missing_trace_policy", policy)
        object.__setattr__(self, "random_ratio", ratio)

    @classmethod
    def from_mapping(cls, cfg: Any) -> Optional["RarConfig"]:
        """Build from the ``training.rar`` block; returns None when disabled."""
        if not cfg:
            return None
        enabled = _cfg_get(cfg, "enable", False)
        if not enabled:
            return None
        return cls(
            planner=_cfg_get(cfg, "anchor_planner", "trace"),
            random_ratio=_cfg_get(cfg, "random_anchor_ratio", 0.0),
            missing_trace_policy=_cfg_get(cfg, "missing_trace_policy", "error"),
        )


@dataclass(frozen=True)
class AnchorSelection:
    anchors: torch.Tensor  # [B, N] long
    keep: torch.Tensor  # [B, N] bool
    accepted: torch.Tensor  # [B, N] long (-1 for uniform slots)
    visible: torch.Tensor  # [B, N] long (-1 for uniform slots)
    reject: torch.Tensor  # [B, N] bool
    missing_rows: int = 0  # rows with no usable trace (honored by policy)
    skipped_rows: int = 0  # rows dropped via skip_sample


def build_trace_plan(
    item: dict,
    *,
    start: int,
    end: int,
    layout: str,
    capacity: int,
    device: torch.device,
    aligned_next_tokens: bool = False,
    allow_missing: bool = False,
) -> Optional[torch.Tensor]:
    """Return the dense trace plan for one item, or None when allowed missing.

    A *malformed* trace always raises (``validate_verify_trace`` fail-closed);
    only a fully absent trace is downgraded to None when ``allow_missing``.
    """
    if item.get(TRACE_KEY) is None:
        if allow_missing:
            return None
        raise ValueError(
            "RAR requires a captured verification trace, but none was found. "
            "Check vLLM scheduler capture (training.rar.capture_verify_trace) "
            "and agent-loop trace transport."
        )
    return preprocess_trace(
        item,
        start=start,
        end=end,
        layout=layout,
        capacity=capacity,
        device=device,
        aligned_next_tokens=aligned_next_tokens,
    )


def _random_count(planner: str, budget: int, ratio: float) -> int:
    if planner == "random":
        return budget
    if planner == "trace":
        return 0
    return min(budget, int(math.ceil(budget * ratio)))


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
    cfg: RarConfig,
    seq_len: Optional[int] = None,
) -> AnchorSelection:
    """Override uniform anchors with recorded rollout anchors.

    ``anchors``/``keep`` are the uniform sampler output ``[B, N]``.
    ``trace_plan`` is ``[B, seq, 3]`` or None. The returned anchors keep the
    same ``[B, N]`` budget; unused slots have ``keep=False``. When a row has
    fewer usable trace anchors than its quota, the remaining slots stay unused;
    RAR never backfills them with uniform anchors.
    """
    if anchors.ndim != 2 or keep.shape != anchors.shape:
        raise ValueError("RAR anchors and keep mask must both be [B, num_anchors]")
    if anchors.dtype != torch.long or keep.dtype != torch.bool:
        raise ValueError("RAR anchors must be long and the keep mask must be bool")
    if anchors.device != keep.device:
        raise ValueError("RAR anchors and keep mask must share a device")
    bsz, budget = anchors.shape
    if budget <= 0:
        raise ValueError("RAR requires at least one anchor per sample")
    device = anchors.device
    result = anchors.clone()
    result_keep = keep.clone()
    accepted = torch.full((bsz, budget), -1, dtype=torch.long, device=device)
    visible = torch.full((bsz, budget), -1, dtype=torch.long, device=device)
    reject = torch.zeros((bsz, budget), dtype=torch.bool, device=device)

    if cfg.planner == "random":
        # Naive baseline: keep the uniform sampler output unchanged.
        _validate_selected_anchors(result, result_keep, seq_len=seq_len)
        return AnchorSelection(
            anchors=result,
            keep=result_keep,
            accepted=accepted,
            visible=visible,
            reject=reject,
        )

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
        has_trace = (trace_plan[..., 1] > 0).any(dim=1)
    else:
        has_trace = torch.zeros(bsz, dtype=torch.bool, device=device)

    if seq_len is None:
        seq_len = trace_width
    random_count = _random_count(cfg.planner, budget, cfg.random_ratio)
    missing_rows = 0
    skipped_rows = 0
    has_trace_list = has_trace.tolist()

    for row in range(bsz):
        if not has_trace_list[row]:
            missing_rows += 1
            policy = cfg.missing_trace_policy
            if policy == "error":
                raise ValueError(
                    "RAR: a participating sample has no usable verification "
                    "trace; set training.rar.missing_trace_policy to "
                    "'uniform' or 'skip_sample' to tolerate it"
                )
            if policy == "skip_sample":
                skipped_rows += 1
                result_keep[row] = False
            # policy == "uniform": keep the uniform sampler output unchanged.
            continue

        if trace_plan is None:
            raise ValueError("RAR trace plan is missing for a row marked as traced")
        trace_row = trace_plan[row]  # [seq, 3]
        # Random quota: draw uniformly from the valid uniform-sampler slots.
        valid_slots = torch.nonzero(keep[row], as_tuple=True)[0]
        rn = min(random_count, int(valid_slots.numel()))
        result_keep[row] = False
        if rn > 0:
            perm = torch.randperm(valid_slots.numel(), device=device)[:rn]
            random_slots = valid_slots[perm]
            result[row, :rn] = anchors[row, random_slots]
            result_keep[row, :rn] = True

        # Trace quota: sample from recorded anchors (visible > 0), excluding
        # positions already used by the random quota to keep anchors unique.
        candidates = torch.nonzero(trace_row[:, 1] > 0, as_tuple=True)[0]
        if rn > 0 and candidates.numel() > 0:
            # Exclude positions already used by the random quota (device-agnostic;
            # avoids torch.isin for NPU runtime compatibility).
            used = torch.zeros(trace_row.size(0), dtype=torch.bool, device=device)
            used[result[row, :rn]] = True
            candidates = candidates[~used[candidates]]
        trace_slots = budget - random_count
        if trace_slots > 0 and candidates.numel() > 0:
            perm = torch.randperm(candidates.numel(), device=device)[:trace_slots]
            selected = candidates[perm]
            count = int(selected.numel())
            start = rn
            slots = slice(start, start + count)
            result[row, slots] = selected
            result_keep[row, slots] = True
            accepted[row, slots] = trace_row[selected, 0]
            visible[row, slots] = trace_row[selected, 1]
            reject[row, slots] = trace_row[selected, 2].bool()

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
    "RarConfig",
    "build_trace_plan",
    "select_replay_anchors",
]
