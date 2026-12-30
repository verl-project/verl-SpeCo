# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Forward-backward unified chunked LM-head + joint CE/TV/Confidence loss for DSpark.

Why this exists:
  In standard DSpark training, ``active_logits = F.linear(active_hidden, lm_head)
  + markov_w2(markov_in)`` materializes the full ``[N_active, V]`` BF16 tensor
  (1.24-2.48 GiB for Qwen3 V=151,936), and chunked ``fused_total_variation`` still
  retains every chunk's ``target_logits`` in autograd until ``backward()`` finishes
  while scanning the full vocabulary separately for CE forward, TV forward, argmax,
  greedy FP32 softmax, CE backward, TV backward, and gradient addition.

This module fuses all vocabulary-sized projections, losses, greedy/probabilistic
confidence targets, top-1 predictions, and backward projections into one chunk loop:
  1. Per chunk ``[C, V]`` (default ``C=1024``, ~297 MiB in BF16):
     - ``draft_logits_c = active_hidden_c @ lm_head.T``
     - In-place ``draft_logits_c.addmm_(markov_in_c, markov_w2.T)`` (zero bias buffer)
     - Optional ``target_logits_c = target_hidden_c @ lm_head.T`` (under ``no_grad``)
     - Optional chunked ``top5`` count (before in-place gradient overwrite)
     - The joint kernel merges the weighted CE and TV derivatives in FP32
       and overwrites the draft logits. For FP16 with independent denominators,
       reuse target storage to defer the merge to FP32 vocabulary slices.
     - Back-project the combined gradient once:
       ``d_hidden[s:e] = d_logits_c @ lm_head``
       ``d_markov_in[s:e] = d_logits_c @ markov_w2``
       ``d_markov_w2 += d_logits_c.T @ markov_in_c``
     - Releases ``draft_logits_c`` / ``target_logits_c`` before the next chunk.
  2. Vocabulary scratch stays O(C * V) regardless of ``num_anchors``,
     and ``backward()`` simply scales the cached gradients by ``grad_output``.

When every active target projection is known finite, CE and TV use the same
valid rows, even if draft logits overflow. Otherwise mixed training first
determines both denominators using the same native projections and row stats.
The trainer hot path (``validate_labels=False``) performs zero D2H syncs.
Standalone calls default to ``validate_labels=True`` for one eager label-bounds check.
"""

# Triton kernels conventionally use uppercase constexpr names.
# ruff: noqa: N803, N806, PLR2004
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional

import torch
import torch.nn.functional as F

from verl_speco.ops.dspark_fused_loss import (
    MAX_FUSED_SIZE_NPU,
    _calculate_settings,
    fused_loss_capability,
)

try:
    import triton
    import triton.language as tl

    from verl_speco.ops.dspark_fused_loss import _online_stats
except ImportError:  # CPU-only development and eager fallback.
    triton = None
    tl = None
    _online_stats = None


MAX_FUSED_SIZE_NPU_FP32 = (
    MAX_FUSED_SIZE_NPU // 2
)  # 2048: avoid multi-buffer UB overflow for FP32 tiles
DEFAULT_FUSED_CHUNK_SIZE = 1024


def resolve_dspark_fused_chunked_loss_mode(
    raw: Any, *, key_name: str = "dspark_fused_chunked_loss"
) -> str:
    """Normalize an explicit value. Callers supply the backend default for missing keys."""
    mode = "false" if raw is None else str(raw).strip().lower()
    if mode not in {"auto", "true", "false"}:
        raise ValueError(f"{key_name} must be 'auto', 'true', or 'false', got {raw!r}")
    return mode


def resolve_dspark_fused_chunk_size(
    fused_chunk_size: Any, l1_chunk_size: Any = 0
) -> int:
    """Resolve effective token chunk size for fused chunked DSpark vocab loss.

    A positive ``fused_chunk_size`` takes precedence; otherwise ``0``/``None``
    falls back to a positive ``l1_chunk_size`` and finally
    ``DEFAULT_FUSED_CHUNK_SIZE`` (1024).
    """
    fused = max(int(fused_chunk_size or 0), 0)
    if fused > 0:
        return fused
    l1 = max(int(l1_chunk_size or 0), 0)
    return l1 if l1 > 0 else DEFAULT_FUSED_CHUNK_SIZE


def _calculate_joint_settings(
    n_cols: int,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> tuple[int, int]:
    """Select Triton tile size and warp count respecting Ascend 910B UB budget.

    ``_joint_ce_tv_conf_grad_kernel`` holds draft/target tiles and fused CE+TV
    intermediates simultaneously in a multi-buffered loop. On Ascend 910B
    (192 KiB UB, 96 KiB per double-buffer half), 16-bit logits fit at
    ``BLOCK_SIZE=4096`` (8 KiB/tile) while 32-bit logits double the GM I/O
    buffers and require ``BLOCK_SIZE=2048`` (same 8 KiB/tile I/O footprint and
    half the FP32 compute scratch) to avoid BiShengIR UB overflow.
    """
    max_size_npu = (
        MAX_FUSED_SIZE_NPU_FP32
        if (dtype is not None and dtype.itemsize >= 4)
        else MAX_FUSED_SIZE_NPU
    )
    return _calculate_settings(n_cols, device, max_size_npu=max_size_npu)


if triton is not None:

    @triton.jit
    def _joint_ce_tv_conf_grad_kernel(
        draft_ptr,  # [C, V] - read as draft_logits, overwritten IN-PLACE with grad if COMPUTE_GRAD
        target_ptr,  # [C, V], reused for TV only with MERGE_IN_TILE
        labels_ptr,  # [C] int64
        w_ce_ptr,  # [C] fp32
        w_tv_ptr,  # [C] fp32
        ce_out_ptr,  # [C] fp32
        tv_out_ptr,  # [C] fp32
        greedy_out_ptr,  # [C] fp32
        top1_out_ptr,  # [C] int64
        target_valid_out_ptr,  # [C] int32 (1 if target logits softmax stats are finite)
        n_cols,
        STATS_ONLY: tl.constexpr,
        MERGE_IN_TILE: tl.constexpr,
        HAS_TARGET: tl.constexpr,
        COMPUTE_GREEDY: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        HAS_CE_GRAD: tl.constexpr,
        HAS_TV_GRAD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        draft_row = draft_ptr + pid * n_cols
        label = tl.load(labels_ptr + pid).to(tl.int64)
        label_in_bounds = (label >= 0) & (label < n_cols)
        safe_label = tl.where(label_in_bounds, label, 0)
        n_cols_f = n_cols.to(tl.float32)

        # Pass 1a: draft online softmax stats.
        m_d, z_d, _ = _online_stats(draft_row, n_cols, BLOCK_SIZE, False)
        # Subtract the maximum first. Adding log(z) to a large common
        # offset can round it away, turning a uniform row into all ones.
        log_z_d = tl.log(z_d)
        label_logit = tl.load(draft_row + safe_label).cast(tl.float32)
        ce_val = tl.where(label_in_bounds, (m_d - label_logit) + log_z_d, float("nan"))
        tl.store(ce_out_ptr + pid, ce_val)

        # Finite check without relying on backend-specific isnan/isinf builtins.
        ce_finite = (ce_val == ce_val) & ((ce_val - ce_val) == 0.0)

        if COMPUTE_GRAD:
            if HAS_CE_GRAD:
                w_ce = tl.load(w_ce_ptr + pid).cast(tl.float32)
                w_ce = tl.where(ce_finite, w_ce, 0.0)
            else:
                w_ce = 0.0
            if HAS_TV_GRAD:
                w_tv = tl.load(w_tv_ptr + pid).cast(tl.float32)
                w_tv = tl.where(ce_finite, w_tv, 0.0)
            else:
                w_tv = 0.0
        else:
            w_ce = 0.0
            w_tv = 0.0

        if HAS_TARGET:
            target_row = target_ptr + pid * n_cols
            # Pass 1b: target online softmax stats.
            m_t, z_t, _ = _online_stats(target_row, n_cols, BLOCK_SIZE, False)
            log_z_t = tl.log(z_t)
            lse_t = m_t + log_z_t
            target_finite = (lse_t == lse_t) & ((lse_t - lse_t) == 0.0)
            tl.store(target_valid_out_ptr + pid, target_finite.to(tl.int32))
            if not STATS_ONLY:
                if COMPUTE_GRAD:
                    if HAS_TV_GRAD:
                        w_tv = tl.where(target_finite, w_tv, 0.0)

                # Pass 2: TV overlap, draft_small, AND exact first-occurrence argmax(draft).
                # Reduce argmax index in float32 (exact for all integers <= 2^24 = 16.7M)
                # so Ascend NPU lowers tl.min directly to hardware vcmin.
                overlap = 0.0
                draft_small = 0.0
                best_idx_f = n_cols_f
                for i in range(0, n_cols, BLOCK_SIZE):
                    offsets = i + tl.arange(0, BLOCK_SIZE)
                    mask = offsets < n_cols
                    x = tl.load(
                        draft_row + offsets, mask=mask, other=float("-inf")
                    ).cast(tl.float32)
                    # Consume x for argmax and dp before loading y to cut peak UB live range.
                    is_max = mask & (x == m_d)
                    tile_idx_f = tl.min(
                        tl.where(is_max, offsets.to(tl.float32), n_cols_f)
                    )
                    best_idx_f = tl.minimum(best_idx_f, tile_idx_f)
                    dp = tl.exp((x - m_d) - log_z_d)
                    y = tl.load(target_row + offsets, mask=mask, other=0.0).cast(
                        tl.float32
                    )
                    tp = tl.exp((y - m_t) - log_z_t)
                    overlap += tl.sum(tl.where(mask, tl.minimum(dp, tp), 0.0))
                    draft_small += tl.sum(tl.where(mask & (dp <= tp), dp, 0.0))

                best_idx = tl.where(best_idx_f < n_cols_f, best_idx_f.to(tl.int32), 0)
                tl.store(top1_out_ptr + pid, best_idx.to(tl.int64))
                tv_val = tl.where(ce_finite & target_finite, 1.0 - overlap, 0.0)
                tl.store(tv_out_ptr + pid, tv_val)

                if COMPUTE_GREEDY:
                    y_at_max = tl.load(target_row + best_idx.to(tl.int64)).cast(
                        tl.float32
                    )
                    greedy_val = tl.where(
                        ce_finite & target_finite,
                        tl.exp((y_at_max - m_t) - log_z_t),
                        0.0,
                    )
                    tl.store(greedy_out_ptr + pid, greedy_val)

                # Pass 3: write gradients in place after consuming both logits.
                if COMPUTE_GRAD:
                    target_idx = label.to(tl.int32)
                    if HAS_TV_GRAD:
                        has_tv_row = w_tv != 0.0
                        if HAS_CE_GRAD:
                            has_ce_row = w_ce != 0.0
                            no_grad_row = (w_ce == 0.0) & (w_tv == 0.0)
                        else:
                            no_grad_row = w_tv == 0.0
                        if no_grad_row:
                            for i in range(0, n_cols, BLOCK_SIZE):
                                offsets = i + tl.arange(0, BLOCK_SIZE)
                                mask = offsets < n_cols
                                tl.store(draft_row + offsets, 0.0, mask=mask)
                                if MERGE_IN_TILE:
                                    tl.store(target_row + offsets, 0.0, mask=mask)
                        else:
                            for i in range(0, n_cols, BLOCK_SIZE):
                                offsets = i + tl.arange(0, BLOCK_SIZE)
                                mask = offsets < n_cols
                                x = tl.load(
                                    draft_row + offsets, mask=mask, other=0.0
                                ).cast(tl.float32)
                                dp = tl.exp((x - m_d) - log_z_d)
                                if MERGE_IN_TILE:
                                    # Store draft CE grad before loading target tile so
                                    # ce_term and y/tp never overlap in Ascend UB.
                                    if HAS_CE_GRAD:
                                        g_ce = dp - (offsets == target_idx).to(
                                            tl.float32
                                        )
                                        ce_term = tl.where(has_ce_row, w_ce * g_ce, 0.0)
                                        tl.store(
                                            draft_row + offsets, ce_term, mask=mask
                                        )
                                    else:
                                        tl.store(draft_row + offsets, 0.0, mask=mask)
                                    y = tl.load(
                                        target_row + offsets, mask=mask, other=0.0
                                    ).cast(tl.float32)
                                    tp = tl.exp((y - m_t) - log_z_t)
                                    g_tv = -dp * (
                                        (dp <= tp).to(tl.float32) - draft_small
                                    )
                                    tv_term = tl.where(has_tv_row, w_tv * g_tv, 0.0)
                                    tl.store(target_row + offsets, tv_term, mask=mask)
                                else:
                                    # Compute TV grad first so y/tp die before ce_term
                                    # is materialized (saves 16 KiB peak UB at B=4096).
                                    y = tl.load(
                                        target_row + offsets, mask=mask, other=0.0
                                    ).cast(tl.float32)
                                    tp = tl.exp((y - m_t) - log_z_t)
                                    g_tv = -dp * (
                                        (dp <= tp).to(tl.float32) - draft_small
                                    )
                                    # Guard with tl.where so a non-finite target row (w_tv==0)
                                    # never produces 0.0 * NaN = NaN and corrupts ce_term.
                                    tv_term = tl.where(has_tv_row, w_tv * g_tv, 0.0)
                                    if HAS_CE_GRAD:
                                        g_ce = dp - (offsets == target_idx).to(
                                            tl.float32
                                        )
                                        ce_term = tl.where(has_ce_row, w_ce * g_ce, 0.0)
                                        tl.store(
                                            draft_row + offsets,
                                            ce_term + tv_term,
                                            mask=mask,
                                        )
                                    else:
                                        tl.store(
                                            draft_row + offsets, tv_term, mask=mask
                                        )
                    else:
                        if (not HAS_CE_GRAD) or (w_ce == 0.0):
                            for i in range(0, n_cols, BLOCK_SIZE):
                                offsets = i + tl.arange(0, BLOCK_SIZE)
                                mask = offsets < n_cols
                                tl.store(draft_row + offsets, 0.0, mask=mask)
                        else:
                            for i in range(0, n_cols, BLOCK_SIZE):
                                offsets = i + tl.arange(0, BLOCK_SIZE)
                                mask = offsets < n_cols
                                x = tl.load(
                                    draft_row + offsets, mask=mask, other=0.0
                                ).cast(tl.float32)
                                dp = tl.exp((x - m_d) - log_z_d)
                                g_ce = dp - (offsets == target_idx).to(tl.float32)
                                tl.store(draft_row + offsets, w_ce * g_ce, mask=mask)
        else:
            # CE-only path (no target logits).
            # Pass 2: find top1_pred AND write CE gradient in-place in ONE single pass!
            best_idx_f = n_cols_f
            target_idx = label.to(tl.int32)
            for i in range(0, n_cols, BLOCK_SIZE):
                offsets = i + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_cols
                x = tl.load(draft_row + offsets, mask=mask, other=float("-inf")).cast(
                    tl.float32
                )
                is_max = mask & (x == m_d)
                tile_idx_f = tl.min(tl.where(is_max, offsets.to(tl.float32), n_cols_f))
                best_idx_f = tl.minimum(best_idx_f, tile_idx_f)
                if COMPUTE_GRAD:
                    if (not HAS_CE_GRAD) or (w_ce == 0.0):
                        tl.store(draft_row + offsets, 0.0, mask=mask)
                    else:
                        dp = tl.exp((x - m_d) - log_z_d)
                        g_ce = dp - (offsets == target_idx).to(tl.float32)
                        tl.store(draft_row + offsets, w_ce * g_ce, mask=mask)
            best_idx = tl.where(best_idx_f < n_cols_f, best_idx_f.to(tl.int32), 0)
            tl.store(top1_out_ptr + pid, best_idx.to(tl.int64))


def _eager_joint_ce_tv_conf_grad(
    draft_logits_c: torch.Tensor,
    target_logits_c: Optional[torch.Tensor],
    labels_c: torch.Tensor,
    w_ce_c: torch.Tensor,
    w_tv_c: torch.Tensor,
    *,
    has_target: bool,
    compute_greedy: bool,
    compute_grad: bool,
    has_ce_grad: bool,
    has_tv_grad: bool,
    stats_only: bool = False,
    merge_in_tile: bool = False,
) -> tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
    Optional[torch.Tensor],
]:
    """Exact pure-PyTorch reference matching ``_joint_ce_tv_conf_grad_kernel``."""
    x = draft_logits_c.float()
    rows = x.size(0)
    vocab = int(x.size(-1))
    log_dp = F.log_softmax(x, dim=-1)
    label_ok = (labels_c >= 0) & (labels_c < vocab)
    safe_labels = torch.where(label_ok, labels_c, torch.zeros_like(labels_c))
    raw_ce = -log_dp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    ce_c = torch.where(label_ok, raw_ce, torch.full_like(raw_ce, float("nan")))
    if stats_only:
        assert target_logits_c is not None
        del log_dp
        target_valid = torch.isfinite(
            F.log_softmax(target_logits_c.float(), dim=-1).exp_()
        ).all(dim=-1)
        return ce_c, None, None, None, target_valid, None
    top1_c = x.argmax(dim=-1)
    ce_finite = torch.isfinite(ce_c)

    dp = log_dp.exp_() if (has_target or compute_grad) else None
    tv_c = torch.zeros(rows, device=x.device, dtype=torch.float32)
    greedy_c = torch.zeros(rows, device=x.device, dtype=torch.float32)
    target_valid_c = torch.zeros(rows, device=x.device, dtype=torch.bool)

    tp = None
    draft_small = None
    if has_target:
        assert target_logits_c is not None
        y = target_logits_c.float()
        # Use exp(log_softmax(y)) symmetrically with dp = exp(log_softmax(x)) so
        # identical distributions (x == y) produce identical dp == tp bit-for-bit
        # and exact zero TV subgradient (matching the Triton kernel).
        tp = F.log_softmax(y, dim=-1).exp_()
        target_valid_c = torch.isfinite(tp).all(dim=-1)
        assert dp is not None
        overlap = torch.minimum(dp, tp).sum(dim=-1)
        tv_c = torch.where(
            ce_finite & target_valid_c, 1.0 - overlap, torch.zeros_like(ce_c)
        )
        if compute_greedy:
            greedy_c = torch.where(
                ce_finite & target_valid_c,
                tp.gather(-1, top1_c.unsqueeze(-1)).squeeze(-1),
                torch.zeros_like(tv_c),
            )
        if compute_grad and has_tv_grad:
            below = dp <= tp
            draft_small = torch.where(below, dp, 0.0).sum(dim=-1, keepdim=True)

    grad_c: Optional[torch.Tensor] = None
    if compute_grad:
        assert dp is not None
        grad_fp32: Optional[torch.Tensor] = None
        if has_ce_grad:
            eff_w_ce = torch.where(ce_finite, w_ce_c.float(), torch.zeros_like(w_ce_c))
            g_ce = dp.clone()
            g_ce.scatter_add_(
                -1,
                safe_labels.unsqueeze(-1),
                torch.full((rows, 1), -1.0, device=x.device, dtype=torch.float32),
            )
            grad_fp32 = torch.where(
                (eff_w_ce != 0.0).unsqueeze(-1),
                g_ce.mul_(eff_w_ce.unsqueeze(-1)),
                0.0,
            )
            del g_ce
        if has_target and has_tv_grad:
            assert tp is not None and draft_small is not None
            eff_w_tv = torch.where(
                ce_finite & target_valid_c, w_tv_c.float(), torch.zeros_like(w_tv_c)
            )
            g_tv = (draft_small - below.float()).mul_(dp)
            tv_grad = torch.where(
                (eff_w_tv != 0.0).unsqueeze(-1),
                g_tv.mul_(eff_w_tv.unsqueeze(-1)),
                0.0,
            )
            if merge_in_tile:
                assert target_logits_c is not None
                target_logits_c.copy_(tv_grad)
            elif grad_fp32 is not None:
                grad_fp32.add_(tv_grad)
            else:
                grad_fp32 = tv_grad
        if grad_fp32 is None:
            grad_fp32 = torch.zeros_like(dp)
        grad_c = grad_fp32.to(dtype=draft_logits_c.dtype)

    return ce_c, tv_c, greedy_c, top1_c, target_valid_c, grad_c


def _run_chunk_joint_kernel(
    draft_logits_c: torch.Tensor,
    target_logits_c: Optional[torch.Tensor],
    labels_c: torch.Tensor,
    w_ce_c: torch.Tensor,
    w_tv_c: torch.Tensor,
    *,
    has_target: bool,
    compute_greedy: bool,
    compute_grad: bool,
    has_ce_grad: bool,
    has_tv_grad: bool,
    use_triton: bool,
    stats_only: bool,
    merge_in_tile: bool,
    outputs: tuple[torch.Tensor, ...],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Write row statistics directly to the final vectors. Return (draft_grad, tv_grad)."""
    if not use_triton:
        *stats, grad = _eager_joint_ce_tv_conf_grad(
            draft_logits_c,
            target_logits_c,
            labels_c,
            w_ce_c,
            w_tv_c,
            has_target=has_target,
            compute_greedy=compute_greedy,
            compute_grad=compute_grad,
            has_ce_grad=has_ce_grad,
            has_tv_grad=has_tv_grad,
            stats_only=stats_only,
            merge_in_tile=merge_in_tile,
        )

        for dst, src in zip(outputs, stats, strict=True):
            if src is not None:
                dst.copy_(src)
        return grad, (target_logits_c if (compute_grad and merge_in_tile) else None)

    assert triton is not None
    rows, vocab = draft_logits_c.shape
    device = draft_logits_c.device
    draft_flat = draft_logits_c.contiguous()
    target_flat = (
        target_logits_c.contiguous()
        if (has_target and target_logits_c is not None)
        else draft_flat
    )
    labels_flat = labels_c.contiguous()
    w_ce_flat = w_ce_c.float().contiguous()
    w_tv_flat = w_tv_c.float().contiguous()

    tile_dtype = (
        draft_flat.dtype
        if draft_flat.element_size() >= target_flat.element_size()
        else target_flat.dtype
    )
    block_size, num_warps = _calculate_joint_settings(vocab, device, dtype=tile_dtype)
    _joint_ce_tv_conf_grad_kernel[(rows,)](
        draft_flat,
        target_flat,
        labels_flat,
        w_ce_flat,
        w_tv_flat,
        *outputs,
        vocab,
        STATS_ONLY=stats_only,
        MERGE_IN_TILE=merge_in_tile,
        HAS_TARGET=has_target,
        COMPUTE_GREEDY=compute_greedy,
        COMPUTE_GRAD=compute_grad,
        HAS_CE_GRAD=has_ce_grad,
        HAS_TV_GRAD=has_tv_grad,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return (
        draft_flat if compute_grad else None,
        target_flat if (compute_grad and merge_in_tile) else None,
    )


def resolve_compute_dtype(
    device: torch.device, fallback_dtype: torch.dtype
) -> torch.dtype:
    """Resolve active autocast dtype safely across PyTorch / torch_npu versions."""
    if device.type in {"cuda", "npu", "cpu"}:
        enabled = False
        try:
            enabled = bool(torch.is_autocast_enabled(device.type))
        except TypeError:
            if device.type == "cuda":
                enabled = bool(torch.is_autocast_enabled())
            elif device.type == "cpu" and hasattr(torch, "is_autocast_cpu_enabled"):
                enabled = bool(torch.is_autocast_cpu_enabled())
            elif hasattr(torch, "npu") and hasattr(torch.npu, "is_autocast_enabled"):
                enabled = bool(torch.npu.is_autocast_enabled())
        if enabled:
            try:
                dt = torch.get_autocast_dtype(device.type)
            except (AttributeError, TypeError, RuntimeError):
                if device.type == "cpu" and hasattr(torch, "get_autocast_cpu_dtype"):
                    dt = torch.get_autocast_cpu_dtype()
                elif device.type == "cuda" and hasattr(torch, "get_autocast_gpu_dtype"):
                    dt = torch.get_autocast_gpu_dtype()
                elif (
                    device.type == "npu"
                    and hasattr(torch, "npu")
                    and hasattr(torch.npu, "get_autocast_dtype")
                ):
                    dt = torch.npu.get_autocast_dtype()
                else:
                    dt = torch.bfloat16
            if dt in {torch.float16, torch.bfloat16, torch.float32}:
                return dt
    if fallback_dtype in {torch.float16, torch.bfloat16, torch.float32}:
        return fallback_dtype
    return torch.bfloat16 if device.type in {"cuda", "npu"} else torch.float32


_resolve_compute_dtype = resolve_compute_dtype


class _ChunkedFusedVocabLossFn(torch.autograd.Function):
    """Forward-backward unified chunked LM-head + Markov + CE/TV/Conf loss.

    Computes all vocabulary-sized projections and gradients one chunk at a time
    during ``forward()``, caching only the compact non-vocabulary gradients
    (``d_hidden``, ``d_markov_in``, ``d_markov_w2``) for ``backward()``.
    """

    @staticmethod
    def forward(  # noqa: PLR0913
        ctx,
        active_hidden: torch.Tensor,
        markov_in: Optional[torch.Tensor],
        markov_w2_weight: Optional[torch.Tensor],
        lm_head_weight: torch.Tensor,
        active_target_hidden: Optional[torch.Tensor],
        ce_targets: torch.Tensor,
        active_weights: torch.Tensor,
        finite_target_hidden: Optional[torch.Tensor],
        ce_loss_alpha: float,
        l1_loss_alpha: float,
        has_target: bool,
        compute_greedy: bool,
        compute_top5: bool,
        chunk_size: int,
        use_triton: bool,
        compute_dtype: torch.dtype,
        grad_enabled: bool,
        check_overflow_ratio: bool,
    ):
        n_active = int(active_hidden.size(0))
        device = active_hidden.device
        has_markov = markov_in is not None and markov_w2_weight is not None
        has_ce_grad = bool(ce_loss_alpha > 0.0)
        has_tv_grad = bool(has_target and l1_loss_alpha > 0.0)
        # Note: PyTorch executes Function.forward under an implicit no_grad context,
        # so we rely on the caller's grad_enabled flag plus tensor requires_grad.
        needs_hidden_grad = bool(grad_enabled and active_hidden.requires_grad)
        needs_markov_in_grad = bool(
            grad_enabled
            and has_markov
            and markov_in is not None
            and markov_in.requires_grad
        )
        needs_markov_w2_grad = bool(
            grad_enabled
            and has_markov
            and markov_w2_weight is not None
            and markov_w2_weight.requires_grad
        )
        needs_any_grad = bool(
            (needs_hidden_grad or needs_markov_in_grad or needs_markov_w2_grad)
            and (has_ce_grad or has_tv_grad)
        )

        mixed = needs_any_grad and has_ce_grad and has_tv_grad
        preflight = mixed and check_overflow_ratio and n_active > 0
        weights = active_weights.float()
        fp16 = compute_dtype == torch.float16
        merge_in_tile = (
            fp16 and mixed and (preflight or finite_target_hidden is not None)
        )
        ce_alpha = float(ce_loss_alpha)
        tv_alpha = 2.0 * float(l1_loss_alpha)

        lm_w = lm_head_weight.detach().to(dtype=compute_dtype)
        mw2 = (
            markov_w2_weight.detach().to(dtype=compute_dtype)
            if (has_markov and markov_w2_weight is not None)
            else None
        )
        ce_per_token = torch.empty(n_active, device=device, dtype=torch.float32)
        tv_per_token = torch.zeros_like(ce_per_token)
        greedy_accept = torch.zeros_like(ce_per_token)
        top1_preds = torch.empty(n_active, device=device, dtype=torch.long)
        top5_correct = torch.zeros((), device=device, dtype=torch.float32)
        target_logits_valid = torch.zeros(
            n_active, device=device, dtype=torch.int32 if use_triton else torch.bool
        )
        outputs = (
            ce_per_token,
            tv_per_token,
            greedy_accept,
            top1_preds,
            target_logits_valid,
        )

        # FP16 needs FP32 outputs before GradScaler. Avoid software BF16
        # backward GEMMs in the CPU reference as well.
        wide_backproj = fp16 or (
            device.type == "cpu" and compute_dtype == torch.bfloat16
        )
        backproj_dtype = torch.float32 if wide_backproj else compute_dtype

        def row_buffer(source, needed):
            if not (needed and needs_any_grad):
                return None
            return torch.empty(
                (n_active, source.size(1)),
                device=device,
                dtype=backproj_dtype,
            )

        d_hidden = row_buffer(active_hidden, needs_hidden_grad)
        d_markov_in = row_buffer(markov_in, needs_markov_in_grad)
        d_w2 = (
            torch.zeros(mw2.shape, device=device, dtype=torch.float32)
            if (needs_markov_w2_grad and needs_any_grad and mw2 is not None)
            else None
        )
        step_chunk = max(1, int(chunk_size))
        vocab = lm_w.size(0)
        autocast_off = (
            torch.autocast(device_type=device.type, enabled=False)
            if device.type in {"cuda", "npu", "cpu"}
            else nullcontext()
        )

        def project(sl, *, count_top5):
            nonlocal top5_correct
            h = active_hidden[sl].detach().to(compute_dtype)
            draft = torch.mm(h, lm_w.t())
            mi = None
            if has_markov:
                mi = markov_in[sl].detach().to(compute_dtype)
                # In-place addmm_ in compute_dtype avoids a [C, V] bias buffer.
                # Rounding order can differ slightly from legacy F.linear + nn.Linear,
                # as can nn.Linear promotion with mixed dtypes outside autocast.
                draft.addmm_(mi, mw2.t())
            if count_top5:
                top_idx = draft.topk(min(5, vocab), dim=-1).indices
                top5_correct += top_idx.eq(ce_targets[sl, None]).any(-1).float().sum()
            target = None
            if has_target:
                th = active_target_hidden[sl].detach().to(compute_dtype)
                target = torch.mm(th, lm_w.t())
            return draft, target, mi

        def joint(sl, draft, target, ce_w, tv_w, *, stats_only):
            return _run_chunk_joint_kernel(
                draft,
                target,
                ce_targets[sl],
                ce_w[sl],
                tv_w[sl],
                has_target=has_target,
                compute_greedy=compute_greedy and not stats_only,
                compute_grad=needs_any_grad and not stats_only,
                has_ce_grad=has_ce_grad,
                has_tv_grad=has_tv_grad,
                use_triton=use_triton,
                stats_only=stats_only,
                merge_in_tile=merge_in_tile and not stats_only,
                outputs=tuple(out[sl] for out in outputs),
            )

        def backproject(dl, mi, sl, row_scale, tv):
            dh = d_hidden[sl] if d_hidden is not None else None
            dm = d_markov_in[sl] if d_markov_in is not None else None
            if d_w2 is not None:
                # 0 * NaN from an invalid draft row would poison the shared W2.
                safe_m = torch.where(torch.isfinite(ce_per_token[sl])[:, None], mi, 0.0)
            if not wide_backproj:
                if dh is not None:
                    torch.mm(dl, lm_w, out=dh)
                if dm is not None:
                    torch.mm(dl, mw2, out=dm)
                if d_w2 is not None:
                    if compute_dtype == torch.float32:
                        d_w2.addmm_(dl.t(), safe_m)
                    else:
                        d_w2.add_(torch.mm(dl.t(), safe_m))
                return

            if dh is not None:
                dh.zero_()
            if dm is not None:
                dm.zero_()
            if d_w2 is not None:
                safe_m = safe_m.float()
            # Limit both cast tiles together to the original slice budget.
            width = 8192 if tv is not None else 16384
            for vs in range(0, vocab, width):
                ve = min(vs + width, vocab)
                tile = dl[:, vs:ve].float()
                if tv is not None:
                    tile.mul_(ce_scale[sl, None])
                    tile.addcmul_(tv[:, vs:ve].float(), tv_scale[sl, None])
                elif row_scale is not None:
                    tile.mul_(row_scale[sl, None])
                if dh is not None:
                    dh.addmm_(tile, lm_w[vs:ve].float())
                if dm is not None:
                    dm.addmm_(tile, mw2[vs:ve].float())
                if d_w2 is not None:
                    d_w2[vs:ve].addmm_(tile.t(), safe_m)
                del tile

        with torch.no_grad(), autocast_off:
            starts = range(0, n_active, step_chunk)
            if preflight:
                # Only unbounded mixed inputs need both masks up front. Keep
                # the first chunk live for the main pass, including N <= C.
                for start in reversed(starts):
                    sl = slice(start, start + step_chunk)
                    draft, target, mi = project(
                        sl, count_top5=compute_top5 and start == 0
                    )
                    joint(sl, draft, target, weights, weights, stats_only=True)
                    if start:
                        del draft, target, mi
                valid = torch.isfinite(ce_per_token)
                valid_tv = valid & target_logits_valid.bool()
                if finite_target_hidden is not None:
                    valid_tv &= finite_target_hidden
                ce_rows = weights * valid
                tv_rows = weights * valid_tv
            elif mixed and finite_target_hidden is not None:
                # Explicit finite-projection opt-out with a supplied mask.
                # Preserve the independent denominators for masked targets,
                # including inputs that overflow on downcast to compute_dtype.
                valid = torch.isfinite(active_hidden.detach().to(compute_dtype)).all(-1)
                valid &= (ce_targets >= 0) & (ce_targets < vocab)
                if has_markov and markov_in is not None:
                    valid &= torch.isfinite(markov_in.detach().to(compute_dtype)).all(
                        -1
                    )
                ce_rows = weights * valid
                tv_rows = ce_rows * finite_target_hidden
            else:
                # Certified targets share the CE mask even when draft rows
                # overflow. Correct the common divisor after excluding them.
                ce_rows = tv_rows = weights
                if has_tv_grad and finite_target_hidden is not None:
                    tv_rows = weights * finite_target_hidden

            ce_norm = ce_rows.sum().clamp(min=1e-6)
            tv_norm = ce_norm if tv_rows is ce_rows else tv_rows.sum().clamp(min=1e-6)
            w_ce = (ce_rows / ce_norm) * ce_alpha
            w_tv = (
                (tv_rows / tv_norm) * tv_alpha
                if has_tv_grad
                else torch.zeros_like(weights)
            )
            row_scale = None
            if merge_in_tile:
                # With disjoint masks CE may be tiny compared with TV, even
                # on rows with exactly zero TV derivative. Apply the two
                # coefficients *after* the FP16 stores and before any GEMM.
                ce_scale = w_ce / 4096.0
                tv_scale = w_tv / 4096.0
                w_ce = w_tv = torch.full_like(weights, 4096.0)
            elif fp16 and needs_any_grad:
                # Keep each row's mixture large enough for the FP16 store.
                # Restore its magnitude in FP32 *before* all three GEMMs.
                peak = w_ce.abs() + w_tv.abs()
                row_scale = (peak / 4096.0).clamp(min=torch.finfo(torch.float32).tiny)
                w_ce = w_ce / row_scale
                w_tv = w_tv / row_scale

            for start in starts:
                sl = slice(start, start + step_chunk)
                if not preflight or start:
                    draft, target, mi = project(sl, count_top5=compute_top5)
                grad, tv = joint(sl, draft, target, w_ce, w_tv, stats_only=False)
                del draft, target
                if grad is not None:
                    backproject(grad, mi, sl, row_scale, tv)
                del grad, tv, mi

            finite_ce = torch.isfinite(ce_per_token)
            ce_weights = weights * finite_ce
            ce_weight_sum = ce_weights.sum()
            ce_den = ce_weight_sum.clamp(min=1e-6)
            safe_ce = torch.where(finite_ce, ce_per_token, 0.0)
            ce_loss = (safe_ce * ce_weights).sum() / ce_den
            effective_target_valid = target_logits_valid.bool()
            if has_target and finite_target_hidden is not None:
                effective_target_valid = effective_target_valid & finite_target_hidden
            tv_weight_sum = ce_weight_sum
            tv_den = ce_den
            tv_loss = ce_loss.new_zeros(())
            if has_tv_grad:
                valid_tv = finite_ce & effective_target_valid
                tv_weights = weights * valid_tv
                tv_weight_sum = tv_weights.sum()
                tv_den = tv_weight_sum.clamp(min=1e-6)
                tv_loss = (
                    2.0 * torch.where(valid_tv, tv_per_token, 0.0) * tv_weights
                ).sum() / tv_den
            combined_loss = ce_loss * ce_alpha + tv_loss * float(l1_loss_alpha)

            scale = None
            if not preflight and needs_any_grad:
                if has_ce_grad:
                    scale = torch.where(
                        ce_weight_sum > 0, ce_norm / ce_den, ce_den.new_zeros(())
                    )
                else:
                    scale = torch.where(
                        tv_weight_sum > 0, tv_norm / tv_den, tv_den.new_zeros(())
                    )

            def finalize(buf, source):
                if buf is None:
                    return None
                if scale is not None:
                    buf = buf.float().mul_(scale)
                # Retain FP32 until GradScaler's upstream multiplier is applied.
                return buf if source.dtype == torch.float16 else buf.to(source.dtype)

            d_hidden = finalize(d_hidden, active_hidden)
            d_markov_in = finalize(d_markov_in, markov_in)
            d_markov_w2 = finalize(d_w2, markov_w2_weight)

        ctx.hidden_dtype = active_hidden.dtype
        ctx.markov_in_dtype = (
            markov_in.dtype if (has_markov and markov_in is not None) else None
        )
        ctx.markov_w2_dtype = (
            markov_w2_weight.dtype
            if (has_markov and markov_w2_weight is not None)
            else None
        )
        ctx.save_for_backward(d_hidden, d_markov_in, d_markov_w2)
        ctx.zero_hidden_meta = (
            (active_hidden.shape, active_hidden.dtype, active_hidden.device)
            if (needs_hidden_grad and not needs_any_grad)
            else None
        )
        ctx.zero_markov_in_meta = (
            (markov_in.shape, markov_in.dtype, markov_in.device)
            if (needs_markov_in_grad and not needs_any_grad and markov_in is not None)
            else None
        )
        ctx.zero_markov_w2_meta = (
            (markov_w2_weight.shape, markov_w2_weight.dtype, markov_w2_weight.device)
            if (
                needs_markov_w2_grad
                and not needs_any_grad
                and markov_w2_weight is not None
            )
            else None
        )
        ctx.mark_non_differentiable(
            ce_per_token,
            tv_per_token,
            greedy_accept,
            top1_preds,
            top5_correct,
            effective_target_valid,
        )
        return (
            combined_loss,
            ce_per_token,
            tv_per_token,
            greedy_accept,
            top1_preds,
            top5_correct,
            effective_target_valid,
        )

    @staticmethod
    def backward(ctx, grad_combined_loss, *_unused):
        d_hidden, d_markov_in, d_markov_w2 = ctx.saved_tensors
        # Multiply in FP32 before casting so FP16 GradScaler scales (e.g. 65536)
        # never overflow to +inf prior to multiplying small cached gradients.
        scale_fp32 = grad_combined_loss.float()
        if d_hidden is not None:
            g_hidden = (d_hidden.float() * scale_fp32).to(dtype=ctx.hidden_dtype)
        elif ctx.zero_hidden_meta is not None:
            shape, dtype, dev = ctx.zero_hidden_meta
            g_hidden = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            g_hidden = None

        if d_markov_in is not None:
            g_markov_in = (d_markov_in.float() * scale_fp32).to(
                dtype=ctx.markov_in_dtype
            )
        elif ctx.zero_markov_in_meta is not None:
            shape, dtype, dev = ctx.zero_markov_in_meta
            g_markov_in = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            g_markov_in = None

        if d_markov_w2 is not None:
            g_markov_w2 = (d_markov_w2.float() * scale_fp32).to(
                dtype=ctx.markov_w2_dtype
            )
        elif ctx.zero_markov_w2_meta is not None:
            shape, dtype, dev = ctx.zero_markov_w2_meta
            g_markov_w2 = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            g_markov_w2 = None
        return (
            g_hidden,
            g_markov_in,
            g_markov_w2,
            None,  # lm_head_weight (frozen)
            None,  # active_target_hidden (no_grad)
            None,  # ce_targets
            None,  # active_weights
            None,  # finite_target_hidden
            None,  # ce_loss_alpha
            None,  # l1_loss_alpha
            None,  # has_target
            None,  # compute_greedy
            None,  # compute_top5
            None,  # chunk_size
            None,  # use_triton
            None,  # compute_dtype
            None,  # grad_enabled
            None,  # check_overflow_ratio
        )


def fused_chunked_dspark_vocab_loss(
    *,
    active_hidden: torch.Tensor,
    markov_in: Optional[torch.Tensor],
    markov_w2_weight: Optional[torch.Tensor],
    lm_head_weight: torch.Tensor,
    active_target_hidden: Optional[torch.Tensor],
    ce_targets: torch.Tensor,
    active_weights: torch.Tensor,
    finite_target_hidden: Optional[torch.Tensor],
    ce_loss_alpha: float,
    l1_loss_alpha: float,
    has_target: bool,
    compute_greedy: bool,
    compute_top5: bool = False,
    chunk_size: int = 1024,
    use_triton: Optional[bool] = None,
    validate_labels: bool = True,
    check_overflow_ratio: Optional[bool] = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute chunked fused CE + L1/TV + acceptance targets + compact gradients.

    Args:
        validate_labels: When ``True`` (default for standalone calls), eagerly
            checks that ``0 <= ce_targets < vocab`` and raises ``ValueError``
            (causes a D2H sync on accelerator tensors). Trainers passing
            already-validated token IDs should set ``validate_labels=False``
            for a zero-D2H-sync hot path; both Triton and eager kernels still
            clamp out-of-bounds indices safely without illegal memory access.
        check_overflow_ratio: Mixed losses determine both denominators on
            device before projecting gradients. False skips that preflight
            for callers guaranteeing finite projections. With no target mask
            all targets must be valid. Then draft overflow is safe because
            both losses exclude exactly the same rows.
    """
    device = active_hidden.device
    if use_triton is None:
        use_triton = fused_loss_capability(device).available

    compute_dtype = resolve_compute_dtype(device, active_hidden.dtype)
    grad_enabled = bool(torch.is_grad_enabled())
    effective_check_overflow_ratio = (
        True if check_overflow_ratio is None else bool(check_overflow_ratio)
    )

    if validate_labels and bool(
        ((ce_targets < 0) | (ce_targets >= lm_head_weight.size(0))).any()
    ):
        raise ValueError("ce_targets contain an index outside the vocabulary")

    return _ChunkedFusedVocabLossFn.apply(
        active_hidden,
        markov_in,
        markov_w2_weight,
        lm_head_weight,
        active_target_hidden,
        ce_targets,
        active_weights,
        finite_target_hidden,
        float(ce_loss_alpha),
        float(l1_loss_alpha),
        bool(has_target),
        bool(compute_greedy),
        bool(compute_top5),
        max(1, int(chunk_size)),
        bool(use_triton),
        compute_dtype,
        grad_enabled,
        effective_check_overflow_ratio,
    )


__all__ = [
    "fused_chunked_dspark_vocab_loss",
    "resolve_compute_dtype",
    "resolve_dspark_fused_chunk_size",
    "resolve_dspark_fused_chunked_loss_mode",
]
