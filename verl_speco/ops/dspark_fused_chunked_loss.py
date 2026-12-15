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
  1. Per chunk ``[C, V]`` (default ``C=512``, ~155 MiB in BF16):
     - ``draft_logits_c = active_hidden_c @ lm_head.T``
     - In-place ``draft_logits_c.addmm_(markov_in_c, markov_w2.T)`` (zero bias buffer)
     - Optional ``target_logits_c = target_hidden_c @ lm_head.T`` (under ``no_grad``)
     - Optional chunked ``top5`` count (before in-place gradient overwrite)
     - Single Triton kernel launch computes ``ce``, ``tv``, ``greedy_accept``,
       ``top1_pred`` AND overwrites ``draft_logits_c`` **in-place** with the
       combined unnormalized gradient ``w_ce * d_ce + w_tv * d_tv``.
     - Immediately back-projects into tiny non-vocab tensors:
       ``d_hidden[s:e] = d_logits_c @ lm_head``
       ``d_markov_in[s:e] = d_logits_c @ markov_w2``
       ``d_markov_w2 += d_logits_c.T @ markov_in_c``
     - Releases ``draft_logits_c`` / ``target_logits_c`` before the next chunk.
  2. Peak vocabulary HBM stays O(C * V) (~310 MiB) regardless of ``num_anchors``,
     and ``backward()`` simply scales the cached tiny gradients by ``grad_output``.
"""

# Triton kernels conventionally use uppercase constexpr names.
# ruff: noqa: N803, N806, PLR2004
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional

import torch
import torch.nn.functional as F

from verl_speco.ops.dspark_fused_loss import (
    MAX_FUSED_SIZE,
    MAX_FUSED_SIZE_NPU,
    fused_loss_capability,
)

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only development and eager fallback.
    triton = None
    tl = None


MAX_FUSED_SIZE_NPU_FP32 = (
    MAX_FUSED_SIZE_NPU // 2
)  # 2048: avoid multi-buffer UB overflow for FP32 tiles


def _next_power_of_2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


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
    if device.type == "npu":
        max_size = (
            MAX_FUSED_SIZE_NPU_FP32
            if (dtype is not None and dtype.itemsize >= 4)
            else MAX_FUSED_SIZE_NPU
        )
    else:
        max_size = MAX_FUSED_SIZE
    block_size = min(_next_power_of_2(n_cols), max_size)
    num_warps = 4
    if block_size >= 32768:
        num_warps = 32
    elif block_size >= 8192:
        num_warps = 16
    elif block_size >= 2048:
        num_warps = 8
    if getattr(torch.version, "hip", None) is not None:
        num_warps //= 2
    return block_size, num_warps


if triton is not None:

    @triton.jit
    def _online_stats_joint(row_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
        m = float("-inf")
        d = 0.0
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_cols
            x = tl.load(row_ptr + offsets, mask=mask, other=float("-inf")).cast(
                tl.float32
            )
            block_max = tl.max(tl.where(mask, x, float("-inf")))
            m_new = tl.maximum(m, block_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(x - m_new), 0.0))
            m = m_new
        return m, d

    @triton.jit
    def _joint_ce_tv_conf_grad_kernel(
        draft_ptr,  # [C, V] - read as draft_logits, overwritten IN-PLACE with grad if COMPUTE_GRAD
        target_ptr,  # [C, V] or dummy pointer when not HAS_TARGET
        labels_ptr,  # [C] int64
        w_ce_ptr,  # [C] fp32
        w_tv_ptr,  # [C] fp32
        ce_out_ptr,  # [C] fp32
        tv_out_ptr,  # [C] fp32
        greedy_out_ptr,  # [C] fp32
        top1_out_ptr,  # [C] int64
        target_valid_out_ptr,  # [C] int32 (1 if target logits softmax stats are finite)
        n_cols,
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
        n_cols_f = n_cols.to(tl.float32)

        # Pass 1a: draft online softmax stats.
        m_d, z_d = _online_stats_joint(draft_row, n_cols, BLOCK_SIZE)
        lse_d = m_d + tl.log(z_d)
        label_logit = tl.load(draft_row + label).cast(tl.float32)
        ce_val = lse_d - label_logit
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
            m_t, z_t = _online_stats_joint(target_row, n_cols, BLOCK_SIZE)
            lse_t = m_t + tl.log(z_t)
            target_finite = (lse_t == lse_t) & ((lse_t - lse_t) == 0.0)
            tl.store(target_valid_out_ptr + pid, target_finite.to(tl.int32))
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
                x = tl.load(draft_row + offsets, mask=mask, other=float("-inf")).cast(
                    tl.float32
                )
                y = tl.load(target_row + offsets, mask=mask, other=0.0).cast(tl.float32)
                dp = tl.exp(x - lse_d)
                tp = tl.exp(y - lse_t)
                overlap += tl.sum(tl.where(mask, tl.minimum(dp, tp), 0.0))
                draft_small += tl.sum(tl.where(mask & (dp <= tp), dp, 0.0))
                is_max = mask & (x == m_d)
                tile_idx_f = tl.min(tl.where(is_max, offsets.to(tl.float32), n_cols_f))
                best_idx_f = tl.minimum(best_idx_f, tile_idx_f)

            best_idx = tl.where(best_idx_f < n_cols_f, best_idx_f.to(tl.int32), 0)
            tl.store(top1_out_ptr + pid, best_idx.to(tl.int64))
            tv_val = tl.where(ce_finite & target_finite, 1.0 - overlap, 0.0)
            tl.store(tv_out_ptr + pid, tv_val)

            if COMPUTE_GREEDY:
                y_at_max = tl.load(target_row + best_idx.to(tl.int64)).cast(tl.float32)
                greedy_val = tl.where(target_finite, tl.exp(y_at_max - lse_t), 0.0)
                tl.store(greedy_out_ptr + pid, greedy_val)

            # Pass 3: fused combined gradient written IN-PLACE to draft_row.
            if COMPUTE_GRAD:
                target_idx = label.to(tl.int32)
                has_ce_row = w_ce != 0.0
                has_tv_row = w_tv != 0.0
                if HAS_TV_GRAD:
                    if (~has_ce_row) & (~has_tv_row):
                        for i in range(0, n_cols, BLOCK_SIZE):
                            offsets = i + tl.arange(0, BLOCK_SIZE)
                            mask = offsets < n_cols
                            tl.store(draft_row + offsets, 0.0, mask=mask)
                    else:
                        for i in range(0, n_cols, BLOCK_SIZE):
                            offsets = i + tl.arange(0, BLOCK_SIZE)
                            mask = offsets < n_cols
                            x = tl.load(draft_row + offsets, mask=mask, other=0.0).cast(
                                tl.float32
                            )
                            dp = tl.exp(x - lse_d)
                            if HAS_CE_GRAD:
                                g_ce = dp - (offsets == target_idx).to(tl.float32)
                                ce_term = tl.where(has_ce_row, w_ce * g_ce, 0.0)
                            else:
                                ce_term = 0.0
                            y = tl.load(
                                target_row + offsets, mask=mask, other=0.0
                            ).cast(tl.float32)
                            tp = tl.exp(y - lse_t)
                            g_tv = -dp * ((dp <= tp).to(tl.float32) - draft_small)
                            # Guard with tl.where so a non-finite target row (w_tv==0)
                            # never produces 0.0 * NaN = NaN and corrupts ce_term.
                            tv_term = tl.where(has_tv_row, w_tv * g_tv, 0.0)
                            tl.store(
                                draft_row + offsets,
                                ce_term + tv_term,
                                mask=mask,
                            )
                else:
                    if ~has_ce_row:
                        for i in range(0, n_cols, BLOCK_SIZE):
                            offsets = i + tl.arange(0, BLOCK_SIZE)
                            mask = offsets < n_cols
                            tl.store(draft_row + offsets, 0.0, mask=mask)
                    else:
                        for i in range(0, n_cols, BLOCK_SIZE):
                            offsets = i + tl.arange(0, BLOCK_SIZE)
                            mask = offsets < n_cols
                            x = tl.load(draft_row + offsets, mask=mask, other=0.0).cast(
                                tl.float32
                            )
                            dp = tl.exp(x - lse_d)
                            g_ce = dp - (offsets == target_idx).to(tl.float32)
                            tl.store(draft_row + offsets, w_ce * g_ce, mask=mask)
        else:
            # CE-only path (no target logits).
            # Pass 2: find top1_pred AND write CE gradient in-place in ONE single pass!
            best_idx_f = n_cols_f
            target_idx = label.to(tl.int32)
            has_ce_row = w_ce != 0.0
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
                    if ~has_ce_row:
                        tl.store(draft_row + offsets, 0.0, mask=mask)
                    else:
                        dp = tl.exp(x - lse_d)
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    """Exact pure-PyTorch reference matching ``_joint_ce_tv_conf_grad_kernel``."""
    x = draft_logits_c.float()
    rows = x.size(0)
    log_dp = F.log_softmax(x, dim=-1)
    ce_c = -log_dp.gather(-1, labels_c.unsqueeze(-1)).squeeze(-1)
    top1_c = x.argmax(dim=-1)
    ce_finite = torch.isfinite(ce_c)

    dp = log_dp.exp() if (has_target or compute_grad) else None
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
        # and exact zero TV subgradient (matching the Triton kernel's exp(· - lse)).
        tp = F.log_softmax(y, dim=-1).exp()
        target_valid_c = torch.isfinite(tp).all(dim=-1)
        assert dp is not None
        overlap = torch.minimum(dp, tp).sum(dim=-1)
        tv_c = torch.where(
            ce_finite & target_valid_c, 1.0 - overlap, torch.zeros_like(ce_c)
        )
        if compute_greedy:
            greedy_c = torch.where(
                target_valid_c,
                tp.gather(-1, top1_c.unsqueeze(-1)).squeeze(-1),
                torch.zeros_like(tv_c),
            )
        if compute_grad and has_tv_grad:
            draft_small = torch.where(dp <= tp, dp, torch.zeros_like(dp)).sum(
                dim=-1, keepdim=True
            )

    grad_c: Optional[torch.Tensor] = None
    if compute_grad:
        assert dp is not None
        grad_fp32 = torch.zeros_like(x)
        if has_ce_grad:
            eff_w_ce = torch.where(ce_finite, w_ce_c.float(), torch.zeros_like(w_ce_c))
            g_ce = dp.clone()
            g_ce.scatter_add_(
                -1,
                labels_c.unsqueeze(-1),
                torch.full((rows, 1), -1.0, device=x.device, dtype=torch.float32),
            )
            grad_fp32 = grad_fp32 + torch.where(
                (eff_w_ce != 0.0).unsqueeze(-1),
                eff_w_ce.unsqueeze(-1) * g_ce,
                torch.zeros_like(g_ce),
            )
        if has_target and has_tv_grad:
            assert tp is not None and draft_small is not None
            eff_w_tv = torch.where(
                ce_finite & target_valid_c, w_tv_c.float(), torch.zeros_like(w_tv_c)
            )
            g_tv = -dp * ((dp <= tp).float() - draft_small)
            grad_fp32 = grad_fp32 + torch.where(
                (eff_w_tv != 0.0).unsqueeze(-1),
                eff_w_tv.unsqueeze(-1) * g_tv,
                torch.zeros_like(g_tv),
            )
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    """Run either the Ascend/CUDA Triton joint kernel (in-place grad) or eager fallback."""
    if not use_triton:
        return _eager_joint_ce_tv_conf_grad(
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
        )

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

    ce_out = torch.empty(rows, device=device, dtype=torch.float32)
    tv_out = (
        torch.empty(rows, device=device, dtype=torch.float32)
        if has_target
        else torch.zeros(rows, device=device, dtype=torch.float32)
    )
    greedy_out = (
        torch.empty(rows, device=device, dtype=torch.float32)
        if (has_target and compute_greedy)
        else torch.zeros(rows, device=device, dtype=torch.float32)
    )
    top1_out = torch.empty(rows, device=device, dtype=torch.long)
    target_valid_out = (
        torch.empty(rows, device=device, dtype=torch.int32)
        if has_target
        else torch.zeros(rows, device=device, dtype=torch.int32)
    )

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
        ce_out,
        tv_out,
        greedy_out,
        top1_out,
        target_valid_out,
        vocab,
        HAS_TARGET=has_target,
        COMPUTE_GREEDY=compute_greedy,
        COMPUTE_GRAD=compute_grad,
        HAS_CE_GRAD=has_ce_grad,
        HAS_TV_GRAD=has_tv_grad,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    # When compute_grad=True, draft_flat has been overwritten IN-PLACE with d_logits_c!
    return (
        ce_out,
        tv_out,
        greedy_out,
        top1_out,
        target_valid_out.bool(),
        (draft_flat if compute_grad else None),
    )


def _resolve_compute_dtype(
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
                else:
                    dt = torch.bfloat16
            if dt in {torch.float16, torch.bfloat16, torch.float32}:
                return dt
    if fallback_dtype in {torch.float16, torch.bfloat16, torch.float32}:
        return fallback_dtype
    return torch.bfloat16 if device.type in {"cuda", "npu"} else torch.float32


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

        # Pre-check compact input finiteness so pre_ce_den / pre_l1_den already
        # match the actual finite intersection for all NaN/Inf hidden inputs in
        # one single pass (preserving full BF16/FP16 mantissa by dividing once at
        # the end). Any rare post-projection logit overflow that alters the ratio
        # is caught and re-normalized after the chunk loop.
        weights_fp32 = active_weights.float()
        pre_draft_valid = torch.isfinite(active_hidden).all(dim=-1)
        if has_markov and markov_in is not None:
            pre_draft_valid = pre_draft_valid & torch.isfinite(markov_in).all(dim=-1)
        pre_ce_valid_f = pre_draft_valid.float()
        pre_ce_den = (weights_fp32 * pre_ce_valid_f).sum().clamp(min=1e-6)
        w_ce_all = float(ce_loss_alpha) * weights_fp32 * pre_ce_valid_f
        if has_tv_grad:
            assert finite_target_hidden is not None
            pre_l1_valid_f = (pre_draft_valid & finite_target_hidden).float()
            pre_l1_den = (weights_fp32 * pre_l1_valid_f).sum().clamp(min=1e-6)
            tv_ratio: torch.Tensor | float = (
                (pre_ce_den / pre_l1_den) if has_ce_grad else 1.0
            )
            w_tv_all = (
                (2.0 * float(l1_loss_alpha)) * tv_ratio * weights_fp32 * pre_l1_valid_f
            )
        else:
            pre_l1_den = pre_ce_den
            w_tv_all = torch.zeros_like(weights_fp32)

        # Cast projection weights once outside the chunk loop (zero-cost if already compute_dtype).
        lm_w = lm_head_weight.detach().to(dtype=compute_dtype)
        mw2 = (
            markov_w2_weight.detach().to(dtype=compute_dtype)
            if has_markov and markov_w2_weight is not None
            else None
        )

        ce_per_token = torch.empty(n_active, device=device, dtype=torch.float32)
        tv_per_token = torch.zeros(n_active, device=device, dtype=torch.float32)
        greedy_accept = torch.zeros(n_active, device=device, dtype=torch.float32)
        top1_preds = torch.empty(n_active, device=device, dtype=torch.long)
        top5_correct = torch.zeros((), device=device, dtype=torch.float32)
        target_logits_valid = torch.zeros(n_active, device=device, dtype=torch.bool)

        fp16_safe_backproj = compute_dtype == torch.float16
        backproj_dtype = torch.float32 if fp16_safe_backproj else compute_dtype

        d_hidden = (
            torch.empty(
                (n_active, active_hidden.size(-1)),
                device=device,
                dtype=backproj_dtype,
            )
            if needs_hidden_grad and needs_any_grad
            else None
        )
        d_markov_in = (
            torch.empty(
                (n_active, markov_in.size(-1)),
                device=device,
                dtype=backproj_dtype,
            )
            if needs_markov_in_grad and needs_any_grad and markov_in is not None
            else None
        )
        d_markov_w2_fp32 = (
            torch.zeros(
                markov_w2_weight.shape,
                device=device,
                dtype=torch.float32,
            )
            if needs_markov_w2_grad and needs_any_grad and markov_w2_weight is not None
            else None
        )

        step_chunk = max(1, int(chunk_size))
        vocab_size = int(lm_w.size(0))
        fp16_vocab_slice = 16384
        autocast_off: Any = (
            torch.autocast(device_type=device.type, enabled=False)
            if device.type in {"cuda", "npu", "cpu"}
            else nullcontext()
        )

        def _run_chunks(
            w_ce_vec: torch.Tensor,
            w_tv_vec: torch.Tensor,
            *,
            record_forward: bool,
        ) -> float | torch.Tensor:
            nonlocal top5_correct
            # Keep in-place FP16 d_logits_c strictly inside FP16 range even when
            # row weights or pre_ce_den / pre_l1_den ratios are very large.
            logit_grad_scale: float | torch.Tensor = 1.0
            w_ce_run = w_ce_vec
            w_tv_run = w_tv_vec
            if fp16_safe_backproj and needs_any_grad:
                max_row_w = (w_ce_vec.abs() + w_tv_vec.abs()).max()
                need_scale = torch.isfinite(max_row_w) & (max_row_w > 16384.0)
                logit_grad_scale = torch.where(
                    need_scale, max_row_w / 16384.0, max_row_w.new_ones(())
                )
                inv_logit_scale = 1.0 / logit_grad_scale
                w_ce_run = w_ce_vec * inv_logit_scale
                w_tv_run = w_tv_vec * inv_logit_scale

            for start in range(0, n_active, step_chunk):
                end = min(start + step_chunk, n_active)
                h_c = active_hidden[start:end].detach().to(dtype=compute_dtype)
                # 1) Draft base logits + in-place Markov bias GEMM (zero extra bias buffer).
                draft_logits_c = F.linear(h_c, lm_w)
                m_in_c: Optional[torch.Tensor] = None
                if has_markov and markov_in is not None and mw2 is not None:
                    m_in_c = markov_in[start:end].detach().to(dtype=compute_dtype)
                    draft_logits_c.addmm_(m_in_c, mw2.t())

                # 2) Optional chunked top-5 BEFORE in-place gradient overwrite.
                labels_c = ce_targets[start:end]
                if record_forward and compute_top5:
                    topk = min(5, int(draft_logits_c.size(-1)))
                    top_idx = draft_logits_c.topk(topk, dim=-1).indices
                    top5_correct = top5_correct + (
                        top_idx.eq(labels_c.unsqueeze(-1)).any(dim=-1).float().sum()
                    )

                # 3) Optional frozen target projection (never stored across chunks).
                target_logits_c: Optional[torch.Tensor] = None
                if has_target and active_target_hidden is not None:
                    th_c = (
                        active_target_hidden[start:end].detach().to(dtype=compute_dtype)
                    )
                    target_logits_c = F.linear(th_c, lm_w)

                # 4) Single-pass joint CE + TV + Greedy-Accept + Top1 + IN-PLACE d_logits_c.
                (
                    ce_c,
                    tv_c,
                    greedy_c,
                    top1_c,
                    target_valid_c,
                    d_logits_c,
                ) = _run_chunk_joint_kernel(
                    draft_logits_c,
                    target_logits_c,
                    labels_c,
                    w_ce_run[start:end],
                    w_tv_run[start:end],
                    has_target=has_target,
                    compute_greedy=(compute_greedy if record_forward else False),
                    compute_grad=needs_any_grad,
                    has_ce_grad=has_ce_grad,
                    has_tv_grad=has_tv_grad,
                    use_triton=use_triton,
                )
                if record_forward:
                    ce_per_token[start:end] = ce_c
                    if has_target:
                        tv_per_token[start:end] = tv_c
                        target_logits_valid[start:end] = target_valid_c
                        if compute_greedy:
                            greedy_accept[start:end] = greedy_c
                    top1_preds[start:end] = top1_c

                # Release target_logits_c before backward matmuls to minimize peak HBM.
                del target_logits_c

                # 5) Immediate backward projections into compact non-vocab tensors.
                if needs_any_grad and d_logits_c is not None:
                    if fp16_safe_backproj:
                        # Accumulate unnormalized FP16 back-projections in FP32
                        # (sliced along vocab to bound temp memory) so sums across
                        # C or V never overflow FP16 (65504) before / final_den.
                        if d_hidden is not None:
                            d_hidden[start:end].zero_()
                        safe_m_in_c_f32: Optional[torch.Tensor] = None
                        if has_markov and mw2 is not None and m_in_c is not None:
                            if d_markov_in is not None:
                                d_markov_in[start:end].zero_()
                            if d_markov_w2_fp32 is not None:
                                safe_m_in_c_f32 = torch.where(
                                    torch.isfinite(ce_c).unsqueeze(-1),
                                    m_in_c,
                                    torch.zeros_like(m_in_c),
                                ).float()
                        for vs in range(0, vocab_size, fp16_vocab_slice):
                            ve = min(vs + fp16_vocab_slice, vocab_size)
                            dl_v = d_logits_c[:, vs:ve].float()
                            if d_hidden is not None:
                                d_hidden[start:end].addmm_(dl_v, lm_w[vs:ve].float())
                            if has_markov and mw2 is not None and m_in_c is not None:
                                if d_markov_in is not None:
                                    d_markov_in[start:end].addmm_(
                                        dl_v, mw2[vs:ve].float()
                                    )
                                if (
                                    d_markov_w2_fp32 is not None
                                    and safe_m_in_c_f32 is not None
                                ):
                                    d_markov_w2_fp32[vs:ve].addmm_(
                                        dl_v.t(), safe_m_in_c_f32
                                    )
                    else:
                        if d_hidden is not None:
                            torch.mm(d_logits_c, lm_w, out=d_hidden[start:end])
                        if has_markov and mw2 is not None and m_in_c is not None:
                            if d_markov_in is not None:
                                torch.mm(d_logits_c, mw2, out=d_markov_in[start:end])
                            if d_markov_w2_fp32 is not None:
                                # Mask non-finite rows of m_in_c before matmul so 0.0 * NaN
                                # from a gated Markov NaN row cannot taint d_markov_w2.
                                safe_m_in_c = torch.where(
                                    torch.isfinite(ce_c).unsqueeze(-1),
                                    m_in_c,
                                    torch.zeros_like(m_in_c),
                                )
                                d_markov_w2_fp32.add_(
                                    torch.mm(d_logits_c.t(), safe_m_in_c).float()
                                )
                del draft_logits_c, d_logits_c
            return logit_grad_scale

        with torch.no_grad(), autocast_off:
            grad_scale = _run_chunks(w_ce_all, w_tv_all, record_forward=True)

            finite_ce = torch.isfinite(ce_per_token)
            safe_ce = torch.where(
                finite_ce, ce_per_token, torch.zeros_like(ce_per_token)
            )
            ce_weights = weights_fp32 * finite_ce.float()
            actual_ce_den = ce_weights.sum().clamp(min=1e-6)
            ce_loss_scalar = (safe_ce * ce_weights).sum() / actual_ce_den

            if has_target:
                effective_target_valid = (
                    (finite_target_hidden & target_logits_valid)
                    if finite_target_hidden is not None
                    else target_logits_valid
                )
            else:
                effective_target_valid = target_logits_valid

            if has_target and l1_loss_alpha > 0.0:
                dist_mask = finite_ce & effective_target_valid
                safe_tv = torch.where(
                    dist_mask, tv_per_token, torch.zeros_like(tv_per_token)
                )
                l1_weights = weights_fp32 * dist_mask.float()
                l1_weight_sum = l1_weights.sum()
                actual_l1_den = l1_weight_sum.clamp(min=1e-6)
                l1_loss_scalar = (2.0 * safe_tv * l1_weights).sum() / actual_l1_den
            else:
                l1_weight_sum = actual_ce_den.new_zeros(())
                actual_l1_den = actual_ce_den
                l1_loss_scalar = ce_loss_scalar.new_zeros(())

            # If a post-projection logit overflow altered actual_ce_den / actual_l1_den
            # relative to the pre-pass ratio while both CE and TV grads are active,
            # re-run the compact backward pass with the exact final ratio so gradients
            # remain mathematically exact with respect to combined_loss.
            if needs_any_grad and has_ce_grad and has_tv_grad:
                ratio_delta = (
                    actual_ce_den * pre_l1_den - actual_l1_den * pre_ce_den
                ).abs()
                ratio_tol = 1e-6 * (actual_ce_den * pre_l1_den).clamp(min=1e-6)
                if bool((l1_weight_sum > 0.0) & (ratio_delta > ratio_tol)):
                    if d_markov_w2_fp32 is not None:
                        d_markov_w2_fp32.zero_()
                    w_ce_exact = float(ce_loss_alpha) * weights_fp32 * finite_ce.float()
                    w_tv_exact = (
                        (2.0 * float(l1_loss_alpha))
                        * (actual_ce_den / actual_l1_den)
                        * weights_fp32
                        * (finite_ce & effective_target_valid).float()
                    )
                    grad_scale = _run_chunks(
                        w_ce_exact, w_tv_exact, record_forward=False
                    )

            combined_loss = ce_loss_scalar * float(
                ce_loss_alpha
            ) + l1_loss_scalar * float(l1_loss_alpha)

            # Finalize compact cached gradients by dividing by the exact denominator once.
            final_den = actual_ce_den if has_ce_grad else actual_l1_den
            inv_den = grad_scale / final_den.float()
            if d_hidden is not None:
                d_hidden = (d_hidden.float() * inv_den).to(dtype=active_hidden.dtype)
            if d_markov_in is not None and markov_in is not None:
                d_markov_in = (d_markov_in.float() * inv_den).to(dtype=markov_in.dtype)
            if d_markov_w2_fp32 is not None and markov_w2_weight is not None:
                d_markov_w2 = (d_markov_w2_fp32 * inv_den).to(
                    dtype=markov_w2_weight.dtype
                )
            else:
                d_markov_w2 = None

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
            g_hidden = (d_hidden.float() * scale_fp32).to(dtype=d_hidden.dtype)
        elif ctx.zero_hidden_meta is not None:
            shape, dtype, dev = ctx.zero_hidden_meta
            g_hidden = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            g_hidden = None

        if d_markov_in is not None:
            g_markov_in = (d_markov_in.float() * scale_fp32).to(dtype=d_markov_in.dtype)
        elif ctx.zero_markov_in_meta is not None:
            shape, dtype, dev = ctx.zero_markov_in_meta
            g_markov_in = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            g_markov_in = None

        if d_markov_w2 is not None:
            g_markov_w2 = (d_markov_w2.float() * scale_fp32).to(dtype=d_markov_w2.dtype)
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
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute chunked fused CE + L1/TV + acceptance targets + compact gradients."""
    device = active_hidden.device
    if use_triton is None:
        use_triton = fused_loss_capability(device).available

    compute_dtype = _resolve_compute_dtype(device, active_hidden.dtype)
    grad_enabled = bool(torch.is_grad_enabled())

    if use_triton and bool(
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
    )


__all__ = [
    "fused_chunked_dspark_vocab_loss",
]
