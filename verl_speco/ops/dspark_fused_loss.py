# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright contributors to the vllm-project/speculators project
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
"""Memory-efficient DSpark CE and TV losses.

The online-softmax and TV forward/backward are adapted from
``vllm-project/speculators`` (Apache-2.0),
``src/speculators/losses/fused.py``.  SpeCo's CE variant consumes the observed
token label directly instead of taking ``argmax`` over target logits.

Only set ``inplace=True`` for single-consumer logits and one backward pass.
The backward kernel then overwrites logits with their gradient.
"""

# Triton kernels conventionally use uppercase constexpr names.
# ruff: noqa: N803, N806, PLR2004
from __future__ import annotations

import importlib.util
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only development and eager fallback.
    triton = None
    tl = None


FusedLossBackend = Literal["cuda", "ascend"]
MAX_FUSED_SIZE = 131072
MAX_FUSED_SIZE_NPU = 4096
_MAX_ASCEND_GRID_SIZE = 65535
_N_STATS = 3  # draft LSE, target LSE, label or TV derivative statistic
_CAPABILITY_CACHE: dict[tuple[str, int | None, int], FusedLossCapability] = {}
_LOSS_STREAM_CACHE: dict[tuple[str, int | None], Any] = {}


@dataclass(frozen=True)
class FusedLossCapability:
    available: bool
    backend: FusedLossBackend | None
    reason: str | None = None


def fused_loss_capability(device: torch.device) -> FusedLossCapability:
    device = torch.device(device)
    cache_key = (device.type, device.index, id(triton))
    cached = _CAPABILITY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if device.type not in {"cuda", "npu"}:
        result = FusedLossCapability(
            False, None, f"unsupported device type {device.type!r}"
        )
        _CAPABILITY_CACHE[cache_key] = result
        return result
    backend: FusedLossBackend = "ascend" if device.type == "npu" else "cuda"
    if triton is None:
        result = FusedLossCapability(False, backend, "Triton is not importable")
        _CAPABILITY_CACHE[cache_key] = result
        return result
    if device.type == "npu":
        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            return FusedLossCapability(
                False, backend, f"Ascend runtime unavailable: {exc}"
            )
        try:
            if importlib.util.find_spec("triton.backends.ascend") is None:
                return FusedLossCapability(
                    False, backend, "triton.backends.ascend is unavailable"
                )
        except (ImportError, ValueError) as exc:
            return FusedLossCapability(
                False, backend, f"Ascend backend check failed: {exc}"
            )
    try:
        target_backend = triton.runtime.driver.active.get_current_target().backend
    except Exception as exc:  # noqa: BLE001
        return FusedLossCapability(False, backend, f"Triton target unavailable: {exc}")
    expected_backends = {"npu"} if device.type == "npu" else {"cuda", "hip"}
    if target_backend not in expected_backends:
        return FusedLossCapability(
            False,
            backend,
            f"Triton target {target_backend!r} does not match {device.type!r}",
        )
    result = FusedLossCapability(True, backend)
    _CAPABILITY_CACHE[cache_key] = result
    return result


def _validate_logits(logits: torch.Tensor, name: str) -> None:
    if logits.ndim != 2:
        raise ValueError(
            f"{name} must have shape [tokens, vocab], got {tuple(logits.shape)}"
        )
    if logits.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
        raise TypeError(f"{name} must be fp16, bf16, or fp32, got {logits.dtype}")
    capability = fused_loss_capability(logits.device)
    if not capability.available:
        raise RuntimeError(f"DSpark fused loss is unavailable: {capability.reason}")


def _launch_loss_kernel(kernel, logits, *args, tiles_per_row=None, **kwargs):
    """Launch every row/tile while keeping Ascend's flattened grid within coreDim."""
    rows = logits.shape[0]
    if rows == 0:
        return
    num_tiles = 1 if tiles_per_row is None else tiles_per_row
    grid_limit = (
        _MAX_ASCEND_GRID_SIZE if logits.device.type == "npu" else rows * num_tiles
    )
    for tile_start in range(0, num_tiles, grid_limit):
        tiles = min(grid_limit, num_tiles - tile_start)
        rows_per_launch = grid_limit // tiles
        for row_start in range(0, rows, rows_per_launch):
            row_count = min(rows_per_launch, rows - row_start)
            if tiles_per_row is None:
                kernel[(row_count,)](logits, *args, row_start=row_start, **kwargs)
            else:
                kernel[(row_count, tiles)](
                    logits, *args, row_start=row_start, tile_start=tile_start, **kwargs
                )


if triton is not None:
    _OP_LABEL_CE = tl.constexpr(0)
    _OP_TV = tl.constexpr(1)
    _OP_TV_CE = tl.constexpr(2)
    _OP_TV_LABEL_CE = tl.constexpr(3)

    def _calculate_settings(n_cols: int, device: torch.device) -> tuple[int, int]:
        """Match speculators' deterministic fused-loss launch policy."""
        max_size = MAX_FUSED_SIZE_NPU if device.type == "npu" else MAX_FUSED_SIZE
        block_size = min(triton.next_power_of_2(n_cols), max_size)
        # Use speculators' fixed vocabulary-size heuristic on every backend;
        # Ascend's smaller cap additionally avoids UB overflow.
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

    @triton.jit
    def _online_stats(
        row_ptr,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
        GET_LABEL: tl.constexpr,
        COMPUTE_RANK: tl.constexpr,
        target_logit,
        label_i32,
    ):
        m = float("-inf")
        d = 0.0
        label = 0
        rank_count = 0
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_cols
            x = tl.load(row_ptr + offsets, mask=mask, other=float("-inf")).cast(
                tl.float32
            )
            if COMPUTE_RANK:
                higher = mask & (
                    (x > target_logit) | ((x == target_logit) & (offsets < label_i32))
                )
                rank_count += tl.sum(higher.to(tl.int32))
            block_max = tl.max(tl.where(mask, x, float("-inf")))
            if GET_LABEL:
                block_label = tl.min(tl.where(mask & (x == block_max), offsets, n_cols))
                label = tl.where(block_max > m, block_label, label)
            m_new = tl.maximum(m, block_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(x - m_new), 0.0))
            m = m_new
        return m, d, label, rank_count

    @triton.jit
    def _loss_forward_kernel(
        logits_ptr,
        targets_ptr,
        labels_ptr,
        loss_ptr,
        ce_loss_ptr,
        stats_ptr,
        draft_argmax_ptr,
        top5_hit_ptr,
        target_label_ptr,
        greedy_accept_ptr,
        stats_row,
        n_cols,
        row_start,
        OP: tl.constexpr,
        IS_JOINT: tl.constexpr,
        AVERAGE_TIES: tl.constexpr,
        RETURN_ARGMAX: tl.constexpr,
        RETURN_TOP5: tl.constexpr,
        COMPUTE_TV: tl.constexpr,
        COMPUTE_GREEDY: tl.constexpr,
        STORE_TARGET_LABEL: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64) + row_start
        logits_ptr += pid * n_cols
        if OP == _OP_LABEL_CE:
            raw_label = tl.load(labels_ptr + pid).to(tl.int64)
            label_i64 = tl.minimum(tl.maximum(raw_label, 0), n_cols - 1)
            target_logit = tl.load(logits_ptr + label_i64).cast(tl.float32)
            m_d, z_d, draft_argmax, rank_count = _online_stats(
                logits_ptr,
                n_cols,
                BLOCK_SIZE,
                RETURN_ARGMAX,
                RETURN_TOP5,
                target_logit,
                label_i64.to(tl.int32),
            )
            lse_d = m_d + tl.log(z_d)
            tl.store(stats_ptr + pid, lse_d)
            tl.store(loss_ptr + pid, lse_d - target_logit)
            tl.store(stats_ptr + 2 * stats_row + pid, label_i64.to(tl.float32))
            if RETURN_ARGMAX:
                tl.store(draft_argmax_ptr + pid, draft_argmax.to(tl.int64))
            if RETURN_TOP5:
                tl.store(top5_hit_ptr + pid, (rank_count < 5).to(tl.int32))
        else:
            # Scan targets first so OP == _OP_TV_CE already knows teacher_label
            # before scanning draft logits. That folds exact top-5 rank counting
            # into Pass 1 for EVERY joint op and eliminates Pass 2 completely
            # whenever COMPUTE_TV is False.
            targets_ptr += pid * n_cols
            m_t, z_t, teacher_label, _ = _online_stats(
                targets_ptr, n_cols, BLOCK_SIZE, OP == _OP_TV_CE, False, 0.0, 0
            )
            lse_t = m_t + tl.log(z_t)
            tl.store(stats_ptr + stats_row + pid, lse_t)

            label_i32 = 0
            label_i64 = tl.full([], 0, tl.int64)
            target_logit = 0.0
            if OP == _OP_TV_CE:
                label_i64 = tl.minimum(
                    tl.maximum(teacher_label.to(tl.int64), 0), n_cols - 1
                )
                label_i32 = label_i64.to(tl.int32)
                target_logit = tl.load(logits_ptr + label_i64).cast(tl.float32)
                if STORE_TARGET_LABEL:
                    tl.store(target_label_ptr + pid, label_i64)
            if OP == _OP_TV_LABEL_CE:
                raw_label = tl.load(labels_ptr + pid).to(tl.int64)
                label_i64 = tl.minimum(tl.maximum(raw_label, 0), n_cols - 1)
                label_i32 = label_i64.to(tl.int32)
                target_logit = tl.load(logits_ptr + label_i64).cast(tl.float32)

            m_d, z_d, draft_argmax, rank_count = _online_stats(
                logits_ptr,
                n_cols,
                BLOCK_SIZE,
                RETURN_ARGMAX,
                IS_JOINT and RETURN_TOP5,
                target_logit,
                label_i32,
            )
            lse_d = m_d + tl.log(z_d)
            tl.store(stats_ptr + pid, lse_d)
            if IS_JOINT:
                tl.store(ce_loss_ptr + pid, lse_d - target_logit)
                tl.store(stats_ptr + 3 * stats_row + pid, label_i64.to(tl.float32))
                if RETURN_TOP5:
                    tl.store(top5_hit_ptr + pid, (rank_count < 5).to(tl.int32))
            if RETURN_ARGMAX:
                tl.store(draft_argmax_ptr + pid, draft_argmax.to(tl.int64))
            if COMPUTE_GREEDY:
                y_at_draft = tl.load(targets_ptr + draft_argmax.to(tl.int64)).cast(
                    tl.float32
                )
                target_finite = (lse_t == lse_t) & ((lse_t - lse_t) == 0.0)
                greedy_val = tl.where(
                    target_finite,
                    tl.minimum(tl.maximum(tl.exp(y_at_draft - lse_t), 0.0), 1.0),
                    0.0,
                )
                tl.store(greedy_accept_ptr + pid, greedy_val)
            if COMPUTE_TV:
                overlap = 0.0
                draft_small = 0.0
                for i in range(0, n_cols, BLOCK_SIZE):
                    offsets = i + tl.arange(0, BLOCK_SIZE)
                    mask = offsets < n_cols
                    x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(
                        tl.float32
                    )
                    y = tl.load(targets_ptr + offsets, mask=mask, other=0.0).cast(
                        tl.float32
                    )
                    dp = tl.exp(x - lse_d)
                    tp = tl.exp(y - lse_t)
                    overlap += tl.sum(tl.where(mask, tl.minimum(dp, tp), 0.0))
                    if AVERAGE_TIES:
                        selected = tl.where(
                            dp < tp, 1.0, tl.where(dp == tp, 0.5, 0.0)
                        )
                        draft_small += tl.sum(tl.where(mask, selected * dp, 0.0))
                    else:
                        draft_small += tl.sum(tl.where(mask & (dp <= tp), dp, 0.0))
                tl.store(loss_ptr + pid, 1.0 - overlap)
                tl.store(stats_ptr + 2 * stats_row + pid, draft_small)

    @triton.jit
    def _loss_backward_kernel(
        logits_ptr,
        targets_ptr,
        grad_in_ptr,
        grad_out_ptr,
        ce_grad_out_ptr,
        stats_ptr,
        stats_row,
        n_cols,
        row_start,
        tile_start,
        OP: tl.constexpr,
        IS_JOINT: tl.constexpr,
        HAS_TV_GRAD: tl.constexpr,
        HAS_CE_GRAD: tl.constexpr,
        AVERAGE_TIES: tl.constexpr,
        INPLACE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64) + row_start
        logits_ptr += pid * n_cols
        if not INPLACE:
            grad_in_ptr += pid * n_cols
        go = 0.0
        if OP == _OP_LABEL_CE or HAS_TV_GRAD:
            go = tl.load(grad_out_ptr + pid).cast(tl.float32)
        ce_go = 0.0
        if IS_JOINT and HAS_CE_GRAD:
            ce_go = tl.load(ce_grad_out_ptr + pid).cast(tl.float32)
        # A tile only needs its row's saved statistics. No cross-tile reduction.
        offsets = (tl.program_id(1) + tile_start) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        if go == 0.0 and ce_go == 0.0:
            if INPLACE:
                tl.store(logits_ptr + offsets, 0.0, mask=mask)
            else:
                tl.store(grad_in_ptr + offsets, 0.0, mask=mask)
            return
        if OP == _OP_LABEL_CE or HAS_TV_GRAD:
            extra = tl.load(stats_ptr + 2 * stats_row + pid)
        target_idx = 0
        if OP == _OP_LABEL_CE:
            target_idx = extra.to(tl.int32)
        if IS_JOINT:
            target_idx = tl.load(stats_ptr + 3 * stats_row + pid).to(tl.int32)

        lse_d = tl.load(stats_ptr + pid)
        if HAS_TV_GRAD:
            targets_ptr += pid * n_cols
            lse_t = tl.load(stats_ptr + stats_row + pid)
        x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
        dp = tl.exp(x - lse_d)
        if OP == _OP_LABEL_CE:
            result = go * (dp - (offsets == target_idx).to(tl.float32))
        else:
            result = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
            if HAS_TV_GRAD:
                if go != 0.0:
                    y = tl.load(targets_ptr + offsets, mask=mask, other=0.0).cast(
                        tl.float32
                    )
                    tp = tl.exp(y - lse_t)
                    if AVERAGE_TIES:
                        selected = tl.where(
                            dp < tp, 1.0, tl.where(dp == tp, 0.5, 0.0)
                        )
                    else:
                        selected = (dp <= tp).to(tl.float32)
                    result = go * (-dp * (selected - extra))
            if IS_JOINT and HAS_CE_GRAD:
                if ce_go != 0.0:
                    result = result + ce_go * (
                        dp - (offsets == target_idx).to(tl.float32)
                    )
        if INPLACE:
            tl.store(logits_ptr + offsets, result, mask=mask)
        else:
            tl.store(grad_in_ptr + offsets, result, mask=mask)

    class _FusedLoss(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            logits,
            targets,
            labels,
            op,
            average_ties,
            return_metrics=False,
            store_target_label=False,
            inplace_grad=False,
            return_top5=True,
            compute_tv=True,
        ):
            rows, vocab = logits.shape
            ctx.set_materialize_grads(False)
            logits_flat = logits.contiguous()
            targets_flat = targets.contiguous() if targets is not None else None
            labels_flat = labels.contiguous() if labels is not None else None
            joint = op in (_OP_TV_CE.value, _OP_TV_LABEL_CE.value)
            loss = (
                logits.new_empty((rows,), dtype=torch.float32) if compute_tv else None
            )
            ce_loss = logits.new_empty((rows,), dtype=torch.float32) if joint else None
            stats = torch.empty(
                _N_STATS + int(joint), rows, device=logits.device, dtype=torch.float32
            )
            draft_argmax = (
                torch.empty(rows, device=logits.device, dtype=torch.long)
                if return_metrics
                else None
            )
            top5_hit = (
                torch.empty(rows, device=logits.device, dtype=torch.int32)
                if return_metrics and return_top5
                else None
            )
            target_label = (
                torch.empty(rows, device=logits.device, dtype=torch.long)
                if (store_target_label and op == _OP_TV_CE.value)
                else None
            )
            block_size, num_warps = _calculate_settings(vocab, logits.device)
            _launch_loss_kernel(
                _loss_forward_kernel,
                logits_flat,
                targets_flat,
                labels_flat,
                loss,
                ce_loss,
                stats,
                draft_argmax,
                top5_hit,
                target_label,
                None,
                stats.stride(0),
                vocab,
                OP=op,
                IS_JOINT=joint,
                AVERAGE_TIES=average_ties,
                RETURN_ARGMAX=return_metrics,
                RETURN_TOP5=top5_hit is not None,
                COMPUTE_TV=compute_tv,
                COMPUTE_GREEDY=False,
                STORE_TARGET_LABEL=(target_label is not None),
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            ctx.save_for_backward(
                logits_flat, targets_flat if compute_tv else None, stats
            )
            ctx.op = op
            ctx.joint = joint
            ctx.average_ties = average_ties
            ctx.inplace_grad = bool(inplace_grad)
            ctx.overwritten = False
            ctx.settings = (block_size, num_warps)
            if not return_metrics and target_label is None:
                return (loss, ce_loss) if joint else loss
            lse_t = (
                stats[1]
                if op != _OP_LABEL_CE.value
                else torch.empty(0, device=logits.device, dtype=torch.float32)
            )
            empty_i64 = torch.empty(0, device=logits.device, dtype=torch.long)
            empty_i32 = torch.empty(0, device=logits.device, dtype=torch.int32)
            draft_argmax_out = draft_argmax if draft_argmax is not None else empty_i64
            top5_hit_out = top5_hit if top5_hit is not None else empty_i32
            target_label_out = target_label if target_label is not None else empty_i64
            ctx.mark_non_differentiable(
                draft_argmax_out, top5_hit_out, target_label_out, lse_t
            )
            if joint:
                return (
                    loss,
                    ce_loss,
                    draft_argmax_out,
                    top5_hit_out,
                    target_label_out,
                    lse_t,
                )
            return loss, draft_argmax_out, top5_hit_out, target_label_out, lse_t

        @staticmethod
        def backward(ctx, grad_output, *rest):
            if ctx.overwritten:
                raise RuntimeError(
                    "In-place logits gradients require a single backward pass"
                )
            logits, targets, stats = ctx.saved_tensors
            ctx.overwritten = ctx.inplace_grad
            rows, vocab = logits.shape
            block_size, num_warps = ctx.settings
            ce_grad_output = rest[0] if ctx.joint and len(rest) > 0 else None
            has_tv_grad = grad_output is not None and ctx.op != _OP_LABEL_CE.value
            has_ce_grad = ce_grad_output is not None and ctx.joint
            if (
                rows == 0
                or (ctx.op == _OP_LABEL_CE.value and grad_output is None)
                or (
                    ctx.op != _OP_LABEL_CE.value and not has_tv_grad and not has_ce_grad
                )
            ):
                if ctx.inplace_grad:
                    grad_logits = logits.detach()
                    if rows > 0:
                        grad_logits.zero_()
                else:
                    grad_logits = torch.zeros_like(logits)
                return (grad_logits,) + (None,) * (len(ctx.needs_input_grad) - 1)
            if ctx.inplace_grad:
                grad_logits = logits.detach()
            else:
                grad_logits = torch.empty_like(logits)
            _launch_loss_kernel(
                _loss_backward_kernel,
                logits,
                targets,
                None if ctx.inplace_grad else grad_logits,
                grad_output.contiguous() if grad_output is not None else None,
                ce_grad_output.contiguous() if ce_grad_output is not None else None,
                stats,
                stats.stride(0),
                vocab,
                tiles_per_row=triton.cdiv(vocab, block_size),
                OP=ctx.op,
                IS_JOINT=ctx.joint,
                HAS_TV_GRAD=has_tv_grad,
                HAS_CE_GRAD=has_ce_grad,
                AVERAGE_TIES=ctx.average_ties,
                INPLACE=ctx.inplace_grad,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            return (grad_logits,) + (None,) * (len(ctx.needs_input_grad) - 1)


def _validate_label_tensor(
    logits: torch.Tensor, labels: torch.Tensor, *, validate_labels: bool = True
) -> None:
    if labels.shape != logits.shape[:1] or labels.dtype != torch.long:
        raise ValueError("labels must be int64 with shape [tokens]")
    if labels.device != logits.device:
        raise ValueError("labels and logits must be on the same device")
    if validate_labels and bool(((labels < 0) | (labels >= logits.size(1))).any()):
        raise ValueError("labels contain an index outside the vocabulary")


def _apply_fused_loss(
    logits: torch.Tensor,
    targets: torch.Tensor | None,
    labels: torch.Tensor | None,
    op: int,
    average_ties: bool,
    return_metrics: bool,
    store_target_label: bool,
    inplace: bool,
    return_top5: bool = True,
    compute_tv: bool = True,
):
    return _FusedLoss.apply(
        logits,
        targets,
        labels,
        op,
        average_ties,
        return_metrics,
        store_target_label,
        inplace,
        return_top5,
        compute_tv,
    )


def fused_label_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    validate_labels: bool = True,
    inplace: bool = False,
) -> torch.Tensor:
    _validate_logits(logits, "logits")
    _validate_label_tensor(logits, labels, validate_labels=validate_labels)
    return _apply_fused_loss(
        logits, None, labels, _OP_LABEL_CE.value, False, False, False, inplace
    )


def fused_label_cross_entropy_with_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    validate_labels: bool = True,
    inplace: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fused label CE returning draft argmax and exact top-5 hit in one pass."""
    _validate_logits(logits, "logits")
    _validate_label_tensor(logits, labels, validate_labels=validate_labels)
    loss, draft_argmax, top5_hit, _, _ = _apply_fused_loss(
        logits, None, labels, _OP_LABEL_CE.value, False, True, False, inplace
    )
    return loss, {
        "draft_argmax": draft_argmax,
        "top5_hit": top5_hit.bool(),
    }


def fused_total_variation(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    average_ties: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    _validate_logits(draft_logits, "draft_logits")
    _validate_logits(target_logits, "target_logits")
    if draft_logits.shape != target_logits.shape:
        raise ValueError("draft_logits and target_logits must have identical shapes")
    if draft_logits.device != target_logits.device:
        raise ValueError("draft_logits and target_logits must be on the same device")
    return _apply_fused_loss(
        draft_logits,
        target_logits.detach(),
        None,
        _OP_TV.value,
        average_ties,
        False,
        False,
        inplace,
    )


def fused_total_variation_and_teacher_ce(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    average_ties: bool = True,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit-temperature TV and teacher-top-1 CE with one logits gradient."""
    _validate_logits(draft_logits, "draft_logits")
    _validate_logits(target_logits, "target_logits")
    if (
        draft_logits.shape != target_logits.shape
        or draft_logits.device != target_logits.device
    ):
        raise ValueError("Joint TV and CE require matching draft and target logits")
    return _apply_fused_loss(
        draft_logits,
        target_logits.detach(),
        None,
        _OP_TV_CE.value,
        average_ties,
        False,
        False,
        inplace,
    )


def fused_total_variation_and_teacher_ce_with_metrics(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    average_ties: bool = False,
    return_metrics: bool = True,
    inplace: bool = False,
    return_top5: bool = True,
    compute_tv: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor]]:
    """Teacher-top-1 CE with optional metrics and TV (None when disabled)."""
    _validate_logits(draft_logits, "draft_logits")
    _validate_logits(target_logits, "target_logits")
    if (
        draft_logits.shape != target_logits.shape
        or draft_logits.device != target_logits.device
    ):
        raise ValueError("Joint TV and CE require matching draft and target logits")
    tv, ce, draft_argmax, top5_hit, target_label, lse_t = _apply_fused_loss(
        draft_logits,
        target_logits.detach(),
        None,
        _OP_TV_CE.value,
        average_ties,
        return_metrics,
        True,
        inplace,
        return_top5,
        compute_tv,
    )
    metrics: dict[str, torch.Tensor] = {
        "target_argmax": target_label,
        "lse_t": lse_t,
    }
    if return_metrics:
        metrics["draft_argmax"] = draft_argmax
        if return_top5:
            metrics["top5_hit"] = top5_hit.bool()
    return tv, ce, metrics


def fused_total_variation_and_label_ce_with_metrics(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    average_ties: bool = False,
    validate_labels: bool = True,
    return_metrics: bool = True,
    inplace: bool = False,
    return_top5: bool = True,
    compute_tv: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor]]:
    """Observed-label CE with optional metrics and TV (None when disabled)."""
    _validate_logits(draft_logits, "draft_logits")
    _validate_logits(target_logits, "target_logits")
    if (
        draft_logits.shape != target_logits.shape
        or draft_logits.device != target_logits.device
    ):
        raise ValueError("Joint TV and CE require matching draft and target logits")
    _validate_label_tensor(draft_logits, labels, validate_labels=validate_labels)
    if not return_metrics:
        tv, ce = _apply_fused_loss(
            draft_logits,
            target_logits.detach(),
            labels,
            _OP_TV_LABEL_CE.value,
            average_ties,
            False,
            False,
            inplace,
            return_top5,
            compute_tv,
        )
        return tv, ce, {}
    tv, ce, draft_argmax, top5_hit, _, lse_t = _apply_fused_loss(
        draft_logits,
        target_logits.detach(),
        labels,
        _OP_TV_LABEL_CE.value,
        average_ties,
        True,
        False,
        inplace,
        return_top5,
        compute_tv,
    )
    metrics = {"lse_t": lse_t, "draft_argmax": draft_argmax}
    if return_top5:
        metrics["top5_hit"] = top5_hit.bool()
    return tv, ce, metrics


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


def _eager_chunk_vocab_step(
    draft_logits_c: torch.Tensor,
    target_logits_c: torch.Tensor | None,
    labels_c: torch.Tensor | None,
    w_ce_c: torch.Tensor,
    w_tv_c: torch.Tensor,
    pre_draft_valid_c: torch.Tensor,
    pre_target_valid_c: torch.Tensor | None,
    *,
    has_target: bool,
    teacher_ce: bool,
    compute_tv: bool,
    compute_greedy: bool,
    return_metrics: bool,
    return_top5: bool,
    compute_grad: bool,
    has_ce_grad: bool,
    has_tv_grad: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Exact pure-PyTorch reference matching the unified Triton chunk step."""
    x = draft_logits_c.float()
    rows, vocab = x.shape
    device = x.device
    log_dp = F.log_softmax(x, dim=-1)

    tp: torch.Tensor | None = None
    target_valid_c = torch.zeros(rows, device=device, dtype=torch.bool)
    target_argmax = torch.zeros(rows, device=device, dtype=torch.long)
    if has_target:
        assert target_logits_c is not None
        y = target_logits_c.float()
        tp = F.softmax(y, dim=-1)
        target_valid_c = torch.isfinite(tp).all(dim=-1)
        if pre_target_valid_c is not None:
            target_valid_c = target_valid_c & pre_target_valid_c
        if teacher_ce:
            target_argmax = y.argmax(dim=-1)
            eff_labels = target_argmax
        else:
            assert labels_c is not None
            eff_labels = labels_c
    else:
        assert labels_c is not None
        eff_labels = labels_c

    ce_c = -log_dp.gather(-1, eff_labels.unsqueeze(-1)).squeeze(-1)
    valid_ce_input = (
        pre_draft_valid_c & target_valid_c if teacher_ce else pre_draft_valid_c
    )
    ce_c = torch.where(valid_ce_input, ce_c, torch.full_like(ce_c, float("nan")))
    ce_finite = torch.isfinite(ce_c)

    want_argmax = return_metrics or compute_greedy
    draft_argmax = (
        x.argmax(dim=-1)
        if want_argmax
        else torch.zeros(rows, device=device, dtype=torch.long)
    )
    if return_metrics and return_top5:
        target_logit = x.gather(-1, eff_labels.unsqueeze(-1))
        col_ids = torch.arange(vocab, device=device).unsqueeze(0)
        higher = (x > target_logit) | (
            (x == target_logit) & (col_ids < eff_labels.unsqueeze(-1))
        )
        top5_hit = higher.sum(dim=-1) < 5
    else:
        top5_hit = torch.zeros(rows, device=device, dtype=torch.bool)

    dp = log_dp.exp() if ((has_target and compute_tv) or compute_grad) else None
    tv_c = torch.zeros(rows, device=device, dtype=torch.float32)
    greedy_c = torch.zeros(rows, device=device, dtype=torch.float32)
    if has_target:
        assert tp is not None
        if compute_tv:
            assert dp is not None
            overlap = torch.minimum(dp, tp).sum(dim=-1)
            tv_c = torch.where(
                ce_finite & target_valid_c, 1.0 - overlap, torch.zeros_like(ce_c)
            )
        if compute_greedy:
            greedy_c = torch.where(
                target_valid_c,
                tp.gather(-1, draft_argmax.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0),
                torch.zeros_like(tv_c),
            )

    grad_c: torch.Tensor | None = None
    if compute_grad:
        assert dp is not None
        grad_fp32 = torch.zeros_like(x)
        if has_ce_grad:
            eff_w_ce = torch.where(
                ce_finite, w_ce_c.float(), torch.zeros_like(w_ce_c)
            )
            g_ce = dp.clone()
            g_ce.scatter_add_(
                -1,
                eff_labels.unsqueeze(-1),
                torch.full((rows, 1), -1.0, device=device, dtype=torch.float32),
            )
            grad_fp32 = grad_fp32 + torch.where(
                (eff_w_ce != 0.0).unsqueeze(-1),
                eff_w_ce.unsqueeze(-1) * g_ce,
                torch.zeros_like(g_ce),
            )
        if has_target and has_tv_grad:
            assert tp is not None
            # Match the eager L1 loss's zero subgradient at equal probabilities.
            diff_sign = (dp - tp).sign()
            mean_sign = (dp * diff_sign).sum(dim=-1, keepdim=True)
            eff_w_tv = torch.where(
                ce_finite & target_valid_c, w_tv_c.float(), torch.zeros_like(w_tv_c)
            )
            g_tv = 0.5 * dp * (diff_sign - mean_sign)
            grad_fp32 = grad_fp32 + torch.where(
                (eff_w_tv != 0.0).unsqueeze(-1),
                eff_w_tv.unsqueeze(-1) * g_tv,
                torch.zeros_like(g_tv),
            )
        grad_c = (
            grad_fp32
            if draft_logits_c.dtype == torch.float16
            else grad_fp32.to(dtype=draft_logits_c.dtype)
        )

    return (
        ce_c,
        tv_c,
        greedy_c,
        draft_argmax,
        top5_hit,
        target_argmax,
        target_valid_c,
        grad_c,
    )


def _triton_chunk_vocab_step(
    draft_logits_c: torch.Tensor,
    target_logits_c: torch.Tensor | None,
    labels_c: torch.Tensor | None,
    w_ce_c: torch.Tensor,
    w_tv_c: torch.Tensor,
    pre_draft_valid_c: torch.Tensor,
    pre_target_valid_c: torch.Tensor | None,
    *,
    has_target: bool,
    teacher_ce: bool,
    compute_tv: bool,
    compute_greedy: bool,
    return_metrics: bool,
    return_top5: bool,
    compute_grad: bool,
    has_ce_grad: bool,
    has_tv_grad: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Run unified forward and vocabulary-tiled backward kernels on one chunk."""
    assert triton is not None
    rows, vocab = draft_logits_c.shape
    device = draft_logits_c.device
    draft_flat = draft_logits_c.contiguous()
    target_flat = (
        target_logits_c.contiguous()
        if (has_target and target_logits_c is not None)
        else None
    )
    labels_flat = (
        labels_c.contiguous() if (not teacher_ce and labels_c is not None) else None
    )
    if not has_target:
        op = _OP_LABEL_CE.value
    elif teacher_ce:
        op = _OP_TV_CE.value
    else:
        op = _OP_TV_LABEL_CE.value
    joint = has_target
    want_greedy = bool(compute_greedy and has_target)
    want_argmax = bool(return_metrics or want_greedy)

    ce_out = torch.empty(rows, device=device, dtype=torch.float32)
    tv_out = (
        torch.empty(rows, device=device, dtype=torch.float32)
        if (has_target and compute_tv)
        else torch.zeros(rows, device=device, dtype=torch.float32)
    )
    greedy_out = (
        torch.empty(rows, device=device, dtype=torch.float32)
        if want_greedy
        else torch.zeros(rows, device=device, dtype=torch.float32)
    )
    stats = torch.empty(_N_STATS + int(joint), rows, device=device, dtype=torch.float32)
    draft_argmax = (
        torch.empty(rows, device=device, dtype=torch.long)
        if want_argmax
        else torch.zeros(rows, device=device, dtype=torch.long)
    )
    top5_hit_i32 = (
        torch.empty(rows, device=device, dtype=torch.int32)
        if (return_metrics and return_top5)
        else None
    )
    target_argmax = (
        torch.empty(rows, device=device, dtype=torch.long)
        if teacher_ce
        else torch.zeros(rows, device=device, dtype=torch.long)
    )

    block_size, num_warps = _calculate_settings(vocab, device)
    _launch_loss_kernel(
        _loss_forward_kernel,
        draft_flat,
        target_flat,
        labels_flat,
        tv_out if joint else ce_out,
        ce_out if joint else None,
        stats,
        draft_argmax if want_argmax else None,
        top5_hit_i32,
        target_argmax if teacher_ce else None,
        greedy_out if want_greedy else None,
        stats.stride(0),
        vocab,
        OP=op,
        IS_JOINT=joint,
        AVERAGE_TIES=False,
        RETURN_ARGMAX=want_argmax,
        RETURN_TOP5=(top5_hit_i32 is not None),
        COMPUTE_TV=(compute_tv if joint else True),
        COMPUTE_GREEDY=want_greedy,
        STORE_TARGET_LABEL=teacher_ce,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )

    if has_target:
        target_valid_c = torch.isfinite(stats[1])
        if pre_target_valid_c is not None:
            target_valid_c = target_valid_c & pre_target_valid_c
    else:
        target_valid_c = torch.zeros(rows, device=device, dtype=torch.bool)

    valid_ce_input = (
        pre_draft_valid_c & target_valid_c if teacher_ce else pre_draft_valid_c
    )
    ce_out = torch.where(valid_ce_input, ce_out, torch.full_like(ce_out, float("nan")))
    ce_finite = torch.isfinite(ce_out)
    if has_target and compute_tv:
        tv_out = torch.where(
            ce_finite & target_valid_c, tv_out, torch.zeros_like(tv_out)
        )
    if want_greedy:
        greedy_out = torch.where(
            target_valid_c, greedy_out, torch.zeros_like(greedy_out)
        )

    grad_c: torch.Tensor | None = None
    if compute_grad:
        eff_w_ce = (
            torch.where(ce_finite, w_ce_c, torch.zeros_like(w_ce_c)).contiguous()
            if has_ce_grad
            else None
        )
        eff_w_tv = (
            torch.where(
                ce_finite & target_valid_c, w_tv_c, torch.zeros_like(w_tv_c)
            ).contiguous()
            if (has_target and has_tv_grad)
            else None
        )
        # FP16 cannot hold every unnormalized logits gradient.
        inplace_grad = draft_flat.dtype != torch.float16
        grad_c = (
            draft_flat
            if inplace_grad
            else torch.empty_like(draft_flat, dtype=torch.float32)
        )
        _launch_loss_kernel(
            _loss_backward_kernel,
            draft_flat,
            target_flat,
            None if inplace_grad else grad_c,
            eff_w_tv if joint else eff_w_ce,
            eff_w_ce if joint else None,
            stats,
            stats.stride(0),
            vocab,
            tiles_per_row=triton.cdiv(vocab, block_size),
            OP=op,
            IS_JOINT=joint,
            HAS_TV_GRAD=bool(has_target and has_tv_grad),
            HAS_CE_GRAD=bool(has_ce_grad),
            AVERAGE_TIES=False,
            INPLACE=inplace_grad,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )

    top5_hit = (
        top5_hit_i32.bool()
        if top5_hit_i32 is not None
        else torch.zeros(rows, device=device, dtype=torch.bool)
    )
    return (
        ce_out,
        tv_out,
        greedy_out,
        draft_argmax,
        top5_hit,
        target_argmax,
        target_valid_c,
        grad_c,
    )


def _resolve_pipeline_streams(
    device: torch.device, overlap_streams: bool
) -> tuple[Any, Any, Any] | None:
    """Return ``(stream_ctx, current_stream, loss_stream)`` for 2-stream overlap."""
    if not overlap_streams or device.type not in {"cuda", "npu"}:
        return None
    runtime = getattr(torch, device.type, None)
    if (
        runtime is None
        or not hasattr(runtime, "Stream")
        or not hasattr(runtime, "current_stream")
        or not hasattr(runtime, "stream")
    ):
        return None
    key = (device.type, device.index)
    loss_stream = _LOSS_STREAM_CACHE.get(key)
    if loss_stream is None:
        loss_stream = runtime.Stream(device=device)
        _LOSS_STREAM_CACHE[key] = loss_stream
    return runtime.stream, runtime.current_stream(device=device), loss_stream


class _ChunkedFusedVocabLoss(torch.autograd.Function):
    """Forward-backward unified chunked LM-head + Markov + CE/TV/Metrics loss.

    Performs batched draft+teacher ``lm_head`` projection, Markov logit update,
    unified Triton forward (with Pass-1 top-1 / exact top-5 / greedy acceptance
    / optional ``target_argmax``), 2D vocabulary-tiled backward gradient write,
    and compact backward matmuls one chunk at a time. When
    ``overlap_streams=True`` and multiple chunks are present on CUDA/NPU,
    double-buffers forward Cube GEMMs on the current stream with Vector Triton
    loss kernels on a secondary stream.
    """

    @staticmethod
    def forward(  # noqa: PLR0913
        ctx,
        active_hidden: torch.Tensor,
        markov_in: torch.Tensor | None,
        markov_w2_weight: torch.Tensor | None,
        lm_head_weight: torch.Tensor,
        active_target_hidden: torch.Tensor | None,
        labels: torch.Tensor | None,
        active_weights: torch.Tensor,
        finite_target_hidden: torch.Tensor | None,
        ce_loss_alpha: float,
        l1_loss_alpha: float,
        has_target: bool,
        teacher_ce: bool,
        compute_tv: bool,
        compute_greedy: bool,
        return_metrics: bool,
        return_top5: bool,
        chunk_size: int,
        use_triton: bool,
        compute_dtype: torch.dtype,
        grad_enabled: bool,
        check_ratio_overflow: bool,
        overlap_streams: bool,
    ):
        n_active = int(active_hidden.size(0))
        device = active_hidden.device
        has_markov = markov_in is not None and markov_w2_weight is not None
        has_ce_grad = bool(ce_loss_alpha > 0.0)
        has_tv_grad = bool(has_target and l1_loss_alpha > 0.0)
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
            n_active > 0
            and (needs_hidden_grad or needs_markov_in_grad or needs_markov_w2_grad)
            and (has_ce_grad or has_tv_grad)
        )

        ce_per_token = torch.empty(n_active, device=device, dtype=torch.float32)
        tv_per_token = torch.zeros(n_active, device=device, dtype=torch.float32)
        greedy_accept = torch.zeros(n_active, device=device, dtype=torch.float32)
        draft_argmax = torch.zeros(n_active, device=device, dtype=torch.long)
        top5_hit = torch.zeros(n_active, device=device, dtype=torch.bool)
        target_argmax = torch.zeros(n_active, device=device, dtype=torch.long)
        target_logits_valid = torch.zeros(n_active, device=device, dtype=torch.bool)

        ctx.hidden_dtype = active_hidden.dtype
        ctx.markov_in_dtype = markov_in.dtype if markov_in is not None else None
        ctx.markov_w2_dtype = (
            markov_w2_weight.dtype if markov_w2_weight is not None else None
        )

        if n_active == 0:
            zero = active_weights.new_zeros((), dtype=torch.float32)
            ctx.save_for_backward(None, None, None, zero)
            ctx.zero_hidden_meta = (
                (active_hidden.shape, active_hidden.dtype, device)
                if needs_hidden_grad
                else None
            )
            ctx.zero_markov_in_meta = (
                (markov_in.shape, markov_in.dtype, device)
                if (needs_markov_in_grad and markov_in is not None)
                else None
            )
            ctx.zero_markov_w2_meta = (
                (markov_w2_weight.shape, markov_w2_weight.dtype, device)
                if (needs_markov_w2_grad and markov_w2_weight is not None)
                else None
            )
            ctx.mark_non_differentiable(
                ce_per_token,
                tv_per_token,
                greedy_accept,
                draft_argmax,
                top5_hit,
                target_argmax,
                target_logits_valid,
            )
            return (
                zero,
                ce_per_token,
                tv_per_token,
                greedy_accept,
                draft_argmax,
                top5_hit,
                target_argmax,
                target_logits_valid,
            )

        weights_fp32 = active_weights.float()
        pre_draft_valid = torch.isfinite(active_hidden).all(dim=-1)
        if has_markov and markov_in is not None:
            pre_draft_valid = pre_draft_valid & torch.isfinite(markov_in).all(dim=-1)
        if has_target:
            assert active_target_hidden is not None
            if finite_target_hidden is None:
                finite_target_hidden = torch.isfinite(active_target_hidden).all(dim=-1)
        pre_ce_valid = (
            pre_draft_valid & finite_target_hidden
            if (teacher_ce and finite_target_hidden is not None)
            else pre_draft_valid
        )
        pre_ce_valid_f = pre_ce_valid.float()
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

        lm_w = lm_head_weight.detach().to(dtype=compute_dtype)
        mw2 = (
            markov_w2_weight.detach().to(dtype=compute_dtype)
            if has_markov and markov_w2_weight is not None
            else None
        )

        step_chunk = max(1, int(chunk_size))
        num_chunks = (n_active + step_chunk - 1) // step_chunk
        grad_dtype = torch.float32 if compute_dtype == torch.float16 else compute_dtype

        d_hidden = (
            torch.empty(
                (n_active, active_hidden.size(-1)),
                device=device,
                dtype=grad_dtype,
            )
            if (needs_hidden_grad and needs_any_grad)
            else None
        )
        d_markov_in = (
            torch.empty(
                (n_active, markov_in.size(-1)),
                device=device,
                dtype=grad_dtype,
            )
            if (needs_markov_in_grad and needs_any_grad and markov_in is not None)
            else None
        )
        need_dw2 = bool(
            needs_markov_w2_grad and needs_any_grad and markov_w2_weight is not None
        )
        single_chunk_direct_dw2 = bool(
            need_dw2
            and num_chunks == 1
            and compute_dtype != torch.float16
            and markov_w2_weight is not None
            and markov_w2_weight.dtype == compute_dtype
        )
        d_markov_w2_acc: torch.Tensor | None = None
        dw2_chunk_buf: torch.Tensor | None = None
        if need_dw2 and markov_w2_weight is not None and not single_chunk_direct_dw2:
            d_markov_w2_acc = torch.zeros(
                markov_w2_weight.shape,
                device=device,
                dtype=torch.float32,
            )
            if compute_dtype == torch.bfloat16:
                dw2_chunk_buf = torch.empty(
                    markov_w2_weight.shape,
                    device=device,
                    dtype=compute_dtype,
                )

        autocast_off: Any = (
            torch.autocast(device_type=device.type, enabled=False)
            if device.type in {"cuda", "npu", "cpu"}
            else nullcontext()
        )
        step_fn = _triton_chunk_vocab_step if use_triton else _eager_chunk_vocab_step

        def _forward_gemm_chunk(start: int, end: int):
            c = end - start
            draft_valid_c = pre_draft_valid[start:end]
            h_c = active_hidden[start:end].detach().to(dtype=compute_dtype)
            safe_h_c = torch.where(draft_valid_c.unsqueeze(-1), h_c, 0.0)

            target_valid_in_c: torch.Tensor | None = None
            both_logits: torch.Tensor | None = None
            if has_target and active_target_hidden is not None:
                assert finite_target_hidden is not None
                target_valid_in_c = finite_target_hidden[start:end]
                th_c = active_target_hidden[start:end].detach().to(dtype=compute_dtype)
                safe_th_c = torch.where(target_valid_in_c.unsqueeze(-1), th_c, 0.0)
                # Batched [2C, H] @ [H, V] streams frozen lm_head weight ONCE
                # per chunk instead of twice, with identical 2*C*V peak HBM.
                both_logits = F.linear(torch.cat((safe_h_c, safe_th_c), dim=0), lm_w)
                draft_logits_c = both_logits[:c]
                target_logits_c: torch.Tensor | None = both_logits[c:]
            else:
                draft_logits_c = F.linear(safe_h_c, lm_w)
                target_logits_c = None

            safe_m_in_c: torch.Tensor | None = None
            if has_markov and markov_in is not None and mw2 is not None:
                m_in_c = markov_in[start:end].detach().to(dtype=compute_dtype)
                safe_m_in_c = torch.where(draft_valid_c.unsqueeze(-1), m_in_c, 0.0)
                if device.type == "npu":
                    # On Ascend NPU, aclnnAddmm is ~2.5x slower than aclnnMm +
                    # in-place add_ for wide [C, R] @ [R, V] vocab projections.
                    draft_logits_c.add_(torch.mm(safe_m_in_c, mw2.t()))
                else:
                    draft_logits_c.addmm_(safe_m_in_c, mw2.t())

            return (
                draft_valid_c,
                target_valid_in_c,
                both_logits,
                draft_logits_c,
                target_logits_c,
                safe_m_in_c,
            )

        def _input_grad_chunk(
            d_logits_c: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
        ) -> None:
            if d_logits_c.dtype == weight.dtype:
                torch.mm(d_logits_c, weight, out=out)
                return
            # Accumulate in FP32 without materializing a full FP32 LM head.
            out.zero_()
            vocab_tile_size = 4096
            for start in range(0, weight.size(0), vocab_tile_size):
                tile = slice(start, start + vocab_tile_size)
                out.addmm_(d_logits_c[:, tile], weight[tile].float())

        def _backward_gemm_chunk(
            start: int,
            end: int,
            d_logits_c: torch.Tensor,
            safe_m_in_c: torch.Tensor | None,
        ) -> None:
            nonlocal d_markov_w2_acc
            if d_hidden is not None:
                _input_grad_chunk(d_logits_c, lm_w, d_hidden[start:end])
            if has_markov and mw2 is not None and safe_m_in_c is not None:
                if d_markov_in is not None:
                    _input_grad_chunk(d_logits_c, mw2, d_markov_in[start:end])
                if need_dw2:
                    if single_chunk_direct_dw2:
                        d_markov_w2_acc = torch.mm(d_logits_c.t(), safe_m_in_c)
                    elif d_markov_w2_acc is not None:
                        if dw2_chunk_buf is not None:
                            torch.mm(
                                d_logits_c.t(),
                                safe_m_in_c,
                                out=dw2_chunk_buf,
                            )
                            # In-place bf16 -> fp32 accumulate without a
                            # second full-size fp32 temporary tensor per chunk.
                            d_markov_w2_acc.add_(dw2_chunk_buf)
                        else:
                            # FP16 sums can overflow before backward divides
                            # by the token weight. Reduce directly in FP32.
                            d_markov_w2_acc.addmm_(
                                d_logits_c.t().float(), safe_m_in_c.float()
                            )

        def _loss_chunk(
            start: int,
            end: int,
            draft_valid_c: torch.Tensor,
            target_valid_in_c: torch.Tensor | None,
            draft_logits_c: torch.Tensor,
            target_logits_c: torch.Tensor | None,
            w_ce_vec: torch.Tensor,
            w_tv_vec: torch.Tensor,
            *,
            record_forward: bool,
        ) -> torch.Tensor | None:
            labels_c = (
                labels[start:end] if (not teacher_ce and labels is not None) else None
            )
            (
                ce_c,
                tv_c,
                greedy_c,
                d_arg_c,
                t5_c,
                t_arg_c,
                t_valid_c,
                d_logits_c,
            ) = step_fn(
                draft_logits_c,
                target_logits_c,
                labels_c,
                w_ce_vec[start:end],
                w_tv_vec[start:end],
                draft_valid_c,
                target_valid_in_c,
                has_target=has_target,
                teacher_ce=teacher_ce,
                compute_tv=compute_tv,
                compute_greedy=(compute_greedy if record_forward else False),
                return_metrics=(return_metrics if record_forward else False),
                return_top5=(return_top5 if record_forward else False),
                compute_grad=needs_any_grad,
                has_ce_grad=has_ce_grad,
                has_tv_grad=has_tv_grad,
            )
            if record_forward:
                ce_per_token[start:end] = ce_c
                if has_target:
                    if compute_tv:
                        tv_per_token[start:end] = tv_c
                    target_logits_valid[start:end] = t_valid_c
                    if compute_greedy:
                        greedy_accept[start:end] = greedy_c
                    if teacher_ce:
                        target_argmax[start:end] = t_arg_c
                if return_metrics or compute_greedy:
                    draft_argmax[start:end] = d_arg_c
                if return_metrics and return_top5:
                    top5_hit[start:end] = t5_c
            return d_logits_c

        def _run_chunks(
            w_ce_vec: torch.Tensor,
            w_tv_vec: torch.Tensor,
            *,
            record_forward: bool,
        ) -> None:
            pipeline = (
                _resolve_pipeline_streams(device, overlap_streams)
                if num_chunks > 1
                else None
            )
            if pipeline is None:
                for start in range(0, n_active, step_chunk):
                    end = min(start + step_chunk, n_active)
                    (
                        draft_valid_c,
                        target_valid_in_c,
                        both_logits,
                        draft_logits_c,
                        target_logits_c,
                        safe_m_in_c,
                    ) = _forward_gemm_chunk(start, end)
                    d_logits_c = _loss_chunk(
                        start,
                        end,
                        draft_valid_c,
                        target_valid_in_c,
                        draft_logits_c,
                        target_logits_c,
                        w_ce_vec,
                        w_tv_vec,
                        record_forward=record_forward,
                    )
                    del target_logits_c
                    if needs_any_grad and d_logits_c is not None:
                        _backward_gemm_chunk(start, end, d_logits_c, safe_m_in_c)
                    del both_logits, draft_logits_c, d_logits_c
                return

            # Double-buffered 2-stream pipeline:
            # - current_stream runs compute-bound forward GEMMs F_{k+1} while
            #   loss_stream runs Vector Triton forward + 2D backward L_k.
            # - Backward GEMMs B_k (especially narrow Markov projections and
            #   FP32 dw2 accumulation) contend with L_{k+1} on HBM/Vector units,
            #   so B_k runs on current_stream immediately after waiting for L_k.
            # Peak simultaneous vocab buffers in flight: strictly at most 2 chunks.
            stream_ctx, current_stream, loss_stream = pipeline
            setup_event = current_stream.record_event()
            loss_stream.wait_event(setup_event)

            first_end = min(step_chunk, n_active)
            cur_fwd: (
                tuple[
                    torch.Tensor,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor,
                    torch.Tensor | None,
                    torch.Tensor | None,
                ]
                | None
            ) = _forward_gemm_chunk(0, first_end)
            for start in range(0, n_active, step_chunk):
                end = min(start + step_chunk, n_active)
                assert cur_fwd is not None
                (
                    draft_valid_c,
                    target_valid_in_c,
                    both_logits,
                    draft_logits_c,
                    target_logits_c,
                    safe_m_in_c,
                ) = cur_fwd
                owner_buf = both_logits if both_logits is not None else draft_logits_c
                if owner_buf.device.type in {"cuda", "npu"} and hasattr(
                    owner_buf, "record_stream"
                ):
                    owner_buf.record_stream(loss_stream)
                ev_fwd_done = current_stream.record_event()

                with stream_ctx(loss_stream):
                    loss_stream.wait_event(ev_fwd_done)
                    d_logits_c = _loss_chunk(
                        start,
                        end,
                        draft_valid_c,
                        target_valid_in_c,
                        draft_logits_c,
                        target_logits_c,
                        w_ce_vec,
                        w_tv_vec,
                        record_forward=record_forward,
                    )
                    ev_loss_done = loss_stream.record_event()
                del target_logits_c

                next_start = end
                if next_start < n_active:
                    next_end = min(next_start + step_chunk, n_active)
                    next_fwd: (
                        tuple[
                            torch.Tensor,
                            torch.Tensor | None,
                            torch.Tensor | None,
                            torch.Tensor,
                            torch.Tensor | None,
                            torch.Tensor | None,
                        ]
                        | None
                    ) = _forward_gemm_chunk(next_start, next_end)
                else:
                    next_fwd = None

                current_stream.wait_event(ev_loss_done)
                if needs_any_grad and d_logits_c is not None:
                    if d_logits_c is not draft_logits_c:
                        # Out-of-place gradients were allocated on loss_stream.
                        d_logits_c.record_stream(current_stream)
                    _backward_gemm_chunk(start, end, d_logits_c, safe_m_in_c)
                del both_logits, draft_logits_c, d_logits_c, safe_m_in_c
                cur_fwd = next_fwd

        with torch.no_grad(), autocast_off:
            _run_chunks(w_ce_all, w_tv_all, record_forward=True)
            dw2_chunk_buf = None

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

            # Only FP16 (max 65504) can overflow post-projection logits; skip the
            # host-device sync completely in BF16/FP32 unless explicitly requested.
            if (
                check_ratio_overflow
                and needs_any_grad
                and has_ce_grad
                and has_tv_grad
                and not teacher_ce
            ):
                ratio_delta = (
                    actual_ce_den * pre_l1_den - actual_l1_den * pre_ce_den
                ).abs()
                ratio_tol = 1e-6 * (actual_ce_den * pre_l1_den).clamp(min=1e-6)
                if bool((l1_weight_sum > 0.0) & (ratio_delta > ratio_tol)):
                    if d_markov_w2_acc is not None and not single_chunk_direct_dw2:
                        d_markov_w2_acc.zero_()
                        if compute_dtype == torch.bfloat16:
                            dw2_chunk_buf = torch.empty(
                                markov_w2_weight.shape,  # type: ignore[union-attr]
                                device=device,
                                dtype=compute_dtype,
                            )
                    w_ce_exact = float(ce_loss_alpha) * weights_fp32 * finite_ce.float()
                    w_tv_exact = (
                        (2.0 * float(l1_loss_alpha))
                        * (actual_ce_den / actual_l1_den)
                        * weights_fp32
                        * (finite_ce & effective_target_valid).float()
                    )
                    _run_chunks(w_ce_exact, w_tv_exact, record_forward=False)

            combined_loss = ce_loss_scalar * float(
                ce_loss_alpha
            ) + l1_loss_scalar * float(l1_loss_alpha)

            final_den = actual_ce_den if has_ce_grad else actual_l1_den
            inv_den = (1.0 / final_den).to(dtype=torch.float32)

        ctx.save_for_backward(d_hidden, d_markov_in, d_markov_w2_acc, inv_den)
        ctx.zero_hidden_meta = (
            (active_hidden.shape, active_hidden.dtype, device)
            if (needs_hidden_grad and not needs_any_grad)
            else None
        )
        ctx.zero_markov_in_meta = (
            (markov_in.shape, markov_in.dtype, device)
            if (needs_markov_in_grad and not needs_any_grad and markov_in is not None)
            else None
        )
        ctx.zero_markov_w2_meta = (
            (markov_w2_weight.shape, markov_w2_weight.dtype, device)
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
            draft_argmax,
            top5_hit,
            target_argmax,
            effective_target_valid,
        )
        return (
            combined_loss,
            ce_per_token,
            tv_per_token,
            greedy_accept,
            draft_argmax,
            top5_hit,
            target_argmax,
            effective_target_valid,
        )

    @staticmethod
    def backward(ctx, grad_combined_loss, *_unused):
        d_hidden, d_markov_in, d_markov_w2, inv_den = ctx.saved_tensors
        # Fuse inv_den * grad_output once in FP32 so FP16 GradScaler scales (e.g.
        # 65536) cannot overflow and compact gradients are scaled only once.
        total_scale = grad_combined_loss.float() * inv_den
        if d_hidden is not None:
            g_hidden = (d_hidden.float() * total_scale).to(dtype=ctx.hidden_dtype)
        elif ctx.zero_hidden_meta is not None:
            shape, dtype, dev = ctx.zero_hidden_meta
            g_hidden = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            g_hidden = None

        if d_markov_in is not None:
            g_markov_in = (d_markov_in.float() * total_scale).to(
                dtype=ctx.markov_in_dtype
            )
        elif ctx.zero_markov_in_meta is not None:
            shape, dtype, dev = ctx.zero_markov_in_meta
            g_markov_in = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            g_markov_in = None

        if d_markov_w2 is not None:
            g_markov_w2 = (d_markov_w2.float() * total_scale).to(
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
            None,  # active_target_hidden
            None,  # labels
            None,  # active_weights
            None,  # finite_target_hidden
            None,  # ce_loss_alpha
            None,  # l1_loss_alpha
            None,  # has_target
            None,  # teacher_ce
            None,  # compute_tv
            None,  # compute_greedy
            None,  # return_metrics
            None,  # return_top5
            None,  # chunk_size
            None,  # use_triton
            None,  # compute_dtype
            None,  # grad_enabled
            None,  # check_ratio_overflow
            None,  # overlap_streams
        )


def fused_chunked_vocab_loss(
    *,
    active_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    active_weights: torch.Tensor,
    markov_in: torch.Tensor | None = None,
    markov_w2_weight: torch.Tensor | None = None,
    active_target_hidden: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    finite_target_hidden: torch.Tensor | None = None,
    ce_loss_alpha: float = 1.0,
    l1_loss_alpha: float = 0.0,
    has_target: bool = False,
    teacher_ce: bool = False,
    compute_tv: bool = False,
    compute_greedy: bool = False,
    return_metrics: bool = True,
    return_top5: bool = True,
    chunk_size: int = 1024,
    validate_labels: bool = True,
    use_triton: bool | None = None,
    check_ratio_overflow: bool | None = None,
    overlap_streams: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute chunked fused LM-head + Markov + CE/TV/Metrics + compact gradients.

    Supports both observed-label CE (``teacher_ce=False``) and teacher-argmax CE
    (``teacher_ce=True``), computes exact top-1 / top-5 / greedy acceptance
    inside the Triton kernel without materializing ``[N_active, V]`` logits or
    calling ``torch.topk``, and streams the frozen ``lm_head_weight`` once per
    chunk via batched draft+teacher projection.
    """
    device = active_hidden.device
    if use_triton is None:
        use_triton = fused_loss_capability(device).available
    if teacher_ce and not has_target:
        raise ValueError("teacher_ce=True requires has_target=True")
    if has_target and active_target_hidden is None:
        raise ValueError("has_target=True requires active_target_hidden")
    if active_hidden.ndim != 2:
        raise ValueError("active_hidden must have shape [tokens, hidden]")
    tokens, hidden = active_hidden.shape
    if (
        lm_head_weight.ndim != 2
        or lm_head_weight.size(1) != hidden
        or not lm_head_weight.size(0)
    ):
        raise ValueError(
            "lm_head_weight must have shape [vocab, hidden] with nonempty vocab"
        )
    if active_weights.shape != (tokens,):
        raise ValueError("active_weights must have shape [tokens]")
    if (
        active_target_hidden is not None
        and active_target_hidden.shape != active_hidden.shape
    ):
        raise ValueError("active_target_hidden must match active_hidden shape")
    if finite_target_hidden is not None and (
        finite_target_hidden.shape != (tokens,)
        or finite_target_hidden.dtype != torch.bool
    ):
        raise ValueError("finite_target_hidden must be bool with shape [tokens]")
    if (markov_in is None) != (markov_w2_weight is None):
        raise ValueError("markov_in and markov_w2_weight must be provided together")
    if markov_in is not None and markov_w2_weight is not None:
        if markov_in.ndim != 2 or markov_in.size(0) != tokens:
            raise ValueError("markov_in must have shape [tokens, rank]")
        if markov_w2_weight.shape != (lm_head_weight.size(0), markov_in.size(1)):
            raise ValueError("markov_w2_weight must have shape [vocab, rank]")
    for name, tensor in (
        ("lm_head_weight", lm_head_weight),
        ("active_weights", active_weights),
        ("active_target_hidden", active_target_hidden),
        ("finite_target_hidden", finite_target_hidden),
        ("markov_in", markov_in),
        ("markov_w2_weight", markov_w2_weight),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"{name} and active_hidden must be on the same device")
    if not teacher_ce:
        if labels is None:
            raise ValueError("labels are required when teacher_ce=False")
        if labels.shape != active_hidden.shape[:1] or labels.dtype != torch.long:
            raise ValueError("labels must be int64 with shape [tokens]")
        if labels.device != device:
            raise ValueError("labels and active_hidden must be on the same device")
        if (
            validate_labels
            and labels.numel() > 0
            and bool(((labels < 0) | (labels >= lm_head_weight.size(0))).any())
        ):
            raise ValueError("labels contain an index outside the vocabulary")

    compute_dtype = _resolve_compute_dtype(device, active_hidden.dtype)
    grad_enabled = bool(torch.is_grad_enabled())
    effective_compute_tv = bool(compute_tv or (has_target and l1_loss_alpha > 0.0))
    overflow_check = (
        compute_dtype == torch.float16
        if check_ratio_overflow is None
        else bool(check_ratio_overflow)
    )
    return _ChunkedFusedVocabLoss.apply(
        active_hidden,
        markov_in,
        markov_w2_weight,
        lm_head_weight,
        active_target_hidden,
        labels,
        active_weights,
        finite_target_hidden,
        float(ce_loss_alpha),
        float(l1_loss_alpha),
        bool(has_target),
        bool(teacher_ce),
        effective_compute_tv,
        bool(compute_greedy),
        bool(return_metrics),
        bool(return_top5),
        max(1, int(chunk_size)),
        bool(use_triton),
        compute_dtype,
        grad_enabled,
        overflow_check,
        bool(overlap_streams),
    )
