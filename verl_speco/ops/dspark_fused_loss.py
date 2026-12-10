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
from dataclasses import dataclass
from typing import Literal

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only development and eager fallback.
    triton = None
    tl = None


FusedLossBackend = Literal["cuda", "ascend"]
MAX_FUSED_SIZE = 131072
MAX_FUSED_SIZE_NPU = 4096
_N_STATS = 3  # draft LSE, target LSE, label or TV derivative statistic
_CAPABILITY_CACHE: dict[tuple[str, int | None, int], FusedLossCapability] = {}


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
        stats_row,
        n_cols,
        OP: tl.constexpr,
        IS_JOINT: tl.constexpr,
        AVERAGE_TIES: tl.constexpr,
        RETURN_ARGMAX: tl.constexpr,
        RETURN_TOP5: tl.constexpr,
        COMPUTE_TV: tl.constexpr,
        STORE_TARGET_LABEL: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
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
            m_d, z_d, draft_argmax, _ = _online_stats(
                logits_ptr, n_cols, BLOCK_SIZE, RETURN_ARGMAX, False, 0.0, 0
            )
            lse_d = m_d + tl.log(z_d)
            tl.store(stats_ptr + pid, lse_d)
            targets_ptr += pid * n_cols
            m_t, z_t, teacher_label, _ = _online_stats(
                targets_ptr, n_cols, BLOCK_SIZE, OP == _OP_TV_CE, False, 0.0, 0
            )
            label_i32 = 0
            target_logit = 0.0
            if OP == _OP_TV_CE:
                label_i32 = teacher_label.to(tl.int32)
                label_i64 = label_i32.to(tl.int64)
                target_logit = tl.load(logits_ptr + label_i64).cast(tl.float32)
                tl.store(ce_loss_ptr + pid, lse_d - target_logit)
                tl.store(stats_ptr + 3 * stats_row + pid, label_i64.to(tl.float32))
                if STORE_TARGET_LABEL:
                    tl.store(target_label_ptr + pid, label_i64)
            if OP == _OP_TV_LABEL_CE:
                raw_label = tl.load(labels_ptr + pid).to(tl.int64)
                label_i64 = tl.minimum(tl.maximum(raw_label, 0), n_cols - 1)
                label_i32 = label_i64.to(tl.int32)
                target_logit = tl.load(logits_ptr + label_i64).cast(tl.float32)
                tl.store(ce_loss_ptr + pid, lse_d - target_logit)
                tl.store(stats_ptr + 3 * stats_row + pid, label_i64.to(tl.float32))
            lse_t = m_t + tl.log(z_t)
            tl.store(stats_ptr + stats_row + pid, lse_t)
            if RETURN_ARGMAX:
                tl.store(draft_argmax_ptr + pid, draft_argmax.to(tl.int64))
            if not COMPUTE_TV and not RETURN_TOP5:
                return
            overlap = 0.0
            draft_small = 0.0
            rank_count = 0
            for i in range(0, n_cols, BLOCK_SIZE):
                offsets = i + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_cols
                x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
                # Reduce rank_count before loading y/dp/tp to keep Ascend UB peak minimal.
                if RETURN_TOP5:
                    higher = mask & (
                        (x > target_logit)
                        | ((x == target_logit) & (offsets < label_i32))
                    )
                    rank_count += tl.sum(higher.to(tl.int32))
                if COMPUTE_TV:
                    y = tl.load(targets_ptr + offsets, mask=mask, other=0.0).cast(
                        tl.float32
                    )
                    dp = tl.exp(x - lse_d)
                    tp = tl.exp(y - lse_t)
                    overlap += tl.sum(tl.where(mask, tl.minimum(dp, tp), 0.0))
                    if AVERAGE_TIES:
                        selected = tl.where(dp < tp, 1.0, tl.where(dp == tp, 0.5, 0.0))
                        draft_small += tl.sum(tl.where(mask, selected * dp, 0.0))
                    else:
                        draft_small += tl.sum(tl.where(mask & (dp <= tp), dp, 0.0))
            if COMPUTE_TV:
                tl.store(loss_ptr + pid, 1.0 - overlap)
                tl.store(stats_ptr + 2 * stats_row + pid, draft_small)
            if RETURN_TOP5:
                tl.store(top5_hit_ptr + pid, (rank_count < 5).to(tl.int32))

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
        OP: tl.constexpr,
        IS_JOINT: tl.constexpr,
        HAS_TV_GRAD: tl.constexpr,
        HAS_CE_GRAD: tl.constexpr,
        AVERAGE_TIES: tl.constexpr,
        INPLACE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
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
        offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        if go == 0.0 and ce_go == 0.0:
            if INPLACE:
                tl.store(logits_ptr + offsets, 0.0, mask=mask)
            else:
                tl.store(grad_in_ptr + offsets, 0.0, mask=mask)
            return
        lse_d = tl.load(stats_ptr + pid)
        if OP == _OP_LABEL_CE or HAS_TV_GRAD:
            extra = tl.load(stats_ptr + 2 * stats_row + pid)
        if HAS_TV_GRAD:
            targets_ptr += pid * n_cols
            lse_t = tl.load(stats_ptr + stats_row + pid)
        target_idx = 0
        if OP == _OP_LABEL_CE:
            target_idx = extra.to(tl.int32)
        if IS_JOINT:
            target_idx = tl.load(stats_ptr + 3 * stats_row + pid).to(tl.int32)

        x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
        dp = tl.exp(x - lse_d)
        if OP == _OP_LABEL_CE:
            result = go * (dp - (offsets == target_idx).to(tl.float32))
        else:
            result = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
            if HAS_TV_GRAD:
                y = tl.load(targets_ptr + offsets, mask=mask, other=0.0).cast(
                    tl.float32
                )
                tp = tl.exp(y - lse_t)
                if AVERAGE_TIES:
                    selected = tl.where(dp < tp, 1.0, tl.where(dp == tp, 0.5, 0.0))
                else:
                    selected = (dp <= tp).to(tl.float32)
                result = go * (-dp * (selected - extra))
            if IS_JOINT and HAS_CE_GRAD:
                result = result + ce_go * (dp - (offsets == target_idx).to(tl.float32))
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
            if rows > 0:
                _loss_forward_kernel[(rows,)](
                    logits_flat,
                    targets_flat,
                    labels_flat,
                    loss,
                    ce_loss,
                    stats,
                    draft_argmax,
                    top5_hit,
                    target_label,
                    stats.stride(0),
                    vocab,
                    OP=op,
                    IS_JOINT=joint,
                    AVERAGE_TIES=average_ties,
                    RETURN_ARGMAX=return_metrics,
                    RETURN_TOP5=top5_hit is not None,
                    COMPUTE_TV=compute_tv,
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
            _loss_backward_kernel[(rows, triton.cdiv(vocab, block_size))](
                logits,
                targets,
                None if ctx.inplace_grad else grad_logits,
                grad_output.contiguous() if grad_output is not None else None,
                ce_grad_output.contiguous() if ce_grad_output is not None else None,
                stats,
                stats.stride(0),
                vocab,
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
