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
_N_STATS = 5


@dataclass(frozen=True)
class FusedLossCapability:
    available: bool
    backend: FusedLossBackend | None
    reason: str | None = None


def fused_loss_capability(device: torch.device) -> FusedLossCapability:
    device = torch.device(device)
    if device.type not in {"cuda", "npu"}:
        return FusedLossCapability(
            False, None, f"unsupported device type {device.type!r}"
        )
    backend: FusedLossBackend = "ascend" if device.type == "npu" else "cuda"
    if triton is None:
        return FusedLossCapability(False, backend, "Triton is not importable")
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
    return FusedLossCapability(True, backend)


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


def _next_power_of_2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def _calculate_settings(
    n_cols: int,
    device: torch.device,
    max_size_npu: int = MAX_FUSED_SIZE_NPU,
) -> tuple[int, int]:
    """Match speculators' deterministic fused-loss launch policy."""
    max_size = max_size_npu if device.type == "npu" else MAX_FUSED_SIZE
    block_size = min(_next_power_of_2(n_cols), max_size)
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


if triton is not None:
    _OP_LABEL_CE = tl.constexpr(0)
    _OP_TV = tl.constexpr(1)
    _OP_TV_CE = tl.constexpr(2)

    @triton.jit
    def _online_stats(
        row_ptr, n_cols, BLOCK_SIZE: tl.constexpr, GET_LABEL: tl.constexpr
    ):
        m = float("-inf")
        d = 0.0
        label = 0
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_cols
            x = tl.load(row_ptr + offsets, mask=mask, other=float("-inf")).cast(
                tl.float32
            )
            block_max = tl.max(tl.where(mask, x, float("-inf")))
            if GET_LABEL:
                block_label = tl.min(tl.where(mask & (x == block_max), offsets, n_cols))
                label = tl.where(block_max > m, block_label, label)
            m_new = tl.maximum(m, block_max)
            # Avoid (-inf) - (-inf) = NaN when leading tiles are all -inf while
            # still propagating any NaN element inside the tile.
            safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
            d = d * tl.exp(m - safe_m_new) + tl.sum(
                tl.where(mask, tl.exp(x - safe_m_new), 0.0)
            )
            m = m_new
        return m, d, label

    @triton.jit
    def _loss_forward_kernel(
        logits_ptr,
        targets_ptr,
        labels_ptr,
        loss_ptr,
        ce_loss_ptr,
        stats_ptr,
        stats_row,
        n_cols,
        OP: tl.constexpr,
        AVERAGE_TIES: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        logits_ptr += pid * n_cols
        m_d, z_d, _ = _online_stats(logits_ptr, n_cols, BLOCK_SIZE, False)
        lse_d = m_d + tl.log(z_d)
        tl.store(stats_ptr + pid, m_d)
        tl.store(stats_ptr + stats_row + pid, z_d)

        if OP == _OP_LABEL_CE:
            label = tl.load(labels_ptr + pid).to(tl.int64)
            target_logit = tl.load(logits_ptr + label).cast(tl.float32)
            tl.store(loss_ptr + pid, lse_d - target_logit)
            tl.store(stats_ptr + 4 * stats_row + pid, label.to(tl.float32))
        else:
            targets_ptr += pid * n_cols
            m_t, z_t, label = _online_stats(
                targets_ptr, n_cols, BLOCK_SIZE, OP == _OP_TV_CE
            )
            if OP == _OP_TV_CE:
                target_logit = tl.load(logits_ptr + label).cast(tl.float32)
                tl.store(ce_loss_ptr + pid, lse_d - target_logit)
                tl.store(stats_ptr + 5 * stats_row + pid, label.to(tl.float32))
            lse_t = m_t + tl.log(z_t)
            tl.store(stats_ptr + 2 * stats_row + pid, m_t)
            tl.store(stats_ptr + 3 * stats_row + pid, z_t)
            overlap = 0.0
            draft_small = 0.0
            for i in range(0, n_cols, BLOCK_SIZE):
                offsets = i + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_cols
                x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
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
            tl.store(loss_ptr + pid, 1.0 - overlap)
            tl.store(stats_ptr + 4 * stats_row + pid, draft_small)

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
        AVERAGE_TIES: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        logits_ptr += pid * n_cols
        grad_in_ptr += pid * n_cols
        go = tl.load(grad_out_ptr + pid).cast(tl.float32)
        ce_go = 0.0
        if OP == _OP_TV_CE:
            ce_go = tl.load(ce_grad_out_ptr + pid).cast(tl.float32)
        if go == 0.0 and ce_go == 0.0:
            for i in range(0, n_cols, BLOCK_SIZE):
                offsets = i + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_cols
                tl.store(grad_in_ptr + offsets, 0.0, mask=mask)
            return
        m_d = tl.load(stats_ptr + pid)
        z_d = tl.load(stats_ptr + stats_row + pid)
        lse_d = m_d + tl.log(z_d)
        extra = tl.load(stats_ptr + 4 * stats_row + pid)
        if OP != _OP_LABEL_CE:
            targets_ptr += pid * n_cols
            m_t = tl.load(stats_ptr + 2 * stats_row + pid)
            z_t = tl.load(stats_ptr + 3 * stats_row + pid)
            lse_t = m_t + tl.log(z_t)
        if OP == _OP_LABEL_CE:
            target_idx = extra.to(tl.int32)
        if OP == _OP_TV_CE:
            target_idx = tl.load(stats_ptr + 5 * stats_row + pid).to(tl.int32)

        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_cols
            x = tl.load(logits_ptr + offsets, mask=mask, other=0.0).cast(tl.float32)
            dp = tl.exp(x - lse_d)
            if OP == _OP_LABEL_CE:
                grad = dp - (offsets == target_idx).to(tl.float32)
            else:
                y = tl.load(targets_ptr + offsets, mask=mask, other=0.0).cast(
                    tl.float32
                )
                tp = tl.exp(y - lse_t)
                if AVERAGE_TIES:
                    selected = tl.where(dp < tp, 1.0, tl.where(dp == tp, 0.5, 0.0))
                else:
                    selected = (dp <= tp).to(tl.float32)
                grad = -dp * (selected - extra)
            result = go * grad
            if OP == _OP_TV_CE:
                result += ce_go * (dp - (offsets == target_idx).to(tl.float32))
            tl.store(grad_in_ptr + offsets, result, mask=mask)

    class _FusedLoss(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, targets, labels, op, average_ties):
            rows, vocab = logits.shape
            logits_flat = logits.contiguous()
            targets_flat = targets.contiguous() if targets is not None else None
            labels_flat = labels.contiguous() if labels is not None else None
            loss = torch.empty(rows, device=logits.device, dtype=torch.float32)
            joint = op == _OP_TV_CE.value
            ce_loss = torch.empty_like(loss) if joint else None
            stats = torch.empty(
                _N_STATS + int(joint), rows, device=logits.device, dtype=torch.float32
            )
            block_size, num_warps = _calculate_settings(vocab, logits.device)
            _loss_forward_kernel[(rows,)](
                logits_flat,
                targets_flat,
                labels_flat,
                loss,
                ce_loss,
                stats,
                stats.stride(0),
                vocab,
                OP=op,
                AVERAGE_TIES=average_ties,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            ctx.save_for_backward(logits_flat, targets_flat, stats)
            ctx.op = op
            ctx.average_ties = average_ties
            ctx.settings = (block_size, num_warps)
            return (loss, ce_loss) if joint else loss

        @staticmethod
        def backward(ctx, grad_output, ce_grad_output=None):
            logits, targets, stats = ctx.saved_tensors
            rows, vocab = logits.shape
            block_size, num_warps = ctx.settings
            grad_logits = torch.empty_like(logits)
            _loss_backward_kernel[(rows,)](
                logits,
                targets,
                grad_logits,
                grad_output.contiguous(),
                ce_grad_output.contiguous() if ce_grad_output is not None else None,
                stats,
                stats.stride(0),
                vocab,
                OP=ctx.op,
                AVERAGE_TIES=ctx.average_ties,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            return grad_logits, None, None, None, None


def fused_label_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    _validate_logits(logits, "logits")
    if labels.shape != logits.shape[:1] or labels.dtype != torch.long:
        raise ValueError("labels must be int64 with shape [tokens]")
    if labels.device != logits.device:
        raise ValueError("labels and logits must be on the same device")
    if bool(((labels < 0) | (labels >= logits.size(1))).any()):
        raise ValueError("labels contain an index outside the vocabulary")
    return _FusedLoss.apply(logits, None, labels, _OP_LABEL_CE.value, False)


def fused_total_variation(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    average_ties: bool = False,
) -> torch.Tensor:
    _validate_logits(draft_logits, "draft_logits")
    _validate_logits(target_logits, "target_logits")
    if draft_logits.shape != target_logits.shape:
        raise ValueError("draft_logits and target_logits must have identical shapes")
    if draft_logits.device != target_logits.device:
        raise ValueError("draft_logits and target_logits must be on the same device")
    return _FusedLoss.apply(
        draft_logits, target_logits.detach(), None, _OP_TV.value, average_ties
    )


def fused_total_variation_and_teacher_ce(
    draft_logits: torch.Tensor, target_logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit-temperature TV and teacher-top-1 CE with one logits gradient."""
    _validate_logits(draft_logits, "draft_logits")
    _validate_logits(target_logits, "target_logits")
    if (
        draft_logits.shape != target_logits.shape
        or draft_logits.device != target_logits.device
    ):
        raise ValueError("Joint TV and CE require matching draft and target logits")
    return _FusedLoss.apply(
        draft_logits, target_logits.detach(), None, _OP_TV_CE.value, True
    )
