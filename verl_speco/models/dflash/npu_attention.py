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
"""Ascend NPU fused primitives and split sparse attention for DFlash backbones.

DFlash / DSpark / Domino / DFlash2 training attention attends over a dual-source
key/value sequence ``[context, draft]`` where each draft block of length ``K``
attends only to:

1. Context keys preceding its anchor (optionally capped by a sliding window and
   isolated by ``document_ids``), and
2. Draft keys strictly inside its own ``K x K`` block (or only its own self key
   when the block is a dummy anchor with ``block_keep_mask == False``).

On non-CUDA devices the baseline builds a full ``[B, 1, draft_len, ctx+draft]``
dense boolean mask, repeats KV heads across GQA groups, and dispatches to
``F.scaled_dot_product_attention``. On Ascend 910B that forces ``inner_precise=2``,
re-inverts the full dense mask every layer, copies 4x GQA KV tensors, and spends
~67% of attention FLOPs computing the 99.8%-zero ``draft_len x draft_len``
quadrant (plus cross-document zeros when packed).

This module implements an exact split formulation in contiguous ``BSND`` layout:

- **Context branch**: native-GQA ``torch_npu.npu_fusion_attention`` (with
  optional per-document contiguous slicing when ``B == 1`` and packed
  ``document_ids`` isolate multiple documents) using ``sparse_mode=1`` and
  ``inner_precise=0`` (guaranteed non-empty rows via safe key-0 unmasking).
- **Block-local branch**: supports both zero-copy ``BSND``
  ``torch_npu.npu_fusion_attention`` over ``[B * num_blocks, K, Nq, D]``
  (``block_impl="fa"``) and zero-repeat GQA ``torch.bmm`` over
  ``[B * num_blocks * Nkv, G * K, K]`` with saved local probabilities
  (``block_impl="bmm"``, skipping ``QK^T`` recomputation in backward).
- **Exact merge & backward**: FP32 online-softmax statistics merge producing
  exact global ``(O_global, softmax_max_global, softmax_sum_global)``, paired
  with a custom ``torch.autograd.Function`` that passes the merged global
  statistics into ``torch_npu.npu_fusion_attention_grad`` (CANN 8.5 & 9.0
  compatible) and computes exact global-LSE gradients for the block-local branch.

Also provides Ascend 910B guarded wrappers for ``torch_npu.npu_rms_norm`` and
``torch_npu.npu_rotary_mul`` with automatic eager fallback.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch

_FALSEY_ENV_VALUES = frozenset({"0", "false", "no", "off", "eager", "disabled"})
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on", "npu", "enabled"})

# Ascend A2/A3 supported (input, weight) dtype pairs for torch_npu.npu_rms_norm
# (CANN 8.5 & 9.0). (FP32, BF16) and (FP32, FP16) are excluded because A2 only
# supports mixed precision when weight is FP32 and activation is FP16/BF16.
_NPU_RMS_NORM_DTYPE_PAIRS = frozenset(
    {
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    }
)
_NPU_SUPPORTED_FLOAT_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})
_FA_TOKEN_MAX = 2147483647
_MAX_PER_DOC_SLICES = 16
_PER_DOC_AREA_RATIO_THRESHOLD = 0.70

_TORCH_NPU_SENTINEL = object()
_TORCH_NPU_MODULE = _TORCH_NPU_SENTINEL


def _get_torch_npu():
    """Lazily import ``torch_npu`` without failing on CPU/non-NPU hosts."""
    global _TORCH_NPU_MODULE
    if _TORCH_NPU_MODULE is _TORCH_NPU_SENTINEL:
        try:
            import torch_npu  # type: ignore[import-not-found]
        except Exception:
            _TORCH_NPU_MODULE = None
        else:
            _TORCH_NPU_MODULE = torch_npu
    return _TORCH_NPU_MODULE


def _env_flag_enabled(env_name: str, default: bool = True) -> bool:
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _FALSEY_ENV_VALUES:
        return False
    if value in _TRUTHY_ENV_VALUES or value == "auto":
        return True
    return default


def npu_split_attention_available() -> bool:
    """Return True when NPU split attention is enabled and kernels exist."""
    if not _env_flag_enabled("VERL_SPECO_DFLASH_NPU_ATTENTION", default=True):
        return False
    torch_npu = _get_torch_npu()
    return (
        torch_npu is not None
        and hasattr(torch_npu, "npu_fusion_attention")
        and hasattr(torch_npu, "npu_fusion_attention_grad")
    )


def npu_rms_norm_available() -> bool:
    """Return True when fused ``torch_npu.npu_rms_norm`` is enabled and present."""
    if not _env_flag_enabled("VERL_SPECO_DFLASH_NPU_RMS_NORM", default=True):
        return False
    torch_npu = _get_torch_npu()
    return torch_npu is not None and hasattr(torch_npu, "npu_rms_norm")


def npu_rotary_mul_available() -> bool:
    """Return True when fused ``torch_npu.npu_rotary_mul`` is enabled and present."""
    if not _env_flag_enabled("VERL_SPECO_DFLASH_NPU_ROPE", default=True):
        return False
    torch_npu = _get_torch_npu()
    return torch_npu is not None and hasattr(torch_npu, "npu_rotary_mul")


def npu_per_doc_context_enabled() -> bool:
    """Return True when per-document context slicing is enabled for packed B=1."""
    return _env_flag_enabled("VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT", default=True)


def dflash_fuse_kv_input_enabled() -> bool:
    """Return True when context/draft hidden states are concatenated before KV proj."""
    return _env_flag_enabled("VERL_SPECO_DFLASH_FUSE_KV_INPUT", default=True)


def dflash_block_attn_impl() -> str:
    """Select block-local draft attention implementation: ``'fa'`` or ``'bmm'``.

    Defaults to ``'bmm'`` (saved-probability zero-recompute GQA bmm), and can be
    switched to ``'fa'`` (``npu_fusion_attention`` on ``[B*num_blocks, K, N, D]``)
    via ``VERL_SPECO_DFLASH_NPU_BLOCK_IMPL=fa`` for direct A/B benchmarking.
    """
    raw = os.environ.get("VERL_SPECO_DFLASH_NPU_BLOCK_IMPL", "").strip().lower()
    if raw in {"fa", "fusion_attention"}:
        return "fa"
    return "bmm"


def should_use_dflash_split_attention(draft_model, device: torch.device) -> bool:
    """Return True when ``draft_model`` on ``device`` should use NPU split attention."""
    if device.type != "npu":
        return False
    unwrapped = getattr(draft_model, "module", draft_model)
    if not getattr(unwrapped, "_supports_dflash_split_attention", False):
        return False
    if not npu_split_attention_available():
        return False
    cfg = getattr(unwrapped, "config", None)
    if cfg is not None:
        num_heads = int(getattr(cfg, "num_attention_heads", 0))
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", 0))
        head_dim = int(
            getattr(
                cfg,
                "head_dim",
                int(getattr(cfg, "hidden_size", 0)) // max(num_heads, 1),
            )
        )
        if (
            num_heads <= 0
            or num_heads > 256
            or num_kv_heads <= 0
            or num_heads % num_kv_heads != 0
            or head_dim <= 0
            or head_dim > 768
        ):
            return False
    return True


def apply_dflash_rms_norm(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Apply RMSNorm using ``torch_npu.npu_rms_norm`` on NPU when supported.

    Falls back cleanly to the exact FP32-variance eager formula on CPU, non-NPU
    accelerators, 1D tensors, or unsupported dtype pairs.
    """
    if (
        hidden_states.device.type == "npu"
        and hidden_states.ndim >= 2
        and hidden_states.ndim <= 8
        and (hidden_states.dtype, weight.dtype) in _NPU_RMS_NORM_DTYPE_PAIRS
        and npu_rms_norm_available()
    ):
        torch_npu = _get_torch_npu()
        return torch_npu.npu_rms_norm(hidden_states, weight, float(eps))[0]

    input_dtype = hidden_states.dtype
    hidden_f32 = hidden_states.to(torch.float32)
    variance = hidden_f32.pow(2).mean(-1, keepdim=True)
    hidden_f32 = hidden_f32 * torch.rsqrt(variance + eps)
    return weight * hidden_f32.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_dflash_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply half-mode RoPE to 4D ``[B, S, N, D]`` tensors with ``[B, S, 1, D]`` cos/sin.

    Uses ``torch_npu.npu_rotary_mul(..., rotary_mode="half")`` on Ascend NPU
    when shape, alignment (32-byte last dim), and dtype satisfy A2 constraints;
    otherwise falls back to eager ``(x * cos) + (rotate_half(x) * sin)``.
    """
    if (
        x.device.type == "npu"
        and x.ndim == 4
        and cos.ndim == 4
        and sin.ndim == 4
        and x.dtype in _NPU_SUPPORTED_FLOAT_DTYPES
        and x.shape[0] < 1000
        and x.shape[2] < 1000
        and 0 < x.shape[-1] < 896
        and x.shape[-1] % 2 == 0
        and (x.shape[-1] * x.element_size()) % 32 == 0
        and npu_rotary_mul_available()
    ):
        torch_npu = _get_torch_npu()
        return torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode="half")
    return (x * cos) + (_rotate_half(x) * sin)


def _expand_blocks_to_rows_2d(tensor: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expand ``[B, num_blocks]`` -> ``[B, num_blocks * block_size]`` without RepeatInterleave."""
    bsz, num_blocks = tensor.shape
    return (
        tensor.unsqueeze(2)
        .expand(bsz, num_blocks, block_size)
        .reshape(bsz, num_blocks * block_size)
        .contiguous()
    )


def _expand_blocks_to_mask_4d(tensor: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expand ``[B, num_blocks, kv_len]`` -> ``[B, 1, num_blocks * block_size, kv_len]``."""
    bsz, num_blocks, kv_len = tensor.shape
    return (
        tensor.unsqueeze(2)
        .expand(bsz, num_blocks, block_size, kv_len)
        .reshape(bsz, 1, num_blocks * block_size, kv_len)
        .contiguous()
    )


@dataclass(frozen=True)
class _DocContextSlice:
    """Contiguous query-and-context slice for one packed document (``B == 1``)."""

    q_start: int
    q_end: int
    kv_start: int
    kv_end: int
    # [1, 1, q_end - q_start, kv_end - kv_start] bool, True = mask out.
    atten_mask: torch.Tensor
    # [1, q_end - q_start] bool, True iff row sees >= 1 real context key.
    row_has_ctx: torch.Tensor
    # True when every row inside [q_start, q_end) sees >= 1 real context key,
    # enabling zero-SelectV2 forward merge and zero-copy backward slicing.
    all_have_ctx: bool = False


@dataclass(frozen=True)
class DFlashSplitAttentionSpec:
    """Precomputed masks & layout metadata shared across DFlash layers."""

    ctx_len: int
    num_blocks: int
    block_size: int
    # [B, num_blocks] bool on target device.
    block_keep_mask: torch.Tensor
    # [B, 1, draft_len, ctx_len] bool (True = mask out), or None when ctx_len == 0
    # or doc_slices is used.
    ctx_atten_mask: Optional[torch.Tensor]
    # [B, draft_len] bool (True iff row has >= 1 allowed context key), or None
    # when ctx_len == 0 or doc_slices is used.
    row_has_ctx: Optional[torch.Tensor]
    # [1, 1, block_size, block_size] bool identity mask for dummy safe_self rows.
    eye_mask: torch.Tensor
    # Optional [B * num_blocks, 1, block_size, block_size] bool mask (True = mask out)
    # precomputed once per step and reused across layers when block_impl == "fa".
    blk_atten_mask: Optional[torch.Tensor] = None
    # Optional disjoint per-document context slices for packed B == 1 sequences.
    # None -> use full ctx_atten_mask; () -> no row attends to any context token.
    doc_slices: Optional[tuple[_DocContextSlice, ...]] = None


def _try_plan_per_doc_context_slices_direct(
    *,
    anchor_positions: torch.Tensor,
    keep_bool: torch.Tensor,
    document_ids: torch.Tensor,
    ctx_len: int,
    num_blocks: int,
    block_size: int,
    sliding_window: int | None,
) -> Optional[tuple[_DocContextSlice, ...]]:
    """Plan packed ``B == 1`` per-doc slices in one tiny D2H transfer and build
    only the small per-doc masks (never materializing the full ``[1, num_blocks, ctx_len]``
    mask when per-doc slicing is selected).
    """
    if anchor_positions.shape[0] != 1 or ctx_len <= 0 or num_blocks <= 0:
        return None

    device = anchor_positions.device
    # Pack doc_ids, anchors, keep into ONE tiny 1D D2H transfer (~20 KB for
    # ctx_len=2048, num_blocks=512) instead of three separate device syncs.
    packed_meta = (
        torch.cat(
            [
                document_ids[0].detach().to(torch.int64),
                anchor_positions[0].detach().to(torch.int64),
                keep_bool[0].detach().to(torch.int64),
            ],
            dim=0,
        )
        .cpu()
        .tolist()
    )
    doc_ids_list = packed_meta[:ctx_len]
    anchors_list = packed_meta[ctx_len : ctx_len + num_blocks]
    keep_list = packed_meta[ctx_len + num_blocks :]

    doc_kv_bounds: dict[int, list[int]] = {}
    for pos, doc_id in enumerate(doc_ids_list):
        if doc_id < 0:
            continue
        bounds = doc_kv_bounds.get(doc_id)
        if bounds is None:
            doc_kv_bounds[doc_id] = [pos, pos + 1]
        else:
            bounds[1] = pos + 1

    if len(doc_kv_bounds) < 2:
        return None

    # Verify document key spans are pairwise disjoint (contiguous packed docs,
    # allowing internal -1 holes that stay masked inside the per-doc atten_mask).
    sorted_kv_spans = sorted(
        ((bounds[0], bounds[1], doc_id) for doc_id, bounds in doc_kv_bounds.items()),
        key=lambda item: item[0],
    )
    for prev_span, cur_span in zip(sorted_kv_spans[:-1], sorted_kv_spans[1:]):
        if prev_span[1] > cur_span[0]:
            return None

    # Compute exact per-block has_ctx on CPU in O(num_blocks) without waiting for
    # a full NPU ctx_allowed tensor.
    doc_blk_bounds: dict[int, list[int]] = {}
    block_has_ctx_list = [False] * num_blocks
    has_any_ctx = False
    for blk_idx in range(num_blocks):
        if not keep_list[blk_idx]:
            continue
        anchor = anchors_list[blk_idx]
        if anchor < 0 or anchor >= ctx_len:
            return None
        if anchor == 0:
            continue
        doc_id = doc_ids_list[anchor]
        if doc_id < 0 or doc_id not in doc_kv_bounds:
            continue
        if sliding_window is not None:
            if sliding_window <= 0:
                continue
            win_lo = max(doc_kv_bounds[doc_id][0], anchor - sliding_window)
        else:
            win_lo = doc_kv_bounds[doc_id][0]
        if win_lo >= anchor:
            continue
        # Fast path: check immediately preceding position first (handles 99.9% of
        # anchors in O(1)), falling back to scanning [win_lo, anchor) when -1 holes exist.
        if doc_ids_list[anchor - 1] == doc_id:
            blk_has = True
        else:
            blk_has = any(doc_ids_list[p] == doc_id for p in range(win_lo, anchor))
        if not blk_has:
            continue
        block_has_ctx_list[blk_idx] = True
        has_any_ctx = True
        bounds = doc_blk_bounds.get(doc_id)
        if bounds is None:
            doc_blk_bounds[doc_id] = [blk_idx, blk_idx + 1]
        else:
            bounds[1] = blk_idx + 1

    if not has_any_ctx:
        return ()

    if len(doc_blk_bounds) < 2 or len(doc_blk_bounds) > _MAX_PER_DOC_SLICES:
        return None

    sorted_blk_spans = sorted(
        ((bounds[0], bounds[1], doc_id) for doc_id, bounds in doc_blk_bounds.items()),
        key=lambda item: item[0],
    )
    for prev_span, cur_span in zip(sorted_blk_spans[:-1], sorted_blk_spans[1:]):
        if prev_span[1] > cur_span[0]:
            return None

    draft_len = num_blocks * block_size
    full_area = draft_len * ctx_len
    sliced_area = 0
    for blk_start, blk_end, doc_id in sorted_blk_spans:
        kv_start, kv_end = doc_kv_bounds[doc_id]
        sliced_area += ((blk_end - blk_start) * block_size) * (kv_end - kv_start)

    if sliced_area > _PER_DOC_AREA_RATIO_THRESHOLD * full_area:
        return None

    slices: list[_DocContextSlice] = []
    for blk_start, blk_end, doc_id in sorted_blk_spans:
        kv_start, kv_end = doc_kv_bounds[doc_id]
        n_blk_d = blk_end - blk_start
        kv_len_d = kv_end - kv_start
        all_have_ctx = all(block_has_ctx_list[blk_start:blk_end])

        sub_anchors = anchor_positions[:, blk_start:blk_end]
        sub_keep = keep_bool[:, blk_start:blk_end]
        sub_docs = document_ids[:, kv_start:kv_end]
        kv_idx = torch.arange(kv_start, kv_end, device=device).view(1, 1, kv_len_d)
        sub_allowed = kv_idx < sub_anchors.unsqueeze(-1)
        if sliding_window is not None:
            sub_allowed = sub_allowed & (
                kv_idx >= (sub_anchors - sliding_window).unsqueeze(-1)
            )
        # Mask any internal -1 holes or non-doc_id entries inside [kv_start, kv_end).
        sub_allowed = (
            sub_allowed & (sub_docs.unsqueeze(1) == doc_id) & sub_keep.unsqueeze(-1)
        )

        if all_have_ctx:
            sub_atten_mask = _expand_blocks_to_mask_4d(~sub_allowed, block_size)
            sub_row_has_ctx = torch.ones(
                (1, n_blk_d * block_size), dtype=torch.bool, device=device
            )
        else:
            sub_block_has_ctx = sub_allowed.any(dim=-1)
            safe_sub_allowed = sub_allowed.clone()
            safe_sub_allowed[..., 0] = safe_sub_allowed[..., 0] | (~sub_block_has_ctx)
            sub_atten_mask = _expand_blocks_to_mask_4d(~safe_sub_allowed, block_size)
            sub_row_has_ctx = _expand_blocks_to_rows_2d(sub_block_has_ctx, block_size)

        slices.append(
            _DocContextSlice(
                q_start=blk_start * block_size,
                q_end=blk_end * block_size,
                kv_start=kv_start,
                kv_end=kv_end,
                atten_mask=sub_atten_mask,
                row_has_ctx=sub_row_has_ctx,
                all_have_ctx=all_have_ctx,
            )
        )
    return tuple(slices)


def build_dflash_split_attention_spec(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
    enable_per_doc_context: bool | None = None,
) -> DFlashSplitAttentionSpec:
    """Build a :class:`DFlashSplitAttentionSpec` for one sliding-window setting."""
    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    eye_mask = torch.eye(block_size, dtype=torch.bool, device=device).view(
        1, 1, block_size, block_size
    )
    keep_bool = block_keep_mask.to(dtype=torch.bool).contiguous()
    blk_atten_mask = (
        (
            (~keep_bool.reshape(bsz * num_blocks))[:, None, None, None] & (~eye_mask)
        ).contiguous()
        if num_blocks > 0
        else None
    )

    if ctx_len <= 0 or num_blocks <= 0:
        return DFlashSplitAttentionSpec(
            ctx_len=ctx_len,
            num_blocks=num_blocks,
            block_size=block_size,
            block_keep_mask=keep_bool,
            ctx_atten_mask=None,
            row_has_ctx=None,
            eye_mask=eye_mask,
            blk_atten_mask=blk_atten_mask,
            doc_slices=() if ctx_len <= 0 else None,
        )

    use_per_doc = (
        npu_per_doc_context_enabled()
        if enable_per_doc_context is None
        else bool(enable_per_doc_context)
    )
    doc_slices: Optional[tuple[_DocContextSlice, ...]] = None
    if use_per_doc and document_ids is not None and bsz == 1:
        doc_slices = _try_plan_per_doc_context_slices_direct(
            anchor_positions=anchor_positions,
            keep_bool=keep_bool,
            document_ids=document_ids,
            ctx_len=ctx_len,
            num_blocks=num_blocks,
            block_size=block_size,
            sliding_window=sliding_window,
        )

    if doc_slices is not None:
        return DFlashSplitAttentionSpec(
            ctx_len=ctx_len,
            num_blocks=num_blocks,
            block_size=block_size,
            block_keep_mask=keep_bool,
            ctx_atten_mask=None,
            row_has_ctx=None,
            eye_mask=eye_mask,
            blk_atten_mask=blk_atten_mask,
            doc_slices=doc_slices,
        )

    # Full-context path: compute block-level visibility [B, num_blocks, ctx_len]
    # and expand without RepeatInterleave.
    ctx_indices = torch.arange(ctx_len, device=device).view(1, 1, ctx_len)
    ctx_allowed = ctx_indices < anchor_positions.unsqueeze(-1)
    if sliding_window is not None:
        ctx_allowed = ctx_allowed & (
            ctx_indices >= (anchor_positions - sliding_window).unsqueeze(-1)
        )
    if document_ids is not None:
        safe_anchors = anchor_positions.clamp(min=0, max=ctx_len - 1)
        anchor_docs = torch.gather(document_ids, 1, safe_anchors)
        doc_view = document_ids.unsqueeze(1)
        ctx_allowed = (
            ctx_allowed & (doc_view == anchor_docs.unsqueeze(-1)) & (doc_view >= 0)
        )
    ctx_allowed = ctx_allowed & keep_bool.unsqueeze(-1)

    block_has_ctx = ctx_allowed.any(dim=-1)
    row_has_ctx = _expand_blocks_to_rows_2d(block_has_ctx, block_size)

    safe_ctx_allowed = ctx_allowed.clone()
    # Unmask key 0 for empty-context rows so npu_fusion_attention never sees
    # an all-True mask row and can stay on the fast inner_precise=0 path.
    safe_ctx_allowed[..., 0] = safe_ctx_allowed[..., 0] | (~block_has_ctx)
    ctx_atten_mask = _expand_blocks_to_mask_4d(~safe_ctx_allowed, block_size)

    return DFlashSplitAttentionSpec(
        ctx_len=ctx_len,
        num_blocks=num_blocks,
        block_size=block_size,
        block_keep_mask=keep_bool,
        ctx_atten_mask=ctx_atten_mask,
        row_has_ctx=row_has_ctx,
        eye_mask=eye_mask,
        blk_atten_mask=blk_atten_mask,
        doc_slices=None,
    )


def build_dflash_split_attention_specs(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    windows: list[int | None],
    document_ids: torch.Tensor | None = None,
    enable_per_doc_context: bool | None = None,
) -> DFlashSplitAttentionSpec | list[DFlashSplitAttentionSpec]:
    """Build shared or per-layer :class:`DFlashSplitAttentionSpec` objects."""
    unique_windows: list[int | None] = []
    for window in windows:
        if window not in unique_windows:
            unique_windows.append(window)
    cache = {
        window: build_dflash_split_attention_spec(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            ctx_len=ctx_len,
            block_size=block_size,
            sliding_window=window,
            document_ids=document_ids,
            enable_per_doc_context=enable_per_doc_context,
        )
        for window in unique_windows
    }
    if len(unique_windows) == 1:
        return cache[unique_windows[0]]
    return [cache[window] for window in windows]


def _context_attention_forward(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    atten_mask: torch.Tensor,
    scale: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run attention in ``BSND`` and return ``(out, m_fp32, s_fp32)``.

    ``m_fp32`` and ``s_fp32`` have shape ``[B, Nq, Sq]`` in FP32.
    """
    nq = q.shape[2]
    if backend == "npu":
        torch_npu = _get_torch_npu()
        attn_out, softmax_max, softmax_sum, *_ = torch_npu.npu_fusion_attention(
            q,
            k_ctx,
            v_ctx,
            nq,
            "BSND",
            atten_mask=atten_mask,
            scale=scale,
            keep_prob=1.0,
            pre_tockens=_FA_TOKEN_MAX,
            next_tockens=_FA_TOKEN_MAX,
            inner_precise=0,
            sparse_mode=1,
        )
        # Non-TND softmax_max/sum shape is [B, Nq, Sq, 8] in FP32.
        return (
            attn_out,
            softmax_max[..., 0].contiguous(),
            softmax_sum[..., 0].contiguous(),
        )

    if backend == "eager_ref":
        nkv = k_ctx.shape[2]
        groups = nq // nkv
        q_bn = q.transpose(1, 2)
        k_bn = k_ctx.transpose(1, 2).repeat_interleave(groups, dim=1)
        v_bn = v_ctx.transpose(1, 2).repeat_interleave(groups, dim=1)
        scores = torch.matmul(q_bn.float(), k_bn.float().transpose(-1, -2)) * scale
        scores = scores.masked_fill(atten_mask, float("-inf"))
        m = scores.max(dim=-1).values
        exp_s = torch.exp(scores - m.unsqueeze(-1))
        s = exp_s.sum(dim=-1)
        probs = (exp_s / s.unsqueeze(-1)).to(v_bn.dtype)
        out = torch.matmul(probs, v_bn).transpose(1, 2).contiguous()
        return out, m.contiguous(), s.contiguous()

    raise ValueError(f"Unsupported DFlash split context backend: {backend!r}")


def _context_attention_backward(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    dy: torch.Tensor,
    attn_in: torch.Tensor,
    atten_mask: torch.Tensor,
    softmax_max_1: torch.Tensor,
    softmax_sum_1: torch.Tensor,
    scale: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run attention backward in ``BSND`` with global softmax stats."""
    nq = q.shape[2]
    if backend == "npu":
        torch_npu = _get_torch_npu()
        softmax_max_8 = softmax_max_1.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        softmax_sum_8 = softmax_sum_1.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        grad_res = torch_npu.npu_fusion_attention_grad(
            q,
            k_ctx,
            v_ctx,
            dy,
            nq,
            "BSND",
            atten_mask=atten_mask,
            softmax_max=softmax_max_8,
            softmax_sum=softmax_sum_8,
            attention_in=attn_in,
            scale_value=scale,
            keep_prob=1.0,
            pre_tockens=_FA_TOKEN_MAX,
            next_tockens=_FA_TOKEN_MAX,
            inner_precise=0,
            sparse_mode=1,
        )
        return grad_res[0], grad_res[1], grad_res[2]

    if backend == "eager_ref":
        bsz, s_ctx, nkv, head_dim = k_ctx.shape
        groups = nq // nkv
        q_bn = q.transpose(1, 2)
        k_bn = k_ctx.transpose(1, 2).repeat_interleave(groups, dim=1)
        v_bn = v_ctx.transpose(1, 2).repeat_interleave(groups, dim=1)
        dy_bn = dy.transpose(1, 2)
        out_bn = attn_in.transpose(1, 2)

        scores = torch.matmul(q_bn.float(), k_bn.float().transpose(-1, -2)) * scale
        scores = scores.masked_fill(atten_mask, float("-inf"))
        probs = torch.exp(
            scores - softmax_max_1.unsqueeze(-1)
        ) / softmax_sum_1.unsqueeze(-1)
        probs = probs.masked_fill(atten_mask, 0.0)
        delta = (dy_bn.float() * out_bn.float()).sum(dim=-1, keepdim=True)
        dp = torch.matmul(dy_bn.float(), v_bn.float().transpose(-1, -2))
        ds = probs * (dp - delta) * scale

        dq = torch.matmul(ds, k_bn.float()).to(q.dtype).transpose(1, 2).contiguous()
        dk_rep = torch.matmul(ds.transpose(-1, -2), q_bn.float())
        dv_rep = torch.matmul(probs.transpose(-1, -2), dy_bn.float())
        dk = (
            dk_rep.view(bsz, nkv, groups, s_ctx, head_dim)
            .sum(dim=2)
            .to(k_ctx.dtype)
            .transpose(1, 2)
            .contiguous()
        )
        dv = (
            dv_rep.view(bsz, nkv, groups, s_ctx, head_dim)
            .sum(dim=2)
            .to(v_ctx.dtype)
            .transpose(1, 2)
            .contiguous()
        )
        return dq, dk, dv

    raise ValueError(f"Unsupported DFlash split context backend: {backend!r}")


def _block_local_bmm_forward(
    q: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    *,
    num_blocks: int,
    block_size: int,
    block_keep_mask: torch.Tensor,
    eye_mask: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact block-diagonal draft attention with zero KV head repetition.

    Returns ``(o_blk [B, draft_len, Nq, D], m_blk [B, Nq, draft_len],
    s_blk [B, Nq, draft_len], p_blk_local [B * num_blocks, Nq, K, K] in q.dtype)``.
    Saving ``p_blk_local`` (~2 MB for 512x32x8x8 BF16) lets backward recover exact
    global probabilities ``p_g_blk = p_blk_local * w_blk`` without recomputing
    ``QK^T``, ``masked_fill``, or ``exp``.
    """
    bsz, draft_len, nq, head_dim = q.shape
    nkv = k_draft.shape[2]
    groups = nq // nkv
    num_total_blocks = bsz * num_blocks

    q_g = (
        q.view(num_total_blocks, block_size, nkv, groups, head_dim)
        .permute(0, 2, 3, 1, 4)
        .reshape(num_total_blocks * nkv, groups * block_size, head_dim)
    )
    k_g = (
        k_draft.view(num_total_blocks, block_size, nkv, head_dim)
        .permute(0, 2, 1, 3)
        .reshape(num_total_blocks * nkv, block_size, head_dim)
    )
    v_g = (
        v_draft.view(num_total_blocks, block_size, nkv, head_dim)
        .permute(0, 2, 1, 3)
        .reshape(num_total_blocks * nkv, block_size, head_dim)
    )

    scores = (
        torch.bmm(q_g, k_g.transpose(1, 2))
        .view(num_total_blocks, nq, block_size, block_size)
        .float()
        * scale
    )
    dummy_offdiag = (~block_keep_mask.reshape(num_total_blocks))[
        :, None, None, None
    ] & (~eye_mask)
    scores = scores.masked_fill(dummy_offdiag, float("-inf"))

    m_blk = scores.max(dim=-1).values
    exp_blk = torch.exp(scores - m_blk.unsqueeze(-1))
    s_blk = exp_blk.sum(dim=-1)
    p_blk_f = exp_blk / s_blk.unsqueeze(-1)
    p_blk_q = p_blk_f.to(v_g.dtype)
    p_blk_bmm = p_blk_q.reshape(num_total_blocks * nkv, groups * block_size, block_size)
    o_blk = (
        torch.bmm(p_blk_bmm, v_g)
        .view(num_total_blocks, nkv, groups, block_size, head_dim)
        .permute(0, 3, 1, 2, 4)
        .reshape(bsz, draft_len, nq, head_dim)
    )
    m_blk_bn = (
        m_blk.view(bsz, num_blocks, nq, block_size)
        .transpose(1, 2)
        .reshape(bsz, nq, draft_len)
    )
    s_blk_bn = (
        s_blk.view(bsz, num_blocks, nq, block_size)
        .transpose(1, 2)
        .reshape(bsz, nq, draft_len)
    )
    return o_blk, m_blk_bn, s_blk_bn, p_blk_q


def _block_local_bmm_backward(
    q: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    d_out: torch.Tensor,
    o_global: torch.Tensor,
    p_blk_local: torch.Tensor,
    w_blk: torch.Tensor,
    *,
    num_blocks: int,
    block_size: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact global-LSE backward for block-diagonal draft attention without QK^T recompute."""
    bsz, draft_len, nq, head_dim = q.shape
    nkv = k_draft.shape[2]
    groups = nq // nkv
    num_total_blocks = bsz * num_blocks

    q_g = (
        q.view(num_total_blocks, block_size, nkv, groups, head_dim)
        .permute(0, 2, 3, 1, 4)
        .reshape(num_total_blocks * nkv, groups * block_size, head_dim)
    )
    k_g = (
        k_draft.view(num_total_blocks, block_size, nkv, head_dim)
        .permute(0, 2, 1, 3)
        .reshape(num_total_blocks * nkv, block_size, head_dim)
    )
    v_g = (
        v_draft.view(num_total_blocks, block_size, nkv, head_dim)
        .permute(0, 2, 1, 3)
        .reshape(num_total_blocks * nkv, block_size, head_dim)
    )
    d_out_g = (
        d_out.view(num_total_blocks, block_size, nkv, groups, head_dim)
        .permute(0, 2, 3, 1, 4)
        .reshape(num_total_blocks * nkv, groups * block_size, head_dim)
    )

    w_blk_4d = (
        w_blk.view(bsz, nq, num_blocks, block_size)
        .transpose(1, 2)
        .reshape(num_total_blocks, nq, block_size, 1)
    )
    p_g_blk = p_blk_local.float() * w_blk_4d

    delta_global = (
        (d_out * o_global)
        .sum(dim=-1, dtype=torch.float32)
        .view(bsz, num_blocks, block_size, nq)
        .permute(0, 1, 3, 2)
        .reshape(num_total_blocks, nq, block_size, 1)
    )
    dp_blk = (
        torch.bmm(d_out_g, v_g.transpose(1, 2))
        .view(num_total_blocks, nq, block_size, block_size)
        .float()
    )
    ds_blk = (
        (p_g_blk * (dp_blk - delta_global) * scale)
        .to(q.dtype)
        .reshape(num_total_blocks * nkv, groups * block_size, block_size)
    )
    p_g_bmm = p_g_blk.to(d_out.dtype).reshape(
        num_total_blocks * nkv, groups * block_size, block_size
    )

    # Contracting over G * K in bmm directly accumulates GQA head gradients for K/V.
    dv_g = torch.bmm(p_g_bmm.transpose(1, 2), d_out_g)
    dq_g = torch.bmm(ds_blk, k_g)
    dk_g = torch.bmm(ds_blk.transpose(1, 2), q_g)

    dq_blk = (
        dq_g.view(num_total_blocks, nkv, groups, block_size, head_dim)
        .permute(0, 3, 1, 2, 4)
        .reshape(bsz, draft_len, nq, head_dim)
    )
    dk_draft = (
        dk_g.view(num_total_blocks, nkv, block_size, head_dim)
        .permute(0, 2, 1, 3)
        .reshape(bsz, draft_len, nkv, head_dim)
    )
    dv_draft = (
        dv_g.view(num_total_blocks, nkv, block_size, head_dim)
        .permute(0, 2, 1, 3)
        .reshape(bsz, draft_len, nkv, head_dim)
    )
    return dq_blk, dk_draft, dv_draft


def _block_local_fa_forward(
    q: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    *,
    num_blocks: int,
    block_size: int,
    blk_atten_mask: torch.Tensor,
    scale: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy BSND ``npu_fusion_attention`` over ``[B * num_blocks, K, N, D]``."""
    bsz, draft_len, nq, head_dim = q.shape
    nkv = k_draft.shape[2]
    num_total_blocks = bsz * num_blocks

    q_blk = q.view(num_total_blocks, block_size, nq, head_dim)
    k_blk = k_draft.view(num_total_blocks, block_size, nkv, head_dim)
    v_blk = v_draft.view(num_total_blocks, block_size, nkv, head_dim)
    o_blk_4d, m_blk_3d, s_blk_3d = _context_attention_forward(
        q_blk, k_blk, v_blk, blk_atten_mask, scale, backend
    )
    o_blk = o_blk_4d.view(bsz, draft_len, nq, head_dim)
    m_blk = (
        m_blk_3d.view(bsz, num_blocks, nq, block_size)
        .transpose(1, 2)
        .reshape(bsz, nq, draft_len)
    )
    s_blk = (
        s_blk_3d.view(bsz, num_blocks, nq, block_size)
        .transpose(1, 2)
        .reshape(bsz, nq, draft_len)
    )
    return o_blk, m_blk, s_blk


def _block_local_fa_backward(
    q: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    d_out: torch.Tensor,
    o_global: torch.Tensor,
    m_global: torch.Tensor,
    s_global: torch.Tensor,
    *,
    num_blocks: int,
    block_size: int,
    blk_atten_mask: torch.Tensor,
    scale: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy BSND ``npu_fusion_attention_grad`` over ``[B * num_blocks, K, N, D]``."""
    bsz, draft_len, nq, head_dim = q.shape
    nkv = k_draft.shape[2]
    num_total_blocks = bsz * num_blocks

    q_blk = q.view(num_total_blocks, block_size, nq, head_dim)
    k_blk = k_draft.view(num_total_blocks, block_size, nkv, head_dim)
    v_blk = v_draft.view(num_total_blocks, block_size, nkv, head_dim)
    dy_blk = d_out.view(num_total_blocks, block_size, nq, head_dim)
    out_blk = o_global.view(num_total_blocks, block_size, nq, head_dim)
    m_blk = (
        m_global.view(bsz, nq, num_blocks, block_size)
        .transpose(1, 2)
        .reshape(num_total_blocks, nq, block_size)
        .contiguous()
    )
    s_blk = (
        s_global.view(bsz, nq, num_blocks, block_size)
        .transpose(1, 2)
        .reshape(num_total_blocks, nq, block_size)
        .contiguous()
    )
    dq_4d, dk_4d, dv_4d = _context_attention_backward(
        q_blk,
        k_blk,
        v_blk,
        dy_blk,
        out_blk,
        blk_atten_mask,
        m_blk,
        s_blk,
        scale,
        backend,
    )
    return (
        dq_4d.view(bsz, draft_len, nq, head_dim),
        dk_4d.view(bsz, draft_len, nkv, head_dim),
        dv_4d.view(bsz, draft_len, nkv, head_dim),
    )


def _merge_ctx_and_blk(
    o_ctx: torch.Tensor,
    m_ctx: torch.Tensor,
    s_ctx: torch.Tensor,
    o_blk: torch.Tensor,
    m_blk: torch.Tensor,
    s_blk: torch.Tensor,
    row_has_ctx: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically stable online-softmax merge of context and block outputs.

    When ``row_has_ctx is None`` every row is guaranteed to have valid context,
    skipping all ``torch.where`` (``SelectV2``) ops. Because ``w_ctx, w_blk``
    are non-negative convex weights summing to 1, blending ``o_ctx`` and
    ``o_blk`` in ``o_ctx.dtype`` avoids two 32 MB FP32 full-tensor casts.
    """
    m_pair = torch.maximum(m_ctx, m_blk)
    if row_has_ctx is None:
        alpha_ctx = s_ctx * torch.exp(m_ctx - m_pair)
        alpha_blk = s_blk * torch.exp(m_blk - m_pair)
        m_global = m_pair
    else:
        has_ctx_bn = row_has_ctx[:, None, :]
        alpha_ctx = torch.where(
            has_ctx_bn,
            s_ctx * torch.exp(m_ctx - m_pair),
            torch.zeros_like(s_ctx),
        )
        alpha_blk = torch.where(
            has_ctx_bn,
            s_blk * torch.exp(m_blk - m_pair),
            s_blk,
        )
        m_global = torch.where(has_ctx_bn, m_pair, m_blk)
    s_global = alpha_ctx + alpha_blk
    w_ctx = alpha_ctx / s_global
    w_blk = alpha_blk / s_global
    out_dtype = o_ctx.dtype
    w_ctx_bsnd = w_ctx.transpose(1, 2).unsqueeze(-1).to(out_dtype)
    w_blk_bsnd = w_blk.transpose(1, 2).unsqueeze(-1).to(out_dtype)
    o_global = o_ctx * w_ctx_bsnd + o_blk * w_blk_bsnd
    return o_global, m_global, s_global, w_blk


class _DFlashSplitAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        k_draft: torch.Tensor,
        v_draft: torch.Tensor,
        spec: DFlashSplitAttentionSpec,
        scale: float,
        context_backend: str,
        block_impl: str,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        k_ctx_c = k_ctx.contiguous()
        v_ctx_c = v_ctx.contiguous()
        k_draft_c = k_draft.contiguous()
        v_draft_c = v_draft.contiguous()

        bsz, draft_len, nq, _ = q_c.shape
        if draft_len == 0 or spec.num_blocks == 0:
            out = q_c.new_empty(q_c.shape)
            ctx.spec = spec
            ctx.scale = scale
            ctx.context_backend = context_backend
            ctx.block_impl = block_impl
            ctx.has_context_work = False
            ctx.save_for_backward(q_c, k_ctx_c, v_ctx_c, k_draft_c, v_draft_c)
            return out

        if block_impl == "fa":
            assert spec.blk_atten_mask is not None
            o_blk, m_blk, s_blk = _block_local_fa_forward(
                q_c,
                k_draft_c,
                v_draft_c,
                num_blocks=spec.num_blocks,
                block_size=spec.block_size,
                blk_atten_mask=spec.blk_atten_mask,
                scale=scale,
                backend=context_backend,
            )
            p_blk_local = torch.empty(0, dtype=q_c.dtype, device=q_c.device)
        else:
            o_blk, m_blk, s_blk, p_blk_local = _block_local_bmm_forward(
                q_c,
                k_draft_c,
                v_draft_c,
                num_blocks=spec.num_blocks,
                block_size=spec.block_size,
                block_keep_mask=spec.block_keep_mask,
                eye_mask=spec.eye_mask,
                scale=scale,
            )

        has_context_work = spec.ctx_len > 0 and not (
            spec.doc_slices is not None and len(spec.doc_slices) == 0
        )

        if not has_context_work:
            o_global = o_blk
            m_global = m_blk
            s_global = s_blk
            w_blk_global = torch.ones_like(m_blk)
            m_ctx_raw = torch.empty(0, dtype=torch.float32, device=q_c.device)
            s_ctx_raw = torch.empty(0, dtype=torch.float32, device=q_c.device)
        elif spec.doc_slices is not None:
            o_global = o_blk.clone()
            m_global = m_blk.clone()
            s_global = s_blk.clone()
            w_blk_global = (
                torch.ones_like(m_blk)
                if block_impl != "fa"
                else torch.empty(0, dtype=torch.float32, device=q_c.device)
            )
            needs_raw_ctx_stats = any(not sl.all_have_ctx for sl in spec.doc_slices)
            if needs_raw_ctx_stats:
                m_ctx_raw = torch.zeros(
                    (bsz, nq, draft_len), dtype=torch.float32, device=q_c.device
                )
                s_ctx_raw = torch.ones(
                    (bsz, nq, draft_len), dtype=torch.float32, device=q_c.device
                )
            else:
                m_ctx_raw = torch.empty(0, dtype=torch.float32, device=q_c.device)
                s_ctx_raw = torch.empty(0, dtype=torch.float32, device=q_c.device)

            for doc_slice in spec.doc_slices:
                qs, qe = doc_slice.q_start, doc_slice.q_end
                ks, ke = doc_slice.kv_start, doc_slice.kv_end
                q_s = q_c[:, qs:qe].contiguous()
                k_s = k_ctx_c[:, ks:ke].contiguous()
                v_s = v_ctx_c[:, ks:ke].contiguous()
                o_s, m_s, s_s = _context_attention_forward(
                    q_s, k_s, v_s, doc_slice.atten_mask, scale, context_backend
                )
                o_m, m_m, s_m, w_blk_s = _merge_ctx_and_blk(
                    o_s,
                    m_s,
                    s_s,
                    o_blk[:, qs:qe],
                    m_blk[:, :, qs:qe],
                    s_blk[:, :, qs:qe],
                    None if doc_slice.all_have_ctx else doc_slice.row_has_ctx,
                )
                o_global[:, qs:qe] = o_m
                m_global[:, :, qs:qe] = m_m
                s_global[:, :, qs:qe] = s_m
                if block_impl != "fa":
                    w_blk_global[:, :, qs:qe] = w_blk_s
                if not doc_slice.all_have_ctx:
                    m_ctx_raw[:, :, qs:qe] = m_s
                    s_ctx_raw[:, :, qs:qe] = s_s
        else:
            assert spec.ctx_atten_mask is not None
            assert spec.row_has_ctx is not None
            o_ctx, m_ctx_raw, s_ctx_raw = _context_attention_forward(
                q_c,
                k_ctx_c,
                v_ctx_c,
                spec.ctx_atten_mask,
                scale,
                context_backend,
            )
            o_global, m_global, s_global, w_blk_global = _merge_ctx_and_blk(
                o_ctx, m_ctx_raw, s_ctx_raw, o_blk, m_blk, s_blk, spec.row_has_ctx
            )
            if block_impl == "fa":
                w_blk_global = torch.empty(0, dtype=torch.float32, device=q_c.device)

        ctx.spec = spec
        ctx.scale = scale
        ctx.context_backend = context_backend
        ctx.block_impl = block_impl
        ctx.has_context_work = has_context_work
        if any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(
                q_c,
                k_ctx_c,
                v_ctx_c,
                k_draft_c,
                v_draft_c,
                o_global,
                m_global,
                s_global,
                m_ctx_raw,
                s_ctx_raw,
                p_blk_local,
                w_blk_global,
            )
        return o_global

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        spec: DFlashSplitAttentionSpec = ctx.spec
        scale: float = ctx.scale
        context_backend: str = ctx.context_backend
        block_impl: str = ctx.block_impl
        saved = ctx.saved_tensors

        if len(saved) == 5:
            q_c, k_ctx_c, v_ctx_c, k_draft_c, v_draft_c = saved
            return (
                torch.zeros_like(q_c),
                torch.zeros_like(k_ctx_c),
                torch.zeros_like(v_ctx_c),
                torch.zeros_like(k_draft_c),
                torch.zeros_like(v_draft_c),
                None,
                None,
                None,
                None,
            )

        (
            q_c,
            k_ctx_c,
            v_ctx_c,
            k_draft_c,
            v_draft_c,
            o_global,
            m_global,
            s_global,
            m_ctx_raw,
            s_ctx_raw,
            p_blk_local,
            w_blk_global,
        ) = saved
        d_out = grad_output.to(dtype=q_c.dtype).contiguous()

        if block_impl == "fa":
            assert spec.blk_atten_mask is not None
            dq_blk, dk_draft, dv_draft = _block_local_fa_backward(
                q_c,
                k_draft_c,
                v_draft_c,
                d_out,
                o_global,
                m_global,
                s_global,
                num_blocks=spec.num_blocks,
                block_size=spec.block_size,
                blk_atten_mask=spec.blk_atten_mask,
                scale=scale,
                backend=context_backend,
            )
        else:
            dq_blk, dk_draft, dv_draft = _block_local_bmm_backward(
                q_c,
                k_draft_c,
                v_draft_c,
                d_out,
                o_global,
                p_blk_local,
                w_blk_global,
                num_blocks=spec.num_blocks,
                block_size=spec.block_size,
                scale=scale,
            )

        if not ctx.has_context_work:
            return (
                dq_blk,
                torch.zeros_like(k_ctx_c),
                torch.zeros_like(v_ctx_c),
                dk_draft,
                dv_draft,
                None,
                None,
                None,
                None,
            )

        if spec.doc_slices is not None:
            dq_total = dq_blk.clone()
            dk_ctx = torch.zeros_like(k_ctx_c)
            dv_ctx = torch.zeros_like(v_ctx_c)
            for doc_slice in spec.doc_slices:
                qs, qe = doc_slice.q_start, doc_slice.q_end
                ks, ke = doc_slice.kv_start, doc_slice.kv_end
                q_s = q_c[:, qs:qe].contiguous()
                k_s = k_ctx_c[:, ks:ke].contiguous()
                v_s = v_ctx_c[:, ks:ke].contiguous()
                if doc_slice.all_have_ctx:
                    dy_s = d_out[:, qs:qe].contiguous()
                    attn_s = o_global[:, qs:qe].contiguous()
                    m_s = m_global[:, :, qs:qe].contiguous()
                    s_s = s_global[:, :, qs:qe].contiguous()
                else:
                    has_bn = doc_slice.row_has_ctx[:, None, :]
                    has_bsnd = doc_slice.row_has_ctx[:, :, None, None]
                    dy_s = torch.where(
                        has_bsnd, d_out[:, qs:qe], torch.zeros_like(d_out[:, qs:qe])
                    )
                    attn_s = torch.where(
                        has_bsnd,
                        o_global[:, qs:qe],
                        torch.zeros_like(o_global[:, qs:qe]),
                    )
                    m_s = torch.where(
                        has_bn, m_global[:, :, qs:qe], m_ctx_raw[:, :, qs:qe]
                    )
                    s_s = torch.where(
                        has_bn, s_global[:, :, qs:qe], s_ctx_raw[:, :, qs:qe]
                    )
                dq_s, dk_s, dv_s = _context_attention_backward(
                    q_s,
                    k_s,
                    v_s,
                    dy_s,
                    attn_s,
                    doc_slice.atten_mask,
                    m_s,
                    s_s,
                    scale,
                    context_backend,
                )
                dq_total[:, qs:qe].add_(dq_s)
                dk_ctx[:, ks:ke] = dk_s
                dv_ctx[:, ks:ke] = dv_s
            return (
                dq_total,
                dk_ctx,
                dv_ctx,
                dk_draft,
                dv_draft,
                None,
                None,
                None,
                None,
            )

        assert spec.ctx_atten_mask is not None
        assert spec.row_has_ctx is not None
        has_ctx_bn = spec.row_has_ctx[:, None, :]
        has_ctx_bsnd = spec.row_has_ctx[:, :, None, None]
        # For ~has_ctx rows we keep forward's finite (m_ctx_raw, s_ctx_raw) so
        # exp(s_i0 - m) / s == 1.0 (never inf) while zeroing dy and attn_in so
        # their gradient contribution to dQ/dK_ctx/dV_ctx is identically zero.
        m_ctx_grad = torch.where(has_ctx_bn, m_global, m_ctx_raw)
        s_ctx_grad = torch.where(has_ctx_bn, s_global, s_ctx_raw)
        dy_ctx = torch.where(has_ctx_bsnd, d_out, torch.zeros_like(d_out))
        attn_in_ctx = torch.where(has_ctx_bsnd, o_global, torch.zeros_like(o_global))

        dq_ctx, dk_ctx, dv_ctx = _context_attention_backward(
            q_c,
            k_ctx_c,
            v_ctx_c,
            dy_ctx,
            attn_in_ctx,
            spec.ctx_atten_mask,
            m_ctx_grad,
            s_ctx_grad,
            scale,
            context_backend,
        )

        return (
            dq_ctx + dq_blk,
            dk_ctx,
            dv_ctx,
            dk_draft,
            dv_draft,
            None,
            None,
            None,
            None,
        )


def dflash_split_attention(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    *,
    spec: DFlashSplitAttentionSpec,
    scale: float,
    context_backend: str = "auto",
    block_impl: str | None = None,
) -> torch.Tensor:
    """Compute exact DFlash dual-source attention in ``BSND`` layout.

    Args:
        q: ``[B, draft_len, Nq, D]`` query states.
        k_ctx: ``[B, ctx_len, Nkv, D]`` context keys.
        v_ctx: ``[B, ctx_len, Nkv, D]`` context values.
        k_draft: ``[B, draft_len, Nkv, D]`` draft block keys.
        v_draft: ``[B, draft_len, Nkv, D]`` draft block values.
        spec: Precomputed :class:`DFlashSplitAttentionSpec`.
        scale: Attention logit scale (``1 / sqrt(head_dim)``).
        context_backend: ``"auto"`` (uses ``"npu"`` on NPU devices and
            ``"eager_ref"`` otherwise), ``"npu"``, or ``"eager_ref"``.
        block_impl: ``"bmm"`` or ``"fa"``; defaults to
            :func:`dflash_block_attn_impl`.
    """
    if context_backend == "auto":
        resolved_backend = "npu" if q.device.type == "npu" else "eager_ref"
    else:
        resolved_backend = context_backend
    resolved_block_impl = dflash_block_attn_impl() if block_impl is None else block_impl
    return _DFlashSplitAttentionFunction.apply(
        q,
        k_ctx,
        v_ctx,
        k_draft,
        v_draft,
        spec,
        float(scale),
        resolved_backend,
        resolved_block_impl,
    )
