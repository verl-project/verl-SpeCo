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
"""DFlash-family attention mask builders (pure torch).

Deliberately free of ``verl.utils.device`` / ``transformers`` imports so the
mask semantics — including the SWA contract shared with the vLLM DSpark
serving kernel — stay testable in any environment where ``torch`` imports
(CPU CI, sandboxes without a usable ``torch_npu``). The trainer backends
re-export these helpers, so ``from verl_speco.backends.dflash_trainer_backend
import ...`` keeps working.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

__all__ = [
    "_create_dflash_dense_attention_mask",
    "_create_dflash_mask_mod",
    "_document_boundary_validity",
    "_resolve_causal_flags",
    "_resolve_sliding_windows",
    "_sliding_window_config",
    "build_dflash_attention_masks",
    "resolve_dflash_causal_override",
    "resolve_dflash_is_causal",
]


def _read_config_field(source, key: str):
    if source is None:
        return None
    if isinstance(source, Mapping):
        return source.get(key)
    return getattr(source, key, None)


def _validate_causal_flag(value, *, name: str = "is_causal") -> bool | None:
    """Validate a causal flag without Python's truthiness coercion."""
    if value is None:
        return None
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool or None, got {value!r}")
    return value


def resolve_dflash_causal_override(config) -> bool | None:
    """Return the explicit DFlash causal override from a config or mapping.

    The training-facing ``is_causal`` field takes precedence over the legacy
    serving field ``dflash_config.causal``. LiLiCorr configurations additionally
    carry a legacy top-level ``causal`` alias as the last fallback. ``None``
    means no explicit override: per-layer causality is derived from
    ``layer_types`` using the pinned vLLM DFlash resolver.
    """

    top_level = _validate_causal_flag(
        _read_config_field(config, "is_causal"), name="is_causal"
    )
    nested_config = _read_config_field(config, "dflash_config")
    nested = _validate_causal_flag(
        _read_config_field(nested_config, "causal"), name="dflash_config.causal"
    )
    if top_level is not None:
        return top_level
    if nested is not None:
        return nested
    model_type = str(_read_config_field(config, "model_type") or "").lower()
    architectures = _read_config_field(config, "architectures") or ()
    is_lilicorr = model_type == "lilicorr" or (
        isinstance(architectures, (list, tuple))
        and any(str(arch) == "LiLiCorrDraftModel" for arch in architectures)
    )
    if is_lilicorr:
        return _validate_causal_flag(
            _read_config_field(config, "causal"), name="causal"
        )
    return None


def _validate_mask_inputs(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    document_ids: torch.Tensor | None,
) -> None:
    """Validate the shared mask-builder inputs before index/gather operations."""
    if type(block_size) is not int or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    if type(ctx_len) is not int or ctx_len < 0:
        raise ValueError(f"ctx_len must be a non-negative integer, got {ctx_len!r}")
    if anchor_positions.ndim != 2 or block_keep_mask.ndim != 2:
        raise ValueError("anchor_positions and block_keep_mask must be 2D tensors")
    if anchor_positions.shape != block_keep_mask.shape:
        raise ValueError(
            "anchor_positions and block_keep_mask must have the same shape, got "
            f"{tuple(anchor_positions.shape)} vs {tuple(block_keep_mask.shape)}"
        )
    if document_ids is not None:
        if document_ids.ndim != 2:
            raise ValueError("document_ids must be a 2D tensor")
        if document_ids.shape[0] != anchor_positions.shape[0]:
            raise ValueError(
                "document_ids batch size must match anchor_positions, got "
                f"{document_ids.shape[0]} vs {anchor_positions.shape[0]}"
            )
        if document_ids.shape[1] < ctx_len:
            raise ValueError(
                f"document_ids has {document_ids.shape[1]} context positions, "
                f"expected at least ctx_len={ctx_len}"
            )


def _create_dflash_mask_mod(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
    is_causal: bool = False,
):
    """Create DFlash block attention mask.

    A query block can attend to context tokens before its anchor and draft
    tokens inside the same block. Different sampled blocks are isolated. When
    ``sliding_window`` is set, non-causal context attention is capped to that
    many tokens before the anchor. ``is_causal`` restricts draft-block attention
    to causal positions; with a sliding window it uses one per-token causal
    window ending at the query's absolute position (anchor + offset), matching
    the serving SWA kernel. ``document_ids`` additionally isolates packed
    documents.
    """

    _validate_mask_inputs(
        anchor_positions, block_keep_mask, ctx_len, block_size, document_ids
    )
    causal = _validate_causal_flag(is_causal, name="is_causal")
    is_causal = bool(causal) if causal is not None else False
    window = int(sliding_window) if sliding_window is not None else None
    context_document_ids = (
        document_ids[:, :ctx_len] if document_ids is not None else None
    )

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        q_offset = q_idx % block_size
        anchor_pos = anchor_positions[b, q_block_id]
        is_context = kv_idx < ctx_len
        mask_context = is_context & (kv_idx < anchor_pos)
        if is_causal:
            if window is not None:
                # Match the serving per-token causal SWA kernel: one contiguous
                # window ending at the query's absolute position (anchor + offset).
                window_left = anchor_pos + q_offset - (window - 1)
                mask_context = mask_context & (kv_idx >= window_left)
        elif window is not None:
            mask_context = mask_context & (kv_idx >= anchor_pos - window)
        if context_document_ids is not None and ctx_len > 0:
            # document_ids covers the context only; draft keys never read it, so
            # clamp the lookup to keep the draft half of KV in range. Unused
            # blocks may carry anchor positions >= ctx_len; clamp the document
            # lookup too (their query rows are replaced by safe_self below).
            kv_ctx_idx = (
                min(kv_idx, ctx_len - 1)
                if isinstance(kv_idx, int)
                else kv_idx.clamp(max=ctx_len - 1)
            )
            doc = context_document_ids[b, kv_ctx_idx]
            safe_anchor_pos = anchor_pos.clamp(min=0, max=ctx_len - 1)
            mask_context = (
                mask_context
                & (doc >= 0)
                & (doc == context_document_ids[b, safe_anchor_pos])
            )
        is_draft = kv_idx >= ctx_len
        kv_block_id = (kv_idx - ctx_len) // block_size
        kv_offset = (kv_idx - ctx_len) % block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)
        if is_causal:
            mask_draft = mask_draft & (kv_offset <= q_offset)
            if window is not None and window < block_size:
                mask_draft = mask_draft & (kv_offset >= q_offset - (window - 1))
        keep = block_keep_mask[b, q_block_id]
        if context_document_ids is not None and ctx_len > 0:
            # Only the document lookup can borrow the last context document's
            # access through clamping. Keep document_ids=None semantics intact
            # (an anchor at ctx_len sees the full context prefix), and fold the
            # anchor range into keep only when document isolation is active.
            anchor_in_range = (anchor_pos >= 0) & (anchor_pos < ctx_len)
            keep = keep & anchor_in_range
        # Match the dense path: an unused query sees only its own draft key.
        # Some attention kernels produce NaN for completely masked rows.
        return ((mask_context | mask_draft) & keep) | (
            ~keep & (kv_idx == ctx_len + q_idx)
        )

    dflash_mask_mod.__name__ = (
        f"dflash_mask_A{anchor_positions.shape[1]}_B{block_size}_C{ctx_len}"
        f"_causal{int(is_causal)}_W{sliding_window}"
    )
    return dflash_mask_mod


def _create_dflash_dense_attention_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Dense equivalent of :func:`_create_dflash_mask_mod` for SDPA devices.

    PyTorch FlexAttention is only used on CUDA, so other devices need an
    explicit boolean mask with ``True`` entries for each visible key. See
    :func:`_create_dflash_mask_mod` for the ``sliding_window``/``document_ids``
    and causal draft-block semantics.
    """

    _validate_mask_inputs(
        anchor_positions, block_keep_mask, ctx_len, block_size, document_ids
    )
    causal = _validate_causal_flag(is_causal, name="is_causal")
    is_causal = bool(causal) if causal is not None else False
    window = int(sliding_window) if sliding_window is not None else None
    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    draft_len = num_blocks * block_size

    query_indices = torch.arange(draft_len, device=device)
    query_block_ids = query_indices // block_size
    query_anchors = anchor_positions.index_select(1, query_block_ids)
    query_valid = block_keep_mask.index_select(1, query_block_ids)
    if document_ids is not None and ctx_len > 0:
        # Out-of-range anchors (including kept ones) must not inherit the last
        # context document's visibility through the clamped document lookup.
        # Without document isolation the historical anchor == ctx_len behavior
        # (seeing the full context prefix) is preserved.
        query_valid = query_valid & (query_anchors >= 0) & (query_anchors < ctx_len)

    if is_causal:
        query_offsets = query_indices % block_size

    context_indices = torch.arange(ctx_len, device=device)
    context_allowed = context_indices.view(1, 1, ctx_len) < query_anchors.unsqueeze(-1)
    if is_causal:
        if window is not None:
            # Per-token causal SWA: the window ends at the query's absolute
            # position (anchor + offset), matching the vLLM SWA kernel.
            query_positions = query_anchors + query_offsets.view(1, draft_len)
            context_allowed = context_allowed & (
                context_indices.view(1, 1, ctx_len)
                >= (query_positions - (window - 1)).unsqueeze(-1)
            )
    elif window is not None:
        context_allowed = context_allowed & (
            context_indices.view(1, 1, ctx_len)
            >= (query_anchors - window).unsqueeze(-1)
        )
    if document_ids is not None and ctx_len > 0:
        context_document_ids = document_ids[:, :ctx_len]
        safe_query_anchors = query_anchors.clamp(min=0, max=ctx_len - 1)
        query_docs = torch.gather(context_document_ids, 1, safe_query_anchors)
        context_allowed = (
            context_allowed
            & (context_document_ids.unsqueeze(1) == query_docs.unsqueeze(-1))
            & (context_document_ids.unsqueeze(1) >= 0)
        )

    # Block-local draft constraints depend only on offsets, not batch items, so
    # keep them at [1, D, D] and only expand before concatenating with context.
    draft_allowed = query_block_ids.view(1, draft_len, 1) == query_block_ids.view(
        1, 1, draft_len
    )
    if is_causal:
        draft_allowed = draft_allowed & (
            query_offsets.view(1, 1, draft_len) <= query_offsets.view(1, draft_len, 1)
        )
        if window is not None and window < block_size:
            draft_allowed = draft_allowed & (
                query_offsets.view(1, 1, draft_len)
                >= (query_offsets - (window - 1)).view(1, draft_len, 1)
            )
    draft_allowed = draft_allowed.expand(bsz, -1, -1)
    allowed = torch.cat([context_allowed, draft_allowed], dim=-1)

    # Some SDPA kernels do not define fully masked rows safely. Dummy anchor
    # rows are excluded from every loss, so let each one attend only to itself.
    total_len = ctx_len + draft_len
    key_indices = torch.arange(total_len, device=device)
    safe_self = key_indices.view(1, 1, total_len) == (ctx_len + query_indices).view(
        1, draft_len, 1
    )
    allowed = torch.where(query_valid.unsqueeze(-1), allowed, safe_self)
    return allowed.unsqueeze(1)


def _resolve_sliding_windows(config) -> list[int | None]:
    """Return the per-layer sliding window (``None`` disables it for that layer)."""

    num_layers = int(getattr(config, "num_hidden_layers", 1))
    window = getattr(config, "sliding_window", None)
    if not bool(getattr(config, "use_sliding_window", False)) or window is None:
        return [None] * num_layers
    window = int(window)
    layer_types = getattr(config, "layer_types", None)
    if not layer_types or len(layer_types) != num_layers:
        return [window] * num_layers
    return [
        window if str(layer_type) == "sliding_attention" else None
        for layer_type in layer_types
    ]


def _layer_type_at(config, index: int, num_layers: int) -> str:
    layer_types = _read_config_field(config, "layer_types")
    if layer_types and len(layer_types) == num_layers:
        return str(layer_types[index])
    return "full_attention"


def resolve_dflash_is_causal(is_causal: bool | None, layer_type: str) -> bool:
    """Resolve the draft-block causal flag for one layer.

    This mirrors pinned vLLM's DFlash resolver: an explicit bool overrides all
    layers; otherwise ``sliding_attention`` layers are causal and other layers
    (and configs without ``layer_types``) are non-causal.
    """

    override = _validate_causal_flag(is_causal, name="is_causal")
    if override is not None:
        return override
    return str(layer_type) == "sliding_attention"


def _resolve_causal_flags(config) -> list[bool]:
    num_layers = int(getattr(config, "num_hidden_layers", 1))
    configured = resolve_dflash_causal_override(config)
    return [
        resolve_dflash_is_causal(configured, _layer_type_at(config, index, num_layers))
        for index in range(num_layers)
    ]


def _sliding_window_config(window, num_layers: int) -> dict:
    """Draft-config kwargs for an all-sliding fallback backbone."""

    if window is None:
        return {}
    return {
        "sliding_window": int(window),
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * int(num_layers),
    }


def build_dflash_attention_masks(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    device: torch.device,
    windows: list[int | None],
    causal: list[bool] | bool | None = None,
    document_ids: torch.Tensor | None = None,
):
    """Build the attention masks shared by the DFlash-family training models.

    Returns ``(block_mask, dense_attention_mask)``. When all layers share one
    ``(window, is_causal)`` pair the two entries are single mask objects; mixed
    layers yield per-layer lists so :meth:`DFlashDraftModel.forward` can index
    them. ``causal`` defaults to False for callers that only specify windows.
    """
    if not isinstance(device, torch.device):
        raise TypeError(f"device must be a torch.device, got {type(device).__name__}")
    _validate_mask_inputs(
        anchor_positions, block_keep_mask, ctx_len, block_size, document_ids
    )
    bsz, num_blocks = anchor_positions.shape
    draft_len = num_blocks * block_size
    num_layers = len(windows)
    if causal is None:
        causal_flags = [False] * num_layers
    elif type(causal) is bool:
        causal_flags = [causal] * num_layers
    elif isinstance(causal, (list, tuple)):
        if len(causal) != num_layers:
            raise ValueError(
                f"causal has {len(causal)} entries but windows has {num_layers}"
            )
        causal_flags = []
        for index, value in enumerate(causal):
            if type(value) is not bool:
                raise ValueError(f"causal[{index}] must be a bool, got {value!r}")
            causal_flags.append(value)
    else:
        raise ValueError(
            "causal must be a bool, None, or a list of booleans, "
            f"got {type(causal).__name__}: {causal!r}"
        )

    def build(window: int | None, is_causal: bool):
        if device.type == "cuda":
            # Flex block masks are a CUDA-only affordance; import lazily so
            # this module stays importable without the transformers-backed
            # modeling chain.
            from verl_speco.models.dflash.flex_attention import (
                compile_friendly_create_block_mask,
            )

            block_mask = compile_friendly_create_block_mask(
                mask_mod=_create_dflash_mask_mod(
                    anchor_positions,
                    block_keep_mask,
                    ctx_len,
                    block_size,
                    sliding_window=window,
                    document_ids=document_ids,
                    is_causal=is_causal,
                ),
                B=bsz,
                H=None,
                Q_LEN=draft_len,
                KV_LEN=ctx_len + draft_len,
                device=device,
            )
            return block_mask, None
        dense_mask = _create_dflash_dense_attention_mask(
            anchor_positions,
            block_keep_mask,
            ctx_len,
            block_size,
            sliding_window=window,
            document_ids=document_ids,
            is_causal=is_causal,
        )
        return None, dense_mask

    unique_semantics: list[tuple[int | None, bool]] = []
    for window, flag in zip(windows, causal_flags):
        key = (window, flag)
        if key not in unique_semantics:
            unique_semantics.append(key)
    cache = {key: build(*key) for key in unique_semantics}
    if len(unique_semantics) == 1:
        return cache[unique_semantics[0]]
    block_masks = [
        cache[(window, flag)][0] for window, flag in zip(windows, causal_flags)
    ]
    dense_masks = [
        cache[(window, flag)][1] for window, flag in zip(windows, causal_flags)
    ]
    return block_masks, dense_masks


def _document_boundary_validity(
    valid: torch.Tensor,
    *,
    indices: torch.Tensor,
    document_ids: torch.Tensor,
    block_size: int,
    seq_len: int,
    label_shift: int = 0,
) -> torch.Tensor:
    """Drop candidate anchors whose labels would cross a document boundary.

    ``indices`` holds candidate anchor positions as ``[B, N]`` and
    ``document_ids`` the per-token document id (``-1`` marks packing padding). A
    candidate stays valid only when its whole label span shares one non-negative
    document id, so an anchored draft never crosses a packing boundary.

    ``label_shift`` selects the label layout: DFlash keeps same-position blocks
    whose last label sits at ``anchor + block_size - 1`` (``label_shift=0``),
    while DSpark/DOMINO use next-token shifted labels ending at ``anchor +
    block_size`` (``label_shift=1``).
    """

    if type(block_size) is not int or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    if type(seq_len) is not int or seq_len <= 0:
        raise ValueError(f"seq_len must be a positive integer, got {seq_len!r}")
    if valid.ndim != 2 or indices.ndim != 2 or valid.shape != indices.shape:
        raise ValueError("valid and indices must be 2D tensors with the same shape")
    if document_ids.ndim != 2 or document_ids.shape[0] != indices.shape[0]:
        raise ValueError("document_ids must be 2D and match the batch size of indices")
    if document_ids.shape[1] < seq_len:
        raise ValueError(
            f"document_ids has {document_ids.shape[1]} positions, expected at least "
            f"seq_len={seq_len}"
        )
    if indices.shape[1] == 0:
        return valid & torch.zeros_like(valid, dtype=torch.bool)
    in_bounds = (indices >= 0) & (indices < seq_len)
    safe_indices = indices.clamp(min=0, max=seq_len - 1)
    docs = torch.gather(document_ids, 1, safe_indices)
    window_tail = (safe_indices + block_size - 1 + label_shift).clamp(
        min=0, max=seq_len - 1
    )
    tail_docs = torch.gather(document_ids, 1, window_tail)
    return valid & in_bounds & (docs >= 0) & (docs == tail_docs)
