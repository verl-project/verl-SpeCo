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

import torch

__all__ = [
    "_create_dflash_dense_attention_mask",
    "_create_dflash_mask_mod",
    "_document_boundary_validity",
    "_resolve_sliding_windows",
    "_sliding_window_config",
    "build_dflash_attention_masks",
]


def _create_dflash_mask_mod(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
):
    """Create DFlash block attention mask.

    A query block can attend to context tokens before its anchor and draft
    tokens inside the same block. Different sampled blocks are isolated. When
    ``sliding_window`` is set, context attention is capped to that many tokens
    before the anchor. ``document_ids`` additionally isolates packed documents.
    """

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        anchor_pos = anchor_positions[b, q_block_id]
        is_context = kv_idx < ctx_len
        mask_context = is_context & (kv_idx < anchor_pos)
        if sliding_window is not None:
            mask_context = mask_context & (kv_idx >= anchor_pos - sliding_window)
        if document_ids is not None:
            # document_ids covers the context only; draft keys never read it, so
            # clamp the lookup to keep the draft half of KV in range.
            kv_ctx_idx = (
                min(kv_idx, ctx_len - 1)
                if isinstance(kv_idx, int)
                else kv_idx.clamp(max=ctx_len - 1)
            )
            doc = document_ids[b, kv_ctx_idx]
            mask_context = (
                mask_context & (doc >= 0) & (doc == document_ids[b, anchor_pos])
            )
        is_draft = kv_idx >= ctx_len
        kv_block_id = (kv_idx - ctx_len) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)
        keep = block_keep_mask[b, q_block_id]
        # Match the dense path: an unused query sees only its own draft key.
        # Some attention kernels produce NaN for completely masked rows.
        return ((mask_context | mask_draft) & keep) | (
            ~keep & (kv_idx == ctx_len + q_idx)
        )

    dflash_mask_mod.__name__ = (
        f"dflash_mask_A{anchor_positions.shape[1]}_B{block_size}_C{ctx_len}"
    )
    return dflash_mask_mod


def _create_dflash_dense_attention_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense equivalent of :func:`_create_dflash_mask_mod` for SDPA devices.

    PyTorch FlexAttention is only used on CUDA, so other devices need an
    explicit boolean mask with ``True`` entries for each visible key. See
    :func:`_create_dflash_mask_mod` for the ``sliding_window``/``document_ids``
    semantics.
    """

    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    draft_len = num_blocks * block_size

    query_indices = torch.arange(draft_len, device=device)
    query_block_ids = query_indices // block_size
    query_anchors = anchor_positions.index_select(1, query_block_ids)
    query_valid = block_keep_mask.index_select(1, query_block_ids)

    context_indices = torch.arange(ctx_len, device=device)
    context_allowed = context_indices.view(1, 1, ctx_len) < query_anchors.unsqueeze(-1)
    if sliding_window is not None:
        context_allowed = context_allowed & (
            context_indices.view(1, 1, ctx_len)
            >= (query_anchors - sliding_window).unsqueeze(-1)
        )
    if document_ids is not None:
        query_docs = torch.gather(document_ids, 1, query_anchors)
        context_allowed = (
            context_allowed
            & (document_ids.unsqueeze(1) == query_docs.unsqueeze(-1))
            & (document_ids.unsqueeze(1) >= 0)
        )

    draft_block_ids = torch.arange(draft_len, device=device) // block_size
    draft_allowed = (
        query_block_ids.view(1, draft_len, 1) == draft_block_ids.view(1, 1, draft_len)
    ).expand(bsz, -1, -1)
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
    document_ids: torch.Tensor | None = None,
):
    """Build the attention masks shared by the DFlash-family training models.

    Returns ``(block_mask, dense_attention_mask)``. When all layers share one
    window the two entries are single mask objects; mixed layer types yield
    per-layer lists so :meth:`DFlashDraftModel.forward` can index them.
    """
    bsz, num_blocks = anchor_positions.shape
    draft_len = num_blocks * block_size

    def build(window: int | None):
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
        )
        return None, dense_mask

    unique_windows: list[int | None] = []
    for window in windows:
        if window not in unique_windows:
            unique_windows.append(window)
    cache = {window: build(window) for window in unique_windows}
    if len(unique_windows) == 1:
        return cache[unique_windows[0]]
    block_masks = [cache[window][0] for window in windows]
    dense_masks = [cache[window][1] for window in windows]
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

    docs = document_ids[:, : indices.shape[1]]
    window_tail = (indices + block_size - 1 + label_shift).clamp(max=seq_len - 1)
    tail_docs = torch.gather(document_ids, 1, window_tail)
    return valid & (docs >= 0) & (docs == tail_docs)
