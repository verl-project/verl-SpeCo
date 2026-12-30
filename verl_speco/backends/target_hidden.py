# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Memory-bounded target feature alignment for block drafters."""

import weakref

import torch
from torch.utils.weak import WeakTensorKeyDictionary


def gather_aligned_target_hidden(
    target_last_hidden_states: torch.Tensor | None,
    label_indices: torch.Tensor,
    block_keep_mask: torch.Tensor,
) -> torch.Tensor | None:
    if target_last_hidden_states is None:
        return None
    if target_last_hidden_states.dim() != 3:
        raise ValueError(
            "target_last_hidden_states must have shape [batch, seq, hidden], "
            f"got {tuple(target_last_hidden_states.shape)}"
        )
    batch_size, seq_len, hidden_size = target_last_hidden_states.shape
    if seq_len <= 0:
        return None
    if label_indices.size(0) != batch_size:
        raise ValueError(
            "label_indices batch size must match target_last_hidden_states: "
            f"{label_indices.size(0)} != {batch_size}"
        )
    indices = (label_indices - 1).clamp(min=0, max=seq_len - 1)
    # Dropped blocks point at row 0; callers must mask these rows out of the loss.
    indices = torch.where(block_keep_mask.unsqueeze(-1), indices, 0)
    offsets = (
        torch.arange(batch_size, device=indices.device, dtype=indices.dtype).view(
            batch_size, 1, 1
        )
        * seq_len
    )
    # Avoid the [batch, anchors, seq, hidden] expanded gather input, which
    # Ascend may materialize before performing the gather.
    return (
        target_last_hidden_states.reshape(batch_size * seq_len, hidden_size)
        .index_select(0, (indices + offsets).reshape(-1))
        .view(*indices.shape, hidden_size)
    )


def normalize_raw_target_hidden(
    verifier_norm: torch.nn.Module,
    hidden: torch.Tensor,
    *,
    clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the frozen verifier final norm to raw vLLM final hidden rows.

    Returns the sanitized hidden states and a boolean mask of rows that were
    non-finite or exceeded ``clip`` so callers can drop them from the loss.
    """
    with (
        torch.no_grad(),
        torch.autocast(device_type=hidden.device.type, enabled=False),
    ):
        verifier_norm.eval()
        hidden = verifier_norm(hidden)
        bad_rows = ~torch.isfinite(hidden).all(dim=-1)
        if clip is not None:
            bad_rows |= hidden.float().abs().amax(dim=-1) > clip
        hidden = torch.nan_to_num(hidden, nan=0.0, posinf=0.0, neginf=0.0)
        if clip is not None:
            hidden = hidden.clamp(-clip, clip)
    return hidden, bad_rows


# Keep one device scalar per frozen head. Tensor identity avoids comparing
# weights by value. Regular copy_/index_copy_ bumps _version. A weakref to
# storage detects .data rebinding even when the caching allocator reuses a
# data_ptr, without retaining the old head's HBM after offload.
_head_bounds = WeakTensorKeyDictionary()


def invalidate_target_head_bound(head: torch.Tensor | None = None) -> None:
    """Drop the cached magnitude bound for one head or all heads.

    Call invalidate_target_head_bound(head) after head.data.copy_(), which
    changes contents without changing _version, storage identity or data_ptr.
    """
    if head is None:
        _head_bounds.clear()
        return
    try:
        _head_bounds.pop(head, None)
    except TypeError:
        pass


@torch.no_grad()
def _head_abs_max(head: torch.Tensor) -> torch.Tensor:
    if head.numel() == 0:
        return head.new_zeros((), dtype=torch.float32)
    cacheable = (
        not head.is_inference()
        and not head.requires_grad
        and not torch.is_inference_mode_enabled()
        and not torch.compiler.is_compiling()
    )
    if cacheable:
        storage = head.untyped_storage()
        try:
            storage_ref = weakref.ref(storage)
        except TypeError:
            cacheable = False
    if cacheable:
        key = (
            head._version,
            head.device,
            head.dtype,
            tuple(head.shape),
            tuple(head.stride()),
            head.storage_offset(),
            head.data_ptr(),
            storage.data_ptr(),
            storage.nbytes(),
        )
        cached = _head_bounds.get(head)
        if cached is not None and cached[0] == key and cached[2]() is storage:
            return cached[1]
    # Do not allocate a vocabulary-sized abs(head) temporary.
    bound = torch.maximum(head.amax().float().abs(), head.amin().float().abs())
    if cacheable:
        _head_bounds[head] = (key, bound, storage_ref)
    return bound


@torch.no_grad()
def select_chunked_targets(
    target: torch.Tensor,
    active_mask: torch.Tensor,
    active_rows: torch.Tensor,
    lm_head: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, bool]:
    """Compact targets whose native projection is guaranteed finite.

    Reuse the trainer's existing target gather. Its shape is sufficient to
    prove that every CE row has a valid target. If the bound is inconclusive,
    gather ALL original rows by index and let the loss use the actual masks.
    No weight, label or row is silently dropped.
    """
    if active_rows.numel() == 0:
        return target.index_select(0, active_rows), True
    if target.numel() == 0 or lm_head.numel() == 0:
        return target.index_select(0, active_rows), False
    # Max absolute dot product <= H * max(abs(W)) * max(abs(target)).
    # Leave headroom for input casts, accumulation and output rounding.
    limit = torch.finfo(dtype).max / 4
    head_max = _head_abs_max(lm_head)
    row_max = torch.maximum(
        target.amax(-1).float().abs(), target.amin(-1).float().abs()
    )
    safe = (row_max <= limit) & (head_max <= limit)
    safe &= row_max * head_max <= limit / target.size(-1)
    selected = target[active_mask & safe]
    if selected.size(0) == active_rows.numel():
        return selected, True
    del selected
    return target.index_select(0, active_rows), False
