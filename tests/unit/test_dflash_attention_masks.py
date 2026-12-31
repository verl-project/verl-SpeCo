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
"""DFlash-family attention mask tests (pure torch, no modeling chain).

Split out of ``test_draft_swa.py`` so the SWA contract — including the merge
gate against the vLLM DSpark serving kernel — runs in every environment where
``torch`` imports (pure CPU CI, sandboxes without a usable ``torch_npu``),
instead of being skipped or erroring with the trainer backends.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from verl_speco.backends.dflash_attention_masks import (
    _create_dflash_dense_attention_mask,
    _create_dflash_mask_mod,
    _document_boundary_validity,
    _resolve_causal_flags,
    _resolve_sliding_windows,
    _sliding_window_config,
    build_dflash_attention_masks,
    resolve_dflash_causal_override,
    resolve_dflash_is_causal,
)


def _mask_inputs():
    anchor_positions = torch.tensor([[5, 8]])
    block_keep_mask = torch.tensor([[True, True]])
    return anchor_positions, block_keep_mask


def test_dense_mask_caps_context_to_sliding_window() -> None:
    anchor_positions, block_keep_mask = _mask_inputs()
    windowed = _create_dflash_dense_attention_mask(
        anchor_positions, block_keep_mask, ctx_len=8, block_size=2, sliding_window=3
    )
    full = _create_dflash_dense_attention_mask(
        anchor_positions, block_keep_mask, ctx_len=8, block_size=2, sliding_window=None
    )

    # Block 0 anchor is 5: with window 3 only context keys 2..4 stay visible.
    assert bool(full[0, 0, 0, 0]) is True
    assert bool(windowed[0, 0, 0, 0]) is False
    assert bool(windowed[0, 0, 0, 2])
    assert bool(windowed[0, 0, 0, 4])
    assert not bool(windowed[0, 0, 0, 5])
    # Draft keys stay block-local.
    assert bool(windowed[0, 0, 0, 8])
    assert not bool(windowed[0, 0, 0, 10])


def test_dense_mask_window_is_anchor_relative() -> None:
    """Pin the non-causal training-side SWA semantics (verified against vLLM).

    In non-causal mode the window is relative to the block ANCHOR, not the
    per-query draft position: every query of a block sees exactly
    ``[anchor - window, anchor)`` of context. A strict per-query SWA would
    instead use ``[anchor + j - window, anchor + j)`` — identical except for
    the ``block_size - 1`` tokens just below the anchor. Causal mode instead
    uses one per-token window ending at ``anchor + j`` (see
    :func:`test_causal_dense_and_flex_masks_match_serving_reference`).

    This anchor-relative contract is NOT an approximation: the vLLM DSpark
    serving kernel (``ComputeDSparkNoncausalSWAIndicesKernel`` in
    ``vllm/v1/attention/backends/mla/sparse_swa.py``) computes the visible
    range as ``start_pos = max(prefix_len - window_size, 0)`` and
    ``end_pos = seq_len`` with the comment "Block-anchored window (shared by
    every token in the block) + full block", i.e. exactly this semantics.
    :func:`test_dense_mask_matches_serving_swa_reference` cross-checks both
    mask builders against a transcription of that kernel. If the serving-side
    contract ever changes, update that test and
    ``_create_dflash_mask_mod``/``_create_dflash_dense_attention_mask``
    together.
    """

    anchor_positions = torch.tensor([[10]])
    block_keep_mask = torch.tensor([[True]])
    mask = _create_dflash_dense_attention_mask(
        anchor_positions,
        block_keep_mask,
        ctx_len=16,
        block_size=3,
        sliding_window=4,
    )

    # Context keys: exactly [anchor - window, anchor) for every query row.
    for kv in range(16):
        expected = 6 <= kv < 10
        assert bool(mask[0, 0, 0, kv]) is expected, kv
        assert bool(mask[0, 0, 2, kv]) is expected, kv
    # The window does NOT shift with the query inside the block: the last draft
    # query (j = block_size - 1) still sees key 6, which a per-query window
    # would exclude.
    assert bool(mask[0, 0, 2, 6]) is True
    # Draft keys stay block-local for every query row (single block here:
    # draft kv 16..18 all belong to query row 2's own block).
    assert bool(mask[0, 0, 2, 16]) is True
    assert bool(mask[0, 0, 2, 17]) is True
    assert bool(mask[0, 0, 2, 18]) is True


def _serving_swa_reference(
    anchor_positions: torch.Tensor,
    block_size: int,
    ctx_len: int,
    window: int | None,
) -> torch.Tensor:
    """Transcription of the vLLM DSpark serving SWA index math.

    This is a hand transcription of ``ComputeDSparkNoncausalSWAIndicesKernel``
    (``vllm/v1/attention/backends/mla/sparse_swa.py``) — the kernel itself is
    not executed here (Triton/CUDA). Its docstring and index math: for a
    request whose context ends at ``prefix_len`` (the anchor) and whose draft
    block holds ``query_len`` tokens, every query row of the block attends to

        start_pos = max(prefix_len - window_size, 0) .. end_pos = seq_len

    i.e. a block-anchored window shared by every token in the block plus the
    FULL (non-causal) query block ("+ all query tokens (including future
    ones)"). The returned boolean tensor has shape
    ``[bsz, 1, block_size, ctx_len + block_size]`` using the training layout
    (context keys ``0..ctx_len-1`` then block-local draft keys).
    """
    bsz, num_blocks = anchor_positions.shape
    visible = torch.zeros(
        bsz, num_blocks, block_size, ctx_len + num_blocks * block_size, dtype=torch.bool
    )
    for b in range(bsz):
        for blk in range(num_blocks):
            prefix_len = int(anchor_positions[b, blk])
            start = max(prefix_len - window, 0) if window is not None else 0
            for j in range(block_size):
                # Serving keys [start, prefix_len) map to training context slots.
                visible[b, blk, j, start:prefix_len] = True
                # Serving keys [prefix_len, prefix_len + block_size) are the
                # block's own query tokens: in the training layout they are
                # this block's draft KV slots.
                draft_slots = slice(
                    ctx_len + blk * block_size, ctx_len + (blk + 1) * block_size
                )
                visible[b, blk, j, draft_slots] = True
    # The dense mask flattens the query rows across blocks: [bsz, 1, draft_len, total].
    return visible.reshape(
        bsz, 1, num_blocks * block_size, ctx_len + num_blocks * block_size
    )


@pytest.mark.parametrize("window", [None, 1, 3, 4, 7, 16])
@pytest.mark.parametrize("block_size", [2, 4])
def test_dense_mask_matches_serving_swa_reference(window, block_size) -> None:
    """Merge gate: training SWA mask == vLLM DSpark serving kernel semantics."""
    ctx_len = 12
    n_blocks = 3
    # Anchors strictly inside the context so every block is fully supervised;
    # include an anchor below the window to exercise the clamp to 0.
    anchor_positions = torch.tensor([[1, 5, 10]])
    block_keep_mask = torch.ones(1, n_blocks, dtype=torch.bool)

    dense = _create_dflash_dense_attention_mask(
        anchor_positions,
        block_keep_mask,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=window,
    )
    expected = _serving_swa_reference(anchor_positions, block_size, ctx_len, window)
    torch.testing.assert_close(dense.bool(), expected)

    mask_mod = _create_dflash_mask_mod(
        anchor_positions,
        block_keep_mask,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=window,
    )
    for kv in range(ctx_len + n_blocks * block_size):
        for blk in range(n_blocks):
            for j in range(block_size):
                assert bool(mask_mod(0, 0, blk * block_size + j, kv)) is bool(
                    expected[0, 0, blk * block_size + j, kv]
                ), (window, block_size, blk, j, kv)


def test_dense_mask_isolates_packed_documents() -> None:
    # Two length-4 documents packed into one row; anchor 4 starts document 1.
    document_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    anchor_positions = torch.tensor([[0, 4]])
    block_keep_mask = torch.tensor([[True, True]])
    kwargs = {
        "anchor_positions": anchor_positions,
        "block_keep_mask": block_keep_mask,
        "ctx_len": 8,
        "block_size": 2,
    }

    isolated = _create_dflash_dense_attention_mask(**kwargs, document_ids=document_ids)
    unisolated = _create_dflash_dense_attention_mask(**kwargs, document_ids=None)

    # Query block 1 (doc 1) may see doc-0 key 0 only without isolation.
    assert bool(unisolated[0, 0, 2, 0]) is True
    assert bool(isolated[0, 0, 2, 0]) is False


def test_dense_mask_excludes_negative_document_ids() -> None:
    # A -1 marks an excluded position even when it precedes the anchor.
    document_ids = torch.tensor([[0, 0, -1, 0, 1, 1, 1, 1]])
    anchor_positions = torch.tensor([[3, 5]])
    block_keep_mask = torch.tensor([[True, True]])
    mask = _create_dflash_dense_attention_mask(
        anchor_positions,
        block_keep_mask,
        ctx_len=8,
        block_size=2,
        document_ids=document_ids,
    )

    # Query block 0 (anchor 3) sees doc-0 keys 0 and 1 but not the -1 hole at 2.
    assert bool(mask[0, 0, 0, 0]) is True
    assert bool(mask[0, 0, 0, 1]) is True
    assert bool(mask[0, 0, 0, 2]) is False


def test_flex_mask_mod_isolates_documents_at_draft_keys() -> None:
    # Regression: the document lookup must not index past ctx_len for draft keys.
    document_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    anchor_positions = torch.tensor([[0, 6]])
    block_keep_mask = torch.tensor([[True, True]])
    mask_mod = _create_dflash_mask_mod(
        anchor_positions,
        block_keep_mask,
        ctx_len=8,
        block_size=2,
        document_ids=document_ids,
    )

    # Query block 1 (anchor 6) cannot see doc-0 context but sees doc-1 context.
    assert bool(mask_mod(0, 0, 2, 0)) is False
    assert bool(mask_mod(0, 0, 2, 5)) is True
    # Draft keys (kv_idx >= ctx_len) must not raise and stay block-local.
    assert bool(mask_mod(0, 0, 2, 10)) is True
    assert bool(mask_mod(0, 0, 2, 8)) is False


def test_document_boundary_validity_rejects_cross_document_blocks() -> None:
    # doc 0 = positions 0..3, position 4 is padding, doc 1 = positions 5..7.
    document_ids = torch.tensor([[0, 0, 0, 0, -1, 1, 1, 1]])
    seq_len, block_size = 8, 2
    indices = torch.arange(seq_len - block_size + 1).unsqueeze(0).expand(1, -1)
    valid = torch.ones_like(indices, dtype=torch.bool)

    # DFlash same-position labels end at anchor + block_size - 1.
    kept = _document_boundary_validity(
        valid,
        indices=indices,
        document_ids=document_ids,
        block_size=block_size,
        seq_len=seq_len,
    )

    assert bool(kept[0, 0]) is True  # labels 0..1 stay in doc 0
    assert bool(kept[0, 2]) is True  # labels 2..3 stay in doc 0
    assert bool(kept[0, 3]) is False  # labels 3..4 reach the -1 padding
    assert bool(kept[0, 4]) is False  # anchor is padding
    assert bool(kept[0, 5]) is True  # labels 5..6 stay in doc 1
    assert bool(kept[0, 6]) is True  # labels 6..7 stay in doc 1

    # DSpark/DOMINO next-token shifted labels end at anchor + block_size.
    shifted = _document_boundary_validity(
        valid,
        indices=indices,
        document_ids=document_ids,
        block_size=block_size,
        seq_len=seq_len,
        label_shift=1,
    )

    assert bool(shifted[0, 0]) is True  # labels 1..2 stay in doc 0
    assert bool(shifted[0, 2]) is False  # labels 3..4 reach the -1 padding
    assert bool(shifted[0, 3]) is False  # labels 4..5 cross into doc 1
    assert bool(shifted[0, 4]) is False  # anchor is padding
    assert bool(shifted[0, 5]) is True  # labels 6..7 stay in doc 1


def test_flex_mask_mod_honors_sliding_window() -> None:
    anchor_positions, block_keep_mask = _mask_inputs()
    windowed = _create_dflash_mask_mod(
        anchor_positions, block_keep_mask, ctx_len=8, block_size=2, sliding_window=3
    )
    full = _create_dflash_mask_mod(
        anchor_positions, block_keep_mask, ctx_len=8, block_size=2, sliding_window=None
    )

    assert bool(full(0, 0, 0, 0)) is True
    assert bool(windowed(0, 0, 0, 0)) is False
    assert bool(windowed(0, 0, 0, 2)) is True
    assert bool(windowed(0, 0, 0, 8)) is True


def test_causal_mask_blocks_future_draft_tokens() -> None:
    anchor_positions, block_keep_mask = _mask_inputs()
    causal = _create_dflash_dense_attention_mask(
        anchor_positions,
        block_keep_mask,
        ctx_len=8,
        block_size=2,
        is_causal=True,
    )
    bidirectional = _create_dflash_dense_attention_mask(
        anchor_positions,
        block_keep_mask,
        ctx_len=8,
        block_size=2,
        is_causal=False,
    )
    mask_mod = _create_dflash_mask_mod(
        anchor_positions,
        block_keep_mask,
        ctx_len=8,
        block_size=2,
        is_causal=True,
    )

    # Draft keys start at ctx_len=8. Query 0 may only see draft key 0 when causal.
    assert bool(causal[0, 0, 0, 8]) is True
    assert bool(causal[0, 0, 0, 9]) is False
    assert bool(bidirectional[0, 0, 0, 9]) is True
    # Query 1 sees both keys of its block.
    assert bool(causal[0, 0, 1, 8]) is True
    assert bool(causal[0, 0, 1, 9]) is True
    for query in range(4):
        for key in range(12):
            assert bool(mask_mod(0, 0, query, key)) == bool(causal[0, 0, query, key])


def test_causal_mask_applies_window_inside_draft_block() -> None:
    anchors = torch.tensor([[5]])
    keep = torch.tensor([[True]])
    dense = _create_dflash_dense_attention_mask(
        anchors,
        keep,
        ctx_len=8,
        block_size=4,
        sliding_window=2,
        is_causal=True,
    )
    mask_mod = _create_dflash_mask_mod(
        anchors,
        keep,
        ctx_len=8,
        block_size=4,
        sliding_window=2,
        is_causal=True,
    )
    # Per-token causal SWA: query offset 0 (absolute position 5) sees context
    # position 4 plus draft offset 0; later queries roll past the anchor.
    assert bool(dense[0, 0, 0, 3]) is False
    assert bool(dense[0, 0, 0, 4]) is True
    assert bool(dense[0, 0, 0, 8]) is True
    # Query offset 3 (absolute position 8) sees only positions 7 and 8.
    assert bool(dense[0, 0, 3, 2]) is False
    assert bool(dense[0, 0, 3, 3]) is False
    assert bool(dense[0, 0, 3, 4]) is False
    assert [bool(dense[0, 0, 3, 8 + offset]) for offset in range(4)] == [
        False,
        False,
        True,
        True,
    ]
    for query in range(4):
        for key in range(12):
            assert bool(mask_mod(0, 0, query, key)) == bool(dense[0, 0, query, key])


def _serving_causal_swa_reference(
    anchor_positions: torch.Tensor,
    block_size: int,
    ctx_len: int,
    window: int | None,
) -> torch.Tensor:
    """Transcription of vLLM's per-token causal SWA index math.

    ``_compute_swa_indices_and_lens_kernel`` computes
    ``pos = prefix_len + token_idx`` and
    ``start_pos = max(pos - window_size + 1, 0)``, then attends contiguously up
    to ``pos``. Context keys live at absolute positions ``0..ctx_len-1`` and
    draft keys of a block at ``anchor + 0..block_size-1``.
    """
    bsz, num_blocks = anchor_positions.shape
    visible = torch.zeros(
        bsz, num_blocks, block_size, ctx_len + num_blocks * block_size, dtype=torch.bool
    )
    for b in range(bsz):
        for blk in range(num_blocks):
            anchor = int(anchor_positions[b, blk])
            draft_start = ctx_len + blk * block_size
            for j in range(block_size):
                pos = anchor + j
                start = max(pos - window + 1, 0) if window is not None else 0
                if start < anchor:
                    visible[b, blk, j, start:anchor] = True
                for k in range(block_size):
                    if k <= j and anchor + k >= start:
                        visible[b, blk, j, draft_start + k] = True
    return visible.reshape(
        bsz, 1, num_blocks * block_size, ctx_len + num_blocks * block_size
    )


@pytest.mark.parametrize("window", [None, 1, 2, 3, 4, 7, 16])
@pytest.mark.parametrize("block_size", [2, 4])
def test_causal_dense_and_flex_masks_match_serving_reference(
    window, block_size
) -> None:
    ctx_len = 12
    anchors = torch.tensor([[1, 5, 10], [3, 7, 11]])
    keep = torch.ones(2, 3, dtype=torch.bool)
    expected = _serving_causal_swa_reference(anchors, block_size, ctx_len, window)
    dense = _create_dflash_dense_attention_mask(
        anchors,
        keep,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=window,
        is_causal=True,
    )
    torch.testing.assert_close(dense.bool(), expected)
    mask_mod = _create_dflash_mask_mod(
        anchors,
        keep,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=window,
        is_causal=True,
    )
    for batch in range(anchors.shape[0]):
        for query in range(anchors.shape[1] * block_size):
            for key in range(ctx_len + anchors.shape[1] * block_size):
                assert bool(mask_mod(batch, 0, query, key)) is bool(
                    expected[batch, 0, query, key]
                ), (window, block_size, batch, query, key)


def test_resolve_causal_flags_matches_vllm_default_and_explicit_override() -> None:
    from types import SimpleNamespace

    mixed = SimpleNamespace(
        num_hidden_layers=4,
        use_sliding_window=True,
        sliding_window=8,
        layer_types=[
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
        ],
        is_causal=None,
    )
    assert resolve_dflash_is_causal(None, "sliding_attention") is True
    assert resolve_dflash_is_causal(None, "full_attention") is False
    assert resolve_dflash_is_causal(True, "full_attention") is True
    assert resolve_dflash_is_causal(False, "sliding_attention") is False
    assert _resolve_causal_flags(mixed) == [False, True, False, True]

    mixed.is_causal = True
    assert _resolve_causal_flags(mixed) == [True, True, True, True]

    mixed.is_causal = False
    assert _resolve_causal_flags(mixed) == [False, False, False, False]

    # Existing nested serving field is honored when top-level is_causal is unset.
    nested = SimpleNamespace(
        num_hidden_layers=2,
        layer_types=["full_attention", "full_attention"],
        is_causal=None,
        dflash_config={"causal": True},
    )
    assert _resolve_causal_flags(nested) == [True, True]
    # An explicit top-level value is authoritative over the legacy nested field.
    nested.is_causal = False
    assert _resolve_causal_flags(nested) == [False, False]
    # No layer_types falls back to vLLM's non-causal default.
    no_layers = SimpleNamespace(
        num_hidden_layers=2,
        use_sliding_window=True,
        sliding_window=8,
        layer_types=None,
        is_causal=None,
    )
    assert _resolve_causal_flags(no_layers) == [False, False]


def test_resolve_causal_override_and_masks_reject_implicit_coercion() -> None:
    assert resolve_dflash_causal_override({"is_causal": True}) is True
    assert resolve_dflash_causal_override({"dflash_config": {"causal": False}}) is False
    assert (
        resolve_dflash_causal_override(
            {"is_causal": True, "dflash_config": {"causal": False}}
        )
        is True
    )
    assert (
        resolve_dflash_causal_override(
            {"model_type": "lilicorr", "causal": False}
        )
        is False
    )
    assert (
        resolve_dflash_causal_override(
            {
                "model_type": "qwen3",
                "architectures": ["LiLiCorrDraftModel"],
                "is_causal": True,
                "causal": False,
            }
        )
        is True
    )
    with pytest.raises(ValueError, match="is_causal"):
        resolve_dflash_is_causal("false", "full_attention")
    with pytest.raises(ValueError, match="is_causal"):
        resolve_dflash_causal_override({"is_causal": "false"})
    with pytest.raises(ValueError, match="dflash_config.causal"):
        resolve_dflash_causal_override({"dflash_config": {"causal": "0"}})

    anchors, keep = _mask_inputs()
    with pytest.raises(ValueError, match="is_causal"):
        _create_dflash_dense_attention_mask(
            anchors, keep, ctx_len=8, block_size=2, is_causal="false"
        )
    with pytest.raises(ValueError, match="is_causal"):
        _create_dflash_mask_mod(anchors, keep, ctx_len=8, block_size=2, is_causal=1)


def test_resolve_sliding_windows_uses_layer_types() -> None:
    from types import SimpleNamespace

    all_sliding = SimpleNamespace(
        num_hidden_layers=3,
        use_sliding_window=True,
        sliding_window=2048,
        layer_types=None,
    )
    assert _resolve_sliding_windows(all_sliding) == [2048, 2048, 2048]

    mixed = SimpleNamespace(
        num_hidden_layers=5,
        use_sliding_window=True,
        sliding_window=2048,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    assert _resolve_sliding_windows(mixed) == [2048, 2048, None, 2048, None]

    disabled = SimpleNamespace(
        num_hidden_layers=2,
        use_sliding_window=False,
        sliding_window=2048,
        layer_types=None,
    )
    assert _resolve_sliding_windows(disabled) == [None, None]


def test_build_masks_returns_per_layer_lists_for_mixed_windows() -> None:
    anchor_positions, block_keep_mask = _mask_inputs()
    kwargs = {
        "anchor_positions": anchor_positions,
        "block_keep_mask": block_keep_mask,
        "ctx_len": 8,
        "block_size": 2,
        "device": torch.device("cpu"),
    }

    _, dense = build_dflash_attention_masks(windows=[3, 3, 3], **kwargs)
    assert not isinstance(dense, list)

    _, dense_layers = build_dflash_attention_masks(windows=[3, None, 3], **kwargs)
    assert isinstance(dense_layers, list) and len(dense_layers) == 3
    # The full-attention layer sees the anchor's whole prefix, the windowed one does not.
    assert bool(dense_layers[1][0, 0, 0, 0]) is True
    assert bool(dense_layers[0][0, 0, 0, 0]) is False


def test_build_masks_returns_per_layer_lists_for_mixed_causal_flags() -> None:
    anchor_positions, block_keep_mask = _mask_inputs()
    kwargs = {
        "anchor_positions": anchor_positions,
        "block_keep_mask": block_keep_mask,
        "ctx_len": 8,
        "block_size": 2,
        "device": torch.device("cpu"),
    }
    _, dense_layers = build_dflash_attention_masks(
        windows=[None, None],
        causal=[False, True],
        **kwargs,
    )
    assert isinstance(dense_layers, list) and len(dense_layers) == 2
    assert bool(dense_layers[0][0, 0, 0, 9]) is True
    assert bool(dense_layers[1][0, 0, 0, 9]) is False

    _, dense = build_dflash_attention_masks(windows=[None, None], causal=True, **kwargs)
    assert not isinstance(dense, list)
    assert bool(dense[0, 0, 0, 9]) is False

    with pytest.raises(ValueError, match="causal has 1 entries"):
        build_dflash_attention_masks(windows=[None, None], causal=[True], **kwargs)
    with pytest.raises(ValueError, match="causal must be"):
        build_dflash_attention_masks(windows=[None, None], causal="false", **kwargs)
    with pytest.raises(ValueError, match="causal\\[1\\]"):
        build_dflash_attention_masks(
            windows=[None, None], causal=[True, "false"], **kwargs
        )
    with pytest.raises(ValueError, match="causal\\[0\\]"):
        build_dflash_attention_masks(windows=[None, None], causal=[1, True], **kwargs)


def test_sliding_window_config_defaults_to_all_sliding() -> None:
    assert _sliding_window_config(None, 5) == {}
    kwargs = _sliding_window_config(2048, 5)
    assert kwargs["sliding_window"] == 2048
    assert kwargs["use_sliding_window"] is True
    assert kwargs["layer_types"] == ["sliding_attention"] * 5


def test_unused_out_of_range_anchor_with_documents_is_safe() -> None:
    anchors = torch.tensor([[3, 8]])
    keep = torch.tensor([[True, False]])
    docs = torch.tensor([[0, 0, 0, 0]])
    kwargs = dict(
        anchor_positions=anchors,
        block_keep_mask=keep,
        document_ids=docs,
        ctx_len=4,
        block_size=2,
    )
    dense = _create_dflash_dense_attention_mask(**kwargs)
    mask_mod = _create_dflash_mask_mod(**kwargs)
    # Unused block queries must still safely attend only to their own draft key.
    assert int(dense[0, 0, 2].sum()) == 1
    assert bool(dense[0, 0, 2, 6]) is True
    assert int(dense[0, 0, 3].sum()) == 1
    assert bool(dense[0, 0, 3, 7]) is True
    for query in range(4):
        for key in range(8):
            assert bool(mask_mod(0, 0, query, key)) == bool(dense[0, 0, query, key])


def test_ctx_len_zero_with_documents_does_not_crash() -> None:
    anchors = torch.tensor([[0]])
    keep = torch.tensor([[True]])
    docs = torch.zeros(1, 0, dtype=torch.long)
    dense = _create_dflash_dense_attention_mask(
        anchors,
        keep,
        ctx_len=0,
        block_size=2,
        document_ids=docs,
    )
    assert dense.shape == (1, 1, 2, 2)
    mask_mod = _create_dflash_mask_mod(
        anchors,
        keep,
        ctx_len=0,
        block_size=2,
        document_ids=docs,
    )
    for query in range(2):
        for key in range(2):
            assert bool(mask_mod(0, 0, query, key)) == bool(dense[0, 0, query, key])


def test_mask_inputs_validate_shapes_and_sizes() -> None:
    anchors = torch.tensor([[0]])
    keep = torch.tensor([[True]])
    docs = torch.tensor([[0, 0]])
    with pytest.raises(ValueError, match="block_size"):
        _create_dflash_dense_attention_mask(anchors, keep, ctx_len=2, block_size=0)
    with pytest.raises(ValueError, match="ctx_len"):
        _create_dflash_dense_attention_mask(anchors, keep, ctx_len=-1, block_size=2)
    with pytest.raises(ValueError, match="same shape"):
        _create_dflash_dense_attention_mask(
            anchors, torch.ones(1, 2, dtype=torch.bool), ctx_len=2, block_size=2
        )
    with pytest.raises(ValueError, match="document_ids"):
        _create_dflash_dense_attention_mask(
            anchors, keep, ctx_len=4, block_size=2, document_ids=docs
        )
    with pytest.raises(TypeError, match="torch.device"):
        build_dflash_attention_masks(
            anchor_positions=anchors,
            block_keep_mask=keep,
            ctx_len=2,
            block_size=2,
            device="cpu",
            windows=[None],
        )


def test_document_boundary_validity_rejects_invalid_indices_and_sizes() -> None:
    docs = torch.zeros(1, 4, dtype=torch.long)
    valid = torch.ones(1, 4, dtype=torch.bool)
    indices = torch.tensor([[-1, 0, 4, 5]])
    kept = _document_boundary_validity(
        valid,
        indices=indices,
        document_ids=docs,
        block_size=2,
        seq_len=4,
    )
    assert kept.tolist() == [[False, True, False, False]]

    with pytest.raises(ValueError, match="block_size"):
        _document_boundary_validity(
            valid, indices=indices, document_ids=docs, block_size=0, seq_len=4
        )
    with pytest.raises(ValueError, match="seq_len"):
        _document_boundary_validity(
            valid, indices=indices, document_ids=docs, block_size=2, seq_len=0
        )
    with pytest.raises(ValueError, match="document_ids"):
        _document_boundary_validity(
            valid,
            indices=indices,
            document_ids=torch.zeros(1, 2, dtype=torch.long),
            block_size=2,
            seq_len=4,
        )


def test_build_masks_cuda_branch_lazily_imports_flex_attention(monkeypatch) -> None:
    import sys
    import types

    calls: list[dict] = []
    sentinel = object()

    def fake_compile(**kwargs):
        calls.append(kwargs)
        return sentinel

    fake_module = types.ModuleType("verl_speco.models.dflash.flex_attention")
    fake_module.compile_friendly_create_block_mask = fake_compile
    fake_parent = types.ModuleType("verl_speco.models.dflash")
    fake_parent.__path__ = []
    fake_parent.flex_attention = fake_module
    monkeypatch.setitem(sys.modules, "verl_speco.models.dflash", fake_parent)
    monkeypatch.setitem(
        sys.modules, "verl_speco.models.dflash.flex_attention", fake_module
    )

    block_mask, dense_mask = build_dflash_attention_masks(
        anchor_positions=torch.tensor([[1]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=4,
        block_size=2,
        device=torch.device("cuda"),
        windows=[None],
    )
    assert block_mask is sentinel
    assert dense_mask is None
    assert len(calls) == 1
    assert calls[0]["B"] == 1
    assert calls[0]["H"] is None
    assert calls[0]["Q_LEN"] == 2
    assert calls[0]["KV_LEN"] == 6
    assert calls[0]["device"] == torch.device("cuda")


@pytest.mark.parametrize("sliding_window", [None, 3])
def test_no_document_ids_preserves_anchor_at_context_end(sliding_window) -> None:
    """Regression: document isolation must not change document_ids=None masks.

    With anchors [5, 8] and ctx_len=8, block 1 sits exactly at the context end.
    Its queries historically see the anchor-relative context prefix (all of it
    when no window is set) plus every draft key in their own block.
    """
    ctx_len = 8
    block_size = 3
    anchors = torch.tensor([[5, 8]])
    keep = torch.tensor([[True, True]])
    kwargs = dict(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=sliding_window,
    )
    dense = _create_dflash_dense_attention_mask(**kwargs)
    mask_mod = _create_dflash_mask_mod(**kwargs)

    expected_context = {
        0: list(range(0 if sliding_window is None else 5 - sliding_window, 5)),
        1: list(range(0 if sliding_window is None else 8 - sliding_window, 8)),
    }
    total_len = ctx_len + anchors.shape[1] * block_size
    for block in range(anchors.shape[1]):
        own_draft = list(
            range(ctx_len + block * block_size, ctx_len + (block + 1) * block_size)
        )
        for query in range(block * block_size, (block + 1) * block_size):
            visible = dense[0, 0, query].nonzero().flatten().tolist()
            assert visible == expected_context[block] + own_draft
            for key in range(total_len):
                assert bool(mask_mod(0, 0, query, key)) == bool(dense[0, 0, query, key])


@pytest.mark.parametrize("keep_value", [True, False])
@pytest.mark.parametrize("anchor", [4, 9])
def test_out_of_range_anchor_never_accesses_document_context(
    anchor, keep_value
) -> None:
    anchors = torch.tensor([[anchor]])
    keep = torch.tensor([[keep_value]])
    docs = torch.tensor([[0, 0, 1, 1]])
    kwargs = dict(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=4,
        block_size=2,
        document_ids=docs,
    )
    dense = _create_dflash_dense_attention_mask(**kwargs)
    mask_mod = _create_dflash_mask_mod(**kwargs)
    for query in range(2):
        assert int(dense[0, 0, query, :4].sum()) == 0
        assert int(dense[0, 0, query].sum()) == 1
        assert bool(dense[0, 0, query, 4 + query]) is True
        for key in range(6):
            assert bool(mask_mod(0, 0, query, key)) == bool(dense[0, 0, query, key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
@pytest.mark.parametrize("sliding_window", [None, 2])
@pytest.mark.parametrize("block_size", [3, 4])
def test_cuda_flex_block_mask_matches_dense_mask(sliding_window, block_size) -> None:
    device = torch.device("cuda")
    anchors = torch.tensor([[4, 9]], device=device)
    keep = torch.tensor([[True, False]], device=device)
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, -1]], device=device)
    ctx_len = 7
    block_mask, _ = build_dflash_attention_masks(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        device=device,
        windows=[sliding_window],
        document_ids=docs,
    )
    dense = _create_dflash_dense_attention_mask(
        anchors.cpu(),
        keep.cpu(),
        ctx_len,
        block_size,
        sliding_window=sliding_window,
        document_ids=docs.cpu(),
    )
    total_len = ctx_len + anchors.shape[1] * block_size
    for query in range(anchors.shape[1] * block_size):
        for key in range(total_len):
            flex_value = block_mask.mask_mod(0, 0, query, key)
            if torch.is_tensor(flex_value):
                flex_value = bool(flex_value.item())
            else:
                flex_value = bool(flex_value)
            assert flex_value == bool(dense[0, 0, query, key])
