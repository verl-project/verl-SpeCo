# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import pytest

from verl_speco.trainer.scheduler.context_parallel import (
    estimate_chunk_costs,
    plan_block_ranges,
    plan_cp_groups,
    plan_split_kv_chunks,
    plan_ulysses_chunks,
)


def test_node_local_groups_and_padding():
    assert plan_cp_groups(4, 2, 2, "ulysses") == ((0, 1), (2, 3), (4, 5), (6, 7))
    with pytest.raises(ValueError, match="nproc_per_node"):
        plan_cp_groups(6, 2, 4, "split_kv")
    with pytest.raises(ValueError, match="method"):
        plan_cp_groups(4, 1, 2, "unknown")
    assert plan_ulysses_chunks(17, 2) == ((0, 9), (9, 18))
    assert plan_block_ranges(1, 2) == ((0, 1), (1, 2))
    assert plan_block_ranges(0, 2) == ((0, 1), (1, 2))


def test_packed_cost_matches_visible_pairs():
    chunks = [(i, i + 8) for i in range(0, 64, 8)]
    args = (chunks, [36, 46, 60], [0, 44, 44], [True, True, False], 4)
    assert estimate_chunk_costs(*args) == [32, 32, 32, 32, 16, 8, 0, 0]
    windows = [None, 5, 5]
    expected = [
        sum(
            4
            for key in range(lo, hi)
            for anchor in (36, 46)
            for window in windows
            if key < anchor
            and (key < 44) == (anchor < 44)
            and (window is None or anchor - key <= window)
        )
        for lo, hi in chunks
    ]
    assert estimate_chunk_costs(*args, windows=windows) == expected


@pytest.mark.parametrize("length", [64, 67, 91])
def test_split_kv_covers_padded_context_once(length):
    groups = plan_split_kv_chunks(
        length,
        4,
        anchors=[12, 28, 44, 59],
        document_starts=[0] * 4,
        keep=[True] * 4,
        block_size=4,
    )
    rows = [[i for lo, hi in group for i in range(lo, hi)] for group in groups]
    assert len({len(r) for r in rows}) == 1
    assert sorted(i for r in rows for i in r) == list(range((length + 3) // 4 * 4))
    if length == 64:
        loads = [sum(i < a for i in r for a in (12, 28, 44, 59)) for r in rows]
        assert max(loads) < 60  # contiguous first shard
