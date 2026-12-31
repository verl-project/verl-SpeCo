# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import pytest

from verl_speco.trainer.scheduler.context_parallel import (
    plan_block_ranges,
    plan_cp_groups,
    plan_ulysses_chunks,
)


def test_node_local_groups_and_padding():
    assert plan_cp_groups(4, 2, 2, "ulysses") == ((0, 1), (2, 3), (4, 5), (6, 7))
    with pytest.raises(ValueError, match="nproc_per_node"):
        plan_cp_groups(6, 2, 4, "ulysses")
    with pytest.raises(ValueError, match="method"):
        plan_cp_groups(4, 1, 2, "unknown")
    with pytest.raises(ValueError, match="method"):
        plan_cp_groups(4, 1, 2, "split_kv")
    assert plan_ulysses_chunks(17, 2) == ((0, 9), (9, 18))
    assert plan_block_ranges(1, 2) == ((0, 1), (1, 2))
    assert plan_block_ranges(0, 2) == ((0, 1), (1, 2))
