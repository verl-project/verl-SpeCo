# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import pytest

from verl_speco.trainer import context_parallel_group as cp


def test_groups_are_created_in_common_order(monkeypatch):
    monkeypatch.setattr(cp.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        cp.dist,
        "all_gather_object",
        lambda out, _: out.__setitem__(slice(None), ["a"] * 4 + ["b"] * 4),
    )
    created = []
    monkeypatch.setattr(
        cp.dist, "new_group", lambda ranks: created.append(ranks) or tuple(ranks)
    )
    assert cp.build_context_parallel_group(4, 5, 8) == (4, 5, 6, 7)
    assert created == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_cross_host_group_fails_before_creation(monkeypatch):
    monkeypatch.setattr(cp.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        cp.dist,
        "all_gather_object",
        lambda out, _: out.__setitem__(slice(None), ["a", "b"]),
    )
    monkeypatch.setattr(
        cp.dist, "new_group", lambda **_: pytest.fail("unexpected group creation")
    )
    with pytest.raises(ValueError, match="one host"):
        cp.build_context_parallel_group(2, 0, 2)
