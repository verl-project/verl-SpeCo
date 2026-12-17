# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License")
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from verl_speco.backends.anchor_replay import (
    RarConfig,
    build_trace_plan,
    select_replay_anchors,
)
from verl_speco.integration.verify_trace import (
    TRACE_KEY,
    output_req_id_map,
    resolve_capture_verify_trace,
)


def _trace_plan(seq=10, anchors=((2, 1, 2, 1), (5, 2, 3, 1))):
    plan = torch.full((1, seq, 3), -1, dtype=torch.long)
    for pos, accepted, visible, reject in anchors:
        plan[0, pos] = torch.tensor([accepted, visible, reject])
    return plan


def _valid_trace():
    return {
        "layout": "dspark",
        "num_spec_tokens": 3,
        "prompt_length": 3,
        "response_length": 6,
        "steps": [
            {
                "anchor": 2,
                "commit": 1,
                "drafts": 0,
                "accepted": 0,
                "raw_generated": 1,
                "truncated": False,
            },
            {
                "anchor": 3,
                "commit": 2,
                "drafts": 3,
                "accepted": 1,
                "raw_generated": 2,
                "truncated": False,
            },
            {
                "anchor": 5,
                "commit": 3,
                "drafts": 3,
                "accepted": 3,
                "raw_generated": 4,
                "truncated": True,
            },
        ],
    }


# --- config -----------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"planner": "bogus"},
        {"random_ratio": 1.5},
        {"random_ratio": -0.1},
        {"missing_trace_policy": "ignore"},
    ],
)
def test_rar_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        RarConfig(**kwargs)


def test_rar_config_from_mapping_disabled_is_none():
    assert RarConfig.from_mapping({"enable": False}) is None
    assert RarConfig.from_mapping(None) is None
    cfg = RarConfig.from_mapping({"enable": True, "anchor_planner": "mixed"})
    assert cfg is not None and cfg.planner == "mixed"


def test_output_req_id_map_prefers_mapping_and_falls_back_to_req_ids():
    both = SimpleNamespace(req_ids=["b", "a"], req_id_to_index={"a": 0, "b": 1})
    assert output_req_id_map(both) == {"a": 0, "b": 1}
    assert output_req_id_map(SimpleNamespace(req_ids=["b", "a"])) == {"b": 0, "a": 1}
    assert output_req_id_map(SimpleNamespace()) is None


@pytest.mark.parametrize(
    "training,expected",
    [
        ({}, False),
        ({"rar": {"capture_verify_trace": True}}, True),
        ({"rar": {"enable": False, "capture_verify_trace": True}}, True),
        ({"drafter_opd": {"capture_verify_trace": True}}, True),
        ({"rar": {"enable": True}}, False),
        ({"rar": {"capture_verify_trace": True, "anchor_planner": "random"}}, False),
        ({"rar": {"capture_verify_trace": False}, "drafter_opd": {}}, False),
    ],
)
def test_resolve_capture_verify_trace(training, expected):
    assert resolve_capture_verify_trace(training) is expected


# --- trace plan -------------------------------------------------------------


def test_build_trace_plan_missing_policy():
    with pytest.raises(ValueError, match="captured verification trace"):
        build_trace_plan(
            {}, start=0, end=6, layout="dspark", capacity=3, device=torch.device("cpu")
        )
    assert (
        build_trace_plan(
            {},
            start=0,
            end=6,
            layout="dspark",
            capacity=3,
            device=torch.device("cpu"),
            allow_missing=True,
        )
        is None
    )


def test_build_trace_plan_valid():
    item = {TRACE_KEY: _valid_trace(), "_verl_feature_start": 2}
    plan = build_trace_plan(
        item, start=1, end=7, layout="dspark", capacity=3, device=torch.device("cpu")
    )
    assert plan.shape == (6, 3)
    assert plan[0].tolist() == [1, 2, 1]
    assert plan[2].tolist() == [3, 3, 0]
    assert (plan[1] == -1).all()


# --- anchor selection -------------------------------------------------------


def test_trace_planner_uses_only_recorded_anchors():
    torch.manual_seed(0)
    anchors = torch.tensor([[1, 3, 6, 7]])
    keep = torch.ones(1, 4, dtype=torch.bool)
    sel = select_replay_anchors(
        anchors=anchors,
        keep=keep,
        trace_plan=_trace_plan(),
        cfg=RarConfig(planner="trace"),
    )
    served = set(sel.anchors[sel.keep].tolist())
    assert served == {2, 5}
    assert int(sel.keep.sum()) == 2
    assert sel.missing_rows == 0 and sel.skipped_rows == 0


def test_mixed_planner_splits_random_and_trace():
    torch.manual_seed(0)
    anchors = torch.tensor([[1, 3, 6, 7]])
    keep = torch.ones(1, 4, dtype=torch.bool)
    sel = select_replay_anchors(
        anchors=anchors,
        keep=keep,
        trace_plan=_trace_plan(),
        cfg=RarConfig(planner="mixed", random_ratio=0.5),
    )
    # 2 random (accepted == -1) + 2 trace slots.
    assert int((sel.accepted == -1)[sel.keep].sum()) == 2
    assert int((sel.accepted >= 0)[sel.keep].sum()) == 2
    assert int(sel.keep.sum()) == 4
    served = sel.anchors[sel.keep].tolist()
    assert len(served) == len(set(served))  # unique per row


def test_mixed_planner_leaves_short_trace_slots_unused():
    torch.manual_seed(0)
    anchors = torch.tensor([[0, 1, 2, 3]])
    keep = torch.tensor([[True, True, False, False]])
    plan = torch.full((1, 4, 3), -1, dtype=torch.long)
    plan[0, 3] = torch.tensor([1, 1, 0])
    sel = select_replay_anchors(
        anchors=anchors,
        keep=keep,
        trace_plan=plan,
        cfg=RarConfig(planner="mixed", random_ratio=0.5),
        seq_len=4,
    )
    # Two random slots plus the single usable trace slot; no uniform backfill
    # for the second trace slot.
    assert int(sel.keep.sum()) == 3
    assert int((sel.accepted == -1)[sel.keep].sum()) == 2
    assert int((sel.accepted >= 0)[sel.keep].sum()) == 1


def test_select_replay_anchors_rejects_duplicate_or_out_of_window_anchors():
    with pytest.raises(ValueError, match="unique"):
        select_replay_anchors(
            anchors=torch.tensor([[1, 1]]),
            keep=torch.ones(1, 2, dtype=torch.bool),
            trace_plan=None,
            cfg=RarConfig(planner="random"),
            seq_len=4,
        )
    with pytest.raises(ValueError, match="outside"):
        select_replay_anchors(
            anchors=torch.tensor([[1, 4]]),
            keep=torch.ones(1, 2, dtype=torch.bool),
            trace_plan=None,
            cfg=RarConfig(planner="random"),
            seq_len=4,
        )


def test_select_replay_anchors_rejects_zero_budget_and_width_mismatch():
    with pytest.raises(ValueError, match="at least one anchor"):
        select_replay_anchors(
            anchors=torch.zeros(1, 0, dtype=torch.long),
            keep=torch.zeros(1, 0, dtype=torch.bool),
            trace_plan=None,
            cfg=RarConfig(planner="random"),
        )
    with pytest.raises(ValueError, match="width"):
        select_replay_anchors(
            anchors=torch.tensor([[1, 3]]),
            keep=torch.ones(1, 2, dtype=torch.bool),
            trace_plan=_trace_plan(seq=6),
            cfg=RarConfig(planner="trace"),
            seq_len=4,
        )


def test_random_planner_is_passthrough():
    anchors = torch.tensor([[1, 3, 6, 7]])
    keep = torch.tensor([[True, True, False, True]])
    sel = select_replay_anchors(
        anchors=anchors,
        keep=keep,
        trace_plan=_trace_plan(),
        cfg=RarConfig(planner="random"),
    )
    assert sel.anchors.tolist() == anchors.tolist()
    assert sel.keep.tolist() == keep.tolist()


def test_missing_trace_error_policy_raises():
    anchors = torch.tensor([[1, 3]])
    keep = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="no usable verification trace"):
        select_replay_anchors(
            anchors=anchors,
            keep=keep,
            trace_plan=None,
            cfg=RarConfig(planner="trace", missing_trace_policy="error"),
        )


def test_missing_trace_uniform_falls_back():
    anchors = torch.tensor([[1, 3]])
    keep = torch.ones(1, 2, dtype=torch.bool)
    sel = select_replay_anchors(
        anchors=anchors,
        keep=keep,
        trace_plan=None,
        cfg=RarConfig(planner="trace", missing_trace_policy="uniform"),
    )
    assert sel.anchors.tolist() == anchors.tolist()
    assert sel.keep.tolist() == keep.tolist()
    assert sel.missing_rows == 1 and sel.skipped_rows == 0


def test_missing_trace_skip_sample_drops_row():
    anchors = torch.tensor([[1, 3]])
    keep = torch.ones(1, 2, dtype=torch.bool)
    sel = select_replay_anchors(
        anchors=anchors,
        keep=keep,
        trace_plan=None,
        cfg=RarConfig(planner="trace", missing_trace_policy="skip_sample"),
    )
    assert not bool(sel.keep.any())
    assert sel.missing_rows == 1 and sel.skipped_rows == 1


def test_all_negative_trace_is_treated_as_missing():
    plan = torch.full((1, 8, 3), -1, dtype=torch.long)
    anchors = torch.tensor([[1, 3]])
    keep = torch.ones(1, 2, dtype=torch.bool)
    sel = select_replay_anchors(
        anchors=anchors,
        keep=keep,
        trace_plan=plan,
        cfg=RarConfig(planner="trace", missing_trace_policy="uniform"),
    )
    assert sel.anchors.tolist() == anchors.tolist()
    assert sel.missing_rows == 1
