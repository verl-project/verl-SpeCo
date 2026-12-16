# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from types import SimpleNamespace

import pytest

from verl_speco.trainer.scheduler import StandaloneQueueState
from verl_speco.trainer.standalone_data import ReadyEntry
from verl_speco.trainer.standalone_packing import DraftPlanner, validate_buckets


def sample(i, length, active=True):
    request = {
        "feature_positions": list(range(length)),
        "loss_mask": [int(active)] * length,
    }
    return ReadyEntry(str(i), {"sequence_no": i, "request": request})


def planner(**options):
    training = {
        "dspark_block_size": 2,
        "dspark_num_anchors": 4,
        "packing": {"enable": True, "cost_aware": True, **options},
    }
    return DraftPlanner.from_config(
        SimpleNamespace(training=training, speculative_algorithm="DSPARK"),
        references=True,
    )


def test_rank_balance_preserves_global_batch_and_bounds():
    entries = [sample(i, n) for i, n in enumerate([16, 14, 4, 2])]
    p = planner()
    result = list(p.plan(entries, 2, 2))
    assert [e.key for e in result] == ["0", "3", "1", "2"]
    assert result == list(p.plan(entries, 2, 2))


def test_same_length_uses_supervision_and_history():
    entries = [sample(i, 12, i < 2) for i in range(4)]
    p = planner()
    result = list(p.plan(entries, 2, 2))
    assert [p.describe(e).candidates for e in result] == [10, 0, 10, 0]
    early, late = sample(4, 12), sample(5, 12)
    early.tag["request"]["loss_mask"] = [1] * 5 + [0] * 7
    late.tag["request"]["loss_mask"] = [0] * 6 + [1] * 5 + [0]
    assert p.cost([p.describe(early)]) < p.cost([p.describe(late)])


def test_window_preserves_plans_across_refresh_and_respects_budget():
    queue = StandaloneQueueState(3, 2)
    entries = [sample(i, n) for i, n in enumerate([2, 16, 4, 14, 64, 64], 1)]
    queue.refresh(entries)
    p = planner(lookahead_steps=4, static_buckets=[8, 16, 64])
    p.reorder(queue, 2, remaining=2)
    first, _ = queue.reserve()
    assert first.keys == ("2", "4")
    queue.refresh([sample(0, 128), *entries])
    second, _ = queue.reserve()
    assert second.keys == ("3", "1")
    assert [e.key for e in queue.ready] == ["0", "5", "6"]
    assert queue.planned_samples == 0


@pytest.mark.parametrize("buckets", [[0], [3], [4, 4], [8, 4], [True]])
def test_invalid_static_buckets(buckets):
    with pytest.raises(ValueError, match="static_buckets"):
        validate_buckets(buckets, 2, 0)


def test_invalid_lookahead_and_limit():
    with pytest.raises(ValueError, match="lookahead"):
        planner(lookahead_steps=0)
    with pytest.raises(ValueError, match="max_packed_len"):
        planner(max_packed_len=12, static_buckets=[8, 16])


def test_cost_uses_selected_positions_and_contiguous_label_prefixes():
    entry = sample(1, 10)
    entry.tag["request"]["feature_positions"] = list(range(2, 10))
    entry.tag["request"]["loss_mask"] = [1, 1, 0, 1, 1, 0, 1, 1, 1, 0]
    doc = planner().describe(entry)
    assert (doc.length, doc.candidates, doc.labels) == (8, 3, 4)


@pytest.mark.parametrize("buckets", [[], [16]])
def test_lookahead_rejects_cheaper_plan_that_loses_anchors(buckets):
    p = planner(lookahead_steps=2, static_buckets=buckets)
    entries = [sample(i, length) for i, length in enumerate([6, 2, 6, 2])]
    # FIFO fills both rows' four slots. Grouping the two long documents
    # saturates one row and leaves the other with at most one valid anchor.
    metrics = {}
    assert p.plan(entries, world_size=1, batch_size=2, metrics=metrics) == entries
    assert metrics["fallback"] == 1
    assert metrics["reordered"] == 0


def test_lookahead_preserves_partial_tail_anchors():
    p = planner(lookahead_steps=2)
    entries = [sample(i, 2 if i % 2 else 4, i % 2 == 1) for i in range(4)]
    # The backend clamps a shifted block at the physical row end. Only the
    # final document can contribute a partial block, even with no full blocks.
    assert p.plan(entries, world_size=1, batch_size=2) == entries


def test_swap_recovers_full_anchors_when_sorted_window_overflows():
    p = planner(lookahead_steps=2, static_buckets=[8, 24])
    entries = [sample(i, n) for i, n in enumerate([6, 6, 2, 2])]
    metrics = {}
    result = p.plan(entries, 1, 2, metrics=metrics)
    assert sorted(e.key for e in result) == ["0", "1", "2", "3"]
    assert metrics["anchor_overflow_before"] == 4
    assert metrics["anchor_overflow"] == 0
    assert metrics["swaps"] > 0
    assert metrics["padding_ratio"] == 0
    assert metrics["cost_after"] <= metrics["cost_before"]


def test_bucket_swap_reduces_padding_without_losing_anchors():
    p = planner(lookahead_steps=2, static_buckets=[12, 16])
    entries = [sample(i, n) for i, n in enumerate([8, 6, 6, 4])]
    metrics = {}
    result = p.plan(entries, 1, 2, metrics=metrics)
    assert [
        sum(len(e.tag["request"]["loss_mask"]) for e in result[i : i + 2])
        for i in (0, 2)
    ] == [12, 12]
    assert metrics["padding_ratio_before"] == pytest.approx(1 / 7)
    assert metrics["padding_ratio"] == 0
    assert metrics["shape_count"] == 1
    assert metrics["anchor_coverage"] == 0.5
    assert metrics["valid_anchors"] == metrics["valid_anchors_before"] == 8


def test_equal_cost_window_stays_fifo_and_reports_short_window():
    queue = StandaloneQueueState(3, 4)
    entries = [sample(i, 6) for i in range(8)]
    queue.refresh(entries)
    metrics = planner(lookahead_steps=4).reorder(queue, 2, remaining=1)
    assert list(queue.ready) == entries
    assert metrics["actual_lookahead_steps"] == 1
    assert metrics["reordered"] == metrics["fallback"] == 0
    assert metrics["plan_time_ms"] >= 0


def test_default_planner_keeps_legacy_resume_recipe():
    from omegaconf import OmegaConf

    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    legacy = {"packing": {"enable": True, "max_packed_len": 0}}
    training = OmegaConf.create(legacy)
    training.packing.update(cost_aware=False, lookahead_steps=1, static_buckets=[])
    expected = _standalone_recipe(legacy, None)
    assert _standalone_recipe(training, None) == expected
    training.packing.cost_aware = True
    assert _standalone_recipe(training, None) != expected
    training.packing.cost_aware = False
    training.packing.static_buckets = [16]
    assert _standalone_recipe(training, None) != expected


def test_dynamic_limit_matches_streaming_row_boundaries():
    from verl_speco.trainer.standalone_batch_prepare import _stream_plan

    p = planner(max_packed_len=10)
    entries = [sample(i, n) for i, n in enumerate([5, 6, 3, 4])]
    _, _, shape = _stream_plan(
        [e.tag for e in entries],
        algorithm="DSPARK",
        packing=True,
        block_size=p.block,
        max_packed_len=p.limit,
        max_window=None,
    )
    assert p._packed_stats([p.describe(e) for e in entries]).shape == shape == (3, 10)
