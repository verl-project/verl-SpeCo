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


def test_roofline_cost_is_monotonic_in_bucket_width_and_respects_sliding_window():
    entry = sample(1, 200)
    p_tight = planner(static_buckets=[256, 1024])
    p_wide = planner(static_buckets=[1024])
    doc = p_tight.describe(entry)
    assert p_tight.cost([doc]) < p_wide.cost([doc])

    p_full = DraftPlanner.from_config(
        SimpleNamespace(
            training={
                "dspark_block_size": 4,
                "dspark_num_anchors": 32,
                "packing": {"enable": True, "cost_aware": True},
            },
            speculative_algorithm="DSPARK",
        ),
        references=True,
    )
    p_sw = DraftPlanner.from_config(
        SimpleNamespace(
            training={
                "dspark_block_size": 4,
                "dspark_num_anchors": 32,
                "dspark_sliding_window": 16,
                "packing": {"enable": True, "cost_aware": True},
            },
            speculative_algorithm="DSPARK",
        ),
        references=True,
    )
    assert p_sw.describe(entry).history < p_full.describe(entry).history
    assert p_sw.cost([p_sw.describe(entry)]) < p_full.cost([p_full.describe(entry)])


def test_straggler_guided_search_balances_8gpu_4step_window_across_all_gaps():
    # 8 GPUs x batch_size 4 x lookahead 4 = 32 groups (128 samples).
    # Naive gap=1 enumeration (496 pairs) exhausts a 256-move budget before
    # trying any cross-step or distant-rank swap; straggler-guided search
    # clusters outliers and eliminates straggler bubbles across steps.
    lengths = []
    for step in range(4):
        for rank in range(8):
            if rank == 0:
                lengths.extend([1024, 128, 128, 128])
            elif rank == 7:
                lengths.extend([1024, 128, 128, 128])
            else:
                lengths.extend([128, 128, 128, 128])
    entries = [sample(i, n) for i, n in enumerate(lengths)]
    p = DraftPlanner.from_config(
        SimpleNamespace(
            training={
                "dspark_block_size": 8,
                "dspark_num_anchors": 32,
                "packing": {
                    "enable": True,
                    "cost_aware": True,
                    "lookahead_steps": 4,
                    "static_buckets": [512, 1024, 1536, 2048, 3072, 4096],
                },
            },
            speculative_algorithm="DSPARK",
        ),
        references=True,
    )
    metrics = {}
    p.plan(entries, world_size=8, batch_size=4, metrics=metrics)
    assert metrics["reordered"] == 1
    assert metrics["fallback"] == 0
    assert metrics["cost_after"] < metrics["cost_before"] * 0.75


def test_balance_uneven_ranks_isolates_heavy_tail_outliers():
    # 4 ranks, batch_size=2 (global=8): two 1024-token outliers + six 128-token docs.
    # Fixed batch_size=2 forces (1024+128)=1152 -> bucket 2048 on ranks 0 & 1.
    # Uneven ranks isolates [1024] on ranks 0 & 1 (-> bucket 1024) and packs
    # three 128-token docs on ranks 2 & 3 (-> bucket 512), halving max width.
    lengths = [1024, 128, 1024, 128, 128, 128, 128, 128]
    entries = [sample(i, n) for i, n in enumerate(lengths)]
    base_training = {
        "dspark_block_size": 8,
        "dspark_num_anchors": 32,
        "packing": {
            "enable": True,
            "cost_aware": True,
            "static_buckets": [512, 1024, 2048],
        },
    }
    p_even = DraftPlanner.from_config(
        SimpleNamespace(training=base_training, speculative_algorithm="DSPARK"),
        references=True,
    )
    uneven_training = {
        **base_training,
        "packing": {**base_training["packing"], "balance_uneven_ranks": True},
    }
    p_uneven = DraftPlanner.from_config(
        SimpleNamespace(training=uneven_training, speculative_algorithm="DSPARK"),
        references=True,
    )
    m_even, m_uneven = {}, {}
    p_even.plan_steps(entries, world_size=4, batch_size=2, metrics=m_even)
    steps_uneven = p_uneven.plan_steps(
        entries, world_size=4, batch_size=2, metrics=m_uneven
    )
    rank_groups = steps_uneven[0]
    assert len(rank_groups) == 4
    assert all(len(g) >= 1 for g in rank_groups)
    assert sorted(len(g) for g in rank_groups) == [1, 1, 3, 3]
    assert m_uneven["cost_after"] < m_even["cost_after"]


def test_sliding_lookahead_reservoir_clusters_and_prevents_starvation():
    # Stream with 1 long outlier per batch; sliding reservoir holds outliers
    # across dispatches until they pair up or hit max_age, never starving them.
    queue = StandaloneQueueState(4, 2)
    entries = [sample(i, n) for i, n in enumerate([1024, 128, 1024, 128, 128, 128], 1)]
    queue.refresh(entries)
    p = DraftPlanner.from_config(
        SimpleNamespace(
            training={
                "dspark_block_size": 8,
                "dspark_num_anchors": 32,
                "packing": {
                    "enable": True,
                    "cost_aware": True,
                    "lookahead_steps": 2,
                    "sliding_lookahead": True,
                    "static_buckets": [256, 1024],
                },
            },
            speculative_algorithm="DSPARK",
        ),
        references=True,
    )
    dispatched = []
    for _ in range(3):
        metrics = p.reorder(queue, world_size=2, remaining=None)
        assert queue.planned_samples == 2
        assert metrics["reservoir_max_age"] <= 2 * p.lookahead if len(queue.ready) > 2 else True
        _, selected = queue.reserve()
        dispatched.append(sorted(len(e.tag["request"]["loss_mask"]) for e in selected))
    # First two dispatches pick clean homogeneous 128-pairs; the two 1024
    # outliers automatically pair together in one balanced step!
    assert dispatched == [[128, 128], [128, 128], [1024, 1024]]


def test_dsv4_dspark_and_precomputed_doc_stats_and_recipe_compat():
    from omegaconf import OmegaConf

    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    p = DraftPlanner.from_config(
        SimpleNamespace(
            training={
                "dsv4_dspark_block_size": 6,
                "dsv4_dspark_num_anchors": 64,
                "packing": {"enable": True, "cost_aware": True},
            },
            speculative_algorithm="DSV4_DSPARK",
        ),
        references=True,
    )
    assert (p.block, p.anchors) == (6, 64)

    e = sample(10, 24)
    expected = p.describe(e)
    e2 = sample(11, 24)
    e2.tag["_speco_doc_stats"] = {
        "block": 6,
        "window": 0,
        "sliding_window": None,
        "length": expected.length,
        "candidates": expected.candidates,
        "history": expected.history,
        "labels": expected.labels,
        "partial_candidates": expected.partial_candidates,
    }
    assert p.describe(e2) == expected

    legacy = {"packing": {"enable": True, "max_packed_len": 0}}
    training = OmegaConf.create(legacy)
    training.packing.update(
        cost_aware=False,
        lookahead_steps=1,
        static_buckets=[],
        sliding_lookahead=False,
        balance_uneven_ranks=False,
    )
    assert _standalone_recipe(training, None) == _standalone_recipe(legacy, None)


@pytest.mark.parametrize(
    "lengths,buckets",
    [
        ([100, 10, 100, 12], []),  # Peak slots alone increase.
        ([100, 3, 100, 4], [256]),  # Fixed width, fewer full anchors.
        ([100, 3, 100, 4], []),
    ],
)
def test_sliding_lookahead_protects_whole_window(lengths, buckets):
    p = planner(lookahead_steps=2, sliding_lookahead=True, static_buckets=buckets)
    queue = StandaloneQueueState(2, 2)
    entries = [sample(i, n) for i, n in enumerate(lengths)]
    queue.refresh(entries)
    metrics = p.reorder(queue, world_size=1, remaining=None)
    assert metrics["fallback"] == 1
    assert list(queue.ready) == entries


def test_sliding_lookahead_forgets_final_batch():
    p = planner(lookahead_steps=2, sliding_lookahead=True)
    queue = StandaloneQueueState(2, 2)
    queue.refresh([sample(i, 8) for i in range(4)])
    p.reorder(queue, world_size=1, remaining=None)
    queue.reserve()
    assert len(p._reservoir_ages) == 2
    p.reorder(queue, world_size=1, remaining=None)
    queue.reserve()
    assert not p._reservoir_ages


def test_sliding_deadlines_survive_bursts_and_out_of_order_refresh():
    p = planner(lookahead_steps=2, sliding_lookahead=True)
    queue = StandaloneQueueState(32, 2)
    queue.refresh([sample(i, 8 + i) for i in range(20, 36)])
    first_seen = {}
    for step in range(16):
        if 0 < step <= 8:
            queue.refresh([*queue.ready, sample(2 * step, 8), sample(2 * step + 1, 8)])
        metrics = p.reorder(queue, world_size=1, remaining=None)
        for entry in list(queue.ready)[:2 * metrics["actual_lookahead_steps"]]:
            first_seen.setdefault(entry.key, step)
        _, selected = queue.reserve()
        for entry in selected:
            assert step - first_seen[entry.key] <= 2 * p.lookahead
        assert metrics["reservoir_max_age"] <= 2 * p.lookahead
    assert len(first_seen) == 32
    assert not p._reservoir_ages


@pytest.mark.parametrize("lengths", [[6, 6, 2, 2], [6, 7, 2, 2]])
def test_sliding_recovers_anchors_without_delaying_due_sample(lengths):
    p = planner(lookahead_steps=2, sliding_lookahead=True, static_buckets=[8, 16])
    queue = StandaloneQueueState(2, 2)
    entries = [sample(i, n) for i, n in enumerate(lengths)]
    queue.refresh(entries)
    p._reservoir_ages[entries[0].key] = 4
    metrics = p.reorder(queue, world_size=1, remaining=None)
    _, selected = queue.reserve()
    assert entries[0] in selected
    assert metrics["fallback"] == 0
    assert metrics["reordered"] == 1
    assert metrics["anchor_overflow"] == 0
    assert metrics["reservoir_max_age"] <= 4
    for group in (selected, queue.ready):
        stats = p._packed_stats([p.describe(e) for e in group])
        assert stats.full == 4
        assert stats.slots <= 16
