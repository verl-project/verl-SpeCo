# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import pytest

from verl_speco.data.epoch_batching import (
    EpochBatchConfig,
    EpochBatchPlanner,
    packed_cost,
)


def test_legacy_defaults_and_explicit_conflicts():
    assert (
        EpochBatchConfig.from_training({"max_steps": 1000}, explicit_fields=set())
        is None
    )
    training = {
        "num_epochs": 3,
        "max_steps": 1000,
        "max_packed_tokens": 32,
        "packing": {"enable": True},
    }
    assert (
        EpochBatchConfig.from_training(
            training, explicit_fields={"num_epochs"}
        ).num_epochs
        == 3
    )
    for field in ("max_steps", "step", "max_samples", "batch_size_per_gpu"):
        with pytest.raises(ValueError):
            EpochBatchConfig.from_training(training, explicit_fields={field})
    with pytest.raises(ValueError, match="requires num_epochs"):
        EpochBatchConfig.from_training({"max_packed_tokens": 32}, explicit_fields=set())


@pytest.mark.parametrize("replicas", [1, 2, 4])
def test_determinism_budget_and_coverage(replicas):
    lengths = [1, 7, 3, 10, 8, 4, 13, 6, 2, 11, 1, 1, 2]
    config = EpochBatchConfig(3, 32, seed=42, alignment=4)
    planner = EpochBatchPlanner(
        lengths, config, num_replicas=replicas, dataset_fingerprint="abc"
    )
    plans = [planner.plan_epoch(e) for e in range(3)]
    for epoch, plan in enumerate(plans):
        assert plan == planner.plan_epoch(epoch)
        indices = []
        for batch in plan.batches:
            assert len(batch.assignments) == replicas
            for assigned, tokens in zip(
                batch.assignments, batch.packed_tokens, strict=True
            ):
                assert assigned
                assert tokens == sum(packed_cost(lengths[i], 4) for i in assigned)
                assert tokens <= 32
                indices.extend(assigned)
        assert len(plan.dropped_indices) < replicas
        all_indices = indices + list(plan.dropped_indices)
        assert sorted(all_indices) == list(range(len(lengths)))
        assert len(set(all_indices)) == len(lengths)
    assert planner.total_optimizer_steps() == sum(len(p.batches) for p in plans)
    assert len({p.fingerprint for p in plans}) == 3


def test_exact_fill_tail_and_rank_rotation():
    planner = EpochBatchPlanner(
        [10] * 5, EpochBatchConfig(1, 10), num_replicas=2, dataset_fingerprint="x"
    )
    plan = planner.plan_epoch(0)
    assert len(plan.batches) == 2
    assert len(plan.dropped_indices) == 1
    assert all(b.packed_tokens == (10, 10) for b in plan.batches)
    # Unequal sample counts are allowed; no fixed per-rank sample capacity.
    planner = EpochBatchPlanner(
        [10, 5, 5], EpochBatchConfig(1, 10), num_replicas=2, dataset_fingerprint="x"
    )
    assert sorted(map(len, planner.plan_epoch(0).batches[0].assignments)) == [1, 2]


@pytest.mark.parametrize(
    "lengths,replicas", [([], 1), ([3], 2), ([0, 1], 1)]
)
def test_invalid_data_fails_instead_of_zero_step_success(lengths, replicas):
    with pytest.raises(ValueError):
        EpochBatchPlanner(
            lengths,
            EpochBatchConfig(1, 32),
            num_replicas=replicas,
            dataset_fingerprint="x",
        )


def test_resume_identity_changes_with_budget_or_dataset():
    def identity(budget, source):
        return (
            EpochBatchPlanner(
                [3] * 8,
                EpochBatchConfig(1, budget),
                num_replicas=2,
                dataset_fingerprint=source,
            )
            .plan_epoch(0)
            .fingerprint
        )

    assert identity(12, "a") != identity(13, "a")
    assert identity(12, "a") != identity(12, "b")
