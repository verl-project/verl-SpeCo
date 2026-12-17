# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Regression checks for rolling-window training on Ascend."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from test_bubble_review_regressions import _methods
from verl_speco.trainer.scheduler.data_status_policy import (
    ConservativeTrainingDataStatusPolicy,
)
from verl_speco.trainer.scheduler.schedule_types import TrainingDataStatus


@pytest.mark.parametrize(
    "hold", ["none", "active", "prepared", "buffered", "training", "partial"]
)
def test_parked_head_rebind_requires_unused_full_snapshot(hold):
    worker = _methods(
        "verl_speco/workers/speco_worker.py",
        "SpecoWorker",
        {"_rebind_expired_dspark_parked_head"},
    )()
    old, current = torch.zeros(2, 3), torch.ones(2, 3)
    pruned = []
    worker.is_drafter_group_leader = False
    worker._reclaim_control_lock = nullcontext
    worker._prepared_training_plan_id = "plan" if hold == "prepared" else None
    worker._active_drafter_training_plan_id = "plan" if hold == "active" else None
    trainer = worker.trainer = SimpleNamespace(
        current_rl_step=4,
        dspark_history_window=1,
        _ascend_rollout_windows=True,
        _parked_target_lm_head_source=old,
        _parked_target_lm_head_version=2,
        _applied_target_lm_head_weight_step=2,
        _dspark_training_versions={2} if hold == "training" else set(),
        data_buffer=SimpleNamespace(
            get_all_data=lambda: [{"target_version": 2}] if hold == "buffered" else []
        ),
        _target_lm_head_snapshots={
            3: {"weight": current, "row_indices": [1] if hold == "partial" else None}
        },
        _prune_dspark_history_heads=lambda: pruned.append(True),
    )
    worker._rebind_expired_dspark_parked_head()
    assert trainer._parked_target_lm_head_source is (current if hold == "none" else old)
    assert trainer._parked_target_lm_head_version == (3 if hold == "none" else 2)
    assert (
        trainer._applied_target_lm_head_weight_step
        == trainer._parked_target_lm_head_version
    )
    assert bool(pruned) == (hold == "none")


def test_empty_rank_limits_capacity_without_inventing_version():
    policy = ConservativeTrainingDataStatusPolicy()
    empty = TrainingDataStatus.from_mapping({"worker_id": "empty"})
    full = TrainingDataStatus.from_mapping(
        {
            "worker_id": "full",
            "data_version": 4,
            "trainable_samples": 8,
            "trainable_batches": 1,
        }
    )
    status = policy.aggregate([empty, full], global_step=4)
    assert status.data_version == 4 and status.data_version_consistent
    assert status.trainable_batches == status.trainable_samples == 0
    assert policy.aggregate([empty], global_step=4).data_version is None
    other = TrainingDataStatus.from_mapping({"worker_id": "other", "data_version": 3})
    assert not policy.aggregate([other, full], global_step=4).data_version_consistent


def test_fsdp2_releases_overlapping_groups_once_after_world_barrier(monkeypatch):
    from verl_speco.trainer import base_trainer as base

    events = []

    def group(name):
        backend = SimpleNamespace(
            _delete_tcpstore_key=lambda: events.append("delete-" + name),
            abort_hccl_comm=lambda _: events.append("abort-" + name),
        )
        return SimpleNamespace(_get_backend=lambda device: backend)

    world, shard, replica = group("world"), group("shard"), group("replica")
    dist = SimpleNamespace(
        group=SimpleNamespace(WORLD=world),
        GroupMember=SimpleNamespace(NON_GROUP_MEMBER=object()),
        is_initialized=lambda: True,
        get_world_size=lambda group: 4,
        barrier=lambda group: events.append(
            "world" if group is world else "unexpected"
        ),
        get_rank=lambda: 0,
    )
    monkeypatch.setattr(base, "dist", dist)
    monkeypatch.setattr(base, "device_name", "npu")
    monkeypatch.setattr(base, "torch", SimpleNamespace(device=lambda name: name))
    trainer = base.DrafterBaseTrainer.__new__(base.DrafterBaseTrainer)
    trainer.park_hccl_after_drafter_training = True
    trainer.backend = SimpleNamespace(model_type="dspark")
    trainer._drafter_strategy = lambda: "fsdp2"
    trainer.device_module = SimpleNamespace(mem_get_info=lambda: (0, 0))
    trainer.fsdp_device_mesh = SimpleNamespace(
        ndim=2,
        mesh_dim_names=("shard", "replica"),
        get_group={"shard": shard, "replica": replica}.__getitem__,
    )
    trainer.training_process_group = shard
    trainer.data_parallel_process_group = replica
    trainer._park_idle_drafter_hccl()
    assert events == [
        "world",
        "delete-world",
        "abort-world",
        "delete-shard",
        "abort-shard",
        "delete-replica",
        "abort-replica",
    ]
