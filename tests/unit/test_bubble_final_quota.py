# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Final quota completion must precede final checkpoint and validation."""

import time
from dataclasses import replace
from types import SimpleNamespace
from types import MethodType
from contextlib import contextmanager
import dataclasses

import pytest

from test_bubble_review_regressions import _methods
from test_rollout_idle_worker_scheduler import (
    _scheduler_with_statuses,
    _auto_idle_config,
    _context,
    _status,
)
from verl_speco.trainer.scheduler.lifecycle import BeforeActorUpdateContext
from verl_speco.trainer.scheduler import (
    TrainingPlan,
    DrafterExecutionStrategy,
    CollectionPlan,
    CollectionOutcome,
)


def _driver(*, step=50, bubble=True, debt=0):
    cls = _methods(
        "verl_speco/trainer/speco_ray_trainer.py",
        "SpecoRayPPOTrainer",
        {"_speco_is_final_training_step", "_speco_finalize_quota_publication"},
        time=time,
    )
    driver = cls()
    driver.global_steps, driver.total_training_steps = step, 50
    driver._speco_rollout_idle_worker_enabled = lambda: bubble
    driver._speco_drafter_schedule_config = lambda: SimpleNamespace(
        training_quota_enable=True
    )
    driver._pending_drafter_publish_refs = None
    driver._speco_deferred_publish_count = 0
    scheduler = SimpleNamespace(
        _training_quota_debt_steps=debt,
        training_work_metrics=lambda: {"bubble/training_quota_debt_steps": debt},
    )
    driver._speco_get_drafter_scheduler = lambda: scheduler
    return driver


@pytest.mark.parametrize("step,bubble", [(20, True), (50, False)])
def test_periodic_and_sync_boundaries_do_not_drain(step, bubble):
    driver = _driver(step=step, bubble=bubble, debt=20)
    assert (
        driver._speco_finalize_quota_publication(lambda **kw: pytest.fail("drain"))
        == {}
    )


def test_unfinished_final_quota_fails_instead_of_silent_success():
    driver = _driver(debt=20)
    with pytest.raises(RuntimeError, match="remaining_optimizer_steps=20"):
        driver._speco_finalize_quota_publication(lambda **kw: pytest.fail("drain"))


def test_final_waits_for_apply_ack_before_checkpoint():
    driver = _driver()
    driver._speco_deferred_publish_count = 1
    calls = []

    def drain(**kw):
        assert kw["safe_point"] == "final_training_step"
        calls.append("stage")
        driver._speco_deferred_publish_count = 0
        driver._pending_drafter_publish_refs = ["pending-apply"]
        return {}

    def wait():
        calls.append("apply_ack")
        driver._pending_drafter_publish_refs = None

    driver._speco_wait_pending_drafter_publish = wait
    metrics = driver._speco_finalize_quota_publication(drain)
    calls.extend(["checkpoint", "validation"])
    assert calls == ["stage", "apply_ack", "checkpoint", "validation"]
    assert metrics["bubble/final_quota_completed"] == 1


def test_final_propagates_publish_failure():
    driver = _driver()
    driver._pending_drafter_publish_refs = ["bad-ack"]

    def wait():
        raise RuntimeError("invalid apply ACK")

    driver._speco_wait_pending_drafter_publish = wait
    with pytest.raises(RuntimeError, match="invalid apply ACK"):
        driver._speco_finalize_quota_publication(lambda **kw: {})


def test_final_no_progress_does_not_loop():
    driver = _driver()
    driver._speco_deferred_publish_count = 1
    with pytest.raises(RuntimeError, match="no progress"):
        driver._speco_finalize_quota_publication(lambda **kw: {})


@pytest.mark.parametrize("force", [False, True])
def test_last_quota_completes_before_normal_lag_deadline(force):
    scheduler = _scheduler_with_statuses(("0", "1"))
    group = ("0", "1")
    scheduler._metadata_idle_training_groups = (group,)
    scheduler._idle_worker_writer_group = group
    scheduler._idle_worker_writer_state_version = 44
    scheduler._idle_optimizer_initialized_groups.add(group)
    scheduler._training_quota_debt_steps = 20
    scheduler._training_quota_oldest_cycle_step = 48
    scheduler._training_quota_last_cycle_step = 48
    scheduler._training_quota_data_version = 48
    scheduler._worker_executor = replace(
        scheduler._worker_executor,
        inspect_data=lambda *args, **kw: [
            {
                **replace(
                    _status(worker),
                    data_version=48,
                    target_version=48,
                    oldest_sample_step=48,
                    newest_sample_step=48,
                ).__dict__,
                "available": True,
            }
            for worker in group
        ],
    )
    config = replace(
        _auto_idle_config(2),
        training_quota_enable=True,
        training_interval_steps=4,
        training_quota_max_completion_lag_steps=3,
        training_quota_max_sync_topup_steps=2,
    )
    context = replace(_context(), global_step=50, collected_samples_this_step=0)
    plan = scheduler._plan_training_quota_topup(context, config, force_completion=force)
    if force:
        assert plan.launch and plan.max_batches == 20
        assert plan.target_worker_ids == group
        assert plan.required_target_version == plan.data_version == 48
        assert plan.reason == "quota_forced_completion_ready"
    else:
        assert plan is None


def test_force_only_from_explicit_final_context():
    scheduler = _scheduler_with_statuses(("0",))
    config = replace(_auto_idle_config(1), training_quota_enable=True)
    calls = []
    scheduler._plan_training_quota_topup = lambda *args, **kw: calls.append(kw) or None
    scheduler.on_before_actor_update(
        BeforeActorUpdateContext(
            schedule_context=_context(),
            config=config,
            force_quota_completion=True,
        )
    )
    assert calls == [{"force_completion": True}]


def test_final_actor_hook_trains_and_publishes_before_returning_to_save(monkeypatch):
    monkeypatch.delenv("VERL_SPECO_PHASE_TIMING", raising=False)
    cls = _methods(
        "verl_speco/trainer/speco_ray_trainer.py",
        "SpecoRayPPOTrainer",
        {
            "_speco_online_fit_hooks",
            "_speco_is_final_training_step",
            "_speco_finalize_quota_publication",
            "_speco_merge_training_metrics",
        },
        time=time,
        MethodType=MethodType,
        dataclasses=dataclasses,
        CollectionPlan=CollectionPlan,
        CollectionOutcome=CollectionOutcome,
        DrafterExecutionStrategy=DrafterExecutionStrategy,
        _speco_optional_float=lambda value: float(value) if value is not None else None,
        _speco_metric_float=lambda value: float(value) if value is not None else None,
    )
    driver = cls()
    driver.global_steps, driver.total_training_steps = 50, 50
    driver._pending_drafter_publish_refs = None
    driver._pending_target_lm_head_sync = None
    driver._speco_rollout_idle_worker_enabled = lambda: True
    driver._speco_drafter_schedule_config = lambda: SimpleNamespace(
        training_quota_enable=True, training_quota_allow_critical_path_fallback=True
    )
    calls = []
    scheduler = SimpleNamespace(
        _training_quota_debt_steps=20,
        needs_idle_optimizer_bootstrap=lambda config: False,
        plan_publish=lambda **kw: SimpleNamespace(publish=True),
    )
    scheduler.training_work_metrics = lambda: {
        "bubble/training_quota_debt_steps": scheduler._training_quota_debt_steps
    }
    driver._speco_get_drafter_scheduler = lambda: scheduler
    driver._speco_rollout_generation_target = lambda: SimpleNamespace(
        generate_sequences=lambda: None
    )
    driver.checkpoint_manager = SimpleNamespace(update_weights=lambda *args: None)
    driver._compute_old_log_prob = lambda batch: batch
    driver._speco_oldlogprob_collection_requested = lambda: False
    driver._speco_oldlogprob_entropy_hook_enabled = lambda: False
    result = SimpleNamespace(meta_info={"metrics": {}})
    driver._update_actor = lambda *args: calls.append("actor") or result
    driver._speco_pop_rollout_idle_metrics = lambda: {}
    driver._speco_poll_pending_drafter_training = lambda: (None, None)
    driver._speco_poll_target_lm_head_prefetch = lambda: {}
    driver._speco_capture_dspark_history_head = lambda: {}
    driver._speco_dspark_history_enabled = lambda: False
    plan = TrainingPlan(
        launch=True,
        reason="quota_forced_completion_ready",
        interval_matched=False,
        execution_strategy=DrafterExecutionStrategy.ROLLOUT_IDLE_WORKER,
        source_global_step=50,
        max_batches=20,
        publish_after_success=True,
        required_target_version=48,
        data_version=48,
        target_worker_ids=("0", "1"),
    )
    planned = []

    def before(**kw):
        assert kw["force_quota_completion"]
        planned.append(True)
        return SimpleNamespace(
            training_plan=replace(plan, launch=False) if len(planned) == 1 else plan,
            metrics={},
        )

    driver._speco_on_before_actor_update = before
    driver._speco_log_drafter_training_plan = lambda *args: None
    driver._speco_should_prefetch_target_lm_head = lambda: False
    driver._speco_park_drafter_training_memory = lambda *args: {}
    driver._speco_wait_target_lm_head_prefetch = (
        lambda: calls.append("head_ready") or {}
    )
    driver._speco_gate_bubble_quota_topup = lambda requested: (requested, {})

    def train(requested):
        assert requested.required_target_version == 48 and requested.max_batches == 20
        calls.append("topup20")
        scheduler._training_quota_debt_steps = 0
        return True, {"drafter/trained": 1, "drafter/train_successful_steps_max": 20}

    driver._speco_train_drafter = train

    def publish(*args, **kw):
        calls.append("stage")
        driver._pending_drafter_publish_refs = ["apply"]
        return {"drafter/published": 1}

    driver._speco_publish_drafter_weights = publish

    def wait():
        if driver._pending_drafter_publish_refs:
            calls.append("apply_ack")
            driver._pending_drafter_publish_refs = None

    driver._speco_wait_pending_drafter_publish = wait
    driver._speco_maybe_save_freeze_branch_checkpoint = lambda: None
    driver._speco_flush_request_accept_len_payloads = lambda: None
    driver._speco_update_output_metrics = (
        lambda output, metrics: output.meta_info["metrics"].update(metrics) or output
    )
    with contextmanager(driver._speco_online_fit_hooks)():
        output = driver._update_actor(object())
        calls.extend(["checkpoint", "validation"])
        assert calls == [
            "actor",
            "head_ready",
            "topup20",
            "stage",
            "apply_ack",
            "checkpoint",
            "validation",
        ]
        assert output.meta_info["metrics"]["bubble/final_quota_completed"] == 1


@pytest.mark.parametrize("capacity_error", ["budget", "put", "spill", "ack", "wrapped", "other", None])
def test_dspark_history_capacity_skips_unpublished_samples(capacity_error, caplog):
    import logging

    import ray

    from verl_speco.trainer.data_buffer import DataBuffer

    cls = _methods(
        "verl_speco/trainer/speco_ray_trainer.py",
        "SpecoRayPPOTrainer",
        {"_speco_capture_dspark_history_head", "_speco_can_publish_dspark_history_head"},
        ray=SimpleNamespace(
            exceptions=ray.exceptions,
            get_runtime_context=lambda: SimpleNamespace(get_node_id=lambda: "driver"),
            nodes=lambda: [
                {"NodeID": node, "Alive": True, "Resources": {"object_store_memory": capacity}}
                for node, capacity in (
                    ("driver", 400),
                    ("worker", 250 if capacity_error == "budget" else 400),
                )
            ],
        ),
        logger=logging.getLogger(__name__),
    )
    driver = cls()
    driver.global_steps = driver._speco_last_collected_step = 2
    driver._speco_drafter_training_config = lambda: {"collect_hidden_states_from_rollout": False}
    driver._speco_dspark_history_enabled = lambda: True
    driver._speco_has_collected_drafter_samples_this_step = lambda: True
    driver._ray_get_if_needed = lambda value: value

    buffer = DataBuffer()
    buffer.update_rl_step(1)
    older_sample = {"target_version": 1}
    if capacity_error != "wrapped":
        older_sample["_drafter_reserved_by"] = "active-plan"
    buffer.add_batch(older_sample)
    buffer.update_rl_step(2)
    buffer.add_batch({"target_version": 2, "_speco_global_sample_id": "new"})
    calls = []

    def discard(version):
        calls.append(("discard", version))
        return [buffer.discard_target_version(version)]

    driver._require_speco_worker_group = lambda: SimpleNamespace(
        # Two ranks on one node share the same 100-byte version.
        get_dspark_history_head_usage=lambda: [
            {"node_id": "worker", "versions": [(1, 100, True)]},
            {"node_id": "worker", "versions": [(1, 100, True)]},
        ],
        discard_dspark_history_version=discard,
    )

    def start(*, history_capture, capture_metrics):
        assert history_capture
        if not driver._speco_can_publish_dspark_history_head(50, shared_snapshot=True):
            return {"drafter/history_head_capacity_skipped": 1}, None
        if capacity_error == "wrapped":
            # Simulate one worker retiring its old samples before the new ACK fails.
            assert buffer.discard_target_version(1) == 1
            capture_metrics["drafter/history_head_rotated_versions"] = 1
            capture_metrics["drafter/history_head_rotated_rank_samples"] = 1
            capture_metrics["drafter/history_head_rotation_partial"] = 1
        calls.append("put")
        if capacity_error == "put":
            raise ray.exceptions.ObjectStoreFullError("store filled after admission")
        if capacity_error == "spill":
            raise ray.exceptions.OutOfDiskError("object spill disk filled")
        return {}, {"refs": ["snapshot"]}

    def finish(pending):
        calls.append("ack")
        if capacity_error == "ack":
            raise ray.exceptions.ObjectStoreFullError("worker store filled after admission")
        if capacity_error in {"wrapped", "other"}:
            cause = (
                ray.exceptions.ObjectStoreFullError("storage full")
                if capacity_error == "wrapped"
                else ValueError("bad head")
            )
            raise ray.exceptions.RayTaskError("worker", "worker traceback", cause)
        return {"drafter/target_lm_head_synced": 1}

    driver._speco_start_target_lm_head_weight_sync = start
    driver._speco_finish_target_lm_head_weight_sync = finish

    if capacity_error == "other":
        with pytest.raises(ray.exceptions.RayTaskError):
            driver._speco_capture_dspark_history_head()
        assert len(buffer.get_all_data()) == 2
        return

    metrics = driver._speco_capture_dspark_history_head()
    if capacity_error != "wrapped":
        assert buffer.get_all_data()[0]["_drafter_reserved_by"] == "active-plan"
    if capacity_error is None:
        assert metrics == {"drafter/target_lm_head_synced": 1}
        assert calls == ["put", "ack"]
        assert len(buffer.get_all_data()) == 2
    else:
        assert metrics["drafter/history_head_capacity_skipped"] == 1
        assert metrics["drafter/target_lm_head_synced"] == 0
        if capacity_error == "wrapped":
            assert metrics["drafter/history_head_rotated_versions"] == 1
            assert metrics["drafter/history_head_rotation_partial"] == 1
            assert metrics["drafter/history_head_rotated_rank_samples"] == 1
            assert "rotated rank samples=1" in caplog.text
        assert calls[-1] == ("discard", 2)
        expected_versions = [] if capacity_error == "wrapped" else [1]
        assert [sample["target_version"] for sample in buffer.get_all_data()] == expected_versions
        assert buffer.add_batch({"target_version": 2, "_speco_global_sample_id": "new"})
    if capacity_error == "budget":
        assert calls == [("discard", 2)]

@pytest.mark.parametrize(
    "stored_shared, incoming_shared, can_admit",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_dspark_history_budget_counts_rank_local_copies(
    stored_shared, incoming_shared, can_admit,
):
    driver = _methods(
        "verl_speco/trainer/speco_ray_trainer.py", "SpecoRayPPOTrainer",
        {"_speco_can_publish_dspark_history_head"},
        ray=SimpleNamespace(
            get_runtime_context=lambda: SimpleNamespace(get_node_id=lambda: "owner"),
            nodes=lambda: [
                {"NodeID": node, "Alive": True, "Resources": {"object_store_memory": 320}}
                for node in ("owner", "workers")
            ],
        ),
    )()
    driver._ray_get_if_needed = lambda value: value
    driver._require_speco_worker_group = lambda: SimpleNamespace(
        get_dspark_history_head_usage=lambda: [
            {"node_id": "workers", "versions": [(1, 80, stored_shared)]},
            {"node_id": "workers", "versions": [(1, 80, stored_shared)]},
        ],
    )
    assert driver._speco_can_publish_dspark_history_head(
        60, shared_snapshot=incoming_shared,
    ) is can_admit

@pytest.mark.parametrize(
    "hold", [None, "active_plan", "prepared_plan", "applied", "parked", "stale_parked", "reservation"]
)
@pytest.mark.parametrize(
    "stored_shared,incoming_shared", [(True, True), (False, False), (True, False)]
)
@pytest.mark.parametrize("ascend_rollout_windows", [False, True])
def test_dspark_history_rotation_keeps_protected_head(
    hold, caplog, stored_shared, incoming_shared, ascend_rollout_windows,
):
    from contextlib import nullcontext
    from verl_speco.trainer.data_buffer import DataBuffer

    ray_api = SimpleNamespace(
        get_runtime_context=lambda: SimpleNamespace(get_node_id=lambda: "node"),
        nodes=lambda: [
            {"NodeID": "node", "Alive": True, "Resources": {"object_store_memory": 200}}
        ],
    )
    driver = _methods(
        "verl_speco/trainer/speco_ray_trainer.py",
        "SpecoRayPPOTrainer", {"_speco_can_publish_dspark_history_head"}, ray=ray_api,
    )()
    worker_cls = _methods(
        "verl_speco/workers/speco_worker.py", "SpecoWorker",
        {
            "_dspark_protected_head_versions", "retire_dspark_history_versions",
            "_discard_history_samples",
            "discard_dspark_history_version", "get_dspark_history_head_usage",
        }, ray=ray_api,
    )
    trainer_cls = _methods(
        "verl_speco/trainer/base_trainer.py", "DrafterBaseTrainer",
        {"_prune_dspark_history_heads"},
    )
    worker = worker_cls()
    trainer = worker.trainer = trainer_cls()
    worker.in_drafter_train_group = True
    worker._reclaim_control_lock = nullcontext
    worker._active_drafter_training_plan_id = "active-plan" if hold == "active_plan" else None
    worker._prepared_training_plan_id = "prepared-plan" if hold == "prepared_plan" else None
    trainer.data_buffer = DataBuffer()
    trainer.dspark_history_window = 4
    trainer._ascend_rollout_windows = ascend_rollout_windows
    trainer.current_rl_step = 2
    trainer._target_lm_head_weight_step = 1
    trainer._applied_target_lm_head_weight_step = 1 if hold == "applied" else None
    trainer._mark_buffer_changed = lambda: None
    weight = SimpleNamespace(nbytes=100)
    trainer._pending_target_lm_head_weight = weight
    trainer._target_lm_head_snapshots = {1: {
        "weight": weight, "row_indices": None, "shared": stored_shared,
    }}
    trainer._parked_target_lm_head_source = (
        weight if hold in {"parked", "stale_parked"} else None
    )
    trainer._parked_target_lm_head_version = 1
    trainer._parked_target_lm_head_shared = stored_shared
    trainer.data_buffer.update_rl_step(1)
    old = {"target_version": 1}
    if hold == "reservation":
        old["_drafter_reserved_by"] = "active-plan"
    if hold == "stale_parked":
        trainer._target_lm_head_snapshots.clear()
    else:
        trainer.data_buffer.add_batch(old)
    trainer.data_buffer.update_rl_step(2)
    trainer.data_buffer.add_batch({"target_version": 2})
    if hold is None and stored_shared and not incoming_shared:
        assert worker.retire_dspark_history_versions(
            (1,), check_only=True, rank_local_only=True
        ) is False
        assert worker.retire_dspark_history_versions((1,), rank_local_only=True) is False
    driver.global_steps = 2
    driver._ray_get_if_needed = lambda value: value
    driver._require_speco_worker_group = lambda: SimpleNamespace(
        get_dspark_history_head_usage=lambda: [worker.get_dspark_history_head_usage()],
        retire_dspark_history_versions=lambda versions, **kwargs: [
            worker.retire_dspark_history_versions(versions, **kwargs)
        ],
    )
    assert driver._speco_can_publish_dspark_history_head(
        101, shared_snapshot=incoming_shared, rotate=True,
    ) is False
    assert (1 in trainer._target_lm_head_snapshots) == (hold != "stale_parked")

    metrics = {}
    admitted = driver._speco_can_publish_dspark_history_head(
        100, shared_snapshot=incoming_shared, rotate=True, metrics=metrics,
    )
    assert admitted is (hold is None and stored_shared == incoming_shared)
    retained = not admitted and hold != "stale_parked"
    assert (1 in trainer._target_lm_head_snapshots) is retained
    assert [row["target_version"] for row in trainer.data_buffer.get_all_data()] == (
        [1, 2] if retained else [2]
    )
    if admitted:
        assert metrics["drafter/history_head_rotated_versions"] == 1
        assert metrics["drafter/history_head_rotated_rank_samples"] == 1
        assert trainer._pending_target_lm_head_weight is None
    if hold in {"parked", "stale_parked"}:
        assert trainer._parked_target_lm_head_source is weight
        assert "parked restore sources (node, version, bytes)=[('node', 1, 100)]" in caplog.text
        assert metrics["drafter/history_head_stale_parked_node_versions"] == int(
            hold == "stale_parked"
        )


@pytest.mark.parametrize("outcome", ["preflight_rejected", "partial_fits", "partial_full", "rpc_error"])
def test_dspark_rotation_preflights_and_rechecks_partial_retirement(outcome):
    import ray

    ray_api = SimpleNamespace(
        exceptions=ray.exceptions,
        get_runtime_context=lambda: SimpleNamespace(get_node_id=lambda: "node"),
        nodes=lambda: [
            {"NodeID": "node", "Alive": True, "Resources": {"object_store_memory": 200}}
        ],
    )
    driver = _methods(
        "verl_speco/trainer/speco_ray_trainer.py", "SpecoRayPPOTrainer",
        {"_speco_can_publish_dspark_history_head"}, ray=ray_api,
    )()
    driver.global_steps = 2
    driver._ray_get_if_needed = lambda value: value
    calls = []
    versions = [[(1, 60, True)], [(1, 60, True)]]

    def read_usage():
        calls.append("usage")
        return [{"node_id": "node", "versions": local} for local in versions]

    def retire(victims, check_only=False, rank_local_only=False):
        assert victims == (1,)
        assert rank_local_only is False
        if check_only:
            calls.append("preflight")
            return [True, outcome != "preflight_rejected"]
        calls.append("retire")
        versions[0].clear()
        if outcome == "rpc_error":
            raise ray.exceptions.RayTaskError("retire", "worker traceback", ValueError("failed"))
        if outcome == "partial_fits":
            # This worker cleared its copy between RPCs but rejected the
            # explicit retirement after another local state change.
            versions[1].clear()
        return [{"retired_versions": (1,), "removed_samples": 3}, False]

    driver._require_speco_worker_group = lambda: SimpleNamespace(
        get_dspark_history_head_usage=read_usage, retire_dspark_history_versions=retire
    )
    metrics = {}
    if outcome == "rpc_error":
        with pytest.raises(ray.exceptions.RayTaskError):
            driver._speco_can_publish_dspark_history_head(
                50, shared_snapshot=True, rotate=True, metrics=metrics,
            )
        return
    assert driver._speco_can_publish_dspark_history_head(
        50, shared_snapshot=True, rotate=True, metrics=metrics,
    ) == (outcome == "partial_fits")
    if outcome == "preflight_rejected":
        assert calls == ["usage", "preflight"]
        assert metrics["drafter/history_head_rotation_preflight_rejected"] == 1
    else:
        assert calls == ["usage", "preflight", "retire", "usage"]
        assert metrics["drafter/history_head_rotation_partial"] == 1
        assert metrics["drafter/history_head_rotated_rank_samples"] == 3
        assert metrics.get("drafter/history_head_rotation_readmission_failed", 0) == (
            outcome == "partial_full"
        )


@pytest.mark.parametrize("transport", ["ref", "wire", "bf16", "rank_local"])
def test_dspark_history_transport_checks_budget_before_dispatch(monkeypatch, transport):
    import torch
    from verl_speco.integration import rollout_publish
    from verl_speco.integration.tensor_wire import encode_cpu_tensors

    driver = _methods(
        "verl_speco/trainer/speco_ray_trainer.py", "SpecoRayPPOTrainer",
        {"_speco_prepare_dspark_history_head"}, torch=torch,
    )()
    driver.global_steps = 2
    calls = []

    def check(size, *, shared_snapshot, rotate, metrics):
        calls.append((size, shared_snapshot, rotate))
        return shared_snapshot

    def pack(payload, version):
        assert "head_wire" not in payload
        assert payload["weight"].dtype == torch.bfloat16
        return {"target_head_ref": "packed", "target_version": version}

    driver._speco_can_publish_dspark_history_head = check
    monkeypatch.setattr(rollout_publish, "pack_target_head_reference", pack)
    weight = torch.zeros((2, 2), dtype=torch.bfloat16)
    if transport == "ref":
        payload = {"target_head_ref": "original", "target_version": 2, "head_payload_bytes": 8}
    elif transport == "wire":
        payload = {"head_wire": encode_cpu_tensors({"weight": weight})}
    elif transport == "bf16":
        payload = {"weight": weight}
    else:
        payload = {"weight": weight.float()}

    metrics = {}
    prepared = driver._speco_prepare_dspark_history_head(payload, metrics)
    if transport == "rank_local":
        assert prepared is None
        assert calls == [(16, False, True)]
        assert metrics["drafter/history_head_rank_local_capacity_skipped"] == 1
        assert metrics["drafter/history_head_driver_tensor_bytes"] == 16
    else:
        assert prepared["target_head_ref"] == ("original" if transport == "ref" else "packed")
        assert prepared["require_target_head_ack"] is True
        assert calls == [(8, True, True)]
        assert metrics["drafter/history_head_rank_local_transport"] == 0


def test_dspark_history_grad_tracked_head_falls_back_to_rank_local():
    import torch

    driver = _methods(
        "verl_speco/trainer/speco_ray_trainer.py", "SpecoRayPPOTrainer",
        {"_speco_prepare_dspark_history_head"}, torch=torch,
    )()
    driver.global_steps = 2
    calls = []
    driver._speco_can_publish_dspark_history_head = (
        lambda size, *, shared_snapshot, rotate, metrics: (
            calls.append((size, shared_snapshot)) or True
        )
    )
    weight = torch.zeros((2, 2), dtype=torch.bfloat16, requires_grad=True)

    metrics = {}
    prepared = driver._speco_prepare_dspark_history_head({"weight": weight}, metrics)

    assert prepared["weight"] is weight
    assert prepared["require_target_head_ack"] is True
    assert metrics["drafter/history_head_rank_local_transport"] == 1
    assert calls == [(8, False)]


@pytest.mark.parametrize("metadata", [{}, {"head_payload_bytes": None}, {"head_payload_bytes": 0}])
def test_dspark_history_reference_without_payload_bytes_is_not_admitted(caplog, metadata):
    driver = _methods(
        "verl_speco/trainer/speco_ray_trainer.py", "SpecoRayPPOTrainer",
        {"_speco_prepare_dspark_history_head"},
    )()
    driver.global_steps = 2
    called = []
    driver._speco_can_publish_dspark_history_head = (
        lambda *args, **kwargs: called.append(1) or True
    )
    ref = object()

    metrics = {}
    prepared = driver._speco_prepare_dspark_history_head(
        {"target_head_ref": ref, **metadata}, metrics
    )

    assert called == []
    assert prepared is None
    assert metrics["drafter/history_head_reference_size_unavailable"] == 1
    assert "head_payload_bytes" in caplog.text


def test_dspark_history_wire_transport_counts_driver_tensor_bytes(monkeypatch):
    import torch

    from verl_speco.integration import rollout_publish
    from verl_speco.integration.tensor_wire import encode_cpu_tensors

    driver = _methods(
        "verl_speco/trainer/speco_ray_trainer.py", "SpecoRayPPOTrainer",
        {"_speco_prepare_dspark_history_head"}, torch=torch,
    )()
    driver.global_steps = 2
    driver._speco_can_publish_dspark_history_head = (
        lambda size, *, shared_snapshot, rotate, metrics: True
    )
    monkeypatch.setattr(
        rollout_publish,
        "pack_target_head_reference",
        lambda payload, version: payload,
    )
    weight = torch.zeros((2, 2), dtype=torch.bfloat16)

    metrics = {}
    prepared = driver._speco_prepare_dspark_history_head(
        {"head_wire": encode_cpu_tensors({"weight": weight})}, metrics
    )

    assert prepared is not None
    assert "head_wire" not in prepared
    assert metrics["drafter/history_head_driver_tensor_bytes"] == weight.nbytes
