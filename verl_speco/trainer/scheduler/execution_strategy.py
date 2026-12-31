# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Execution strategies for drafter training plans."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from verl_speco.trainer.scheduler.drafter_runtime_state import (
    DrafterRuntimeState,
    DrafterRuntimeStatus,
)
from verl_speco.trainer.scheduler.schedule_types import TrainingPlan
from verl_speco.trainer.scheduler.worker_executor import DrafterWorkerExecutor


@dataclass(frozen=True)
class ExecutionOutcome:
    raw_results: list[Any]
    elapsed_sec: float
    launched: bool = True
    reason: str = "completed"


class DrafterTrainingExecutionStrategy(Protocol):
    def execute(
        self,
        plan: TrainingPlan,
        *,
        executor: DrafterWorkerExecutor,
        runtime_state: DrafterRuntimeState,
    ) -> ExecutionOutcome: ...


class SyncExecutionStrategy:
    """Submit a training plan and synchronously wait for all worker results."""

    def execute(
        self,
        plan: TrainingPlan,
        *,
        executor: DrafterWorkerExecutor,
        runtime_state: DrafterRuntimeState,
    ) -> ExecutionOutcome:
        if not plan.launch:
            raise ValueError("Cannot execute an inactive drafter training plan")
        if runtime_state.status in {
            DrafterRuntimeStatus.COMPLETED,
            DrafterRuntimeStatus.FAILED,
        }:
            runtime_state.reset()

        started_at = time.perf_counter()
        runtime_state.submit(plan, started_at=started_at)
        try:
            try:
                readiness = executor.preflight_training(plan)
            except Exception:
                executor.abort_training_preflight(plan)
                raise
            preflight_ok, preflight_reason = _evaluate_preflight_readiness(
                plan, readiness
            )
            if not preflight_ok:
                executor.abort_training_preflight(plan)
                return ExecutionOutcome(
                    raw_results=readiness,
                    elapsed_sec=time.perf_counter() - started_at,
                    launched=False,
                    reason=preflight_reason,
                )
            runtime_state.mark_running()
            submission = executor.submit_training(plan)
            results = executor.resolve_training(submission)
        except Exception as error:
            runtime_state.mark_failed(error)
            raise
        elapsed_sec = time.perf_counter() - started_at
        return ExecutionOutcome(raw_results=results, elapsed_sec=elapsed_sec)


def _has_asymmetric_pending_target_embedding(
    participants: list[dict[str, Any]],
) -> bool:
    if not participants:
        return False
    if not any(
        bool(result.get("requires_coordinated_embedding_apply", False))
        for result in participants
    ):
        return False
    pending_flags = {
        bool(result.get("has_pending_target_embedding", False))
        for result in participants
    }
    return len(pending_flags) > 1


def _evaluate_preflight_readiness(
    plan: TrainingPlan, readiness: list[Any]
) -> tuple[bool, str]:
    participants = [
        result
        for result in readiness
        if isinstance(result, dict) and result.get("participating", False)
    ]
    expected_worker_ids = set((plan.worker_snapshots or {}).keys())
    ready_worker_ids = {
        str(result.get("worker_id", result.get("rank", "")))
        for result in participants
        if bool(result.get("ready", False))
    }
    workers_ready = bool(expected_worker_ids) and (
        ready_worker_ids == expected_worker_ids
        and len(participants) == len(expected_worker_ids)
        and all(bool(result.get("ready", False)) for result in participants)
        and all(
            result.get("data_version") == plan.data_version for result in participants
        )
        and all(
            plan.required_target_version is None
            or result.get("target_version") == plan.required_target_version
            for result in participants
        )
    )
    if not workers_ready:
        return False, "worker_preflight_failed"
    if _has_asymmetric_pending_target_embedding(participants):
        return False, "asymmetric_pending_target_embedding"
    return True, "ready"


def _preflight_ready(plan: TrainingPlan, readiness: list[Any]) -> bool:
    ready, _ = _evaluate_preflight_readiness(plan, readiness)
    return ready


class RolloutIdleWorkerExecutionStrategy:
    """Submit a ready idle-worker plan and return without blocking."""

    def execute(
        self,
        plan: TrainingPlan,
        *,
        executor: DrafterWorkerExecutor,
        runtime_state: DrafterRuntimeState,
    ) -> ExecutionOutcome:
        if not plan.launch:
            raise ValueError("Cannot execute an inactive drafter training plan")
        if runtime_state.status in {
            DrafterRuntimeStatus.COMPLETED,
            DrafterRuntimeStatus.FAILED,
        }:
            runtime_state.reset()

        started_at = time.perf_counter()
        runtime_state.submit(plan, started_at=started_at)
        try:
            try:
                readiness = executor.preflight_training(plan)
            except Exception:
                executor.abort_training_preflight(plan)
                raise
            preflight_ok, preflight_reason = _evaluate_preflight_readiness(
                plan, readiness
            )
            if not preflight_ok:
                executor.abort_training_preflight(plan)
                return ExecutionOutcome(
                    raw_results=readiness,
                    elapsed_sec=time.perf_counter() - started_at,
                    launched=False,
                    reason=preflight_reason,
                )
            submission = executor.submit_training(plan)
            runtime_state.training_ref = submission
            runtime_state.mark_running()
        except Exception as error:
            runtime_state.mark_failed(error)
            raise
        return ExecutionOutcome(
            raw_results=[],
            elapsed_sec=time.perf_counter() - started_at,
            reason="submitted_async",
        )

    def poll(
        self,
        *,
        executor: DrafterWorkerExecutor,
        runtime_state: DrafterRuntimeState,
    ) -> ExecutionOutcome | None:
        if runtime_state.status is not DrafterRuntimeStatus.RUNNING:
            return None
        ready, submission = executor.poll_training(runtime_state.training_ref)
        if not ready:
            return None
        try:
            results = executor.resolve_training(submission)
        except Exception as error:
            runtime_state.mark_failed(error)
            raise
        elapsed_sec = (
            time.perf_counter() - runtime_state.started_at
            if runtime_state.started_at is not None
            else 0.0
        )
        return ExecutionOutcome(raw_results=results, elapsed_sec=elapsed_sec)

    def wait(
        self,
        *,
        executor: DrafterWorkerExecutor,
        runtime_state: DrafterRuntimeState,
    ) -> ExecutionOutcome | None:
        """Drain an in-flight batch after reclaim before PPO reuses resources."""

        if runtime_state.status is not DrafterRuntimeStatus.RUNNING:
            return None
        try:
            results = executor.resolve_training(runtime_state.training_ref)
        except Exception as error:
            runtime_state.mark_failed(error)
            raise
        elapsed_sec = (
            time.perf_counter() - runtime_state.started_at
            if runtime_state.started_at is not None
            else 0.0
        )
        return ExecutionOutcome(raw_results=results, elapsed_sec=elapsed_sec)
