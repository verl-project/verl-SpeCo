# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
from __future__ import annotations

from dataclasses import replace

from verl_speco.trainer.scheduler import (
    DrafterExecutionStrategy,
    DrafterRuntimeState,
    TrainingPlan,
)
from verl_speco.trainer.scheduler.execution_strategy import ExecutionOutcome
from verl_speco.trainer.scheduler.training_outcome import (
    TrainingOutcome,
    _forward_block_metrics,
    _forward_residency_metrics,
)


def _plan() -> TrainingPlan:
    return TrainingPlan(
        launch=True,
        reason="training_ready",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.SYNC,
        source_global_step=4,
        max_batches=2,
        publish_after_success=False,
        plan_id="plan-4",
    )


def test_from_execution_forwards_eagle3_lk_metrics() -> None:
    plan = _plan()
    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(
            raw_results=[
                _result(**{"eagle3/lk/acceptance": 0.7, "eagle3/lk_loss": 0.4})
            ],
            elapsed_sec=1.0,
        ),
        runtime_state=_running_state(plan),
        plan=plan,
    )
    assert outcome.metrics["eagle3/lk/acceptance"] == 0.7
    assert outcome.metrics["eagle3/lk_loss"] == 0.4


def _running_state(plan: TrainingPlan) -> DrafterRuntimeState:
    state = DrafterRuntimeState()
    state.submit(plan, started_at=0.0)
    state.mark_running()
    return state


def _result(**extra: object) -> dict[str, object]:
    result: dict[str, object] = {
        "triggered": True,
        "trained": True,
        "attempted_steps": 1,
        "successful_steps": 1,
        "elapsed_sec": 1.0,
        "reason": "trained",
    }
    result.update(extra)
    return result


def test_from_execution_averages_finite_dspine_losses() -> None:
    plan = _plan()
    raw = [
        _result(
            **{
                "dspine/loss": 6.0,
                "dspine/base_loss": 3.0,
                "dspine/alignment_loss": 1.0,
                "dspine/refinement_loss": 2.0,
                "dspine/base_contribution": 24.0,
                "dspine/top1_acc": float("inf"),
                "dspine/ce_loss": float("nan"),
                "dspine/loss_per_position/1": 0.5,
            }
        ),
        _result(
            **{
                "dspine/loss": 8.0,
                "dspine/base_loss": 5.0,
                "dspine/alignment_loss": float("nan"),
                "dspine/refinement_loss": 2.0,
            }
        ),
    ]
    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(raw_results=raw, elapsed_sec=1.0),
        runtime_state=_running_state(plan),
        plan=plan,
    )
    assert {k: v for k, v in outcome.metrics.items() if k.startswith("dspine/")} == {
        "dspine/loss": 7.0,
        "dspine/base_loss": 4.0,
        "dspine/alignment_loss": 1.0,
        "dspine/refinement_loss": 2.0,
        "dspine/loss_per_position/1": 0.5,
    }


def test_from_execution_forwards_confidence_metrics() -> None:
    """Co-train confidence scalars must survive the outcome whitelist."""
    plan = _plan()
    raw = [
        _result(
            **{
                "dspark/confidence_loss": 0.5,
                "dspark/confidence_accept_rate": 0.66,
                "dspark/confidence_pred_mean": 0.67,
                "dspark/confidence_calibration_bias": -0.03,
                "dspark/confidence_weighted_token_count": 128.0,
                "dspark/ce_loss": 1.5,
                "dspark/l1_loss": 0.6,
                "dspark/accuracy": 0.7,
                "dspark/valid_token_count": 999.0,  # not whitelisted
                "unrelated/metric": 3.0,  # not whitelisted
            }
        )
    ]

    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(raw_results=raw, elapsed_sec=1.0),
        runtime_state=_running_state(plan),
        plan=plan,
    )

    assert outcome.metrics["dspark/confidence_loss"] == 0.5
    assert outcome.metrics["dspark/confidence_accept_rate"] == 0.66
    assert outcome.metrics["dspark/confidence_pred_mean"] == 0.67
    assert outcome.metrics["dspark/confidence_calibration_bias"] == -0.03
    assert outcome.metrics["dspark/confidence_weighted_token_count"] == 128.0
    assert outcome.metrics["dspark/ce_loss"] == 1.5
    assert outcome.metrics["dspark/l1_loss"] == 0.6
    assert outcome.metrics["dspark/accuracy"] == 0.7
    assert "dspark/valid_token_count" not in outcome.metrics
    assert "unrelated/metric" not in outcome.metrics


def test_residency_stages_reach_driver_as_max_without_changing_rpc_time():
    plan = _plan()
    raw = [
        _result(
            **{
                "timing_s/drafter_cleanup_offload_model": 2.0,
                "timing_s/drafter_activation_load_optimizer": 1.0,
            }
        ),
        _result(
            **{
                "timing_s/drafter_cleanup_offload_model": 3.0,
                "timing_s/drafter_activation_load_optimizer": 0.5,
            }
        ),
    ]
    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(raw_results=raw, elapsed_sec=8.0),
        runtime_state=_running_state(plan),
        plan=plan,
    )
    assert outcome.metrics["timing_s/drafter_cleanup_offload_model"] == 3.0
    assert outcome.metrics["timing_s/drafter_activation_load_optimizer"] == 1.0
    assert outcome.metrics["timing_s/drafter_train_rpc"] == 8.0
    assert (
        _forward_residency_metrics(
            [
                {
                    "timing_s/drafter_cleanup_negative": -1,
                    "timing_s/drafter_cleanup_nan": float("nan"),
                    "timing_s/drafter_cleanup_invalid": "invalid",
                    "unrelated": 10,
                }
            ]
        )
        == {}
    )


def test_from_execution_keeps_summary_metrics() -> None:
    """Forwarding block scalars must not clobber the drafter/* summary keys."""
    plan = _plan()
    raw = [_result(**{"dspark/ce_loss": 1.0})]

    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(raw_results=raw, elapsed_sec=1.0),
        runtime_state=_running_state(plan),
        plan=plan,
    )

    assert outcome.metrics["drafter/trained"] == 1
    assert outcome.metrics["drafter/train_successful_steps_max"] == 1
    assert outcome.metrics["dspark/ce_loss"] == 1.0


def test_forward_block_metrics_averages_across_workers() -> None:
    metrics = _forward_block_metrics(
        [
            {"dspark/confidence_loss": 0.4, "dspark/confdience_typo": 1.0},
            {"dspark/confidence_loss": 0.6},
        ]
    )
    assert metrics == {"dspark/confidence_loss": 0.5}
    assert "dspark/confdience_typo" not in metrics


def test_forward_block_metrics_skips_non_numeric_and_unprefixed() -> None:
    metrics = _forward_block_metrics(
        [
            {
                "dspark/ce_loss": "not-a-number",
                "ce_loss": 1.0,  # no block prefix -> ignored
                "dspark/l1_loss": 0.2,
            },
            None,
        ]
    )
    assert metrics == {"dspark/l1_loss": 0.2}


def test_gpu_transfer_metrics_use_rank_max_and_reject_invalid_values() -> None:
    metrics = _forward_residency_metrics(
        [
            {
                "timing_s/drafter_gpu_model_offload_copy_wait": 0.5,
                "drafter/gpu_model_offload_reused_bytes": 1024,
                "drafter/gpu_head_restore_cache_hit": 1,
            },
            {
                "timing_s/drafter_gpu_model_offload_copy_wait": 0.7,
                "drafter/gpu_model_offload_reused_bytes": 2048,
                "drafter/gpu_head_restore_cache_hit": 0,
                "drafter/gpu_invalid": float("nan"),
            },
        ]
    )
    assert metrics == {
        "timing_s/drafter_gpu_model_offload_copy_wait": 0.7,
        "drafter/gpu_model_offload_reused_bytes": 2048,
        "drafter/gpu_head_restore_cache_hit": 1,
    }


def test_preflight_failure_keeps_reason_and_logs_worker_control_step(caplog):
    plan = replace(_plan(), worker_snapshots={"2": {}})
    state = DrafterRuntimeState()
    state.submit(plan, started_at=0)
    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(
            raw_results=[
                {
                    "worker_id": "2",
                    "participating": True,
                    "ready": False,
                    "reason": "stale_training_plan",
                    "source_global_step": 11,
                    "worker_global_step": 8,
                }
            ],
            elapsed_sec=0.1,
            launched=False,
            reason="worker_preflight_failed",
        ),
        runtime_state=state,
        plan=plan,
    )
    assert outcome.reason == "worker_preflight_failed"
    assert not outcome.trained and outcome.successful_steps == 0
    assert "stale_training_plan" in caplog.text
    assert "worker_global_step" in caplog.text


def test_history_partial_success_preserves_terminal_failure_metric() -> None:
    plan = _plan()
    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(
            raw_results=[
                _result(
                    attempted_steps=2,
                    dspark_history_replica_leader=True,
                    stop_reason="dspark_history_teacher_version_error",
                    **{"drafter/dspark_history_samples_without_head": 4},
                )
            ],
            elapsed_sec=1.0,
        ),
        runtime_state=_running_state(plan),
        plan=plan,
    )
    assert outcome.metrics["drafter/dspark_history_teacher_version_error"] == 1
    assert outcome.metrics["drafter/dspark_history_samples_without_head_rank_max"] == 4


def test_from_execution_forwards_draft_opd_metrics_for_both_backends() -> None:
    plan = _plan()
    expected = {
        f"{backend}/opd/{name}": float(index + 1)
        for backend in ("dflash", "dspark")
        for index, name in enumerate(
            ("loss", "trace_blocks", "random_blocks", "visible_tokens", "batch_count")
        )
    }
    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(raw_results=[_result(**expected)], elapsed_sec=1.0),
        runtime_state=_running_state(plan),
        plan=plan,
    )
    for key, value in expected.items():
        assert outcome.metrics[key] == value
    assert "dspark/opd/not_a_metric" not in _forward_block_metrics(
        [{"dspark/opd/not_a_metric": 1, "dspark/other/trace_blocks": 2}]
    )


def test_replay_filter_counters_survive_training_outcome():
    assert _forward_block_metrics([
        {"opd/replay_skipped_legacy": 3, "opd/replay_eligible": 7},
        {"opd/replay_skipped_legacy": 1, "opd/replay_eligible": 5},
    ]) == {"opd/replay_skipped_legacy": 2, "opd/replay_eligible": 6}


def test_replay_counts_are_explicit_per_worker_means():
    metrics = _forward_block_metrics([
        {"opd/replay_candidates": 4, "opd/replay_eligible": 2, "opd/replay_skipped_legacy": 2},
        {"opd/replay_candidates": 8, "opd/replay_eligible": 6, "opd/replay_skipped_legacy": 2},
    ])
    assert metrics == {"opd/replay_candidates": 6.0, "opd/replay_eligible": 4.0, "opd/replay_skipped_legacy": 2.0}
