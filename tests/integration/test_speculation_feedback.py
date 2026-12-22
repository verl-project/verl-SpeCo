# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from types import SimpleNamespace as NS
import sys

import numpy as np
import pytest

from verl_speco.speculation.config import WorkloadConfig
from verl_speco.speculation.controller import SpeculationController
from verl_speco.speculation.types import DrafterProfile
from verl_speco.integration.speculation_feedback import collect_feedback

torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    "override,mode",
    [
        ({}, "heuristic"),
        ({"version": "0.30.0rc2"}, "fixed"),
        ({"engine": "sglang"}, "fixed"),
        ({"method": "eagle3"}, "fixed"),
        ({"algorithm": "EAGLE3"}, "fixed"),
        ({"config_fields": frozenset({"method"})}, "fixed"),
        ({"ascend": True}, "fixed"),
        ({"specopd": True}, "fixed"),
        ({"synchronous": False}, "fixed"),
        ({"single_tp_engine": False}, "fixed"),
    ],
)
def test_contracts(override, mode):
    profile = dict(
        algorithm="DSPARK",
        method="dspark",
        engine="vllm",
        version="0.35.0",
        runner_v2=True,
        ascend=False,
        synchronous=True,
        single_tp_engine=True,
    )
    profile.update(override)
    controller = SpeculationController(WorkloadConfig(enabled=True))
    args = (DrafterProfile(**profile), 160, 256, 7)
    assert controller.startup(*args).mode == mode
    assert controller.startup(*args, explicit=True).mode == "manual"
    if mode == "heuristic":
        assert controller.startup(*args).schedule == (
            (1, 16, 7),
            (17, 64, 6),
            (65, 256, 4),
        )


def batch():
    return NS(
        req_ids=["a", "b", "prefill"],
        num_draft_tokens_per_req=np.array([4, 4, 0]),
        num_scheduled_tokens=np.array([5, 5, 10]),
        num_draft_tokens=4,
        query_start_loc=torch.tensor([0, 5, 6, 16, 16], dtype=torch.int32),
    )


def worker():
    from verl_speco.integration.vllm_verification_metrics import VerificationMetrics

    return VerificationMetrics()


def test_worker_to_trainer(monkeypatch):
    from verl_speco.trainer.scheduler import DrafterScheduler
    first, second = worker(), worker()
    for item in (first, second):
        item.record(
            batch(),
            torch.tensor([4, 1, 0, 999]),
            caps={"a": 4, "b": 4},
            versions=(3, 4, 0),
        )
    first.record(
        batch(), torch.tensor([3, 1, 1]), caps={"a": 4, "b": 4}, versions=(4, 5, 0)
    )
    snapshots = [first.snapshots(), second.snapshots()]
    server = NS(speco_verification_snapshots=NS(remote=lambda cursors: snapshots))
    trainer = NS(
        config={
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "drafter": {
                        "enable": True,
                        "speculative_algorithm": "DSPARK",
                        "workload_aware": {"enabled": True},
                    },
                }
            }
        },
        llm_server_manager=NS(server_handles=[server]),
        _drafter_scheduler=DrafterScheduler(),
    )
    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda refs, timeout: refs))
    stats = collect_feedback(trainer, 1)
    assert stats["spec_decode/verify_k_histogram/0"] == 3
    assert stats["spec_decode/accepted_k_histogram/3"] == 2
    assert stats["spec_decode/verify_k_p95"] == 4
    assert stats["spec_decode/accepted_k_p90"] == 3
    assert stats["spec_decode/bs_le_4/cap_hit_rate"] == 0.5
    assert stats["spec_decode/effective_output_tokens"] == 15
    assert stats["spec_decode/drafter_version_count"] == 2
    assert trainer._drafter_scheduler.latest_speculation_feedback == (1, stats)
    assert first.snapshots(trainer._speco_speculation_controller.state.cursors) == []
    assert len(trainer._speco_speculation_controller.state.latest) == 3
    assert collect_feedback(trainer, 1) == {}
    assert collect_feedback(trainer, 2) == {}


def test_zero_budget_and_unavailable_layout():
    stats = worker()
    item = batch()
    item.num_draft_tokens = 0
    item.query_start_loc = torch.tensor([0, 1, 2, 12])
    stats.record(item, torch.tensor([1, 1, 0]))
    controller = SpeculationController(WorkloadConfig(enabled=True))
    output = controller.observe(stats.snapshots())
    assert output["spec_decode/verify_k_p95"] == 0
    assert "spec_decode/verification_efficiency" not in output
    assert "spec_decode/cap_hit_rate" not in output
    del item.query_start_loc
    stats.record(item, torch.tensor([1, 1, 0]))
    output = controller.observe(stats.snapshots())
    assert "spec_decode/verify_k_p95" not in output
    assert "spec_decode/round_time_ms" not in output


def test_timing_and_prior_proposal_limit(monkeypatch):
    from verl_speco.integration.vllm_verification_metrics import (
        install_verification_metrics,
    )

    class Runner:
        device = "cuda"

        def execute_model(self, k):
            self.execute_model_state = NS(
                input_batch=batch(), num_spec_tokens_to_schedule=k
            )

        def sample_tokens(self):
            return self.sample(None, self.execute_model_state.input_batch)

        def sample(self, hidden, input_batch):
            return None, torch.tensor([4, 1, 0]), torch.tensor([1, 0, 0])

    event = NS(
        record=lambda: None, synchronize=lambda: None, elapsed_time=lambda other: 3.25
    )
    monkeypatch.setattr(
        torch, "get_device_module", lambda _: NS(Event=lambda **kw: event)
    )
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 0)
    )
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.model_runner", NS(GPUModelRunner=Runner)
    )
    install_verification_metrics(2, 1)
    runner = Runner()
    for k in [4, 1]:
        runner.execute_model(k)
        runner.sample_tokens()
    controller = SpeculationController(WorkloadConfig(enabled=True))
    result = controller.observe(runner._speco_verification_metrics.snapshots())
    assert result["spec_decode/round_time_ms"] == 3.25
    assert result["spec_decode/timed_output_tokens"] == 10
    assert result["spec_decode/cap_samples"] == 2
    assert result["spec_decode/cap_hit_rate"] == 0.5
    assert result["spec_decode/ms_per_output_token"] == 0.65
