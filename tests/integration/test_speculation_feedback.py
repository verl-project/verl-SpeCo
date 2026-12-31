# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from types import SimpleNamespace as NS
import sys

import pytest

from verl_speco.speculation.config import WorkloadConfig
from verl_speco.speculation.controller import SpeculationController
from verl_speco.speculation.types import DrafterProfile
from verl_speco.integration.speculation_feedback import collect_feedback

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402


@pytest.mark.parametrize(
    "override,mode",
    [
        ({}, "dynamic"),
        ({"version": "0.30.0rc2"}, "fixed"),
        ({"engine": "sglang"}, "fixed"),
        ({"method": "eagle3"}, "fixed"),
        ({"algorithm": "EAGLE3"}, "fixed"),
        ({"config_fields": frozenset({"method"})}, "fixed"),
        ({"ascend": True}, "fixed"),
        (
            {
                "ascend": True,
                "config_fields": frozenset({"num_speculative_tokens_per_batch_size"}),
            },
            "dynamic",
        ),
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
    if mode == "dynamic":
        assert controller.startup(*args).schedule == ((1, 256, 7),)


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
                        "workload_aware": {"enabled": True, "detailed_metrics": True},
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


def test_large_rollout_aggregates_before_delivery():
    stats = worker()
    stats.robust_cost = True
    item = batch()
    tokens = torch.tensor([4, 1, 0])
    for _ in range(800):
        key = stats.record(item, tokens, caps={"a": 4, "b": 4}, timed=True)
        stats.timings.append(
            (key, NS(elapsed_time=lambda end: 2.5), NS(synchronize=lambda: None))
        )
        stats.flush()
    assert len(stats.pending) == 1
    assert not stats.history
    first = stats.snapshots()
    assert len(first) == 1
    assert stats.snapshots() == first
    c = SpeculationController(WorkloadConfig(enabled=True, detailed_metrics=True))
    metrics = c.observe(first)
    assert metrics["spec_decode/missed_windows"] == 0
    assert metrics["spec_decode/steps"] == 800
    assert metrics["spec_decode/verified_tokens"] == 3200
    assert metrics["spec_decode/verify_k_histogram/0"] == 800
    assert metrics["spec_decode/timed_ms"] == 2000
    assert metrics["spec_decode/cost_worker_ms"] >= 0
    bins = first[0]["rows"][0]["cost_bins"]
    assert len(bins) == 1 and next(iter(bins.values()))[0] == 800
    assert metrics["spec_decode/timed_output_tokens"] == 4000
    assert not c.observe(stats.snapshots())
    stats.record(item, tokens, versions=(0, 1, 0))
    stats.record(item, tokens, versions=(0, 2, 0))
    later = stats.snapshots(c.state.cursors)
    assert [w["versions"][1] for w in later] == [1, 2]
    assert c.observe(later)["spec_decode/steps"] == 2
    assert not stats.snapshots(c.state.cursors)
    assert not stats.history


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


@pytest.mark.parametrize("ascend", [False, True])
def test_timing_and_prior_proposal_limit(monkeypatch, ascend):
    from verl_speco.integration.vllm_verification_metrics import (
        install_verification_metrics,
    )

    class Runner:
        device = "npu" if ascend else "cuda"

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
    if ascend:
        monkeypatch.setitem(
            sys.modules, "vllm_ascend.worker.v2.model_runner", NS(NPUModelRunner=Runner)
        )
    install_verification_metrics(2, 1, ascend=ascend)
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



def test_av_device_positions_match_timed_round():
    stats=worker()
    item=batch()
    item.req_ids=["a","b"]
    item.num_draft_tokens_per_req=np.array([4,4])
    item.num_scheduled_tokens=np.array([5,5])
    key=stats.record(item,torch.tensor([4,1]),caps={"a":4,"b":4},timed=True)
    stats.timings.append((key,NS(elapsed_time=lambda end:2.5),NS(synchronize=lambda:None)))
    assert stats.snapshots()[0]["rows"][0]["shape_times"]=={"6":[2.5,1]}


def test_av_sampled_position_survives_buffer_reuse():
    stats = worker()
    item = batch()
    item.req_ids = ["a", "b"]
    item.num_draft_tokens_per_req = np.array([4, 4])
    item.num_scheduled_tokens = np.array([5, 5])
    key = stats.record(item, torch.tensor([4, 1]), caps={"a": 4, "b": 4}, timed=True)
    item.query_start_loc[2] = 9
    stats.timings.append((key, NS(elapsed_time=lambda end: 2.5), NS(synchronize=lambda: None)))
    assert stats.snapshots()[0]["rows"][0]["shape_times"] == {"6": [2.5, 1]}
