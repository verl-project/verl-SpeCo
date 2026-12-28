# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Node-local counters must not mix workers, runs or training steps."""

import sys
from types import SimpleNamespace

import pytest

from verl_speco.integration import acceptance_memory as counters
from verl_speco.integration import vllm_runtime

PREFIX = "drafter/spec_decode/"


@pytest.mark.parametrize("tp,pp,dp", [(4, 2, 1), (4, 1, 2), (3, 1, 1), (0, 1, 1)])
def test_unsupported_topology_reports_incomplete_without_reading_counters(
    tp, pp, dp, caplog
):
    rollout = SimpleNamespace(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        data_parallel_size=dp,
    )
    trainer = SimpleNamespace(
        global_steps=1,
        config=SimpleNamespace(
            trainer=SimpleNamespace(n_gpus_per_node=16),
            actor_rollout_ref=SimpleNamespace(rollout=rollout),
        ),
    )
    assert counters.step_metrics(trainer, "run") == {PREFIX + "shm_complete": 0}
    assert f"TP={tp} PP={pp} DP={dp}" in caplog.text


def test_restart_drops_dead_writer(tmp_path):
    pytest.importorskip("fcntl")
    old, new = SimpleNamespace(), SimpleNamespace()
    for worker in (old, new):
        worker._speco_spec_decode_total_drafts = 9
        worker._speco_spec_decode_total_accepted = 19
        counters.publish_counts(worker, tmp_path)
        first = counters.read_counts(tmp_path)
        assert list(first.values()) == [(9, 19)]
        if worker is old:
            old_id = next(iter(first))
        else:
            assert old_id not in first
        stream, view = worker._speco_acceptance_counter
        view.release()
        stream.close()
    assert not counters.read_counts(tmp_path)


def test_verify_batch_uses_local_counter(monkeypatch, tmp_path):
    monkeypatch.setenv("SPECO_VLLM_ACCEPTANCE_SHM_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(
        counters,
        "publish_counts",
        lambda w, path: calls.append(
            (
                path,
                w._speco_spec_decode_total_drafts,
                w._speco_spec_decode_total_accepted,
            )
        ),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_write_vllm_spec_decode_sidecar",
        lambda _: pytest.fail("EFS write"),
    )
    scheduled = SimpleNamespace(scheduled_spec_decode_tokens={"a": [1, 2], "b": [3]})
    output = SimpleNamespace(
        sampled_token_ids=[[1, 2, 7], [5]], req_id_to_index={"a": 0, "b": 1}
    )
    for rank in (0, 1):
        worker = SimpleNamespace(rank=rank, log_stats=False)
        vllm_runtime._record_vllm_worker_spec_decode_output(worker, scheduled, output)
    assert calls == [(str(tmp_path), 2, 2)]


@pytest.mark.parametrize("nodes,replicas", [(1, 2), (2, 4)])
def test_step_boundaries(monkeypatch, nodes, replicas):
    stores = []
    data = [{} for _ in range(nodes)]
    monkeypatch.setitem(
        sys.modules, "ray", SimpleNamespace(get=lambda refs, timeout: refs)
    )
    for i in range(nodes):
        counter = SimpleNamespace(remote=lambda directory, i=i: (i, data[i]))
        stores.append(SimpleNamespace(acceptance_counts=counter))
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            trainer=SimpleNamespace(n_gpus_per_node=replicas * 4),
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(tensor_model_parallel_size=4)
            ),
        ),
        _speco_rollout_spool=SimpleNamespace(stores=stores),
    )
    for step in range(1, 101):
        trainer.global_steps = step
        for index, counts in enumerate(data):
            counts.clear()
            for worker in range(replicas):
                if (index, worker, step) == (0, 0, 40):
                    continue
                restarted = index == worker == 0 and step >= 20
                ticks = step - 19 if restarted else step
                counts[worker, restarted] = (ticks * 5, ticks * 10)
        result = counters.step_metrics(trainer, "run")
        if step in (20, 40, 41):
            assert result[PREFIX + "shm_complete"] == 0
            assert PREFIX + "mean_acceptance_length" not in result
        else:
            assert result[PREFIX + "shm_complete"] == 1
            assert result[PREFIX + "mean_acceptance_length"] == 3
            assert result[PREFIX + "num_verify_steps"] == nodes * replicas * 5
            assert counters.step_metrics(trainer, "run") == result
