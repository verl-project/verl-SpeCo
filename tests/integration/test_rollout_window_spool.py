# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Exercise node affinity and multi-return publication on a local Ray cluster."""

import os
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ray = pytest.importorskip("ray")

from verl_speco.integration import acceptance_memory
from verl_speco.trainer.v1.rollout_hidden_memory import write_window
from verl_speco.trainer.v1.rollout_hidden_sample import CAPTURE_DIR_ENV, token_digest
from verl_speco.trainer.v1.rollout_window_spool import (
    RolloutSpool,
    WindowStore,
    get_spool,
)


@pytest.mark.parametrize("configured", [None, "other"])
def test_node_local_spool_requires_matching_directory(
    monkeypatch, tmp_path, configured
):
    monkeypatch.delenv(CAPTURE_DIR_ENV, raising=False)
    if configured:
        monkeypatch.setenv(CAPTURE_DIR_ENV, str(tmp_path / configured))
    context = SimpleNamespace(get_node_id=lambda: "node-1")
    monkeypatch.setattr(ray, "get_runtime_context", lambda: context)
    with pytest.raises(ValueError, match=f"node-1 requires {CAPTURE_DIR_ENV}"):
        WindowStore(tmp_path, node_local=True)


def test_spool_reports_missing_node_and_resource_mismatch(monkeypatch, tmp_path):
    nodes = [
        {"Alive": True, "NodeID": "a", "Resources": {"NPU": 8}},
        {"Alive": False, "NodeID": "b", "Resources": {"NPU": 8}},
        {"Alive": True, "NodeID": "c", "Resources": {"GPU": 8}},
    ]
    monkeypatch.setattr(ray, "nodes", lambda: nodes)
    config = SimpleNamespace(nnodes=2, n_gpus_per_node=8)
    trainer = SimpleNamespace(config=SimpleNamespace(trainer=config))
    with pytest.raises(RuntimeError, match="nnodes=2.*per_node=8.*matched 1.*'GPU': 8"):
        get_spool(trainer, tmp_path, "ray", {})
    assert not hasattr(trainer, "_speco_rollout_spool")


@pytest.fixture
def ray_spool(tmp_path, monkeypatch):
    if os.getenv("SPECO_TEST_REAL_RAY") != "1":
        pytest.skip("Set SPECO_TEST_REAL_RAY=1 to start two local Ray nodes")
    from ray.cluster_utils import Cluster

    monkeypatch.setenv(CAPTURE_DIR_ENV, str(tmp_path))
    cluster = Cluster()
    try:
        for _ in range(2):
            cluster.add_node(
                num_cpus=1,
                resources={"NPU": 16},
                object_store_memory=100 * 1024**2,
                include_dashboard=False,
            )
        cluster.wait_for_nodes()
        ray.init(address=cluster.address)
        yield RolloutSpool(tmp_path, "ray")
    finally:
        ray.shutdown()
        cluster.shutdown()


def test_ray_spool_publish_and_cleanup(ray_spool, tmp_path, monkeypatch):
    ids = torch.arange(40)
    session = "sample"
    metadata = {
        "session": session,
        "target_revision": 1,
        "start_position": 0,
        "prompt_length": 4,
        "prompt_digest": token_digest(ids[:4]),
    }
    hidden = torch.arange(6 * 39).reshape(6, 39, 1).to(torch.bfloat16)
    payload = {
        "input_ids": ids[:-1],
        "next_token_ids": ids[1:],
        "hidden_states": hidden,
        "present": torch.ones(39, dtype=torch.bool),
    }
    paths = [tmp_path / "1" / session / f"{index}.shm" for index in range(2)]
    for path in paths:
        write_window(path, metadata, payload, flush=False)
    # Logical nodes share a filesystem. Route one distinct file to each store.
    spool = ray_spool
    matches = spool.index([1], [session])
    addresses = [
        (entry, node)
        for entry, node in matches[session]
        if entry[1] == paths[node].name
    ]
    assert [node for _, node in addresses] == [0, 1]
    verification = spool.begin_verify(
        {session: addresses}, {session: (ids, ids >= 4)}, (2, 2144, 1, 1)
    )
    verified = spool.finish_verify(verification)
    for entry, node in addresses:
        assert verified[node][entry][0]["target_version"] == 2

    pending = []
    data = [spool.queue(address, 2, 16, pending) for address in addresses]
    assert len(pending) == 2

    def timeout(refs, *, timeout):
        assert refs == pending
        assert timeout > 0
        raise ray.exceptions.GetTimeoutError("injected publish timeout")

    with monkeypatch.context() as patch:
        patch.setattr(ray, "get", timeout)
        with pytest.raises(ray.exceptions.GetTimeoutError):
            spool.finish(pending)
    assert all(path.exists() for path in paths)
    spool.finish(pending)
    spool.remove(addresses)
    assert not any(path.exists() for path in paths)
    for tensor in ray.get(data, timeout=10):
        torch.testing.assert_close(
            tensor, hidden[:, 2:18].transpose(0, 1).reshape(1, 16, 6)
        )

    # Publishing a disappeared file must fail through the completion ref.
    pending = []
    missing = spool.queue(addresses[0], 0, 16, pending)
    with pytest.raises(ray.exceptions.RayTaskError):
        spool.finish(pending)
    with pytest.raises(ray.exceptions.RayTaskError):
        ray.get(missing, timeout=10)

    if os.name == "posix":
        _check_node_counters(spool, tmp_path)

    ray.kill(spool.stores[0])
    # kill() returns before the actor's death reaches the submitting worker.
    # Wait on the killed actor directly before checking spool error propagation.
    deadline = time.monotonic() + 10
    while True:
        try:
            ray.get(spool.stores[0].index.remote([1], [session]), timeout=10)
        except ray.exceptions.RayActorError:
            break
        assert time.monotonic() < deadline, "Killed spool actor is still responding"
        time.sleep(0.05)
    with pytest.raises(ray.exceptions.RayActorError):
        spool.index([1], [session])


def _check_node_counters(spool, tmp_path):
    workers = []
    directories = []
    try:
        for index in range(2):
            directory = tmp_path / f"counter-{index}"
            worker = SimpleNamespace(
                _speco_spec_decode_total_drafts=10,
                _speco_spec_decode_total_accepted=20 + index,
            )
            acceptance_memory.publish_counts(worker, directory)
            workers.append(worker)
            directories.append((str(directory),))
        counts = spool.call_all("acceptance_counts", *directories)
        assert len({node for node, _ in counts}) == 2
        assert [list(data.values()) for _, data in counts] == [[(10, 20)], [(10, 21)]]
    finally:
        for worker in workers:
            stream, view = worker._speco_acceptance_counter
            view.release()
            stream.close()
