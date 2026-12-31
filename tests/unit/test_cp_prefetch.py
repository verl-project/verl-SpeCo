# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import os
from queue import Queue
from unittest.mock import patch

import pytest
import torch
from standalone_test_utils import collect_gloo_workers, gloo_process_group
from test_standalone_batch_prepare import _contract, _sample

from verl_speco.trainer.reference_batch_prefetch import ReferenceBatchPrefetchIterator
from verl_speco.trainer.reference_feature_store import ReferenceFeatureStore
from verl_speco.trainer.reference_sample_source import ReferenceFeatureDataLoader
from verl_speco.transport.drafter_sample_protocol import SampleMetadata, make_sample_key


def _run_rank(rank, port, results, commands):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=45):
        store = ReferenceFeatureStore(
            {"run_id": "run", "reference_lifetime": "temporary", "io_timeout_seconds": 0.2}
        )
        queue = Queue()
        for command in commands:
            queue.put(command)
        queue.put({"kind": "stop"})
        loader = ReferenceFeatureDataLoader(
            store,
            rank=rank,
            world_size=2,
            batch_size=1,
            cp_size=2,
            process_group=torch.distributed.group.WORLD,
            scheduled_commands=queue,
            prepare_batch=store.prepare_batch,
        )
        with patch.object(torch.Tensor, "pin_memory", lambda t: t.clone()):
            source = ReferenceBatchPrefetchIterator(
                loader,
                2,
                workers=2,
                defer_cleanup=True,
                close_timeout=25,
                prepare_options={"block_size": 2},
                cp_options={
                    "size": 2,
                    "method": "ulysses",
                    "num_anchors": 3,
                    "seed": 42,
                },
            )
            try:
                rows = []
                for batch in source:
                    data = batch.prepared_batch
                    rows.append(
                        (
                            batch.epoch_progress["local_batch"],
                            data["context_indices"].flatten().tolist(),
                            data["hidden_states"][0, :, 0].tolist(),
                            data["global_anchor_positions"].tolist(),
                            data["_speco_token_counts"],
                            data["_speco_failed_samples"],
                        )
                    )
                results.put((rank, source._pool is not None, rows))
            finally:
                source.close()


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux shared memory")
def test_cp_prefetch_consumes_dispatch_order(tmp_path):
    commands = []
    for plan, ordinal in enumerate([1, 0, 2]):
        tag, _ = _sample(tmp_path, _contract(), index=ordinal, length=8 + 2 * ordinal)
        tag["epoch_context_limit"] = 32
        key = make_sample_key(SampleMetadata.from_dict(tag))
        commands.append(
            {
                "kind": "batch",
                "plan_id": plan,
                "receipt_token": f"plan-{plan}",
                "global_keys": [key],
                "global_sequence_nos": [ordinal],
                "assignments": [[{"key": key, "tag": tag}]],
                "epoch_progress": {"epoch": 1},
                "rank_local_batch": [ordinal],
            }
        )
    owner, peer = collect_gloo_workers(
        _run_rank,
        lambda rank, port, results: (rank, port, results, commands),
    )
    assert owner[1] and not peer[1]
    for ordinal, a, b in zip([1, 0, 2], owner[2], peer[2], strict=True):
        assert a[0] == b[0] == ordinal
        assert a[3] == b[3]
        pairs = sorted(zip(a[1] + b[1], a[2] + b[2], strict=True))
        assert pairs == [(i, i * 6) for i in range(8 + 2 * ordinal)]


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux shared memory")
def test_cp_prefetch_recovers_failed_sample_on_both_ranks(tmp_path):
    import fcntl
    tags = []
    for index in range(2):
        tag, _ = _sample(tmp_path, _contract(), index=index, length=8)
        tag["epoch_context_limit"] = 32
        tag["epoch_feature_recovery"] = {"retries": 0, "max_consecutive_failures": 3}
        tags.append(tag)
    from pathlib import Path

    lock_path = Path(f'{tags[1]["hidden_states_path"]}.lock')
    keys = [make_sample_key(SampleMetadata.from_dict(tag)) for tag in tags]
    commands = [{
        "kind": "batch", "plan_id": 0, "receipt_token": "partial-failure",
        "global_keys": keys, "global_sequence_nos": [0, 1],
        "assignments": [[{"key": key, "tag": tag} for key, tag in zip(keys, tags, strict=True)]],
        "epoch_progress": {"epoch": 1}, "rank_local_batch": [0],
    }]
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        owner, peer = collect_gloo_workers(
            _run_rank, lambda rank, port, results: (rank, port, results, commands)
        )
    assert owner[2][0][4]["samples"] == 1
    assert owner[2][0][5] == 1
    assert not any(peer[2][0][4].values())
    assert peer[2][0][5] == 0


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux shared memory")
def test_cp_prepare_error_notifies_peer_without_timeout():
    import threading
    import uuid
    from verl_speco.trainer.reference_shared_frame import receive_node_batch, serve_node_batches

    binding = {"run_id": "cp-error", "generation": 0, "batch_id": 0, "rank": 0,
               "receipt_token": uuid.uuid4().hex}
    errors = []

    def prepare():
        raise FileNotFoundError("missing capture")

    def owner():
        try:
            serve_node_batches({0: True, 1: True}, binding=binding, prepare=prepare,
                               max_bytes=4096, timeout=5, cp=True)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=owner)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match="owner could not prepare"):
            receive_node_batch(binding={**binding, "rank": 1}, owner_rank=0,
                               max_bytes=4096, timeout=5, cp=True)
    finally:
        thread.join(timeout=6)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], FileNotFoundError)
