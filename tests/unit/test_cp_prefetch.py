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
            {"run_id": "run", "reference_lifetime": "persistent"}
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
                    "method": "split_kv",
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
