# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

from verl_speco.integration.vllm_verification_metrics import VerificationMetrics  # noqa: E402


def test_verification_metrics_weighted_with_prefill_and_zero_budget():
    metrics = VerificationMetrics()
    batch = NS(
        req_ids=["a", "b", "prefill"],
        num_draft_tokens_per_req=np.array([4, 2, 0]),
        num_draft_tokens=4,
    )
    metrics.record(batch, torch.tensor([3, 2, 0, 99]))
    metrics.record(
        NS(req_ids=["c"], num_draft_tokens_per_req=np.array([3]), num_draft_tokens=0),
        torch.tensor([1]),
    )
    report = metrics.report()
    assert report["1"]["verification_efficiency"] is None
    assert report["4"]["verification_efficiency"] == 0.75
    assert report["all"] == {
        "steps": 2,
        "draft_requests": 3,
        "mean_active_requests": 2,
        "mean_draft_k": 3,
        "mean_verify_k": 4 / 3,
        "mean_accepted_k": 1,
        "verification_ratio": 4 / 9,
        "verification_efficiency": 3 / 4,
        "verification_tokens_saved": 5,
    }
    metrics.flush()
    assert metrics.report() == {}


def _av_batch():
    return NS(
        req_ids=["a", "b", "c"],
        num_scheduled_tokens=np.array([5, 5, 5]),
        num_computed_tokens_np=np.zeros(3, dtype=int),
        is_prefilling_np=np.zeros(3, dtype=bool),
        query_start_loc_np=np.array([0, 4, 7, 10]),
        query_start_loc=torch.tensor([0, 5, 8, 10], dtype=torch.int32),
        input_ids=torch.arange(10),
        positions=torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 0, 1]),
        num_tokens=10,
        num_draft_tokens=7,
    )


def test_metrics_hook_logs_once_and_preserves_sampler(monkeypatch, caplog):
    import logging
    import sys

    from verl_speco.integration.vllm_verification_metrics import (
        install_verification_metrics,
    )

    result = (object(), torch.tensor([4, 2, 1]), torch.tensor([1, 1, 1]))

    class Runner:
        def sample(self, hidden_states, input_batch, grammar_output):
            return result

    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 0)
    )
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.model_runner", NS(GPUModelRunner=Runner)
    )
    install_verification_metrics(1)
    install_verification_metrics(1)
    batch = _av_batch()
    batch.num_draft_tokens_per_req = np.array([4, 4, 4])
    with caplog.at_level(logging.DEBUG, logger="verl_speco.integration.vllm_verification_metrics"):
        assert Runner().sample(None, batch, None) is result
    assert caplog.text.count("spec_decode/verification") == 1
    assert '"verification_tokens_saved": 5' in caplog.text


def test_av_sparse_packed_rows_and_native_rejection():
    from verl_speco.integration.vllm_rollout_capture_v2 import _pack_verification_rows

    batch = _av_batch()
    layer = batch.input_ids[:, None]
    rejected = torch.tensor([1, 0, 1])
    starts, tokens, final, aux, invalid = _pack_verification_rows(
        batch, [(0, "a", {}), (2, "c", {})], layer, [layer + 100], rejected
    )
    assert starts == [0, 5, 5, 10]
    assert invalid.tolist() == [1, 0, 4]
    assert rejected.tolist() == [1, 0, 1]
    assert tokens.tolist() == [0, 1, 2, 3, 4, 8, 9, 9, 9, 9]
    assert torch.equal(final[:, 0], tokens)
    assert torch.equal(aux[0], final + 100)


def test_av_rolling_rejected_rows_replaced_on_next_step():
    from collections import Counter
    from verl_speco.integration.vllm_rolling_window_capture import (
        PrefixWindow,
        RolloutCollector,
    )

    batch = _av_batch()
    ids = batch.input_ids
    hidden = ids[:, None]
    window = PrefixWindow(0, 8, 5, (hidden,), ids, ids)
    collector = object.__new__(RolloutCollector)
    collector.adaptive = True
    collector.capacity = 5
    collector.expected_layers = collector.interval = 1
    collector.revision = 0
    collector.exported = Counter()
    collector.metadata = {"b": NS(session="test", prompt=0)}
    collector.slots = [
        NS(request_id="b", pending=None, window=window, draft_revision=0)
    ]
    samples = torch.arange(15).reshape(3, 5) + 100
    collector.run(
        batch,
        hidden,
        None,
        samples,
        torch.tensor([5, 2, 2]),
        torch.tensor([0, 1, 0]),
        0,
    )
    assert window.present.nonzero().flatten().tolist() == [0, 1]
    assert window.token_ids[:2].tolist() == [5, 6]
    assert window.next_ids[:2].tolist() == [105, 106]
    # Zero AV budget for b. Only the correction from the previous step is input.
    batch.query_start_loc = torch.tensor([0, 5, 6, 8])
    batch.num_tokens = 8
    batch.positions[5] = 2
    batch.input_ids[5] = 106
    batch.num_computed_tokens_np[1] = 2
    collector.run(
        batch,
        hidden,
        None,
        samples,
        torch.tensor([5, 1, 2]),
        torch.zeros(3, dtype=torch.long),
        0,
    )
    assert window.present.nonzero().flatten().tolist() == [0, 1, 2]
    assert window.hidden[0, :3, 0].tolist() == [5, 6, 106]
