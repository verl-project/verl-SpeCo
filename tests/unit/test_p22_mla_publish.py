# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
import torch

from test_p22_mla_receiver import _model
from verl_speco.integration.mla_publish import (
    MLAWorkerUpdateSession,
    publish_mla_weights,
)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "pause",
        "missing",
        "transfer",
        "refresh",
        "cache",
        "partial_commit",
        "timeout",
    ],
)
def test_two_phase_publication_and_failures(fault):
    models = [_model(), _model()]
    sessions = [
        MLAWorkerUpdateSession(m, i, 0, lambda: None) for i, m in enumerate(models)
    ]
    events = []
    paused = False

    class Receiver:
        def __init__(self, rank):
            self.rank = rank

        def receive_weights(self, *, on_bucket_received):
            bucket = [("weight", torch.ones(2, 2)), ("bias", torch.ones(2))]
            if fault == "missing" and self.rank == 1:
                bucket.pop()
            on_bucket_received(bucket)
            if fault == "transfer":
                raise RuntimeError("injected transfer failure")

    async def rpc(method, **kwargs):
        events.append(method)
        revision = kwargs["revision"]
        if method == "mla_update_preflight":
            return [
                dict(rank=i, revision=revision, base_revision=0, phase="ready")
                for i in range(2)
            ]
        if method == "prepare_mla_weights_from_ipc":
            assert paused
            if fault == "timeout":
                await asyncio.Event().wait()
            rows = []
            for i, session in enumerate(sessions):
                rows.append(session.prepare(Receiver(i), revision))
                assert not models[i]._mla_weights_valid
            if fault == "refresh":
                raise RuntimeError("injected prepare failure")
            return rows
        if method == "commit_mla_weight_update":
            assert events[-2] == "cache"
            rows = [s.commit(revision, kwargs["cache_invalidated"]) for s in sessions]
            return rows[:1] if fault == "partial_commit" else rows
        if method == "abort_mla_weight_update":
            for session in sessions:
                session.abort()
            return []
        raise AssertionError(method)

    async def pause():
        nonlocal paused
        paused = True
        events.append("pause")
        return {"error": "pause failed"} if fault == "pause" else {"paused": True}

    async def cache():
        events.append("cache")
        assert all(not m._mla_weights_valid for m in models)
        assert all(getattr(m, "_mla_weight_revision", 0) == 0 for m in models)
        return fault != "cache"

    async def resume():
        nonlocal paused
        assert all(m._mla_weight_revision == 1 for m in models)
        paused = False
        events.append("resume")

    async def send(rows, task):
        assert len(rows) == 2
        await asyncio.sleep(0)

    async def run():
        return await publish_mla_weights(
            1,
            rpc=rpc,
            send=send,
            pause=pause,
            clear_cache=cache,
            resume=resume,
            timeout_s=0.1 if fault == "timeout" else 3,
        )

    if fault:
        with pytest.raises((RuntimeError, ValueError, TimeoutError)):
            asyncio.run(run())
        assert paused and "resume" not in events
        assert all(not m._mla_weights_valid for m in models)
    else:
        assert len(asyncio.run(run())) == 2
        assert events == [
            "mla_update_preflight",
            "pause",
            "prepare_mla_weights_from_ipc",
            "cache",
            "commit_mla_weight_update",
            "resume",
        ]
        assert not paused and all(m._mla_weights_valid for m in models)


def test_worker_rejects_unacknowledged_cache_and_wrong_commit():
    for revision, acknowledged in ((2, True), (1, False)):
        model = _model()
        session = MLAWorkerUpdateSession(model, 0, 0, lambda: None)
        receiver = SimpleNamespace(
            receive_weights=lambda on_bucket_received: on_bucket_received(
                [("weight", torch.ones(2, 2)), ("bias", torch.ones(2))]
            )
        )
        session.prepare(receiver, 1)
        with pytest.raises(RuntimeError):
            session.commit(revision, acknowledged)
        assert not model._mla_weights_valid
        assert getattr(model, "_mla_weight_revision", 0) == 0


def test_preflight_rejection_never_pauses_or_poisons_serving_model():
    calls = []

    async def rpc(method, **kwargs):
        calls.append(method)
        raise RuntimeError("hardware capability unavailable")

    async def unexpected(*args):
        raise AssertionError("Preflight rejection must not touch serving state")

    with pytest.raises(RuntimeError, match="capability unavailable"):
        asyncio.run(
            publish_mla_weights(
                1,
                rpc=rpc,
                send=unexpected,
                pause=unexpected,
                clear_cache=unexpected,
                resume=unexpected,
            )
        )
    assert calls == ["mla_update_preflight"]


def test_actual_http_pause_cache_and_resume_are_strict():
    from verl_speco.integration.vllm_runtime import _SpecoVLLMHttpServerMixin
    from verl_speco.integration.rollout_admission import RolloutAdmission

    events = []

    class Engine:
        async def pause_generation(self, **kwargs):
            assert kwargs == dict(wait_for_inflight_requests=False, clear_cache=True)
            events.append("pause")

        async def reset_prefix_cache(self, **kwargs):
            assert kwargs == dict(reset_connector=True)
            events.append("cache")
            return True

        async def resume_generation(self):
            events.append("resume")

    server = SimpleNamespace(engine=Engine())
    admission = RolloutAdmission()
    server._speco_rollout_admission = lambda: admission

    async def run():
        assert await _SpecoVLLMHttpServerMixin.speco_pause_mla_update(server) == {
            "paused": True
        }
        assert not admission._open.is_set()
        assert await _SpecoVLLMHttpServerMixin.speco_clear_mla_cache(server) is True
        await _SpecoVLLMHttpServerMixin.speco_resume_mla_update(server)
        assert admission._open.is_set()
        with pytest.raises(RuntimeError):
            await _SpecoVLLMHttpServerMixin.speco_clear_mla_cache(server)

    asyncio.run(run())
    assert events == ["pause", "cache", "resume"]


def test_actual_worker_ipc_prepare_and_commit(monkeypatch):
    import sys
    import types
    import verl_speco.integration.vllm_runtime as runtime

    class ValidatedCPUFixture(type(_model())):
        supports_speco_mla_online_update = True

    model = _model()
    model.__class__ = ValidatedCPUFixture
    model.config = SimpleNamespace(draft_attn="mla")
    extension = runtime.SpecoVLLMColocateWorkerExtension()
    extension.local_rank = extension.rank = 0
    extension.device = torch.device("cuda:0")  # Device interfaces are doubled.
    extension._speco_draft_runtime_revision = 0
    extension._speco_resolve_draft_model = lambda: (model, None)
    extension._get_speco_draft_zmq_handle = lambda: "ipc:///fixture"
    monkeypatch.setattr(
        runtime, "patch_verl_bucketed_weight_transfer_rebuild_ipc", lambda: None
    )
    monkeypatch.setattr(
        runtime, "patch_verl_bucketed_weight_transfer_shm_reuse", lambda: None
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    class Receiver:
        def __init__(self, channel, **kwargs):
            assert channel == "ipc:///fixture" and kwargs["use_shm"] is True

        def receive_weights(self, *, on_bucket_received):
            on_bucket_received([("weight", torch.ones(2, 2)), ("bias", torch.ones(2))])

    module = types.ModuleType(
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
    )
    module.BucketedWeightReceiver = Receiver
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "zmq", SimpleNamespace())
    assert extension.mla_update_preflight(1)["phase"] == "ready"
    assert extension.prepare_mla_weights_from_ipc(1)["phase"] == "prepared"
    assert not model._mla_weights_valid and extension._speco_draft_runtime_revision == 0
    assert (
        extension.commit_mla_weight_update(1, cache_invalidated=True)["phase"]
        == "committed"
    )
    assert model._mla_weights_valid and extension._speco_draft_runtime_revision == 1
    extension.abort_mla_weight_update(1)
    assert not model._mla_weights_valid and extension._speco_mla_recreation_required


def test_default_engine_capability_remains_closed():
    from verl_speco.integration.vllm_runtime import SpecoVLLMColocateWorkerExtension
    from verl_speco.draft_attention_runtime import UnsupportedDraftRuntime

    worker = SpecoVLLMColocateWorkerExtension()
    model = _model()
    model.config = SimpleNamespace(draft_attn="mla")
    worker._speco_resolve_draft_model = lambda: (model, None)
    with pytest.raises(UnsupportedDraftRuntime, match="hardware-validated"):
        worker.mla_update_preflight(1)


def test_actual_vllm_publisher_routes_every_channel(monkeypatch):
    import sys
    import socket
    import types
    from verl_speco.integration.mla_publish import publish_vllm_mla_weights
    import verl_speco.integration.vllm_runtime as runtime

    events = []

    async def pause():
        events.append("pause")
        return {"paused": True}

    async def cache():
        events.append("cache")
        return True

    async def resume():
        events.append("resume")

    async def execute(method, *, timeout, kwargs):
        phase = {
            "mla_update_preflight": "ready",
            "prepare_mla_weights_from_ipc": "prepared",
            "commit_mla_weight_update": "committed",
        }[method]
        if phase == "prepared":
            assert kwargs["use_shm"] is True
        return [
            dict(
                rank=i,
                host=socket.gethostname(),
                channel=f"ipc:///rank{i}",
                phase=phase,
                base_revision=0,
                revision=kwargs["revision"],
            )
            for i in (0, 1)
        ]

    class Sender:
        def __init__(self, zmq_handle, **kwargs):
            assert kwargs["use_shm"] is True
            self.channel = zmq_handle

        async def async_send_weights(self, weights):
            assert list(weights)[0][0] == "weight"
            events.append(self.channel)
            await asyncio.sleep(0)

    module = types.ModuleType(
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
    )
    module.BucketedWeightSender = Sender
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "zmq", SimpleNamespace())
    monkeypatch.setattr(
        runtime, "patch_verl_bucketed_weight_transfer_shm_reuse", lambda: None
    )
    adapter = SimpleNamespace(
        rollout_rank=0,
        node_rank=0,
        _execute_method=execute,
        server_handle=SimpleNamespace(
            speco_pause_mla_update=SimpleNamespace(remote=pause),
            speco_clear_mla_cache=SimpleNamespace(remote=cache),
            speco_resume_mla_update=SimpleNamespace(remote=resume),
        ),
    )
    rows = asyncio.run(
        publish_vllm_mla_weights(adapter, {"weight": torch.ones(2, 2)}, 1)
    )
    assert len(rows) == 2
    assert events == ["pause", "ipc:///rank0", "ipc:///rank1", "cache", "resume"]
