# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from types import MethodType, SimpleNamespace
import ast
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from standalone_test_utils import collect_gloo_workers, gloo_process_group
from verl_speco.integration.mla_weight_update import (
    gloo_revision_agreement,
    receive_mla_weight_update,
)
from verl_speco.ops.draft_weight_update import StreamingWeightUpdate


def _model(*, fail_load=False, events=None):
    model = torch.nn.Linear(2, 2)
    model._mla_weights_valid = True
    events = [] if events is None else events

    def begin(self, revision, *, synchronize, invalidate_cache):
        def load(weights):
            loaded = set()
            for name, tensor in weights:
                getattr(self, name).copy_(tensor)
                loaded.add(name)
            if fail_load:
                raise RuntimeError("injected load failure")
            return loaded

        return StreamingWeightUpdate(
            self,
            revision,
            shapes={"weight": (2, 2), "bias": (2,)},
            dtype=torch.float32,
            device="cpu",
            canonicalize=lambda weights: weights,
            load_bucket=load,
            refresh=lambda: events.append("refresh"),
            synchronize=synchronize,
            invalidate_cache=invalidate_cache,
        )

    model.begin_weight_update = MethodType(begin, model)
    return model


def test_prepare_cannot_publish_or_accept_more_buckets():
    model = _model()
    update = model.begin_weight_update(
        1, synchronize=lambda: None, invalidate_cache=lambda: None
    )
    update.add_bucket([("weight", torch.ones(2, 2)), ("bias", torch.ones(2))])
    update.prepare()
    assert (
        not model._mla_weights_valid and getattr(model, "_mla_weight_revision", 0) == 0
    )
    with pytest.raises(RuntimeError, match="after prepare"):
        update.add_bucket([])
    assert update.closed and not model._mla_weights_valid


@pytest.mark.parametrize("fault", ["transport", "vote", "remote", "begin"])
def test_receiver_failure_never_publishes(fault):
    model = _model()

    class Receiver:
        def receive_weights(self, *, on_bucket_received):
            on_bucket_received(
                [("weight", torch.ones(2, 2)), ("bias", torch.ones(2))], True
            )
            if fault == "transport":
                raise RuntimeError("injected transport failure")

    def agree(revision, base, prepared):
        assert not model._mla_weights_valid
        if fault == "vote":
            raise RuntimeError("injected vote failure")
        return fault != "remote"

    if fault == "begin":
        model._mla_weights_valid = False
    with pytest.raises(RuntimeError):
        receive_mla_weight_update(
            model,
            Receiver(),
            1,
            synchronize=lambda: None,
            invalidate_cache=lambda: None,
            agree=agree,
        )
    assert (
        not model._mla_weights_valid and getattr(model, "_mla_weight_revision", 0) == 0
    )


@pytest.mark.parametrize("fault", [None, "remote", "base"])
def test_actual_worker_receiver_seam_only_records_committed_revision(fault):
    source = (
        Path(__file__).resolve().parents[2] / "verl_speco/integration/vllm_runtime.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "SpecoVLLMColocateWorkerExtension"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_speco_receive_mla_draft_weights"
    )
    namespace = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    model = _model()
    worker = SimpleNamespace(
        _speco_resolve_draft_model=lambda: (model, None),
        _speco_draft_runtime_revision=1 if fault == "base" else 0,
        _speco_draft_weight_source="checkpoint",
    )

    class Receiver:
        def receive_weights(self, *, on_bucket_received):
            on_bucket_received([("weight", torch.ones(2, 2)), ("bias", torch.ones(2))])

    def invoke():
        return namespace[method.name](
            worker,
            Receiver(),
            2,
            synchronize=lambda: None,
            invalidate_cache=lambda: None,
            agree=lambda revision, base, prepared: prepared and fault != "remote",
        )

    if fault:
        with pytest.raises(RuntimeError):
            invoke()
        assert worker._speco_draft_weight_source == "checkpoint"
        assert worker._speco_draft_runtime_revision == (1 if fault == "base" else 0)
        assert not model._mla_weights_valid
    else:
        assert invoke() == {"revision": 2, "buckets": 1}
        assert worker._speco_draft_runtime_revision == model._mla_weight_revision == 2
        assert worker._speco_draft_weight_source == "online"


def _gloo_receiver_worker(rank, port, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=45):
        outcomes = {}
        for case in (
            "success",
            "missing",
            "load",
            "cache",
            "revision",
            "base",
            "transport",
        ):
            model = _model(fail_load=case == "load" and rank == 1)
            if case == "base" and rank == 1:
                model._mla_weight_revision = 1
            initial = getattr(model, "_mla_weight_revision", 0)
            pointers = [(id(p), p.data_ptr()) for p in model.parameters()]
            revisions = (1, 2, 3) if case == "success" else (2,)
            failed = False
            for revision in revisions:
                value = 2.0 if revision == 2 else 1.0

                class Receiver:
                    def receive_weights(self, *, on_bucket_received):
                        # Actual Gloo tensor transport. Both ranks finish the
                        # broadcasts before injecting receiver/loader failures.
                        weight = torch.full((2, 2), value if rank == 0 else 0.0)
                        bias = torch.full((2,), value if rank == 0 else 0.0)
                        dist.broadcast(weight, src=0)
                        dist.broadcast(bias, src=0)
                        bucket = [("weight", weight), ("bias", bias)]
                        if case == "missing" and rank == 1:
                            bucket.pop()
                        on_bucket_received(bucket, _is_last=True)
                        weight.zero_()
                        bias.zero_()
                        if case == "transport" and rank == 1:
                            raise RuntimeError("injected transport failure")

                def invalidate():
                    assert not model._mla_weights_valid
                    if case == "cache" and rank == 1:
                        raise RuntimeError("injected cache failure")

                try:
                    report = receive_mla_weight_update(
                        model,
                        Receiver(),
                        revision + (1 if case == "revision" and rank == 1 else 0),
                        synchronize=lambda: None,
                        invalidate_cache=invalidate,
                        agree=gloo_revision_agreement,
                    )
                    assert report == {"revision": revision, "buckets": 1}
                    assert (
                        model._mla_weights_valid
                        and model._mla_weight_revision == revision
                    )
                    torch.testing.assert_close(
                        model.weight, torch.full((2, 2), value), rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        model.bias, torch.full((2,), value), rtol=0, atol=0
                    )
                    assert pointers == [
                        (id(p), p.data_ptr()) for p in model.parameters()
                    ]
                except (RuntimeError, ValueError):
                    failed = True
                if case != "success":
                    assert failed and not model._mla_weights_valid
                    assert getattr(model, "_mla_weight_revision", 0) == initial
            outcomes[case] = not failed
        results.put((rank, outcomes))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_two_rank_receiver_agreement_and_failures():
    rows = collect_gloo_workers(
        _gloo_receiver_worker,
        lambda rank, port, results: (rank, port, results),
        timeout=100,
    )
    expected = {
        case: case == "success"
        for case in (
            "success",
            "missing",
            "load",
            "cache",
            "revision",
            "base",
            "transport",
        )
    }
    assert all(row[1] == expected for row in rows)
