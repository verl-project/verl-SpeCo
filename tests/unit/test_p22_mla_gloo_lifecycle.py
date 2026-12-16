# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Real CPU MLA tensors over Gloo; scheduler and device interfaces are doubles."""

from copy import deepcopy
from datetime import timedelta
import multiprocessing
import os
import time

import pytest
import torch
import torch.distributed as dist

from mla_test_utils import make_mla_training_model
from standalone_test_utils import (
    collect_gloo_workers,
    gloo_process_group,
    gloo_workers,
    join_workers,
)
from verl_speco.draft_attention_runtime import MLA_WEIGHT_NAMES
from verl_speco.integration.mla_weight_update import (
    gloo_revision_agreement,
    receive_mla_weight_update,
)
from verl_speco.models.dspark.mla_reference import DSparkMLAReference
from verl_speco.models.dspark.mla_update import derive_mla_weights, training_weight_name
from verl_speco.ops.draft_weight_update import StreamingWeightUpdate


class CPUMLAEngine(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.draft = make_mla_training_model(shape).draft_model
        self.reference = DSparkMLAReference(self.draft)
        self._mla_weights_valid = True
        self.paused = False
        self.events = []

    def begin_weight_update(self, revision, *, synchronize, invalidate_cache):
        assert self.paused
        params = dict(self.draft.named_parameters())

        def load(weights):
            names = set()
            for name, tensor in weights:
                params[name].copy_(tensor)
                names.add(name)
            return names

        def refresh():
            self.events.append("refresh")
            for name, value in derive_mla_weights(
                self.draft.config, self.draft.state_dict()
            ).items():
                self.reference.derived[name].copy_(value)
            self.reference._record_versions()

        return StreamingWeightUpdate(
            self,
            revision,
            shapes={n: p.shape for n, p in params.items() if p.requires_grad},
            dtype=torch.float32,
            device="cpu",
            canonicalize=lambda weights: (
                (training_weight_name(n), t) for n, t in weights
            ),
            load_bucket=load,
            refresh=refresh,
            synchronize=synchronize,
            invalidate_cache=invalidate_cache,
        )

    def invalidate(self):
        assert self.paused and not self._mla_weights_valid
        self.reference.reset()
        self.reference.needs_context_rebuild = True
        self.events.append("cache")

    def forward(self, tokens, positions, head):
        if self.paused or not self._mla_weights_valid:
            raise RuntimeError("CPU engine serving is paused or invalid")
        return self.reference.logits(tokens, positions, head)


class GlooMLAReceiver:
    def __init__(self, donor, rank, fault=None, release=None, data_group=None):
        self.donor, self.rank, self.fault, self.release = donor, rank, fault, release
        self.data_group = data_group

    def receive_weights(self, *, on_bucket_received):
        params = [(n, p) for n, p in self.donor.named_parameters() if p.requires_grad]
        for index, (name, parameter) in enumerate(params):
            if index == 1 and self.rank == 1:
                if self.fault == "exit":
                    os._exit(0)  # Deliberate child-process crash, supervised by parent.
                if self.fault == "stall":
                    assert self.release.wait(timeout=40), (
                        "Parent did not release stalled receiver"
                    )
                    raise RuntimeError("injected stalled receiver cancellation")
                if self.fault == "interrupt":
                    raise RuntimeError("injected mid-stream disconnect")
            tensor = (
                parameter.detach().clone()
                if self.rank == 0
                else torch.empty_like(parameter)
            )
            dist.broadcast(tensor, src=0, group=self.data_group)
            if not (
                self.fault == "missing" and self.rank == 1 and index == len(params) - 1
            ):
                alias = "module.draft_model." + MLA_WEIGHT_NAMES.get(name, name)
                on_bucket_received([(alias, tensor)], _is_last=index == len(params) - 1)
            tensor.zero_()  # Reuse the actual transport buffer immediately.


def _inputs():
    return (
        torch.randn(1, 4, 8),
        torch.arange(4)[None],
        torch.tensor([[1, 15]]),
        torch.tensor([[4, 5]]),
        torch.randn(16, 8),
    )


def _numerical_worker(rank, port, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=45):
        for shape in ("tiny", "glm_zero_rope"):
            torch.manual_seed(113)
            engine = CPUMLAEngine(shape)
            a, b = deepcopy(engine.draft), deepcopy(engine.draft)
            with torch.no_grad():
                for p in b.parameters():
                    if p.requires_grad:
                        p.add_(torch.randn_like(p) * 0.02)
            features, context_positions, tokens, positions, head = _inputs()
            engine.reference.append_context([features], context_positions)
            pointers = [(id(p), p.data_ptr(), p.stride()) for p in engine.parameters()]
            derived = {
                n: (id(t), t.data_ptr()) for n, t in engine.reference.derived.items()
            }
            for revision, donor in enumerate((a, b, a), 1):
                engine.paused = True
                engine.events.append("pause")
                with pytest.raises(RuntimeError, match="paused"):
                    engine(tokens, positions, head)
                report = receive_mla_weight_update(
                    engine,
                    GlooMLAReceiver(donor, rank),
                    revision,
                    synchronize=lambda: None,
                    invalidate_cache=engine.invalidate,
                    agree=gloo_revision_agreement,
                    expected_base_revision=revision - 1,
                )
                assert report["revision"] == revision
                assert engine.reference.cache == []
                assert engine._mla_weights_valid and engine.paused
                # Publisher waits for every worker before authorizing resume.
                receipts = [None, None]
                dist.all_gather_object(receipts, engine._mla_weight_revision)
                assert receipts == [revision, revision]
                engine.paused = False
                engine.events.append("resume")
                with pytest.raises(RuntimeError, match="Rebuild committed context"):
                    engine(tokens, positions, head)
                engine.reference.append_context([features], context_positions)
                expected = DSparkMLAReference(donor)
                expected.append_context([features], context_positions)
                hidden = engine.reference.forward_block(tokens, positions)
                expected_hidden = expected.forward_block(tokens, positions)
                torch.testing.assert_close(
                    engine(tokens, positions, head),
                    expected.logits(tokens, positions, head),
                    rtol=1e-5,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    engine.draft.predict_confidence(hidden, prev_token_ids=tokens),
                    donor.predict_confidence(expected_hidden, prev_token_ids=tokens),
                    rtol=1e-5,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    engine.draft.state_dict(), donor.state_dict(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    engine.reference.derived, expected.derived, rtol=0, atol=0
                )
                assert pointers == [
                    (id(p), p.data_ptr(), p.stride()) for p in engine.parameters()
                ]
                assert derived == {
                    n: (id(t), t.data_ptr())
                    for n, t in engine.reference.derived.items()
                }
                assert engine.events[-4:] == ["pause", "refresh", "cache", "resume"]
        results.put((rank, "two shapes, three revisions matched cold reload"))


def _fault_worker(rank, port, results, case, release):
    # Separate groups prevent the failure vote from being mistaken for a data
    # collective when one receiver stops midway through the tensor stream.
    # Keep rendezvous independent of the intentionally short transfer timeout.
    # Windows process startup/import skew must not be treated as a lost bucket.
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=45):
        data = dist.new_group(backend="gloo", timeout=timedelta(seconds=4))
        control = dist.new_group(backend="gloo", timeout=timedelta(seconds=8))
        torch.manual_seed(114)
        engine = CPUMLAEngine("tiny")
        engine.reference.append_context([torch.randn(1, 4, 8)], torch.arange(4)[None])
        donor = deepcopy(engine.draft)
        with torch.no_grad():
            for p in donor.parameters():
                if p.requires_grad:
                    p.add_(0.02)
        engine.paused = True
        started = time.monotonic()
        try:
            with pytest.raises((RuntimeError, ValueError)) as error:
                receive_mla_weight_update(
                    engine,
                    GlooMLAReceiver(donor, rank, case, release, data),
                    1,
                    synchronize=lambda: None,
                    invalidate_cache=engine.invalidate,
                    agree=lambda rev, base, ok: gloo_revision_agreement(
                        rev, base, ok, group=control
                    ),
                )
            elapsed = time.monotonic() - started
            assert elapsed < 30, f"Unbounded update wait: {elapsed}"
            assert engine.paused and not engine._mla_weights_valid
            assert getattr(engine, "_mla_weight_revision", 0) == 0
            with pytest.raises(RuntimeError, match="paused or invalid"):
                engine(torch.tensor([[1]]), torch.tensor([[4]]), torch.randn(16, 8))
            results.put((rank, str(error.value), elapsed))
            if case != "missing":
                # Timed-out Gloo groups are not reusable. On Windows their
                # native teardown can itself abort; emulate worker recreation
                # by flushing the verified result and exiting this child.
                results.close()
                results.join_thread()
                os._exit(0)
        finally:
            dist.destroy_process_group(control)
            dist.destroy_process_group(data)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_real_mla_two_rank_streaming_matches_cold_reload():
    rows = collect_gloo_workers(
        _numerical_worker,
        lambda rank, port, results: (rank, port, results),
        timeout=100,
    )
    assert len(rows) == 2


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("case", ["missing", "interrupt", "exit", "stall"])
def test_real_mla_receiver_failure_is_bounded_and_never_resumes(case):
    context = multiprocessing.get_context("spawn")
    results, release = context.Queue(), context.Event()
    try:
        with gloo_workers(
            context,
            _fault_worker,
            lambda rank, port: (rank, port, results, case, release),
            release=release,
        ) as processes:
            first = results.get(timeout=80)
            assert first[2] < 30
            release.set()
            if case == "exit":
                assert first[0] == 0
            else:
                second = results.get(timeout=35)
                assert {first[0], second[0]} == {0, 1}
            join_workers(processes, timeout=10)
    finally:
        results.close()
