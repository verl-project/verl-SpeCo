# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Scheduler finalization contracts matching the NPU pause/sleep CI failure."""

import sys
from enum import Enum
from types import SimpleNamespace

import pytest

from verl_speco.integration import vllm_runtime as runtime
from verl_speco.integration.verify_trace import TRACE_KEY


class Status(Enum):
    RUNNING = 0
    FINISHED_ABORTED = 1
    FINISHED_ERROR = 2
    FINISHED_STOPPED = 3


@pytest.fixture(params=[False, True], ids=["legacy-return-none", "returned-requests"])
def scheduler_type(monkeypatch, request):
    returns_requests = request.param

    class Scheduler:
        num_spec_tokens = 3
        num_sampled_tokens_per_step = 1

        def __init__(self):
            self.requests = {}
            self.finish_inputs = []
            self.finished_req_ids = set()

        def finish_requests(self, request_ids, finished_status):
            self.finish_inputs.append(request_ids)
            ids = list(self.requests) if request_ids is None else request_ids
            if isinstance(ids, str):
                ids = [ids]
            finished = []
            for rid in ids:
                req = self.requests.get(rid)
                if req is None or req.is_finished():
                    continue
                req.status = finished_status
                finished.append(self.requests.pop(rid))
                self.finished_req_ids.add(rid)
            return finished if returns_requests else None

        def make_spec_decoding_stats(self, stats, drafts, accepted, invalid, rid):
            return stats

        def update_from_output(self, scheduled, output):
            if hasattr(self, "pending_outputs"):
                return self.pending_outputs
            req = self.requests["active"]
            tokens = output.sampled_token_ids[0] if output.sampled_token_ids else []
            if tokens:
                self.make_spec_decoding_stats(None, 3, len(tokens) - 1, 0, "active")
                req._output_token_ids.extend(tokens)
            if output.status is not None:
                self.finish_requests(["active"], output.status)
            return {
                0: SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            request_id="active",
                            new_token_ids=tokens,
                            finish_reason=output.status,
                            trace_headers=req.trace_headers,
                        )
                    ]
                )
            }

        def schedule(self):
            ids = self.finished_req_ids
            self.finished_req_ids = set()
            return SimpleNamespace(finished_req_ids=ids)

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.sched.scheduler",
        SimpleNamespace(Scheduler=Scheduler),
    )
    # No frontend is needed to exercise scheduler -> EngineCoreOutput transport.
    monkeypatch.setitem(
        sys.modules, "vllm.v1.engine.output_processor", SimpleNamespace()
    )
    assert runtime.patch_vllm_request_acceptance_stats()
    return Scheduler


def add_request(scheduler, rid):
    req = SimpleNamespace(
        request_id=rid,
        status=Status.RUNNING,
        trace_headers={"existing": "kept"},
        prompt_token_ids=[1, 2],
        _output_token_ids=[],
    )
    req.is_finished = lambda: req.status is not Status.RUNNING
    scheduler.requests[rid] = req
    return req


def summary(output):
    return runtime._decode_vllm_request_stats_trace_header(
        output.trace_headers[runtime.SPECO_VLLM_REQUEST_STATS_TRACE_HEADER]
    )


def configure_capture(monkeypatch, capture):
    monkeypatch.setattr(
        runtime,
        "_load_env_drafter_config",
        lambda: {
            "speculative_algorithm": "DFLASH",
            "training": {"drafter_opd": {"capture_verify_trace": capture}},
        },
    )


@pytest.mark.parametrize("capture", [False, True])
def test_pause_generation_abort_finishes_all_and_preserves_terminal_stats(
    scheduler_type, monkeypatch, capture
):
    configure_capture(monkeypatch, capture)
    scheduler = scheduler_type()
    requests = [add_request(scheduler, rid) for rid in ["active", "waiting"]]
    for req in requests:
        scheduler.make_spec_decoding_stats(None, 3, 1, 0, req.request_id)

    class EngineCore:
        def pause_generation(self, mode):
            assert mode == "abort"
            # The exact call in the failing NPU vLLM core.py stack.
            scheduler.finish_requests(None, Status.FINISHED_ABORTED)
            return [
                SimpleNamespace(trace_headers=req.trace_headers) for req in requests
            ]

    outputs = EngineCore().pause_generation(mode="abort")
    assert scheduler.finish_inputs == [None]
    assert not scheduler.requests
    assert not runtime._speco_vllm_request_stats_store(scheduler)
    for output in outputs:
        assert summary(output)["verify_rounds"] == 1
        assert summary(output)["draft_tokens"] == 3
        assert summary(output)["accepted_tokens"] == 1
        assert output.trace_headers["existing"] == "kept"
    # Repeated pause and subsequent cache release must be harmless.
    scheduler.finish_requests(None, Status.FINISHED_ABORTED)
    scheduler.schedule()
    assert not runtime._speco_vllm_request_stats_store(scheduler)
    assert scheduler._speco_vllm_request_completion_counter == 2
    add_request(scheduler, "active")
    scheduler.make_spec_decoding_stats(None, 2, 0, 0, "active")
    assert (
        runtime._speco_vllm_request_stats_store(scheduler)["active"]["verify_rounds"]
        == 1
    )


@pytest.mark.parametrize(
    "status", [Status.FINISHED_ERROR, Status.FINISHED_STOPPED, Status.FINISHED_ABORTED]
)
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize(
    "last_tokens", [[], [5, 6, 7]], ids=["no-worker-row", "last-verify-step"]
)
def test_internal_finish_retains_full_terminal_counters_and_trace(
    scheduler_type, monkeypatch, status, capture, last_tokens
):
    configure_capture(monkeypatch, capture)
    scheduler = scheduler_type()
    add_request(scheduler, "active")
    add_request(scheduler, "other")
    scheduler.make_spec_decoding_stats(None, 2, 0, 0, "other")
    scheduled = SimpleNamespace(
        num_scheduled_tokens={"active": 1},
        num_invalid_spec_tokens={},
        scheduled_spec_decode_tokens={"active": [0, 0, 0]},
    )
    scheduler.update_from_output(
        scheduled,
        SimpleNamespace(
            req_id_to_index={"active": 0},
            sampled_token_ids=[[3, 4]],
            status=None,
        ),
    )
    outputs = scheduler.update_from_output(
        scheduled,
        SimpleNamespace(
            req_id_to_index={"active": 0} if last_tokens else {},
            sampled_token_ids=[last_tokens] if last_tokens else [],
            status=status,
        ),
    )
    final = summary(outputs[0].outputs[0])
    assert final["verify_rounds"] == (2 if last_tokens else 1)
    assert final["draft_tokens"] == (6 if last_tokens else 3)
    assert final["accepted_tokens"] == (3 if last_tokens else 1)
    if capture:
        assert final[TRACE_KEY]["response_length"] == 2 + len(last_tokens)
        assert len(final[TRACE_KEY]["steps"]) == (2 if last_tokens else 1)
    assert set(runtime._speco_vllm_request_stats_store(scheduler)) == {"other"}
    scheduler.schedule()
    assert set(runtime._speco_vllm_request_stats_store(scheduler)) == {"other"}


@pytest.mark.parametrize("ids_kind", ["string", "iterator"])
def test_external_finish_only_cleans_completed_requests(
    scheduler_type, monkeypatch, ids_kind
):
    configure_capture(monkeypatch, False)
    scheduler = scheduler_type()
    req = add_request(scheduler, "active")
    add_request(scheduler, "other")
    for rid in scheduler.requests:
        scheduler.make_spec_decoding_stats(None, 3, 1, 0, rid)
    ids = "active" if ids_kind == "string" else iter(["active", "unknown"])
    result = scheduler.finish_requests(ids, Status.FINISHED_ERROR)
    assert result is None or result == [req]
    assert summary(req)["accepted_tokens"] == 1
    assert set(runtime._speco_vllm_request_stats_store(scheduler)) == {"other"}
    scheduler.finish_requests("active", Status.FINISHED_ERROR)
    assert set(runtime._speco_vllm_request_stats_store(scheduler)) == {"other"}


def test_update_failure_does_not_leave_finalization_deferred(
    scheduler_type, monkeypatch
):
    configure_capture(monkeypatch, False)
    scheduler = scheduler_type()
    # The original update raises before producing output. The scope must unwind
    # so a subsequent pause can still release evidence without another update.
    with pytest.raises(KeyError):
        scheduler.update_from_output(None, None)
    assert scheduler._speco_request_stats_update_depth == 0
    add_request(scheduler, "active")
    scheduler.make_spec_decoding_stats(None, 3, 1, 0, "active")
    scheduler.finish_requests(None, Status.FINISHED_ABORTED)
    assert not runtime._speco_vllm_request_stats_store(scheduler)


@pytest.mark.parametrize("ids_kind", ["all", "string", "iterator"])
@pytest.mark.parametrize("empty_store", [False, True], ids=["no-store", "empty-store"])
def test_empty_stats_finish_bypasses_snapshot_and_pop(
    scheduler_type, monkeypatch, ids_kind, empty_store
):
    class Requests(dict):
        iterations = 0

        def __iter__(self):
            self.iterations += 1
            return super().__iter__()

        def __getitem__(self, key):
            raise AssertionError("empty stats must not snapshot request objects")

    scheduler = scheduler_type()
    req = add_request(scheduler, "active")
    scheduler.requests = Requests(scheduler.requests)
    if empty_store:
        scheduler._speco_vllm_request_accept_stats = {}

    def no_pop(*args, **kwargs):
        raise AssertionError("empty stats must not run summary cleanup")

    monkeypatch.setattr(runtime, "_pop_vllm_request_stats_for_ids", no_pop)
    ids = (
        None
        if ids_kind == "all"
        else "active"
        if ids_kind == "string"
        else iter(["active"])
    )
    result = scheduler.finish_requests(ids, finished_status=Status.FINISHED_ABORTED)
    assert result is None or result == [req]
    assert not scheduler.requests
    assert scheduler.requests.iterations == int(ids_kind == "all")
    if ids_kind == "all":
        assert scheduler.finish_inputs == [None]


@pytest.mark.parametrize("ids_kind", ["all", "string", "iterator"])
@pytest.mark.parametrize("capture", [False, True])
def test_removed_request_stats_survive_repeated_finish_until_terminal_output(
    scheduler_type, monkeypatch, ids_kind, capture
):
    configure_capture(monkeypatch, capture)
    scheduler = scheduler_type()
    req = add_request(scheduler, "active")
    scheduled = SimpleNamespace(
        num_scheduled_tokens={"active": 1},
        num_invalid_spec_tokens={},
        scheduled_spec_decode_tokens={"active": [0, 0, 0]},
    )
    scheduler.update_from_output(
        scheduled,
        SimpleNamespace(
            req_id_to_index={"active": 0},
            sampled_token_ids=[[3, 4]],
            status=None,
        ),
    )
    # Removal alone is not evidence that the pending terminal output was sent.
    scheduler.requests.pop("active")
    scheduler.finished_req_ids.add("active")
    before = dict(runtime._speco_vllm_request_stats_store(scheduler)["active"])
    ids = (
        None
        if ids_kind == "all"
        else "active"
        if ids_kind == "string"
        else iter(["active"])
    )
    scheduler.finish_requests(ids, Status.FINISHED_ABORTED)
    assert runtime._speco_vllm_request_stats_store(scheduler)["active"] == before
    terminal = SimpleNamespace(
        request_id="active",
        new_token_ids=[],
        finish_reason=Status.FINISHED_ERROR,
        trace_headers=req.trace_headers,
    )
    scheduler.pending_outputs = {0: SimpleNamespace(outputs=[terminal])}
    scheduler.update_from_output(
        SimpleNamespace(num_scheduled_tokens={}),
        SimpleNamespace(req_id_to_index={}, sampled_token_ids=[]),
    )
    assert summary(terminal)["verify_rounds"] == 1
    assert summary(terminal)["accepted_tokens"] == 1
    if capture:
        assert summary(terminal)[TRACE_KEY]["response_length"] == 2
    assert not runtime._speco_vllm_request_stats_store(scheduler)
    scheduler.schedule()
    assert not runtime._speco_vllm_request_stats_store(scheduler)


def test_removed_request_stats_can_be_released_by_scheduler_signal(
    scheduler_type, monkeypatch
):
    configure_capture(monkeypatch, False)
    scheduler = scheduler_type()
    req = add_request(scheduler, "active")
    scheduler.make_spec_decoding_stats(None, 3, 1, 0, req.request_id)
    scheduler.requests.pop("active")
    scheduler.finished_req_ids.add("active")
    scheduler.finish_requests("active", Status.FINISHED_ABORTED)
    assert "active" in runtime._speco_vllm_request_stats_store(scheduler)
    output = scheduler.schedule()
    assert output._speco_vllm_request_accept_stats["active"]["accepted_tokens"] == 1
    assert not runtime._speco_vllm_request_stats_store(scheduler)
