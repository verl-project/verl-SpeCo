# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Draft counts with the make_spec_decoding_stats of vLLM 0.35 and of older versions."""

import sys
from types import SimpleNamespace

import pytest

from verl_speco.integration import vllm_runtime as runtime


class DraftCounts:
    """The part of vLLM's RequestSpecDecodeMetrics that SpeCo reads."""

    def __init__(self, num_spec_tokens):
        self.histogram = [0] * (num_spec_tokens + 1)
        self.num_draft_tokens = 0

    def observe(self, num_draft_tokens, num_accepted):
        self.histogram[num_accepted] += 1
        self.num_draft_tokens += num_draft_tokens


def install(monkeypatch, scheduler_type):
    for name, module in {
        "vllm.v1.core.sched.scheduler": SimpleNamespace(Scheduler=scheduler_type),
        "vllm.v1.engine.output_processor": SimpleNamespace(),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, "_load_env_drafter_config", dict)
    assert runtime.patch_vllm_spec_decode_acceptance_logging()
    assert runtime.patch_vllm_request_acceptance_stats()


@pytest.fixture
def scheduler_type(monkeypatch):
    class Scheduler:
        def __init__(self, level="none", num_spec_tokens=3):
            self.spec_decode_metrics_level = level
            self.num_spec_tokens = num_spec_tokens
            self.requests = {}

        def add_request(self, name):
            counts = None
            if self.spec_decode_metrics_level != "none":
                counts = DraftCounts(self.num_spec_tokens)
            self.requests[name] = SimpleNamespace(
                request_id=name, spec_decode_metrics=counts, trace_headers=None
            )

        def make_spec_decoding_stats(
            self,
            spec_decoding_stats,
            num_draft_tokens,
            num_accepted_tokens,
            num_verified_tokens,
        ):
            return spec_decoding_stats

        def finish_requests(self, request_ids, finished_status):
            return [self.requests.pop(name) for name in request_ids]

        def update_from_output(self, scheduler_output, model_runner_output):
            outputs = []
            for name, (drafted, accepted, reason) in model_runner_output.items():
                request = self.requests[name]
                if drafted is not None:
                    self.make_spec_decoding_stats(
                        None,
                        num_draft_tokens=drafted,
                        num_accepted_tokens=accepted,
                        num_verified_tokens=accepted,
                    )
                    if request.spec_decode_metrics is not None:
                        request.spec_decode_metrics.observe(drafted, accepted)
                if reason:
                    self.finish_requests([name], reason)
                outputs.append(
                    SimpleNamespace(
                        request_id=name,
                        new_token_ids=[0] * (accepted + 1),
                        finish_reason=reason,
                        spec_decode_metrics=(
                            request.spec_decode_metrics if reason else None
                        ),
                        trace_headers=None,
                    )
                )
            return {0: SimpleNamespace(outputs=outputs)}

    install(monkeypatch, Scheduler)
    return type("AsyncScheduler", (Scheduler,), {})


@pytest.fixture
def scheduler(scheduler_type):
    return scheduler_type()


def update(scheduler, **rows):
    """Run one step; a row holds the drafts, the accepted ones and the finish reason.

    ``None`` drafts mean no draft slots, zero means that the drafter left them empty.
    """
    for name in rows.keys() - scheduler.requests.keys():
        scheduler.add_request(name)
    return scheduler.update_from_output(None, rows)[0].outputs


def counts(carrier):
    header = carrier.trace_headers[runtime.SPECO_VLLM_REQUEST_STATS_TRACE_HEADER]
    summary = runtime._decode_vllm_request_stats_trace_header(header)
    return [
        summary[key] for key in ("verify_rounds", "draft_tokens", "accepted_tokens")
    ]


def test_finished_counts(scheduler):
    update(scheduler, first=(3, 1, None), second=(3, 3, None))
    finished, running, rejected, empty, prefill = update(
        scheduler,
        first=(2, 2, "length"),
        second=(3, 0, None),
        third=(3, 0, "length"),
        fourth=(0, 0, "length"),
        fifth=(None, 0, "length"),
    )
    assert counts(finished) == [2, 5, 3]
    assert counts(running) == [2, 6, 3]
    assert counts(rejected) == [1, 3, 0]
    assert counts(empty) == [1, 0, 0]
    assert prefill.trace_headers is None
    assert set(runtime._speco_vllm_request_stats_store(scheduler)) == {"second"}


def test_aborted_counts(scheduler):
    update(scheduler, first=(3, 1, None), second=(3, 0, None))
    (aborted,) = scheduler.finish_requests(["first"], "abort")
    assert counts(aborted) == [1, 3, 1]


@pytest.mark.parametrize(
    "level,num_spec_tokens,expected",
    [("none", 3, "summary"), ("none", 0, "none"), ("detailed", 3, "detailed")],
)
def test_counter_level(scheduler_type, level, num_spec_tokens, expected):
    scheduler = scheduler_type(level=level, num_spec_tokens=num_spec_tokens)
    assert scheduler.spec_decode_metrics_level == expected


def test_second_install(monkeypatch, scheduler_type):
    (patched,) = scheduler_type.__bases__
    state = dict(vars(patched))
    install(monkeypatch, patched)
    assert vars(patched) == state


@pytest.mark.parametrize("switch", ["collect_stats", "log_stats"])
@pytest.mark.parametrize("enabled", [False, True])
def test_log_switch(scheduler, switch, enabled):
    lines = []
    setattr(scheduler, switch, enabled)
    scheduler._speco_spec_decode_logger = SimpleNamespace(
        info=lambda *line: lines.append(line)
    )
    update(scheduler, first=(0, 0, None), second=(3, 2, None))
    assert [line[1] for line in lines] == [3.0] * enabled


def test_positional_arguments(scheduler):
    scheduler.make_spec_decoding_stats(None, 3, 2, 3)
    assert scheduler._speco_spec_decode_total_draft_tokens == 3
    scheduler.make_spec_decoding_stats(
        None, num_draft_tokens=3, num_accepted_tokens=2, num_verified_tokens=3
    )
    assert scheduler._speco_spec_decode_total_draft_tokens == 6


def test_older_arguments(monkeypatch):
    class Scheduler:
        def make_spec_decoding_stats(
            self,
            spec_decoding_stats,
            num_draft_tokens,
            num_accepted_tokens,
            num_invalid_spec_tokens,
            request_id,
        ):
            return spec_decoding_stats, num_draft_tokens, num_accepted_tokens

    for _ in range(2):
        install(monkeypatch, Scheduler)
    scheduler = Scheduler()
    returned = scheduler.make_spec_decoding_stats(
        "totals",
        num_draft_tokens=3,
        num_accepted_tokens=1,
        num_invalid_spec_tokens={"first": 1},
        request_id="first",
    )
    assert returned == ("totals", 3, 1)
    first = runtime._speco_vllm_request_stats_store(scheduler)["first"]
    assert (first["verify_rounds"], first["draft_tokens"]) == (1, 2)
    assert scheduler._speco_spec_decode_total_drafts == 1
    assert scheduler._speco_spec_decode_total_draft_tokens == 2
