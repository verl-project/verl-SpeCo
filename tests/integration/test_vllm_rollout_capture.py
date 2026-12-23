# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""CPU contracts for vLLM's opt-in rollout hidden-state bridge."""

import asyncio
import sys
from types import SimpleNamespace as NS

import pytest
torch = pytest.importorskip("torch")

from verl_speco.integration import vllm_rollout_capture as capture  # noqa: E402
from verl_speco.trainer.scheduler import (  # noqa: E402
    DrafterCollectionContext,
    DrafterCollectionSource,
    DrafterScheduleConfig,
    DrafterScheduler,
)


def test_tp_nonleader_does_not_access_requests_or_export(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tp_group=lambda: NS(rank_in_group=1))
    )
    runner = NS(vllm_config=NS(parallel_config=NS(tensor_parallel_size=2)))
    capture.capture_sampled_rows(runner, None, None)


def test_tp_leader_rejects_sharded_hidden(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tp_group=lambda: NS(rank_in_group=0))
    )
    runner, state = runner_and_state([plan()], [2], [[1, 2]], [0])
    runner.vllm_config = NS(parallel_config=NS(tensor_parallel_size=2))
    runner.model_config.hf_config.hidden_size = 4
    with pytest.raises(RuntimeError, match="full-width"):
        capture.capture_sampled_rows(runner, state, None)


def test_tp_configuration_allowed():
    capture.validate_config(
        {
            "enable": True,
            "enable_drafter_training": True,
            "training": {capture.CAPTURE_FLAG: True},
        },
        {"tensor_model_parallel_size": 2, "enable_prefix_caching": False},
        {"async_scheduling": False},
    )


@pytest.mark.parametrize("tp,dp,dcp", [(2, 1, 1), (1, 2, 1), (2, 2, 1), (2, 1, 2)])
def test_tp_leader_exports_full_hidden_once(directory, monkeypatch, tp, dp, dcp):
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tp_group=lambda: NS(rank_in_group=0))
    )
    p = plan(end=3)
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[3]], [0])
    runner.vllm_config = NS(
        parallel_config=NS(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            decode_context_parallel_size=dcp,
        )
    )
    runner.model_config.hf_config.hidden_size = 2
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[4]]))
    )
    sample = capture.load_sample(p, [1, 2, 3], [4])
    assert sample["hidden_states"].shape == (1, 1, 6)
    assert sample["hidden_positions"].tolist() == [[2]]


@pytest.mark.parametrize("shared", [False, True])
def test_cross_host_export_requires_shared_root(directory, monkeypatch, shared):
    monkeypatch.delenv("SPECO_CAPTURE_EXPORT_ROOT", raising=False)
    if shared:
        monkeypatch.setenv("SPECO_CAPTURE_EXPORT_ROOT", str(directory))
    p = plan(
        end=3,
        export_host="another-host",
        shared_export=shared,
        export_root=str(directory.resolve()),
    )
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[3]], [0])
    sampler = NS(sampled_token_ids=torch.tensor([[4]]))
    if not shared:
        with pytest.raises(RuntimeError, match="shared filesystem"):
            capture.capture_sampled_rows(runner, state, sampler)
    else:
        capture.capture_sampled_rows(runner, state, sampler)
        assert capture.load_sample(p, [1, 2, 3], [4]) is not None


def test_export_root_mismatch_fails_before_write(directory):
    p = plan(export_root="/wrong/shared/root")
    runner, state = runner_and_state([p], [2], [[3]], [0])
    with pytest.raises(RuntimeError, match="roots do not match"):
        capture.capture_sampled_rows(runner, state, None)


@pytest.mark.parametrize(
    "key", ["pipeline_model_parallel_size", "prefill_context_parallel_size"]
)
def test_unsupported_sharding_rejected_at_configuration(key):
    with pytest.raises(ValueError, match=key):
        capture.validate_config(
            {
                "enable": True,
                "enable_drafter_training": True,
                "training": {capture.CAPTURE_FLAG: True},
            },
            {key: 2, "enable_prefix_caching": False},
            {"async_scheduling": False},
        )


@pytest.fixture
def directory(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "capture_root", lambda: tmp_path)
    yield tmp_path
    if capture._EXPORT_QUEUE is not None:
        capture._EXPORT_QUEUE.close()
        capture._EXPORT_QUEUE = None


def plan(**overrides):
    return {
        "start": 2,
        "end": 6,
        "min_rows": 1,
        "sample_id": "a" * 32,
        "layout": "eagle3_aux_plus_last",
        "global_step": 1,
        "replica_rank": 0,
        **overrides,
    }


def test_rollout_export_has_explicit_staging_limits(directory):
    queue = capture.export_queue()
    assert queue.max_bytes == 512 << 20
    assert queue.max_pending == 256


def runner_and_state(plans, starts, inputs, drafts):
    requests = [f"r{i}" for i in range(len(plans))]
    offsets = [0]
    for item in inputs:
        offsets.append(offsets[-1] + len(item))
    hidden = torch.arange(offsets[-1] * 2, dtype=torch.float32).reshape(-1, 2)
    runner = NS(
        input_batch=NS(
            req_ids=requests, vocab_size=100, num_computed_tokens_cpu=starts
        ),
        requests={
            rid: NS(
                sampling_params=NS(extra_args={capture.CAPTURE_KEY: p} if p else {})
            )
            for rid, p in zip(requests, plans)
        },
        query_start_loc=NS(np=offsets),
        input_ids=NS(gpu=torch.tensor(sum(inputs, []))),
        use_async_scheduling=False,
        model_config=NS(hf_config=NS(num_hidden_layers=8)),
        _get_eagle3_aux_layers_from_config=lambda: (1, 3),
    )
    state = NS(
        hidden_states=hidden + 200,
        aux_hidden_states=[hidden, hidden + 100],
        scheduler_output=NS(
            num_scheduled_tokens={r: len(v) for r, v in zip(requests, inputs)},
            scheduled_spec_decode_tokens={r: [0] * n for r, n in zip(requests, drafts)},
        ),
    )
    return runner, state


def glm_loop_runner(p):
    runner, state = runner_and_state([p], [2], [[3, 4]], [1])
    runner.model_config.hf_config = NS(
        model_type="glm_loop",
        text_config=NS(
            model_type="glm_loop_text",
            hidden_size=2,
            num_hidden_layers=78,
            loop_prelude_layers=26,
            loop_layers=28,
            loop_cycles=2,
            loop_coda_layers=24,
        ),
    )
    runner.vllm_config = NS(parallel_config=NS(data_parallel_size=2))
    ids = (82, 88, 94, 100, 106)
    runner._get_eagle3_aux_layers_from_config = lambda: ids
    state.aux_hidden_states = [torch.full_like(state.hidden_states, i) for i in ids]
    return runner, state


@pytest.mark.parametrize("v2", [False, True])
def test_glm_loop_rollout_preserves_raw_final_context(directory, monkeypatch, v2):
    from verl_speco.integration.vllm_rollout_capture_v2 import capture_v2_rows

    server = NS(global_steps=1, replica_rank=0, config=NS(response_length=2))
    drafter = {
        "speculative_algorithm": "DFLASH2",
        "training": {
            capture.CAPTURE_FLAG: True,
            "dflash2_target_layer_ids": [81, 87, 93, 99, 105],
            "collect_interval_steps": 1,
            "hidden_state_window_tokens_per_sample": 2,
            "hidden_state_window_min_rows": 1,
        },
    }

    async def generate(prompt_ids, sampling_params, request_id):
        p = sampling_params["extra_args"][capture.CAPTURE_KEY]
        assert p["expected_aux_layer_ids"] == [82, 88, 94, 100, 106]
        runner, state = glm_loop_runner(p)
        sampler = NS(sampled_token_ids=torch.tensor([[4, 5]]))
        if v2:
            monkeypatch.setitem(
                sys.modules,
                "vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils",
                NS(
                    get_eagle3_aux_layers_from_config=lambda _: runner._get_eagle3_aux_layers_from_config()
                ),
            )
            runner.vllm_config.scheduler_config = NS(async_scheduling=False)
            runner._speco_capture_plans = {"r0": p}
            runner.vocab_size = 100
            runner.speculative_config = NS()
            state.input_batch = NS(
                req_ids=["r0"],
                num_draft_tokens_per_req=[1],
                num_computed_tokens_np=[2],
                query_start_loc_np=[0, 2],
                num_scheduled_tokens=[2],
                input_ids=runner.input_ids.gpu,
            )
            capture_v2_rows(
                runner, state, (sampler, torch.tensor([2]), torch.tensor([0]))
            )
        else:
            capture.capture_sampled_rows(runner, state, sampler)
        return NS(token_ids=[4, 5], stop_reason="completed", extra_fields={})

    output = asyncio.run(
        capture.generate_with_capture(
            server, generate, ([1, 2, 3], {"max_tokens": 2}, "r0"), {}, drafter
        )
    )
    sample = output.extra_fields["drafter_sample"]
    assert sample["hidden_states_layout"] == "dflash_aux"
    assert sample["hidden_layer_ids"] == [82, 88, 94, 100, 106]
    expected = torch.tensor([82, 88, 94, 100, 106]).repeat_interleave(2)
    assert torch.equal(sample["hidden_states"], expected.expand(1, 2, 10))


def test_glm_loop_rejects_incorrect_final_features(directory):
    p = plan(layout="dflash_aux", expected_aux_layer_ids=[82, 88, 94, 100, 106])
    runner, state = glm_loop_runner(p)
    runner._get_eagle3_aux_layers_from_config = lambda: [82, 88, 94, 100, 107]
    with pytest.raises(ValueError, match="depth 106"):
        capture.capture_sampled_rows(runner, state, None)
    runner._get_eagle3_aux_layers_from_config = lambda: [82, 88, 94, 100]
    with pytest.raises(RuntimeError, match="metadata"):
        capture.capture_sampled_rows(runner, state, None)
    state.aux_hidden_states.pop()
    with pytest.raises(RuntimeError, match="expected"):
        capture.capture_sampled_rows(runner, state, None)
    runner, state = glm_loop_runner(p)
    state.aux_hidden_states[-1] = state.hidden_states
    with pytest.raises(RuntimeError, match="pre-norm"):
        capture.capture_sampled_rows(runner, state, None)
    runner.model_config.hf_config = NS(num_hidden_layers=106, hidden_size=2)
    with pytest.raises(ValueError, match="depth 106"):
        capture.capture_sampled_rows(runner, state, None)


def open_plan(p):
    path = capture.plan_directory(p)
    path.mkdir()
    (path / "live").touch()


@pytest.mark.parametrize(
    "count,expected",
    [(1, 1), (2, 2), (4, 4)],
)
def test_rejection_rows(count, expected):
    assert capture.confirmed_row_count(4, 3, count) == expected


def test_chunked_prefill_rows_are_inputs():
    assert capture.confirmed_row_count(12, 0, 0) == 12


def test_partial_acceptance_and_buffer_ownership(directory):
    p = plan(end=4)
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[3, 4, 99, 98]], [3])
    expected = torch.cat(
        [h[:2] for h in state.aux_hidden_states] + [state.hidden_states[:2]], -1
    ).clone()
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[4, 5, -1, -1]]))
    )
    for h in state.aux_hidden_states + [state.hidden_states]:
        h.fill_(-999)
    result = capture.load_sample(p, [1, 2, 3], [4, 5])
    assert torch.equal(result["hidden_states"][0], expected)
    assert result["hidden_positions"].tolist() == [[2, 3]]
    assert result["hidden_layer_ids"] == [1, 3]
    capture.cleanup(p)
    assert not capture.plan_directory(p).exists()


def test_published_reference_window_is_not_recaptured(directory, monkeypatch):
    p = plan(end=3, window_store=True)
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[3]], [0])
    state.hidden_states = state.hidden_states.bfloat16()
    state.aux_hidden_states = [tensor.bfloat16() for tensor in state.aux_hidden_states]
    sampler = NS(sampled_token_ids=torch.tensor([[4]]))
    capture.capture_sampled_rows(runner, state, sampler)
    root = capture.plan_directory(p)
    from verl_speco.producer.feature_export import wait_for_exports

    wait_for_exports(root)
    assert (root / "window.ready").exists()
    monkeypatch.setattr(
        capture.export_queue(),
        "reserve",
        lambda _: pytest.fail("recaptured published window"),
    )
    state.aux_hidden_states[0].fill_(-999)
    capture.capture_sampled_rows(runner, state, sampler)


def test_mixed_requests_do_not_cross_rows(directory):
    first, second = (
        plan(end=3),
        plan(sample_id="b" * 32, start=4, end=5, layout="dflash_aux"),
    )
    for p in (first, second):
        open_plan(p)
    runner, state = runner_and_state(
        [first, None, second], [2, 0, 4], [[3], [90, 91], [5]], [0, 0, 0]
    )
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[4], [92], [6]]))
    )
    a = capture.load_sample(first, [1, 2, 3], [4])
    b = capture.load_sample(second, [1, 2, 3, 4, 5], [6])
    assert a["hidden_states"].shape == (1, 1, 6)
    assert b["hidden_states"].shape == (1, 1, 4)
    assert b["hidden_states"][0, 0, 0] == state.aux_hidden_states[0][3, 0]


def test_stop_truncation_excludes_extra_verified_rows(directory):
    p = plan()
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[3, 4, 5, 6]], [3])
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[4, 5, 6, 7]]))
    )
    sample = capture.load_sample(p, [1, 2, 3], [4])
    assert sample["hidden_positions"].tolist() == [[2]]


def test_missing_or_wrong_tokens_fail_closed(directory):
    p = plan(end=4)
    open_plan(p)
    with pytest.raises(RuntimeError, match="missing rows"):
        capture.load_sample(p, [1, 2, 3], [4, 5])
    runner, state = runner_and_state([p], [2], [[3, 99]], [0])
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[5]]))
    )
    with pytest.raises(RuntimeError, match="token alignment"):
        capture.load_sample(p, [1, 2, 3], [4, 5])


def test_cancelled_request_does_not_write(directory):
    p = plan()
    runner, state = runner_and_state([p], [2], [[3]], [0])
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[4]]))
    )
    assert list(directory.iterdir()) == []


def test_window_minimum_and_determinism():
    training = {
        "hidden_state_window_mode": "random",
        "hidden_state_window_tokens_per_sample": 4,
    }
    kwargs = dict(
        prompt_len=3, max_tokens=10, request_id="r", global_step=5, replica_rank=0
    )
    a, b = capture.make_plan(training, **kwargs), capture.make_plan(training, **kwargs)
    assert (a["start"], a["end"]) == (b["start"], b["end"])
    assert 2 <= a["start"] < a["end"] <= 12
    assert a["sample_id"] != b["sample_id"]


def test_inactive_window_does_not_access_sampler_or_hidden(directory):
    p = plan(start=100, end=104)
    runner, state = runner_and_state([p], [2], [[3, 4]], [1])
    state.aux_hidden_states = None
    capture.capture_sampled_rows(runner, state, object())
    assert list(directory.iterdir()) == []


def test_short_response_skips_pending_exports(directory, monkeypatch):
    from verl_speco.producer import feature_export

    p = plan(end=6, min_rows=4)
    open_plan(p)
    (capture.plan_directory(p) / "unfinished.pending").touch()

    def unexpected_wait(*args):
        pytest.fail("A short response must not wait for export")

    monkeypatch.setattr(feature_export, "wait_for_exports", unexpected_wait)
    assert capture.load_sample(p, [1, 2, 3], [4, 5]) is None


def test_capacity_exhaustion_discards_whole_sample(directory):
    from verl_speco.producer.feature_export import FeatureExportQueue

    capture._EXPORT_QUEUE = FeatureExportQueue(max_bytes=1)
    p = plan(end=4)
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[3, 4]], [1])
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[4, 5]]))
    )
    assert (capture.plan_directory(p) / "skipped").exists()
    assert capture.load_sample(p, [1, 2, 3], [4, 5]) is None


@pytest.mark.parametrize(
    "engine",
    [
        {"speculative_config": {"method": "extract_hidden_states"}},
        {"kv_transfer_config": {"kv_connector": "ExampleHiddenStatesConnector"}},
    ],
)
def test_connector_extractor_conflicts_are_rejected(engine):
    with pytest.raises(ValueError, match="cannot use"):
        capture.validate_config({"training": {capture.CAPTURE_FLAG: True}}, {}, engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_cuda_copy_survives_immediate_graph_buffer_reuse(directory):
    import threading
    from verl_speco.producer.feature_export import FeatureExportQueue

    gate = threading.Event()

    class GatedQueue(FeatureExportQueue):
        def submit_reserved(self, directory, payload, *, size, wait, owners):
            def delayed():
                assert gate.wait(10)
                wait()

            super().submit_reserved(
                directory, payload, size=size, wait=delayed, owners=owners
            )

    capture._EXPORT_QUEUE = GatedQueue()
    p = plan(end=4)
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[3, 4, 99]], [2])
    expected = torch.cat(
        [h[:2] for h in state.aux_hidden_states] + [state.hidden_states[:2]], -1
    )
    state.hidden_states = state.hidden_states.cuda()
    state.aux_hidden_states = [h.cuda() for h in state.aux_hidden_states]
    runner.input_ids.gpu = runner.input_ids.gpu.cuda()
    try:
        capture.capture_sampled_rows(
            runner,
            state,
            NS(sampled_token_ids=torch.tensor([[4, 5, -1]], device="cuda")),
        )
        # No synchronize before overwrite: this reproduces graph/proposer reuse.
        for h in state.aux_hidden_states + [state.hidden_states]:
            h.fill_(-999)
        assert list(capture.plan_directory(p).glob("*.pending"))
        assert not list(capture.plan_directory(p).glob("*.pt"))
    finally:
        gate.set()
    sample = capture.load_sample(p, [1, 2, 3], [4, 5])
    assert torch.equal(sample["hidden_states"][0], expected)


def test_configuration_is_explicit_and_exclusive():
    drafter = {
        "enable": True,
        "enable_drafter_training": True,
        "speculative_algorithm": "EAGLE3",
        "training": {capture.CAPTURE_FLAG: True},
    }
    capture.validate_config(
        drafter, {"enable_prefix_caching": False}, {"async_scheduling": False}
    )
    with pytest.raises(ValueError, match="async_scheduling"):
        capture.validate_config(drafter, {"enable_prefix_caching": False}, {})
    with pytest.raises(ValueError, match="prefix"):
        capture.validate_config(drafter, {}, {"async_scheduling": False})
    drafter["training"]["collect_hidden_states_from_old_logprob"] = True
    with pytest.raises(ValueError, match="exclusive"):
        capture.validate_config(drafter, {}, {})


def test_vllm_source_uses_shared_scheduler_and_routing():
    scheduler = DrafterScheduler()
    source = DrafterCollectionSource.VLLM
    decision = scheduler.plan_collection(
        DrafterCollectionContext(
            global_step=5, source=source, drafter_enabled=True, source_enabled=True
        ),
        DrafterScheduleConfig.from_mapping({"collect_interval_steps": 5}),
    )
    assert decision.collect
    assert decision.metrics()["drafter/collection_plan_source"] == 4
    payload = scheduler.prepare_collection_payload(
        source=source,
        samples=[{"replica_rank": 1}],
        owner_count=2,
        dispatch_bucket_count=2,
        raw_samples=1,
        collection_id=decision.collection_id,
    )
    assert not payload.buckets[0]
    assert payload.buckets[1] == [{"replica_rank": 1}]


@pytest.mark.parametrize("serving_step", [4, 5])
def test_frontend_collects_once_without_replay(directory, serving_step):
    calls = []
    server = NS(global_steps=serving_step, replica_rank=0, config=NS(response_length=4))
    drafter = {
        "speculative_algorithm": "EAGLE3",
        "training": {
            capture.CAPTURE_FLAG: True,
            "collect_interval_steps": 5,
            "hidden_state_window_tokens_per_sample": 2,
            "hidden_state_window_min_rows": 1,
        },
    }

    async def generate(prompt_ids, sampling_params, request_id):
        calls.append(request_id)
        p = sampling_params["extra_args"][capture.CAPTURE_KEY]
        runner, state = runner_and_state([p], [2], [[3, 4]], [1])
        capture.capture_sampled_rows(
            runner, state, NS(sampled_token_ids=torch.tensor([[4, 5]]))
        )
        return NS(token_ids=[4, 5], stop_reason="completed", extra_fields={})

    original = {"max_tokens": 2}
    output = asyncio.run(
        capture.generate_with_capture(
            server, generate, ([1, 2, 3], original, "r"), {}, drafter, collection_step=5
        )
    )
    assert calls == ["r"]
    assert output.extra_fields["drafter_sample"]["hidden_positions"].tolist() == [
        [2, 3]
    ]
    assert original == {"max_tokens": 2}
    assert list(directory.iterdir()) == []


@pytest.mark.parametrize("chunk_limit", [0, 1 << 20])
def test_capacity_fallback_chunk_handoff(directory, monkeypatch, chunk_limit):
    from verl_speco.integration import rollout_reference as references

    monkeypatch.setenv("SPECO_REFERENCE_MAX_BYTES", "65536")
    monkeypatch.setenv("SPECO_REFERENCE_SAMPLE_BYTES", "65536")
    monkeypatch.setenv("SPECO_REFERENCE_CHUNK_MAX_BYTES", str(chunk_limit))
    occupied = references._reserve({})
    assert occupied is not None
    server = NS(global_steps=1, replica_rank=0, config=NS(response_length=2))
    training = {
        capture.CAPTURE_FLAG: True,
        "collect_interval_steps": 1,
        "vllm_capture_reference": True,
        "hidden_state_window_tokens_per_sample": 2,
        "hidden_state_window_min_rows": 1,
    }

    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
    )

    layout = resolve_drafter_hidden_states_layout("EAGLE3", training)
    server._speco_window_widths = {layout: 8}

    async def generate(prompt_ids, sampling_params, request_id):
        p = sampling_params["extra_args"][capture.CAPTURE_KEY]
        assert p["reference_capacity_fallback"]
        runner, state = runner_and_state([p], [2], [[3, 4]], [1])
        capture.capture_sampled_rows(
            runner, state, NS(sampled_token_ids=torch.tensor([[4, 5]]))
        )
        return NS(token_ids=[4, 5], stop_reason="completed", extra_fields={})

    output = asyncio.run(
        capture.generate_with_capture(
            server,
            generate,
            ([1, 2, 3], {"max_tokens": 2}, "request"),
            {},
            {"speculative_algorithm": "EAGLE3", "training": training},
        )
    )
    sample = output.extra_fields["drafter_sample"]
    if chunk_limit:
        handle = sample
        assert handle["budget"]["chunks"]
        prefetch = references.ReferencePrefetcher()
        try:
            assert prefetch.submit(handle)
            sample = prefetch.take(handle)
        finally:
            prefetch.close()
        references.begin_collection([handle])
        references.finish_collection([handle], collected=True)
        references.acknowledge(handle)
        assert not capture.plan_directory(handle["plan"]).exists()
        assert not list((directory / ".reference-chunk-budget").rglob("*.reservation"))
    assert sample["request_id"] == "request" and sample["target_version"] == 1
    assert sample["_speco_reference_capacity_fallback"]
    assert sample["hidden_positions"].tolist() == [[2, 3]]
    references._release({"budget": occupied})


@pytest.mark.parametrize("strict", [False, True])
def test_frontend_conflicting_replay_preserves_generation(
    directory, monkeypatch, strict
):
    monkeypatch.setenv("SPECO_CAPTURE_VERIFY_TRANSPORT", "1" if strict else "0")
    server = NS(global_steps=5, replica_rank=0, config=NS(response_length=2))
    drafter = {"speculative_algorithm": "EAGLE3", "training": {
        capture.CAPTURE_FLAG: True, "collect_interval_steps": 5,
        "hidden_state_window_tokens_per_sample": 2, "hidden_state_window_min_rows": 1}}

    async def generate(prompt_ids, sampling_params, request_id):
        p = sampling_params["extra_args"][capture.CAPTURE_KEY]
        for offset in (0, 1):
            runner, state = runner_and_state([p], [2], [[3, 4]], [1])
            state.aux_hidden_states[0].add_(offset)
            capture.capture_sampled_rows(runner, state, NS(sampled_token_ids=torch.tensor([[4, 5]])))
        return NS(token_ids=[4, 5], stop_reason="completed", extra_fields={})

    call = capture.generate_with_capture(server, generate, ([1, 2, 3], {"max_tokens": 2}, "r"), {}, drafter)
    if strict:
        with pytest.raises(capture.CaptureReplayConflict, match="expected_token=3"):
            asyncio.run(call)
    else:
        result = asyncio.run(call)
        assert result.token_ids == [4, 5]
        assert result.extra_fields["_speco_capture_skipped_replay_conflict"] == 1
        assert "drafter_sample" not in result.extra_fields
    assert list(directory.iterdir()) == []


def test_frontend_failure_cleans_up(directory):
    server = NS(global_steps=5, replica_rank=0, config=NS(response_length=2))
    drafter = {
        "speculative_algorithm": "EAGLE3",
        "training": {capture.CAPTURE_FLAG: True, "hidden_state_window_min_rows": 1},
    }

    async def generate(prompt_ids, sampling_params, request_id):
        raise RuntimeError("engine failed")

    with pytest.raises(RuntimeError, match="engine failed"):
        asyncio.run(
            capture.generate_with_capture(server, generate, ([1], {}, "r"), {}, drafter)
        )
    assert list(directory.iterdir()) == []


@pytest.mark.parametrize(
    "version,method,glm_loop",
    [
        ("0.22.0", "eagle3", False),
        ("0.23.0", "dspark", False),
        ("0.24.0", "dspark", False),
        ("0.25.0", "dflash", False),
        ("0.28.0", "dflash", True),
    ],
)
def test_real_hook_order_preserves_sampler_and_proposer(
    directory, monkeypatch, version, method, glm_loop
):
    import importlib.metadata
    import sys
    import types

    p = plan(end=4)
    open_plan(p)
    fake, state = runner_and_state([p], [2], [[3, 4, 99]], [2])
    if glm_loop:
        p["layout"] = "dflash_aux"
        fake, state = glm_loop_runner(p)
    order = []

    class FakeRunner:
        def __init__(self):
            self.__dict__.update(fake.__dict__)
            self.execute_model_state = state
            self.device = NS(type="cuda")
            self.supports_mm_inputs = glm_loop
            self.use_aux_hidden_state_outputs = True
            self.vllm_config = NS(
                speculative_config=NS(method=method),
                model_config=self.model_config,
                parallel_config=NS(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                    data_parallel_size=1,
                    use_ubatching=False,
                ),
                cache_config=NS(enable_prefix_caching=False),
            )

        def _sample(self, logits, metadata):
            order.append("sample")
            return NS(sampled_token_ids=torch.tensor([[4, 5, -1]]))

        def sample_tokens(self):
            self.execute_model_state = None
            result = self._sample(None, None)
            order.append("propose")
            for hidden in state.aux_hidden_states + [state.hidden_states]:
                hidden.fill_(-999)
            return result

    module = types.ModuleType("vllm.v1.worker.gpu_model_runner")
    module.GPUModelRunner = FakeRunner
    for name in ("vllm", "vllm.v1", "vllm.v1.worker"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: version)
    capture.install_runner_capture()
    capture.install_runner_capture()  # installation is idempotent
    runner = FakeRunner()
    result = runner.sample_tokens()
    assert result.sampled_token_ids.tolist() == [[4, 5, -1]]
    assert order == ["sample", "propose"]
    assert runner._speco_capture_state is None
    sample = capture.load_sample(p, [1, 2, 3], [4, 5])
    assert torch.all(sample["hidden_states"] >= 0)
    if glm_loop:
        assert torch.all(sample["hidden_states"][..., -2:] == 106)

    incompatible = FakeRunner()
    incompatible.execute_model_state = NS(hidden_states=state.hidden_states)
    with pytest.raises(RuntimeError, match="capture execution state"):
        incompatible.sample_tokens()

    def fail_export(*args):
        raise OSError("storage full")

    monkeypatch.setattr(capture, "capture_sampled_rows", fail_export)
    # A failed feature export does not change sampler/proposer behavior or
    # crash unrelated requests, but the frontend must not train on partial data.
    another = FakeRunner()
    assert another.sample_tokens().sampled_token_ids.tolist() == [[4, 5, -1]]
    assert order == ["sample", "propose", "sample", "propose"]
    with pytest.raises(RuntimeError, match="export failure"):
        capture.load_sample(p, [1, 2, 3], [4, 5])


@pytest.mark.parametrize("algorithm", ["DSPARK", "DOMINO", "EAGLE3", "DFLASH"])
def test_capture_config_does_not_gate_algorithm_names(algorithm):
    capture.validate_config(
        {
            "enable": True,
            "enable_drafter_training": True,
            "speculative_algorithm": algorithm,
            "training": {capture.CAPTURE_FLAG: True},
        },
        {"enable_prefix_caching": False},
        {"async_scheduling": False},
    )


@pytest.mark.parametrize("gpu_filter", ["0", "1"])
def test_v2_adapter_uses_native_acceptance_counts(directory, monkeypatch, gpu_filter):
    monkeypatch.setenv("SPECO_CAPTURE_GPU_FILTER", gpu_filter)
    import sys
    import types
    from verl_speco.integration.vllm_rollout_capture_v2 import capture_v2_rows

    module = types.ModuleType("vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils")
    module.get_eagle3_aux_layers_from_config = lambda _: (1, 3)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    p = plan(end=5)
    open_plan(p)
    old, state = runner_and_state([p], [2], [[3, 4, 99]], [2])
    batch = NS(
        req_ids=["r0"],
        num_draft_tokens_per_req=[0],
        num_computed_tokens_np=[2],
        query_start_loc_np=[0, 3],
        num_scheduled_tokens=[3],
        input_ids=old.input_ids.gpu,
    )
    state.input_batch = batch
    runner = NS(
        vocab_size=100,
        model_config=old.model_config,
        speculative_config=NS(),
        model=NS(),
        vllm_config=NS(scheduler_config=NS(async_scheduling=False)),
        _speco_capture_plans={"r0": p},
    )
    # Padding is deliberately in-vocabulary: only the native count is correct.
    result = (
        NS(sampled_token_ids=torch.tensor([[4, 5, 0]])),
        torch.tensor([2]),
        torch.tensor([1]),
    )
    capture_v2_rows(runner, state, result)
    from verl_speco.producer.feature_export import wait_for_exports

    wait_for_exports(capture.plan_directory(p))
    chunks = list(capture.plan_directory(p).glob("*.pt"))
    assert len(chunks) == 1
    assert torch.load(chunks[0], weights_only=True)["positions"].tolist() == [2, 3]
    (capture.plan_directory(p) / "skipped").write_text("replay_conflict")
    capture_v2_rows(runner, state, result)
    assert not runner._speco_capture_plans
    assert list(capture.plan_directory(p).glob("*.pt")) == chunks


@pytest.mark.parametrize("terminal", ["window.ready", "skipped", "error"])
def test_v2_retires_terminal_reference_after_window(directory, terminal):
    from verl_speco.integration.vllm_rollout_capture_v2 import capture_v2_rows

    p = dict(plan(end=4), window_store=True)
    open_plan(p)
    runner = NS(_speco_capture_plans={"r": p})
    state = NS(input_batch=NS(req_ids=["r"], num_computed_tokens_np=[4], num_scheduled_tokens=[1]))
    capture_v2_rows(runner, state, None)
    assert runner._speco_capture_plans == {"r": p}
    (capture.plan_directory(p) / terminal).touch()
    capture_v2_rows(runner, state, None)
    assert not runner._speco_capture_plans


def test_final_request_score_is_attached_before_idle_event(monkeypatch):
    from verl_speco.integration import rollout_idle_events

    events = []

    def emit(name, sample, **kwargs):
        events.append(dict(sample))
        return True

    monkeypatch.setattr(rollout_idle_events, "emit_rollout_drafter_sample", emit)
    sample = {
        "hidden_source": "vllm_rollout",
        "_speco_sample_id": "s",
        "global_step": 2,
        "replica_rank": 0,
        "hidden_states": torch.zeros(1, 2, 3),
    }
    output = NS(
        extra_fields={
            "drafter_sample": sample,
            "_verl_request_mean_accept_len": 2.5,
            "_speco_drafter_revision_min": 1,
            "_speco_drafter_revision_max": 1,
        }
    )
    capture.finalize_rollout_sample(output, {})
    capture.finalize_rollout_sample(output, {})
    assert len(events) == 1
    assert events[0]["_verl_accept_len"] == 2.5
    assert events[0]["_verl_hard_score"] == -2.5
    assert events[0]["_speco_drafter_revision_min"] == 1


@pytest.mark.parametrize(
    "scheduled,drafts,accepted,lo,hi",
    [
        (8, 4, 1, 0, 8),
        (8, 4, 3, 2, 8),
        (8, 4, 5, 0, 8),
        (8, 0, 1, 1, 6),
        (8, 4, 0, 6, 8),
    ],
)
def test_device_acceptance_compaction_matches_cpu_filter(
    scheduled, drafts, accepted, lo, hi
):
    import torch
    from verl_speco.integration.vllm_rollout_capture import (
        filter_accepted_snapshot,
        confirmed_row_count,
    )

    hidden = torch.arange((hi - lo) * 3).reshape(hi - lo, 3)
    tokens = torch.arange(lo, hi)
    actual_h, actual_t = filter_accepted_snapshot(
        hidden,
        tokens,
        lo=lo,
        start=0,
        scheduled=scheduled,
        drafts=drafts,
        accepted=torch.tensor(accepted),
    )
    expected = tokens < confirmed_row_count(scheduled, drafts, accepted)
    assert torch.equal(actual_h, hidden[expected])
    assert torch.equal(actual_t, tokens[expected])

@pytest.mark.parametrize(
    "factor, expected",
    [(1, [True, True, False, False]), (2, [True, True, True, False])],
)
def test_interleaved_collection_steps_share_original_step_budget(
    directory, factor, expected
):
    server = NS(global_steps=4, replica_rank=0, config=NS(response_length=4))
    training = {
        capture.CAPTURE_FLAG: True,
        "collect_interval_steps": 2,
        "max_collect_samples_per_step_per_replica": 1,
        "hidden_state_window_tokens_per_sample": 2,
        "hidden_state_window_min_rows": 1,
    }
    admitted = []

    async def generate(prompt_ids, sampling_params, request_id):
        admitted.append(capture.CAPTURE_KEY in sampling_params.get("extra_args", {}))
        return NS(token_ids=[], stop_reason="aborted", extra_fields={})

    training["vllm_capture_attempt_multiplier"] = factor
    for index, step in enumerate([2, 4, 2, 2]):
        asyncio.run(
            capture.generate_with_capture(
                server,
                generate,
                ([1, 2, 3], {"max_tokens": 2}, str(index)),
                {},
                {"speculative_algorithm": "EAGLE3", "training": training},
                collection_step=step,
            )
        )
    assert admitted == expected


@pytest.mark.parametrize("rank", [0, 1])
def test_v2_only_registers_plans_on_tp_writer(monkeypatch, rank):
    from verl_speco.integration.vllm_rollout_capture_v2 import install_v2_capture

    class Runner:
        def add_requests(self, output):
            return output

        _remove_request = sample_tokens = sample = add_requests

    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", NS(GPUModelRunner=Runner))
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: NS(rank_in_group=rank)))
    install_v2_capture()
    runner = Runner()
    runner.vllm_config = NS(parallel_config=NS(tensor_parallel_size=2))
    plan = {"start": 2, "end": 4}
    output = NS(scheduled_new_reqs=[NS(req_id="r", sampling_params=NS(extra_args={capture.CAPTURE_KEY: plan}))])
    assert runner.add_requests(output) is output
    assert runner._speco_capture_plans == ({"r": plan} if rank == 0 else {})


@pytest.mark.parametrize("profile_every", ["0", "1"])
def test_v2_capture_failure_preserves_sample(directory, monkeypatch, profile_every):
    from verl_speco.integration import vllm_rollout_capture_v2 as v2

    class Runner:
        def sample(self, output):
            return output

        add_requests = _remove_request = sample_tokens = sample

    def fail(*args):
        raise RuntimeError("capture failed")

    monkeypatch.setenv("SPECO_CAPTURE_V2_REPORT_EVERY", profile_every)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", NS(GPUModelRunner=Runner))
    monkeypatch.setattr(v2, "capture_v2_rows", fail)
    monkeypatch.setattr(capture, "plan_directory", lambda plan: directory)
    v2.install_v2_capture()
    runner = Runner()
    runner._speco_capture_v2_state = NS(input_batch=NS(req_ids=["r"]))
    runner._speco_capture_plans = {"r": {"sample_id": "sample"}}
    output = object()
    assert runner.sample(output) is output
    assert (directory / "error").exists()


@pytest.mark.parametrize("oversized", [False, True])
def test_first_reference_uses_worker_width(directory, monkeypatch, oversized):
    from verl_speco.integration import rollout_reference as refs
    from verl_speco.producer.feature_export import wait_for_exports

    monkeypatch.setenv("SPECO_REFERENCE_SAMPLE_BYTES", "4096" if oversized else "65536")
    monkeypatch.setenv("SPECO_REFERENCE_MAX_BYTES", "65536")
    monkeypatch.setenv("SPECO_REFERENCE_CHUNK_MAX_BYTES", str(1 << 20))
    server = NS(global_steps=1, replica_rank=0, config=NS(response_length=2))
    training = {
        capture.CAPTURE_FLAG: True,
        "collect_interval_steps": 1,
        "vllm_capture_reference": True,
        "hidden_state_window_tokens_per_sample": 2,
        "hidden_state_window_min_rows": 1,
    }

    async def generate(prompt_ids, sampling_params, request_id):
        p = dict(sampling_params["extra_args"][capture.CAPTURE_KEY])
        assert p["window_store"]
        runner, state = runner_and_state([p], [2], [[3, 4]], [1])
        state.hidden_states = state.hidden_states.bfloat16()
        state.aux_hidden_states = [h.bfloat16() for h in state.aux_hidden_states]
        capture.capture_sampled_rows(
            runner, state, NS(sampled_token_ids=torch.tensor([[4, 5]]))
        )
        wait_for_exports(capture.plan_directory(p))
        return NS(token_ids=[4, 5], stop_reason="completed", extra_fields={})

    output = asyncio.run(
        capture.generate_with_capture(
            server,
            generate,
            ([1, 2, 3], {"max_tokens": 2}, "request"),
            {},
            {"speculative_algorithm": "EAGLE3", "training": training},
        )
    )
    handle = output.extra_fields["drafter_sample"]
    assert bool(handle["budget"].get("chunks")) == oversized
    sample = refs.resolve_for_training(handle)
    assert sample["hidden_positions"].tolist() == [[2, 3]]
    assert (
        server._speco_window_widths[handle["plan"]["layout"]]
        == sample["hidden_states"].shape[-1]
    )
    refs.begin_collection([handle])
    refs.finish_collection([handle], collected=True)
    refs.acknowledge(handle)
    assert not list(directory.rglob("*.reservation"))


@pytest.mark.parametrize(
    "explicit,byte_limit,reason",
    [(False, 200, None), (True, 200, "export_pending"), (False, 100, "export_bytes")],
)
def test_window_group_capacity(directory, monkeypatch, explicit, byte_limit, reason):
    from verl_speco.integration.rollout_reference import committed_reference_metrics

    monkeypatch.setenv("SPECO_CAPTURE_PACK_CHUNKS", "1")
    if explicit:
        monkeypatch.setenv("SPECO_CAPTURE_EXPORT_MAX_PENDING", "1")
    else:
        monkeypatch.delenv("SPECO_CAPTURE_EXPORT_MAX_PENDING", raising=False)
    queue = capture.export_queue()
    queue.max_pending = 1
    queue.max_bytes = byte_limit
    plans = [plan(end=3, window_store=True, sample_id=c * 32) for c in "ab"]
    for item in plans:
        open_plan(item)
    runner, state = runner_and_state(plans, [2, 2], [[3], [3]], [0, 0])
    state.hidden_states = state.hidden_states.bfloat16()
    state.aux_hidden_states = [h.bfloat16() for h in state.aux_hidden_states]
    capture.capture_sampled_rows(
        runner, state, NS(sampled_token_ids=torch.tensor([[4], [4]]))
    )
    queue.close()
    assert queue._pending == queue._bytes == 0
    assert (capture.plan_directory(plans[0]) / "window.ready").exists()
    second = capture.plan_directory(plans[1])
    if reason is None:
        assert (second / "window.ready").exists()
    else:
        assert (second / "skipped").read_text() == reason
        ref = {"kind": "speco_rollout_reference_v1", "plan": plans[1]}
        _, metrics = committed_reference_metrics(None, {}, [ref])
        assert metrics[f"drafter/rollout_rejected_{reason}"] == 1

@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_shared_window_copy_preserves_positions_and_graph_ownership(
    directory, monkeypatch, gap, device
):
    from collections import Counter
    from verl_speco.producer.rollout_window_store import load_window

    monkeypatch.setenv("SPECO_CAPTURE_VERIFY_TRANSPORT", "1")
    monkeypatch.delenv("SPECO_CAPTURE_GPU_FILTER", raising=False)
    plans = [
        plan(end=5, window_store=True),
        plan(start=3, end=5, window_store=True, sample_id="b" * 32),
    ]
    for p in plans:
        open_plan(p)
    # The second request starts before its window in the sparse case.
    runner, state = runner_and_state(
        plans,
        [2, 2 if gap else 3],
        [[11, 12, 13], [99, 21, 22] if gap else [21, 22]],
        [2, 1],
    )
    runner._speco_capture_costs = Counter()
    layers = [
        h.to(device=device, dtype=torch.bfloat16)
        for h in [*state.aux_hidden_states, state.hidden_states]
    ]
    state.aux_hidden_states, state.hidden_states = layers[:-1], layers[-1]
    runner.input_ids.gpu = runner.input_ids.gpu.to(device)
    expected = torch.cat(layers, dim=-1).cpu()
    rejected = torch.tensor([0, 0], device=device)
    capture.capture_sampled_rows(runner, state, NS(speco_num_rejected=rejected))
    for layer in layers:
        layer.fill_(-1)
    runner.input_ids.gpu.zero_()
    rejected.fill_(99)
    queue = capture.export_queue()
    queue.close()
    assert queue._bytes == queue._pending == 0
    assert runner._speco_capture_costs["copy_groups"] == 1
    assert runner._speco_capture_costs["grouped_fragments"] == 2
    for p, tokens, rows in zip(
        plans, [[11, 12, 13], [21, 22]], [expected[:3], expected[-2:]]
    ):
        sample, _ = load_window(capture.plan_directory(p))
        assert sample["token_ids"].tolist() == tokens
        assert sample["positions"].tolist() == list(range(p["start"], p["end"]))
        assert torch.equal(sample["hidden_states"], rows)


def test_shared_copy_filters_each_request_and_releases_on_sibling_error(
    directory, monkeypatch
):
    from verl_speco.producer import rollout_window_store

    seen = {}

    def record(path, payload, plan):
        seen[plan["sample_id"]] = payload["token_ids"].tolist()
        if plan["sample_id"].startswith("a"):
            raise RuntimeError("injected writer failure")

    monkeypatch.setattr(rollout_window_store, "write_window", record)
    monkeypatch.delenv("SPECO_CAPTURE_GPU_FILTER", raising=False)
    plans = [plan(window_store=True, sample_id=c * 32) for c in "abc"]
    for p in plans:
        open_plan(p)
    runner, state = runner_and_state(
        plans, [2] * 3, [[1, 2, 3], [4, 5], [6, 7]], [2, 1, 1]
    )
    queue = capture.export_queue()
    queue.count_window_groups = False
    capture.capture_sampled_rows(
        runner, state, NS(speco_num_rejected=torch.tensor([2, 0, 2]))
    )
    queue.close()
    assert seen == {"a" * 32: [1], "b" * 32: [4, 5]}
    assert (capture.plan_directory(plans[0]) / "error").exists()
    assert not list(directory.rglob("*.pending"))
    assert queue._bytes == queue._pending == 0


def test_shared_copy_rolls_back_failed_submission(directory, monkeypatch):
    plans = [plan(window_store=True, sample_id=c * 32) for c in "ab"]
    for p in plans:
        open_plan(p)
    runner, state = runner_and_state(plans, [2, 2], [[1], [2]], [0, 0])
    queue = capture.export_queue()

    def fail(*args):
        raise RuntimeError("injected submit failure")

    monkeypatch.setattr(queue._executor, "submit", fail)
    with pytest.raises(RuntimeError, match="injected submit failure"):
        capture.capture_sampled_rows(
            runner, state, NS(speco_num_rejected=torch.zeros(2))
        )
    assert not list(directory.rglob("*.pending"))
    assert queue._bytes == queue._pending == 0


def test_failed_window_refunds_once_and_keeps_attempt_totals(directory):
    budget = capture._StepBudget()
    budget.reserve(directory, 5)
    budget.published.add(directory)
    marker = directory / "last.pending"
    marker.touch()
    budget.refresh()
    assert budget.samples == 1
    (directory / "skipped").write_text("export_bytes")
    marker.unlink()
    budget.refresh()
    budget.finish(directory, True)
    assert (budget.samples, budget.rows) == (0, 0)
    assert (budget.attempts, budget.attempted_rows) == (1, 5)


def test_active_window_wins_last_slot(directory, monkeypatch):
    monkeypatch.setenv("SPECO_CAPTURE_EXPORT_MAX_PENDING", "1")
    plans = [plan(end=3, window_store=True, sample_id=c * 32) for c in "ab"]
    for p in plans:
        open_plan(p)
    runner, state = runner_and_state(plans, [2, 2], [[1], [2]], [0, 0])
    runner._speco_active_windows = {"r1"}
    state.hidden_states = state.hidden_states.half()
    state.aux_hidden_states = [h.half() for h in state.aux_hidden_states]
    capture.capture_sampled_rows(runner, state, NS(speco_num_rejected=torch.zeros(2)))
    queue = capture.export_queue()
    queue.close()
    assert (
        capture.plan_directory(plans[0]) / "skipped"
    ).read_text() == "export_pending"
    assert (capture.plan_directory(plans[1]) / "window.ready").exists()
    metrics = queue.resource_metrics()
    assert metrics["export_peak_pending"] == 1
    assert metrics["export_bytes_inflight"] == 0
    assert metrics["shared_groups_total"] == 1


def test_failed_group_does_not_invalidate_next_group(directory, monkeypatch):
    plans = [plan(end=3, window_store=True, sample_id=c * 32) for c in "abcde"]
    for p in plans:
        open_plan(p)
    runner, state = runner_and_state(plans, [2] * 5, [[1]] * 5, [0] * 5)
    runner._speco_isolate_capture_errors = True
    runner._speco_capture_plans = dict(zip(runner.input_batch.req_ids, plans))
    state.hidden_states = state.hidden_states.half()
    state.aux_hidden_states = [h.half() for h in state.aux_hidden_states]
    queue = capture.export_queue()
    submit = queue.submit_shared_windows

    def fail_first(entries, **kwargs):
        if len(entries) == 4:
            raise OSError("injected group failure")
        submit(entries, **kwargs)

    monkeypatch.setattr(queue, "submit_shared_windows", fail_first)
    capture.capture_sampled_rows(runner, state, NS(speco_num_rejected=torch.zeros(5)))
    queue.close()
    assert all((capture.plan_directory(p) / "error").exists() for p in plans[:4])
    assert (capture.plan_directory(plans[-1]) / "window.ready").exists()
    assert set(runner._speco_capture_plans) == {"r4"}
    assert queue._bytes == queue._pending == 0


def test_ready_window_frees_active_slot_but_keeps_sample_charge(directory):
    budget = capture._StepBudget()
    budget.reserve(directory, 8)
    (directory / "window.ready").touch()
    budget.refresh()
    assert budget.active_count == 0
    assert (budget.samples, budget.rows) == (1, 8)
    budget.finish(directory, True)
    assert (budget.active_count, budget.samples, budget.rows) == (0, 0, 0)


def test_sparse_capture_combines_adjacent_runs_without_gap_tokens(
    directory, monkeypatch
):
    from collections import Counter
    from verl_speco.producer.rollout_window_store import load_window

    monkeypatch.delenv("SPECO_CAPTURE_GPU_FILTER", raising=False)
    plans = [plan(end=3, window_store=True, sample_id=c * 32) for c in "abc"]
    for p in plans:
        open_plan(p)
    runner, state = runner_and_state(
        [plans[0], plans[1], None, plans[2]], [2] * 4, [[1], [2], [99], [3]], [0] * 4
    )
    runner._speco_capture_costs = Counter()
    state.hidden_states = state.hidden_states.half()
    state.aux_hidden_states = [h.half() for h in state.aux_hidden_states]
    capture.capture_sampled_rows(runner, state, NS(speco_num_rejected=torch.zeros(4)))
    capture.export_queue().close()
    assert runner._speco_capture_costs["sparse_copy_groups"] == 1
    assert runner._speco_capture_costs["snapshot_runs"] == 2
    for token, p in enumerate(plans, 1):
        sample, _ = load_window(capture.plan_directory(p))
        assert sample["token_ids"].tolist() == [token]


def test_v2_invalid_plan_isolated_before_selection(directory):
    from verl_speco.integration.vllm_rollout_capture_v2 import capture_v2_rows

    bad = plan()
    good = plan(sample_id="b" * 32, start=10, end=12)
    for item in (bad, good):
        open_plan(item)
    del bad["end"]
    runner = NS(_speco_capture_plans={"bad": bad, "good": good})
    batch = NS(
        req_ids=["bad", "good"],
        num_computed_tokens_np=[0, 0],
        num_scheduled_tokens=[1, 1],
    )
    capture_v2_rows(runner, NS(input_batch=batch), None)
    assert runner._speco_capture_plans == {"good": good}
    assert (capture.plan_directory(bad) / "error").exists()
    assert not (capture.plan_directory(good) / "error").exists()

def test_gpu_window_accumulator_preserves_accepted_rows_and_flags_replay(directory):
    p = plan(end=5, window_store=True)
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[11, 12, 13]], [2])
    state.aux_hidden_states = [layer.half() for layer in state.aux_hidden_states]
    state.hidden_states = state.hidden_states.half()
    item = next(capture._candidate_rows(
        runner, state, [(0, "r0", p)], capture.export_queue(), [1, 3]
    ))
    window = capture._GpuCaptureWindow(item, [1, 3], 1024)
    window.add(item, torch.tensor(1))
    assert window.coverage.tolist() == [True, True, False]
    assert window.tokens[:2].tolist() == [11, 12]
    expected = torch.cat([*state.aux_hidden_states, state.hidden_states], dim=-1)
    assert torch.equal(window.hidden[:2], expected[:2])
    window.add(item, torch.tensor(0))
    assert window.coverage.all() and not window.conflict
    state.aux_hidden_states[0][0, 0] += 1
    window.add(item, torch.tensor(0))
    assert window.conflict

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_window_flush_publishes_one_window(directory, monkeypatch):
    from collections import Counter

    from verl_speco.producer.rollout_window_store import load_window

    monkeypatch.delenv("SPECO_CAPTURE_GPU_FILTER", raising=False)
    monkeypatch.delenv("SPECO_CAPTURE_VERIFY_TRANSPORT", raising=False)
    p = plan(end=5, window_store=True, gpu_window_max_bytes=1 << 20)
    open_plan(p)
    runner, state = runner_and_state([p], [2], [[11, 12, 13]], [2])
    state.aux_hidden_states = [layer.to(device="cuda", dtype=torch.bfloat16)
                               for layer in state.aux_hidden_states]
    state.hidden_states = state.hidden_states.to(device="cuda", dtype=torch.bfloat16)
    runner.input_ids.gpu = runner.input_ids.gpu.cuda()
    runner._speco_gpu_window_owner = runner
    runner._speco_gpu_windows = {}
    runner._speco_gpu_window_fallback = set()
    runner._speco_gpu_window_copies = []
    runner._speco_gpu_window_peak = 0
    runner._speco_capture_costs = Counter()
    expected = torch.cat([*state.aux_hidden_states, state.hidden_states], dim=-1).cpu()
    capture.capture_sampled_rows(
        runner, state, NS(speco_num_rejected=torch.zeros(1, device="cuda", dtype=torch.int32))
    )
    assert not (capture.plan_directory(p) / "window.ready").exists()
    capture.flush_gpu_capture_window(runner, "r0")
    queue = capture.export_queue()
    queue.close()
    result, _ = load_window(capture.plan_directory(p))
    assert result["token_ids"].tolist() == [11, 12, 13]
    assert torch.equal(result["hidden_states"], expected)
    assert runner._speco_capture_costs["gpu_window_exports"] == 1
    assert not list(directory.rglob("*.pending"))
    assert queue._bytes == queue._pending == 0


def test_gpu_window_flush_marks_failure_before_releasing_pending(
    directory, monkeypatch
):
    p = plan(window_store=True)
    open_plan(p)
    path = capture.plan_directory(p)
    queue = capture.export_queue()
    marker = queue._retain_window_marker(path)
    runner = NS(
        _speco_gpu_windows={"r0": NS(directory=path, plan=p, marker=marker)},
        _speco_gpu_window_fallback=set(),
        _speco_capture_plans={"r0": p},
    )
    release = queue._release_window_marker

    def fail(*args):
        raise OSError("injected export failure")

    def assert_terminal(marker):
        assert marker.exists()
        assert (path / "error").exists()
        release(marker)

    monkeypatch.setattr(capture, "_flush_gpu_capture_window", fail)
    monkeypatch.setattr(queue, "_release_window_marker", assert_terminal)
    with pytest.raises(OSError, match="injected export failure"):
        capture.flush_gpu_capture_window(runner, "r0")
    assert not marker.exists()
    assert not runner._speco_gpu_windows
    assert not runner._speco_capture_plans


def test_gpu_window_over_export_hard_limit_uses_fragment_path(directory, monkeypatch):
    monkeypatch.delenv("SPECO_CAPTURE_GPU_FILTER", raising=False)
    monkeypatch.delenv("SPECO_CAPTURE_VERIFY_TRANSPORT", raising=False)
    p = plan(window_store=True, gpu_window_max_bytes=1 << 20)
    open_plan(p)
    path = capture.plan_directory(p)
    queue = capture.export_queue()
    queue.max_bytes = 64
    layer = NS(
        device=NS(type="cuda"),
        dtype=torch.float16,
        shape=(4, 8),
        element_size=lambda: 2,
    )
    owner = NS(
        _speco_gpu_windows={},
        _speco_gpu_window_fallback=set(),
        _speco_gpu_window_copies=[],
    )
    runner = NS(_speco_gpu_window_owner=owner)
    item = NS(
        request_id="r0",
        plan=p,
        lo=p["start"],
        layers=[layer],
        tokens=torch.ones(4, dtype=torch.int32),
    )

    def unexpected(*args):
        pytest.fail("oversized window allocated GPU staging")

    monkeypatch.setattr(capture, "_GpuCaptureWindow", unexpected)
    assert not capture._stage_gpu_window(runner, item, NS(speco_num_rejected=[0]), [1])
    assert owner._speco_gpu_window_fallback == {"r0"}
    assert not list(path.glob("*.pending"))
    assert queue._bytes == queue._pending == 0

@pytest.mark.parametrize("failure", [OSError("io unavailable"), TimeoutError("export timeout")])
def test_frontend_keeps_successful_generation_after_export_failure(directory, monkeypatch, failure):
    server = NS(global_steps=1, replica_rank=0, config=NS(response_length=2))
    training = {
        capture.CAPTURE_FLAG: True,
        "collect_interval_steps": 1,
        "hidden_state_window_tokens_per_sample": 2,
        "hidden_state_window_min_rows": 1,
    }
    monkeypatch.delenv("SPECO_CAPTURE_VERIFY_TRANSPORT", raising=False)

    async def generate(prompt_ids, sampling_params, request_id):
        return NS(token_ids=[4, 5], stop_reason="completed", extra_fields={})

    def fail(*args):
        raise failure

    monkeypatch.setattr(capture, "load_sample", fail)
    result = asyncio.run(capture.generate_with_capture(
        server, generate, ([1, 2, 3], {"max_tokens": 2}, "request"), {},
        {"speculative_algorithm": "EAGLE3", "training": training},
    ))
    assert result.token_ids == [4, 5]
    assert result.extra_fields == {"_speco_capture_skipped_export_error": 1}
    assert not list(directory.iterdir())


@pytest.mark.parametrize("rollout_dtype, engine_dtype", [("float32", "auto"), ("bfloat16", "float32")])
def test_reference_capture_rejects_unsupported_dtype(rollout_dtype, engine_dtype):
    with pytest.raises(ValueError, match="requires BF16 or FP16"):
        capture.validate_config(
            {"training": {capture.CAPTURE_FLAG: True, "vllm_capture_reference": True}},
            {"dtype": rollout_dtype},
            {"dtype": engine_dtype},
        )


@pytest.mark.parametrize("dtype", [torch.float32, "auto"])
def test_resolved_window_dtype_rejects_unsupported_values(dtype):
    with pytest.raises(ValueError, match="requires BF16 or FP16"):
        capture.validate_window_dtype(dtype)
