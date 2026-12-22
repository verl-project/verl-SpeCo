# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Adapt V2 request indexing and native acceptance counts to feature export."""

import functools
import logging
import os
import time
from collections import Counter
from types import SimpleNamespace as NS


def verification_rows(batch, index, count):
    """Gather a static upper bound without reading a device scalar on the host.

    AV keeps the original schedule as an upper bound. Repeat the last real
    row for padding and include that padding in the invalid suffix length.
    Even a zero draft budget retains the request's base query.
    """
    import torch

    starts = batch.query_start_loc
    begin, end = starts[index], starts[index + 1]
    offsets = torch.arange(count, device=starts.device)
    return torch.minimum(begin + offsets, end - 1), count - (end - begin)


def _pack_verification_rows(batch, selected, final, aux, rejected):
    """Build host-addressable slices for the selected requests only."""
    import torch

    starts = [0] * (len(batch.req_ids) + 1)
    indices = []
    invalid = rejected.clone()
    for i, _, _ in selected:
        count = int(batch.num_scheduled_tokens[i])
        rows, padding = verification_rows(batch, i, count)
        starts[i + 1] = count
        indices.append(rows)
        invalid[i].add_(padding)
    for i in range(len(batch.req_ids)):
        starts[i + 1] += starts[i]
    rows = torch.cat(indices)

    def gather(tensor):
        if tensor.shape[0] < batch.num_tokens:
            raise RuntimeError("AV capture requires unsharded query rows")
        return tensor.index_select(0, rows)

    return (
        starts,
        gather(batch.input_ids),
        gather(final),
        [gather(x) for x in aux],
        invalid,
    )


def capture_v2_rows(runner, state, result):
    from verl_speco.integration.vllm_rollout_capture import (
        _fail_capture,
        capture_sampled_rows,
        capture_detail,
        discard_gpu_capture_window,
        flush_gpu_capture_window,
        plan_directory,
    )

    batch = state.input_batch
    plans = runner._speco_capture_plans
    # Skip adapter allocation when no live request intersects its capture window.
    selected = []
    for index, request_id in enumerate(batch.req_ids):
        plan = plans.get(request_id)
        if not plan:
            continue
        try:
            start = int(batch.num_computed_tokens_np[index])
            scheduled = int(batch.num_scheduled_tokens[index])
            end = int(plan["end"])
            if start >= end:
                flush_gpu_capture_window(runner, request_id)
                # The accepted prefix can be recomputed after preemption. Retire
                # only published immutable windows, and probe sparsely on long decodes.
                if (
                    plan.get("window_store")
                    and scheduled > 0
                    and (start == end or start // 128 != (start + scheduled) // 128)
                ):
                    directory = plan_directory(plan)
                    if any(
                        (directory / marker).is_file()
                        for marker in ("window.ready", "skipped", "error")
                    ):
                        del plans[request_id]
                continue
            if scheduled > 0 and start + scheduled > int(plan["start"]):
                selected.append((index, request_id, plan))
        except Exception:
            logging.getLogger(__name__).exception(
                "Invalid capture row request=%s", request_id
            )
            _fail_capture(runner, request_id, plan)
            discard_gpu_capture_window(runner, request_id)
    runner._speco_capture_affected = [request_id for _, request_id, _ in selected]
    if not selected:
        return
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        get_eagle3_aux_layers_from_config,
    )

    capture_detail(
        "v2_runner_sample requests=%s aux_layers=%s",
        len(batch.req_ids),
        len(state.aux_hidden_states or []),
    )
    sampler, num_sampled, num_rejected = result
    starts, tokens = batch.query_start_loc_np, batch.input_ids
    final, aux = state.hidden_states, state.aux_hidden_states
    if (
        getattr(runner, "adaptive_verification", None) is not None
        and sum(batch.num_scheduled_tokens) > batch.num_tokens
    ):
        starts, tokens, final, aux, num_rejected = _pack_verification_rows(
            batch, selected, final, aux or (), num_rejected
        )
    adapter = NS(
        vllm_config=runner.vllm_config,
        input_batch=NS(
            req_ids=batch.req_ids,
            vocab_size=runner.vocab_size,
            num_computed_tokens_cpu=batch.num_computed_tokens_np,
        ),
        query_start_loc=NS(np=starts),
        input_ids=NS(gpu=tokens),
        use_async_scheduling=runner.vllm_config.scheduler_config.async_scheduling,
        model_config=runner.model_config,
        _speco_capture_plans=plans,
        _get_eagle3_aux_layers_from_config=lambda: get_eagle3_aux_layers_from_config(
            runner.speculative_config
        ),
        get_model=lambda: runner.model,
    )
    adapter._speco_capture_copy_stream = getattr(
        runner, "_speco_capture_copy_stream", None
    )
    adapter._speco_capture_buffer_pool = getattr(
        runner, "_speco_capture_buffer_pool", None
    )
    adapter._speco_isolate_capture_errors = True
    adapter._speco_active_windows = runner.__dict__.setdefault(
        "_speco_active_windows", set()
    )
    adapter._speco_active_windows.intersection_update(plans)
    if any(plan.get("gpu_window_max_bytes", 0) > 0 for _, _, plan in selected):
        if not hasattr(runner, "_speco_gpu_windows"):
            runner._speco_gpu_windows = {}
            runner._speco_gpu_window_fallback = set()
            runner._speco_gpu_window_peak = 0
            runner._speco_gpu_window_copies = []
        adapter._speco_gpu_window_owner = runner
    stats = getattr(runner, "_speco_capture_v2_stats", None)
    if stats is not None:
        adapter._speco_submitted_bytes = runner.__dict__.setdefault(
            "_speco_submitted_bytes", {}
        )
        adapter._speco_capture_costs = runner._speco_capture_costs
        adapter._speco_submitted_by_step = stats[4]
        for _, _, plan in selected:
            step = plan["global_step"]
            stats[3][step] = stats[3].get(step, 0) + 1
    captured = NS(
        scheduler_output=NS(
            num_scheduled_tokens={
                rid: batch.num_scheduled_tokens[i] for i, rid, _ in selected
            },
            scheduled_spec_decode_tokens={},  # V2 supplies native rejection counts.
        ),
        hidden_states=final,
        aux_hidden_states=aux,
    )
    capture_sampled_rows(
        adapter,
        captured,
        NS(
            sampled_token_ids=sampler.sampled_token_ids,
            speco_num_sampled=num_sampled,
            speco_num_rejected=num_rejected,
        ),
        selected=selected,
    )
    runner._speco_capture_copy_stream = getattr(
        adapter, "_speco_capture_copy_stream", None
    )
    runner._speco_capture_buffer_pool = getattr(
        adapter, "_speco_capture_buffer_pool", None
    )


def install_v2_capture(*, reference_enabled=False):
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except ModuleNotFoundError as exc:
        if exc.name in {"vllm.v1.worker.gpu", "vllm.v1.worker.gpu.model_runner"}:
            return
        raise
    if getattr(GPUModelRunner, "_speco_capture_v2_installed", False):
        return
    required = ("add_requests", "_remove_request", "sample_tokens", "sample")
    missing = [
        name for name in required if not callable(getattr(GPUModelRunner, name, None))
    ]
    if missing:
        raise RuntimeError(f"Incompatible V2 capture hooks: {missing}")
    add, remove = GPUModelRunner.add_requests, GPUModelRunner._remove_request
    tokens, sample = GPUModelRunner.sample_tokens, GPUModelRunner.sample

    if reference_enabled:
        from verl_speco.integration.vllm_rollout_capture import validate_window_dtype

        original_init = GPUModelRunner.__init__

        @functools.wraps(original_init)
        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            validate_window_dtype(self.model_config.dtype)

        GPUModelRunner.__init__ = init

    @functools.wraps(add)
    def wrapped_add(self, scheduler_output, *args, **kwargs):
        result = add(self, scheduler_output, *args, **kwargs)
        if not hasattr(self, "_speco_capture_plans"):
            self._speco_capture_plans = {}
        for request in scheduler_output.scheduled_new_reqs:
            plan = (getattr(request.sampling_params, "extra_args", None) or {}).get(
                "speco_rollout_capture"
            )
            if plan:
                if not hasattr(self, "_speco_capture_tp_writer"):
                    parallel = getattr(
                        getattr(self, "vllm_config", None), "parallel_config", None
                    )
                    self._speco_capture_tp_writer = True
                    if int(getattr(parallel, "tensor_parallel_size", 1)) > 1:
                        from vllm.distributed import get_tp_group

                        self._speco_capture_tp_writer = (
                            get_tp_group().rank_in_group == 0
                        )
                if self._speco_capture_tp_writer:
                    self._speco_capture_plans[request.req_id] = plan
        return result

    @functools.wraps(remove)
    def wrapped_remove(self, req_id, *args, **kwargs):
        if req_id in getattr(self, "_speco_gpu_windows", {}):
            from verl_speco.integration.vllm_rollout_capture import (
                _fail_capture,
                flush_gpu_capture_window,
            )

            try:
                flush_gpu_capture_window(self, req_id)
            except Exception:
                logging.getLogger(__name__).exception(
                    "GPU window export failed request=%s", req_id
                )
                plan = getattr(self, "_speco_capture_plans", {}).get(req_id)
                if plan:
                    _fail_capture(self, req_id, plan)
        getattr(self, "_speco_gpu_window_fallback", set()).discard(req_id)
        getattr(self, "_speco_capture_plans", {}).pop(req_id, None)
        getattr(self, "_speco_active_windows", set()).discard(req_id)
        getattr(self, "_speco_submitted_bytes", {}).pop(req_id, None)
        return remove(self, req_id, *args, **kwargs)

    @functools.wraps(tokens)
    def wrapped_tokens(self, *args, **kwargs):
        if not getattr(self, "_speco_capture_plans", None):
            return tokens(self, *args, **kwargs)
        self._speco_capture_v2_state = self.execute_model_state
        try:
            return tokens(self, *args, **kwargs)
        finally:
            self._speco_capture_v2_state = None

    def capture_safely(runner, state, result):
        from verl_speco.integration.vllm_rollout_capture import (
            _fail_capture,
            discard_gpu_capture_window,
        )

        # A runner-wide failure before selection can invalidate any live row.
        runner._speco_capture_affected = state.input_batch.req_ids
        try:
            capture_v2_rows(runner, state, result)
        except Exception:
            logging.getLogger(__name__).exception("vLLM V2 feature capture failed")
            for request_id in runner._speco_capture_affected:
                plan = runner._speco_capture_plans.get(request_id)
                if plan:
                    _fail_capture(runner, request_id, plan)
                    discard_gpu_capture_window(runner, request_id)
        finally:
            runner._speco_capture_affected = ()

    @functools.wraps(sample)
    def wrapped_sample(self, *args, **kwargs):
        result = sample(self, *args, **kwargs)
        state = getattr(self, "_speco_capture_v2_state", None)
        if state is not None and getattr(self, "_speco_capture_plans", None):
            capture_safely(self, state, result)
        return result

    # Optional per-worker diagnostics. Time only the capture adapter on the
    # host, excluding native sampling and without synchronizing the GPU.
    report_every = int(os.getenv("SPECO_CAPTURE_V2_REPORT_EVERY", "0"))
    if report_every > 0:

        @functools.wraps(sample)
        def profiled_sample(self, *args, **kwargs):
            result = sample(self, *args, **kwargs)
            state = getattr(self, "_speco_capture_v2_state", None)
            stats = getattr(self, "_speco_capture_v2_stats", None)
            if stats is None:
                self._speco_capture_costs = Counter()
                stats = self._speco_capture_v2_stats = [0, 0, 0.0, {}, {}]
            stats[0] += 1
            if state is not None and getattr(self, "_speco_capture_plans", None):
                started = time.perf_counter()
                capture_safely(self, state, result)
                stats[1] += 1
                stats[2] += time.perf_counter() - started
            if stats[0] >= report_every:
                from verl_speco.integration.vllm_rollout_capture import _EXPORT_QUEUE

                if _EXPORT_QUEUE is not None:
                    self._speco_capture_costs.update(_EXPORT_QUEUE.resource_metrics())
                logging.getLogger(__name__).warning(
                    "[rollout V2] sample_calls=%d calls_with_plans=%d capture_adapter_host_s=%.6f window_hits_by_step=%s submitted_fragments_by_step=%s capture_costs=%s",
                    *stats,
                    dict(self._speco_capture_costs),
                )
                self._speco_capture_costs.clear()
                stats[:] = [0, 0, 0.0, {}, {}]
            return result

    GPUModelRunner.add_requests = wrapped_add
    GPUModelRunner._remove_request = wrapped_remove
    GPUModelRunner.sample_tokens = wrapped_tokens
    GPUModelRunner.sample = profiled_sample if report_every > 0 else wrapped_sample
    GPUModelRunner._speco_capture_v2_installed = True
    from verl_speco.integration.vllm_rollout_capture import capture_trace

    capture_trace("v2_runner_hooks_installed module=%s", GPUModelRunner.__module__)
