# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Opt-in V1 rollout feature capture with asynchronous export (vLLM V1).

The sampler hook runs before the proposer can reuse target output buffers.
Only intersecting window rows are copied to CPU and filtered before export.
Owned GPU snapshots protect graph outputs while D2H/export overlap execution.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import os
import shutil
import socket
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verl_speco.producer.target_config import resolve_num_hidden_layers_from_config

CAPTURE_KEY = "speco_rollout_capture"
CAPTURE_FLAG = "collect_hidden_states_from_vllm"
logger = logging.getLogger(__name__)
_EXPORT_QUEUE: Any = None
_GPU_TIMING_SEQUENCE = itertools.count()


def capture_trace(message, *args):
    """Expose request decisions without enabling verbose engine-wide logs."""
    if os.getenv("SPECO_CAPTURE_DIAGNOSTICS") == "1":
        rendered = message % args if args else message
        print(
            f"[speco capture pid={os.getpid()} time={time.time():.6f}] {rendered}",
            flush=True,
        )
    else:
        logger.debug(message, *args)


def capture_detail(message, *args):
    if os.getenv("SPECO_CAPTURE_DIAGNOSTICS_DETAIL") == "1":
        capture_trace(message, *args)


def export_queue():
    global _EXPORT_QUEUE
    if _EXPORT_QUEUE is None:
        from verl_speco.producer.feature_export import FeatureExportQueue

        _EXPORT_QUEUE = FeatureExportQueue(
            # Request/sample/token admission remains owned by the scheduler.
            # Do not impose a second, smaller chunk limit on authorized samples.
            max_bytes=int(os.getenv("SPECO_CAPTURE_EXPORT_MAX_BYTES", str(512 << 20))),
            max_pending=int(os.getenv("SPECO_CAPTURE_EXPORT_MAX_PENDING", "256")),
            pack_chunks=os.getenv("SPECO_CAPTURE_PACK_CHUNKS") == "1",
        )
        _EXPORT_QUEUE.count_window_groups = (
            "SPECO_CAPTURE_EXPORT_MAX_PENDING" not in os.environ
        )
    return _EXPORT_QUEUE


def enabled(config: Any) -> bool:
    return bool((config.get("training") or {}).get(CAPTURE_FLAG, False))


def validate_window_dtype(dtype: Any, *, allow_auto: bool = False) -> None:
    normalized = str(dtype).lower().removeprefix("torch.")
    supported = {"bfloat16", "bf16", "float16", "fp16", "half"}
    if normalized not in supported and not (allow_auto and normalized == "auto"):
        raise ValueError(
            f"Rollout window capture requires BF16 or FP16 dtype, got {dtype}"
        )


def validate_config(drafter: Any, rollout: Any, engine: Any) -> None:
    training = (drafter.get("training") or {}) if drafter else {}
    if not enabled(drafter):
        if training.get("vllm_capture_reference", False):
            raise ValueError("Reference capture requires vLLM hidden collection")
        return
    if training.get("vllm_capture_reference", False):
        dtype = engine.get("dtype")
        if dtype is None or str(dtype).lower() == "auto":
            dtype = rollout.get("dtype", "auto")
        validate_window_dtype(dtype or "auto", allow_auto=True)
    spec = engine.get("speculative_config") or {}
    if spec.get("method") == "extract_hidden_states":
        raise ValueError(
            "Direct rollout capture cannot use method=extract_hidden_states (#62411)"
        )
    connector = engine.get("kv_transfer_config") or {}
    if connector.get("kv_connector") == "ExampleHiddenStatesConnector":
        raise ValueError(
            "Direct rollout capture cannot use ExampleHiddenStatesConnector"
        )
    if not drafter.get("enable") or not drafter.get("enable_drafter_training"):
        raise ValueError("vLLM rollout capture requires drafter training enabled")
    if any(
        training.get(k)
        for k in (
            "collect_hidden_states_from_sgl",
            "collect_hidden_states_from_old_logprob",
            "use_logits",
        )
    ):
        raise ValueError(
            "vLLM rollout capture requires exclusive hidden collection and use_logits=false"
        )
    for key in (
        "pipeline_model_parallel_size",
        "prefill_context_parallel_size",
    ):
        if int(rollout.get(key, 1) or 1) != 1:
            raise ValueError(f"vLLM rollout capture requires {key}=1")
    if training.get("vllm_capture_reference", False) and not os.getenv(
        "SPECO_CAPTURE_EXPORT_ROOT"
    ):
        raise ValueError(
            "Reference capture requires explicit shared SPECO_CAPTURE_EXPORT_ROOT"
        )
    if engine.get("async_scheduling") is not False:
        raise ValueError(
            "vLLM rollout capture requires engine_kwargs.vllm.async_scheduling=false"
        )
    if rollout.get("enable_prefix_caching", True) is not False:
        raise ValueError(
            "vLLM rollout capture requires rollout.enable_prefix_caching=false"
        )
    if str(training.get("hidden_state_window_mode", "front")) not in {
        "front",
        "random",
    }:
        raise ValueError("vLLM rollout capture supports front/random windows")
    if int(training.get("hidden_state_window_tokens_per_sample", 512)) <= 0:
        raise ValueError("vLLM capture window must be positive and bounded")
    if (
        not 1
        <= int(training.get("hidden_state_window_min_rows", 1))
        <= int(training.get("hidden_state_window_tokens_per_sample", 512))
    ):
        raise ValueError(
            "vLLM capture min_rows must be positive and fit within the window"
        )
    if training.get("hidden_state_max_tokens_per_sample") is not None:
        logger.warning(
            "vLLM capture ignores hidden_state_max_tokens_per_sample; use hidden_state_window_tokens_per_sample"
        )
    if training.get("preserve_prompt_hidden_states"):
        raise ValueError(
            "vLLM rollout capture currently collects response prediction rows only"
        )


def confirmed_row_count(scheduled: int, drafts: int, count: int) -> int:
    if drafts:
        return max(0, min(scheduled, scheduled - drafts + max(count - 1, 0)))
    return scheduled


def filter_accepted_snapshot(
    hidden, token_ids, *, lo, start, scheduled, drafts, accepted
):
    """Optional device-side prefix compaction, outside the captured forward.

    Boolean indexing may synchronize for the dynamic result shape. Keep this
    explicitly opt-in until real CUDA-graph benchmarks justify the tradeoff.
    """
    import torch

    keep = (
        (scheduled - drafts + (accepted - 1).clamp(min=0)).clamp(min=0, max=scheduled)
        if drafts
        else scheduled
    )
    mask = torch.arange(lo, lo + hidden.shape[0], device=hidden.device) < start + keep
    return hidden[mask], token_ids[mask]


def make_plan(
    training: Any,
    *,
    prompt_len: int,
    max_tokens: int,
    request_id: str,
    global_step: int,
    replica_rank: int,
) -> dict[str, Any]:
    rows = min(
        int(training.get("hidden_state_window_tokens_per_sample", 512)), max_tokens
    )
    offset = 0
    if training.get("hidden_state_window_mode", "front") == "random":
        limit = min(
            int(training.get("hidden_state_random_max_offset") or max_tokens),
            max_tokens,
        )
        rows = min(rows, limit)
        seed = f"{request_id}:{replica_rank}:{global_step if training.get('hidden_state_random_seed_by_step', True) else ''}"
        offset = int.from_bytes(
            hashlib.blake2b(seed.encode(), digest_size=8).digest(), "big"
        ) % (max(limit - rows, 0) + 1)
    return {
        "window_store": bool(training.get("vllm_capture_reference", False)),
        "run_id": os.environ.get("SPECO_CAPTURE_RUN_ID"),
        "start": prompt_len - 1 + offset,
        "end": prompt_len - 1 + offset + rows,
        "min_rows": int(training.get("hidden_state_window_min_rows", 1)),
        "global_step": global_step,
        "replica_rank": replica_rank,
        "export_host": socket.gethostname(),
        "export_root": str(capture_root().resolve()),
        "shared_export": bool(os.getenv("SPECO_CAPTURE_EXPORT_ROOT")),
        "sample_id": uuid.uuid4().hex,
    }


def capture_root() -> Path:
    configured = os.getenv("SPECO_CAPTURE_EXPORT_ROOT")
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError(
                "SPECO_CAPTURE_EXPORT_ROOT must be an absolute shared directory"
            )
        return path
    return Path(tempfile.gettempdir()) / "verl-speco-rollout-capture"


def plan_directory(plan: dict[str, Any]) -> Path:
    sample_id = plan["sample_id"]
    if (
        not isinstance(sample_id, str)
        or len(sample_id) != 32
        or any(c not in "0123456789abcdef" for c in sample_id)
    ):
        raise ValueError("Invalid capture sample ID")
    return capture_root() / sample_id


def _capture_text_config(model_config):
    hf = model_config.hf_config
    return (
        getattr(model_config, "hf_text_config", None)
        or getattr(hf, "text_config", None)
        or hf
    )


def capture_sampled_rows(
    runner: Any, state: Any, sampler_output: Any, *, selected=None
) -> None:
    config = getattr(runner, "vllm_config", None)
    parallel = getattr(config, "parallel_config", None)
    tp_size = int(getattr(parallel, "tensor_parallel_size", 1))
    if parallel is not None:
        for name in (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
        ):
            if int(getattr(parallel, name, 1)) != 1:
                raise ValueError(f"vLLM capture requires {name}=1")
        if getattr(parallel, "use_ubatching", False):
            raise ValueError("vLLM capture does not support microbatching")
    if tp_size > 1:
        from vllm.distributed import get_tp_group

        # TP decoder outputs are replicated full-width activations. Export once
        # per TP group; no capture-specific collective may enter the sampler.
        if get_tp_group().rank_in_group != 0:
            return
    batch = runner.input_batch
    if os.getenv("SPECO_CAPTURE_DIAGNOSTICS") == "1":
        capture_detail(
            "runner_scan requests=%s scheduled=%s",
            len(batch.req_ids),
            state.scheduler_output.num_scheduled_tokens,
        )
    if selected is None:
        selected = []
        for index, request_id in enumerate(batch.req_ids):
            params = runner.requests[request_id].sampling_params
            plan = (getattr(params, "extra_args", None) or {}).get(CAPTURE_KEY)
            if not plan:
                continue
            start = int(batch.num_computed_tokens_cpu[index])
            scheduled = int(
                state.scheduler_output.num_scheduled_tokens.get(request_id, 0)
            )
            capture_detail(
                "runner_request request=%s sample=%s computed=%s scheduled=%s window=[%s,%s)",
                request_id,
                plan["sample_id"],
                start,
                scheduled,
                plan["start"],
                plan["end"],
            )
            if (
                scheduled > 0
                and start < int(plan["end"])
                and start + scheduled > int(plan["start"])
            ):
                selected.append((index, request_id, plan))
    if not selected:
        capture_detail("runner_skip reason=no_intersecting_capture_window")
        return
    # All DP replicas export their own requests. TP rank zero is local to each
    # DP replica; using global rank zero would lose every other replica's data.
    # Cross-host writers require an explicitly configured shared filesystem.
    root = str(capture_root().resolve())
    host = socket.gethostname()
    for _, _, plan in selected:
        if plan.get("export_root", root) != root:
            raise RuntimeError("Capture frontend/worker export roots do not match")
        remote = plan.get("export_host", host) != host
        if remote and not (
            plan.get("shared_export") and os.getenv("SPECO_CAPTURE_EXPORT_ROOT")
        ):
            raise RuntimeError(
                "Cross-host capture requires SPECO_CAPTURE_EXPORT_ROOT on a shared filesystem"
            )
        if remote and not capture_root().is_dir():
            raise RuntimeError(
                "Capture shared root is not visible on the export worker"
            )
    dcp_size = int(getattr(parallel, "decode_context_parallel_size", 1))
    dp_size = int(getattr(parallel, "data_parallel_size", 1))
    text = _capture_text_config(runner.model_config)
    if tp_size > 1 or dcp_size > 1 or dp_size > 1:
        width = int(text.hidden_size)
        for hidden in [state.hidden_states, *(state.aux_hidden_states or [])]:
            if hidden.ndim != 2 or hidden.shape[-1] != width:
                raise RuntimeError(
                    "Parallel capture requires replicated full-width hidden states"
                )
            if hidden.shape[0] < int(runner.query_start_loc.np[len(batch.req_ids)]):
                raise RuntimeError(
                    "Parallel capture does not support sequence-sharded hidden states"
                )
    if runner.use_async_scheduling:
        raise RuntimeError("vLLM capture does not support async scheduling")
    if not state.aux_hidden_states:
        raise RuntimeError("Target model did not return auxiliary hidden states")
    layer_ids = runner._get_eagle3_aux_layers_from_config()
    if layer_ids is None:
        layer_ids = runner.get_model().get_eagle3_default_aux_hidden_state_layers()
    layer_ids = list(layer_ids)
    if len(layer_ids) != len(state.aux_hidden_states):
        raise RuntimeError("Auxiliary layer metadata does not match model outputs")
    depth = resolve_num_hidden_layers_from_config(text)
    # GLM Loop executes shared decoder layers multiple times. Its last raw
    # residual is a DFlash context feature, distinct from the normalized
    # output appended separately for plus_last layouts.
    glm_dflash = getattr(text, "model_type", None) == "glm_loop_text" and all(
        plan["layout"] in {"dflash_aux", "dflash_aux_plus_last"}
        for _, _, plan in selected
    )
    max_layer = depth if glm_dflash else (depth or 0) - 1
    if max_layer is None or any(
        type(layer) is not int or not 0 <= layer <= max_layer for layer in layer_ids
    ):
        raise ValueError(
            f"Invalid capture aux layers {layer_ids} for target depth {depth}"
        )
    for _, _, plan in selected:
        expected = plan.get("expected_aux_layer_ids")
        if expected is not None and layer_ids != expected:
            raise RuntimeError(
                f"vLLM returned aux layer IDs {layer_ids}, expected {expected}"
            )
    if glm_dflash and depth in layer_ids:
        final = state.aux_hidden_states[layer_ids.index(depth)]
        if final.data_ptr() == state.hidden_states.data_ptr():
            raise RuntimeError(
                "GLM Loop requires a distinct pre-norm final auxiliary output"
            )
    _export_selected_rows(
        runner, state, sampler_output, selected, layer_ids, export_queue()
    )


@dataclass
class _Fragment:
    index: int
    request_id: str
    plan: dict
    directory: Path
    layers: list
    tokens: Any
    selection: slice
    start: int
    lo: int
    scheduled: int
    drafts: int
    size: int


def _fail_capture(runner, request_id, plan):
    plans = getattr(runner, "_speco_capture_plans", {})
    if plans.get(request_id) is plan:
        del plans[request_id]
    try:
        (plan_directory(plan) / "error").touch()
    except (OSError, KeyError, TypeError, ValueError):
        logger.exception("Cannot mark failed capture request=%s", request_id)


def _prioritized_candidates(runner, state, selected, queue, layer_ids):
    # Worker-local state only. Do not mutate the serialized reference plan.
    active = getattr(runner, "_speco_active_windows", set())
    for entry in sorted(selected, key=lambda row: row[1] not in active):
        _, request_id, plan = entry
        try:
            yield from _candidate_rows(runner, state, [entry], queue, layer_ids)
        except Exception:
            if not getattr(runner, "_speco_isolate_capture_errors", False):
                raise
            logger.exception("Capture preparation failed request=%s", request_id)
            _fail_capture(runner, request_id, plan)


def _candidate_rows(runner, state, selected, queue, layer_ids):
    batch = runner.input_batch
    for index, request_id, plan in selected:
        directory = plan_directory(plan)
        # The frontend owns this directory. Cancellation removes the live marker.
        if not (directory / "live").exists():
            continue
        if (
            (directory / "error").exists()
            or (directory / "skipped").exists()
            # A recomputed request may revisit this range long after its
            # immutable training window has already been published.
            or (plan.get("window_store") and (directory / "window.ready").exists())
        ):
            # V2 keeps a worker-local map of live request IDs. Once this
            # exact plan is terminal, later decode iterations need no adapter
            # or filesystem probes for it. Already submitted copies still drain.
            plans = getattr(runner, "_speco_capture_plans", None)
            if plans is not None and plans.get(request_id) is plan:
                del plans[request_id]
            continue
        begin = int(runner.query_start_loc.np[index])
        scheduled = int(state.scheduler_output.num_scheduled_tokens[request_id])
        drafts = len(
            state.scheduler_output.scheduled_spec_decode_tokens.get(request_id, [])
        )
        start = int(batch.num_computed_tokens_cpu[index])
        lo, hi = (
            max(start, int(plan["start"])),
            min(start + scheduled, int(plan["end"])),
        )
        if lo >= hi:
            continue
        selection = slice(begin + lo - start, begin + hi - start)
        capture_trace(
            "runner_selected request=%s sample=%s rows=[%s,%s) layers=%s layout=%s",
            request_id,
            plan["sample_id"],
            lo,
            hi,
            layer_ids,
            plan["layout"],
        )
        layers = list(state.aux_hidden_states)
        if plan["layout"].endswith("plus_last"):
            layers.append(state.hidden_states)
        # The worker knows the packed shape before the first copy. Switch the
        # entire request before writing any window rows, including on replay.
        budget = plan.get("reference_budget")
        if plan.get("window_store") and budget:
            width = sum(layer.shape[-1] for layer in layers)
            if _window_bytes(plan["end"] - plan["start"], width) > budget["bytes"]:
                (directory / "fallback.width").write_text(str(width))
                plan["window_store"] = False
                plan["reference_capacity_fallback"] = True
        # Reserve before allocating snapshots/pinned destinations. Admission is
        # nonblocking; an overloaded sample is explicitly discarded as a whole.
        # Include the GPU snapshot, pinned destination and writer-side compact
        # accepted-row payload, which can coexist during serialization.
        row_bytes = sum(layer.shape[-1] * layer.element_size() for layer in layers)
        size = (
            (hi - lo)
            * row_bytes
            * (5 if not plan.get("window_store") and queue.pack_chunks else 3)
        )
        size += (hi - lo) * (runner.input_ids.gpu.element_size() + 8) * 3
        size += 16  # owned device/host acceptance-count scalar
        yield _Fragment(
            index,
            request_id,
            plan,
            directory,
            layers,
            runner.input_ids.gpu,
            selection,
            start,
            lo,
            scheduled,
            drafts,
            size,
        )


def _capture_groups(candidates, limit):
    # Bound temporary storage by the existing reservation estimate. Large
    # individual windows still use the normal single-request admission check.
    group = []
    size = 0
    for item in candidates:
        if group and (
            not item.plan.get("window_store")
            or item.plan["layout"] != group[0].plan["layout"]
            or size + item.size > (8 << 20)
        ):
            yield group
            group = []
            size = 0
        group.append(item)
        size += item.size
        if len(group) >= limit or not item.plan.get("window_store"):
            yield group
            group = []
            size = 0
    if group:
        yield group


def _gpu_window_export_bytes(size):
    # GPU staging, pinned destination and writer-side temporaries can coexist.
    return size * 3


class _GpuCaptureWindow:
    """Own the captured rows on the forward stream until one window export."""

    def __init__(self, item, layer_ids, size):
        import torch

        rows = item.plan["end"] - item.plan["start"]
        first = item.layers[0]
        self.plan = item.plan
        self.directory = item.directory
        self.layer_ids = layer_ids
        self.size = size
        self.hidden = first.new_zeros(
            (rows, sum(layer.shape[-1] for layer in item.layers))
        )
        self.tokens = item.tokens.new_zeros(rows)
        self.coverage = torch.zeros(rows, dtype=torch.bool, device=first.device)
        self.conflict = self.coverage.new_zeros(())
        self.offsets = torch.arange(rows, device=first.device)

    def add(self, item, rejected):
        import torch

        start = item.lo - self.plan["start"]
        count = item.selection.stop - item.selection.start
        region = slice(start, start + count)
        valid = self.offsets[region] < (
            item.start + item.scheduled - rejected - self.plan["start"]
        )
        self.conflict.logical_or_((rejected < 0) | (rejected > item.scheduled))
        seen = self.coverage[region]
        incoming = item.tokens[item.selection]
        self.conflict.logical_or_(
            (seen & valid & (self.tokens[region] != incoming)).any()
        )
        torch.where(valid, incoming, self.tokens[region], out=self.tokens[region])
        column = 0
        for layer in item.layers:
            source = layer[item.selection].detach()
            end = column + source.shape[-1]
            target = self.hidden[region, column:end]
            mismatch = (target.view(torch.int16) != source.view(torch.int16)).any(dim=1)
            self.conflict.logical_or_((seen & valid & mismatch).any())
            torch.where(valid[:, None], source, target, out=target)
            column = end
        seen.logical_or_(valid)


def _stage_gpu_window(runner, item, sampler, layer_ids):
    owner = getattr(runner, "_speco_gpu_window_owner", None)
    rejected = getattr(sampler, "speco_num_rejected", None)
    limit = item.plan.get("gpu_window_max_bytes", 0)
    if (
        os.getenv("SPECO_CAPTURE_VERIFY_TRANSPORT") == "1"
        or os.getenv("SPECO_CAPTURE_GPU_FILTER") == "1"
    ):
        return False
    if (
        owner is None
        or rejected is None
        or not item.plan.get("window_store")
        or limit <= 0
    ):
        return False
    windows = owner._speco_gpu_windows
    window = windows.get(item.request_id)
    if window is None:
        if item.request_id in owner._speco_gpu_window_fallback:
            return False
        copies = owner._speco_gpu_window_copies
        copies[:] = [(event, size) for event, size in copies if not event.query()]
        occupied = sum(w.size for w in windows.values()) + sum(
            size for _, size in copies
        )
        layers = item.layers
        first = layers[0]
        rows = item.plan["end"] - item.plan["start"]
        size = (
            rows
            * (
                sum(layer.shape[-1] * layer.element_size() for layer in layers)
                + item.tokens.element_size()
                + 9
            )
            + 1
        )
        queue = export_queue()
        if (
            item.lo != item.plan["start"]
            or first.device.type != "cuda"
            or str(first.dtype) not in {"torch.bfloat16", "torch.float16"}
            or any(layer.dtype != first.dtype for layer in layers)
            or size > limit - occupied
            or (
                queue.max_bytes is not None
                and _gpu_window_export_bytes(size) > queue.max_bytes
            )
        ):
            owner._speco_gpu_window_fallback.add(item.request_id)
            return False
        window = _GpuCaptureWindow(item, layer_ids, size)
        window.marker = queue._retain_window_marker(item.directory)
        windows[item.request_id] = window
        owner._speco_gpu_window_peak = max(
            owner._speco_gpu_window_peak, occupied + size
        )
    window.add(item, rejected[item.index])
    costs = getattr(runner, "_speco_capture_costs", None)
    if costs is not None:
        costs["gpu_window_fragments"] += 1
        costs["gpu_window_peak_bytes"] = owner._speco_gpu_window_peak
    return True


def discard_gpu_capture_window(runner, request_id):
    window = getattr(runner, "_speco_gpu_windows", {}).pop(request_id, None)
    if window is not None:
        export_queue()._release_window_marker(window.marker)
        if not (window.directory / "live").exists():
            reclaim_cancelled_export(window.directory, plan=window.plan)


def flush_gpu_capture_window(runner, request_id):
    windows = getattr(runner, "_speco_gpu_windows", {})
    window = windows.pop(request_id, None)
    if window is None:
        return
    runner._speco_gpu_window_fallback.add(request_id)
    queue = export_queue()
    try:
        _flush_gpu_capture_window(runner, window, queue)
    except Exception:
        # Publish the failure while the staging marker still fences readers.
        if (window.directory / "live").exists():
            _fail_capture(runner, request_id, window.plan)
        raise
    finally:
        queue._release_window_marker(window.marker)
        if not (window.directory / "live").exists():
            reclaim_cancelled_export(window.directory, plan=window.plan)


def _flush_gpu_capture_window(runner, window, queue):
    import torch

    if not (window.directory / "live").exists():
        return
    size = _gpu_window_export_bytes(window.size)
    reason = queue.reserve_failure(size)
    if reason:
        (window.directory / "skipped").write_text(reason)
        return
    stream = None
    try:
        device = window.hidden.device
        api = torch.get_device_module(device)
        stream = getattr(runner, "_speco_capture_copy_stream", None)
        if stream is None:
            stream = runner._speco_capture_copy_stream = api.Stream(device=device)
        source = (window.hidden, window.tokens, window.coverage, window.conflict)
        from verl_speco.producer.capture_buffer_pool import CaptureBufferPool

        pool = getattr(runner, "_speco_capture_buffer_pool", None)
        if pool is None:
            pool = runner._speco_capture_buffer_pool = CaptureBufferPool()
        host = tuple(pool.acquire(tensor) for tensor in source)
        stream.wait_stream(api.current_stream(device))
        with api.stream(stream):
            for dst, src in zip(host, source, strict=True):
                src.record_stream(stream)
                dst.copy_(src, non_blocking=True)
            done = stream.record_event()

        plan, directory = window.plan, window.directory

        def finish():
            done.synchronize()
            hidden, tokens, coverage, conflict = host
            if bool(conflict):
                (directory / "skipped").write_text("replay_conflict")
                payload["positions"] = torch.empty(0, dtype=torch.int64)
                return
            # Keep only the contiguous prefix. A later covered row cannot
            # repair a gap in the committed trajectory.
            missing = (~coverage).nonzero()
            end = int(missing[0, 0]) if missing.numel() else coverage.numel()
            if end < plan["min_rows"] or bool(coverage[end:].any()):
                (directory / "skipped").write_text("incomplete_gpu_window")
                payload["positions"] = torch.empty(0, dtype=torch.int64)
                return
            (directory / "gpu_window.final").touch()
            start = plan["start"]
            payload.update(
                hidden_states=hidden[:end],
                token_ids=tokens[:end],
                positions=torch.arange(start, start + end),
            )

        payload = {
            "_window_plan": window.plan,
            "layer_ids": window.layer_ids,
            "layout": window.plan["layout"],
            "last_hidden_norm": "post_norm",
            "sample_id": window.plan["sample_id"],
            "capture_timing": {},
        }

        def recycle():
            done.synchronize()
            pool.release(host)

        queue.submit_shared_windows(
            [(window.directory, payload, finish)], size=size, slots=1, recycle=recycle
        )
    except BaseException:
        try:
            if stream is not None:
                stream.synchronize()
        finally:
            queue.release(size)
        raise
    runner._speco_gpu_window_copies.append((done, window.size))
    costs = getattr(runner, "_speco_capture_costs", None)
    if costs is not None:
        costs["gpu_window_exports"] += 1
        costs["gpu_window_d2h_bytes"] += sum(
            tensor.numel() * tensor.element_size() for tensor in source
        )


def _export_candidates(runner, state, sampler, selected, queue, layer_ids):
    for item in _prioritized_candidates(runner, state, selected, queue, layer_ids):
        try:
            if not _stage_gpu_window(runner, item, sampler, layer_ids):
                yield item
        except Exception:
            logger.exception("GPU window staging failed request=%s", item.request_id)
            _fail_capture(runner, item.request_id, item.plan)
            discard_gpu_capture_window(runner._speco_gpu_window_owner, item.request_id)


def _export_selected_rows(runner, state, sampler_output, selected, layer_ids, queue):
    costs = getattr(runner, "_speco_capture_costs", None)
    gpu_filter = os.getenv("SPECO_CAPTURE_GPU_FILTER") == "1"
    limit = 1 if gpu_filter else 4
    timing_stride = int(os.getenv("SPECO_CAPTURE_GPU_TIMING_STRIDE", "0"))
    # Width fallback can be decided lazily while iterating candidates.
    # Keep the existing writer grouping for chunk exports.
    with queue.window_batch() as chunk_submit:
        for group in _capture_groups(
            _export_candidates(
                runner, state, sampler_output, selected, queue, layer_ids
            ),
            limit,
        ):
            admitted = []
            size = slots = 0
            try:
                for item in group:
                    new_task = not admitted or not queue.count_window_groups
                    rejection = queue.reserve_failure(item.size, new_task=new_task)
                    if rejection is None:
                        admitted.append(item)
                        size += item.size
                        slots += int(new_task)
                        continue
                    try:
                        (item.directory / "skipped").write_text(rejection)
                    except OSError:
                        if not getattr(runner, "_speco_isolate_capture_errors", False):
                            raise
                        _fail_capture(runner, item.request_id, item.plan)
                        continue
                    plans = getattr(runner, "_speco_capture_plans", None)
                    if plans is not None and plans.get(item.request_id) is item.plan:
                        del plans[item.request_id]
                    if costs is not None:
                        costs[rejection] += 1
                        history = getattr(runner, "_speco_submitted_bytes", {})
                        costs["capacity_discarded_bytes"] += history.pop(
                            item.request_id, 0
                        )
                    logger.warning(
                        "Skipped capture sample %s: export capacity exhausted (%s)",
                        item.plan["sample_id"],
                        rejection,
                    )
            except BaseException:
                queue.release(size, task_done=slots)
                raise
            if not admitted:
                continue
            try:
                _submit_capture_group(
                    runner,
                    sampler_output,
                    admitted,
                    layer_ids,
                    queue,
                    size,
                    slots,
                    gpu_filter,
                    timing_stride,
                    costs,
                    chunk_submit,
                )
            except Exception:
                if not getattr(runner, "_speco_isolate_capture_errors", False):
                    raise
                logger.exception(
                    "Capture group failed requests=%s",
                    [item.request_id for item in admitted],
                )
                for item in admitted:
                    _fail_capture(runner, item.request_id, item.plan)
                continue
            active = getattr(runner, "_speco_active_windows", None)
            if active is not None:
                active.update(
                    item.request_id
                    for item in admitted
                    if item.plan.get("window_store")
                )
            submitted = getattr(runner, "_speco_submitted_by_step", None)
            if submitted is not None:
                for item in admitted:
                    step = item.plan["global_step"]
                    submitted[step] = submitted.get(step, 0) + 1


def _pack_snapshots(items, sampler, vocab_size, costs=None):
    """Own all graph-backed rows on the forward stream before the next decode."""
    import torch

    rejected = getattr(sampler, "speco_num_rejected", None)
    counts = (
        rejected
        if rejected is not None
        else getattr(sampler, "speco_num_sampled", None)
    )
    scalars = []
    for item in items:
        if counts is None:
            sampled = sampler.sampled_token_ids[item.index]
            value = ((sampled >= 0) & (sampled < vocab_size)).sum()
        else:
            value = counts[item.index]
        scalars.append(value.detach().reshape(()))
    first = items[0]
    runs = []
    for item in items:
        if runs and runs[-1].stop == item.selection.start:
            runs[-1] = slice(runs[-1].start, item.selection.stop)
        else:
            runs.append(item.selection)
    if costs is not None:
        kind = (
            "singleton"
            if len(items) == 1
            else "contiguous"
            if len(runs) == 1
            else "sparse"
        )
        costs[kind + "_copy_groups"] += 1
        costs["snapshot_runs"] += len(runs)
    if len(runs) == 1:
        # Adjacent requests share the same runner tensors. Snapshot the whole
        # span in one operation without retaining a view of reusable graph data.
        span = slice(first.selection.start, items[-1].selection.stop)
        hidden = torch.cat([layer[span].detach() for layer in first.layers], dim=-1)
        tokens = first.tokens[span].detach().clone()
    else:
        # Gaps may contain unselected or rejected requests. Pack directly into
        # the final allocation without a second hidden-sized temporary.
        rows = sum(item.selection.stop - item.selection.start for item in items)
        width = sum(layer.shape[-1] for layer in first.layers)
        dtype = first.layers[0].dtype
        for layer in first.layers[1:]:
            dtype = torch.promote_types(dtype, layer.dtype)
        hidden = first.layers[0].new_empty((rows, width), dtype=dtype)
        offset = 0
        for span in runs:
            end = offset + span.stop - span.start
            torch.cat(
                [layer[span].detach() for layer in first.layers],
                dim=-1,
                out=hidden[offset:end],
            )
            offset = end
        tokens = torch.cat([first.tokens[span].detach() for span in runs])
    return hidden, tokens, torch.stack(scalars), rejected is not None


def _finish_fragment(span, payload, count, native_rejections, wait):
    import torch

    start, lo, scheduled, drafts, fixed = span
    wait()
    accepted = int(count)
    if native_rejections:
        if not 0 <= accepted <= scheduled:
            raise RuntimeError("Invalid native rejected row count")
        keep = scheduled - accepted
    else:
        keep = confirmed_row_count(scheduled, drafts, accepted)
    length = min(payload["hidden_states"].shape[0], max(0, start + keep - lo))
    if fixed:
        payload["_decode_span"] = (
            start,
            scheduled,
            scheduled - keep,
            lo,
            length,
        )
    payload["positions"] = torch.arange(lo, lo + length)
    for name in ("hidden_states", "token_ids"):
        prefix = payload[name][:length]
        payload[name] = prefix if fixed else prefix.clone()


def _submit_capture_group(
    runner,
    sampler,
    items,
    layer_ids,
    queue,
    size,
    slots,
    gpu_filter,
    timing_stride,
    costs,
    chunk_submit,
):
    import torch
    from verl_speco.producer.capture_buffer_pool import CaptureBufferPool

    stream = done = ready = gpu_start = copy_start = None
    transferred = False
    try:
        started = time.perf_counter()
        first = items[0]
        device = first.layers[0].device
        api = (
            torch.get_device_module(device) if device.type in {"cuda", "npu"} else None
        )
        timed = api is not None and (
            os.getenv("SPECO_CAPTURE_DIAGNOSTICS") == "1"
            or (
                bool(first.plan.get("window_store"))
                and timing_stride > 0
                and next(_GPU_TIMING_SEQUENCE) % timing_stride == 0
            )
        )
        if timed:
            gpu_start = api.Event(enable_timing=True)
            gpu_start.record(api.current_stream(device))
        snapshot, token_snapshot, counts, native = _pack_snapshots(
            items, sampler, runner.input_batch.vocab_size, costs
        )
        if gpu_filter:
            # Dynamic filtering uses singleton groups.
            if native:
                keep = (first.scheduled - counts[0]).clamp(min=0, max=first.scheduled)
                mask = (
                    torch.arange(snapshot.shape[0], device=device) + first.lo
                    < first.start + keep
                )
                snapshot, token_snapshot = snapshot[mask], token_snapshot[mask]
            else:
                snapshot, token_snapshot = filter_accepted_snapshot(
                    snapshot,
                    token_snapshot,
                    lo=first.lo,
                    start=first.start,
                    scheduled=first.scheduled,
                    drafts=first.drafts,
                    accepted=counts[0],
                )
        copy_started = time.perf_counter()
        snapshot_host_s = copy_started - started
        recycle = None
        if api is None:
            hidden, ids, host_counts = snapshot, token_snapshot, counts
        else:
            pool = getattr(runner, "_speco_capture_buffer_pool", None)
            if pool is None:
                pool = runner._speco_capture_buffer_pool = CaptureBufferPool()
            stream = getattr(runner, "_speco_capture_copy_stream", None)
            if stream is None:
                stream = runner._speco_capture_copy_stream = api.Stream(device=device)
            ready = pool.acquire_event(device, timed)
            ready.record(api.current_stream(device))
            slab, extra = pool.acquire_rows(snapshot, queue, costs)
            size += extra
            hidden = slab[: snapshot.shape[0]]
            ids = pool.acquire(token_snapshot, stats=costs)
            host_counts = pool.acquire(counts, stats=costs)
            stream.wait_event(ready)
            with api.stream(stream):
                if timed:
                    copy_start = api.Event(enable_timing=True)
                    copy_start.record(stream)
                hidden.copy_(snapshot, non_blocking=True)
                ids.copy_(token_snapshot, non_blocking=True)
                host_counts.copy_(counts, non_blocking=True)
                done = pool.acquire_event(device, timed)
                done.record(stream)
            for tensor in (snapshot, token_snapshot, counts):
                tensor.record_stream(stream)

            def recycle():
                if not completed:
                    # All requests may have been cancelled before marker creation.
                    done.synchronize()
                pool.release((slab, ids, host_counts))
                pool.release_events(device, [ready, done], timed)

        copy_host_s = time.perf_counter() - copy_started if api is not None else 0.0
        if costs is not None:
            costs["snapshot_host_s"] += snapshot_host_s
            costs["d2h_submit_host_s"] += copy_host_s
            costs["copy_groups"] += 1
            costs["grouped_fragments"] += len(items)
        verify = os.getenv("SPECO_CAPTURE_VERIFY_TRANSPORT") == "1"
        originals = (snapshot, token_snapshot, counts) if verify else None
        completed = False
        timings = {}

        def wait():
            nonlocal completed
            if completed:
                return
            if done is not None:
                done.synchronize()
            if originals is not None:
                for actual, original in zip((hidden, ids, host_counts), originals):
                    if not torch.equal(
                        actual.contiguous().view(torch.uint8),
                        original.cpu().contiguous().view(torch.uint8),
                    ):
                        raise RuntimeError(
                            "Runner snapshot and CPU export differ bitwise"
                        )
            if timed:
                timings.update(
                    snapshot_gpu_s=gpu_start.elapsed_time(ready) / 1000,
                    d2h_gpu_s=copy_start.elapsed_time(done) / 1000,
                )
            completed = True

        entries = []
        offset = 0
        for index, item in enumerate(items):
            rows = (
                snapshot.shape[0]
                if gpu_filter
                else item.selection.stop - item.selection.start
            )
            section = slice(offset, offset + rows)
            offset += rows
            # Window totals sum fragment timings. Attribute shared costs once.
            timing = {
                "snapshot_copy_submit_host_s": (snapshot_host_s + copy_host_s)
                / len(items),
                "snapshot_host_s": snapshot_host_s / len(items),
                "d2h_submit_host_s": copy_host_s / len(items),
                "export_bytes": rows
                * (hidden.shape[-1] * hidden.element_size() + ids.element_size())
                + host_counts.element_size(),
            }
            payload = {
                "_window_plan": item.plan if item.plan.get("window_store") else None,
                "capture_timing": timing,
                "hidden_states": hidden[section],
                "token_ids": ids[section],
                "layer_ids": layer_ids,
                "layout": item.plan["layout"],
                "last_hidden_norm": "post_norm",
                "sample_id": item.plan["sample_id"],
            }

            # Never retain graph-backed input views in the background writer.
            span = (
                item.start,
                item.lo,
                item.scheduled,
                item.drafts,
                bool(item.plan.get("window_store")),
            )

            def finish(
                span=span, data=payload, count=host_counts[index], report_gpu=index == 0
            ):
                _finish_fragment(span, data, count, native, wait)
                if report_gpu:
                    data["capture_timing"].update(timings)
                if verify:
                    data["transport_snapshot_verified"] = True

            history = getattr(runner, "_speco_submitted_bytes", None)
            if history is not None:
                history[item.request_id] = (
                    history.get(item.request_id, 0) + timing["export_bytes"]
                )
            entries.append((item.directory, payload, finish))
        if first.plan.get("window_store"):
            queue.submit_shared_windows(
                entries, size=size, slots=slots, recycle=recycle
            )
        else:
            payload["_capture_recycle"] = recycle
            submit = (
                chunk_submit
                if first.plan.get("reference_capacity_fallback")
                else queue.submit_reserved
            )
            submit(
                first.directory,
                payload,
                size=size,
                wait=finish,
                owners=(hidden, ids, host_counts),
            )
        transferred = True
    finally:
        if not transferred:
            try:
                if stream is not None:
                    stream.synchronize()
            finally:
                queue.release(size, task_done=slots)


def install_runner_capture(*, reference_enabled: bool = False) -> None:
    """Install before model loading in each vLLM worker process."""
    from importlib.metadata import version
    from packaging.version import Version

    installed = Version(version("vllm"))
    if installed < Version("0.22.0"):
        raise RuntimeError(
            "Rollout capture requires vLLM >=0.22.0 with a compatible V1 runner"
        )
    if installed.base_version != "0.22.0":
        logger.warning(
            "Rollout capture on vLLM %s: checking V1 runner capabilities; "
            "GPU numerical validation is required for this version",
            installed,
        )
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from verl_speco.integration.vllm_rollout_capture_v2 import install_v2_capture

    install_v2_capture(reference_enabled=reference_enabled)
    if getattr(GPUModelRunner, "_speco_capture_installed", False):
        return
    missing = [
        name
        for name in ("sample_tokens", "_sample")
        if not callable(getattr(GPUModelRunner, name, None))
    ]
    if missing:
        raise RuntimeError(
            f"Incompatible vLLM {installed} V1 runner: missing capture hooks {missing}"
        )
    original_sample_tokens = GPUModelRunner.sample_tokens
    original_sample = GPUModelRunner._sample
    original_init = GPUModelRunner.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        capture_trace(
            "runner_init class=%s version=%s", type(self).__qualname__, installed
        )
        config = self.vllm_config
        if reference_enabled:
            validate_window_dtype(config.model_config.dtype)
        if (
            getattr(config.speculative_config, "method", None)
            == "extract_hidden_states"
        ):
            raise ValueError("Direct capture cannot use extractor mode")
        parallel = config.parallel_config
        if parallel.pipeline_parallel_size != 1 or parallel.use_ubatching:
            raise ValueError("vLLM capture requires PP1 without microbatching")
        if self.use_async_scheduling or config.cache_config.enable_prefix_caching:
            raise ValueError(
                "vLLM capture requires sync scheduling and no prefix cache"
            )
        # GLM Loop has a vision tower even for text-only prompts. The frontend
        # still rejects image, video and audio inputs before scheduling.
        if self.device.type != "cuda" or (
            self.supports_mm_inputs
            and getattr(_capture_text_config(config.model_config), "model_type", None)
            != "glm_loop_text"
        ):
            raise ValueError(
                "vLLM capture requires CUDA and a text-only target or GLM Loop"
            )
        if not self.use_aux_hidden_state_outputs:
            raise ValueError("vLLM capture requires an auxiliary-hidden-state drafter")

    @functools.wraps(original_sample_tokens)
    def sample_tokens(self, *args, **kwargs):
        if not hasattr(self, "execute_model_state"):
            raise RuntimeError(
                "Incompatible vLLM V1 runner: missing execute_model_state"
            )
        state = self.execute_model_state
        if state is not None:
            required = ("scheduler_output", "hidden_states", "aux_hidden_states")
            missing = [name for name in required if not hasattr(state, name)]
            if missing:
                raise RuntimeError(
                    f"Incompatible vLLM {installed} capture execution state: missing {missing}"
                )
        self._speco_capture_state = state
        self._speco_capture_sample_called = False
        try:
            output = original_sample_tokens(self, *args, **kwargs)
            if state is not None and not self._speco_capture_sample_called:
                active = any(
                    (getattr(request.sampling_params, "extra_args", None) or {}).get(
                        CAPTURE_KEY
                    )
                    for request in self.requests.values()
                )
                if active:
                    raise RuntimeError(
                        f"Incompatible vLLM {installed}: sample_tokens bypassed the capture _sample hook"
                    )
            return output
        finally:
            self._speco_capture_state = None

    @functools.wraps(original_sample)
    def sample(self, *args, **kwargs):
        self._speco_capture_sample_called = True
        result = original_sample(self, *args, **kwargs)
        state = getattr(self, "_speco_capture_state", None)
        if state is not None:
            try:
                capture_sampled_rows(self, state, result)
            except Exception:
                # Feature export must not take down unrelated engine requests.
                # Mark selected requests invalid; the frontend fails closed.
                logger.exception("vLLM rollout feature capture failed")
                for request_id in self.input_batch.req_ids:
                    params = self.requests[request_id].sampling_params
                    plan = (getattr(params, "extra_args", None) or {}).get(CAPTURE_KEY)
                    if plan:
                        try:
                            (plan_directory(plan) / "error").touch()
                        except OSError:
                            logger.warning("Could not persist capture failure marker")
        return result

    GPUModelRunner.sample_tokens = sample_tokens
    GPUModelRunner._sample = sample
    GPUModelRunner.__init__ = init
    GPUModelRunner._speco_capture_installed = True
    capture_trace("runner_hooks_installed version=%s file=%s", installed, __file__)


class CaptureExportError(RuntimeError):
    """A worker reported that its auxiliary capture failed."""


class CaptureReplayConflict(RuntimeError):
    """Overlapping chunks disagree about a captured row."""


def load_sample(
    plan: dict[str, Any], prompt: list[int], response: list[int]
) -> dict[str, Any] | None:
    """Validate position coverage and tokens before entering the shared trainer."""
    import torch

    directory = plan_directory(plan)
    capture_trace(
        "load_begin sample=%s directory=%s prompt_tokens=%s response_tokens=%s",
        plan["sample_id"],
        directory,
        len(prompt),
        len(response),
    )
    from verl_speco.producer.feature_export import (
        wait_for_exports,
        rollout_feature_fields,
    )

    if (directory / "error").exists():
        raise CaptureExportError("vLLM worker reported a hidden-state export failure")
    end = min(int(plan["end"]), len(prompt) + len(response) - 1)
    start = int(plan["start"])
    if end - start < int(plan["min_rows"]) or end <= start:
        capture_trace(
            "load_skip sample=%s reason=short_response rows=%s min_rows=%s",
            plan["sample_id"],
            end - start,
            plan["min_rows"],
        )
        return None
    wait_started = time.perf_counter()
    wait_for_exports(directory)
    export_tail_wait_s = time.perf_counter() - wait_started
    capture_trace(
        "vLLM capture export wait sample=%s seconds=%.6f",
        plan["sample_id"],
        time.perf_counter() - wait_started,
    )
    if (directory / "skipped").exists():
        return None
    if (directory / "error").exists():
        raise CaptureExportError("vLLM worker reported a hidden-state export failure")
    from verl_speco.producer.feature_export import load_export_chunks

    read_started = time.perf_counter()
    if plan.get("window_store"):
        from verl_speco.producer.rollout_window_store import load_window

        window, _ = load_window(directory)
        metadata = window["metadata"]
        chunks = [
            {
                **window,
                "sample_id": metadata["sample_id"],
                "layout": metadata["layout"],
                "last_hidden_norm": metadata["norm"],
                "layer_ids": metadata["layer_ids"],
            }
        ]
        if metadata.get("transport_snapshot_verified"):
            from verl_speco.producer.feature_export import feature_digest

            chunks[0]["transport_snapshot_verified"] = True
            chunks[0]["transport_sha256"] = feature_digest(chunks[0])
    else:
        chunks = list(load_export_chunks(directory))
    if os.getenv("SPECO_CAPTURE_VERIFY_TRANSPORT") == "1":
        if not chunks or any(
            not c.get("transport_snapshot_verified") or not c.get("transport_sha256")
            for c in chunks
        ):
            raise RuntimeError(
                "Transport verification requested but chunk verification is missing"
            )
        print(
            f"SPECO_TRANSPORT_VERIFIED sample={plan['sample_id']} chunks={len(chunks)} bitwise=True",
            flush=True,
        )
    read_s = time.perf_counter() - read_started
    assemble_started = time.perf_counter()
    capture_trace("load_chunks sample=%s chunks=%s", plan["sample_id"], len(chunks))
    rows: dict[int, tuple[Any, int]] = {}
    layer_ids = None
    for chunk in chunks:
        if chunk["sample_id"] != plan["sample_id"]:
            raise RuntimeError("Capture sample identity mismatch")
        if (
            chunk["layout"] != plan["layout"]
            or chunk["last_hidden_norm"] != "post_norm"
        ):
            raise RuntimeError("Capture hidden layout/norm mismatch")
        if layer_ids is not None and layer_ids != chunk["layer_ids"]:
            raise RuntimeError("Capture auxiliary layers changed during request")
        layer_ids = chunk["layer_ids"]
        for p, h, token in zip(
            chunk["positions"].tolist(),
            chunk["hidden_states"],
            chunk["token_ids"].tolist(),
            strict=True,
        ):
            if p in rows:
                # Fail closed rather than silently choosing stale replay data.
                if rows[p][1] != token or not torch.equal(rows[p][0], h):
                    previous, previous_token = rows[p]
                    expected = prompt + response
                    delta = None
                    if previous.shape == h.shape and h.numel():
                        delta = (previous.float() - h.float()).abs().max().item()
                    raise CaptureReplayConflict(
                        f"position={p} first_token={previous_token} next_token={token} "
                        f"expected_token={expected[p] if 0 <= p < len(expected) else None} "
                        f"max_abs_hidden_diff={delta}"
                    )
            rows[p] = (h, token)
    tokens = prompt + response
    positions = list(range(start, end))
    if any(p not in rows or rows[p][1] != tokens[p] for p in positions):
        capture_trace(
            "load_alignment_failure sample=%s expected_rows=%s captured_rows=%s missing=%s mismatched=%s",
            plan["sample_id"],
            len(positions),
            len(rows),
            sum(p not in rows for p in positions),
            sum(p in rows and rows[p][1] != tokens[p] for p in positions),
        )
        raise RuntimeError(
            "vLLM rollout capture missing rows or token alignment mismatch"
        )
    sample = {
        **rollout_feature_fields(
            torch.tensor(prompt),
            torch.tensor(response),
            torch.stack([rows[p][0] for p in positions]),
            torch.tensor(positions),
        ),
        "hidden_position_start": start,
        "hidden_position_end": end,
        "hidden_states_layout": plan["layout"],
        "hidden_source": "vllm_rollout",
        "hidden_layer_ids": layer_ids,
        "last_hidden_state_norm": "post_norm",
        "global_step": plan["global_step"],
        "replica_rank": plan["replica_rank"],
        "_speco_sample_id": plan["sample_id"],
    }
    totals: dict[str, float] = {}
    for chunk in chunks:
        for key, value in chunk.get("capture_timing", {}).items():
            totals[key] = totals.get(key, 0.0) + float(value)
    capture_trace(
        "[vLLM capture timing] sample=%s step=%s chunks=%s rows=%s "
        "export_tail_wait_s=%.6f read_s=%.6f assemble_validate_s=%.6f "
        "chunk_work_sum=%s timing_mode=host_wall_no_new_device_sync",
        plan["sample_id"],
        plan["global_step"],
        len(chunks),
        len(positions),
        export_tail_wait_s,
        read_s,
        time.perf_counter() - assemble_started,
        totals,
    )
    return sample


def reclaim_cancelled_export(directory, *, plan=None):
    """Reclaim only after cancellation and the final writer relinquishes ownership."""
    directory = Path(directory)
    if (directory / "live").exists() or any(directory.glob("*.pending")):
        return
    budget = (plan or {}).get("reference_budget")
    metadata = directory / "window.meta"
    if metadata.exists():
        import json

        budget = json.loads(metadata.read_text()).get("budget", budget)
    shutil.rmtree(directory, ignore_errors=True)
    if budget is not None and not directory.exists():
        from verl_speco.integration.rollout_reference import _release

        _release({"budget": budget})


def cleanup(plan: dict[str, Any]) -> None:
    directory = plan_directory(plan)
    capture_trace("cleanup sample=%s directory=%s", plan["sample_id"], directory)
    (directory / "live").unlink(missing_ok=True)
    reclaim_cancelled_export(directory, plan=plan)


def _window_bytes(rows, width):
    return rows * (2 * width + 9) + 4096


@dataclass
class _StepBudget:
    samples: int = 0
    rows: int = 0
    attempts: int = 0
    attempted_rows: int = 0
    active: dict = field(default_factory=dict)
    published: set = field(default_factory=set)
    ready: set = field(default_factory=set)

    def reserve(self, directory, rows):
        self.active[directory] = rows
        self.samples += 1
        self.rows += rows
        self.attempts += 1
        self.attempted_rows += rows

    def finish(self, directory, failed):
        self.ready.discard(directory)
        self.published.discard(directory)
        rows = self.active.pop(directory, None)
        if rows is not None and failed:
            self.samples -= 1
            self.rows -= rows

    def refresh(self):
        # Called only under admission pressure. An ACK may already have removed
        # a published window. Unknown outcomes stay charged to avoid overbooking.
        for directory in tuple(self.active):
            drained = directory in self.published and not any(
                directory.glob("*.pending")
            )
            failed = (directory / "skipped").exists() or (directory / "error").exists()
            if failed or drained:
                self.finish(directory, failed)
            elif (directory / "window.ready").exists() and not any(
                directory.glob("*.pending")
            ):
                # Free the active slot while generation continues. Keep the
                # sample charge until its request outcome is known.
                self.ready.add(directory)

    @property
    def active_count(self):
        return len(self.active) - len(self.ready)


async def generate_with_capture(
    server: Any,
    generate: Any,
    args: tuple,
    kwargs: dict,
    drafter: dict,
    *,
    skip: bool = False,
    collection_step: int | None = None,
) -> Any:
    """Frontend adapter; expensive imports and file allocation are opt-in."""
    if not enabled(drafter):
        return await generate(*args, **kwargs)
    if skip:
        capture_trace(
            "vLLM capture skipped reason=request_skip step=%s replica=%s",
            server.global_steps,
            server.replica_rank,
        )
        return await generate(*args, **kwargs)
    import inspect
    from verl_speco.trainer.scheduler import (
        DrafterCollectionContext,
        DrafterCollectionSource,
        DrafterScheduleConfig,
        DrafterScheduler,
    )
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
    )

    training = drafter["training"]
    serving_step = int(server.global_steps)
    step = serving_step if collection_step is None else int(collection_step)
    scheduler = DrafterScheduler()
    decision = scheduler.plan_collection(
        DrafterCollectionContext(
            global_step=step,
            source=DrafterCollectionSource.VLLM,
            drafter_enabled=True,
            source_enabled=True,
            validation=False,
        ),
        DrafterScheduleConfig.from_mapping(training),
    )
    if not decision.collect:
        capture_trace(
            "vLLM capture skipped reason=%s step=%s replica=%s",
            decision.reason,
            step,
            server.replica_rank,
        )
        return await generate(*args, **kwargs)
    bound = inspect.signature(generate).bind(*args, **kwargs)
    values = bound.arguments
    prompt = values.get("prompt_ids")
    params = values.get("sampling_params")
    request_id = str(values.get("request_id", ""))
    if not isinstance(prompt, list) or not prompt or not isinstance(params, dict):
        raise RuntimeError(
            "Unsupported verl vLLM generate signature for rollout capture"
        )
    if int(params.get("n", 1)) != 1 or any(
        values.get(k) is not None for k in ("image_data", "video_data", "audio_data")
    ):
        raise ValueError("vLLM capture requires text-only n=1 requests")
    maximum = int(
        params.get(
            "max_tokens", params.get("max_new_tokens", server.config.response_length)
        )
    )
    plan = make_plan(
        training,
        prompt_len=len(prompt),
        max_tokens=maximum,
        request_id=request_id,
        global_step=step,
        replica_rank=int(server.replica_rank),
    )
    if plan["end"] - plan["start"] < plan["min_rows"]:
        capture_trace(
            "vLLM capture skipped reason=window_too_short request=%s step=%s planned_rows=%s min_rows=%s",
            request_id,
            step,
            plan["end"] - plan["start"],
            plan["min_rows"],
        )
        return await generate(*args, **kwargs)
    # Replica-local admission happens before any await, so concurrent requests
    # cannot exceed the configured per-step sample/token budgets.
    # Async requests from an earlier collection step may arrive after a newer one.
    budgets = getattr(server, "_speco_capture_budgets", None)
    if budgets is None:
        budgets = server._speco_capture_budgets = {}
    newest_step = max(step, getattr(server, "_speco_capture_budget_latest_step", step))
    server._speco_capture_budget_latest_step = newest_step
    history = max(2, int(training.get("sample_last_n_steps", 20)))
    oldest_step = newest_step - history + 1
    if step < oldest_step:
        return await generate(*args, **kwargs)
    for expired_step in [key for key in budgets if key < oldest_step]:
        del budgets[expired_step]
    budget = budgets.setdefault(step, _StepBudget())
    sample_limit = int(training.get("max_collect_samples_per_step_per_replica", 16))
    token_limit = int(training.get("max_collect_tokens_per_step_per_replica", 16384))
    if (
        budget.samples == 0
        and getattr(server, "_speco_capture_budget_logged_step", None) != step
    ):
        logger.warning(
            "[vLLM capture budget] pid=%s step=%s serving_step=%s replica=%s "
            "max_samples=%s max_tokens=%s window_rows=%s sample_rate=%s",
            os.getpid(),
            step,
            serving_step,
            server.replica_rank,
            sample_limit,
            token_limit,
            plan["end"] - plan["start"],
            training.get("collection_sample_rate", 1.0),
        )
        server._speco_capture_budget_logged_step = step
    rows = plan["end"] - plan["start"]
    fraction = (
        int.from_bytes(
            hashlib.blake2b(request_id.encode(), digest_size=8).digest(), "big"
        )
        / 2**64
    )
    active_limit = int(training.get("vllm_capture_max_active_per_replica", 0))
    attempts_factor = max(1, int(training.get("vllm_capture_attempt_multiplier", 2)))
    if (
        (sample_limit > 0 and budget.samples >= sample_limit)
        or (token_limit > 0 and budget.rows + rows > token_limit)
        or (active_limit > 0 and budget.active_count >= active_limit)
    ):
        budget.refresh()
    reason = None
    if sample_limit > 0 and budget.attempts >= attempts_factor * sample_limit:
        reason = "attempt_budget"
    elif (
        token_limit > 0 and budget.attempted_rows + rows > attempts_factor * token_limit
    ):
        reason = "attempt_token_budget"
    elif active_limit > 0 and budget.active_count >= active_limit:
        reason = "active_window_limit"
    elif sample_limit > 0 and budget.samples >= sample_limit:
        reason = "sample_budget"
    elif token_limit > 0 and budget.rows + rows > token_limit:
        reason = "token_budget"
    elif fraction >= float(training.get("collection_sample_rate", 1.0)):
        reason = "sample_rate"
    if reason:
        if getattr(server, "_speco_capture_budget_skip_logged_step", None) != step:
            logger.warning(
                "[vLLM capture budget_skip] step=%s replica=%s reason=%s "
                "authorized_samples=%s reserved_rows=%s max_samples=%s max_tokens=%s",
                step,
                server.replica_rank,
                reason,
                budget.samples,
                budget.rows,
                sample_limit,
                token_limit,
            )
            server._speco_capture_budget_skip_logged_step = step
        capture_trace(
            "vLLM capture skipped reason=%s request=%s step=%s replica=%s",
            reason,
            request_id,
            step,
            server.replica_rank,
        )
        return await generate(*args, **kwargs)
    if str(drafter["speculative_algorithm"]).lower() == "dspark":
        plan["gpu_window_max_bytes"] = int(
            training.get("vllm_capture_gpu_window_max_bytes", 0)
        )
    plan["target_version"] = serving_step
    plan["request_id"] = request_id
    plan["layout"] = resolve_drafter_hidden_states_layout(
        drafter["speculative_algorithm"], training
    )
    if str(drafter["speculative_algorithm"]).lower() == "dflash2":
        decoder_ids = training.get("dflash2_target_layer_ids")
        if decoder_ids is not None:
            plan["expected_aux_layer_ids"] = [int(i) + 1 for i in decoder_ids]
    directory = plan_directory(plan)
    extra = dict(params.get("extra_args") or {})
    if CAPTURE_KEY in extra:
        raise ValueError("speco_rollout_capture is reserved for the rollout adapter")
    extra[CAPTURE_KEY] = plan
    values["sampling_params"] = {**params, "extra_args": extra}
    directory.mkdir(parents=True, exist_ok=False)
    budget.reserve(directory, rows)
    keep_quota = False
    post_generate_started = None
    output = None
    export_wait_s = 0.0
    reference_owned = False
    try:
        if plan.get("window_store"):
            from verl_speco.integration.rollout_reference import _reserve

            width = getattr(server, "_speco_window_widths", {}).get(plan["layout"])
            window_bytes = _window_bytes(rows, width) if width else None
            reservation = _reserve(plan, window_bytes=window_bytes)
            if reservation is None:
                # Keep the already authorized sample on the original inline
                # exporter rather than creating two independent reservations.
                plan["window_store"] = False
                plan["reference_capacity_fallback"] = True
                logger.warning(
                    "[rollout reference] event=fallback reason=byte_capacity sample=%s",
                    plan["sample_id"],
                )
            else:
                plan["reference_budget"] = reservation
        (directory / "live").touch()
        capture_trace(
            "vLLM capture admitted request=%s sample=%s step=%s replica=%s window=[%s,%s) min_rows=%s layout=%s",
            request_id,
            plan["sample_id"],
            step,
            server.replica_rank,
            plan["start"],
            plan["end"],
            plan["min_rows"],
            plan["layout"],
        )
        output = await generate(*bound.args, **bound.kwargs)
        post_generate_started = time.perf_counter()
        if getattr(output, "stop_reason", None) == "aborted":
            capture_trace(
                "vLLM capture skipped reason=aborted request=%s sample=%s",
                request_id,
                plan["sample_id"],
            )
            return output
        if int(server.global_steps) != serving_step:
            raise RuntimeError("Target serving version changed during capture")
        if (directory / "error").exists() and os.getenv(
            "SPECO_CAPTURE_VERIFY_TRANSPORT"
        ) != "1":
            output.extra_fields["_speco_capture_skipped_export_error"] = 1
            logger.warning(
                "Skipping failed rollout capture sample=%s", plan["sample_id"]
            )
            return output
        import asyncio

        if training.get("vllm_capture_reference", False):
            from verl_speco.integration.rollout_reference import _release, submit

            # Worker plans are serialized copies. Recover the transport decision
            # before publishing a handle, even if the window never became ready.
            fallback = directory / "fallback.width"
            if plan.get("reference_budget") and fallback.is_file():
                width = int(fallback.read_text())
                server.__dict__.setdefault("_speco_window_widths", {})[
                    plan["layout"]
                ] = width
                plan["window_store"] = False
                plan["reference_capacity_fallback"] = True
                _release({"budget": plan.pop("reference_budget")})

            if plan.get("reference_capacity_fallback") and any(
                directory.glob("*.pending")
            ):
                # The final spool size is known only after worker-owned writes finish.
                # Leave chunk deserialization and sample assembly to the consumer.
                from verl_speco.producer.feature_export import wait_for_exports

                wait_started = time.perf_counter()
                try:
                    await asyncio.to_thread(wait_for_exports, directory)
                finally:
                    export_wait_s = time.perf_counter() - wait_started
            reference = submit(
                plan, prompt, list(output.token_ids), request_id, serving_step
            )
            if reference is not None:
                import json

                ready = directory / "window.ready"
                if ready.is_file():
                    width = json.loads(ready.read_text())["width"]
                    server.__dict__.setdefault("_speco_window_widths", {})[
                        plan["layout"]
                    ] = width
                output.extra_fields["drafter_sample"] = reference
                reference_owned = True
                keep_quota = (
                    not (directory / "skipped").exists()
                    and min(plan["end"], len(prompt) + len(output.token_ids) - 1)
                    - plan["start"]
                    >= plan["min_rows"]
                )
                return output
        load_started = time.perf_counter()
        try:
            sample = await asyncio.to_thread(
                load_sample, plan, prompt, list(output.token_ids)
            )
        except CaptureReplayConflict as exc:
            if os.getenv("SPECO_CAPTURE_VERIFY_TRANSPORT") == "1":
                raise
            output.extra_fields["_speco_capture_skipped_replay_conflict"] = 1
            output.extra_fields["_speco_capture_rows"] = 0
            logger.warning(
                "Skipping drafter sample after conflicting replay: request=%s sample=%s step=%s replica=%s %s",
                request_id,
                plan["sample_id"],
                step,
                server.replica_rank,
                exc,
            )
            return output
        output.extra_fields["_speco_capture_skipped_capacity"] = int(
            (directory / "skipped").exists()
        )
        output.extra_fields["_speco_capture_rows"] = (
            int(sample["hidden_states"].shape[1]) if sample is not None else 0
        )
        capture_trace(
            "vLLM capture result request=%s sample=%s step=%s replica=%s reason=%s rows=%s response_tokens=%s load_seconds=%.6f",
            request_id,
            plan["sample_id"],
            step,
            server.replica_rank,
            "collected"
            if sample is not None
            else (
                "capacity"
                if output.extra_fields["_speco_capture_skipped_capacity"]
                else "short_response"
            ),
            output.extra_fields["_speco_capture_rows"],
            len(output.token_ids),
            time.perf_counter() - load_started,
        )
        if sample is not None:
            if training.get("vllm_capture_reference", False):
                sample["_speco_reference_capacity_fallback"] = bool(
                    plan.get("reference_capacity_fallback")
                )
                server.__dict__.setdefault("_speco_window_widths", {})[
                    plan["layout"]
                ] = int(sample["hidden_states"].shape[-1])
            sample["request_id"] = request_id
            sample["target_version"] = serving_step
            output.extra_fields["drafter_sample"] = sample
            keep_quota = True
        return output
    except (OSError, CaptureExportError) as exc:
        # Only auxiliary work after a successful generation is recoverable.
        # Validation and serving-version errors must still reach the caller.
        if output is None or os.getenv("SPECO_CAPTURE_VERIFY_TRANSPORT") == "1":
            raise
        output.extra_fields["_speco_capture_skipped_export_error"] = 1
        logger.warning("Skipping rollout capture sample=%s: %s", plan["sample_id"], exc)
        return output
    except Exception:
        logger.exception(
            "vLLM capture failed request=%s sample=%s step=%s replica=%s",
            request_id,
            plan["sample_id"],
            step,
            server.replica_rank,
        )
        raise
    finally:
        if not keep_quota or not reference_owned:
            budget.finish(directory, not keep_quota)
        else:
            budget.published.add(directory)
            if not any(directory.glob("*.pending")):
                budget.finish(
                    directory,
                    (directory / "error").exists() or (directory / "skipped").exists(),
                )
        if not reference_owned:
            try:
                cleanup(plan)
            except OSError:
                if output is None or os.getenv("SPECO_CAPTURE_VERIFY_TRANSPORT") == "1":
                    raise
                logger.exception(
                    "Could not reclaim rollout capture sample=%s", plan["sample_id"]
                )
        if post_generate_started is not None:
            elapsed = time.perf_counter() - post_generate_started
            if elapsed >= 1.0:
                logger.warning(
                    "[rollout capture] step=%s request=%s post_generate_s=%.6f "
                    "fallback_export_wait_s=%.6f reference_published=%s",
                    step,
                    request_id,
                    elapsed,
                    export_wait_s,
                    reference_owned,
                )


def finalize_rollout_sample(output, training):
    """Attach final request evidence before publishing to either consumer path."""
    import math

    fields = getattr(output, "extra_fields", None)
    if not isinstance(fields, dict):
        return
    sample = fields.get("drafter_sample")
    if isinstance(sample, dict) and sample.get("kind") == "speco_rollout_reference_v1":
        sample["evidence"] = {
            key: value
            for key, value in fields.items()
            if key.startswith(("_speco_", "_verl_"))
            and key
            not in {
                "_speco_sample_id",
                "_speco_global_sample_id",
                "_speco_direct_event_emitted",
            }
        }
        accept = fields.get("_verl_request_mean_accept_len")
        if isinstance(accept, (int, float)) and math.isfinite(accept):
            sample["evidence"]["_verl_accept_len"] = float(accept)
            sample["evidence"].setdefault("_verl_hard_score", -float(accept))
        return
    if not isinstance(sample, dict) or sample.get("hidden_source") != "vllm_rollout":
        return
    for key in (
        "_speco_vllm_request_id",
        "_speco_vllm_request_verify_rounds",
        "_speco_vllm_request_accepted_tokens",
        "_speco_drafter_revision_min",
        "_speco_drafter_revision_max",
        "_verl_is_hard",
        "_verl_hard_score",
    ):
        if fields.get(key) is not None:
            sample[key] = fields[key]
    accept = fields.get("_verl_request_mean_accept_len")
    if isinstance(accept, (int, float)) and math.isfinite(accept):
        sample["_verl_accept_len"] = float(accept)
        sample.setdefault("_verl_hard_score", -float(accept))
    if sample.get("_speco_direct_event_emitted"):
        return
    from verl_speco.integration.rollout_idle_events import emit_rollout_drafter_sample

    name = ((training.get("scheduler") or {}).get("idle_worker") or {}).get(
        "event_bus_name"
    )
    emitted = emit_rollout_drafter_sample(
        name,
        sample,
        sample_id=sample["_speco_sample_id"],
        replica_rank=sample["replica_rank"],
        global_step=sample["global_step"],
    )
    sample["_speco_direct_event_emitted"] = emitted
    capture_trace(
        "sample_attached sample=%s event_emitted=%s scored=%s rows=%s",
        sample["_speco_sample_id"],
        emitted,
        "_verl_accept_len" in sample,
        sample["hidden_states"].shape[1],
    )
