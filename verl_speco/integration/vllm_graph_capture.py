# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Prepare every positive DSpark K without changing the scheduler's lookup."""

import logging
from contextvars import ContextVar
from functools import wraps

from verl_speco.speculation.config import WorkloadConfig

logger = logging.getLogger(__name__)


def log_graph_coverage(runner, capacity, maximum):
    """Inspect dispatch on the reporting rank once, without replay or capture."""
    if getattr(runner, "_speco_coverage_logged", False):
        return getattr(runner, "_speco_graph_masks", None)
    runner._speco_coverage_logged = True
    try:
        from .speculation_device import graph_manager, npu_eager

        if npu_eager(runner):
            return None
        manager = graph_manager(runner)
        if not getattr(manager, "_graphs_captured", False) or not manager.graphs:
            logger.warning("[DynamicK] no captured graphs on reporting rank")
            return
        coverage = {}
        masks = {}
        for k in range(1, maximum + 1):
            mask = 0
            for b in range(1, capacity + 1):
                desc = manager.dispatch(
                    num_reqs=b,
                    num_tokens=b * (k + 1),
                    uniform_token_count=None
                    if getattr(manager, "varlen_decode", False)
                    else k + 1,
                    num_active_loras=0,
                    max_query_len=k + 1,
                )
                if desc in manager.graphs:
                    mask |= 1 << (b - 1)
            coverage[k] = mask.bit_count()
            masks[str(k)] = hex(mask)
        runner._speco_graph_masks = masks
        logger.warning(
            "[DynamicK] reporting rank graph coverage (K -> covered batch sizes out of %d): %s",
            capacity,
            coverage,
        )
        return masks
    except Exception:
        logger.warning("[DynamicK] graph coverage unavailable", exc_info=True)


_capture_k = ContextVar("speco_graph_capture_k", default=None)


def _enabled():
    from .vllm_runtime import (
        _is_vllm_ascend_runtime_hint,
        _load_env_drafter_config,
        _use_vllm_v2_model_runner_hint,
    )

    drafter = _load_env_drafter_config()
    policy = WorkloadConfig.from_drafter(drafter)
    return bool(
        drafter.get("enable")
        and policy.enabled
        and policy.dynamic_k
        and policy.capture_all_k
        and (policy.optimizer.adaptive_intervals or not _is_vllm_ascend_runtime_hint())
        and _use_vllm_v2_model_runner_hint()
    )


def _maximum(config):
    spec = getattr(config, "speculative_config", None)
    if (
        getattr(spec, "method", None) != "dspark"
        or not getattr(spec, "num_speculative_tokens_per_batch_size", None)
        or not _enabled()
    ):
        return 0
    return config.num_speculative_tokens


def _install_query_lens(cls):
    original = cls.get_decode_cudagraph_query_lens
    if getattr(original, "_speco_all_k", False):
        return

    @wraps(original)
    def query_lens(self, decode_query_len):
        native = original(self, decode_query_len)
        maximum = _maximum(self)
        base = decode_query_len - maximum
        if maximum <= 1 or base <= 0:
            return native
        capacity = self.scheduler_config.max_num_seqs
        # Preserve any native non-speculative (K=0) width and special cases.
        result = dict(native)
        result.update({base + k: capacity for k in range(1, maximum + 1)})
        logger.info(
            "[DynamicK] capture K=1..%d, decode widths=%s", maximum, sorted(result)
        )
        return result

    query_lens._speco_all_k = True
    cls.get_decode_cudagraph_query_lens = query_lens


def _install_legacy(graphs):
    # vLLM 0.30–0.33 imports a private alias in cudagraph_utils. Its graph
    # planner reads only set(lookup[1:]). Never patch the shared SD helper.
    manager = graphs.CudaGraphManager
    init = manager._init_candidates
    if getattr(init, "_speco_all_k", False):
        return
    lookup = graphs.build_dynamic_sd_schedule_lookup

    @wraps(lookup)
    def graph_lookup(*args, **kwargs):
        native = lookup(*args, **kwargs)
        maximum = _capture_k.get()
        if not maximum:
            return native
        # Only the capture planner consumes this list. It need not have one
        # slot per request, even when max_num_seqs is smaller than K.
        return [native[0], *sorted(set(native[1:]).union(range(1, maximum + 1)))]

    @wraps(init)
    def init_candidates(self, *args, **kwargs):
        maximum = _maximum(self.vllm_config)
        if self.decode_query_len <= maximum or getattr(self, "varlen_decode", False):
            maximum = 0
        token = _capture_k.set(maximum)
        try:
            if maximum:
                logger.info("[DynamicK] MRV2 capture K=1..%d", maximum)
            return init(self, *args, **kwargs)
        finally:
            _capture_k.reset(token)

    init_candidates._speco_all_k = True
    graphs.build_dynamic_sd_schedule_lookup = graph_lookup
    manager._init_candidates = init_candidates


def install_all_k_capture(*, worker=False):
    if not _enabled():
        return
    try:
        from vllm.config import VllmConfig

        if callable(getattr(VllmConfig, "get_decode_cudagraph_query_lens", None)):
            _install_query_lens(VllmConfig)
        elif worker:
            from .vllm_runtime import _is_vllm_ascend_runtime_hint

            if _is_vllm_ascend_runtime_hint():
                return
            from vllm.v1.worker.gpu import cudagraph_utils

            _install_legacy(cudagraph_utils)
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "[DynamicK] all-K graph hooks unavailable, using native capture: %s", exc
        )
