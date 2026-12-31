# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Single EngineCore transaction for an idle MRV2 DSpark scheduler."""

from verl_speco.speculation.optimizer.matrix import compress

METHOD = "speco_update_k_schedule"


def _dense(rows, capacity, maximum):
    """Require canonical coverage before invoking vLLM's actual lookup builder."""
    start = 1
    for lo, hi, k in rows:
        if (
            not all(type(x) is int for x in (lo, hi, k))
            or lo != start
            or hi < lo
            or hi > capacity
            or not 1 <= k <= maximum
        ):
            raise ValueError("invalid K table")
        start = hi + 1
    if start != capacity + 1:
        raise ValueError("incomplete K table")
    try:
        from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
    except ImportError:
        from vllm.config.speculative import build_dynamic_sd_schedule_lookup
    result = build_dynamic_sd_schedule_lookup(
        [tuple(r) for r in rows],
        vllm_max_batch_size=capacity,
        vllm_num_speculative_tokens=maximum,
    )
    if compress(result[1:]) != compress(
        [k for lo, hi, k in rows for _ in range(lo, hi + 1)]
    ):
        raise ValueError("native lookup differs from requested K table")
    return result


def worker_schedule(runner, action, version, rows, changes):
    """Called on every TP rank. Only update metadata, never graph shapes."""
    if getattr(runner, "execute_model_state", None) is not None:
        raise RuntimeError("in-flight model execution")
    current = getattr(runner, "_speco_policy_version", 0)
    if action == "prepare":
        if current != version:
            return False
        if getattr(runner, "_speco_active_schedule", rows) != rows:
            return False
        from .speculation_device import graph_manager, npu_eager

        if npu_eager(runner):
            return True
        manager = graph_manager(runner)
        if changes and (
            not getattr(manager, "_graphs_captured", False)
            or not getattr(manager, "graphs", None)
            or not callable(getattr(manager, "dispatch", None))
        ):
            return False

        def _covered(batch_size, spec_k):
            varlen = getattr(manager, "varlen_decode", False)
            desc = manager.dispatch(
                num_reqs=batch_size,
                num_tokens=batch_size * (spec_k + 1),
                uniform_token_count=None if varlen else spec_k + 1,
                num_active_loras=0,
                max_query_len=spec_k + 1,
            )
            return desc in manager.graphs

        for b, k in changes:
            if _covered(b, k):
                continue
            old_k = next((rk for lo, hi, rk in rows if lo <= b <= hi), None)
            if old_k is None or _covered(b, old_k):
                return False
        return True
    if action == "verify":
        return (
            current == version
            and getattr(runner, "_speco_active_schedule", None) == rows
        )
    if action != "apply":
        raise ValueError(action)
    metrics = getattr(runner, "_speco_verification_metrics", None)
    if metrics is not None:
        metrics.flush()
    runner._speco_pending_caps = {}
    runner._speco_active_schedule = rows
    runner._speco_policy_version = version
    return True


def update_core(self, request):
    """Run in the EngineCore event loop, serialized against scheduler steps."""
    scheduler = self.scheduler
    lookup = getattr(scheduler, "dynamic_sd_lookup", None)
    parallel = self.vllm_config.parallel_config
    if (
        not lookup
        or parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or getattr(self.vllm_config.speculative_config, "method", None) != "dspark"
    ):
        return {"status": "unsupported"}
    if (
        scheduler.has_requests()
        or getattr(self, "batch_queue", None)
        or getattr(scheduler, "requests", None)
    ):
        return {"status": "busy"}
    version = getattr(self, "_speco_policy_version", 0)
    old = compress(lookup[1:])
    if any(k < 1 for _, _, k in old):
        return {"status": "unsupported"}
    if request["version"] != version or request["current"] != old:
        return {"status": "stale", "version": version, "schedule": old}
    capacity = scheduler.max_num_running_reqs
    try:
        new = _dense(request["target"], capacity, scheduler.num_spec_tokens)
    except (ValueError, TypeError, ImportError):
        return {"status": "invalid"}
    target = compress(new[1:])
    if target == old:
        return {"status": "unchanged"}
    rollback = request.get("rollback", False)
    changed = [b for b in range(1, capacity + 1) if lookup[b] != new[b]]
    previous = getattr(self, "_speco_previous_widths", {})
    if rollback and any(previous.get(b) != new[b] for b in changed):
        return {"status": "stale", "version": version, "schedule": old}
    changes = [] if rollback else [[b, new[b]] for b in changed]

    def ranks(action, revision, table):
        replies = self.collective_rpc(
            "speco_k_worker", args=(action, revision, table, changes, request["worker"])
        )
        return len(replies) == parallel.tensor_parallel_size and all(
            x is True for x in replies
        )

    if not ranks("prepare", version, old):
        return {"status": "unavailable"}
    try:
        if not ranks("apply", version + 1, target):
            raise RuntimeError("incomplete TP schedule acknowledgement")
        scheduler.dynamic_sd_lookup = new
        if compress(scheduler.dynamic_sd_lookup[1:]) != target or not ranks(
            "verify", version + 1, target
        ):
            raise RuntimeError("K readback mismatch")
    except Exception:
        scheduler.dynamic_sd_lookup = lookup
        if not ranks("apply", version, old) or not ranks("verify", version, old):
            raise RuntimeError("unable to restore consistent TP policy")
        return {"status": "restored", "version": version, "schedule": old}
    # A disjoint transaction must preserve rollback eligibility for other BS.
    # Record predecessors only after every rank and the scheduler acknowledge.
    previous = previous.copy()
    for b in changed:
        if rollback:
            del previous[b]
        else:
            previous[b] = lookup[b]
    self._speco_previous_widths = previous
    self._speco_policy_version = version + 1
    return {"status": "applied", "version": version + 1, "schedule": target}


def install_core_method(cls):
    if not hasattr(cls, METHOD):
        setattr(cls, METHOD, update_core)
