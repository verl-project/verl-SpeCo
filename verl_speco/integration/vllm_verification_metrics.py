# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""MRV2 worker-local verification counters, independent of hidden capture."""

import json
import logging
from collections import deque
from functools import wraps
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from verl_speco.speculation.optimizer.cost import accumulate

logger = logging.getLogger(__name__)


class VerificationMetrics:
    """Count scheduled draft slots, including requests trimmed to zero by AV."""

    def __init__(self, robust_cost=False, *, capture_shapes=True):
        self.capture_shapes = capture_shapes
        self.robust_cost = robust_cost
        self.steps = 0
        self.worker = uuid4().hex
        self.sequence = 0
        # Bound unacknowledged deliveries, not local profiling intervals.
        self.history = deque(maxlen=64)
        self.pending = {}
        self.versions = (0, 0, 0)
        self.details = {}
        self.timings = []
        self.positions = []

    def record(self, batch, sampled, *, caps=None, versions=(0, 0, 0), timed=False):
        if versions != self.versions:
            self.flush()
            self._seal()
            self.versions = versions
        drafts = batch.num_draft_tokens_per_req
        if drafts is None:
            return
        rounds = int(np.count_nonzero(drafts))
        if not rounds:
            return
        active = len(batch.req_ids)
        self.steps += 1
        # Host schedule contains pre-AV lengths. Only the device boundaries
        # identify the actual per-request split, including zero-budget rows.
        indices = np.flatnonzero(drafts)
        proposed = np.asarray(drafts)[indices]
        limits = (
            np.array([caps.get(batch.req_ids[i], -1) for i in indices])
            if caps
            else np.full(rounds, -1)
        )
        cap = int(limits[0]) if np.all(limits == limits[0]) else -1
        prefill = getattr(batch, "is_prefilling_np", None)
        mixed = bool(np.any(prefill)) if prefill is not None else rounds < active
        key = (active, cap, mixed)
        width = int(proposed.max()) + 1
        if key not in self.details:
            self.details[key] = [
                0,
                0,
                0,
                0,
                0,
                sampled.new_zeros(4, dtype=torch.long),
                {},
            ]
        detail = self.details[key]
        detail[0] += 1
        detail[1] += rounds
        detail[2] += int(proposed.sum())
        detail[3] += int(batch.num_draft_tokens)
        detail[4] += int((limits == proposed).sum())
        counters = detail[5]
        counts = sampled[:active].long().clamp_min(0)
        counters[0].add_(counts.sum())
        counters[1].add_((counts - 1).clamp_min(0).sum())
        if timed:
            counters[2].add_(counts.sum())
        starts = getattr(batch, "query_start_loc", None)
        scheduled = getattr(batch, "num_scheduled_tokens", None)
        if starts is None or scheduled is None:
            detail[4] -= int((limits == proposed).sum())
            return key
        base = np.asarray(scheduled)[indices] - proposed
        metadata = torch.from_numpy(np.stack((indices, base, proposed, limits))).to(
            device=sampled.device, dtype=torch.long, non_blocking=True
        )
        ids, base_gpu, draft, limit = metadata.unbind()
        verified = starts[: active + 1].diff().long().index_select(0, ids) - base_gpu
        if timed and self.capture_shapes:
            # Device scalar only. Transfer together at the reporting boundary.
            self.positions.append((key, (starts[active] - starts[0]).clone()))
        accepted = (counts.index_select(0, ids) - 1).clamp_min(0)
        counters[3].add_(((draft == limit) & (verified == limit)).sum())
        if width not in detail[6]:
            detail[6][width] = sampled.new_zeros((3, width + 1), dtype=torch.long)
        hist = detail[6][width]
        values = torch.stack((verified, accepted, draft))
        valid = (verified >= 0) & (verified <= draft) & (accepted <= verified)
        # Reserve an overflow bin for incompatible layouts, never clamp them
        # into a real length.
        bins = torch.where(valid[None, :], values, width)
        hist.scatter_add_(1, bins, torch.ones_like(bins))
        return key

    def snapshots(self, cursors=None):
        self.flush()
        last = (cursors or {}).get(self.worker, 0)
        while self.history and self.history[0]["sequence"] <= last:
            self.history.popleft()
        self._seal()
        return list(self.history)

    def _seal(self):
        if not self.pending:
            return
        self.sequence += 1
        self.history.append(
            dict(
                worker=self.worker,
                sequence=self.sequence,
                versions=self.versions,
                rows=list(self.pending.values()),
            )
        )
        self.pending.clear()

    def _accumulate(self, rows):
        for row in rows:
            counts = row["counts"]
            # Keep incomplete schedules and invalid layouts out of clean evidence.
            key = (
                row["batch_size"],
                row["cap"],
                row["mixed"],
                bool(counts.get("invalid_layout_rows")),
                counts["cap_samples"] == counts["draft_requests"],
                counts["draft_tokens"] == row["cap"] * counts["draft_requests"],
            )
            if self.robust_cost and counts["timed_output_tokens"]:
                start = perf_counter()
                accumulate(self.pending.get(key, row), counts)
                counts["cost_worker_ms"] = (perf_counter() - start) * 1000
            if key not in self.pending:
                self.pending[key] = row
                continue
            for size, (ms, n) in row.get("shape_times", {}).items():
                pair = (
                    self.pending[key]
                    .setdefault("shape_times", {})
                    .setdefault(size, [0.0, 0])
                )
                pair[0] += ms
                pair[1] += n
            for field in ("counts", "verify_k", "accepted_k", "scheduled_k"):
                totals = self.pending[key][field]
                for name, value in row[field].items():
                    totals[name] = totals.get(name, 0) + value

    def _snapshot_rows(self):
        from collections import Counter

        rows = []
        # One host transfer per window even if the active batch size changes
        # every round. The rest of this method works with host views.
        tensors = [
            value
            for detail in self.details.values()
            for value in (detail[5], *detail[6].values())
        ]
        aligned = len(self.positions) == len(self.timings) and all(
            pos[0] == timer[0] for pos, timer in zip(self.positions, self.timings)
        )
        if aligned and self.positions:
            tensors.insert(0, torch.stack([v for _, v in self.positions]))
        host = iter(
            torch.cat([t.flatten() for t in tensors])
            .cpu()
            .split([t.numel() for t in tensors])
        )
        sizes = next(host).tolist() if aligned and self.positions else []
        for (active, cap, mixed), detail in self.details.items():
            steps, rounds, drafts, verified, eligible, counters, hists = detail
            outputs, accepted, timed_outputs, hits = next(host).tolist()
            counts = dict(
                steps=steps,
                mixed_steps=steps if mixed else 0,
                active=steps * active,
                draft_requests=rounds,
                draft_tokens=drafts,
                verified_tokens=verified,
                accepted_tokens=accepted,
                effective_output_tokens=outputs,
                cap_samples=eligible,
                cap_hits=hits,
                timed_output_tokens=timed_outputs,
                timed_rounds=0,
                timed_ms=0.0,
            )
            shapes = {}
            for index, (key, start, end) in enumerate(self.timings):
                if key == (active, cap, mixed):
                    end.synchronize()
                    ms = start.elapsed_time(end)
                    counts["timed_ms"] += ms
                    if (
                        sizes
                        and not mixed
                        and active <= sizes[index] <= active * (cap + 1)
                    ):
                        pair = shapes.setdefault(str(int(sizes[index])), [0.0, 0])
                        pair[0] += ms
                        pair[1] += 1
                    counts["timed_rounds"] += 1
            row = dict(
                batch_size=active,
                mixed=mixed,
                cap=cap,
                counts=counts,
                shape_times=shapes,
                verify_k=Counter(),
                accepted_k=Counter(),
                scheduled_k=Counter(),
            )
            for hist in hists.values():
                for name, values in zip(
                    ("verify_k", "accepted_k", "scheduled_k"),
                    next(host).view(hist.shape).tolist(),
                    strict=True,
                ):
                    row[name].update(dict(enumerate(values[:-1])))
                    if name == "verify_k":
                        counts["invalid_layout_rows"] = (
                            counts.get("invalid_layout_rows", 0) + values[-1]
                        )
            if counts.get("invalid_layout_rows"):
                counts["cap_samples"] = counts["cap_hits"] = 0
            for name in ("verify_k", "accepted_k", "scheduled_k"):
                row[name] = {str(k): n for k, n in row[name].items()}
            rows.append(row)
        return rows

    def report(self, snapshot=None):
        if not self.steps:
            return {}
        rows = {"all": [0] * 6}
        for item in snapshot if snapshot is not None else self._snapshot_rows():
            stats = item["counts"]
            bucket = 1 << (item["batch_size"] - 1).bit_length()
            for row in (rows.setdefault(bucket, [0] * 6), rows["all"]):
                for i, name in enumerate(
                    (
                        "steps",
                        "active",
                        "draft_requests",
                        "draft_tokens",
                        "verified_tokens",
                        "accepted_tokens",
                    )
                ):
                    row[i] += stats[name]
        result = {}
        for bucket, (steps, active, rounds, drafts, verified, kept) in rows.items():
            result[str(bucket)] = {
                "steps": steps,
                "draft_requests": rounds,
                "mean_active_requests": active / steps,
                "mean_draft_k": drafts / rounds,
                "mean_verify_k": verified / rounds,
                "mean_accepted_k": kept / rounds,
                "verification_ratio": verified / drafts,
                "verification_efficiency": kept / verified if verified else None,
                "verification_tokens_saved": drafts - verified,
            }
        return result

    def flush(self):
        if self.steps:
            snapshot = self._snapshot_rows()
            self._accumulate(snapshot)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "spec_decode/verification %s", json.dumps(self.report(snapshot))
                )
            self.details.clear()
            self.timings.clear()
            self.positions.clear()
            self.steps = 0


def install_verification_metrics(
    interval, profile_interval=16, robust_cost=False, *, ascend=False
):
    try:
        from vllm.distributed import get_tensor_model_parallel_rank
        from .speculation_device import runner_class

        GPUModelRunner = runner_class(ascend)
    except (ImportError, AttributeError):
        logger.warning("Verification metrics unavailable without vLLM MRV2")
        return
    original = getattr(GPUModelRunner, "sample", None)
    if not callable(original) or getattr(original, "_speco_metrics", False):
        return

    @wraps(original)
    def sample(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if getattr(self, "_speco_metrics_disabled", False):
            return result
        try:
            metrics = getattr(self, "_speco_verification_metrics", None)
            if metrics is None:
                if get_tensor_model_parallel_rank() != 0:
                    self._speco_metrics_disabled = True
                    return result
                metrics = self._speco_verification_metrics = VerificationMetrics(
                    robust_cost,
                    capture_shapes=getattr(self, "adaptive_verification", None)
                    is not None,
                )
            batch = args[1] if len(args) > 1 else kwargs["input_batch"]
            # AV can be initialized after the metrics object is constructed.
            metrics.capture_shapes = (
                getattr(self, "adaptive_verification", None) is not None
            )
            versions = (
                getattr(self, "_speco_actor_sync_version", 0),
                getattr(self, "_speco_online_draft_revision", 0),
                getattr(self, "_speco_policy_version", 0),
            )
            self._speco_metric_key = metrics.record(
                batch,
                result[1],
                caps=getattr(self, "_speco_pending_caps", None),
                versions=versions,
                timed=getattr(self, "_speco_timer", None) is not None,
            )
            if metrics.steps >= interval and not wrapped_round:
                metrics.flush()
        except Exception:
            self._speco_metrics_disabled = True
            logger.exception("Disabling incompatible MRV2 verification metrics")
        return result

    sample._speco_metrics = True
    GPUModelRunner.sample = sample
    execute = getattr(GPUModelRunner, "execute_model", None)
    finish = getattr(GPUModelRunner, "sample_tokens", None)
    wrapped_round = callable(execute) and callable(finish)
    if not wrapped_round:
        return

    @wraps(execute)
    def execute_model(self, *args, **kwargs):
        self._speco_timer = None
        self._speco_metric_key = None
        if profile_interval and not getattr(self, "_speco_metrics_disabled", False):
            index = getattr(self, "_speco_metric_round", 0)
            self._speco_metric_round = index + 1
            if index % profile_interval == 0:
                try:
                    if get_tensor_model_parallel_rank() != 0:
                        self._speco_metrics_disabled = True
                    else:
                        api = torch.get_device_module(self.device)
                        start, end = (
                            api.Event(enable_timing=True),
                            api.Event(enable_timing=True),
                        )
                        start.record()
                        self._speco_timer = (start, end)
                except Exception:
                    self._speco_timer = None
        schedule = kwargs.get("scheduler_output", args[0] if args else None)
        self._speco_proposal_limit = getattr(
            schedule, "num_spec_tokens_to_schedule", None
        )
        return execute(self, *args, **kwargs)

    @wraps(finish)
    def sample_tokens(self, *args, **kwargs):
        state = getattr(self, "execute_model_state", None)
        result = finish(self, *args, **kwargs)
        metrics = getattr(self, "_speco_verification_metrics", None)
        if metrics is None or getattr(self, "_speco_metrics_disabled", False):
            return result
        try:
            timer = getattr(self, "_speco_timer", None)
            key = getattr(self, "_speco_metric_key", None)
            if timer and key is not None:
                timer[1].record()
                metrics.timings.append((key, *timer))
            # This round's proposal limit applies to the *next* verification.
            limit = getattr(
                state,
                "num_spec_tokens_to_schedule",
                getattr(self, "_speco_proposal_limit", None),
            )
            # Missing or interrupted rounds are excluded from cap-hit statistics.
            pending = {}
            if state is not None and isinstance(limit, int):
                for rid in state.input_batch.req_ids:
                    pending[rid] = limit
            self._speco_pending_caps = pending
            self._speco_timer = self._speco_metric_key = None
            if metrics.steps >= interval:
                metrics.flush()
        except Exception:
            self._speco_metrics_disabled = True
            logger.exception("Disabling incompatible MRV2 round metrics")
        return result

    GPUModelRunner.execute_model = execute_model
    GPUModelRunner.sample_tokens = sample_tokens
