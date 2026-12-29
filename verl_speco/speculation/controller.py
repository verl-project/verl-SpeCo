# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import json
import logging
from dataclasses import dataclass, field

from .capabilities import resolve_capabilities
from .config import WorkloadConfig
from .optimizer.matrix import dynamic_k_schedule
from .types import DrafterProfile, SpeculationPlan, Support

logger = logging.getLogger(__name__)


@dataclass
class FeedbackState:
    # Per worker incarnation. A restarted engine can start its sequence at zero.
    cursors: dict[str, int] = field(default_factory=dict)
    latest: dict = field(default_factory=dict)


class SpeculationController:
    def __init__(self, config: WorkloadConfig):
        self.config = config
        self.state = FeedbackState()
        self.optimizer = None
        self.publisher = None
        if config.enabled and config.optimizer.enabled:
            from .optimizer.recommend import ScheduleOptimizer

            self.optimizer = ScheduleOptimizer(config.optimizer)
            self.optimizer.sample_interval = max(1, config.profile_interval)
            if config.optimizer.publication == "online":
                from .publication import OnlinePublisher

                self.publisher = OnlinePublisher(config.optimizer)

    def observe(self, windows, *, warmup=False):
        """Keep disjoint evidence for later policy decisions. Logging can pool it."""
        from collections import defaultdict

        from .feedback import summarize

        grouped = defaultdict(list)
        buckets = defaultdict(list)
        planned = defaultdict(list)
        cursors = self.state.cursors.copy()
        missed = 0
        fresh = []
        for window in sorted(windows, key=lambda w: (w["worker"], w["sequence"])):
            worker, seq = window["worker"], window["sequence"]
            previous = cursors.get(worker, 0)
            if seq <= previous:
                continue
            missed += seq - previous - 1
            cursors[worker] = seq
            fresh.append(window)
            for row in window["rows"]:
                key = (
                    worker,
                    *window["versions"],
                    row["batch_size"],
                    row["cap"],
                    row["mixed"],
                )
                grouped[key].append(row)
                if row["cap"] > 0:
                    planned[row["cap"]].append(row)
                if self.config.detailed_metrics:
                    bucket = 1 << (row["batch_size"] - 1).bit_length()
                    buckets[bucket].append(row)
        if not grouped:
            return {}
        latest = {key: summarize(rows) for key, rows in grouped.items()}
        report = summarize([row for rows in grouped.values() for row in rows])
        report["missed_windows"] = missed
        for i, name in enumerate(
            ("actor_version", "drafter_version", "policy_version"), 1
        ):
            values = {key[i] for key in grouped}
            if len(values) == 1:
                report[name] = values.pop()
            else:
                report[name + "_count"] = len(values)
        for bucket, rows in buckets.items():
            for name, value in summarize(rows).items():
                report[f"bs_le_{bucket}/{name}"] = value
        for k, rows in planned.items():
            stats = summarize(rows)
            prefix = f"planned_k_{k}/"
            for name, value in stats.items():
                if name.startswith("verify_k_histogram/") or name in (
                    "draft_requests",
                    "mean_verify_k",
                    "verification_efficiency",
                    "cap_hit_rate",
                ):
                    report[prefix + name] = value
            if stats["draft_tokens"]:
                report[prefix + "clip_ratio"] = (
                    stats["verification_tokens_saved"] / stats["draft_tokens"]
                )
                report[prefix + "acceptance_rate"] = (
                    stats["accepted_tokens"] / stats["draft_tokens"]
                )
        av = {w["runtime"]["av"] for w in fresh if "av" in (w.get("runtime") or {})}
        if len(av) == 1:
            report["av_active"] = int(av.pop())
            if report["av_active"]:
                report["av_zero_verify_warning"] = int(
                    report.get("zero_verify_ratio", 0)
                    >= self.config.optimizer.zero_verify_warning
                )
        self.state.cursors = cursors
        self.state.latest = latest
        # Keep complete evidence in state and optimizer inputs, independently of logging.
        metrics = {
            "spec_decode/" + name: value
            for name, value in report.items()
            if self.config.detailed_metrics or "_histogram/" not in name
        }
        if self.optimizer is not None:
            if warmup:
                metrics["speculation_optimizer/warmup"] = 1
                return metrics
            self.optimizer.recommendations = {}
            if missed:
                self.optimizer.history.clear()
                metrics["speculation_optimizer/incomplete_feedback"] = 1
                return metrics
            try:
                updates = self.optimizer.observe(fresh)
                for key in (
                    "cost_eval_ms",
                    "cost_windows",
                    "cost_outliers",
                    "unstable_buckets",
                    "sparse_buckets",
                    "graph_subranges",
                    "unprofitable_candidates",
                    "cached_round_shapes",
                    "av_cap_blocked",
                    "av_prefix_blocked",
                    "av_shape_rows",
                    "av_shape_samples",
                    "av_shape_eligible_rows",
                ):
                    metrics["speculation_optimizer/" + key] = sum(
                        r.get(key, 0) for r in updates.values()
                    )
                metrics["speculation_optimizer/graph_filtered"] = sum(
                    r.get("graph_filtered", 0) for r in updates.values()
                )
                metrics["speculation_optimizer/missing_runtime_windows"] = sum(
                    not w.get("runtime") for w in fresh
                )
                for decision in ("hold", "probe", "recommend"):
                    metrics[f"speculation_optimizer/{decision}_engines"] = sum(
                        item["decision"] == decision for item in updates.values()
                    )
                for worker, item in updates.items():
                    if item.get("changes") and self.config.optimizer.adaptive_intervals:
                        choice = item["changes"][0]
                        prefix = (
                            "speculation_optimizer/"
                            if len(updates) == 1
                            else f"speculation_optimizer/worker_{worker}/"
                        )
                        metrics[prefix + "candidate_k"] = choice["k"]
                        metrics[prefix + "candidate_bs_min"] = choice["batch_size"]
                        metrics[prefix + "candidate_bs_max"] = choice["end"]
                        for key in (
                            "verification_saving",
                            "advance_loss",
                            "cap_pressure",
                            "shape_gain",
                        ):
                            if choice.get(key) is not None:
                                metrics[prefix + key] = choice[key]
                        if choice.get("probe_gain_prior") is not None:
                            metrics[prefix + "probe_gain_prior"] = choice[
                                "probe_gain_prior"
                            ]
                        if choice["predicted_global_gain"] is not None:
                            metrics[prefix + "predicted_global_gain"] = choice[
                                "predicted_global_gain"
                            ]
                    if item.get("trigger"):
                        key = "speculation_optimizer/trigger/" + item["trigger"]
                        metrics[key] = metrics.get(key, 0) + 1
                    if self.config.detailed_metrics:
                        logger.info(
                            "[SpeculationOptimizer] worker=%s %s",
                            worker,
                            json.dumps(item),
                        )
                if len(updates) == 1:
                    item = next(iter(updates.values()))
                    for name in (
                        "baseline_observations",
                        "baseline_model_pairs",
                        "fixed_max_supported",
                        "fixed_max_gain",
                        "fixed_max_shape_low",
                        "fixed_max_shape_high",
                    ):
                        if item.get(name) is not None:
                            metrics["speculation_optimizer/" + name] = item[name]
                    if "measured_region_gain" in item:
                        metrics["speculation_optimizer/measured_region_gain"] = item[
                            "measured_region_gain"
                        ]
            except Exception:
                logger.exception(
                    "Skipping K recommendation; keeping the current schedule"
                )
        return metrics

    def startup(
        self, profile: DrafterProfile, requests, capacity, k, *, explicit=False
    ):
        if explicit:
            return SpeculationPlan("manual", "preserving explicit schedule")
        if not self.config.enabled or not self.config.dynamic_k:
            return SpeculationPlan("fixed", "automatic K disabled")
        caps = resolve_capabilities(profile)
        if caps.automatic_k != Support.YES:
            return SpeculationPlan("fixed", caps.reason)
        if not requests or not capacity:
            return SpeculationPlan(
                "fixed", "missing batch size, rollout.n or max_num_seqs"
            )
        rows = dynamic_k_schedule(requests, capacity, k)
        # A one-row lookup must still reach the scheduler for online updates.
        return SpeculationPlan(
            "dynamic",
            "maximum K baseline",
            tuple((lo, hi, cap) for lo, hi, cap in rows),
        )
