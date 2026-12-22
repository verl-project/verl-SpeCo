# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import json
import logging

from .capabilities import resolve_capabilities
from .config import WorkloadConfig
from .policies.heuristic import dynamic_k_schedule
from .state import FeedbackState
from .types import DrafterProfile, SpeculationPlan, Support

logger = logging.getLogger(__name__)


class SpeculationController:
    def __init__(self, config: WorkloadConfig):
        self.config = config
        self.state = FeedbackState()
        self.optimizer = None
        self.publisher = None
        if config.enabled and config.optimizer.enabled:
            from .optimizer.recommend import ScheduleOptimizer

            self.optimizer = ScheduleOptimizer(config.optimizer)
            if config.optimizer.publication == "online":
                from .publication import OnlinePublisher

                self.publisher = OnlinePublisher(config.optimizer)

    def observe(self, windows):
        """Keep disjoint evidence for later policy decisions. Logging can pool it."""
        from collections import defaultdict
        from .feedback import summarize

        grouped = defaultdict(list)
        buckets = defaultdict(list)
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
        self.state.cursors = cursors
        self.state.latest = latest
        metrics = {"spec_decode/" + name: value for name, value in report.items()}
        if self.optimizer is not None:
            self.optimizer.recommendations = {}
            try:
                updates = self.optimizer.observe(fresh)
                metrics["speculation_optimizer/missing_runtime_windows"] = sum(
                    not w.get("runtime") for w in fresh
                )
                for decision in ("hold", "probe", "recommend"):
                    metrics[f"speculation_optimizer/{decision}_engines"] = sum(
                        item["decision"] == decision for item in updates.values()
                    )
                for worker, item in updates.items():
                    logger.info(
                        "[SpeculationOptimizer] worker=%s %s", worker, json.dumps(item)
                    )
                if len(updates) == 1:
                    item = next(iter(updates.values()))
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
        if len(rows) == 1:
            return SpeculationPlan("fixed", "single tier")
        return SpeculationPlan(
            "heuristic", "startup", tuple((lo, hi, k) for lo, hi, k in rows)
        )
