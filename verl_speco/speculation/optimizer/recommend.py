# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Generate per-engine reports only. No scheduler handles enter this module."""

from .decision import decide
from .history import History
from .matrix import compress, expand


class ScheduleOptimizer:
    def __init__(self, options):
        self.options = options
        self.history = {}
        self.recommendations = {}

    def observe(self, windows):
        changed = set()
        self.recommendations = {}
        for window in windows:
            worker = window["worker"]
            if not window.get("runtime"):
                continue
            if worker not in self.history:
                self.history[worker] = History(self.options.history_windows)
            self.history[worker].append(window)
            changed.add(worker)
        updates = {}
        for worker in sorted(changed):
            report = self._recommend(self.history[worker])
            updates[worker] = report
        self.recommendations = updates
        return updates

    def _recommend(self, history):
        versions, av, capacity, maximum, schedule = history.signature
        baseline = expand(capacity, maximum, schedule)
        candidate = baseline.copy()
        measured = baseline.copy()
        mode = "av_guided" if av else "empirical"
        report = dict(
            mode=mode,
            versions=versions,
            sequence=history.sequence,
            current=compress(baseline),
            candidate=compress(baseline),
            recommended=compress(baseline),
            decision="hold",
            changes=[],
        )
        if self.options.mode not in ("auto", mode):
            return dict(report, reason="runtime_mode_mismatch")
        evidence = history.evidence(self.options.min_samples)
        before = after = 0.0
        supported = 0
        for b, stats in sorted(evidence.items()):
            current = baseline[b - 1]
            if current not in stats:
                continue
            supported += 1
            choice = decide(stats, current, maximum, av, self.options)
            if not choice:
                continue
            report["changes"].append(dict(batch_size=b, current_k=current, **choice))
            candidate[b - 1] = choice["k"]
            if choice["reason"] == "measured":
                measured[b - 1] = choice["k"]
                before += choice["before_ms_per_token"] * choice["output_tokens"]
                after += choice["after_ms_per_token"] * choice["output_tokens"]
        report.update(
            candidate=compress(candidate),
            recommended=compress(measured),
            supported_batch_sizes=supported,
        )
        if before:
            report.update(decision="recommend", measured_region_gain=1 - after / before)
        elif report["changes"]:
            report.update(decision="probe", reason="missing_matched_timings")
        else:
            report["reason"] = (
                "insufficient_samples" if not supported else "no_improvement"
            )
        return report
