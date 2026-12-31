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
        self.require_timings = False
        self.gen_s = self.step_s = None
        self.gen_unit = self.tail_s = None
        self.sample_interval = 1
        self.recommendations = {}

    def observe(self, windows):
        changed = set()
        self.recommendations = {}
        runtime_windows = [w for w in windows if w.get("runtime")]
        single_worker = len({w["worker"] for w in runtime_windows}) == 1
        total_steps = (
            sum(
                r.get("counts", {}).get("steps", 0)
                for w in runtime_windows
                for r in w.get("rows", ())
            )
            if single_worker
            else 0
        )
        last_window = runtime_windows[-1] if single_worker else None
        for window in windows:
            worker = window["worker"]
            if not window.get("runtime"):
                continue
            if worker not in self.history:
                self.history[worker] = History(
                    1
                    if self.options.adaptive_intervals
                    else self.options.history_windows
                )
            history = self.history[worker]
            history.append(window)
            history.sample_interval = self.sample_interval
            history.require_timings = self.require_timings
            window_steps = (
                sum(r.get("counts", {}).get("steps", 0) for r in window.get("rows", ()))
                if single_worker
                else 0
            )
            use_step_timings = len(runtime_windows) == 1 or (
                window is last_window
                and total_steps > 0
                and window_steps >= 0.9 * total_steps
            )
            history.step_s = self.step_s if use_step_timings else None
            history.gen_s = self.gen_s if use_step_timings else None
            history.gen_unit = self.gen_unit if use_step_timings else None
            history.tail_s = self.tail_s if use_step_timings else None
            diag = window.get("diagnostics", {})
            history.monitor_ms = sum(
                diag.get(key, 0) for key in ("snapshot_ms", "gpu_query_ms")
            )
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
        current = compress(baseline)
        mode = "av_guided" if av else "empirical"
        report = {
            "mode": mode,
            "versions": versions,
            "sequence": history.sequence,
            "current": current,
            "candidate": [row.copy() for row in current],
            "recommended": [row.copy() for row in current],
            "decision": "hold",
            "changes": [],
        }
        if self.options.mode not in ("auto", mode):
            return dict(report, reason="runtime_mode_mismatch")
        if self.options.adaptive_intervals:
            from .buckets import plan

            return plan(history, baseline, report, self.options)
        candidate = baseline.copy()
        measured = baseline.copy()
        evidence = history.evidence(self.options)
        assessments = [
            s["assessment"]
            for group in evidence.values()
            for s in group.values()
            if "assessment" in s
        ]
        if assessments:
            report.update(
                cost_eval_ms=sum(a["eval_ms"] for a in assessments),
                cost_windows=sum(a["windows"] for a in assessments),
                cost_outliers=sum(a["outliers"] for a in assessments),
                unstable_buckets=sum(not a["stable"] for a in assessments),
            )
        before = after = 0.0
        supported = 0
        filtered = 0
        # Normalize over observed current-policy load, including non-candidates.
        total_ms = sum(
            stats.get(baseline[b - 1], {}).get("timed_ms", 0)
            for b, stats in evidence.items()
        )
        for b, stats in sorted(evidence.items()):
            current = baseline[b - 1]
            if current not in stats:
                continue
            if not stats[current].get("assessment", {}).get("stable", True):
                continue
            supported += 1
            eligible = {
                k: s for k, s in stats.items() if k == current or history.covered(b, k)
            }
            filtered += len(stats) - len(eligible)
            choice = decide(eligible, current, maximum, av, self.options)
            if not choice:
                continue
            if not history.covered(b, choice["k"]):
                filtered += 1
                continue
            target = stats.get(choice["k"], {}).get("assessment")
            if target is not None and not target["stable"]:
                continue
            share = stats[current].get("timed_ms", 0) / total_ms if total_ms else 0.0
            report["changes"].append(
                dict(
                    batch_size=b,
                    current_k=current,
                    time_share=share,
                    priority=share * choice.get("gain", 1.0),
                    **choice,
                )
            )
            candidate[b - 1] = choice["k"]
            if choice["reason"] == "measured":
                measured[b - 1] = choice["k"]
                before += choice["before_ms_per_token"] * choice["output_tokens"]
                after += choice["after_ms_per_token"] * choice["output_tokens"]
        report.update(
            candidate=compress(candidate),
            recommended=compress(measured),
            supported_batch_sizes=supported,
            graph_filtered=filtered,
        )
        report["changes"].sort(
            key=lambda c: (c["reason"] == "measured", c["priority"]), reverse=True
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
