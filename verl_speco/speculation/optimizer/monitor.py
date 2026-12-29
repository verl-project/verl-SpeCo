# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Matched BS, paired window estimates. Unmatched or stale samples never vote."""

from dataclasses import dataclass, field
from math import sqrt
from statistics import median


def control_factor(controls):
    # Cap leverage so a single expensive shape cannot set the correction.
    weights = [sqrt(ms * rounds) for _, ms, rounds in controls]
    # Even with highly skewed weights the heaviest BS stays below half.
    cap = min(1.5 * median(weights), 0.99 * sum(sorted(weights)[:-1]))
    ranked = sorted(
        (r, min(w, cap)) for (r, _, _), w in zip(controls, weights, strict=True)
    )
    half = sum(w for _, w in ranked) / 2
    cumulative = 0
    for ratio, weight in ranked:
        cumulative += weight
        if cumulative >= half:
            return ratio
    raise ValueError("empty controls")


@dataclass
class Evidence:
    reference: dict
    end: int
    sequence: int
    monitor: object
    gen_unit: float | None = None
    tail_s: float | None = None
    gen_s: float | None = None
    step_s: float | None = None
    safety: dict = field(default_factory=dict)
    valid: dict = field(default_factory=dict)
    projected_net_s: float | None = None
    gains: list = field(default_factory=list)
    net_windows: list = field(default_factory=list)
    seen: int = 0
    overhead_ms: float = 0.0
    execution_net_ms: float = 0.0
    intervals: tuple = ()
    excluded: set = field(default_factory=set)

    def _target(self, trial, batch):
        if not self.intervals:
            return trial.k if trial.batch <= batch <= self.end else None
        return next((k for lo, hi, _, k in self.intervals if lo <= batch <= hi), None)

    def observe(self, t, history, options):
        if not hasattr(history, "points"):
            return None, "missing_feedback"
        if history.sequence <= self.sequence:
            return None, "missing_feedback"
        self.sequence = history.sequence
        self.seen += 1
        treated, controls = [], []
        matched_current = []
        target_ms = 0
        drifted = 0
        for b, p in self.reference.items():
            if b in self.excluded:
                continue
            target = self._target(t, b)
            if target:
                target_ms += p["ms"]
            q = history.points.get(b)
            if not q or q["k"] != (target or p["k"]):
                continue
            if t.av:
                # Compare both windows at their common observable cap.
                cap = min(p["k"], q["k"])

                def distribution(point, cap=cap):
                    bins = [0.0] * (cap + 1)
                    for j, n in point["verified"].items():
                        bins[min(j, cap)] += n / point["n"]
                    return bins

                distance = (
                    sum(
                        abs(x - y)
                        for x, y in zip(distribution(p), distribution(q), strict=True)
                    )
                    / 2
                )
                if distance > options.max_cost_dispersion or (
                    not target
                    and abs(q["verify"] - p["verify"]) > max(0.5, 0.25 * p["verify"])
                ):
                    drifted += 1
                    continue
            if target:
                matched_current.append((p["cost"] / q["cost"], q["ms"]))
            pair = (q["cost"] / p["cost"], p["ms"], min(q["rounds"], p["rounds"]))
            (treated if target else controls).append(pair)
        t.diagnostics = {
            "trial_valid_windows": len(self.gains),
            "control_count": len(controls),
            "trial_windows": self.seen,
        }
        # Raw durations depend on workload size. Only a severe sustained
        # increase may veto without matching the workload.
        previous_gen = self.safety.pop("gen", None)
        changes = {}
        if t.av:
            t.diagnostics["av_drifted_bs"] = drifted
        for name, baseline, current in (
            ("gen", self.gen_unit, history.gen_unit),
            ("tail", self.tail_s, history.tail_s),
            ("gen_time", self.gen_s, getattr(history, "gen_s", None)),
            ("step_time", self.step_s, getattr(history, "step_s", None)),
        ):
            if not baseline:
                continue
            self.valid.setdefault(name, [])
            if not current or not 0 < current < float("inf"):
                self.safety.pop(name, None)
                continue
            change = current / baseline - 1
            changes[name] = change
            if name == "gen":
                continue
            threshold = max(0.30, 3 * options.max_regression)
            previous = self.safety.get(name, 0)
            if change >= threshold:
                self.safety[name] = change
            else:
                self.safety.pop(name, None)
            if min(previous, change) >= threshold:
                t.rollback = True
                return None, name + "_regression"
        matched = sum(w for _, w, _ in treated)
        if (
            not t.av
            and len(self.intervals) <= 1
            and t.batch < self.end
            and (
                matched < 0.6 * target_ms
                or sum(n for _, _, n in treated) < options.min_timed_rounds
            )
        ):
            # Continuous batching visits each intermediate BS only briefly per step.
            # When exact-BS overlap is sparse, compare the pooled interval cost only
            # if the interval's workload-weighted mean BS stayed comparable.
            ref_in = [
                (b, p)
                for b, p in self.reference.items()
                if t.batch <= b <= self.end and p["ms"] > 0 and p["cost"] > 0
            ]
            cur_in = [
                (b, q)
                for b, q in history.points.items()
                if t.batch <= b <= self.end
                and q["k"] == t.k
                and q["ms"] > 0
                and q["cost"] > 0
            ]
            cur_ms = sum(q["ms"] for _, q in cur_in)
            cur_rounds = sum(q["rounds"] for _, q in cur_in)
            ref_ms = sum(p["ms"] for _, p in ref_in)
            if (
                ref_in
                and cur_in
                and cur_rounds >= options.min_timed_rounds
                and cur_ms >= 0.3 * target_ms
                and ref_ms > 0
            ):
                mean_ref_b = sum(b * p["ms"] for b, p in ref_in) / ref_ms
                mean_cur_b = sum(b * q["ms"] for b, q in cur_in) / cur_ms
                if abs(mean_cur_b - mean_ref_b) / max(1.0, mean_ref_b) <= 0.10:
                    ref_cost = ref_ms / sum(p["ms"] / p["cost"] for _, p in ref_in)
                    cur_cost = cur_ms / sum(q["ms"] / q["cost"] for _, q in cur_in)
                    treated = [(cur_cost / ref_cost, ref_ms, cur_rounds)]
                    matched_current = [(ref_cost / cur_cost, cur_ms)]
                    matched = ref_ms
        if (
            matched < 0.6 * target_ms
            or sum(n for _, _, n in treated) < options.min_timed_rounds
        ):
            return None, "insufficient_samples"
        if not t.av and (
            len(controls) < options.min_control_groups
            or sum(n for _, _, n in controls) < options.min_timed_rounds
        ):
            matched_ctrl_bs = {
                b
                for b, p in self.reference.items()
                if b not in self.excluded
                and self._target(t, b) is None
                and b in history.points
                and history.points[b]["k"] == p["k"]
            }
            ref_buckets = {}
            cur_buckets = {}
            for b, p in self.reference.items():
                if (
                    b not in self.excluded
                    and self._target(t, b) is None
                    and b not in matched_ctrl_bs
                ):
                    key = (max(3, (b - 1).bit_length()), p["k"])
                    ref_buckets.setdefault(key, []).append((b, p))
            for b, q in history.points.items():
                if (
                    b not in self.excluded
                    and self._target(t, b) is None
                    and b not in matched_ctrl_bs
                ):
                    key = (max(3, (b - 1).bit_length()), q["k"])
                    cur_buckets.setdefault(key, []).append((b, q))
            for key, ref_group in ref_buckets.items():
                cur_group = cur_buckets.get(key)
                if not cur_group:
                    continue
                ref_ms = sum(p["ms"] for _, p in ref_group)
                cur_ms = sum(q["ms"] for _, q in cur_group)
                if ref_ms <= 0 or cur_ms <= 0:
                    continue
                mean_ref_b = sum(b * p["ms"] for b, p in ref_group) / ref_ms
                mean_cur_b = sum(b * q["ms"] for b, q in cur_group) / cur_ms
                if abs(mean_cur_b - mean_ref_b) / max(1.0, mean_ref_b) > 0.10:
                    continue
                ref_cost = ref_ms / sum(p["ms"] / p["cost"] for _, p in ref_group)
                cur_cost = cur_ms / sum(q["ms"] / q["cost"] for _, q in cur_group)
                rounds = min(
                    sum(p["rounds"] for _, p in ref_group),
                    sum(q["rounds"] for _, q in cur_group),
                )
                if rounds > 0:
                    controls.append((cur_cost / ref_cost, ref_ms, rounds))
            t.diagnostics["control_count"] = len(controls)
        if (
            sum(n for _, _, n in controls) < options.min_timed_rounds
            or len(controls) < 2
        ):
            return None, "missing_control"
        # Extra rounds improve precision but cannot replace independent controls.
        if (
            len(controls) < options.min_control_groups
            and sum(n for _, _, n in controls)
            < options.min_cost_windows * options.min_control_groups
        ):
            return None, "missing_control"
        # A high-load outlier cannot set the correction on its own.
        ratios = [r for r, _, _ in controls]
        center = median(ratios)
        factor = control_factor(controls) if len(controls) > 2 else center
        if len(controls) == 2:
            if max(ratios) / min(ratios) - 1 > options.min_improvement:
                return None, "unstable_controls"
            # Without a comparable end-to-end signal, a sparse pair may
            # penalize suspected slowdowns but cannot manufacture a gain.
            factor = (
                min(ratios) if self.gen_unit and history.gen_unit else min(1.0, *ratios)
            )

        noise = median(abs(r / center - 1) for r in ratios)
        if noise > options.max_cost_dispersion:
            return None, "unstable_controls"
        if any(key not in changes for key in self.valid):
            return None, "insufficient_samples"
        ratio = sum(r * w for r, w, _ in treated) / matched
        # Price the trial's output mix at both schedules. Reference weights
        # are useful for diagnosing BS drift but do not describe this window.
        current_ms = sum(ms for _, ms in matched_current)
        reference_ms = sum(inverse * ms for inverse, ms in matched_current)
        counterfactual_ms = factor * reference_ms
        gain = 1 - current_ms / counterfactual_ms
        gross = (counterfactual_ms - current_ms) * history.sample_interval
        if len(controls) == 2 and gain > 0:
            gain = max(0, gain - options.min_improvement / 2)
            gross = gain * counterfactual_ms * history.sample_interval
        t.diagnostics["reference_mix_gain"] = 1 - ratio / factor
        t.diagnostics["window_local_gain"] = gain
        t.price = t.baseline * ratio
        self.gains.append(gain)
        for name, change in changes.items():
            series = self.valid[name]
            series.append(change)
            t.diagnostics[name + "_regression"] = median(series)
            if name in ("gen_time", "step_time"):
                phase = name.removesuffix("_time")
                baseline = getattr(self, phase + "_s")
                saved = -sum(series) * baseline
                t.diagnostics[phase + "_observed_gain"] = -sum(series) / len(series)
                t.diagnostics[phase + "_observed_saved_s"] = saved
                t.diagnostics[phase + "_valid_steps"] = len(series)
        # Charge measured publication and monitoring costs against observed
        # execution time. No credit for unmatched BS or unmeasured phases.
        # Reallocate the single publish cost across valid windows as the
        # trial extends. Unmatched windows never contribute savings.
        self.execution_net_ms += gross - history.monitor_ms
        self.net_windows.append(
            (gross - history.monitor_ms, max(1, history.duration_ms + gross))
        )
        share_ms = self.overhead_ms / len(self.net_windows)
        global_gains = [
            (saved - share_ms) / duration for saved, duration in self.net_windows
        ]
        cumulative_ms = self.execution_net_ms - self.overhead_ms
        positive = sum(x > 0 for x in global_gains)
        mid = median(self.gains)
        margin = median(abs(x - mid) for x in self.gains)
        global_mid = median(global_gains)
        floor = global_mid - median(abs(x - global_mid) for x in global_gains)
        t.diagnostics.update(
            trial_valid_windows=len(self.gains),
            control_ratio=factor,
            adjusted_gain=mid,
            gain_margin=margin,
            window_net_gain=global_gains[-1],
            cumulative_net_ms=cumulative_ms,
            positive_windows=positive,
            estimated_net_gain=global_mid,
            net_gain_floor=floor,
            gen_time_available=int(history.has_gen),
        )
        # A rolling guard must also detect regressions after an initially good run.
        if len(self.gains) >= 2 and max(self.gains[-2:]) <= -options.max_regression:
            return max(self.gains[-2:]), ""
        if (
            len(controls) >= max(options.min_control_groups, 6)
            and noise <= options.max_cost_dispersion / 2
            and gain <= -max(0.15, 3 * options.max_regression)
        ):
            return gain, ""
        gen_change = changes.get("gen")
        if gen_change is not None and gen_change >= options.max_regression:
            self.safety["gen"] = gen_change
            if previous_gen is not None:
                t.rollback = True
                return None, "gen_regression"
        if len(self.gains) < options.trial_steps:
            return None, "insufficient_samples"
        if -options.max_regression < mid < options.min_improvement and any(
            len(self.valid.get(key, [])) >= options.trial_steps
            and median(self.valid[key]) <= -options.max_regression
            for key in ("gen", "gen_time", "step_time")
        ):
            # End-to-end improvement alone cannot authorize a policy change.
            return None, "conflicting_gain"
        if mid >= options.min_improvement:
            if not self._end_to_end_ok(t, options):
                return None, "uncertain_gain"
            if mid - margin < options.min_improvement:
                t.diagnostics["gain_blocked/local_dispersion"] = 1
                return None, "uncertain_gain"
            if floor <= 0 or cumulative_ms <= 0:
                t.diagnostics["gain_blocked/net_savings"] = 1
                return None, "uncertain_gain"
            if floor < 0.015 and not self._small_gain_ok(
                t, options, floor, global_gains, positive
            ):
                return None, "uncertain_gain"
        return mid, ""

    def _end_to_end_ok(self, t, options):
        has_gen_unit = (
            len(self.valid.get("gen", ())) >= options.trial_steps
            and median(self.valid["gen"]) <= 0
        )
        for name, series in self.valid.items():
            if len(series) < options.trial_steps or median(series) > 0:
                t.diagnostics["gain_blocked/signal"] = 1
                return False
            if name in ("gen_time", "step_time"):
                # Raw wall-clock sum is sensitive to single-step response-length
                # spikes in RL rollouts; when token-normalized gen_unit already
                # confirms improvement, rely on the outlier-robust median instead.
                if not has_gen_unit and sum(series) >= 0:
                    t.diagnostics["gain_blocked/total_time"] = 1
                    return False
                if name == "step_time":
                    saved_ms = (
                        (
                            -median(series) * len(series)
                            if has_gen_unit
                            else -sum(series)
                        )
                        * self.step_s
                        * 1000
                    )
                    if saved_ms <= self.overhead_ms:
                        t.diagnostics["gain_blocked/step_overhead"] = 1
                        return False
        return True

    def _small_gain_ok(self, t, options, floor, global_gains, positive):
        """Require independent end-to-end evidence for small interval gains."""
        required = ("gen", "gen_time", "step_time")
        minimum = t.time_share * options.min_improvement
        # Allow noise up to 0.1 percentage point, never more than
        # the interval's required gain. Require a two-thirds vote.
        if 3 * positive < 2 * len(global_gains) or min(global_gains) < -min(
            0.001, minimum
        ):
            t.diagnostics["gain_blocked/window_consistency"] = 1
            return False
        if floor < minimum:
            t.diagnostics["gain_blocked/net_floor"] = 1
            return False
        if (
            len(self.gains) < max(3, options.trial_steps)
            or any(
                not self.valid.get(key)
                or median(self.valid[key]) >= 0
                or sum(self.valid[key]) >= 0
                for key in required
            )
            or -sum(self.valid["step_time"]) * self.step_s * 1000 <= self.overhead_ms
        ):
            t.diagnostics["gain_blocked/end_to_end"] = 1
            return False
        return True
