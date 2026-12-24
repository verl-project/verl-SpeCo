# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Matched BS, paired window estimates. Unmatched or stale samples never vote."""

from dataclasses import dataclass, field
from statistics import median
from math import sqrt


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
    global_gains: list = field(default_factory=list)
    seen: int = 0
    overhead_ms: float = 0.0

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
            target = t.batch <= b <= self.end
            if target:
                target_ms += p["ms"]
            q = history.points.get(b)
            if not q or q["k"] != (t.k if target else p["k"]):
                continue
            if t.av:
                # Compare both windows at their common observable cap.
                cap = min(p["k"], q["k"])

                def distribution(point):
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
        t.diagnostics = dict(
            trial_valid_windows=len(self.gains),
            control_count=len(controls),
            trial_windows=self.seen,
        )
        # All observations may veto an unsafe trial. Only matched observations
        # may contribute to confirmation, including end-to-end timing.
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
            previous = self.safety.get(name, 0)
            self.safety[name] = change
            if min(previous, change) >= options.max_regression:
                t.rollback = True
                return None, name + "_regression"
        matched = sum(w for _, w, _ in treated)
        if (
            matched < 0.6 * target_ms
            or sum(n for _, _, n in treated) < options.min_timed_rounds
        ):
            return None, "insufficient_samples"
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
        gain = 1 - ratio / factor
        if len(controls) == 2 and gain > 0:
            gain = max(0, gain - options.min_improvement / 2)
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
        gross = (
            sum((factor * inverse - 1) * ms for inverse, ms in matched_current)
            * history.sample_interval
        )
        net = (
            gross - history.monitor_ms - self.overhead_ms / options.trial_steps
        ) / max(1, history.duration_ms + max(0, gross))
        self.global_gains.append(net)
        mid = median(self.gains)
        margin = median(abs(x - mid) for x in self.gains)
        global_mid = median(self.global_gains)
        floor = global_mid - median(abs(x - global_mid) for x in self.global_gains)
        t.diagnostics.update(
            trial_valid_windows=len(self.gains),
            control_ratio=factor,
            adjusted_gain=mid,
            gain_margin=margin,
            estimated_net_gain=global_mid,
            net_gain_floor=floor,
            gen_time_available=int(history.has_gen),
        )
        if len(self.gains) < options.trial_steps:
            if len(self.gains) >= 2 and mid + margin <= -options.max_regression:
                return mid, ""
            return None, "insufficient_samples"
        if -options.max_regression < mid < options.min_improvement and any(
            len(self.valid.get(key, [])) >= options.trial_steps
            and median(self.valid[key]) <= -options.max_regression
            for key in ("gen", "gen_time", "step_time")
        ):
            # End-to-end improvement alone cannot authorize a policy change.
            return None, "conflicting_gain"
        if mid >= options.min_improvement:
            for name, series in self.valid.items():
                if len(series) < options.trial_steps or median(series) > 0:
                    return None, "uncertain_gain"
                if name in ("gen_time", "step_time"):
                    if sum(series) >= 0:
                        return None, "uncertain_gain"
                    if (
                        name == "step_time"
                        and -sum(series) * self.step_s * 1000 <= self.overhead_ms
                    ):
                        return None, "uncertain_gain"
        if mid >= options.min_improvement and (
            mid - margin < options.min_improvement or floor < 0.015
        ):
            return None, "uncertain_gain"
        return mid, ""
