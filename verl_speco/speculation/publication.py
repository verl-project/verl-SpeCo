# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Trial one K interval at a time. No serialization or engine dependencies."""

import logging
from dataclasses import dataclass, field

from .optimizer.cost import evaluate

from .optimizer.decision import cost
from .optimizer.matrix import compress, expand

logger = logging.getLogger(__name__)


@dataclass
class Trial:
    worker: str
    version: int
    old: list
    new: list
    batch: int
    k: int
    started: int
    baseline: float
    versions: tuple
    controls: dict
    probe: bool = False
    av: bool = False
    time_share: float = 0.0
    rollback: bool = False
    reason: str = ""
    price: float | None = None
    gain: float | None = None
    baseline_stats: dict = field(default_factory=dict)
    control_stats: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    evidence: object = None


class PublicationError(RuntimeError):
    """Publication outcome is unknown. Do not silently continue training."""


class OnlinePublisher:
    def __init__(self, options):
        self.options = options
        self.trial = None
        self.resume_step = 0
        self.cooldown = options.cooldown_steps
        self.switch_ms = 0.0
        self.last_step = None
        self.failures = {}
        self.probes = []
        self.probe_penalty_until = 0
        self.deferred = None

    def _record_outcome(self, status, trial, old_k):
        # Called only on acknowledged outcomes, including async replies.
        key = (trial.worker, trial.batch, old_k, trial.k, trial.av)
        if trial.evidence:
            pair = (trial.batch, trial.evidence.end, old_k, trial.k)
            monitor = trial.evidence.monitor
            if status == "trial_started":
                monitor.started(pair)
            elif status in ("confirmed", "rolled_back"):
                monitor.finish(pair, trial.gain, status == "confirmed")
                if self.cooldown < self.options.cooldown_steps:
                    monitor.due = min(monitor.due, monitor.tick + self.cooldown + 1)
        if status == "trial_started":
            self.deferred = None
            if trial.probe:
                self.probes.append(self.last_step)
        elif status == "confirmed":
            self.failures.pop(key, None)
            self.probe_penalty_until = 0
        elif status == "rolled_back":
            if trial.probe and trial.reason in (
                "performance_regression",
                "gen_regression",
                "tail_regression",
                "step_time_regression",
                "gen_time_regression",
            ):
                self.probe_penalty_until = (
                    self.last_step + self.options.probe_window_steps
                )
            if trial.evidence and trial.reason in (
                "missing_control",
                "unstable_controls",
                "insufficient_samples",
                "missing_feedback",
            ):
                return
            count = min(4, self.failures.get(key, (0, 0))[0] + 1)
            severity = {
                "performance_regression": 2,
                "gen_regression": 2,
                "tail_regression": 2,
                "insufficient_gain": 1,
            }.get(trial.reason, 0)
            delay = self.options.failure_backoff_steps * (2 ** (count - 1))
            delay = max(1, delay // 2) if not severity else delay * severity
            self.failures[key] = (count, self.last_step + delay + 1)

    def _ranked(self, step, worker, history, report, prices):
        # A deferred measurement is valid only for the same model pair,
        # policy, schedule, AV mode and worker. Refresh the current cost.
        changes = list(report["changes"])
        if self.deferred:
            owner, signature, deadline, saved = self.deferred
            self.deferred = None
            if owner == worker and signature == history.signature and step <= deadline:
                for item in saved:
                    b, old, k = item["batch_size"], item["current_k"], item["k"]
                    baseline = prices.get((b, old))
                    if not baseline or not history.covered(b, k):
                        continue
                    if any(
                        c["batch_size"] == b and c["reason"] == "measured"
                        for c in changes
                    ):
                        continue
                    if (
                        self.options.robust_cost
                        and (b, k) not in prices
                        and k in history.evidence(self.options).get(b, {})
                    ):
                        continue
                    price = prices.get((b, k), item["after_ms_per_token"])
                    gain = 1 - price / baseline
                    if gain > 0 and gain >= self.options.min_improvement:
                        changes.append(
                            dict(item, gain=gain, priority=item["time_share"] * gain)
                        )
        return sorted(
            changes,
            key=lambda c: (c["reason"] == "measured", c.get("priority", 0)),
            reverse=True,
        )

    def _status(self, status, **values):
        logger.info(
            "[SpeculationPublisher] step=%s %s %s", self.last_step, status, values
        )
        return {
            "speculation_optimizer/" + key: value
            for key, value in {status: 1, **values}.items()
        }

    def _decision(self, status, trial):
        old_k = next(k for lo, hi, k in trial.old if lo <= trial.batch <= hi)
        self._record_outcome(status, trial, old_k)
        values = dict(
            time_share=trial.time_share,
            is_probe=int(trial.probe),
            batch_size=trial.batch,
            old_k=old_k,
            trial_k=trial.k,
            policy_version=trial.version,
            baseline_ms_per_token=trial.baseline,
        )
        if trial.evidence:
            if trial.evidence.projected_net_s is not None:
                values["projected_remaining_net_s"] = trial.evidence.projected_net_s
            values["effective_cooldown_steps"] = self.cooldown
            values.update(
                target_bs_min=trial.batch,
                target_bs_max=trial.evidence.end,
                **trial.diagnostics,
            )
        if trial.baseline_stats:
            base = trial.baseline_stats
            values.update(
                baseline_windows=base["windows"],
                baseline_variance=base["variance"],
                baseline_outliers=base["outliers"],
                baseline_raw_ms_per_token=base["raw"],
                **trial.diagnostics,
            )
        if trial.price is not None:
            values["trial_ms_per_token"] = trial.price
        if trial.gain is not None:
            values["trial_gain"] = trial.gain
        if trial.rollback:
            values["rollback_reason/" + trial.reason] = 1
        elif status == "trial_extended":
            values["extension_reason/" + trial.reason] = 1
        logger.warning(
            "[SpeculationPublisher] step=%s decision=%s reason=%s baseline=%s trial=%s metrics=%s",
            self.last_step,
            status,
            trial.reason or status,
            trial.old,
            trial.new,
            values,
        )
        return self._status(status, **values)

    @staticmethod
    def _request(trial, rollback):
        current, target = (trial.new, trial.old) if rollback else (trial.old, trial.new)
        return dict(
            worker=trial.worker,
            version=trial.version,
            current=current,
            target=target,
            rollback=rollback,
        )

    def _commit(self, apply, trial, rollback):
        request = self._request(trial, rollback)
        target = request["target"]
        try:
            reply = apply(request)
            status = reply["status"]
            if status in (
                "busy",
                "unavailable",
                "unsupported",
                "invalid",
                "restored",
                "stale",
                "unchanged",
            ):
                if rollback and status not in ("busy", "restored"):
                    raise PublicationError("cannot verify rollback: " + status)
                return status
            if (
                status != "applied"
                or reply["version"] != trial.version + 1
                or reply["schedule"] != target
            ):
                raise PublicationError("unexpected schedule acknowledgement")
            if trial.evidence:
                self.switch_ms = sum(
                    reply.get(k, 0)
                    for k in ("publication_wait_ms", "publication_core_ms")
                )
                if not rollback:
                    trial.evidence.overhead_ms = self.switch_ms
            trial.version += 1
            return status
        except Exception as exc:
            raise PublicationError(
                "Cannot confirm vLLM K schedule transaction"
            ) from exc

    def _assessments(self, history):
        return {
            (b, k): stats["assessment"]
            for b, group in history.evidence(self.options).items()
            for k, stats in group.items()
            if "assessment" in stats
            and stats["timed_rounds"] >= self.options.min_timed_rounds
        }

    def _prices(self, history):
        return {
            (b, k): price
            for b, stats in history.evidence(self.options).items()
            for k, item in stats.items()
            if (price := cost(item, self.options)) is not None
        }

    def _skip(self, reason):
        logger.warning(
            "[SpeculationPublisher] step=%s skipped=%s", self.last_step, reason
        )
        return self._status("skip_reason/" + reason)

    def advance(
        self,
        step,
        optimizer,
        apply,
        *,
        fresh=True,
        final=False,
        missed_windows=0,
        total_steps=None,
        ack_steps=0,
    ):
        if self.last_step == step:
            return {}
        self.last_step = step
        self.cooldown = self.options.cooldown_steps
        remaining = None
        if (
            self.options.adaptive_intervals
            and isinstance(total_steps, int)
            and total_steps > 0
        ):
            remaining = total_steps - step - ack_steps
            if total_steps <= self.options.short_run_steps:
                self.cooldown = min(
                    self.options.cooldown_steps, self.options.short_cooldown_steps
                )
            if step >= total_steps or (
                not self.trial and remaining < self.options.trial_steps
            ):
                final = True
        if self.trial:
            return self._check_trial(step, optimizer, apply, fresh, final)
        if missed_windows:
            self.deferred = None
            return self._skip("missed_windows")
        if not fresh:
            return self._skip("missing_feedback")
        if final:
            return self._skip("insufficient_remaining_steps")
        if step < self.resume_step:
            result = self._skip("cooldown")
            if len(optimizer.recommendations) == 1:
                owner, report = next(iter(optimizer.recommendations.items()))
                saved = [
                    dict(c) for c in report["changes"] if c["reason"] == "measured"
                ]
                if saved:
                    self.deferred = (
                        owner,
                        optimizer.history[owner].signature,
                        self.resume_step,
                        saved,
                    )
                    result["speculation_optimizer/deferred_recommendations"] = len(
                        saved
                    )
            return result
        if not optimizer.recommendations:
            return self._skip("no_recommendations")
        if len(optimizer.recommendations) != 1:
            return self._skip("multiple_workers")
        worker, report = next(iter(optimizer.recommendations.items()))
        history = optimizer.history[worker]
        versions, av, capacity, maximum, schedule = history.signature
        if not schedule:
            return self._skip("missing_schedule")
        if self.options.adaptive_intervals and not report["changes"]:
            return self._skip(report.get("reason", "no_candidate"))
        prices = {} if self.options.adaptive_intervals else self._prices(history)
        changes = self._ranked(step, worker, history, report, prices)
        if not changes:
            if report.get("unstable_buckets") and not report.get(
                "supported_batch_sizes"
            ):
                return self._skip("unstable_baseline")
            return self._skip(
                "graph_unavailable" if report.get("graph_filtered") else "no_candidate"
            )
        self.probes = [
            s for s in self.probes if step - s < self.options.probe_window_steps
        ]
        self.failures = {
            key: value
            for key, value in self.failures.items()
            if step < value[1] + self.options.probe_window_steps
        }
        budget = self.options.max_probes
        if step < self.probe_penalty_until:
            budget = max(1, budget // 2)
        reason = "probes_disabled"
        for change in changes:
            probe = change["reason"] != "measured"
            b, k = change["batch_size"], change["k"]
            key = (worker, b, change["current_k"], k, av)
            if step < self.failures.get(key, (0, 0))[1]:
                reason = "candidate_backoff"
                continue
            if probe and not self.options.allow_probes:
                continue
            if probe and len(self.probes) >= budget:
                reason = "probe_budget"
                continue
            evidence = None
            baseline = prices.get((b, change["current_k"]))
            if self.options.adaptive_intervals:
                from .optimizer.trial import Evidence

                end = change["end"]
                projected_net_s = None
                if remaining is not None and (
                    change.get("predicted_global_gain") is not None
                    or change.get("probe_gain_prior") is not None
                ):
                    predicted = change.get("predicted_global_gain")
                    if predicted is None:
                        predicted = change["probe_gain_prior"]
                    # Reserve a switch back and a trial-sized loss at the veto
                    # threshold. Unpriced probes do not count as measured gains.
                    duration = history.duration_ms
                    risk = (
                        self.options.trial_steps
                        * self.options.max_regression
                        * change["time_share"]
                        * duration
                    )
                    projected_net_s = (
                        remaining * (predicted * duration - history.monitor_ms)
                        - 2 * self.switch_ms
                        - risk
                    ) / 1000
                    if projected_net_s <= 0:
                        reason = "insufficient_payback"
                        continue
                evidence = Evidence(
                    history.baseline_points,
                    end,
                    history.sequence,
                    history.workload,
                    gen_unit=history.baseline_gen,
                    tail_s=history.baseline_tail,
                    gen_s=history.baseline_gen_s,
                    step_s=history.baseline_step_s,
                    projected_net_s=projected_net_s,
                )
                group = [p for j, p in evidence.reference.items() if b <= j <= end]
                baseline = sum(p["ms"] for p in group) / sum(
                    p["ms"] / p["cost"] for p in group
                )
            if baseline is None:
                if reason != "unavailable":
                    reason = "missing_timed_baseline"
                continue
            values = expand(capacity, maximum, schedule)
            end = change.get("end", b)
            values[b - 1 : end] = [k] * (end - b + 1)
            assessments = {} if evidence else self._assessments(history)
            trial = Trial(
                worker,
                versions[-1],
                report["current"],
                compress(values),
                b,
                k,
                step,
                baseline,
                versions,
                prices,
                evidence=evidence,
                baseline_stats=assessments.get((b, change["current_k"]), {}),
                control_stats={
                    key: a
                    for key, a in assessments.items()
                    if key in prices and key[1] == values[key[0] - 1] and key[0] != b
                },
                probe=probe,
                av=av,
                time_share=change.get("time_share", 0),
            )
            status = self._commit(apply, trial, False)
            if status == "pending":
                return self._decision("publication_pending", trial)
            if status == "applied":
                self.trial = trial
                return self._decision("trial_started", trial)
            if status == "unavailable" and evidence:
                # A missing TP graph can differ from rank zero coverage.
                # Try another covered candidate on the next valid report.
                history.workload.attempts[(b, end, change["current_k"], k)] = (
                    history.workload.tick
                )
            if status != "unavailable":
                return {**self._skip(status), "speculation_optimizer/" + status: 1}
            reason = status
        return {**self._skip(reason), "speculation_optimizer/no_eligible_trial": 1}

    def _check_trial(self, step, optimizer, apply, fresh, final):
        t = self.trial
        gain = None
        expired = final or step - t.started >= self.options.trial_steps
        if not t.rollback:
            t.price = t.gain = None
            t.diagnostics.clear()
            t.reason = "missing_feedback"
        if fresh and not t.rollback and t.worker in optimizer.recommendations:
            history = optimizer.history[t.worker]
            report = optimizer.recommendations[t.worker]
            versions = history.signature[0]
            if (
                versions[-1] != t.version
                or report["current"] != t.new
                or history.signature[1] != t.av
            ):
                raise PublicationError("vLLM trial version or schedule drifted")
            now = {} if t.evidence else self._prices(history)
            price = now.get((t.batch, t.k))
            t.price = price
            t.reason = "insufficient_samples"
            changed = versions[:2] != t.versions[:2]
            if t.evidence:
                gain, t.reason = t.evidence.observe(t, history, self.options)
            elif self.options.robust_cost:
                assessments = self._assessments(history)
                sample = assessments.get((t.batch, t.k))
                if sample and sample["windows"]:
                    t.price = sample["cost"]
                    measured, reason, t.diagnostics = evaluate(
                        t, assessments, changed, self.options
                    )
                    t.reason = reason
                    if not reason:
                        gain = measured
            elif price is not None:
                from statistics import median

                controls = [
                    v / t.controls[key]
                    for key, v in now.items()
                    if key[0] != t.batch and key in t.controls
                ]
                if not changed or controls:
                    gain = 1 - price / t.baseline / (median(controls) if changed else 1)
                else:
                    t.reason = "missing_control"
            if gain is not None:
                t.gain = gain
                t.reason = (
                    "insufficient_gain"
                    if gain < self.options.min_improvement
                    else "sufficient_gain"
                )
                if gain <= -self.options.max_regression:
                    t.reason = "performance_regression"
                    t.rollback = True
        if t.evidence:
            deadline = step - t.started >= max(
                12, 3 * (self.options.trial_steps + self.options.max_trial_extension)
            )
            final = final or deadline
            expired = final or t.evidence.seen >= self.options.trial_steps
        if (
            expired
            and not t.rollback
            and gain is not None
            and gain >= self.options.min_improvement
        ):
            self.trial = None
            self.resume_step = step + self.cooldown + 1
            return self._decision("confirmed", t)
        if (
            expired
            and not final
            and not t.rollback
            and (
                t.reason in ("insufficient_samples", "conflicting_gain")
                or (
                    self.options.robust_cost
                    and t.reason
                    in (
                        "unstable_controls",
                        "unstable_trial",
                        "uncertain_gain",
                        "missing_control",
                    )
                )
            )
            and (t.evidence.seen if t.evidence else step - t.started)
            < self.options.trial_steps + self.options.max_trial_extension
        ):
            return self._decision("trial_extended", t)
        if expired or t.rollback:
            t.rollback = True
            status = self._commit(apply, t, True)
            if status != "applied":
                return self._decision("rollback_pending", t)
            self.trial = None
            self.resume_step = step + self.cooldown + 1
            return self._decision("rolled_back", t)
        return self._decision("observing", t)
