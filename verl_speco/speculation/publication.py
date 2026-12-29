# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Publish atomic K schedules and monitor disjoint BS intervals independently."""

import logging
from dataclasses import dataclass, field, replace

from .optimizer.buckets import bucket, probe_signal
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
    confirmed: bool = False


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
        self.monitors = []
        self.deferred = None

    def _record_outcome(self, status, trial, old_k):
        # Called only on acknowledged outcomes, including async replies.
        key = (trial.worker, trial.batch, old_k, trial.k, trial.av)
        if trial.evidence:
            pair = (trial.batch, trial.evidence.end, old_k, trial.k)
            monitor = trial.evidence.monitor
            if status == "trial_started":
                # The applied schedule is the next baseline immediately.
                monitor.started(pair, continuous=True)
                for interval in trial.evidence.intervals:
                    monitor.attempts[interval] = monitor.tick
                    lo, hi, _, _ = interval
                    region = [
                        (b, p)
                        for b, p in trial.evidence.reference.items()
                        if lo <= b <= hi
                    ]
                    if trial.probe and region:
                        monitor.probe_signals[interval] = probe_signal(
                            region, trial.time_share
                        )
            elif status in ("confirmed", "rolled_back"):
                monitor.finish(pair, trial.gain, status == "confirmed")
                scope = bucket(trial.batch)
                if status == "confirmed":
                    monitor.backoffs.pop(scope, None)
                    monitor.backoffs.pop(0, None)
                elif trial.reason in (
                    "performance_regression",
                    "gen_regression",
                    "gen_time_regression",
                    "step_time_regression",
                    "tail_regression",
                ):
                    if trial.reason in (
                        "gen_regression",
                        "gen_time_regression",
                        "step_time_regression",
                    ):
                        scope = 0
                    evidence = trial.evidence
                    # Gen is included in Step. Never charge both for the same loss.
                    loss = max(0.0, -evidence.execution_net_ms)
                    if scope == 0:
                        for name, baseline in (
                            ("gen_time", evidence.gen_s),
                            ("step_time", evidence.step_s),
                        ):
                            if baseline:
                                # The window triggering a safety veto is not a valid vote.
                                change = sum(
                                    evidence.valid.get(name, ())
                                ) + evidence.safety.get(name, 0)
                                loss = max(loss, change * baseline * 1000)
                    loss += evidence.overhead_ms + self.switch_ms
                    delay = monitor.record_failure(scope, self.cooldown, loss)
                    trial.diagnostics["probe_backoff_steps"] = delay
                    trial.diagnostics["probe_loss_ms"] = loss
        if status == "trial_started":
            self.deferred = None
        elif status == "confirmed":
            self.failures.pop(key, None)
        elif status == "rolled_back" and not trial.evidence:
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
        logger.debug(
            "[SpeculationPublisher] step=%s %s %s", self.last_step, status, values
        )
        return {
            "speculation_optimizer/" + key: value
            for key, value in {status: 1, **values}.items()
        }

    def _applied(self, trial, rollback):
        """Rebase independent monitors only after the serving engine acknowledges."""
        schedule = trial.old if rollback else trial.new
        changed = trial.evidence.intervals
        active = []
        for old in self.monitors:
            if old is trial or any(
                lo <= old.evidence.end and hi >= old.batch for lo, hi, _, _ in changed
            ):
                continue
            # Restore only this monitor's slice, preserving all later changes.
            values = expand(schedule[-1][1], max(k for _, _, k in schedule), schedule)
            lo, hi, prior, _ = old.evidence.intervals[0]
            values[lo - 1 : hi] = [prior] * (hi - lo + 1)
            old.old, old.new, old.version = compress(values), schedule, trial.version
            for start, end, _, _ in changed:
                old.evidence.excluded.update(range(start, end + 1))
            active.append(old)
        if not rollback:
            for interval in changed:
                lo, hi, prior, width = interval
                evidence = replace(
                    trial.evidence,
                    end=hi,
                    intervals=(interval,),
                    excluded=set(),
                    overhead_ms=trial.evidence.overhead_ms / len(changed),
                    valid={},
                    safety={},
                    gains=[],
                    net_windows=[],
                )
                for other in active:
                    evidence.excluded.update(range(other.batch, other.evidence.end + 1))
                for start, end, _, _ in changed:
                    if start != lo:
                        evidence.excluded.update(range(start, end + 1))
                group = [
                    point for b, point in evidence.reference.items() if lo <= b <= hi
                ]
                ms = sum(point["ms"] for point in group)
                total = sum(
                    point["ms"]
                    for b, point in evidence.reference.items()
                    if any(a <= b <= z for a, z, _, _ in changed)
                )
                values = expand(
                    schedule[-1][1], max(k for _, _, k in schedule), schedule
                )
                values[lo - 1 : hi] = [prior] * (hi - lo + 1)
                active.append(
                    replace(
                        trial,
                        old=compress(values),
                        batch=lo,
                        k=width,
                        evidence=evidence,
                        diagnostics={},
                        time_share=trial.time_share * ms / total,
                        baseline=ms
                        / sum(point["ms"] / point["cost"] for point in group),
                    )
                )
        self.monitors = active
        self.trial = active[-1] if active else None

    def _eligible(self, change, points):
        # Other monitored regions cannot act as unchanged controls.
        occupied = set(range(change["batch_size"], change["end"] + 1))
        for monitor in self.monitors:
            if (
                change["batch_size"] > monitor.evidence.end
                or change["end"] < monitor.batch
            ):
                occupied.update(range(monitor.batch, monitor.evidence.end + 1))
                continue
            # A replacement must cover the monitored slice so its untouched
            # portion does not lose rollback coverage.
            if (
                change["batch_size"] > monitor.batch
                or change["end"] < monitor.evidence.end
            ):
                return False
            gain = monitor.diagnostics.get("window_local_gain")
            if gain is None or gain <= -self.options.max_regression:
                return False
            if (
                monitor.probe
                and change["reason"] != "measured"
                and len(monitor.evidence.gains) < 2
            ):
                return False
        controls = [p for b, p in points.items() if b not in occupied]
        return (
            len(controls) >= 2
            and sum(p["rounds"] for p in controls) >= self.options.min_timed_rounds
        )

    def _decision(self, status, trial):
        old_k = next(k for lo, hi, k in trial.old if lo <= trial.batch <= hi)
        self._record_outcome(status, trial, old_k)
        if trial.evidence and status in ("trial_started", "rolled_back"):
            self._applied(trial, status == "rolled_back")
        values = {
            "time_share": trial.time_share,
            "is_probe": int(trial.probe),
            "batch_size": trial.batch,
            "old_k": old_k,
            "trial_k": trial.k,
            "policy_version": trial.version,
            "baseline_ms_per_token": trial.baseline,
        }
        if trial.evidence:
            if trial.evidence.projected_net_s is not None:
                values["projected_remaining_net_s"] = trial.evidence.projected_net_s
            values["effective_cooldown_steps"] = 0
            if status == "observing" and trial.reason:
                values["monitor_reason/" + trial.reason] = 1
            values["changed_intervals"] = len(trial.evidence.intervals) or 1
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
        emit = logger.info if status == "observing" else logger.warning
        emit(
            "[SpeculationPublisher] step=%s decision=%s reason=%s baseline=%s trial=%s",
            self.last_step,
            status,
            trial.reason or status,
            trial.old,
            trial.new,
        )
        return self._status(status, **values)

    @staticmethod
    def _request(trial, rollback):
        current, target = (trial.new, trial.old) if rollback else (trial.old, trial.new)
        return {
            "worker": trial.worker,
            "version": trial.version,
            "current": current,
            "target": target,
            "rollback": rollback,
        }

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
            final = final or remaining <= 0
        observed = {}
        if self.trial and not self.monitors:
            return self._check_trial(
                step, optimizer, apply, fresh and not missed_windows, final
            )
        if self.monitors:
            previous = self.trial
            observed_version = previous.version
            # Service pending restores before accepting another transaction.
            ordered = sorted(
                enumerate(self.monitors),
                key=lambda item: (not item[1].rollback, -item[0]),
            )
            for _, monitor in ordered:
                self.trial = monitor
                result = self._check_trial(
                    step, optimizer, apply, fresh and not missed_windows, final
                )
                if monitor.rollback:
                    return result
                if monitor is previous:
                    observed = result
            self.monitors = [
                m
                for m in self.monitors
                if not final and m.evidence.seen < max(2, self.options.history_windows)
            ]
            self.trial = self.monitors[-1] if self.monitors else None
            if final or not fresh or missed_windows:
                return observed
            if any(
                v >= self.options.max_regression
                for m in self.monitors
                for v in m.evidence.safety.values()
            ):
                return observed
        result = self._publish(
            step, optimizer, apply, fresh, final, missed_windows, remaining
        )
        if observed and "speculation_optimizer/trial_started" in result:
            # Attribute the completed window to its serving policy even if
            # this step has already published a newer one.
            observed["speculation_optimizer/observed_policy_version"] = observed_version
        return {**observed, **result}

    def _publish(self, step, optimizer, apply, fresh, final, missed_windows, remaining):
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
        if self.options.adaptive_intervals and self.monitors and changes:
            changes = [c for c in changes if self._eligible(c, history.baseline_points)]
            if not changes:
                changes = [
                    c
                    for c in getattr(history, "alternatives", ())
                    if self._eligible(c, history.baseline_points)
                ]
            if not changes:
                return self._skip("interval_evidence")
        if not changes:
            if report.get("unstable_buckets") and not report.get(
                "supported_batch_sizes"
            ):
                return self._skip("unstable_baseline")
            return self._skip(
                "graph_unavailable" if report.get("graph_filtered") else "no_candidate"
            )
        self.failures = {
            k: v
            for k, v in self.failures.items()
            if step < v[1] + self.options.history_windows
        }
        if self.options.adaptive_intervals:
            measured = [
                c
                for c in changes
                if c["reason"] == "measured"
                and step
                >= self.failures.get(
                    (worker, c["batch_size"], c["current_k"], c["k"], av), (0, 0)
                )[1]
                and c["predicted_global_gain"] * history.duration_ms
                > self.switch_ms + history.monitor_ms
            ]
            if changes[0]["reason"] == "measured":
                if not measured:
                    return self._skip("switch_cost_or_backoff")
                changes = [
                    dict(
                        measured[0],
                        time_share=sum(c["time_share"] for c in measured),
                        predicted_global_gain=sum(
                            c["predicted_global_gain"] for c in measured
                        ),
                    )
                ]
        reason = "probes_disabled"
        for change in changes:
            probe = change["reason"] != "measured"
            b, k = change["batch_size"], change["k"]
            key = (worker, b, change["current_k"], k, av)
            if step < self.failures.get(key, (0, 0))[1]:
                reason = "candidate_backoff"
                continue
            if probe and remaining is not None and remaining < 2:
                reason = "insufficient_remaining_steps"
                continue
            if probe and not self.options.allow_probes:
                continue
            evidence = None
            baseline = prices.get((b, change["current_k"]))
            if self.options.adaptive_intervals:
                from .optimizer.monitor import Evidence

                end = change["end"]
                projected_net_s = None
                intervals = tuple(
                    (c["batch_size"], c["end"], c["current_k"], c["k"])
                    for c in (measured if not probe else [change])
                )
                # The engine-wide loss is shared by all intervals in this RPC.
                debt = history.workload.exploration_loss(
                    {bucket(lo) for lo, _, _, _ in intervals}
                )
                if remaining is not None and (
                    change.get("predicted_global_gain") is not None
                    or change.get("probe_gain_prior") is not None
                ):
                    predicted = change.get("predicted_global_gain")
                    if predicted is None:
                        predicted = change["probe_gain_prior"]
                    # Reserve a switch back and the two-window safety veto.
                    # Measured switches need no exploration allowance.
                    duration = history.duration_ms
                    risk = (
                        (2 if probe else 0)
                        * self.options.max_regression
                        * change["time_share"]
                        * duration
                    )
                    projected_net_s = (
                        remaining * (predicted * duration - history.monitor_ms)
                        - 2 * self.switch_ms
                        - risk
                        - debt
                    ) / 1000
                    if projected_net_s <= 0:
                        reason = "insufficient_payback"
                        continue
                elif remaining is not None and debt > 0:
                    # Unpriced probes have no reliable return estimate. Bound
                    # their accumulated loss by one trial's regression allowance.
                    allowance = (
                        2
                        * self.options.max_regression
                        * change["time_share"]
                        * history.duration_ms
                    )
                    if debt >= allowance:
                        reason = "exploration_budget"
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
                    intervals=intervals,
                )
                group = [
                    p
                    for j, p in evidence.reference.items()
                    if any(lo <= j <= hi for lo, hi, _, _ in intervals)
                ]
                baseline = sum(p["ms"] for p in group) / sum(
                    p["ms"] / p["cost"] for p in group
                )
            if baseline is None:
                if reason != "unavailable":
                    reason = "missing_timed_baseline"
                continue
            values = expand(capacity, maximum, schedule)
            end = change.get("end", b)
            for lo, hi, _, width in (
                evidence.intervals if evidence else [(b, end, None, k)]
            ):
                values[lo - 1 : hi] = [width] * (hi - lo + 1)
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
        if t.evidence and not t.rollback:
            # Confirmation is telemetry only. Uncertain returns keep serving;
            # the next candidate is evaluated independently on every snapshot.
            status = "observing"
            if (
                not t.confirmed
                and gain is not None
                and gain >= self.options.min_improvement
            ):
                t.confirmed = True
                status = "confirmed"
            return self._decision(status, t)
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
            and step - t.started
            < self.options.trial_steps + self.options.max_trial_extension
        ):
            return self._decision("trial_extended", t)
        if expired or t.rollback:
            t.rollback = True
            status = self._commit(apply, t, True)
            if status != "applied":
                return self._decision("rollback_pending", t)
            self.trial = None
            self.resume_step = step + (0 if t.evidence else self.cooldown) + 1
            return self._decision("rolled_back", t)
        return self._decision("observing", t)
