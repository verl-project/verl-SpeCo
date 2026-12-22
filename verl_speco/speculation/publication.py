# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Trial one K interval at a time. No serialization or engine dependencies."""

import logging
from dataclasses import dataclass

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
    rollback: bool = False


class PublicationError(RuntimeError):
    """Publication outcome is unknown. Do not silently continue training."""


class OnlinePublisher:
    def __init__(self, options):
        self.options = options
        self.trial = None
        self.resume_step = 0
        self.last_step = None

    def _status(self, status, **values):
        logger.info("[SpeculationPublisher] %s %s", status, values)
        return {
            "speculation_optimizer/" + key: value
            for key, value in {status: 1, **values}.items()
        }

    def _commit(self, apply, trial, rollback):
        current, target = (trial.new, trial.old) if rollback else (trial.old, trial.new)
        request = dict(
            worker=trial.worker,
            version=trial.version,
            current=current,
            target=target,
            rollback=rollback,
        )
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
            trial.version += 1
            return status
        except Exception as exc:
            raise PublicationError(
                "Cannot confirm vLLM K schedule transaction"
            ) from exc

    def _prices(self, history):
        return {
            (b, k): price
            for b, stats in history.evidence(self.options.min_samples).items()
            for k, item in stats.items()
            if (price := cost(item, self.options)) is not None
        }

    def advance(self, step, optimizer, apply, *, fresh=True, final=False):
        if self.last_step == step:
            return {}
        self.last_step = step
        if self.trial:
            return self._check_trial(step, optimizer, apply, fresh, final)
        if (
            final
            or step < self.resume_step
            or not fresh
            or len(optimizer.recommendations) != 1
        ):
            return {}
        worker, report = next(iter(optimizer.recommendations.items()))
        history = optimizer.history[worker]
        versions, _, capacity, maximum, schedule = history.signature
        if not schedule or not report["changes"]:
            return {}
        prices = self._prices(history)
        # Measured changes first. A probe must have a timed control at the same B.
        for change in sorted(
            report["changes"], key=lambda c: c.get("gain", -1), reverse=True
        ):
            if change["reason"] != "measured" and not self.options.allow_probes:
                continue
            b, k = change["batch_size"], change["k"]
            baseline = prices.get((b, change["current_k"]))
            if baseline is None:
                continue
            values = expand(capacity, maximum, schedule)
            values[b - 1] = k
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
            )
            status = self._commit(apply, trial, False)
            if status == "applied":
                self.trial = trial
                return self._status(
                    "trial_started",
                    policy_version=trial.version,
                    batch_size=b,
                    trial_k=k,
                )
            if status != "unavailable":
                return self._status(status)
        return self._status("no_eligible_trial")

    def _check_trial(self, step, optimizer, apply, fresh, final):
        t = self.trial
        gain = None
        expired = final or step - t.started >= self.options.trial_steps
        if fresh and not t.rollback and t.worker in optimizer.recommendations:
            history = optimizer.history[t.worker]
            report = optimizer.recommendations[t.worker]
            versions = history.signature[0]
            if versions[-1] != t.version or report["current"] != t.new:
                raise PublicationError("vLLM trial version or schedule drifted")
            now = self._prices(history)
            price = now.get((t.batch, t.k))
            if price is not None:
                ratio = price / t.baseline
                if versions[:2] != t.versions[:2]:
                    # Control for model drift using unchanged, comparable B/K rows.
                    from statistics import median

                    controls = [
                        v / t.controls[key]
                        for key, v in now.items()
                        if key[0] != t.batch and key in t.controls
                    ]
                    ratio = ratio / median(controls) if controls else None
                if ratio is not None:
                    gain = 1 - ratio
                    if gain <= -self.options.max_regression:
                        t.rollback = True
        if (
            expired
            and not t.rollback
            and gain is not None
            and gain >= self.options.min_improvement
        ):
            self.trial = None
            self.resume_step = step + self.options.cooldown_steps + 1
            return self._status("confirmed", trial_gain=gain, policy_version=t.version)
        if expired or t.rollback:
            t.rollback = True
            status = self._commit(apply, t, True)
            if status != "applied":
                return self._status("rollback_pending")
            self.trial = None
            self.resume_step = step + self.options.cooldown_steps + 1
            return self._status("rolled_back", policy_version=t.version)
        return self._status(
            "observing", **({"trial_gain": gain} if gain is not None else {})
        )
