# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Nonblocking V1 K publication, one outstanding transaction per replica."""

from time import monotonic
from types import SimpleNamespace

from verl_speco.integration.speculation_diagnostics import publication_metrics
from verl_speco.speculation.publication import OnlinePublisher, PublicationError


class ReplicaPublisher(OnlinePublisher):
    pending = None
    acknowledged_version = 0

    def _commit(self, server, trial, rollback):
        request = self._request(trial, rollback)
        request["wait_for_idle"] = True
        if self.options.adaptive_intervals and (
            rollback or getattr(self, "busy_count", 0) >= 2
        ):
            request["drain"] = True
        try:
            ref = server.speco_publish_schedule.remote(request)
        except Exception as exc:
            raise PublicationError("Cannot submit async K transaction") from exc
        self.pending = (ref, trial, rollback, monotonic())
        return "pending"

    def poll(self, step, *, closing=False):
        import ray

        ref, trial, rollback, sent = self.pending
        self.last_step = step
        try:
            if not closing and not ray.wait([ref], timeout=0)[0]:
                if monotonic() - sent > 30:
                    raise PublicationError("K transaction acknowledgement overdue")
                return self._status(
                    "rollback_pending" if rollback else "publication_pending"
                )
            reply = ray.get(ref, timeout=30 if closing else 1)
            status = super()._commit(lambda _: reply, trial, rollback)
            diagnostics = publication_metrics(reply, rollback)
        except PublicationError:
            raise
        except Exception as exc:
            raise PublicationError("Cannot read async K transaction") from exc
        self.pending = None
        self.busy_count = getattr(self, "busy_count", 0) + 1 if status == "busy" else 0
        diagnostics["speculation_optimizer/publication_pending_age_s"] = (
            monotonic() - sent
        )
        if status != "applied":
            if status == "unavailable" and trial.evidence:
                monitor = trial.evidence.monitor
                monitor.attempts[
                    (
                        trial.batch,
                        trial.evidence.end,
                        trial.evidence.reference[trial.batch]["k"],
                        trial.k,
                    )
                ] = monitor.tick
            return {**self._skip(status), **diagnostics}
        self.acknowledged_version = trial.version
        if rollback:
            self.trial = None
            self.resume_step = step + (0 if trial.evidence else self.cooldown) + 1
            return {**self._decision("rolled_back", trial), **diagnostics}
        trial.started = step
        self.trial = trial
        return {**self._decision("trial_started", trial), **diagnostics}

    def close(self, server):
        step = self.last_step or 0
        if self.pending:
            self.poll(step, closing=True)
        if self.trial and self.trial.evidence and not self.trial.rollback:
            self.monitors.clear()
            self.trial = None
        if self.trial:
            trial = self.trial
            if not trial.rollback:
                trial.reason = "shutdown"
            trial.rollback = True
            self._commit(server, trial, True)
            self.poll(step, closing=True)
            if self.trial is trial:
                raise PublicationError("Unconfirmed async trial could not be restored")
            self.monitors.clear()
            self.trial = None


class AsyncPublication:
    def __init__(self, options):
        self.options = options
        self.replicas = {}

    def advance(self, step, last, optimizer, routes, servers, *, missed=0):
        reports = optimizer.recommendations
        for worker, index in routes.items():
            if worker not in reports:
                continue
            server = servers[index]
            if worker not in self.replicas:
                for previous, (bound, publisher) in list(self.replicas.items()):
                    if bound == server:
                        if publisher.pending or publisher.trial:
                            raise PublicationError(
                                "Worker replaced during async K transaction"
                            )
                        del self.replicas[previous]
                self.replicas[worker] = (server, ReplicaPublisher(self.options))
            elif self.replicas[worker][0] != server:
                raise PublicationError("Worker changed serving replica")
        metrics = {}
        for worker, (server, pub) in self.replicas.items():
            if pub.pending:
                result = pub.poll(step)
            else:
                fresh = worker in routes and worker in reports and not missed
                # A snapshot submitted before the RPC settled can arrive after
                # its acknowledgement. Never price or re-publish that old policy.
                if (
                    fresh
                    and optimizer.history[worker].signature[0][-1]
                    < pub.acknowledged_version
                ):
                    fresh = False
                if not fresh and not pub.trial:
                    continue
                view = SimpleNamespace(
                    history=optimizer.history,
                    recommendations={worker: reports[worker]} if fresh else {},
                )
                remaining = last - step if isinstance(last, int) and last > 0 else None
                final = remaining is not None and (
                    remaining <= 0
                    or (
                        not self.options.adaptive_intervals
                        and not pub.trial
                        and remaining < self.options.trial_steps + 1
                    )
                )
                result = pub.advance(
                    step,
                    view,
                    server,
                    fresh=fresh,
                    final=final,
                    missed_windows=missed,
                    total_steps=last,
                    ack_steps=1,
                )
            for key, value in result.items():
                suffix = key.split("/", 1)[1]
                metrics[f"speculation_optimizer/worker_{worker}/{suffix}"] = value
                if len(self.replicas) == 1:
                    metrics[key] = value
                elif suffix in (
                    "trial_started",
                    "confirmed",
                    "rolled_back",
                    "publication_pending",
                    "rollback_pending",
                    "observing",
                    "trial_extended",
                ):
                    metrics[key] = metrics.get(key, 0) + value
        return metrics

    def close(self):
        errors = []
        for server, pub in self.replicas.values():
            try:
                pub.close(server)
            except Exception as exc:  # noqa: BLE001 - settle every replica before raising
                errors.append(exc)
        if errors:
            raise PublicationError(
                f"Failed to settle {len(errors)} K transactions"
            ) from errors[0]
