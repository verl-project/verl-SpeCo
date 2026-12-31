# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""One bounded trigger per engine. Model changes do not discard load trends."""

from collections import deque
from statistics import median


class Workload:
    def __init__(self):
        self.recent = deque(maxlen=3)
        self.reference = None
        self.streak = 0
        self.tick = self.due = 0
        self.delay = 5
        self.attempts = {}
        self.probe_signals = {}
        self.outcomes = {}
        self.in_trial = False
        self.context = None
        self.bootstrap = 2
        # Scope zero represents engine-wide wall-clock regressions.
        self.backoffs = {}

    def record_failure(self, scope, cooldown, loss_ms):
        count, _, debt = self.backoffs.get(scope, (0, 0, 0.0))
        count = min(count + 1, 4)
        delay = cooldown * 2 ** (count - 1)
        self.backoffs[scope] = (count, self.tick + delay + 1, debt + loss_ms)
        return delay

    def exploration_loss(self, scopes):
        # Preserve a second exploration opportunity after one failure.
        return sum(
            loss
            for scope, (count, _, loss) in self.backoffs.items()
            if count >= 2 and (scope == 0 or scope in scopes)
        )

    def probe_limits(self, scope):
        blocked = any(
            self.tick < self.backoffs.get(key, (0, 0, 0.0))[1] for key in (0, scope)
        )
        return blocked, self.exploration_loss({scope})

    def observe(self, points, context):
        if self.context is not None and self.context != context:
            self.__init__()
        self.context = context
        self.tick += 1
        # Match the horizon used for previous trial results. A stale loss
        # must not permanently disable unpriced probes in long runs.
        self.backoffs = {
            key: entry
            for key, entry in self.backoffs.items()
            if self.tick - entry[1] < 40
        }
        if self.in_trial:
            return ""
        total = sum(p["steps"] for p in points.values())
        if not total:
            return ""
        dist = {}
        for b, p in points.items():
            bucket = (b - 1).bit_length()
            dist[bucket] = dist.get(bucket, 0) + p["steps"] / total
        # Compare acceptance only within the same BS and K.
        self.recent.append((dist, points))
        if self.reference is None:
            self.reference = tuple(self.recent)
        if len(self.recent) == 3 and len(self.reference) < 3:
            self.reference = tuple(self.recent)
        old = self.reference

        def mean_dist(frames):
            return {
                b: sum(d.get(b, 0) for d, _ in frames) / len(frames)
                for b in {k for d, _ in frames for k in d}
            }

        prev, now = mean_dist(old), mean_dist(self.recent)
        drift = (
            sum(abs(prev.get(b, 0) - now.get(b, 0)) for b in prev.keys() | now.keys())
            / 2
        )
        reason = "workload" if drift >= 0.15 else ""
        if not reason and len(self.recent) == 3:
            for field, threshold in (
                ("advance", 0.1),
                ("hit", 0.15),
                ("verify", 0.15),
                ("cost", 0.15),
            ):
                ratios = []
                for b, p in points.items():

                    def comparable(frames, b=b, field=field, p=p):
                        return [
                            r[b][field]
                            for _, r in frames
                            if b in r and r[b]["k"] == p["k"]
                        ]

                    a, c = comparable(old), comparable(self.recent)
                    if len(a) >= 2 and len(c) >= 2:
                        ratios.append(
                            (median(c) - median(a))
                            / max(1 if field == "hit" else 1e-9, median(a))
                        )
                if ratios and abs(median(ratios)) >= threshold:
                    reason = field
                    break
        self.streak = self.streak + 1 if reason else 0
        if self.streak == 2:
            self.probe_signals.clear()
            self.backoffs.clear()
            self.due = self.tick
        if self.bootstrap:
            return "bootstrap"
        if self.streak >= 2:
            return reason
        return "periodic" if self.tick >= self.due else ""

    def started(self, key, *, continuous=False):
        self.attempts = {k: v for k, v in self.attempts.items() if self.tick - v <= 40}
        self.outcomes = {
            k: v for k, v in self.outcomes.items() if self.tick - v[0] <= 40
        }
        self.probe_signals = {
            k: v for k, v in self.probe_signals.items() if k in self.attempts
        }
        self.in_trial = not continuous
        self.attempts[key] = self.tick
        self.bootstrap = max(0, self.bootstrap - 1)
        self.reference = tuple(self.recent)
        self.streak = 0

    def finish(self, key, gain, confirmed):
        self.in_trial = False
        if gain is not None:
            self.outcomes[key] = (self.tick, gain)
        if confirmed:
            self.recent.clear()
            self.reference = None
            self.delay = 5
        self.due = self.tick + self.delay
        self.delay = min(40, self.delay * 2)

    def forecast(self, key):
        # Historical scores only prioritize remeasurement. Never auto-commit.
        saved = self.outcomes.get(key)
        if saved is None or self.tick - saved[0] > 40:
            return None
        return saved[1]
