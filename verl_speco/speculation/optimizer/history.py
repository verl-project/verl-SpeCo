# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Bounded per-engine evidence. Do not combine distinct model revisions."""

from collections import defaultdict, deque

from ..feedback import summarize


class History:
    def __init__(self, length):
        self.frames = deque(maxlen=length)
        self.signature = None
        self.sequence = 0

    def append(self, window):
        profile = window["runtime"]
        signature = (
            tuple(window["versions"]),
            profile["av"],
            profile["capacity"],
            profile["maximum"],
            tuple(tuple(row) for row in profile["schedule"]),
        )
        if signature != self.signature or window["sequence"] != self.sequence + 1:
            self.frames.clear()
            self.signature = signature
        self.sequence = window["sequence"]
        self.frames.append(window["rows"])

    def evidence(self, min_samples):
        groups = defaultdict(list)
        _, av, capacity, maximum, _ = self.signature
        for rows in self.frames:
            for row in rows:
                b, k = row["batch_size"], row["cap"]
                c = row["counts"]
                n = c["draft_requests"]
                if (
                    row["mixed"]
                    or not 1 <= b <= capacity
                    or not 1 <= k <= maximum
                    or c.get("invalid_layout_rows")
                    or n != b * c["steps"]
                    or n != c["cap_samples"]
                    or c["draft_tokens"] != k * n
                    or c["effective_output_tokens"] != n + c["accepted_tokens"]
                    or (not av and c["verified_tokens"] != c["draft_tokens"])
                ):
                    continue
                if any(
                    sum(row[name].values()) != n
                    or any(not 0 <= int(j) <= k or v < 0 for j, v in row[name].items())
                    or sum(int(j) * v for j, v in row[name].items()) != c[total]
                    for name, total in (
                        ("accepted_k", "accepted_tokens"),
                        ("verify_k", "verified_tokens"),
                    )
                ):
                    continue
                groups[b, k].append(row)
        result = defaultdict(dict)
        for (b, k), rows in groups.items():
            stats = summarize(rows)
            if stats["draft_requests"] >= min_samples:
                result[b][k] = stats
        return result
