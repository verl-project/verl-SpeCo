# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Reduce raw counters before taking ratios or quantiles."""

from collections import Counter
from math import ceil


def percentile(histogram, q):
    remaining = ceil(sum(histogram.values()) * q)
    for k, n in sorted(histogram.items()):
        remaining -= n
        if remaining <= 0:
            return k


def summarize(rows):
    counts = Counter()
    histograms = {name: Counter() for name in ("verify_k", "accepted_k", "scheduled_k")}
    for row in rows:
        counts.update(row["counts"])
        if row["cap"] > 0:
            counts[f"planned_k_histogram/{row['cap']}"] += row["counts"][
                "draft_requests"
            ]
        for name, hist in histograms.items():
            hist.update({int(i): n for i, n in row[name].items()})
    result = dict(counts)
    for key, numerator, denominator in (
        ("mean_draft_k", "draft_tokens", "draft_requests"),
        ("mean_verify_k", "verified_tokens", "draft_requests"),
        ("mean_accepted_k", "accepted_tokens", "draft_requests"),
        ("mean_active_requests", "active", "steps"),
        ("verification_ratio", "verified_tokens", "draft_tokens"),
        ("verification_efficiency", "accepted_tokens", "verified_tokens"),
        ("cap_hit_rate", "cap_hits", "cap_samples"),
        ("round_time_ms", "timed_ms", "timed_rounds"),
        ("timing_coverage", "timed_rounds", "steps"),
        ("ms_per_output_token", "timed_ms", "timed_output_tokens"),
    ):
        if counts[denominator]:
            result[key] = counts[numerator] / counts[denominator]
    if counts["draft_requests"]:
        result["zero_verify_ratio"] = (
            histograms["verify_k"][0] / counts["draft_requests"]
        )
        result["wasted_verify_tokens"] = (
            counts["verified_tokens"] - counts["accepted_tokens"]
        )
    if counts["effective_output_tokens"]:
        result["rounds_per_1k_tokens"] = (
            1000 * counts["steps"] / counts["effective_output_tokens"]
        )
    result["verification_tokens_saved"] = (
        counts["draft_tokens"] - counts["verified_tokens"]
    )
    for name, hist in histograms.items():
        for k, n in hist.items():
            result[f"{name}_histogram/{k}"] = n
        if sum(hist.values()):
            for q in (90, 95):
                result[f"{name}_p{q}"] = percentile(hist, q / 100)
    return result
