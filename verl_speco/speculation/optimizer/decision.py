# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Rank measured costs and suggest unmeasured probes separately."""

from math import isfinite
from ..feedback import percentile


def histogram(stats, name):
    prefix = name + "_histogram/"
    return {int(k[len(prefix) :]): n for k, n in stats.items() if k.startswith(prefix)}


def prefix_candidate(stats, cap, retention):
    """Smallest linear prefix preserving the requested expected advancement."""
    hist = histogram(stats, "accepted_k")
    total = stats["effective_output_tokens"]
    advance = survivors = stats["draft_requests"]
    for k in range(1, cap + 1):
        survivors -= hist.get(k - 1, 0)
        advance += survivors
        if advance >= retention * total:
            return k
    return cap


def cost(stats, options):
    quality = stats.get("assessment")
    if quality is not None and not quality["stable"]:
        return None
    value = (
        quality["cost"] if quality is not None else stats.get("ms_per_output_token", 0)
    )
    if (
        stats["timed_rounds"] >= options.min_timed_rounds
        and isfinite(value)
        and value > 0
    ):
        return value
    return None


def decide(stats_by_k, current, maximum, av, options):
    stats = stats_by_k.get(current)
    if not stats or not current:
        return None
    baseline = cost(stats, options)
    if baseline is not None:
        choices = [
            (price, k)
            for k, s in stats_by_k.items()
            if k != current and (price := cost(s, options)) is not None
        ]
        if choices:
            best, k = min(choices)
            gain = 1 - best / baseline
            if gain > 0 and gain >= options.min_improvement:
                return dict(
                    k=k,
                    reason="measured",
                    before_ms_per_token=baseline,
                    after_ms_per_token=best,
                    gain=gain,
                    output_tokens=stats["effective_output_tokens"],
                )
    # Never infer a longer prefix from a capped distribution.
    hit = (
        stats.get("cap_hit_rate", 0)
        if av
        else histogram(stats, "accepted_k").get(current, 0) / stats["draft_requests"]
    )
    if current < maximum and hit >= options.cap_hit_threshold:
        proposal = maximum
        reason = "probe_larger_cap"
    elif av:
        proposal = max(
            1, percentile(histogram(stats, "verify_k"), options.verification_quantile)
        )
        reason = "verify_quantile"
    else:
        proposal = prefix_candidate(stats, current, options.output_retention)
        reason = "prefix_retention"
    if proposal == current or not 1 <= proposal <= maximum:
        return None
    if (
        baseline is not None
        and proposal in stats_by_k
        and cost(stats_by_k[proposal], options) is not None
    ):
        # An observed loss or a gain below the threshold beats a heuristic.
        return None
    return dict(k=proposal, reason=reason, samples=stats["draft_requests"])
