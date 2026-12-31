# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Bounded CPU summaries of existing timed windows and robust trial scoring."""

from math import isfinite, log2, sqrt
from statistics import median
from time import perf_counter


def accumulate(row, counts):
    """One point per local B/K reduction, never per token or CUDA event."""
    ms, tokens = counts["timed_ms"], counts["timed_output_tokens"]
    if not tokens or not isfinite(ms) or ms <= 0:
        return
    x = ms / tokens
    if x <= 0:
        return
    # Sparse logarithmic bins (~2.2% width); retain exact sums within bins.
    index = max(-640, min(384, int(log2(x) * 32)))
    bins = row.setdefault("cost_bins", {})
    n, mean, m2, elapsed, outputs = bins.get(index, (0, 0.0, 0.0, 0.0, 0))
    delta = x - mean
    mean += delta / (n + 1)
    bins[index] = (n + 1, mean, m2 + delta * (x - mean), elapsed + ms, outputs + tokens)


def weighted_median(pairs):
    pairs = sorted(pairs)
    half = sum(w for _, w in pairs) / 2
    for value, weight in pairs:
        half -= weight
        if half <= 0:
            return value
    raise ValueError("empty cost distribution")


def estimate(rows, stats, options):
    """Merge Welford moments, then derive a token-weighted inlier cost."""
    start = perf_counter()
    n = 0
    mean = m2 = 0.0
    bins = []
    for row in rows:
        for count, value, spread, ms, tokens in row.get("cost_bins", {}).values():
            delta = value - mean
            m2 += spread + delta * delta * n * count / (n + count)
            n += count
            mean += delta * count / n
            bins.append((value, count, ms, tokens))
    result = dict(
        windows=n,
        variance=m2 / max(1, n - 1),
        mean=mean,
        raw=stats.get("ms_per_output_token", 0),
        verify=stats.get("mean_verify_k", 0),
        outliers=0,
        stable=False,
        cost=0.0,
        dispersion=0.0,
    )
    if n:
        center = weighted_median((v, c) for v, c, _, _ in bins)
        mad = weighted_median((abs(v - center), c) for v, c, _, _ in bins)
        scale = max(1.4826 * mad, 0.05 * center)
        clean = [
            p for p in bins if abs(p[0] - center) <= options.outlier_threshold * scale
        ]
        kept = sum(p[1] for p in clean)
        price = sum(p[2] for p in clean) / sum(p[3] for p in clean)
        dispersion = 1.4826 * mad / center
        stable = (
            kept >= options.min_cost_windows
            and kept >= 0.8 * n
            and dispersion <= options.max_cost_dispersion
            and abs(result["raw"] / price - 1) <= options.max_cost_dispersion
        )
        result.update(
            cost=price, stable=stable, outliers=n - kept, dispersion=dispersion
        )
    result["eval_ms"] = (perf_counter() - start) * 1000
    return result


def evaluate(trial, current, changed, options):
    """Return a gain, conservative noise margin and an optional reason to wait."""
    start = perf_counter()
    b, k = trial.batch, trial.k
    base = trial.baseline_stats
    sample = current[b, k]
    raw = 1 - sample["raw"] / base["raw"]
    controls = []
    if changed:
        for key, ref in trial.control_stats.items():
            other = current.get(key)
            if key[0] == b or not other or not ref["stable"] or not other["stable"]:
                continue
            if trial.av and abs(ref["verify"] - other["verify"]) > max(
                0.5, 0.25 * ref["verify"]
            ):
                continue
            weight = sqrt(min(ref["windows"], other["windows"], 32)) / (
                1 + abs(key[0] - b) / max(b, 4)
            )
            controls.append((other["cost"] / ref["cost"], weight))
    factor = weighted_median(controls) if controls else 1.0
    scatter = median(abs(r / factor - 1) for r, _ in controls) if controls else 0.0
    gain = 1 - sample["cost"] / (trial.baseline * factor)
    # Heuristic, not a statistical confidence interval. Cap effective counts
    # because adjacent windows can share load and generation state.
    noise = sqrt(
        sum(x["dispersion"] ** 2 / min(x["windows"], 16) for x in (base, sample))
        + scatter**2 / max(1, min(len(controls), 8))
    )
    reason = ""
    if changed and len(controls) < options.min_control_groups:
        reason = "missing_control"
    elif scatter > options.max_cost_dispersion:
        reason = "unstable_controls"
    elif not sample["stable"]:
        reason = "unstable_trial"
    elif gain >= options.min_improvement and gain - noise < options.min_improvement:
        reason = "uncertain_gain"
    metrics = dict(
        raw_gain=raw,
        control_count=len(controls),
        control_dispersion=scatter,
        trial_windows=sample["windows"],
        trial_variance=sample["variance"],
        trial_outliers=sample["outliers"],
        trial_raw_ms_per_token=sample["raw"],
        decision_eval_ms=(perf_counter() - start) * 1000,
    )
    if reason != "missing_control":
        metrics.update(control_ratio=factor, adjusted_gain=gain, gain_margin=noise)
    return gain, reason, metrics


def av_estimate(region, target, cache, options):
    """Capped prefixes estimate lost progress. AV redistribution needs a trial."""
    requests = verified = lost_v = lost_a = outputs = hits = 0
    covered = True
    saved = total = 0.0
    for b, p in region:
        n = p["n"]
        v = sum(j * c for j, c in p["verified"].items())
        dv = sum(max(0, j - target) * c for j, c in p["verified"].items())
        da = sum(max(0, j - target) * c for j, c in p["accepted"].items())
        requests += n
        verified += v
        lost_v += dv
        lost_a += da
        outputs += n * p["advance"]
        hits += n * p["hit"]
        positions = b + round(b * (v - dv) / n)
        price = cache.get((b, target, positions))
        if not price or price[2] < options.min_timed_rounds or target > p["k"]:
            covered = False
        else:
            ratio = price[1] * p["rounds"] / p["ms"]
            saved += p["ms"] * (1 - ratio * p["advance"] / (p["advance"] - da / n))
        total += p["ms"]
    return dict(
        verification_saving=lost_v / max(1, verified),
        advance_loss=lost_a / outputs,
        cap_pressure=hits / requests,
        shape_gain=saved / total if covered else None,
    )
