# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Schedule-aligned load buckets. Never blend raw costs across model revisions."""

from collections import Counter, deque
from itertools import groupby
from math import isfinite
from statistics import median

from ..feedback import percentile
from .cost import av_estimate, estimate
from .decision import prefix_candidate
from .matrix import compress
from .workload import Workload


def bucket(b):
    return max(3, (b - 1).bit_length())


def int_key_sum(rows, name):
    result = Counter()
    for row in rows:
        for j, count in row[name].items():
            result[int(j)] += count
    return result


def targets(points, bs, k, av, options):
    """Pool request counts before quantiles. Prefix estimates only rank probes."""
    n = sum(points[b]["n"] for b in bs)
    hit = sum(points[b]["hit"] * points[b]["n"] for b in bs) / n
    histogram = Counter()
    for b in bs:
        histogram.update(points[b]["verified" if av else "accepted"])
    if av:
        hint = max(1, percentile(histogram, options.verification_quantile))
    else:
        stats = {
            "draft_requests": n,
            "effective_output_tokens": n + sum(j * c for j, c in histogram.items()),
        }
        stats.update(
            {f"accepted_k_histogram/{j}": count for j, count in histogram.items()}
        )
        hint = prefix_candidate(stats, k, options.output_retention)
    if av:
        if hit >= options.cap_hit_threshold:
            return [k + 1]
        if hint >= k:
            # The tail at the current cap is censored. Offer a bounded
            # exploratory candidate when P90 is below the cap.
            hint = max(1, percentile(histogram, 0.90))
        if hint >= k:
            # A censored quantile does not measure lost accepted tokens.
            # Only try the adjacent cap, subject to av_estimate below.
            return [k - 1] if k > 1 else []
        return list(range(hint, k))
    # Prefer adjacent changes. More distant prefixes are fallback probes
    # when adjacent shapes are unavailable or recently explored.
    direction = 1 if hit >= options.cap_hit_threshold else -1
    proposals = [k + direction, hint]
    if k >= 6:
        # Test a coarse reduction and retain the neighboring refinements.
        proposals.extend((k // 2, (k + k // 2 + 1) // 2, k // 2 + 1))
    proposals.append(k - direction)
    return [v for v in dict.fromkeys(proposals) if v != k]


def points_for(history, table, options, report):
    report.update(
        cost_eval_ms=0.0,
        cost_windows=0,
        cost_outliers=0,
        unstable_buckets=0,
        sparse_buckets=0,
    )
    # Only disjoint rows of this snapshot are eligible for cross-step scoring.
    points = {}
    for (b, k), rows in history.valid_groups([history.frames[-1]]).items():
        if k != table[b - 1]:
            continue
        counts = [r["counts"] for r in rows]

        def total(name, counts=counts):
            return sum(c.get(name, 0) for c in counts)

        ms, n, out = (
            total("timed_ms"),
            total("draft_requests"),
            total("timed_output_tokens"),
        )
        if not n or not out or not total("timed_rounds") or not isfinite(ms) or ms <= 0:
            continue
        estimate_stats = estimate(rows, {"ms_per_output_token": ms / out}, options)
        report["cost_eval_ms"] += estimate_stats["eval_ms"]
        report["cost_windows"] += estimate_stats["windows"]
        report["cost_outliers"] += estimate_stats["outliers"]
        if estimate_stats["windows"] < options.min_cost_windows:
            report["sparse_buckets"] += 1
        elif not estimate_stats["stable"]:
            report["unstable_buckets"] += 1
            continue
        points[b] = {
            "cost_windows": estimate_stats["windows"],
            "cost_stable": estimate_stats["stable"],
            "dispersion": estimate_stats["dispersion"],
            "k": k,
            "steps": total("steps"),
            "n": n,
            "rounds": total("timed_rounds"),
            "ms": ms,
            "cost": estimate_stats["cost"] if estimate_stats["stable"] else ms / out,
            "advance": total("effective_output_tokens") / n,
            "verify": total("verified_tokens") / n,
            "accepted": int_key_sum(rows, "accepted_k"),
            "verified": int_key_sum(rows, "verify_k") if history.signature[1] else None,
            "hit": total("cap_hits") / n
            if history.signature[1]
            else sum(
                r["accepted_k"].get(k, r["accepted_k"].get(str(k), 0)) for r in rows
            )
            / n,
        }
    return points


def _graph_ok(history, b, current_k, target):
    """Allow target K if captured, or if baseline (b, current_k) is already uncaptured."""
    if history.covered(b, target):
        return True
    masks = history.graph_masks
    if masks is None:
        return True
    cur_mask = masks.get(current_k)
    if cur_mask is None:
        return False
    return bool(cur_mask) and not history.covered(b, current_k)


def graph_ranges(history, points, bs, target, report, current_k=None):
    """Split at shapes that lose a captured graph or cross the baseline graph cliff."""
    lo, hi = bs[0], bs[-1]
    if history.graph_masks is None:
        yield bs
        return
    missing = 0
    missing_ms = 0.0
    first_missing = None
    if current_k is not None:

        def group_key(b):
            if not _graph_ok(history, b, current_k, target):
                return (False, False)
            return (True, history.covered(b, current_k))

    else:

        def group_key(b):
            return (history.covered(b, target), False)

    for (covered, _), run in groupby(range(lo, hi + 1), group_key):
        if covered:
            observed = [b for b in run if b in points]
            if observed:
                yield observed
        else:
            for b in run:
                missing += 1
                if b in points:
                    missing_ms += points[b]["ms"]
                first_missing = first_missing or b
    if missing:
        report["graph_filtered"] += 1
        report["graph_gaps"].append(
            {
                "start": lo,
                "end": hi,
                "k": target,
                "missing": missing,
                "first_missing": first_missing,
                "missing_sample_ms": missing_ms,
            }
        )


def eligible_ranges(history, points, group, k, av, maximum, options, report, total):
    if (
        sum(points[b]["ms"] for b in group) < 0.015 * total
        or sum(points[b]["n"] for b in group) < options.min_samples
        or sum(points[b]["rounds"] for b in group) < options.min_timed_rounds
    ):
        return
    proposals = targets(points, group, k, av, options)
    if not av:
        # Revisit intermediate widths even after switching to a short prefix.
        proposals.extend(
            t for t in range(3, maximum + 1) if t != k and t not in proposals
        )
    if av and not any(1 <= target <= maximum for target in proposals):
        report["av_cap_blocked"] = report.get("av_cap_blocked", 0) + 1
    if maximum != k and maximum not in proposals and (not av or k + 1 in proposals):
        proposals.append(maximum)
    graph_upgrade_target = None
    if not av and history.graph_masks and any(not history.covered(b, k) for b in group):
        uncovered = [b for b in group if not history.covered(b, k)]
        has_upgrade = any(
            1 <= t < k
            and sum(history.covered(b, t) for b in uncovered) * 2 >= len(uncovered)
            for t in proposals
        )
        if not has_upgrade:
            for t in range(k - 1, 1, -1):
                if sum(history.covered(b, t) for b in uncovered) * 2 >= len(uncovered):
                    graph_upgrade_target = t
                    proposals.append(t)
                    break
    for target in proposals:
        if not 1 <= target <= maximum:
            continue
        for bs in graph_ranges(history, points, group, target, report, current_k=k):
            if (
                sum(points[b]["n"] for b in bs) < options.min_samples
                or sum(points[b]["rounds"] for b in bs) < options.min_timed_rounds
            ):
                continue
            share = sum(points[b]["ms"] for b in bs) / total
            if share < 0.015:
                continue
            if len(bs) != len(group):
                if (
                    (av or target < 3)
                    and target
                    not in (
                        maximum,
                        graph_upgrade_target,
                    )
                    and target not in targets(points, bs, k, av, options)
                ):
                    continue
                report["graph_subranges"] += 1
            yield bs[0], bs[-1], target, share


def collect_baseline(history, options, report, elapsed):
    # Keep per-step summaries separate even when the actor updates every step.
    versions, *runtime = history.signature
    key = (versions[-1], *runtime, history.sample_interval)
    if (
        getattr(history, "baseline_key", None) != key
        or history.sequence != getattr(history, "baseline_seq", -1) + 1
    ):
        history.baselines = deque(maxlen=options.history_windows)
    history.baseline_key = key
    history.baseline_seq = history.sequence
    frames = history.baselines
    if history.workload.in_trial or not history.points:
        frames.clear()
    else:
        frames.append(
            (
                history.points,
                history.gen_unit,
                history.tail_s,
                versions[:2],
                elapsed,
                history.gen_s,
                history.step_s,
            )
        )
    report["baseline_observations"] = len(frames)
    report["baseline_model_pairs"] = len({f[3] for f in frames})
    if not frames:
        return False

    def signal(i):
        values = [f[i] for f in frames if f[i] and f[i] > 0]
        return median(values) if values else None

    history.baseline_elapsed = median(f[4] for f in frames)
    history.baseline_gen_s = signal(5)
    history.baseline_step_s = signal(6)
    history.baseline_gen = signal(1)
    history.baseline_tail = signal(2)
    reference = {}
    for b, p in history.points.items():
        samples = [frame[b] for frame, *_ in frames if b in frame]
        if len(samples) < len(frames) // 2 + 1:
            continue
        # Request volume is checked on the complete target interval.
        # Small BS can still supply independent controls.
        if sum(q["rounds"] for q in samples) < options.min_timed_rounds:
            continue
        if len(samples) == 1 and not (
            p["cost_stable"] and p["cost_windows"] >= options.min_cost_windows
        ):
            continue
        cost = median(q["cost"] for q in samples)
        if (
            median(abs(q["cost"] / cost - 1) for q in samples)
            > options.max_cost_dispersion
        ):
            continue
        reference[b] = dict(
            p,
            cost=cost,
            ms=median(q["ms"] for q in samples),
            rounds=median(q["rounds"] for q in samples),
        )
        if history.signature[1]:
            accepted = Counter()
            verified = Counter()
            for sample in samples:
                accepted.update(sample["accepted"])
                verified.update(sample["verified"])
            n = sum(q["n"] for q in samples)
            reference[b].update(
                n=n,
                verified=verified,
                accepted=accepted,
                advance=sum(q["advance"] * q["n"] for q in samples) / n,
                verify=sum(q["verify"] * q["n"] for q in samples) / n,
                hit=sum(q["hit"] * q["n"] for q in samples) / n,
            )
    history.baseline_points = reference
    if not reference:
        return False
    if len(frames) == 1:
        total_ms = sum(p["ms"] for p in history.points.values())
        ref_ms = sum(p["ms"] for p in reference.values())
        if total_ms > 0 and ref_ms < 0.5 * total_ms:
            return False
    return True


def update_prices(history, maximum, table, report, options):
    # Cross-policy estimates are only comparable for the same model pair.
    versions, av, capacity, _, _ = history.signature
    shape_key = (av, capacity, maximum, history.graph_masks)
    if getattr(history, "shape_key", None) != shape_key:
        history.shape_key = shape_key
        history.round_prices = {}
    # Retain execution time per round, never old acceptance or token cost.
    # AV uses the exact-version path because its realized verify shapes vary.
    cache = history.round_prices
    stale = [
        key
        for key, entry in cache.items()
        if history.sequence - entry[0] >= options.history_windows
    ]
    for key in stale:
        del cache[key]
    if av:
        all_rows = history.frames[-1]
        report["av_shape_rows"] = sum(bool(r.get("shape_times")) for r in all_rows)
        report["av_shape_samples"] = sum(
            n for r in all_rows for _, n in r.get("shape_times", {}).values()
        )
        report["av_shape_eligible_rows"] = 0
        for (b, k), rows in history.valid_groups([history.frames[-1]]).items():
            if b not in history.points or history.points[b]["k"] != k:
                continue
            for row in rows:
                report["av_shape_eligible_rows"] += bool(row.get("shape_times"))
                for size, (ms, n) in row.get("shape_times", {}).items():
                    if (
                        not n
                        or not isfinite(ms)
                        or ms <= 0
                        or not b <= int(size) <= b * (k + 1)
                    ):
                        continue
                    key = (b, k, int(size))
                    old = cache.get(key)
                    weight = 0
                    if old and abs(ms / n / old[1] - 1) <= options.max_cost_dispersion:
                        weight = min(old[2], options.min_timed_rounds)
                    cache[key] = (
                        history.sequence,
                        (ms + (old[1] * weight if weight else 0)) / (weight + n),
                        weight + n,
                    )
    else:
        for b, p in history.points.items():
            if p["rounds"] < options.min_timed_rounds:
                continue
            key = (b, p["k"])
            price = p["ms"] / p["rounds"]
            if (
                key in cache
                and abs(price / cache[key][1] - 1) > options.max_cost_dispersion
            ):
                # A shift at this BS invalidates its unobserved alternatives.
                for other in range(1, maximum + 1):
                    cache.pop((b, other), None)
            cache[key] = (history.sequence, price, p["rounds"], p["dispersion"])
    report["cached_round_shapes"] = len(cache)
    key = (versions[:2], shape_key)
    if getattr(history, "price_key", None) != key:
        history.price_key = key
        history.prices = {}
    prices = history.prices
    for b, p in history.points.items():
        prices[b, p["k"]] = (
            history.sequence,
            p["cost"],
            p["cost_stable"],
            p["dispersion"],
        )
    history.prices = {
        k: v
        for k, v in prices.items()
        if history.sequence - v[0] < options.history_windows
    }
    supported = all(
        history.covered(b, maximum) or table[b - 1] == maximum
        for b in range(1, capacity + 1)
    )
    report["fixed_max"] = [[1, capacity, maximum]]
    report["fixed_max_supported"] = int(supported)
    if supported and history.points:
        report["fixed_max_gain"] = matrix_gain(history, 1, capacity, maximum)
        # A shorter cap censors the acceptance tail. Only extrapolate extra
        # tokens for requests that accepted the entire observed prefix.
        if not av and report["fixed_max_gain"] is None:
            low = high = 0.0
            for b, p in history.points.items():
                if p["k"] == maximum:
                    continue
                cached = cache.get((b, maximum))
                if cached is None:
                    break
                new_ms = cached[1] * p["rounds"]
                low += p["ms"] - new_ms
                high += p["ms"] - new_ms * p["advance"] / (
                    p["advance"] + p["hit"] * (maximum - p["k"])
                )
            else:
                report["fixed_max_shape_low"] = (
                    low * history.sample_interval / history.duration_ms
                )
                report["fixed_max_shape_high"] = (
                    high * history.sample_interval / history.duration_ms
                )


def prefix_advance(point, target):
    return (
        1
        + sum(min(int(j), target) * count for j, count in point["accepted"].items())
        / point["n"]
    )


def _round_costs(points):
    costs = {}
    for b, point in points.items():
        if point.get("rounds", 0) > 0 and point.get("ms", 0) > 0:
            costs.setdefault(point["k"], []).append((b, point["ms"] / point["rounds"]))
    return costs


def _load_share(b, p, peak, same_k):
    """Estimate the verify-sensitive fraction of round time from observed BS scaling."""
    rounds = p.get("rounds", 0)
    if rounds > 0 and p.get("ms", 0) > 0:
        cur_ms = p["ms"] / rounds
        # Discount batch-dependent growth at low/mid BS where KV-cache bandwidth
        # and drafter batching (both insensitive to verify width K) dominate.
        load_weight = 0.25 + 0.75 * min(1.0, b / max(1, peak))
        lower = [ms for ob, ms in same_k if ob <= b / 2]
        if lower:
            floor_ms = min(lower)
            if cur_ms > floor_ms > 0:
                return min(0.85, (cur_ms - floor_ms) / cur_ms) * load_weight
            return 0.0
        if same_k and max(ob for ob, _ in same_k) >= 2 * b:
            floor_ms = min(ms for _, ms in same_k)
            raw = max(0.0, min(0.85, (cur_ms - floor_ms) / cur_ms))
            return raw * load_weight
    return 0.5 * (b / peak)


def probe_prior(history, target, region, round_costs=None):
    # Rank unknown shapes only. Higher concurrency increases the fraction
    # of work sensitive to verification width. Charge lost prefix tokens.
    peak = max(history.baseline_points)
    saved = 0.0
    for b, p in region:
        k = p["k"]
        cached = history.round_prices.get((b, target))
        if target > k:
            # Use the midpoint of the censored tail for ranking only.
            extra = 0.5 * p["hit"] * (target - k)
            ratio = cached[1] * p["rounds"] / p["ms"] if cached else 1.0
            gain = 1 - ratio * p["advance"] / (p["advance"] + extra)
        else:
            if cached:
                ratio = cached[1] * p["rounds"] / p["ms"]
            else:
                if round_costs is None:
                    round_costs = _round_costs(history.baseline_points)
                share = _load_share(b, p, peak, round_costs.get(k, ()))
                # For short prefixes rank adjacent probes first: only credit
                # one unmeasured step of savings until the shape is priced.
                width = k - target if k >= 6 else 1
                ratio = 1 - share * width / (k + 1)
            gain = 1 - ratio * p["advance"] / prefix_advance(p, target)
        saved += gain * p["ms"]
    return saved / sum(p["ms"] for _, p in region)


def matrix_gain(history, lo, hi, target):
    # Price the same output volume. Unchanged BS contribute zero savings.
    savings = 0.0
    for b, p in history.points.items():
        if lo <= b <= hi and p["k"] != target:
            price = history.prices.get((b, target))
            if price is None:
                return None
            savings += p["ms"] * (1 - price[1] / p["cost"])
    return savings * history.sample_interval / history.duration_ms


def probe_signal(region, share):
    # Only compare observations at the same serving K. Model versions alone
    # do not justify repeating an unchanged experiment.
    n = sum(p["n"] for _, p in region)
    return (
        share,
        sum(p["ms"] for _, p in region) / sum(p["rounds"] for _, p in region),
        *(
            sum(p[field] * p["n"] for _, p in region) / n
            for field in ("advance", "verify", "hit")
        ),
    )


def unchanged_probe(state, key, signal, noise):
    lo, hi, old, new = key
    for (a, b, source, target), previous in state.probe_signals.items():
        if (source, target) != (old, new):
            continue
        overlap = min(hi, b) - max(lo, a) + 1
        if overlap < 0.8 * (max(hi, b) - min(lo, a) + 1):
            continue
        if all(
            abs(x - y) <= max(noise, 0.1) * max(abs(y), scale)
            for x, y, scale in zip(signal, previous, (0.1, 1e-9, 1, 1, 1), strict=True)
        ):
            return True
    return False


def plan(history, table, report, options):
    versions, av, capacity, maximum, schedule = history.signature
    if not hasattr(history, "workload"):
        history.workload = Workload()
    state = history.workload
    history.alternatives = []
    points = history.points = points_for(history, table, options, report)
    elapsed = (
        sum(row["counts"].get("timed_ms", 0) for row in history.frames[-1])
        * history.sample_interval
    )
    history.has_gen = bool(history.gen_s and history.gen_s > 0)
    history.duration_ms = max(1, elapsed, (history.gen_s or 0) * 1000)
    update_prices(history, maximum, table, report, options)
    ready = collect_baseline(history, options, report, elapsed)
    trigger = state.observe(points, (av, capacity, maximum))
    if options.publication == "online" and points:
        trigger = trigger or "online"
    report.update(
        trigger=trigger,
        reason="stable",
        supported_batch_sizes=len(points),
        graph_filtered=0,
        graph_gaps=[],
        graph_subranges=0,
    )
    if not schedule or min(table) < 1:
        return dict(
            report, reason="missing_schedule" if not schedule else "zero_k_region"
        )
    if not trigger or not points:
        return report
    if not ready:
        return dict(report, reason="insufficient_baseline")
    if getattr(history, "require_timings", False) and not (
        history.baseline_gen_s and history.baseline_step_s and history.baseline_gen
    ):
        return dict(report, reason="missing_baseline_timings")
    points = history.baseline_points
    total = max(
        history.baseline_elapsed / history.sample_interval,
        sum(p["ms"] for p in points.values()),
    )
    report["reason"] = "insufficient_coverage"
    choices = []
    report["unprofitable_candidates"] = 0
    round_costs = None if av else _round_costs(points)
    for start, end, k in report["current"]:
        groups = {}
        for b in sorted(points):
            if start <= b <= end:
                groups.setdefault(bucket(b), []).append(b)
        for bs in list(groups.values()):
            # Preserve a comparison region even on a single dominant tier.
            if len(bs) >= 4 and sum(points[b]["ms"] for b in bs) > 0.95 * total:
                half = len(bs) // 2
                groups.pop(bucket(bs[0]))
                groups[(bucket(bs[0]), 0)] = bs[:half]
                groups[(bucket(bs[0]), 1)] = bs[half:]
        for group in groups.values():
            for lo, hi, target, share in eligible_ranges(
                history, points, group, k, av, maximum, options, report, total
            ):
                controls = [p for b, p in points.items() if not lo <= b <= hi]
                minimum = options.min_timed_rounds
                if len(controls) < options.min_control_groups:
                    minimum = max(
                        minimum, options.min_control_groups * options.min_cost_windows
                    )
                if (
                    len(controls) < 2
                    or sum(p["rounds"] for p in controls) < minimum
                    or sum(p["ms"] for p in controls) < 0.05 * total
                ):
                    report["reason"] = "missing_control"
                    continue
                key = (lo, hi, k, target)
                last = state.attempts.get(key)
                gain = state.forecast(key)
                region = [(b, p) for b, p in points.items() if lo <= b <= hi]
                fraction = (
                    share
                    * total
                    * history.sample_interval
                    / max(
                        total * history.sample_interval,
                        (history.baseline_gen_s or 0) * 1000,
                    )
                )
                predicted = matrix_gain(history, lo, hi, target)
                # A price is transferable only within one model pair. Sparse
                # observations are not enough to bypass the exploration budget.
                noise = max(p["dispersion"] for _, p in region)
                if predicted is None and not av:
                    # A model update invalidates token prices, not execution
                    # times. Discount probes with noisy historical shapes.
                    for b, _ in region:
                        cached = history.round_prices.get((b, target))
                        if cached:
                            noise = max(noise, cached[3])
                if predicted is not None:
                    prices = [history.prices[b, target] for b, _ in region]
                    noise = max(noise, max(price[3] for price in prices))
                    if predicted <= 0:
                        report["unprofitable_candidates"] += 1
                        continue
                    if not all(price[2] for price in prices) or not all(
                        p["cost_stable"] for _, p in region
                    ):
                        predicted = None
                if predicted is None and unchanged_probe(
                    state, key, probe_signal(region, share), noise
                ):
                    report["reason"] = "unchanged_probe"
                    continue
                blocked, _ = state.probe_limits(bucket(lo))
                if blocked and (
                    predicted is None or predicted < options.min_improvement * share
                ):
                    report["reason"] = "probe_backoff"
                    continue
                av_stats = {}
                if av:
                    av_stats = av_estimate(
                        region, target, history.round_prices, options
                    )
                    hint = targets(points, [b for b, _ in region], k, True, options)
                    if (
                        not hint
                        or (target < k and target < hint[0])
                        or (target > k and hint[0] <= k)
                    ):
                        continue
                    if target < k and (
                        av_stats["advance_loss"] > options.max_advance_loss
                        or av_stats["verification_saving"]
                        < options.min_verification_saving
                    ):
                        report["av_prefix_blocked"] = (
                            report.get("av_prefix_blocked", 0) + 1
                        )
                        continue
                    if (
                        av_stats["shape_gain"] is not None
                        and av_stats["shape_gain"] <= 0
                    ):
                        report["unprofitable_candidates"] += 1
                        continue
                    prior = av_stats["shape_gain"]
                    if prior is None:
                        # Priority is opportunity, not a predicted wall-clock gain.
                        prior = (
                            av_stats["verification_saving"] - av_stats["advance_loss"]
                            if target < k
                            else av_stats["cap_pressure"] / (target - k)
                        )
                else:
                    prior = probe_prior(history, target, region, round_costs)
                if not av and gain is not None and trigger in ("periodic", "bootstrap"):
                    prior = (prior + gain) / 2
                confidence = 1.0
                if predicted is None and not av and k >= 6 and target < k:
                    # Prefer the coarse midpoint before testing a smaller prefix.
                    confidence = max(hi / max(points), 0.1)
                    if target < k // 2:
                        confidence *= 0.5
                if predicted is None and not av and target < k and history.graph_masks:
                    reg_ms = sum(p["ms"] for _, p in region)
                    if reg_ms > 0:
                        upgrade_share = (
                            sum(
                                p["ms"]
                                for b, p in region
                                if not history.covered(b, k)
                                and history.covered(b, target)
                            )
                            / reg_ms
                        )
                        eager_only_share = (
                            sum(
                                p["ms"]
                                for b, p in region
                                if not history.covered(b, k)
                                and not history.covered(b, target)
                            )
                            / reg_ms
                        )
                        if upgrade_share >= 0.5:
                            # Crossing from eager into FULL CUDA Graph is the strongest
                            # latency cliff; undo the sub-midpoint penalty and boost priority.
                            if k >= 6 and target < k // 2:
                                confidence *= 2.0
                            confidence *= 1.0 + upgrade_share
                        elif eager_only_share >= 0.5:
                            # Eager -> eager has no graph speedup; rank behind graph upgrades.
                            confidence *= 0.35
                bootstrap_probe = (
                    predicted is None
                    # Only the first publication can use the weak bootstrap
                    # prior. Later probes must clear the normal cost gate.
                    and state.bootstrap > 0
                    and versions[-1] == 0
                    and options.allow_probes
                    and not av
                    and 0 <= fraction * prior < 0.001
                )
                if (
                    predicted is None
                    and not bootstrap_probe
                    and prior <= max(noise, options.min_improvement)
                ):
                    report["unprofitable_candidates"] += 1
                    continue
                # With unchanged prefix acceptance and round cost, increasing K
                # can add at most target-k tokens per request. Do not apply this
                # prior to AV or override a measured comparison.
                optimistic = fraction
                if predicted is None and target > k and not av:
                    optimistic = (
                        sum(
                            p["ms"] * (target - k) / (p["advance"] + target - k)
                            for _, p in region
                        )
                        * history.sample_interval
                        / history.duration_ms
                    )
                # Require the estimated saving to clear observed timing noise.
                minimum = max(options.min_improvement, noise) * share
                if predicted is None and not history.baseline_gen_s:
                    minimum = max(minimum, 0.015)
                potential = predicted if predicted is not None else optimistic
                if potential <= 0 or potential < minimum:
                    report["unprofitable_candidates"] += 1
                    continue
                choices.append(
                    dict(
                        batch_size=lo,
                        end=hi,
                        current_k=k,
                        k=target,
                        reason="measured"
                        if predicted is not None
                        else "interval_probe",
                        time_share=share,
                        priority=predicted
                        if predicted is not None
                        else (
                            fraction
                            * max(prior, 0.001)
                            * confidence
                            / (1 + int(last is not None))
                        ),
                        predicted_global_gain=predicted,
                        **av_stats,
                        probe_gain_prior=None
                        if predicted is not None
                        or bootstrap_probe
                        or (av and av_stats["shape_gain"] is None)
                        else fraction * prior,
                    )
                )
    report["graph_gaps"] = sorted(
        report["graph_gaps"], key=lambda gap: gap["missing_sample_ms"], reverse=True
    )[:8]
    if not choices and report["unprofitable_candidates"]:
        report["reason"] = "insufficient_projected_gain"
    if choices:
        # Apply disjoint, directly priced improvements together; leave a
        # control region untouched. Unknown costs get one isolated probe.
        selected = []
        covered = set()
        for item in sorted(choices, key=lambda c: c["priority"], reverse=True):
            if item["reason"] != "measured":
                continue
            region = set(range(item["batch_size"], item["end"] + 1))
            if covered & region:
                continue
            remaining = [
                p for b, p in points.items() if b not in covered and b not in region
            ]
            required_rounds = options.min_timed_rounds
            if len(remaining) < options.min_control_groups:
                required_rounds = max(
                    required_rounds,
                    options.min_control_groups * options.min_cost_windows,
                )
            if (
                len(remaining) < 2
                or sum(p["ms"] for p in remaining) < 0.05 * total
                or sum(p["rounds"] for p in remaining) < required_rounds
            ):
                continue
            selected.append(item)
            covered.update(region)
        history.alternatives = sorted(
            (c for c in choices if c["reason"] == "interval_probe"),
            key=lambda c: c["priority"],
            reverse=True,
        )
        if not selected:
            if state.bootstrap:
                cutoff = 0.5 * max(x["priority"] for x in choices)
                hot = [
                    c
                    for c in choices
                    if c["priority"] >= cutoff
                    and not any(
                        lo <= c["end"] and hi >= c["batch_size"]
                        for lo, hi, _, _ in state.attempts
                    )
                ]
                choices = hot or choices
            selected = [max(choices, key=lambda c: c["priority"])]
        best = selected[0]
        if options.publication == "recommend":
            lo, hi = best["batch_size"], best["end"]
            key = (lo, hi, best["current_k"], best["k"])
            state.started(key)
            state.probe_signals[key] = probe_signal(
                [(b, p) for b, p in points.items() if lo <= b <= hi], best["time_share"]
            )
            state.finish(None, None, False)
        values = table.copy()
        for item in selected:
            values[item["batch_size"] - 1 : item["end"]] = [item["k"]] * (
                item["end"] - item["batch_size"] + 1
            )
        report.update(
            changes=selected,
            decision="recommend" if best["reason"] == "measured" else "probe",
            candidate=compress(values),
            reason=best["reason"],
        )
    return report
