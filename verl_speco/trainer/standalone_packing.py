# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Metadata-only DSpark scheduling and shared CPU packing geometry."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice, product
from time import perf_counter
from typing import NamedTuple

import numpy as np

_SUPPORTED_ALGORITHMS = frozenset({"DSPARK", "DSV4_DSPARK"})
_DOC_CACHE_LIMIT = 8192


def validate_buckets(buckets, block, limit):
    if block <= 0 or any(type(b) is not int or b <= 0 or b % block for b in buckets):
        raise ValueError(
            "static_buckets must be positive integer multiples of block_size"
        )
    if list(buckets) != sorted(set(buckets)):
        raise ValueError("static_buckets must be strictly increasing")
    if limit < 0 or (buckets and limit and limit not in buckets):
        raise ValueError("Scheduled max_packed_len must be a member of static_buckets")


def packed_layout(lengths, block, buckets, limit):
    """Place whole documents, minimizing rows first, then shared bucket width."""
    sizes = [n + (-n) % block for n in lengths]
    if not buckets:
        offsets = []
        # Match main's ordered multi-row packing for a dynamic width cap.
        used = [0]
        for size in sizes:
            if limit and size > limit:
                raise ValueError(
                    "One sample exceeds max_packed_len after block alignment"
                )
            if limit and used[-1] + size > limit:
                used.append(0)
            offsets.append((len(used) - 1, used[-1]))
            used[-1] += size
        return offsets, (len(used), max(used))

    cap = limit or buckets[-1]
    largest = max(sizes)
    if largest > cap:
        raise ValueError("A block-aligned sample exceeds the static packing limit")
    total = sum(sizes)
    order = list(range(len(sizes)))
    if total > cap:
        order.sort(key=sizes.__getitem__, reverse=True)

    def place(width):
        used = []
        offsets = [None] * len(sizes)
        for i in order:
            size = sizes[i]
            # Best-Fit Decreasing reduces multi-row fragmentation without
            # changing single-row placement.
            best_row = -1
            best_rem = width + 1
            for r, n in enumerate(used):
                rem = width - (n + size)
                if 0 <= rem < best_rem:
                    best_rem = rem
                    best_row = r
                    if rem == 0:
                        break
            if best_row < 0:
                best_row = len(used)
                used.append(0)
            offsets[i] = (best_row, used[best_row])
            used[best_row] += size
        return offsets, (len(used), width)

    best = place(cap)
    for width in buckets:
        if largest <= width < cap and width * best[1][0] >= total:
            candidate = place(width)
            if candidate[1] < best[1]:
                best = candidate
    return best


@dataclass(frozen=True)
class Document:
    length: int
    candidates: int
    history: int
    labels: int
    partial_candidates: int


class PackedStats(NamedTuple):
    work: float
    full: int
    kept: int
    shape: tuple[int, int]

    @property
    def slots(self):
        return self.shape[0] * self.shape[1]


class WindowStats(NamedTuple):
    work: float
    slots: int
    full: int
    kept: int
    max_slots: int = 0
    shapes: int = 0

    def improves(self, other):
        if self.full < other.full:
            return False
        # Preserve partial tail anchors strictly when no full anchors exist;
        # when full anchors dominate, do not let a tiny tail-alignment shift
        # (<1% of full anchors) veto a meaningful critical-path speedup.
        if self.kept < other.kept:
            tail_tolerance = int(0.01 * other.full)
            if (
                other.full == 0
                or self.work >= other.work - 1e-9
                or other.kept - self.kept > tail_tolerance
            ):
                return False
        # Never increase peak per-rank memory footprint.
        if self.max_slots > other.max_slots:
            return False
        if self.work < other.work - 1e-9:
            # Allow a small aggregate slot increase on non-bottleneck ranks
            # when critical-path step work drops meaningfully without raising
            # peak single-rank slots.
            return self.slots <= other.slots or self.work < other.work * 0.99
        if self.work > other.work + 1e-9:
            # Allow modest extra compute only when recovering dropped anchors
            # strictly improves work-per-anchor without adding slots.
            return (
                self.full > other.full
                and self.slots <= other.slots
                and other.full > 0
                and self.work * other.full < other.work * self.full
            )
        if self.slots > other.slots:
            return False
        return (self.full, -self.slots, -self.shapes, self.kept) > (
            other.full,
            -other.slots,
            -other.shapes,
            other.kept,
        )


def _describe_active_array(
    active: np.ndarray, block: int, sliding_window: int | None = None
) -> Document:
    n = int(active.size)
    if n == 0:
        return Document(0, 0, 0, 0, 0)
    # Contiguous active run length starting at each position (inclusive),
    # computed in O(n) vectorized NumPy without Python token loops.
    rev = active[::-1]
    idx = np.arange(n, dtype=np.int64)
    last_false = np.maximum.accumulate(np.where(~rev, idx, -1))
    run_incl = (idx - last_false)[::-1]
    count = history = labels = 0
    valid_end = n - block
    if valid_end > 0:
        run_after = run_incl[1 : valid_end + 1]
        eligible = active[:valid_end] & (run_after > 0)
        count = int(np.count_nonzero(eligible))
        if count:
            pos_hist = np.arange(1, valid_end + 1, dtype=np.int64)
            if sliding_window:
                pos_hist = np.minimum(pos_hist, sliding_window)
            history = int(pos_hist[eligible].sum())
            labels = int(np.minimum(run_after[eligible], block).sum())
    tail_start = max(0, n - block)
    partial = (
        int(np.count_nonzero(active[tail_start : n - 1] & active[tail_start + 1 : n]))
        if n - tail_start > 1
        else 0
    )
    return Document(n, count, history, labels, partial)


@dataclass(frozen=True)
class DraftPlanner:
    block: int
    anchors: int
    window: int
    buckets: tuple[int, ...]
    limit: int
    lookahead: int
    sliding_window: int | None = None
    sliding_lookahead: bool = False
    balance_uneven_ranks: bool = False
    query_weight: float = 4.0
    label_weight: float = 1.5
    attn_weight: float = 5.0 / 4096.0
    _doc_cache: dict[tuple[str, int, int], Document] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _reservoir_ages: dict[str, int] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )

    @classmethod
    def from_config(cls, drafter, *, references):
        training = drafter.training
        packing = training.get("packing") or {}
        enabled = packing.get("cost_aware", False)
        steps = packing.get("lookahead_steps", 1)
        buckets = tuple(packing.get("static_buckets", ()))
        sliding_lookahead = packing.get("sliding_lookahead", False)
        balance_uneven_ranks = packing.get("balance_uneven_ranks", False)
        if type(enabled) is not bool:
            raise ValueError("packing.cost_aware must be a boolean")
        if type(sliding_lookahead) is not bool:
            raise ValueError("packing.sliding_lookahead must be a boolean")
        if type(balance_uneven_ranks) is not bool:
            raise ValueError("packing.balance_uneven_ranks must be a boolean")
        if type(steps) is not int or steps < 1 or (steps > 1 and not enabled):
            raise ValueError(
                "lookahead_steps must be positive and requires cost_aware above 1"
            )
        if sliding_lookahead and (not enabled or steps <= 1):
            raise ValueError(
                "sliding_lookahead requires cost_aware=true and lookahead_steps > 1"
            )
        if balance_uneven_ranks and not enabled:
            raise ValueError("balance_uneven_ranks requires cost_aware=true")
        if not enabled and not buckets:
            return None
        algorithm = str(drafter.speculative_algorithm).upper()
        if (
            not references
            or not packing.get("enable")
            or algorithm not in _SUPPORTED_ALGORITHMS
        ):
            raise ValueError(
                "Scheduled/static packing requires DSPARK/DSV4_DSPARK, ray_reference and packing.enable"
            )
        is_dsv4 = algorithm == "DSV4_DSPARK"
        raw_block = training.get(
            "dsv4_dspark_block_size" if is_dsv4 else "dspark_block_size"
        )
        if raw_block is None:
            raw_block = training.get("dspark_block_size")
        block = int(raw_block)
        limit = int(packing.get("max_packed_len", 0) or 0)
        validate_buckets(buckets, block, limit)
        if not enabled:
            return None
        raw_anchors = training.get(
            "dsv4_dspark_num_anchors" if is_dsv4 else "dspark_num_anchors"
        )
        if raw_anchors is None:
            raw_anchors = training.get("dspark_num_anchors")
        raw_window = training.get(
            "dsv4_dspark_max_window" if is_dsv4 else "dspark_max_window"
        )
        if raw_window is None:
            raw_window = training.get("dspark_max_window")
        raw_sw = training.get("dspark_sliding_window")
        if raw_sw is None:
            raw_sw = training.get("dflash_sliding_window")
        sliding_window = int(raw_sw) if raw_sw else None
        num_layers = int(training.get("dspark_num_hidden_layers") or 5)
        num_ctx_layers = int(training.get("dspark_num_target_layers") or 5)
        # Relative cost of one physical draft query slot vs one context slot:
        # L layers of Q/O+SwiGLU MLP against context fc + L layers of K/V + H2D.
        query_weight = round(
            6.0 * num_layers / max(num_ctx_layers + 0.5 * num_layers, 1.0), 4
        )
        # Active supervised labels incur full-vocab lm_head + CE/TV HBM passes
        # when distribution losses are explicitly enabled in training config.
        has_loss_cfg = any(
            training.get(k) is not None
            for k in (
                "dspark_l1_loss_alpha",
                "dspark_lk_loss_alpha",
                "dspark_confidence_loss_alpha",
            )
        )
        if has_loss_cfg:
            has_dist = (
                float(training.get("dspark_l1_loss_alpha") or 0.0) > 0
                or float(training.get("dspark_lk_loss_alpha") or 0.0) > 0
                or float(training.get("dspark_confidence_loss_alpha") or 0.0) > 0
            )
            label_weight = 4.5 if has_dist else 2.5
        else:
            label_weight = 1.5
        attn_weight = num_layers / 4096.0
        return cls(
            block=block,
            anchors=int(raw_anchors),
            window=int(raw_window or 0),
            buckets=buckets,
            limit=limit,
            lookahead=steps,
            sliding_window=sliding_window,
            sliding_lookahead=sliding_lookahead,
            balance_uneven_ranks=balance_uneven_ranks,
            query_weight=query_weight,
            label_weight=label_weight,
            attn_weight=attn_weight,
        )

    def describe(self, entry):
        request = entry.tag["request"]
        positions = request["feature_positions"]
        mask = request["loss_mask"]
        cache_key = (entry.key, id(mask), len(positions))
        cached = self._doc_cache.get(cache_key)
        if cached is not None:
            return cached
        precomputed = entry.tag.get("_speco_doc_stats")
        if (
            isinstance(precomputed, dict)
            and precomputed.get("block") == self.block
            and precomputed.get("window") == self.window
            and precomputed.get("sliding_window") == self.sliding_window
        ):
            doc = Document(
                int(precomputed["length"]),
                int(precomputed["candidates"]),
                int(precomputed["history"]),
                int(precomputed["labels"]),
                int(precomputed["partial_candidates"]),
            )
        else:
            mask_arr = np.asarray(mask)
            pos_arr = np.asarray(positions, dtype=np.intp)
            active = mask_arr[pos_arr] > 0
            if self.window and active.size > self.window:
                nz = np.flatnonzero(active)
                first = int(nz[0]) if nz.size else int(active.size)
                start = min(max(first - self.window // 2, 0), active.size - self.window)
                active = active[start : start + self.window]
            doc = _describe_active_array(active, self.block, self.sliding_window)
        if len(self._doc_cache) >= _DOC_CACHE_LIMIT:
            del self._doc_cache[next(iter(self._doc_cache))]
        self._doc_cache[cache_key] = doc
        return doc

    def _packed_stats(self, docs):
        """Roofline-aligned token-equivalent cost proxy for DSpark forward/backward."""
        offsets, (rows, width) = packed_layout(
            [doc.length for doc in docs], self.block, self.buckets, self.limit
        )
        counts = [0] * rows
        histories = [0] * rows
        labels = [0] * rows
        partial = [0] * rows
        for doc, (row, offset) in zip(docs, offsets):
            if offset + doc.length == width:
                partial[row] = doc.partial_candidates
            counts[row] += doc.candidates
            histories[row] += doc.history
            labels[row] += doc.labels
        # Context projection + K/V + H2D (rows * width), draft query backbone
        # (rows * query_weight * B * A), plus expected active LM-head/loss and
        # monotonic attention cost (never shrinking when padded width grows).
        work = rows * (width + self.query_weight * self.block * self.anchors)
        for count, history, targets in zip(counts, histories, labels):
            if count:
                fraction = min(count, self.anchors) / count
                work += fraction * (
                    self.label_weight * targets
                    + self.attn_weight * self.block * history
                )
        full = sum(min(n, self.anchors) for n in counts)
        kept = sum(min(n + tail, self.anchors) for n, tail in zip(counts, partial))
        return PackedStats(work, full, kept, (rows, width))

    def cost(self, docs):
        return self._packed_stats(docs).work

    def _summarize(self, stats, world_size):
        work = sum(
            max(s.work for s in stats[i : i + world_size])
            for i in range(0, len(stats), world_size)
        )
        return WindowStats(
            work=work,
            slots=sum(s.slots for s in stats),
            full=sum(s.full for s in stats),
            kept=sum(s.kept for s in stats),
            max_slots=max(s.slots for s in stats),
            shapes=len({s.shape for s in stats}),
        )

    def _plan_groups(self, entries, world_size, batch_size, *, metrics=None):
        """Balance synchronous updates without buying speed by dropping anchors."""
        started = perf_counter()
        docs = {entry.key: self.describe(entry) for entry in entries}
        keys = [entry.key for entry in entries]
        cache: dict[tuple[str, ...], PackedStats] = {}

        def packed(group):
            key = tuple(group)
            stat = cache.get(key)
            if stat is None:
                stat = self._packed_stats([docs[k] for k in key])
                cache[key] = stat
            return stat

        groups = [keys[i : i + batch_size] for i in range(0, len(keys), batch_size)]
        num_groups = len(groups)
        num_steps = num_groups // world_size
        stats = [packed(g) for g in groups]
        baseline = current = self._summarize(stats, world_size)

        single_work = {k: packed([k]).work for k in keys}
        ordered = sorted(keys, key=single_work.__getitem__, reverse=True)
        greedy = [[] for _ in groups]
        step_size = world_size * batch_size
        if self.balance_uneven_ranks and world_size > 1 and batch_size > 1:
            # Assign the world_size heaviest docs of each step 1-per-rank so
            # every rank is nonempty, then place remaining docs onto the least
            # loaded rank without forcing a rigid per-rank sample count.
            for step in range(num_steps):
                start = step * world_size
                slice_keys = ordered[step * step_size : (step + 1) * step_size]
                for offset in range(world_size):
                    greedy[start + offset].append(slice_keys[offset])
                for key in slice_keys[world_size:]:
                    choices = []
                    for rank in range(start, start + world_size):
                        group = greedy[rank]
                        prior = packed(group).full
                        candidate = packed(group + [key])
                        overflow = docs[key].candidates + prior - candidate.full
                        choices.append(
                            (
                                overflow,
                                candidate.work,
                                candidate.slots,
                                len(group),
                                rank,
                            )
                        )
                    greedy[min(choices)[-1]].append(key)
        else:
            # Keep comparable work in the same update. Prefer placements that
            # retain anchors, then balance rank cost and avoid bucket boundaries.
            for i, key in enumerate(ordered):
                start = i // step_size * world_size
                choices = []
                for rank in range(start, start + world_size):
                    group = greedy[rank]
                    if len(group) == batch_size:
                        continue
                    prior = packed(group).full if group else 0
                    candidate = packed(group + [key])
                    overflow = docs[key].candidates + prior - candidate.full
                    choices.append(
                        (overflow, candidate.work, candidate.slots, len(group), rank)
                    )
                greedy[min(choices)[-1]].append(key)

        proposed_stats = [packed(g) for g in greedy]
        proposed = self._summarize(proposed_stats, world_size)
        if proposed.improves(current):
            groups, stats, current = greedy, proposed_stats, proposed

        # Incremental state for fast O(world_size) move evaluation.
        step_works = [
            max(stats[s * world_size + r].work for r in range(world_size))
            for s in range(num_steps)
        ]
        shape_hist: dict[tuple[int, int], int] = {}
        for s in stats:
            shape_hist[s.shape] = shape_hist.get(s.shape, 0) + 1

        swaps = 0
        trials = 0
        max_trials = 512

        def try_pair(i, j, left, right):
            nonlocal current, swaps, trials
            if trials >= max_trials:
                return False
            trials += 1
            old_i, old_j = stats[i], stats[j]
            new_i, new_j = packed(left), packed(right)
            delta_full = (new_i.full + new_j.full) - (old_i.full + old_j.full)
            if delta_full < 0:
                return False
            new_full = current.full + delta_full
            new_kept = (
                current.kept + (new_i.kept + new_j.kept) - (old_i.kept + old_j.kept)
            )
            new_slots = (
                current.slots
                + (new_i.slots + new_j.slots)
                - (old_i.slots + old_j.slots)
            )
            # Incremental peak single-rank slots.
            pair_max_slots = max(new_i.slots, new_j.slots)
            if pair_max_slots > current.max_slots:
                new_max_slots = pair_max_slots
            elif old_i.slots == current.max_slots or old_j.slots == current.max_slots:
                new_max_slots = pair_max_slots
                for idx, st in enumerate(stats):
                    if idx != i and idx != j and st.slots > new_max_slots:
                        new_max_slots = st.slots
            else:
                new_max_slots = current.max_slots
            # Incremental critical-path step work (only touches steps si and sj).
            si, sj = i // world_size, j // world_size
            if si == sj:
                base = si * world_size
                new_si = max(new_i.work, new_j.work)
                for r in range(base, base + world_size):
                    if r != i and r != j and stats[r].work > new_si:
                        new_si = stats[r].work
                new_work = current.work - step_works[si] + new_si
                new_sj = new_si
            else:
                base_i = si * world_size
                new_si = new_i.work
                for r in range(base_i, base_i + world_size):
                    if r != i and stats[r].work > new_si:
                        new_si = stats[r].work
                base_j = sj * world_size
                new_sj = new_j.work
                for r in range(base_j, base_j + world_size):
                    if r != j and stats[r].work > new_sj:
                        new_sj = stats[r].work
                new_work = (
                    current.work - step_works[si] - step_works[sj] + new_si + new_sj
                )
            # Incremental distinct shape count.
            delta_shapes = 0
            old_shapes = (old_i.shape, old_j.shape)
            new_shapes = (new_i.shape, new_j.shape)
            if old_shapes != new_shapes:
                touched = set(old_shapes) | set(new_shapes)
                for sh in touched:
                    before = shape_hist.get(sh, 0)
                    after = (
                        before
                        - int(sh == old_i.shape)
                        - int(sh == old_j.shape)
                        + int(sh == new_i.shape)
                        + int(sh == new_j.shape)
                    )
                    if before > 0 and after == 0:
                        delta_shapes -= 1
                    elif before == 0 and after > 0:
                        delta_shapes += 1
            score = WindowStats(
                work=new_work,
                slots=new_slots,
                full=new_full,
                kept=new_kept,
                max_slots=new_max_slots,
                shapes=current.shapes + delta_shapes,
            )
            if not score.improves(current):
                return False
            groups[i], groups[j] = left, right
            stats[i], stats[j] = new_i, new_j
            step_works[si] = new_si
            if sj != si:
                step_works[sj] = new_sj
            for sh in old_shapes:
                cnt = shape_hist[sh] - 1
                if cnt == 0:
                    del shape_hist[sh]
                else:
                    shape_hist[sh] = cnt
            for sh in new_shapes:
                shape_hist[sh] = shape_hist.get(sh, 0) + 1
            current = score
            swaps += 1
            return True

        def try_swap(i, j, a, b):
            left, right = groups[i].copy(), groups[j].copy()
            left[a], right[b] = right[b], left[a]
            return try_pair(i, j, left, right)

        def try_move(src, dst, a):
            if len(groups[src]) <= 1:
                return False
            left, right = groups[src].copy(), groups[dst].copy()
            right.append(left.pop(a))
            return try_pair(src, dst, left, right)

        # Phase 1: Straggler-guided & overflow-guided iterative improvement.
        # Directly targets bottleneck ranks across any world_size and step gap.
        for _ in range(4):
            if trials >= max_trials:
                break
            improved = False
            # 1a) Intra-step straggler balancing: pair argmax rank with lightest ranks.
            if world_size > 1:
                step_order = sorted(
                    range(num_steps),
                    key=lambda s: step_works[s]
                    - min(stats[s * world_size + r].work for r in range(world_size)),
                    reverse=True,
                )
                for s in step_order:
                    if trials >= max_trials:
                        break
                    base = s * world_size
                    ranks = sorted(
                        range(base, base + world_size),
                        key=lambda g: stats[g].work,
                        reverse=True,
                    )
                    hi = ranks[0]
                    for lo in reversed(ranks[1:]):
                        if trials >= max_trials or stats[hi].work <= stats[lo].work:
                            break
                        hi_idx = sorted(
                            range(len(groups[hi])),
                            key=lambda a: single_work[groups[hi][a]],
                            reverse=True,
                        )
                        lo_idx = sorted(
                            range(len(groups[lo])),
                            key=lambda b: single_work[groups[lo][b]],
                        )
                        found = False
                        if self.balance_uneven_ranks and len(groups[hi]) > 1:
                            for a in hi_idx:
                                if try_move(hi, lo, a):
                                    improved = found = True
                                    break
                        if not found:
                            for a in hi_idx:
                                for b in lo_idx:
                                    if (
                                        single_work[groups[hi][a]]
                                        <= single_work[groups[lo][b]]
                                    ):
                                        continue
                                    if try_swap(hi, lo, a, b):
                                        improved = found = True
                                        break
                                if found or trials >= max_trials:
                                    break
                        if found:
                            break

            # 1b) Anchor-overflow recovery: swap high-candidate docs from
            # overflowing groups with low-candidate docs in underfilled groups.
            overflow_groups = [
                g
                for g in range(num_groups)
                if sum(docs[k].candidates for k in groups[g]) > stats[g].full
            ]
            underfilled_groups = [
                g
                for g in range(num_groups)
                if stats[g].full < self.anchors * stats[g].shape[0]
            ]
            for hi in overflow_groups:
                if trials >= max_trials:
                    break
                hi_cands = sorted(
                    range(len(groups[hi])),
                    key=lambda a: docs[groups[hi][a]].candidates,
                    reverse=True,
                )
                for lo in underfilled_groups:
                    if lo == hi or trials >= max_trials:
                        continue
                    lo_cands = sorted(
                        range(len(groups[lo])),
                        key=lambda b: docs[groups[lo][b]].candidates,
                    )
                    found = False
                    for a in hi_cands:
                        for b in lo_cands:
                            if (
                                docs[groups[hi][a]].candidates
                                <= docs[groups[lo][b]].candidates
                            ):
                                continue
                            if try_swap(hi, lo, a, b):
                                improved = found = True
                                break
                        if found or trials >= max_trials:
                            break
                    if found:
                        break

            # 1c) Cross-step straggler clustering: trade an outlier heavy doc
            # from a lighter step with a light doc from a heavier step's low rank.
            if num_steps > 1 and trials < max_trials:
                sorted_steps = sorted(
                    range(num_steps), key=step_works.__getitem__, reverse=True
                )
                for pos_h in range(num_steps - 1):
                    if trials >= max_trials:
                        break
                    s_heavy = sorted_steps[pos_h]
                    base_h = s_heavy * world_size
                    lo_h = min(
                        range(base_h, base_h + world_size),
                        key=lambda g: stats[g].work,
                    )
                    lo_h_idx = sorted(
                        range(len(groups[lo_h])),
                        key=lambda a: single_work[groups[lo_h][a]],
                    )
                    for pos_l in range(num_steps - 1, pos_h, -1):
                        if trials >= max_trials:
                            break
                        s_light = sorted_steps[pos_l]
                        base_l = s_light * world_size
                        hi_l = max(
                            range(base_l, base_l + world_size),
                            key=lambda g: stats[g].work,
                        )
                        hi_l_idx = sorted(
                            range(len(groups[hi_l])),
                            key=lambda b: single_work[groups[hi_l][b]],
                            reverse=True,
                        )
                        found = False
                        for a in lo_h_idx:
                            for b in hi_l_idx:
                                if (
                                    single_work[groups[hi_l][b]]
                                    <= single_work[groups[lo_h][a]]
                                ):
                                    continue
                                if try_swap(lo_h, hi_l, a, b):
                                    improved = found = True
                                    break
                            if found or trials >= max_trials:
                                break
            if not improved:
                break

        # Phase 2: Residual neighbor sweep for exact bucket-padding & tie-break
        # improvements using any remaining trial budget.
        if trials < max_trials and num_groups > 1:
            moves = (
                (i, i + gap, (a + i) % len(groups[i]), (b + i) % len(groups[i + gap]))
                for gap in range(1, num_groups)
                for i in range(num_groups - gap)
                for a, b in product(range(len(groups[i])), range(len(groups[i + gap])))
            )
            for i, j, a, b in islice(moves, max_trials - trials):
                if a < len(groups[i]) and b < len(groups[j]):
                    try_swap(i, j, a, b)

        if metrics is not None:
            candidates = sum(doc.candidates for doc in docs.values())
            aligned = sum(
                doc.length + (-doc.length) % self.block for doc in docs.values()
            )
            metrics.update(
                actual_lookahead_steps=num_steps,
                reordered=int(current != baseline),
                fallback=int(current == baseline and proposed != baseline),
                swaps=swaps,
                anchor_overflow_before=candidates - baseline.full,
                anchor_overflow=candidates - current.full,
                anchor_coverage=current.full / candidates if candidates else 1.0,
                valid_anchors_before=baseline.kept,
                valid_anchors=current.kept,
                padding_ratio_before=1 - aligned / baseline.slots,
                padding_ratio=1 - aligned / current.slots,
                cost_before=baseline.work,
                cost_after=current.work,
                shape_count=current.shapes,
                plan_time_ms=(perf_counter() - started) * 1000,
            )
        by_key = {entry.key: entry for entry in entries}
        return [[by_key[k] for k in group] for group in groups]

    def plan(self, entries, world_size, batch_size, *, metrics=None):
        """Balance synchronous updates without buying speed by dropping anchors."""
        grouped = self._plan_groups(entries, world_size, batch_size, metrics=metrics)
        return [entry for group in grouped for entry in group]

    def plan_steps(self, entries, world_size, batch_size, *, metrics=None):
        """Return per-step rank assignments ``list[list[list[ReadyEntry]]]``."""
        grouped = self._plan_groups(entries, world_size, batch_size, metrics=metrics)
        return [grouped[i : i + world_size] for i in range(0, len(grouped), world_size)]

    def _select_reservoir_batch(self, pool, world_size, batch_size, *, metrics=None):
        """Pick one homogeneous global batch from a live reservoir without starvation."""
        started = perf_counter()
        global_batch = world_size * batch_size
        docs = {entry.key: self.describe(entry) for entry in pool}
        single_work = {
            entry.key: self._packed_stats([docs[entry.key]]).work for entry in pool
        }
        max_age = 2 * self.lookahead
        # Scan contiguous windows in work-sorted order to find the tightest
        # length/work cluster that minimizes straggler variance and padding.
        by_work = sorted(pool, key=lambda e: (single_work[e.key], docs[e.key].length))
        best_score = None
        best_slice = by_work[:global_batch]
        for start in range(len(by_work) - global_batch + 1):
            cand = by_work[start : start + global_batch]
            spread = single_work[cand[-1].key] - single_work[cand[0].key]
            # Mild age bonus breaks ties in favor of older ready samples.
            age_sum = sum(self._reservoir_ages.get(e.key, 0) for e in cand)
            score = (spread, -age_sum, start)
            if best_score is None or score < best_score:
                best_score = score
                best_slice = cand
        chosen = best_slice

        # Compare selected batch against FIFO's first global_batch entries.
        fifo_batch = pool[:global_batch]

        def fifo_rank_stats(entries):
            return [
                self._packed_stats([docs[e.key] for e in entries[i : i + batch_size]])
                for i in range(0, len(entries), batch_size)
            ]

        fifo_stats = fifo_rank_stats(pool)
        fifo_summary = self._summarize(fifo_stats[:world_size], world_size)

        step_metrics: dict[str, float | int] = {}
        planned_groups = self._plan_groups(
            chosen, world_size, batch_size, metrics=step_metrics
        )
        chosen_stats = [
            self._packed_stats([docs[e.key] for e in g]) for g in planned_groups
        ]
        chosen_summary = self._summarize(chosen_stats, world_size)

        # Removing the chosen batch also changes rank boundaries in the suffix.
        selected = {entry.key for entry in chosen}
        remaining = [e for e in pool if e.key not in selected]
        before = self._summarize(fifo_stats, world_size)
        after = self._summarize(chosen_stats + fifo_rank_stats(remaining), world_size)
        # Reserve enough dispatches to drain every admitted sample in FIFO
        # order. A single age threshold cannot handle simultaneous deadlines.
        misses_deadline = any(
            self._reservoir_ages.get(e.key, 0) + 1 + i // global_batch > max_age
            for i, e in enumerate(remaining)
        )
        fallback = (
            misses_deadline
            or after.max_slots > before.max_slots
            or after.full < before.full
            or (chosen_summary.full == 0 and fifo_summary.full > 0)
        )
        if fallback or after.full < sum(doc.candidates for doc in docs.values()):
            # Exchanging with the next batch leaves all later deadlines and
            # rank boundaries intact. Score both batches, including the
            # compacted FIFO remainder that reorder() will actually dispatch.
            pair = pool[: 2 * global_batch]
            pair_peak = max(s.slots for s in fifo_stats[: 2 * world_size])
            best = before if fallback else after
            replacement = None
            # Rotate the partner index so the budget covers multiple ranks.
            eligible = [
                i
                for i, e in enumerate(fifo_batch)
                if self._reservoir_ages.get(e.key, 0) < max_age
            ]
            for gap, i in islice(product(range(global_batch), eligible), 32):
                j = global_batch + (i + gap) % global_batch
                first = fifo_batch.copy()
                first[i] = pair[j]
                second = [pair[i], *pair[global_batch:j], *pair[j + 1 :]]
                stats = fifo_rank_stats(first + second)
                if fifo_summary.full and not any(s.full for s in stats[:world_size]):
                    continue
                if max(s.slots for s in stats) > pair_peak:
                    continue
                score = self._summarize(
                    stats + fifo_stats[2 * world_size :], world_size
                )
                if score.kept < best.kept:
                    continue
                if (-score.full, score.work, score.slots) < (
                    -best.full,
                    best.work,
                    best.slots,
                ):
                    best = score
                    replacement = first
            if replacement is not None or fallback:
                chosen = replacement if replacement is not None else fifo_batch
                planned_groups = self._plan_groups(
                    chosen, world_size, batch_size, metrics=step_metrics
                )
                chosen_stats = [
                    self._packed_stats([docs[e.key] for e in g]) for g in planned_groups
                ]
                chosen_summary = self._summarize(chosen_stats, world_size)
                if replacement is not None:
                    fallback = False
                    step_metrics["swaps"] += 1

        chosen_keys = {e.key for group in planned_groups for e in group}
        for key in chosen_keys:
            self._reservoir_ages.pop(key, None)
        for entry in pool:
            if entry.key not in chosen_keys:
                self._reservoir_ages[entry.key] = (
                    self._reservoir_ages.get(entry.key, 0) + 1
                )

        if metrics is not None:
            candidates = sum(docs[k].candidates for k in chosen_keys)
            aligned = sum(
                docs[k].length + (-docs[k].length) % self.block for k in chosen_keys
            )
            metrics.update(step_metrics)
            metrics.update(
                actual_lookahead_steps=len(pool) // global_batch,
                reordered=int(
                    [e.key for group in planned_groups for e in group]
                    != [e.key for e in fifo_batch]
                ),
                fallback=int(fallback or step_metrics["fallback"]),
                anchor_overflow_before=sum(docs[e.key].candidates for e in fifo_batch)
                - fifo_summary.full,
                anchor_overflow=candidates - chosen_summary.full,
                anchor_coverage=chosen_summary.full / candidates if candidates else 1.0,
                valid_anchors_before=fifo_summary.kept,
                valid_anchors=chosen_summary.kept,
                padding_ratio_before=1
                - sum(
                    docs[e.key].length + (-docs[e.key].length) % self.block
                    for e in fifo_batch
                )
                / fifo_summary.slots,
                padding_ratio=1 - aligned / chosen_summary.slots,
                cost_before=fifo_summary.work,
                cost_after=chosen_summary.work,
                shape_count=chosen_summary.shapes,
                reservoir_max_age=max(self._reservoir_ages.values(), default=0),
                plan_time_ms=(perf_counter() - started) * 1000,
            )
        return planned_groups

    def reorder(self, queue, world_size, remaining, *, planned_assignments=None):
        available_steps = len(queue.ready) // queue.batch_size
        if self.sliding_lookahead and available_steps > 1:
            # Inspect all currently ready batches up to a bounded pool so newly
            # arrived samples continuously mix without tumbling-window stalls.
            pool_steps = min(available_steps, 2 * self.lookahead)
            if remaining is not None:
                pool_steps = min(pool_steps, remaining - len(queue.pending))
            if pool_steps > 1:
                pool_size = pool_steps * queue.batch_size
                pool = list(islice(queue.ready, pool_size))
                metrics: dict[str, float | int] = {}
                rank_groups = self._select_reservoir_batch(
                    pool,
                    world_size,
                    queue.batch_size // world_size,
                    metrics=metrics,
                )
                ordered = [entry for group in rank_groups for entry in group]
                selected_keys = {entry.key for entry in ordered}
                rest = [entry for entry in pool if entry.key not in selected_keys]
                for _ in pool:
                    queue.ready.popleft()
                queue.ready.extendleft(reversed([*ordered, *rest]))
                queue.planned_samples = len(ordered)
                queue.reservoir_samples = pool_size
                if planned_assignments is not None:
                    planned_assignments.append(rank_groups)
                return metrics

        steps = min(self.lookahead, available_steps)
        if remaining is not None:
            steps = min(steps, remaining - len(queue.pending))
        size = steps * queue.batch_size
        window = list(islice(queue.ready, size))
        metrics = {}
        step_groups = self.plan_steps(
            window, world_size, queue.batch_size // world_size, metrics=metrics
        )
        ordered = [entry for step in step_groups for group in step for entry in group]
        for _ in window:
            queue.ready.popleft()
        queue.ready.extendleft(reversed(ordered))
        if self.sliding_lookahead:
            for entry in ordered:
                self._reservoir_ages.pop(entry.key, None)
            metrics["reservoir_max_age"] = max(self._reservoir_ages.values(), default=0)
        queue.planned_samples = size
        if planned_assignments is not None:
            planned_assignments.extend(step_groups)
        return metrics
