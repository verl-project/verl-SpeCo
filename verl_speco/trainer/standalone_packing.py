# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Metadata-only DSpark scheduling and shared CPU packing geometry."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice, product
from time import perf_counter
from typing import NamedTuple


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
    order = list(range(len(sizes)))
    if sum(sizes) > cap:
        order.sort(key=sizes.__getitem__, reverse=True)

    def place(width):
        used = []
        offsets = [None] * len(sizes)
        for i in order:
            row = next(
                (r for r, n in enumerate(used) if n + sizes[i] <= width), len(used)
            )
            if row == len(used):
                used.append(0)
            offsets[i] = (row, used[row])
            used[row] += sizes[i]
        return offsets, (len(used), width)

    best = place(cap)
    for width in buckets:
        if largest <= width < cap and width * best[1][0] >= sum(sizes):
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

    def improves(self, other):
        return (
            self.work <= other.work
            and self.slots <= other.slots
            and self.full >= other.full
            and self.kept >= other.kept
            and self != other
        )


@dataclass(frozen=True)
class DraftPlanner:
    block: int
    anchors: int
    window: int
    buckets: tuple[int, ...]
    limit: int
    lookahead: int

    @classmethod
    def from_config(cls, drafter, *, references):
        training = drafter.training
        packing = training.get("packing") or {}
        enabled = packing.get("cost_aware", False)
        steps = packing.get("lookahead_steps", 1)
        buckets = tuple(packing.get("static_buckets", ()))
        if type(steps) is not int or steps < 1 or (steps > 1 and not enabled):
            raise ValueError(
                "lookahead_steps must be positive and requires cost_aware above 1"
            )
        if not enabled and not buckets:
            return None
        if (
            not references
            or not packing.get("enable")
            or str(drafter.speculative_algorithm).upper() != "DSPARK"
        ):
            raise ValueError(
                "Scheduled/static packing requires DSPARK, ray_reference and packing.enable"
            )
        block = int(training.get("dspark_block_size"))
        limit = int(packing.get("max_packed_len", 0) or 0)
        validate_buckets(buckets, block, limit)
        if not enabled:
            return None
        return cls(
            block,
            int(training.get("dspark_num_anchors")),
            int(training.get("dspark_max_window") or 0),
            buckets,
            limit,
            steps,
        )

    def describe(self, entry):
        request = entry.tag["request"]
        mask = request["loss_mask"]
        active = [mask[i] > 0 for i in request["feature_positions"]]
        if self.window and len(active) > self.window:
            first = next((i for i, value in enumerate(active) if value), len(active))
            start = min(max(first - self.window // 2, 0), len(active) - self.window)
            active = active[start : start + self.window]
        # DSpark predicts shifted labels. Only count complete document-local blocks.
        # _build_label_tensors masks all labels after the first inactive token.
        count = history = labels = run = 0
        for i in reversed(range(len(active))):
            if active[i] and run and i + self.block < len(active):
                count += 1
                history += i + 1
                labels += min(run, self.block)
            run = run + 1 if active[i] else 0
        # _document_boundary_validity clamps the tail to the last physical
        # position. These short blocks are legal only if this doc ends the row.
        partial = sum(
            active[i] and active[i + 1]
            for i in range(max(0, len(active) - self.block), len(active) - 1)
        )
        return Document(len(active), count, history, labels, partial)

    def _packed_stats(self, docs):
        """Token-equivalent proxy, not a calibrated device latency prediction."""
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
        # Physical context and fixed query slots, plus expected active loss
        # rows and visible attention pairs normalized by packed width.
        work = rows * (width + self.block * self.anchors)
        for count, history, targets in zip(counts, histories, labels):
            if count:
                fraction = min(count, self.anchors) / count
                work += fraction * (targets + self.block * history / width)
        full = sum(min(n, self.anchors) for n in counts)
        kept = sum(min(n + tail, self.anchors) for n, tail in zip(counts, partial))
        return PackedStats(work, full, kept, (rows, width))

    def cost(self, docs):
        return self._packed_stats(docs).work

    def plan(self, entries, world_size, batch_size, *, metrics=None):
        """Balance synchronous updates without buying speed by dropping anchors."""
        started = perf_counter()
        docs = {entry.key: self.describe(entry) for entry in entries}
        keys = [entry.key for entry in entries]
        cache = {}

        def packed(group):
            key = tuple(group)
            if key not in cache:
                cache[key] = self._packed_stats([docs[k] for k in key])
            return cache[key]

        def summarize(stats):
            # Each synchronous step waits for its slowest rank.
            work = sum(
                max(s.work for s in stats[i : i + world_size])
                for i in range(0, len(stats), world_size)
            )
            return WindowStats(
                work,
                sum(s.slots for s in stats),
                sum(s.full for s in stats),
                sum(s.kept for s in stats),
            )

        groups = [keys[i : i + batch_size] for i in range(0, len(keys), batch_size)]
        stats = [packed(g) for g in groups]
        baseline = current = summarize(stats)
        ordered = sorted(keys, key=lambda k: packed([k]).work, reverse=True)
        greedy = [[] for _ in groups]
        # Keep comparable work in the same update. Prefer placements that
        # retain anchors, then balance rank cost and avoid bucket boundaries.
        for i, key in enumerate(ordered):
            start = i // (world_size * batch_size) * world_size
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
        proposed = summarize(proposed_stats)
        if proposed.improves(current):
            groups, stats, current = greedy, proposed_stats, proposed

        # Search nearby groups first. Bound work for large windows and only
        # rebuild the two packed layouts affected by a proposed exchange.
        swaps = 0
        # Visit every adjacent pair before trying its next pair of slots.
        # Rotate the first slot so a long window explores more than slot zero.
        moves = (
            (i, i + gap, (a + i) % batch_size, (b + i) % batch_size)
            for gap in range(1, len(groups))
            for a, b in product(range(batch_size), repeat=2)
            for i in range(len(groups) - gap)
        )
        for i, j, a, b in islice(moves, 256):
            left, right = groups[i].copy(), groups[j].copy()
            left[a], right[b] = right[b], left[a]
            new_left, new_right = packed(left), packed(right)
            old_left, old_right = stats[i], stats[j]
            if (
                new_left.full + new_right.full < old_left.full + old_right.full
                or new_left.kept + new_right.kept < old_left.kept + old_right.kept
                or new_left.slots + new_right.slots > old_left.slots + old_right.slots
            ):
                continue
            trial = stats.copy()
            trial[i], trial[j] = new_left, new_right
            score = summarize(trial)
            if score.improves(current):
                groups[i], groups[j] = left, right
                stats, current = trial, score
                swaps += 1

        if metrics is not None:
            candidates = sum(doc.candidates for doc in docs.values())
            aligned = sum(
                doc.length + (-doc.length) % self.block for doc in docs.values()
            )
            metrics.update(
                actual_lookahead_steps=len(groups) // world_size,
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
                shape_count=len({s.shape for s in stats}),
                plan_time_ms=(perf_counter() - started) * 1000,
            )
        by_key = {entry.key: entry for entry in entries}
        return [by_key[k] for group in groups for k in group]

    def reorder(self, queue, world_size, remaining):
        steps = min(self.lookahead, len(queue.ready) // queue.batch_size)
        if remaining is not None:
            steps = min(steps, remaining - len(queue.pending))
        size = steps * queue.batch_size
        window = list(islice(queue.ready, size))
        metrics = {}
        ordered = self.plan(
            window, world_size, queue.batch_size // world_size, metrics=metrics
        )
        for _ in window:
            queue.ready.popleft()
        queue.ready.extendleft(reversed(ordered))
        queue.planned_samples = size
        return metrics
