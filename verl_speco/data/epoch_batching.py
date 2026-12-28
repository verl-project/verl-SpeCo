# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Pure standalone epoch configuration and token-budget planning.

Uses the binary-search/LPT strategy described by Speculators' multipack sampler.
No scheduler, model, GPU, or transport dependencies. This is a new-mode API;
legacy step-based training does not call it.
"""

import hashlib
import json
import warnings
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class EpochBatchConfig:
    num_epochs: int
    max_packed_tokens: int
    seed: int = 0
    alignment: int = 1
    tail_policy: str = "drop"

    def __post_init__(self):
        for name in ("num_epochs", "max_packed_tokens", "alignment"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.tail_policy != "drop":
            raise ValueError("Only explicit tail_policy=drop is supported")

    @classmethod
    def from_training(cls, training, *, explicit_fields):
        """Return None for legacy mode. Call before losing override provenance.

        explicit_fields contains training-relative names supplied by the user,
        including max_steps=1000; inherited defaults are not explicit fields.
        """
        epochs = training.get("num_epochs")
        budget = training.get("max_packed_tokens")
        if epochs is None:
            if budget is not None:
                raise ValueError("max_packed_tokens requires num_epochs")
            return None
        if {"max_steps", "step", "max_samples"} & set(explicit_fields):
            raise ValueError(
                "num_epochs cannot be combined with explicit step/sample limits"
            )
        if "batch_size_per_gpu" in explicit_fields:
            raise ValueError("Epoch token batching does not use batch_size_per_gpu")
        if training.get("gradient_accumulation_steps", 1) != 1:
            raise ValueError(
                "Epoch reference training requires gradient_accumulation_steps=1"
            )
        if not training.get("packing", {}).get("enable", False):
            raise ValueError("Epoch token batching requires packing.enable=true")
        return cls(
            epochs,
            budget,
            training.get("seed", 0),
            training.get("packing_alignment", 1),
            training.get("tail_policy", "drop"),
        )


def packed_cost(length, alignment=1):
    if (
        type(length) is not int
        or length <= 0
        or type(alignment) is not int
        or alignment <= 0
    ):
        raise ValueError("Lengths and alignment must be positive integers")
    return ((length + alignment - 1) // alignment) * alignment


def epoch_context_limit(config):
    """Largest prefix that still fits after block padding."""
    limit = config.max_packed_tokens // config.alignment * config.alignment
    if limit == 0:
        raise ValueError("max_packed_tokens must fit at least one aligned block")
    return limit


@dataclass(frozen=True)
class PlannedBatch:
    epoch: int
    batch_index: int
    assignments: tuple[tuple[int, ...], ...]
    packed_tokens: tuple[int, ...]


@dataclass(frozen=True)
class EpochPlan:
    epoch: int
    batches: tuple[PlannedBatch, ...]
    dropped_indices: tuple[int, ...]
    fingerprint: str


class EpochBatchPlanner:
    version = 2

    def __init__(
        self, lengths, config, *, num_replicas, dataset_fingerprint, valid_indices=None
    ):
        if type(num_replicas) is not int or num_replicas <= 0:
            raise ValueError("num_replicas must be a positive integer")
        if not dataset_fingerprint:
            raise ValueError("A prepared dataset fingerprint is required")
        self.lengths = tuple(lengths)
        if not self.lengths:
            raise ValueError("Dataset contains no samples")
        limit = epoch_context_limit(config)
        # Validate original lengths before clipping; never conceal invalid data.
        original_costs = tuple(packed_cost(n, config.alignment) for n in self.lengths)
        truncated = sum(cost > config.max_packed_tokens for cost in original_costs)
        if truncated:
            warnings.warn(
                f"Right-truncating {truncated}/{len(self.lengths)} samples to "
                f"{limit} context tokens to fit max_packed_tokens (including block padding)",
                stacklevel=2,
            )
        self.costs = tuple(
            packed_cost(min(n, limit), config.alignment) for n in self.lengths
        )
        self.valid_indices = (
            tuple(range(len(self.lengths)))
            if valid_indices is None
            else tuple(valid_indices)
        )
        if len(self.valid_indices) < num_replicas:
            raise ValueError(
                "Dataset cannot produce a non-empty batch on every replica after supervision filtering"
            )
        self.config, self.num_replicas = config, num_replicas
        self.dataset_fingerprint = dataset_fingerprint

    def _pack(self, indices, rotation):
        bins = [[] for _ in range(self.num_replicas)]
        loads = [0] * self.num_replicas
        # Python's stable sort preserves the shuffled order for equal lengths.
        for index in sorted(indices, key=lambda i: -self.costs[i]):
            slot = min(range(self.num_replicas), key=lambda r: (loads[r], r))
            if loads[slot] + self.costs[index] > self.config.max_packed_tokens:
                return None
            bins[slot].append(index)
            loads[slot] += self.costs[index]
        assignments, tokens = [None] * self.num_replicas, [0] * self.num_replicas
        for slot in range(self.num_replicas):
            rank = (slot + rotation) % self.num_replicas
            assignments[rank], tokens[rank] = tuple(bins[slot]), loads[slot]
        return tuple(assignments), tuple(tokens)

    def plan_epoch(self, epoch):
        if type(epoch) is not int or not 0 <= epoch < self.config.num_epochs:
            raise ValueError("epoch is outside the configured range")
        order = [
            self.valid_indices[i]
            for i in (
                np.random.default_rng(self.config.seed + epoch)
                .permutation(len(self.valid_indices))
                .tolist()
            )
        ]
        cumulative = np.cumsum([self.costs[i] for i in order], dtype=np.int64)
        cursor, batches = 0, []
        while len(order) - cursor >= self.num_replicas:
            low, high = self.num_replicas, len(order) - cursor
            # Restrict the search by total capacity before attempting LPT.
            previous = int(cumulative[cursor - 1]) if cursor else 0
            end = int(
                np.searchsorted(
                    cumulative,
                    previous + self.num_replicas * self.config.max_packed_tokens,
                    side="right",
                )
            )
            high = min(high, end - cursor)
            best = self._pack(order[cursor : cursor + low], len(batches))
            while low < high:
                mid = (low + high + 1) // 2
                packed = self._pack(order[cursor : cursor + mid], len(batches))
                if packed is None:
                    high = mid - 1
                else:
                    low, best = mid, packed
            assignments, tokens = best
            batches.append(PlannedBatch(epoch, len(batches), assignments, tokens))
            cursor += low
        payload = {
            "version": self.version,
            "numpy": np.__version__,
            "dataset": self.dataset_fingerprint,
            "lengths": self.lengths,
            "config": asdict(self.config),
            "replicas": self.num_replicas,
            "epoch": epoch,
            "batches": [asdict(b) for b in batches],
            "dropped": order[cursor:],
            **(
                {"valid_indices": self.valid_indices}
                if len(self.valid_indices) != len(self.lengths)
                else {}
            ),
        }
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        return EpochPlan(epoch, tuple(batches), tuple(order[cursor:]), fingerprint)

    def total_optimizer_steps(self):
        return sum(
            len(self.plan_epoch(epoch).batches)
            for epoch in range(self.config.num_epochs)
        )
