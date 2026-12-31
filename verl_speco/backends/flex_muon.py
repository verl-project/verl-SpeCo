# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Module-selective Muon with optional shape-wise Newton-Schulz scheduling."""

import logging
import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from statistics import median

import torch
import torch.distributed as dist

from .optimizers import MuonAdamW

logger = logging.getLogger(__name__)


def _dynamic_enabled(config):
    if not isinstance(config, Mapping):
        raise ValueError("flex_muon must be a mapping")
    enabled = config.get("dynamic_ns", False)
    if type(enabled) is not bool:
        raise ValueError("flex_muon.dynamic_ns must be a boolean")
    return enabled


def _schedule_values(config, key, default):
    values = config.get(key, default)
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(f"flex_muon.{key} must be a sequence of numbers")
    return tuple(values)


class _GramTrace(torch.overrides.TorchFunctionMode):
    """Observe the first X @ X.T after each normalization in torch.optim._muon."""

    def __init__(self):
        super().__init__()
        self.pending = None
        self.samples = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func.__name__ == "div_":
            self.pending = (
                tuple(result.shape)
                if isinstance(result, torch.Tensor) and result.ndim == 2
                else None
            )
        elif self.pending and func.__name__ in ("matmul", "mm"):
            m, n = self.pending
            self.pending = None
            if result.shape == (m, m):
                # R = tr(G)^2 / (m * ||G||_F^2). Retain only a scalar per matrix.
                # A sharded Gram needs its global diagonal and norm on every rank.
                gram = (
                    result.full_tensor() if hasattr(result, "full_tensor") else result
                )
                gram = gram.float()
                ratio = (gram.diagonal().sum() / gram.norm()).square() / m
                self.samples.append(((m, n), ratio))
        return result

    def means(self, buckets):
        if not self.samples:
            return {}
        values = torch.stack([r for _, r in self.samples]).cpu().tolist()
        grouped = {shape: [] for shape in buckets}
        for (shape, _), value in zip(self.samples, values, strict=True):
            if shape not in grouped:
                return {}
            if math.isfinite(value) and value > 0:
                grouped[shape].append(value)
        return {
            shape: sum(rs) / len(rs)
            for shape, rs in grouped.items()
            if len(rs) == len(buckets[shape]) and rs
        }


class FlexMuon(MuonAdamW):
    """Keep fusion weights on AdamW and optionally include MLP weights in Muon."""

    @staticmethod
    def partition(muon_params, adamw_params, config):
        dynamic = _dynamic_enabled(config)
        include_mlp = config.get("include_mlp", False)
        if type(include_mlp) is not bool:
            raise ValueError("flex_muon.include_mlp must be a boolean")
        remaining = []
        for name, param in muon_params:
            parts = name.split(".")
            is_mlp = "mlp" in parts
            if parts[-2:] == ["fc", "weight"] or (is_mlp and not include_mlp):
                adamw_params.append((name, param))
                continue
            if dynamic:
                projections = (
                    {"gate_proj", "up_proj", "down_proj"}
                    if is_mlp
                    else {"q_proj", "k_proj", "v_proj", "o_proj"}
                )
                if len(parts) < 2 or parts[-2] not in projections:
                    raise ValueError(f"Dynamic FlexMuon unsupported projection: {name}")
            remaining.append((name, param))
        if dynamic and not remaining:
            raise ValueError("Dynamic FlexMuon requires at least one Muon projection")
        return remaining, adamw_params

    def __init__(self, muon_params, adamw_params, *, config, **kwargs):
        self.dynamic = _dynamic_enabled(config)
        self._metrics = {}
        if self.dynamic:
            self.interval = config.get("check_interval", 100)
            self.warmup = config.get("warmup_samples", 5)
            if any(type(v) is not int or v < 1 for v in (self.interval, self.warmup)):
                raise ValueError(
                    "flex_muon check_interval and warmup_samples must be positive integers"
                )
            self.thresholds = _schedule_values(config, "ratio_thresholds", (1.5, 3.0))
            self.counts = _schedule_values(config, "ns_steps", (5, 4, 3))
            if (
                not self.thresholds
                or any(
                    type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                    for x in self.thresholds
                )
                or any(a >= b for a, b in zip(self.thresholds, self.thresholds[1:]))
            ):
                raise ValueError(
                    "flex_muon.ratio_thresholds must be positive and strictly increasing"
                )
            if (
                len(self.counts) != len(self.thresholds) + 1
                or any(type(k) is not int or not 1 <= k < 100 for k in self.counts)
                or any(a <= b for a, b in zip(self.counts, self.counts[1:]))
            ):
                raise ValueError(
                    "flex_muon.ns_steps must decrease in [1, 99] and have one more entry than ratio_thresholds"
                )
            kwargs["muon_ns_steps"] = self.counts[0]
        super().__init__(muon_params, adamw_params, **kwargs)
        logger.info(
            "[FlexMuon] dynamic_ns=%s muon_params=%d adamw_params=%d",
            self.dynamic,
            len(muon_params),
            len(adamw_params),
        )
        if self.dynamic:
            logger.info(
                "[FlexMuon] check_interval=%d warmup_samples=%d ratio_thresholds=%s ns_steps=%s",
                self.interval,
                self.warmup,
                list(self.thresholds),
                list(self.counts),
            )

    def get_flex_muon_metrics(self):
        return dict(self._metrics)

    def _muon_step(self, group):
        if not self.dynamic:
            return super()._muon_step(group)

        self._metrics.clear()
        # Keep the schedule in the original group for optimizer state_dict round trips.
        step = group.get("gram_step", 0) + 1
        budgets = group.get("relative_gram_budgets", {})
        buckets = {}
        for param in group["params"]:
            if param.grad is not None:
                # Muon transposes tall matrices before orthogonalization.
                buckets.setdefault(tuple(sorted(param.shape)), []).append(param)
        # As with the Muon update itself, ranks must agree on active parameters.
        if not buckets:
            return
        sample = step % self.interval == 0
        with _GramTrace() if sample else nullcontext() as trace:
            for shape, params in buckets.items():
                count = budgets.get(str(shape), self.counts[0])
                super()._muon_step(dict(group, params=params, ns_steps=count))
        group["gram_step"] = step
        if not sample:
            return

        means = trace.means(buckets)
        history = group.setdefault("gram_reference_samples", {})
        next_counts = {}
        for shape in buckets:
            key = str(shape)
            tag = f"{shape[0]}x{shape[1]}"
            self._metrics[f"flex_muon/ns_steps/{tag}"] = budgets.get(
                key, self.counts[0]
            )
            if shape not in means:
                logger.warning(
                    "FlexMuon missing valid Gram statistics for %s, reverting to maximum NS",
                    tag,
                )
                continue
            r = means[shape]
            self._metrics[f"flex_muon/r_mean/{tag}"] = r
            samples = history.setdefault(key, [])
            if len(samples) < self.warmup:
                samples.append(r)
            if len(samples) >= self.warmup:
                ratio = r / median(samples[: self.warmup])
                next_counts[key] = self.counts[bisect_right(self.thresholds, ratio)]
        # Keep NS iteration counts identical across ranks even at threshold boundaries.
        if dist.is_initialized() and dist.get_world_size() > 1:
            schedule = [history, next_counts]
            dist.broadcast_object_list(schedule, src=0)
            group["gram_reference_samples"], next_counts = schedule
        group["relative_gram_budgets"] = next_counts
