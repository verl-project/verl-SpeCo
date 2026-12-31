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
"""Additive per-term loss contract for distributed drafter training.

Backends that optimize several additive objectives (for example DSpark CE,
L1, LK and confidence losses) expose each objective as a numerator and a
*different* denominator.  The trainer reduces the denominators across the
SP/DP mesh once, so every term keeps its own ``sum(numerator) / sum(denominator)``
global normalization instead of being weighted by another term's token count.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import torch

LOSS_TERM_EPSILON = 1e-6


@dataclass(frozen=True)
class LossTerm:
    """One additive loss contribution with a detached normalization mass."""

    name: str
    numerator: torch.Tensor
    denominator: torch.Tensor
    weight: float
    denominator_floor: float = LOSS_TERM_EPSILON


def normalize_loss_terms(
    loss_terms: Optional[Mapping[str, Any]],
) -> tuple[LossTerm, ...]:
    """Validate and normalize a backend loss-term mapping.

    The accepted shape is ``{name: {"numerator": tensor, "denominator":
    tensor, "weight": float}}``.  Numeric tensors must be scalar, share a
    device and expose a detached denominator.
    """

    if loss_terms is None:
        return ()
    if not isinstance(loss_terms, Mapping):
        raise TypeError("loss_terms must be a mapping of named loss terms")

    terms: list[LossTerm] = []
    for name, spec in loss_terms.items():
        if not isinstance(name, str) or not name:
            raise ValueError("loss_terms names must be non-empty strings")
        if isinstance(spec, LossTerm):
            if spec.name != name:
                raise ValueError(
                    f"loss term name mismatch: mapping key {name!r} != {spec.name!r}"
                )
            numerator = spec.numerator
            denominator = spec.denominator
            weight = spec.weight
            denominator_floor = spec.denominator_floor
        elif isinstance(spec, Mapping):
            missing = [
                key for key in ("numerator", "denominator", "weight") if key not in spec
            ]
            if missing:
                raise ValueError(
                    f"loss term {name!r} is missing required keys: {missing}"
                )
            numerator = spec["numerator"]
            denominator = spec["denominator"]
            weight = spec["weight"]
            denominator_floor = spec.get("denominator_floor", LOSS_TERM_EPSILON)
        else:
            raise TypeError(f"loss term {name!r} must be a mapping or LossTerm")

        for field_name, value in (
            ("numerator", numerator),
            ("denominator", denominator),
        ):
            if not torch.is_tensor(value):
                raise TypeError(
                    f"loss term {name!r} {field_name} must be a torch.Tensor"
                )
            if value.numel() != 1:
                raise ValueError(
                    f"loss term {name!r} {field_name} must be a scalar tensor, "
                    f"got shape {tuple(value.shape)}"
                )
        if not numerator.is_floating_point():
            raise ValueError(f"loss term {name!r} numerator must have a floating dtype")
        if not denominator.is_floating_point():
            raise ValueError(
                f"loss term {name!r} denominator must have a floating dtype"
            )
        if denominator.requires_grad:
            raise ValueError(
                f"loss term {name!r} denominator must be detached from autograd"
            )
        if numerator.device != denominator.device:
            raise ValueError(
                f"loss term {name!r} numerator and denominator must share a device"
            )
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError(f"loss term {name!r} weight must be a real number")
        weight = float(weight)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                f"loss term {name!r} weight must be finite and non-negative"
            )
        if isinstance(denominator_floor, bool) or not isinstance(
            denominator_floor, (int, float)
        ):
            raise TypeError(
                f"loss term {name!r} denominator_floor must be a real number"
            )
        denominator_floor = float(denominator_floor)
        if not math.isfinite(denominator_floor) or denominator_floor < 0:
            raise ValueError(
                f"loss term {name!r} denominator_floor must be finite and non-negative"
            )

        terms.append(
            LossTerm(
                name=name,
                numerator=numerator.reshape(()),
                denominator=denominator.detach().reshape(()),
                weight=weight,
                denominator_floor=denominator_floor,
            )
        )
    return tuple(terms)


def loss_term_statistics(terms: tuple[LossTerm, ...]) -> torch.Tensor:
    """Stack detached ``(numerator, denominator)`` pairs into one vector."""

    if not terms:
        raise ValueError("loss_term_statistics requires at least one loss term")
    device = terms[0].numerator.device
    if terms[0].denominator.device != device:
        raise ValueError("all loss terms must share a device")
    # Never reduce scalar statistics below float32: bf16/fp16 token masses
    # lose integer precision before the gradient coefficient is formed.
    dtype = torch.float32
    for term in terms:
        if term.numerator.device != device or term.denominator.device != device:
            raise ValueError("all loss terms must share a device")
        dtype = torch.promote_types(dtype, term.numerator.dtype)
        dtype = torch.promote_types(dtype, term.denominator.dtype)
    values = []
    for term in terms:
        values.append(
            term.numerator.detach().to(device=device, dtype=dtype).reshape(())
        )
        values.append(
            term.denominator.detach().to(device=device, dtype=dtype).reshape(())
        )
    return torch.stack(values)


def split_global_loss_term_statistics(
    terms: tuple[LossTerm, ...], reduced_statistics: torch.Tensor
) -> dict[str, dict[str, torch.Tensor]]:
    """Map a reduced ``(num, den) * N`` vector back to per-term statistics."""

    if reduced_statistics.numel() != 2 * len(terms):
        raise ValueError(
            f"expected {2 * len(terms)} reduced loss-term values, "
            f"got {reduced_statistics.numel()}"
        )
    flattened = reduced_statistics.reshape(-1)
    result: dict[str, dict[str, torch.Tensor]] = {}
    for index, term in enumerate(terms):
        denominator = flattened[2 * index + 1]
        if term.denominator_floor > 0:
            denominator = denominator.clamp_min(term.denominator_floor)
        result[term.name] = {
            "numerator": flattened[2 * index],
            "denominator": denominator,
        }
    return result


def global_loss_term_objective(
    terms: tuple[LossTerm, ...],
    global_statistics: Mapping[str, Mapping[str, torch.Tensor]],
) -> torch.Tensor:
    """Return the detached weighted sum of global per-term ratios."""

    total: Optional[torch.Tensor] = None
    for term in terms:
        if term.weight == 0:
            continue
        stats = global_statistics[term.name]
        contribution = stats["numerator"] * (term.weight / stats["denominator"])
        total = contribution if total is None else total + contribution
    if total is None:
        return terms[0].numerator.new_zeros(())
    return total


def local_loss_term_backward(
    terms: tuple[LossTerm, ...],
    global_statistics: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    reduce_world_size: int,
    scale: float = 1.0,
    zero: bool = False,
) -> torch.Tensor:
    """Build the rank-local differentiable contribution to the global objective.

    FSDP/DDP averages gradients across ``reduce_world_size`` ranks.  Multiplying
    the local numerator by ``weight * reduce_world_size / global_denominator``
    recovers the gradient of ``weight * sum(num) / sum(den)`` after that mean.
    """

    if isinstance(reduce_world_size, bool) or not isinstance(reduce_world_size, int):
        raise TypeError("reduce_world_size must be an integer")
    if reduce_world_size < 1:
        raise ValueError("reduce_world_size must be positive")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("loss-term scale must be a real number")
    scale = float(scale)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("loss-term scale must be finite and non-negative")

    total: Optional[torch.Tensor] = None
    for term in terms:
        if term.weight == 0:
            continue
        denominator = global_statistics[term.name]["denominator"]
        coefficient = float(term.weight) * float(reduce_world_size) / denominator
        contribution = term.numerator * coefficient
        total = contribution if total is None else total + contribution
    if total is None:
        total = terms[0].numerator * 0.0
    if zero or scale == 0.0:
        return total * 0.0
    if scale != 1.0:
        total = total * scale
    return total


__all__ = [
    "LOSS_TERM_EPSILON",
    "LossTerm",
    "global_loss_term_objective",
    "local_loss_term_backward",
    "loss_term_statistics",
    "normalize_loss_terms",
    "split_global_loss_term_statistics",
]
