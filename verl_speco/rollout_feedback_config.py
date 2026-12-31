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
"""Torch-free configuration entry point for rollout feedback objectives.

L1 verification traces and SpecOPD proposals share configuration, not transport
or training. Legacy drafter_opd and specopd blocks remain deprecated aliases.
"""

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

MODES = ("off", "opd", "rar", "specopd")
ANCHOR_PLANNERS = ("random", "trace", "mixed")
MISSING_TRACE_POLICIES = ("error", "uniform", "skip_sample")
OPD_LOSSES = ("ce", "e2e_tv")
_MODE_DEFAULTS = {
    mode: {
        "anchor_planner": "trace" if mode == "rar" else "mixed",
        "random_anchor_ratio": 0.0 if mode == "rar" else 0.25,
    }
    for mode in MODES
}
_DEFAULTS = {
    ("mode",): "off",
    ("capture",): False,
    ("anchor_planner",): None,
    ("random_anchor_ratio",): None,
    ("missing_trace_policy",): "error",
    ("max_policy_staleness",): 0,
    ("max_drafter_staleness",): 0,
    ("first_reject_weight",): 2.0,
    ("opd", "loss"): "e2e_tv",
    ("opd", "chunk_size"): 1024,
}
_LEGACY_PATHS = {
    "capture_verify_trace": ("capture",),
    "anchor_planner": ("anchor_planner",),
    "random_anchor_ratio": ("random_anchor_ratio",),
    "max_policy_staleness": ("max_policy_staleness",),
    "max_drafter_staleness": ("max_drafter_staleness",),
    "loss": ("opd", "loss"),
    "chunk_size": ("opd", "chunk_size"),
}
_LEGACY_DEFAULTS = {
    "enable": False,
    "capture_verify_trace": False,
    "anchor_planner": "mixed",
    "random_anchor_ratio": 0.25,
    "max_policy_staleness": 0,
    "max_drafter_staleness": 0,
    "loss": "e2e_tv",
    "first_reject_weight": 2.0,
    "chunk_size": 1024,
}
# Only non-null shipped legacy defaults carry no intent. In particular, old
# anchor_count=null IS an explicit request to inherit the backend anchor budget.
_SPECOPD_DEFAULTS = {
    "enable": False,
    "objective": "e2e_tv",
    "anchor_count": 0,
    "scoring_token_budget": 9216,
    "max_dense_mask_elements": 84934656,
    "max_wire_bytes": 1048576,
    "min_scored_positions_per_update": 1,
    "microbatch_trajectories": 1,
    "training_microbatch_trajectories": 4,
    "training_microbatch_token_budget": 16384,
    "training_input_cache_mib": 64,
}
_SPECOPD_KEYS = set(_SPECOPD_DEFAULTS) - {"enable"} | {
    "window_mode",
    "window_response_tokens",
    "random_max_offset",
    "random_anchor_count",
    "random_position_decay_gamma",
    "max_branches_per_request",
    "proposal_width",
    "max_proposal_tokens_per_request",
    "max_collect_samples_per_step",
    "actor_temperature",
    "proposal_temperature",
    "target_temperature",
    "optimizer_updates_per_collection",
}
_legacy_warned = False
_specopd_legacy_warned = False


def _get(config, key, default=None):
    if config is None:
        return default
    return (
        config.get(key, default)
        if hasattr(config, "get")
        else getattr(config, key, default)
    )


def _plain(value):
    if hasattr(value, "items"):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _mapping(value, name):
    value = {} if value is None else _plain(value)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def _lookup(options, path):
    for key in path:
        options = (options or {}).get(key)
    return options


def _assign(options, path, value):
    for key in path[:-1]:
        options = options.setdefault(key, {})
    options[path[-1]] = value


def _normalize_mode(mode):
    # YAML 1.1 may parse a bare off as boolean false.
    return "off" if mode is False or mode is None else str(mode).strip().lower()


def _legacy_default(value, default):
    # Equality alone hides invalid False/0 and float/int aliases before validation.
    compatible = type(value) is type(default) or (
        type(default) is float and type(value) is int
    )
    return compatible and value == default


def _merge_value(options, path, value, alias):
    current = _lookup(options, path)
    if path == ("mode",) and current is not None:
        current = _normalize_mode(current)
    if current is None:
        _assign(options, path, value)
    elif not (
        _legacy_default(value, current)
        or (
            path in {("first_reject_weight",), ("random_anchor_ratio",)}
            and _legacy_default(current, value)
        )
    ):
        raise ValueError(
            f"Conflicting {alias}={value!r} and rollout_feedback.{'.'.join(path)}={current!r}; "
            "set only rollout_feedback"
        )


def _warn_alias(name):
    global _legacy_warned, _specopd_legacy_warned
    warned = _legacy_warned if name == "drafter_opd" else _specopd_legacy_warned
    if not warned:
        warnings.warn(
            f"drafter.training.{name} is deprecated; use drafter.training.rollout_feedback "
            f"({name}.enable=true -> rollout_feedback.mode="
            f"{'opd' if name == 'drafter_opd' else 'specopd'})",
            FutureWarning,
            stacklevel=4,
        )
        if name == "drafter_opd":
            _legacy_warned = True
        else:
            _specopd_legacy_warned = True


@dataclass(frozen=True)
class RolloutFeedbackConfig:
    mode: str = "off"
    capture: bool = False
    anchor_planner: str = "mixed"
    random_anchor_ratio: float = 0.25
    missing_trace_policy: str = "error"
    max_policy_staleness: int = 0
    max_drafter_staleness: int = 0
    opd_loss: str = "e2e_tv"
    first_reject_weight: float = 2.0
    chunk_size: int = 1024
    specopd: Mapping[str, Any] = field(default_factory=dict)

    @property
    def enabled(self):
        return self.mode != "off"

    @property
    def uses_verify_trace(self):
        return self.mode in {"opd", "rar"}

    @property
    def label(self):
        return {
            "opd": "Draft-OPD",
            "rar": "Rollout anchor replay",
            "specopd": "SpecOPD",
        }.get(self.mode, "rollout_feedback")

    @property
    def needs_trace(self):
        return self.mode == "opd" or (
            self.mode == "rar" and self.anchor_planner != "random"
        )

    @property
    def trace_optional(self):
        return self.mode == "rar" and self.missing_trace_policy != "error"

    @property
    def overrides_loss_mask(self):
        return self.mode == "opd"

    def require_implemented(self):
        """Reject reserved objectives at execution boundaries, not during parsing."""
        if self.mode == "rar":
            raise ValueError(
                "rollout_feedback.mode=rar is reserved for rollout anchor replay and is "
                "not implemented yet"
            )

    @classmethod
    def from_training(cls, training):
        options = _mapping(
            _get(training, "rollout_feedback"), "drafter.training.rollout_feedback"
        )
        for name in ("opd", "specopd"):
            options[name] = _mapping(options.get(name), f"rollout_feedback.{name}")
        unknown = options.keys() - ({path[0] for path in _DEFAULTS} | {"specopd"})
        unknown |= {
            f"opd.{key}" for key in options["opd"].keys() - {"loss", "chunk_size"}
        }
        unknown |= {
            f"specopd.{key}" for key in options["specopd"].keys() - _SPECOPD_KEYS
        }
        if unknown:
            raise ValueError(f"unknown rollout_feedback options: {sorted(unknown)}")
        legacy = _mapping(_get(training, "drafter_opd"), "drafter_opd")
        spec = _mapping(_get(training, "specopd"), "specopd")
        unknown_legacy = legacy.keys() - _LEGACY_DEFAULTS.keys()
        if unknown_legacy:
            raise ValueError(f"unknown drafter_opd options: {sorted(unknown_legacy)}")
        for name, old in (("drafter_opd", legacy), ("specopd", spec)):
            if old.get("enable") is not None and type(old["enable"]) is not bool:
                raise ValueError(f"{name}.enable must be a boolean")
        if any(value is not None for value in legacy.values()):
            _warn_alias("drafter_opd")
        if any(
            (key == "anchor_count" and value is None)
            or (value is not None and value != _SPECOPD_DEFAULTS.get(key))
            for key, value in spec.items()
        ):
            _warn_alias("specopd")
        unknown_spec = spec.keys() - (_SPECOPD_KEYS | {"enable", "first_reject_weight"})
        if unknown_spec:
            raise ValueError(f"unknown SpecOPD options: {sorted(unknown_spec)}")
        if legacy.get("enable") and spec.get("enable"):
            raise ValueError(
                "Enable only one of SpecOPD and Draft-OPD; conflicting legacy enable flags"
            )
        for name, old, mode in (
            ("drafter_opd", legacy, "opd"),
            ("specopd", spec, "specopd"),
        ):
            if old.get("enable"):
                _merge_value(options, ("mode",), mode, f"{name}.enable")
        mode = _normalize_mode(options.get("mode"))
        if mode not in MODES:
            raise ValueError(
                f"rollout_feedback.mode must be one of {MODES}, got {mode!r}"
            )
        for key, path in _LEGACY_PATHS.items():
            value = legacy.get(key)
            if value is not None and not _legacy_default(value, _LEGACY_DEFAULTS[key]):
                _merge_value(options, path, value, f"drafter_opd.{key}")
        for key, value in spec.items():
            if key in {"enable", "first_reject_weight"}:
                continue
            if key == "anchor_count" and value is None:
                value = "auto"
            if value is not None and not _legacy_default(
                value, _SPECOPD_DEFAULTS.get(key)
            ):
                _merge_value(options, ("specopd", key), value, f"specopd.{key}")
        # Resolve weight AFTER mode. Inactive objective aliases never conflict.
        weight = options.get("first_reject_weight")
        corresponding = legacy if mode == "opd" else spec if mode == "specopd" else {}
        old_weight = corresponding.get("first_reject_weight")
        if (
            weight is not None
            and old_weight is not None
            and not _legacy_default(old_weight, _LEGACY_DEFAULTS["first_reject_weight"])
        ):
            _merge_value(
                options,
                ("first_reject_weight",),
                old_weight,
                f"{'drafter_opd' if mode == 'opd' else 'specopd'}.first_reject_weight",
            )
        if weight is None:
            weight = old_weight
            if weight is None and mode == "specopd":
                weight = legacy.get("first_reject_weight")
            if weight is not None:
                options["first_reject_weight"] = weight
        resolved = {}
        for path, default in _DEFAULTS.items():
            value = _lookup(options, path)
            if value is None:
                value = _MODE_DEFAULTS[mode].get(path[-1], default)
            name = f"opd_{path[1]}" if path == ("opd", "loss") else path[-1]
            resolved[name] = value
        resolved["mode"] = mode
        # Null new parameters mean default; only the legacy null anchor maps to auto.
        resolved["specopd"] = {
            key: value for key, value in options["specopd"].items() if value is not None
        }
        result = cls(**resolved)
        result.validate()
        return result

    def validate(self):
        def require(condition, setting):
            if not condition:
                raise ValueError(
                    f"rollout_feedback.mode={self.mode} requires {setting}"
                )

        def number(value):
            return type(value) in {int, float} and math.isfinite(value)

        require(type(self.capture) is bool, "capture to be a boolean")
        if self.mode in {"opd", "specopd"}:
            require(
                number(self.first_reject_weight) and self.first_reject_weight > 0,
                "first_reject_weight to be finite and positive",
            )
        if not self.uses_verify_trace:
            return
        require(
            self.anchor_planner in ANCHOR_PLANNERS,
            "anchor_planner=random, trace or mixed",
        )
        require(
            number(self.random_anchor_ratio) and 0 <= self.random_anchor_ratio <= 1,
            "random_anchor_ratio to be finite and in [0, 1]",
        )
        require(
            self.missing_trace_policy in MISSING_TRACE_POLICIES,
            "missing_trace_policy=error, uniform or skip_sample",
        )
        for key in ("max_policy_staleness", "max_drafter_staleness"):
            require(
                type(getattr(self, key)) is int and getattr(self, key) >= 0,
                f"{key} to be a nonnegative integer",
            )
        if self.mode == "opd":
            require(self.opd_loss in OPD_LOSSES, "opd.loss=ce or e2e_tv")
            require(
                type(self.chunk_size) is int and self.chunk_size > 0,
                "opd.chunk_size to be a positive integer",
            )
            require(self.missing_trace_policy == "error", "missing_trace_policy=error")


def rollout_feedback_training_config(config):
    """Return ``actor_rollout_ref.rollout.drafter.training`` from a full config."""
    for key in ("actor_rollout_ref", "rollout", "drafter", "training"):
        config = _get(config, key, {})
    return config or {}


def resolve_rollout_feedback_config(training):
    """Resolve ``drafter.training`` (aliases, mode defaults and value checks)."""
    return RolloutFeedbackConfig.from_training(training or {})


def validate_rollout_feedback_config(config):
    """Startup contract shared by legacy and V1 trainers.

    ``config`` is the full trainer config. V1-only scheduling constraints live in
    ``SpecoV1Mixin._speco_validate_v1_drafter_opd_config``.
    """
    rollout = _get(_get(config, "actor_rollout_ref"), "rollout") or {}
    drafter = _get(rollout, "drafter") or {}
    training = _get(drafter, "training") or {}
    feedback = resolve_rollout_feedback_config(training)
    feedback.require_implemented()
    if not feedback.uses_verify_trace:
        return feedback
    label = feedback.label
    if not _get(drafter, "enable") or not feedback.capture:
        raise ValueError(
            f"{label} requires drafter.enable and rollout_feedback.capture=true"
        )
    algorithm = str(_get(drafter, "speculative_algorithm") or "").strip().upper()
    if algorithm not in {"DFLASH", "DSPARK"}:
        raise ValueError(f"{label} supports DFLASH and DSPARK")
    is_dflash = algorithm == "DFLASH"
    block_key = "dflash_block_size" if is_dflash else "dspark_block_size"
    block_size = int(_get(training, block_key, 16 if is_dflash else 7))
    capacity = block_size - int(is_dflash)
    verify_tokens = (_get(drafter, "rollout") or {}).get("spec_verify_tokens")
    if verify_tokens != capacity:
        raise ValueError(
            f"{label} requires rollout.spec_verify_tokens to match training draft "
            f"capacity: spec_verify_tokens={verify_tokens}, {block_key}={block_size}, "
            f"expected spec_verify_tokens={capacity}. "
            "DFlash block_size includes the anchor; DSpark block_size counts draft positions."
        )
    if _get(_get(config, "trainer"), "device", "cuda") not in {"cuda", "npu"}:
        raise ValueError(f"{label} requires CUDA or Ascend NPU")
    if (_get(training, "packing") or {}).get("enable", False):
        raise ValueError(f"{label} currently requires packing.enable=false")
    return feedback
