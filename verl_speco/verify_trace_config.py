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
"""Configuration contract for drafter objectives that consume L1 verify traces.

``training.verify_trace`` is the single entry point shared by Draft-OPD
(``mode=opd``) and rollout anchor replay (``mode=rar``). The deprecated
``training.drafter_opd`` block is accepted as an alias. Keep this module free of
torch and backend imports so rollout, trainer and backend code can share it.
"""

import math
import warnings
from dataclasses import dataclass

MODES = ("off", "rar", "opd")
ANCHOR_PLANNERS = ("random", "trace", "mixed")
MISSING_TRACE_POLICIES = ("error", "uniform", "skip_sample")
OPD_LOSSES = ("ce", "e2e_tv")

# Values that differ between objectives resolve from ``mode`` when left null.
_MODE_DEFAULTS = {
    "off": {"anchor_planner": "mixed", "random_anchor_ratio": 0.25},
    "opd": {"anchor_planner": "mixed", "random_anchor_ratio": 0.25},
    "rar": {"anchor_planner": "trace", "random_anchor_ratio": 0.0},
}
_DEFAULTS = {
    ("mode",): "off",
    ("capture",): False,
    ("anchor_planner",): None,
    ("random_anchor_ratio",): None,
    ("missing_trace_policy",): None,
    ("max_policy_staleness",): 0,
    ("max_drafter_staleness",): 0,
    ("opd", "loss"): "e2e_tv",
    ("opd", "first_reject_weight"): 2.0,
    ("opd", "chunk_size"): 1024,
}
# Deprecated ``drafter_opd`` key -> ``verify_trace`` path. ``enable`` maps to mode.
_LEGACY_PATHS = {
    "capture_verify_trace": ("capture",),
    "anchor_planner": ("anchor_planner",),
    "random_anchor_ratio": ("random_anchor_ratio",),
    "max_policy_staleness": ("max_policy_staleness",),
    "max_drafter_staleness": ("max_drafter_staleness",),
    "loss": ("opd", "loss"),
    "first_reject_weight": ("opd", "first_reject_weight"),
    "chunk_size": ("opd", "chunk_size"),
}
# Former ``drafter_opd`` defaults carry no intent and never override new keys.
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
_legacy_warned = False


def _get(config, key, default=None):
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _plain(value):
    if hasattr(value, "items"):
        return {key: _plain(item) for key, item in value.items()}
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
    # YAML 1.1 and some CLI parsers read a bare ``off`` as boolean false.
    return "off" if mode is False or mode is None else str(mode).strip().lower()


def _merge_legacy(options, legacy):
    global _legacy_warned
    if not hasattr(legacy, "items"):
        return options
    legacy = {key: value for key, value in legacy.items() if value is not None}
    if not legacy:
        return options
    if not _legacy_warned:
        _legacy_warned = True
        warnings.warn(
            "drafter.training.drafter_opd is deprecated; use "
            "drafter.training.verify_trace (drafter_opd.enable=true -> "
            "verify_trace.mode=opd, capture_verify_trace -> capture, "
            "loss/first_reject_weight/chunk_size -> verify_trace.opd.*)",
            FutureWarning,
            stacklevel=3,
        )
    mapped = {}
    if "enable" in legacy:
        mapped["enable"] = (("mode",), "opd" if legacy["enable"] else "off")
    for key, path in _LEGACY_PATHS.items():
        if key in legacy:
            mapped[key] = (path, legacy[key])
    for key, (path, value) in mapped.items():
        if legacy[key] == _LEGACY_DEFAULTS[key]:
            continue
        current = _lookup(options, path)
        if key == "enable":
            current = _normalize_mode(current)
        if current is None or current == _DEFAULTS[path]:
            _assign(options, path, value)
        elif current != value:
            raise ValueError(
                f"Conflicting drafter_opd.{key}={legacy[key]!r} and "
                f"verify_trace.{'.'.join(path)}={current!r}; set only verify_trace"
            )
    return options


@dataclass(frozen=True)
class VerifyTraceConfig:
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

    @property
    def enabled(self):
        return self.mode != "off"

    @property
    def label(self):
        """Human-readable objective name for error messages."""
        return {"opd": "Draft-OPD", "rar": "Rollout anchor replay"}.get(
            self.mode, "verify_trace"
        )

    @property
    def needs_trace(self):
        """Training batches must carry verification traces."""
        return self.mode == "opd" or (
            self.mode == "rar" and self.anchor_planner != "random"
        )

    @property
    def trace_optional(self):
        """Rows without a trace fall back instead of failing the batch."""
        return self.mode == "rar" and self.missing_trace_policy != "error"

    @property
    def overrides_loss_mask(self):
        """Only Draft-OPD replaces the response loss mask with all response rows."""
        return self.mode == "opd"

    @classmethod
    def from_training(cls, training):
        options = _plain(_get(training, "verify_trace")) or {}
        if not isinstance(options, dict):
            raise ValueError("drafter.training.verify_trace must be a mapping")
        unknown = options.keys() - {path[0] for path in _DEFAULTS}
        unknown |= {
            f"opd.{key}"
            for key in (options.get("opd") or {}).keys()
            - {path[1] for path in _DEFAULTS if len(path) == 2}
        }
        if unknown:
            raise ValueError(f"unknown verify_trace options: {sorted(unknown)}")
        options = _merge_legacy(options, _get(training, "drafter_opd"))
        mode = _normalize_mode(options.get("mode"))
        if mode not in MODES:
            raise ValueError(f"verify_trace.mode must be one of {MODES}, got {mode!r}")
        resolved = {}
        for path, default in _DEFAULTS.items():
            value = _lookup(options, path)
            if value is None:
                value = _MODE_DEFAULTS[mode].get(path[-1], default)
            resolved[path[-1] if path[0] != "opd" else f"opd_{path[1]}"] = value
        resolved["mode"] = mode
        resolved["first_reject_weight"] = resolved.pop("opd_first_reject_weight")
        resolved["chunk_size"] = resolved.pop("opd_chunk_size")
        if resolved["missing_trace_policy"] is None:
            resolved["missing_trace_policy"] = "error"
        result = cls(**resolved)
        if result.enabled:
            result.validate()
        return result

    def validate(self):
        def require(condition, setting):
            if not condition:
                raise ValueError(f"verify_trace.mode={self.mode} requires {setting}")

        def number(value):
            return (
                type(value) in {int, float}
                and not isinstance(value, bool)
                and math.isfinite(value)
            )

        require(type(self.capture) is bool, "capture to be a boolean")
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
            value = getattr(self, key)
            require(
                type(value) is int and value >= 0, f"{key} to be a nonnegative integer"
            )
        if self.mode == "opd":
            require(self.opd_loss in OPD_LOSSES, "opd.loss=ce or e2e_tv")
            require(
                number(self.first_reject_weight) and self.first_reject_weight > 0,
                "opd.first_reject_weight to be finite and positive",
            )
            require(
                type(self.chunk_size) is int and self.chunk_size > 0,
                "opd.chunk_size to be a positive integer",
            )
            # Draft-OPD fails closed on rows without a trace.
            require(self.missing_trace_policy == "error", "missing_trace_policy=error")


def verify_trace_training_config(config):
    """Return ``actor_rollout_ref.rollout.drafter.training`` from a full config."""
    for key in ("actor_rollout_ref", "rollout", "drafter", "training"):
        config = _get(config, key, {})
    return config or {}


def resolve_verify_trace_config(training):
    """Resolve ``drafter.training`` (aliases, mode defaults and value checks)."""
    return VerifyTraceConfig.from_training(training or {})


def validate_verify_trace_config(config):
    """Startup contract shared by legacy and V1 trainers.

    ``config`` is the full trainer config. V1-only scheduling constraints live in
    ``SpecoV1Mixin._speco_validate_v1_drafter_opd_config``.
    """
    rollout = _get(_get(config, "actor_rollout_ref"), "rollout") or {}
    drafter = _get(rollout, "drafter") or {}
    training = _get(drafter, "training") or {}
    vtc = resolve_verify_trace_config(training)
    if not vtc.enabled:
        return vtc
    label = vtc.label
    if vtc.mode == "rar":
        raise ValueError(
            "verify_trace.mode=rar is reserved for rollout anchor replay and is "
            "not implemented yet"
        )
    if (_get(training, "specopd") or {}).get("enable", False):
        raise ValueError(
            "Enable only one of SpecOPD and verify_trace "
            f"(verify_trace.mode={vtc.mode})"
        )
    if not _get(drafter, "enable") or not vtc.capture:
        raise ValueError(
            f"{label} requires drafter.enable and verify_trace.capture=true"
        )
    algorithm = str(_get(drafter, "speculative_algorithm") or "").upper()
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
    return vtc
