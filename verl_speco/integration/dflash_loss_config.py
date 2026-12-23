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
"""DFlash loss settings shared by capture preflight and model construction."""

import math

_CHOICES = {
    "tv_loss_type": ("tv", "e2e_tv"),
    "selector_loss_type": ("ce", "tv"),
    "distribution_loss_impl": ("auto", "eager", "fused"),
    "per_position_loss_weight": ("fixed_exp_decay", "dpace", "vat"),
    "lk_loss_type": ("alpha", "adaptive_hybrid", "neg_log_overlap"),
    "loss_mode": ("full_vocab", "restricted_ce", "sampled_ce"),
}


def dflash_loss_keys(prefix):
    """Use the same finite list for packaged defaults and CLI overrides."""
    keys = ["lk_temperature", "lk_chunk_size"]
    for name in (
        *_CHOICES,
        "ce_loss_alpha",
        "lk_loss_alpha",
        "tv_loss_alpha",
        "tv_temperature",
        "tv_chunk_size",
        "lk_hybrid_eta",
        "dpace_alpha",
        "selector_loss_weight",
        "selector_tv_temperature",
    ):
        if name.startswith("selector_") and prefix != "dflash2":
            continue
        keys.append(f"{prefix}_{name}")
    return keys


def loss_choice(name, value):
    choice = str(value).strip().lower()
    if choice not in _CHOICES[name]:
        raise ValueError(f"{name} must be one of {_CHOICES[name]}, got {value!r}")
    return choice


def loss_number(name, value):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    if name.endswith("chunk_size"):
        if not str(value).strip().isdecimal():
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    if name.endswith("temperature") and number == 0:
        raise ValueError(f"{name} must be positive")
    if name == "dpace_alpha" and number > 1:
        raise ValueError("dpace_alpha must be in [0, 1]")
    return number


def validate_dflash_loss_settings(prefix, training):
    for key in dflash_loss_keys(prefix):
        raw = training.get(key)
        if raw is None:
            continue
        name = key.removeprefix(f"{prefix}_")
        try:
            if name in _CHOICES:
                choice = loss_choice(name, raw)
                if key == "dflash2_loss_mode" and choice != "full_vocab":
                    raise ValueError("DFlash2 requires full_vocab")
            else:
                loss_number(name, raw)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
