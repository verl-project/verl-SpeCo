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


def validate_dflash2_objectives(
    *, ce, tv, lk, selector, selector_type, vat_weights, scheduled=False
):
    """VAT can reweight positions without supplying any independent loss."""
    if ce > 0 or tv > 0 or lk > 0 or any(weight > 0 for weight in vat_weights):
        return
    if selector == 0:
        raise ValueError("DFLASH2 training requires at least one active loss objective")
    # A scheduled batch needs an optimizer ACK even if every top-k misses.
    if scheduled and selector_type == "ce":
        raise ValueError(
            "Standalone TQ/reference cannot guarantee an optimizer update for selector CE alone; enable a backbone objective"
        )


def validate_dflash_loss_settings(prefix, training, *, scheduled=False):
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

    if prefix == "dflash2":
        ce = training.get("dflash2_ce_loss_alpha")
        selector = training.get("dflash2_selector_loss_weight")
        mode = str(training.get("dflash2_per_position_loss_weight")).strip().lower()
        vat_weights = ()
        if mode == "vat":
            # Match VATObjective(layout="dflash"), including explicit null KD.
            vat = training.get("vat") or {}
            kd = vat.get("kd_weight")
            vat_weights = (
                loss_number("vat.kd_weight", 1 if kd is None else kd),
                loss_number("vat.accept_head_weight", vat.get("accept_head_weight", 1)),
                loss_number("vat.self_cov_weight", vat.get("self_cov_weight", 0)),
            )
        validate_dflash2_objectives(
            ce=float(1 if ce is None else ce),
            tv=float(training.get("dflash2_tv_loss_alpha") or 0),
            lk=float(training.get("dflash2_lk_loss_alpha") or 0),
            selector=float(1 if selector is None else selector),
            selector_type=str(training.get("dflash2_selector_loss_type") or "ce")
            .strip()
            .lower(),
            vat_weights=vat_weights,
            scheduled=scheduled,
        )
