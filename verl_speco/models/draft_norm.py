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
"""Shared draft normalization settings for training, rollout and resume."""

import json
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Literal

from packaging.version import InvalidVersion, Version


def norm_flag(value, name: str) -> bool:
    """Missing checkpoint flags default to off. Never coerce strings or numbers."""
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean or null, got {value!r}")
    return value


def eagle3_norm_before_fc(config) -> bool:
    """Match vLLM's nested-before-flat checkpoint precedence."""

    def read(obj, key, default=None):
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    value = read(
        read(config, "eagle_config"), "norm_before_fc", read(config, "norm_before_fc")
    )
    return norm_flag(value, "norm_before_fc")


def _checkpoint_config(model_path) -> dict:
    """Read only config.json, without constructing the model or loading weights."""
    path = Path(model_path) / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot verify draft normalization in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return config


def checkpoint_norms(model_path, algorithm: str) -> dict[str, bool]:
    return _config_norms(_checkpoint_config(model_path), algorithm)


def _config_norms(config: dict, algorithm: str) -> dict[str, bool]:
    flags = {
        f"{algorithm.lower()}_norm_output": norm_flag(
            config.get("norm_output"), "norm_output"
        )
    }
    if algorithm == "EAGLE3":
        flags["eagle3_norm_before_fc"] = eagle3_norm_before_fc(config)
    return flags


def _online_eagle3_norms(config: dict) -> dict[str, bool]:
    # Keep rollout-only checks out of the persisted training/resume signature.
    flags = _config_norms(config, "EAGLE3")
    flags["fc_norm"] = norm_flag(config.get("fc_norm"), "fc_norm")
    return flags


def _projection_layout(
    config: dict, *, training: bool = False
) -> tuple[int, int | None]:
    # Llama EAGLE3 engines take an explicit count before the nested layer IDs.
    eagle = config.get("eagle_config") or {}
    count = config.get("num_aux_hidden_states")
    if count is None and training:
        # The trainer also accepts legacy top-level layer IDs.
        from .eagle.llama_eagle import resolve_eagle3_num_aux_hidden_states

        count = resolve_eagle3_num_aux_hidden_states(config)
    elif count is None:
        count = len(eagle.get("eagle_aux_hidden_state_layer_ids") or []) or 3
    width = config.get("target_hidden_size", config.get("hidden_size"))
    return count, width


def _engine_version(engine: str, requirement: str) -> Version:
    try:
        return Version(metadata.version(engine))
    except (metadata.PackageNotFoundError, InvalidVersion) as exc:
        raise ValueError(
            f"{requirement}. Cannot determine the installed version."
        ) from exc


def _require_engine_version(engine: str, minimum: str, feature: str) -> None:
    requirement = f"Online EAGLE3 {feature} requires {engine}>={minimum}"
    installed = _engine_version(engine, requirement)
    if installed < Version(minimum):
        raise ValueError(
            f"{requirement}, found {installed}. Upgrade the rollout engine or use a compatible checkpoint."
        )


def validate_online_eagle3_norm(
    drafter: Mapping, engine: Literal["vllm", "sglang"], model_path
) -> None:
    """Validate the checkpoint the engine will actually read, even without an override."""
    training = drafter.get("training") or {}
    if not drafter.get("enable_drafter_training") or training.get("mode") == "offline":
        return
    original = drafter.get("model_path")
    # Only a new draft built from the target lacks a checkpoint. Never skip
    # an existing directory with a missing or unreadable config.json.
    if (
        original == model_path
        and (not model_path or not Path(model_path).exists())
        and not training.get("eagle3_norm_output")
        and not training.get("eagle3_norm_before_fc")
    ):
        return
    if not original or not model_path:
        raise ValueError(
            "Online EAGLE3 requires both drafter.model_path and speculative_config.model"
        )

    config = _checkpoint_config(model_path)
    flags = _online_eagle3_norms(config)
    before_fc = flags["eagle3_norm_before_fc"]
    normalize_input = before_fc or flags["fc_norm"]
    source = config if original == model_path else _checkpoint_config(original)
    if original != model_path:
        for key, value in _online_eagle3_norms(source).items():
            if flags[key] != value:
                raise ValueError(
                    f"Online EAGLE3 {key} differs between drafter.model_path "
                    f"({value}) and final speculative_config.model ({flags[key]}). "
                    "Remove the model override or use a matching draft checkpoint."
                )

    count, width = _projection_layout(config)
    use_aux = (config.get("eagle_config") or {}).get("use_aux_hidden_state", True)
    if normalize_input:
        if not use_aux:
            raise ValueError(
                "Online EAGLE3 input normalization requires use_aux_hidden_state=true."
            )
        if _projection_layout(source, training=True) != (count, width):
            raise ValueError(
                "Online EAGLE3 input normalization requires matching num_aux_hidden_states "
                "and target_hidden_size in the training and final draft checkpoints."
            )

    # SGLang also reads a legacy alias that the trainer does not consume.
    if engine == "sglang" and config.get("use_aux_norm") and not flags["fc_norm"]:
        if _engine_version(engine, "Online EAGLE3 use_aux_norm") >= Version("0.5.12"):
            raise ValueError(
                "Online EAGLE3 use_aux_norm enables per-layer normalization only in SGLang. "
                "Use a checkpoint with consistent fc_norm settings and weights."
            )

    # SGLang distinguishes raw auxiliary features from recurrent states by
    # width. The first input must go through the FC even with both norms off.
    if (
        engine == "sglang"
        and use_aux
        and width is not None
        and count * width == config.get("hidden_size")
    ):
        raise ValueError(
            "Online EAGLE3 sglang skips the input projection when the concatenated "
            "auxiliary width equals hidden_size. Use a different draft layout."
        )

    if engine == "vllm":
        # vLLM-Ascend also uses vLLM's Eagle3LlamaForCausalLM. Before 0.22
        # it reads only the flat flag, including when a nested false overrides true.
        if before_fc != norm_flag(config.get("norm_before_fc"), "norm_before_fc"):
            _require_engine_version(engine, "0.22.0", "eagle_config.norm_before_fc")
        elif flags["eagle3_norm_output"]:
            _require_engine_version(engine, "0.22.0", "norm_output")
        elif flags["fc_norm"]:
            _require_engine_version(engine, "0.22.0", "fc_norm")
        elif before_fc and count != 3:
            _require_engine_version(
                engine, "0.22.0", "norm_before_fc with num_aux_hidden_states != 3"
            )
        elif before_fc:
            _require_engine_version(engine, "0.18.0", "norm_before_fc")
    elif before_fc:
        _require_engine_version(engine, "0.5.17", "norm_before_fc")
    elif flags["eagle3_norm_output"]:
        _require_engine_version(engine, "0.5.12", "norm_output")
    elif flags["fc_norm"]:
        _require_engine_version(engine, "0.5.12", "fc_norm")


def resolve_draft_norm(training, name: str, checkpoint_value) -> bool:
    """Only standalone training can change the rollout checkpoint's convention."""
    inherited = norm_flag(checkpoint_value, name)
    value = training.get(name)
    if value is None:
        return inherited
    override = norm_flag(value, name)
    if override != inherited and training.get("mode", "online") != "offline":
        raise ValueError(
            f"{name}={override} conflicts with the draft checkpoint ({inherited}). "
            "Online rollout loads the checkpoint directly. Set the override to null "
            "or use a matching draft checkpoint."
        )
    return override
