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
import warnings
from collections.abc import Callable, Mapping, Sequence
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


def check_missing_norm_weights(missing_keys: set[str]) -> None:
    """Only active modules have missing parameters in the loader's report."""
    missing = sorted(
        key
        for key in missing_keys
        if key in {"input_norm.weight", "norm.weight"} or key.startswith("fc_norm.")
    )
    if missing:
        raise ValueError(
            f"Missing draft normalization weights: {', '.join(missing)}. "
            "Use a compatible checkpoint or train a new draft from scratch."
        )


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


def eagle3_target_layer_ids(value) -> list[int]:
    """Keep FC input order and reject lossy conversions such as int(True)."""
    error = "EAGLE3 target_layer_ids must contain integers"
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("["):
            value = json.loads(raw)
        else:
            value = [part.strip() for part in raw.split(",")] if raw else []
    if isinstance(value, int):
        value = [value]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(error)
    if not value:
        raise ValueError("EAGLE3 target_layer_ids must not be empty")
    result = []
    for item in value:
        if isinstance(item, str) and item.removeprefix("-").isdecimal():
            item = int(item)
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(error)
        result.append(item)
    return result


def eagle3_checkpoint_layer_ids(config, *, drafter=False) -> list[int] | None:
    """Use the same field precedence when building and collecting for the draft."""

    def get(obj, name):
        return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)

    if drafter:
        model = get(config, "model")
        if model is not None:
            nested = get(model, "eagle_config")
            if nested is not None:
                ids = eagle3_checkpoint_layer_ids({"eagle_config": nested})
                if ids is not None:
                    return ids
    eagle = get(config, "eagle_config")
    for obj in (eagle, config):
        for key in ("target_hidden_layer_ids", "eagle_aux_hidden_state_layer_ids"):
            value = get(obj, key)
            if value is not None:
                return eagle3_target_layer_ids(value)
    value = get(config, "target_layer_ids")
    return eagle3_target_layer_ids(value) if value is not None else None


def _projection_layout(
    config: dict, *, training: bool = False
) -> tuple[int, int | None]:
    # Llama EAGLE3 engines take an explicit count before the nested layer IDs.
    eagle = config.get("eagle_config")
    if eagle is not None and not isinstance(eagle, Mapping):
        raise ValueError("EAGLE3 eagle_config must be an object")
    count = config.get("num_aux_hidden_states")
    if count is None and training:
        # The trainer also accepts legacy top-level layer IDs.
        from .eagle.llama_eagle import resolve_eagle3_num_aux_hidden_states

        count = resolve_eagle3_num_aux_hidden_states(config)
    elif count is None:
        ids = (eagle or {}).get("eagle_aux_hidden_state_layer_ids")
        if ids is not None and not isinstance(ids, list):
            raise ValueError("EAGLE3 layer IDs must be a list of integers.")
        count = len(ids) if ids else 3
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("EAGLE3 num_aux_hidden_states must be a positive integer")
    width = config.get("target_hidden_size", config.get("hidden_size"))
    return count, width


def _check_rollout_layers(
    drafter: Mapping, source: dict, config: dict, engine: str, count: int, online: bool
) -> None:
    """Compare what the engine reads with what the trainer actually collects."""
    served = (
        config.get("eagle_aux_hidden_state_layer_ids") if engine == "vllm" else None
    )
    if served is None:
        served = (config.get("eagle_config") or {}).get(
            "eagle_aux_hidden_state_layer_ids"
        )
    # With no EAGLE fields, vLLM falls back to DFlash decoder indices
    # plus one. SpeCo would instead train on the default EAGLE3 layers.
    if (
        engine == "vllm"
        and served is None
        and not config.get("eagle_config")
        and isinstance(config.get("dflash_config"), Mapping)
        and config["dflash_config"].get("target_layer_ids")
    ):
        raise ValueError(
            "EAGLE3 rollout would use dflash_config.target_layer_ids. "
            "Remove stale DFlash metadata or specify the EAGLE3 layer IDs."
        )
    # Unlike scratch settings, an installed engine reads the raw checkpoint
    # directly. Parsing strings in the trainer does not change that file.
    if served is not None:
        if (
            not isinstance(served, list)
            or not served
            or any(type(i) is not int for i in served)
        ):
            raise ValueError(
                f"{engine} EAGLE3 layer IDs must be a nonempty list of integers."
            )
        if served[0] < 0 or served != sorted(set(served)):
            raise ValueError(
                f"{engine} EAGLE3 requires nonnegative, strictly increasing layer IDs."
            )
    # Both engines collect three layers when no selection is specified.
    if count != (len(served) if served is not None else 3):
        raise ValueError(
            "EAGLE3 num_aux_hidden_states must match the number of collected layers."
        )
    if not online:
        return
    trained = eagle3_checkpoint_layer_ids(source)
    # Without the target depth we cannot prove that explicit and default
    # selections agree even when their widths are identical.
    if trained != served:
        raise ValueError(
            f"Online EAGLE3 requires matching ordered auxiliary layer IDs: "
            f"training {trained}, rollout {served}. Use the same IDs or both defaults."
        )
    training = drafter.get("training") or {}
    if training.get("collect_hidden_states_from_old_logprob"):
        explicit = eagle3_checkpoint_layer_ids(drafter, drafter=True)
        if explicit is not None and explicit != trained:
            raise ValueError(
                "EAGLE3 old-logprob layer IDs conflict with the draft selection."
            )
        if engine == "sglang" and served is not None:
            # Native SGLang adds one to explicit decoder indices. Old-logprob
            # uses output indices as written.
            raise ValueError(
                "SGLang and EAGLE3 old-logprob capture interpret explicit layer IDs "
                "differently. Use the default layer selection or a matching rollout backend."
            )


def _engine_version(engine: str, requirement: str) -> Version:
    try:
        return Version(metadata.version(engine))
    except (metadata.PackageNotFoundError, InvalidVersion) as exc:
        raise ValueError(
            f"{requirement}. Cannot determine the installed version."
        ) from exc


def _require_engine_version(engine: str, minimum: str, feature: str) -> None:
    requirement = f"EAGLE3 {feature} requires {engine}>={minimum}"
    installed = _engine_version(engine, requirement)
    if installed < Version(minimum):
        raise ValueError(
            f"{requirement}, found {installed}. Upgrade the rollout engine or use a compatible checkpoint."
        )


def draft_training_mode(training: Mapping, default: str = "online") -> str:
    return str(training.get("mode") or "").strip().lower() or default


def is_online_draft_training(drafter: Mapping) -> bool:
    return bool(drafter.get("enable_drafter_training")) and (
        draft_training_mode(drafter.get("training") or {})
        not in {"offline", "collect_only"}
    )


def _vllm_requirement(
    config: dict, flags: dict, count: int | None
) -> tuple[str, str] | None:
    # Older vLLM reads only the flat flag and assumes three auxiliary layers.
    before_fc = flags["eagle3_norm_before_fc"]
    if before_fc != norm_flag(config.get("norm_before_fc"), "norm_before_fc"):
        return "0.22.0", "eagle_config.norm_before_fc"
    if flags["eagle3_norm_output"]:
        return "0.22.0", "norm_output"
    if flags["fc_norm"]:
        return "0.22.0", "fc_norm"
    if count is not None and count != 3:
        return "0.22.0", "num_aux_hidden_states != 3"
    return ("0.18.0", "norm_before_fc") if before_fc else None


def validate_online_eagle3_norm(
    drafter: Mapping,
    engine: Literal["vllm", "sglang"],
    model_path,
    *,
    is_ascend: Callable[[], bool] | None = None,
) -> None:
    """Validate the active rollout, comparing training settings only for co-training."""
    training = drafter.get("training") or {}
    online = is_online_draft_training(drafter)
    original = drafter.get("model_path")
    if not model_path or (online and not original):
        raise ValueError(
            "EAGLE3 requires a rollout model and, for co-training, drafter.model_path"
        )

    # A new draft has no checkpoint to compare. A local directory that exists
    # must still contain a readable config. Remote IDs are resolved by the engine.
    exists = Path(model_path).exists()
    if not exists and not online:
        warnings.warn(
            f"Cannot verify EAGLE3 projection and normalization support for {engine} "
            "without a local draft config. Use a local snapshot to check engine "
            "compatibility before rollout.",
            stacklevel=2,
        )
        return
    new_draft = not exists and original == model_path
    if new_draft:
        config = {
            "norm_before_fc": training.get("eagle3_norm_before_fc"),
            "norm_output": training.get("eagle3_norm_output"),
        }
        layers = training.get("eagle3_target_layer_ids")
        if layers is not None:
            ids = eagle3_target_layer_ids(layers)
            config["eagle_config"] = {"eagle_aux_hidden_state_layer_ids": ids}
            config["num_aux_hidden_states"] = len(ids)
    else:
        config = _checkpoint_config(model_path)

    flags = _online_eagle3_norms(config)
    before_fc = flags["eagle3_norm_before_fc"]
    count, width = _projection_layout(config)
    use_aux = (config.get("eagle_config") or {}).get("use_aux_hidden_state", True)
    if not isinstance(use_aux, bool):
        raise ValueError("EAGLE3 use_aux_hidden_state must be a boolean")
    # Co-training publishes the FC even with output-only normalization.
    # During inference alone, normalizing the recurrent state needs no input FC.
    check_projection = online or before_fc or flags["fc_norm"]
    if check_projection and not use_aux:
        raise ValueError("EAGLE3 projection requires use_aux_hidden_state=true.")

    source = config
    if online and original != model_path:
        source = _checkpoint_config(original)
        for key, value in _online_eagle3_norms(source).items():
            if flags[key] != value:
                raise ValueError(
                    f"Online EAGLE3 {key} differs between drafter.model_path "
                    f"({value}) and final speculative_config.model ({flags[key]}). "
                    "Remove the model override or use a matching draft checkpoint."
                )
        # Epsilon is not a tensor: publishing weights never synchronizes it.
        if source.get("rms_norm_eps") != config.get("rms_norm_eps"):
            from transformers import LlamaConfig

            default_eps = LlamaConfig().rms_norm_eps
            if source.get("rms_norm_eps", default_eps) != config.get(
                "rms_norm_eps", default_eps
            ):
                raise ValueError(
                    "Online EAGLE3 requires matching rms_norm_eps in the draft and rollout checkpoints."
                )
    # Equal flattened widths need not imply the same auxiliary grouping.
    if check_projection and (
        _projection_layout(source, training=True) != (count, width)
        or source.get("hidden_size") != config.get("hidden_size")
    ):
        raise ValueError(
            "EAGLE3 projection requires matching num_aux_hidden_states, "
            "target_hidden_size and hidden_size in the checkpoint and rollout model."
        )

    if engine == "vllm":
        if use_aux:
            _check_rollout_layers(drafter, source, config, engine, count, online)
        # vLLM omits the FC entirely when auxiliary features are disabled.
        requirement = _vllm_requirement(config, flags, count if use_aux else None)
        if requirement:
            minimum, feature = requirement
            _require_engine_version(engine, minimum, feature)
            if is_ascend and is_ascend():
                plugin = "0.18.0" if minimum == "0.18.0" else "0.22.1rc1"
                _require_engine_version("vllm-ascend", plugin, feature)
        return

    # SGLang distinguishes raw auxiliary features from recurrent states by
    # width. The first input must go through the FC even with both norms off.
    # Drafts built from the target inherit its hidden size on both sides.
    equal_width = (
        count == 1
        if new_draft
        else (width is not None and count * width == config.get("hidden_size"))
    )
    if use_aux and equal_width:
        raise ValueError(
            "EAGLE3 sglang skips the input projection when the concatenated "
            "auxiliary width equals hidden_size. Use a different draft layout."
        )
    if use_aux:
        _check_rollout_layers(drafter, source, config, engine, count, online)
    alias = norm_flag(config.get("use_aux_norm"), "use_aux_norm")
    if alias and not flags["fc_norm"] and online:
        if _engine_version(engine, "Online EAGLE3 use_aux_norm") >= Version("0.5.12"):
            raise ValueError(
                "Online EAGLE3 use_aux_norm enables per-layer normalization only in SGLang. "
                "Use a checkpoint with consistent fc_norm settings and weights."
            )
    if before_fc:
        _require_engine_version(engine, "0.5.17", "norm_before_fc")
    elif flags["eagle3_norm_output"]:
        _require_engine_version(engine, "0.5.12", "norm_output")
    elif flags["fc_norm"]:
        _require_engine_version(engine, "0.5.12", "fc_norm")
    elif alias and not online:
        _require_engine_version(engine, "0.5.12", "use_aux_norm")
    elif count != 3:
        # SGLang constructs the FC even when all normalization flags are off.
        _require_engine_version(engine, "0.5.12", "num_aux_hidden_states != 3")


def resolve_draft_norm(
    training, name: str, checkpoint_value, *, from_checkpoint: bool = True
) -> bool:
    """Only a loaded online checkpoint constrains an explicit training setting."""
    inherited = norm_flag(checkpoint_value, name)
    value = training.get(name)
    if value is None:
        return inherited
    override = norm_flag(value, name)
    if (
        from_checkpoint
        and override != inherited
        and draft_training_mode(training) not in {"offline", "collect_only"}
    ):
        raise ValueError(
            f"{name}={override} conflicts with the draft checkpoint ({inherited}). "
            "Online rollout loads the checkpoint directly. Set the override to null "
            "or use a matching draft checkpoint."
        )
    return override
