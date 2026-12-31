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
"""Layer-id selection for SPECO old-logprob hidden-state collection."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from verl_speco.integration.dflash_loss_config import validate_dflash_loss_settings

# Drafters that consume the DFlash aux context layers instead of the EAGLE
# aux-plus-final layout. Domino and DFlash2 are DFlash variants, so they share
# the layout.
DFLASH_FAMILY_ALGORITHMS = frozenset(
    {"DFLASH", "DFLASH2", "DSPINE", "DSPARK", "DSV4_DSPARK", "DOMINO", "LILICORR"}
)


def _get_nested(config: Any, path: tuple[str, ...], default=None):
    current = config
    for key in path:
        if current is None:
            return default
        if hasattr(current, "get"):
            current = current.get(key, default)
        else:
            current = getattr(current, key, default)
    return current


def _normalize_layer_ids(layer_ids: Any) -> list[int] | None:
    if layer_ids is None:
        return None
    if isinstance(layer_ids, int):
        return [int(layer_ids)]
    if isinstance(layer_ids, str):
        raw = layer_ids.strip()
        if not raw:
            return None
        if raw.startswith("["):
            layer_ids = json.loads(raw)
        else:
            layer_ids = [part.strip() for part in raw.split(",") if part.strip()]
    return [int(layer_id) for layer_id in list(layer_ids)]


def _config_architectures(config: Any) -> list[str]:
    architectures = _get_nested(config, ("architectures",), []) or []
    if isinstance(architectures, str):
        return [architectures]
    return [str(architecture) for architecture in architectures]


def _drafter_algorithm(drafter_cfg: Any) -> str:
    return str(_get_nested(drafter_cfg, ("speculative_algorithm",), "") or "").upper()


def _is_dspark_config(config: Any) -> bool:
    algorithm = _drafter_algorithm(config)
    if algorithm in ("DSPARK", "DSV4_DSPARK"):
        return True
    return any(
        architecture in {"DSparkDraftModel", "Qwen3DSparkModel", "DSV4DSparkDraftModel"}
        for architecture in _config_architectures(config)
    )


def is_single_accumulation(raw: Any) -> bool:
    """An unset count defaults to one. Never round a fractional override."""
    from decimal import Decimal, InvalidOperation

    if raw is None:
        return True
    try:
        count = Decimal(str(raw).strip())
    except InvalidOperation:
        return False
    return count.is_finite() and count == 1


def validate_tv_accumulation(algorithm, training, *, scheduled=False) -> bool:
    """Validate configured steps and return whether this recipe requires one step."""
    prefix = str(algorithm).strip().lower()
    if prefix not in {"dflash", "dflash2"}:
        return False

    validate_dflash_loss_settings(prefix, training, scheduled=scheduled)

    def value(name, default):
        raw = training.get(f"{prefix}_{name}")
        return default if raw is None else raw

    def enabled(name, default):
        return float(value(name, default)) > 0

    tv = enabled("tv_loss_alpha", 0)
    selector_tv = (
        prefix == "dflash2"
        and str(value("selector_loss_type", "ce")).strip().lower() == "tv"
    )
    if not (tv or selector_tv):
        return False
    selector = prefix == "dflash2" and enabled("selector_loss_weight", 1)
    if not (tv or selector):
        return False
    if _get_nested(training, ("drafter_opd", "enable"), False):
        raise ValueError("Standalone TV cannot be combined with drafter_opd")
    ce = enabled("ce_loss_alpha", 1)
    lk = enabled("lk_loss_alpha", 0)
    mixed = (
        selector
        or ce
        or lk
        or str(value("per_position_loss_weight", "")).strip().lower() == "vat"
    )
    steps = training.get("gradient_accumulation_steps")
    if is_single_accumulation(steps):
        return mixed
    if mixed:
        raise ValueError("Mixed TV objectives require gradient_accumulation_steps=1")
    if not str(steps).strip().isdecimal() or int(steps) < 1:
        raise ValueError("TV requires a positive integer gradient_accumulation_steps")
    return False


def uses_dflash_tv(algorithm, training):
    prefix = str(algorithm).strip().lower()
    if prefix not in {"dflash", "dflash2"}:
        return False
    if float(_get_nested(training, (f"{prefix}_tv_loss_alpha",)) or 0) > 0:
        return True
    if prefix != "dflash2":
        return False
    weight = _get_nested(training, ("dflash2_selector_loss_weight",))
    return (weight is None or float(weight) > 0) and str(
        _get_nested(training, ("dflash2_selector_loss_type",))
    ).strip().lower() == "tv"


def validate_standalone_dflash(algorithm, training, *, scheduled):
    """Guard only standalone entry points, before publishing work to consumers."""
    validate_tv_accumulation(algorithm, training, scheduled=scheduled)
    prefix = str(algorithm).strip().lower()
    if prefix not in {"dflash", "dflash2"}:
        return
    if uses_dflash_tv(algorithm, training) and not is_single_accumulation(
        training.get("gradient_accumulation_steps")
    ):
        raise ValueError("Standalone TV requires gradient_accumulation_steps=1")


def validate_online_accumulation(drafter, *, force_sync=False) -> bool:
    training = _get_nested(drafter, ("training",), {}) or {}
    if str(training.get("mode") or "online").strip().lower() == "collect_only":
        return False
    algorithm = _get_nested(drafter, ("speculative_algorithm",))
    mixed = validate_tv_accumulation(algorithm, training)
    if not uses_dflash_tv(algorithm, training):
        return mixed
    if not is_single_accumulation(training.get("gradient_accumulation_steps")):
        from verl_speco.trainer.scheduler import DrafterScheduleConfig

        # SFT always submits sync plans. PPO/V1 honor scheduler.execution.strategy.
        if (
            force_sync
            or DrafterScheduleConfig.from_mapping(training).execution_strategy.value
            == "sync"
        ):
            raise ValueError("Synchronous TV requires gradient_accumulation_steps=1")
    if force_sync:
        # The SFT plan has no idle-worker reservation. A Bubble worker would
        # ignore its sample bounds even after a successful head preflight.
        strategy = _get_nested(
            training,
            ("scheduler", "execution", "strategy"),
            training.get("execution_strategy", "sync"),
        )
        if str(strategy).strip().lower() == "rollout_idle_worker":
            raise ValueError("SFT TV requires scheduler.execution.strategy=sync")
    return mixed


def resolve_drafter_hidden_states_layout(algorithm: Any, training_cfg: Any) -> str:
    """Return the hidden-state layout a drafter algorithm expects at training time.

    DFlash-family drafters (DFlash, DSpark, Domino) consume the raw aux context
    layers, while EAGLE-family drafters also need the final hidden state to
    rebuild the target distribution. DSpark additionally needs the final hidden
    for L1/LK losses, confidence acceptance targets, or target-argmax CE.
    DFlash also needs the final hidden state when LK loss is enabled.
    Domino does not support LK loss and rejects enabled LK settings.
    """

    algorithm = str(algorithm or "").strip().upper()
    if algorithm == "DSPINE":
        return "dflash_aux_plus_last"
    if algorithm == "DOMINO":
        for key in ("dflash_lk_loss_alpha", "dspark_lk_loss_alpha"):
            if float(_get_nested(training_cfg, (key,), 0.0) or 0.0) > 0:
                raise ValueError(
                    f"Domino does not support LK loss; set {key}=0 "
                    "or select the DFLASH/DSPARK training backend for LK."
                )
    if algorithm not in DFLASH_FAMILY_ALGORITHMS:
        return "eagle3_aux_plus_last"
    if (
        algorithm in {"DFLASH", "DFLASH2", "DSPARK"}
        and str(
            _get_nested(
                training_cfg,
                (f"{algorithm.lower()}_per_position_loss_weight",),
                "fixed_exp_decay",
            )
        )
        .strip()
        .lower()
        == "vat"
    ):
        return "dflash_aux_plus_last"
    if algorithm in {"DFLASH", "DSPARK"} and _get_nested(
        training_cfg, ("drafter_opd", "enable"), False
    ):
        return "dflash_aux_plus_last"
    if algorithm in ("DSPARK", "DSV4_DSPARK"):
        loss_prefix = "dsv4_dspark" if algorithm == "DSV4_DSPARK" else "dspark"
        default_l1 = 0.0 if algorithm == "DSV4_DSPARK" else 0.9
        if (
            float(
                _get_nested(training_cfg, (f"{loss_prefix}_l1_loss_alpha",), default_l1)
                or 0.0
            )
            > 0
            or float(
                _get_nested(training_cfg, (f"{loss_prefix}_lk_loss_alpha",), 0.0) or 0.0
            )
            > 0
            or float(
                _get_nested(training_cfg, (f"{loss_prefix}_tv_loss_alpha",), 0.0) or 0.0
            )
            > 0
            or float(
                _get_nested(
                    training_cfg, (f"{loss_prefix}_confidence_loss_alpha",), 0.0
                )
                or 0.0
            )
            > 0
            or str(
                _get_nested(training_cfg, ("ce_target_source",), "labels") or "labels"
            ).lower()
            == "target_argmax"
        ):
            return "dflash_aux_plus_last"
    if algorithm == "DFLASH" and (
        float(_get_nested(training_cfg, ("dflash_lk_loss_alpha",), 0.0) or 0.0) > 0
        or float(_get_nested(training_cfg, ("dflash_tv_loss_alpha",), 0.0) or 0.0) > 0
    ):
        return "dflash_aux_plus_last"
    if algorithm == "LILICORR":
        # The lattice head reads the target logits' argmax for the ground truth
        # and the distractor cost, so it always needs the final hidden layer.
        return "dflash_aux_plus_last"
    if algorithm == "DFLASH2":
        dflash2_tv_alpha = _get_nested(training_cfg, ("dflash2_tv_loss_alpha",), 0.0)
        dflash2_lk_alpha = _get_nested(training_cfg, ("dflash2_lk_loss_alpha",), 0.0)
        sel_weight = _get_nested(training_cfg, ("dflash2_selector_loss_weight",), 1.0)
        if (
            float(dflash2_tv_alpha or 0.0) > 0
            or float(dflash2_lk_alpha or 0.0) > 0
            or (
                float(1.0 if sel_weight is None else sel_weight) > 0
                and str(
                    _get_nested(training_cfg, ("dflash2_selector_loss_type",), "ce")
                    or "ce"
                )
                .strip()
                .lower()
                == "tv"
            )
        ):
            return "dflash_aux_plus_last"
    return "dflash_aux"


def normalize_collected_hidden(hidden_states):
    if isinstance(hidden_states, (list, tuple)):
        import torch

        if not hidden_states or not all(
            torch.is_tensor(t)
            and t.ndim > 0
            and t.shape[:-1] == hidden_states[0].shape[:-1]
            for t in hidden_states
        ):
            raise ValueError(
                "Invalid collected hidden layers: expected matching leading dimensions"
            )
        return torch.cat(hidden_states, dim=-1)
    return hidden_states


def load_capture_model_config(model_path: Any) -> dict[str, Any] | None:
    if not model_path:
        return None
    config_path = os.path.join(str(model_path), "config.json")
    if str(model_path).endswith(".json") and os.path.isfile(model_path):
        config_path = str(model_path)
    try:
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError):
        return None
    return config if isinstance(config, dict) else None


_FC_KEYS = (
    "fc.weight",
    "draft_model.fc.weight",
    "module.fc.weight",
    "module.draft_model.fc.weight",
    "_orig_mod.draft_model.fc.weight",
)


@lru_cache(maxsize=16)
def _fc_shape(path: Path, mtime_ns: int):
    # Cache only shape metadata. The timestamp invalidates replaced checkpoints.
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for key in _FC_KEYS:
                if key in keys:
                    return tuple(f.get_slice(key).get_shape())
    else:
        import torch

        state = torch.load(path, map_location="meta", weights_only=True)
        for key in _FC_KEYS:
            if key in state:
                return tuple(state[key].shape)
    return None


def _checkpoint_fc_shape(root: Path):
    indexes = list(root.glob("*.index.json"))
    if len(indexes) > 1:
        raise ValueError(f"Multiple checkpoint indexes in {root}")
    if indexes:
        weights = json.loads(indexes[0].read_text(encoding="utf-8")).get(
            "weight_map", {}
        )
        paths = [root / weights[key] for key in _FC_KEYS if key in weights]
    else:
        paths = [root / "model.safetensors", root / "pytorch_model.bin"]
    for path in paths:
        if path.is_file():
            return _fc_shape(path, path.stat().st_mtime_ns)
    return None


def capture_model_configs(drafter, target_config=None):
    algorithm = _drafter_algorithm(drafter)
    training = _get_nested(drafter, ("training",)) or {}
    if uses_dflash_tv(algorithm, training):
        # The backend loads model_path. checkpoint_path can be a save directory
        # containing metadata from an unrelated run.
        path = _get_nested(drafter, ("model_path",))
        config = load_capture_model_config(path)
        if config is None:
            return ()
        if not _dflash_target_layer_ids_from_config(
            config, algorithm=algorithm
        ) and not dflash_training_layer_ids(training, algorithm):
            shape = _checkpoint_fc_shape(Path(path))
            if shape is not None:
                hf = _get_nested(target_config, ("hf_config",)) or target_config
                text = _get_nested(hf, ("text_config",)) or hf
                width = _get_nested(text, ("hidden_size",))
                if not width:
                    # PPO can have only a local target path before activation.
                    target = load_capture_model_config(
                        _get_nested(target_config, ("path",))
                    )
                    text = _get_nested(target, ("text_config",)) or target
                    width = _get_nested(text, ("hidden_size",))
                width = int(width or config.get("target_hidden_size") or 0)
                if len(shape) != 2 or width <= 0 or shape[1] <= 0 or shape[1] % width:
                    raise ValueError(
                        f"Cannot infer TV context layers from fc.weight {shape} and target_hidden_size={width}"
                    )
                config["num_context_layers"] = shape[1] // width
        return (config,)
    return tuple(
        cfg
        for key in ("model_path", "checkpoint_path")
        if (cfg := load_capture_model_config(_get_nested(drafter, (key,)))) is not None
    )


def collected_target_layer_ids(batch):
    """Old-logprob and vLLM payloads name the same auxiliary layers differently."""
    ids = batch.get("target_layer_ids")
    return batch.get("hidden_layer_ids") if ids is None else ids


def dflash_training_layer_ids(training, algorithm):
    configured = _get_nested(training, (f"{algorithm.lower()}_target_layer_ids",))
    if algorithm == "DFLASH2" and configured is None:
        configured = _get_nested(training, ("dflash_target_layer_ids",))
    return _normalize_layer_ids(configured)


def _collected_context_layers(
    algorithm, training, model_config, target_layer_ids, drafter_cfg, width
):
    layers = _get_nested(model_config, ("num_context_layers",))
    if layers:
        return int(layers)
    ids = _normalize_layer_ids(
        _get_nested(model_config, ("target_layer_ids",))
    ) or _normalize_layer_ids(target_layer_ids)
    if ids:
        return len(ids)

    # Older payloads lack the actor's capture IDs. Reuse its checkpoint
    # precedence and count defaults without needing the target depth.
    drafter = drafter_cfg or {"speculative_algorithm": algorithm, "training": training}
    configs = capture_model_configs(drafter, {"hidden_size": width})
    for cfg in (drafter, *configs):
        ids = _dflash_target_layer_ids_from_config(cfg, algorithm=algorithm)
        if ids is not None:
            return len(ids)
    ids = dflash_training_layer_ids(training, algorithm)
    if ids:
        return len(ids)
    return _dflash_num_context_layers(
        drafter, configs, is_dflash2=algorithm == "DFLASH2"
    )


def resolve_collected_layout(
    algorithm,
    training,
    layout,
    model_config,
    hidden_states,
    *,
    target_config=None,
    drafter_cfg=None,
    target_layer_ids=None,
    backend=None,
):
    """Check the required last layer before enqueueing or writing a rollout."""
    expected = resolve_drafter_hidden_states_layout(algorithm, training)
    if algorithm in {"DFLASH", "DFLASH2"} and expected == "dflash_aux_plus_last":
        # Collection may precede model activation. num_target_layers on a
        # built drafter is the target depth, not the number of captured layers.
        hidden_states = normalize_collected_hidden(hidden_states)
        hf = _get_nested(target_config, ("hf_config",), None) or target_config
        text = _get_nested(hf, ("text_config",), None) or hf
        width = (
            _get_nested(model_config, ("target_hidden_size",))
            or _get_nested(text, ("hidden_size",))
            or _get_nested(model_config, ("hidden_size",))
        )
        if not width and backend is not None:
            width = getattr(backend, "_collected_target_width", None)
            load = getattr(backend, "_get_target_hf_config", None)
            if not width and callable(load):
                hf = load()
                text = _get_nested(hf, ("text_config",)) or hf
                width = _get_nested(text, ("hidden_size",))
                backend._collected_target_width = width
                backend._collected_target_depth = _get_nested(
                    text, ("num_hidden_layers",)
                )
        # Old-logprob capture uses decoder indices. vLLM wire IDs follow a
        # separate convention and cannot be compared as decoder indices here.
        if (
            target_layer_ids is not None
            and not training.get("collect_hidden_states_from_vllm")
            and uses_dflash_tv(algorithm, training)
        ):
            expected_ids = _normalize_layer_ids(
                _get_nested(model_config, ("target_layer_ids",))
            )
            if not expected_ids:
                expected_ids = resolve_oldlogprob_aux_layer_ids(
                    {"speculative_algorithm": algorithm, "training": training}
                    if not drafter_cfg
                    else drafter_cfg,
                    target_num_hidden_layers=_get_nested(text, ("num_hidden_layers",))
                    or getattr(backend, "_collected_target_depth", None),
                    model_configs=capture_model_configs(
                        drafter_cfg, {"hidden_size": width}
                    ),
                )
            if expected_ids and expected_ids != _normalize_layer_ids(target_layer_ids):
                raise ValueError(
                    f"{algorithm} target_layer_ids mismatch: expected {expected_ids}, got {target_layer_ids}"
                )
            # Without target depth, still validate the configured count. A
            # decoder payload cannot establish its own expected input width.
            target_layer_ids = expected_ids
        layers = _collected_context_layers(
            algorithm, training, model_config, target_layer_ids, drafter_cfg, width
        )
        width = int(width) if width else None
        actual = (
            hidden_states.size(-1)
            if hidden_states is not None and hidden_states.ndim
            else None
        )
        if (
            layout not in (None, expected)
            or not width
            or layers <= 0
            or actual != (layers + 1) * width
        ):
            raise ValueError(
                f"{algorithm} requires dflash_aux_plus_last, got layout {layout!r}, "
                f"width {actual} for {layers} context layers of size {width}"
            )
    return layout or expected


def _is_dflash_config(drafter_cfg: Any, model_configs: tuple[Any, ...]) -> bool:
    algorithm = _drafter_algorithm(drafter_cfg)
    # A secondary checkpoint cannot change the explicitly selected backend.
    if algorithm.strip() == "EAGLE3":
        return False
    if algorithm in DFLASH_FAMILY_ALGORITHMS:
        return True
    return any(
        architecture
        in {
            "DFlashDraftModel",
            "DFlash2DraftModel",
            "Qwen3DFlash2Model",
            "DSparkDraftModel",
            "Qwen3DSparkModel",
            "DSV4DSparkDraftModel",
            "DominoDraftModel",
            "Qwen3DominoModel",
            "LiLiCorrDraftModel",
            "LiLiCorrSpeculator",
        }
        for config in model_configs
        for architecture in _config_architectures(config)
    )


def _generic_aux_layer_ids_from_config(config: Any) -> list[int] | None:
    candidates = (
        ("model", "eagle_config", "target_hidden_layer_ids"),
        ("model", "eagle_config", "eagle_aux_hidden_state_layer_ids"),
        ("eagle_config", "target_hidden_layer_ids"),
        ("eagle_config", "eagle_aux_hidden_state_layer_ids"),
        ("target_hidden_layer_ids",),
        ("eagle_aux_hidden_state_layer_ids",),
        ("target_layer_ids",),
    )
    for path in candidates:
        layer_ids = _normalize_layer_ids(_get_nested(config, path, None))
        if layer_ids is not None:
            return layer_ids
    return None


def eagle3_num_aux_hidden_states_from_config(config: Any) -> int | None:
    layer_ids = _generic_aux_layer_ids_from_config(config)
    return len(layer_ids) if layer_ids is not None else None


def _dflash_target_layer_ids_from_config(
    config: Any, *, algorithm: str = ""
) -> list[int] | None:
    lilicorr_nested = None
    if algorithm == "LILICORR":
        lilicorr_nested = _normalize_layer_ids(
            _get_nested(config, ("training", "lilicorr_target_layer_ids"), None)
        )
    top_level = _normalize_layer_ids(_get_nested(config, ("target_layer_ids",), None))
    nested = _normalize_layer_ids(
        _get_nested(config, ("dflash_config", "target_layer_ids"), None)
    )
    dspark_nested = _normalize_layer_ids(
        _get_nested(config, ("dspark_config", "target_layer_ids"), None)
    )
    if top_level is not None and nested is not None and top_level != nested:
        raise ValueError(
            f"DFlash target_layer_ids conflict with dflash_config.target_layer_ids: {top_level} != {nested}"
        )
    if (
        top_level is not None
        and dspark_nested is not None
        and top_level != dspark_nested
    ):
        raise ValueError(
            f"DSpark target_layer_ids conflict with dspark_config.target_layer_ids: {top_level} != {dspark_nested}"
        )
    if nested is not None and dspark_nested is not None and nested != dspark_nested:
        raise ValueError(
            f"DFlash target_layer_ids conflict with dspark_config.target_layer_ids: {nested} != {dspark_nested}"
        )
    if lilicorr_nested is not None:
        for label, other in (
            ("top-level target_layer_ids", top_level),
            ("dflash_config.target_layer_ids", nested),
            ("dspark_config.target_layer_ids", dspark_nested),
        ):
            if other is not None and other != lilicorr_nested:
                raise ValueError(
                    "training.lilicorr_target_layer_ids conflicts with "
                    f"{label}: {lilicorr_nested} != {other}"
                )
        return lilicorr_nested
    if top_level is not None:
        return top_level
    return nested if nested is not None else dspark_nested


def _build_dflash_target_layer_ids(
    num_context_layers: int, num_hidden_layers: int
) -> list[int]:
    num_context_layers = int(num_context_layers)
    num_hidden_layers = int(num_hidden_layers)
    if num_context_layers == 1:
        return [num_hidden_layers // 2]
    start = 1
    end = num_hidden_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_context_layers - 1)))
        for i in range(num_context_layers)
    ]


def _dflash_num_context_layers(
    drafter_cfg: Any,
    model_configs: tuple[Any, ...],
    *,
    is_dspark: bool = False,
    is_dflash2: bool = False,
    is_lilicorr: bool = False,
) -> int:
    training_cfg = _get_nested(drafter_cfg, ("training",), {}) or {}
    candidates = []
    tv = uses_dflash_tv(_drafter_algorithm(drafter_cfg), training_cfg)
    if is_lilicorr:
        candidates.append(
            _get_nested(training_cfg, ("lilicorr_num_target_layers",), None)
        )
    if is_dspark:
        candidates.append(
            _get_nested(training_cfg, ("dspark_num_target_layers",), None)
        )
    # Variant-specific knobs must be gated on the running algorithm: the base
    # YAML defines every variant's *_num_target_layers unconditionally, so an
    # ungated entry would let one variant's default shadow another's.
    if is_dflash2:
        candidates.append(
            _get_nested(training_cfg, ("dflash2_num_target_layers",), None)
        )
    # Preserve legacy non-TV plans. TV must not inherit the shared YAML's
    # Domino default ahead of the DFlash count.
    if not tv:
        candidates.append(
            _get_nested(training_cfg, ("domino_num_target_layers",), None)
        )
    candidates.extend(
        (
            _get_nested(training_cfg, ("dflash_num_target_layers",), None),
            _get_nested(drafter_cfg, ("num_context_layers",), None),
            _get_nested(drafter_cfg, ("dflash_config", "num_context_layers"), None),
        )
    )
    checkpoint_counts: list[Any] = []
    for config in model_configs:
        if is_dspark:
            checkpoint_counts.append(
                _get_nested(config, ("dspark_config", "num_context_layers"), None)
            )
        checkpoint_counts.extend(
            (
                _get_nested(config, ("num_context_layers",), None),
                _get_nested(config, ("dflash_config", "num_context_layers"), None),
            )
        )
    # A TV checkpoint fixes the fc input width even if it omits layer IDs.
    counts = checkpoint_counts + candidates if tv else candidates + checkpoint_counts
    for value in counts:
        if value is not None:
            return int(value)
    return 5


def _default_eagle3_aux_layer_ids(num_hidden_layers: int) -> list[int]:
    num_hidden_layers = int(num_hidden_layers)
    if num_hidden_layers <= 0:
        raise RuntimeError(
            f"SPECO cannot derive EAGLE3 aux hidden layers from num_hidden_layers={num_hidden_layers}"
        )
    return [2, num_hidden_layers // 2, num_hidden_layers - 3]


def assert_sglang_aux_last_layer_norm_safe(
    layer_ids: Any,
    num_hidden_layers: int | None,
    *,
    collect_from_sgl: bool,
    allow_prenorm_last: bool,
    eagle3: bool = False,
) -> None:
    """Fail closed when SGLang aux collection would capture the last layer pre-norm.

    SGLang's aux/context capture never applies the target's final norm, so a
    ``target_layer_id`` equal to the last layer (``num_hidden_layers - 1``) or the
    embedding id ``-1`` is captured with different semantics than the offline /
    old-logprob paths (post-norm for the last layer, embedding for ``-1``). Training
    a drafter offline (or via old-logprob) and then collecting/serving via SGLang
    would then feed the ``fc`` an inconsistent feature for that slot. This refuses
    the combination unless the user opts in (e.g. a self-consistent SGLang-only
    train+serve setup, where pre-norm on both sides is fine).
    """
    if not collect_from_sgl or not layer_ids:
        return
    # SGLang Llama captures an explicit EAGLE3 index i at entry to
    # decoder i + 1. There is no such slot after the last decoder, even
    # if the caller accepts pre-norm features.
    if eagle3 and list(layer_ids) != sorted(set(layer_ids)):
        raise ValueError("SGLang EAGLE3 requires distinct layer IDs in order.")
    if (
        eagle3
        and num_hidden_layers is not None
        and any(int(i) < 0 or int(i) >= num_hidden_layers - 1 for i in layer_ids)
    ):
        raise ValueError(
            f"SGLang EAGLE3 cannot capture layer IDs {list(layer_ids)}. "
            f"The last decoder index with a capture slot is {num_hidden_layers - 2}."
        )
    if allow_prenorm_last:
        return
    # ``-1`` (the embedding) is divergent regardless of target depth, so it is
    # rejected even when ``num_hidden_layers`` is unresolved; the last layer can
    # only be flagged once the depth is known.
    last = int(num_hidden_layers) - 1 if num_hidden_layers is not None else None
    offenders = sorted(
        {
            int(lid)
            for lid in layer_ids
            if int(lid) == -1 or (last is not None and int(lid) == last)
        }
    )
    if offenders:
        last_desc = f"the last layer {last}" if last is not None else "the last layer"
        raise ValueError(
            "SGLang hidden-state collection (collect_hidden_states_from_sgl=true) captures aux/context "
            f"features WITHOUT the target's final norm, but the resolved target_layer_ids {list(layer_ids)} "
            f"include layer(s) {offenders} whose semantics differ from the offline / old-logprob paths "
            f"({last_desc} is post-norm there, and -1 is the embedding). A drafter trained "
            "off-policy of this convention would see a mismatched feature for that slot. Either set "
            "collect_hidden_states_from_old_logprob=true, drop the last layer / -1 from target_layer_ids, "
            "or set actor_rollout_ref.rollout.drafter.training.allow_sglang_prenorm_last_layer=true if you "
            "train and serve entirely on SGLang (self-consistent pre-norm)."
        )


def _resolve_eagle3_capture(
    drafter_cfg: Any,
    model_configs: tuple[Any, ...],
    depth: int | None,
    capture_impl: str | None,
    rollout_engine: str | None,
) -> list[int] | None:
    """Resolve draft inputs first, then check them against the capture backend."""
    # SFT does not supply model_configs. A checkpoint owns its ordered
    # layer selection even when the scratch setting is still present.
    path = _get_nested(drafter_cfg, ("model_path",))
    saved = bool(path and (Path(path) / "config.json").is_file())
    if _get_nested(drafter_cfg, ("checkpoint_path",)) and (
        not saved or len(model_configs) == 1
    ):
        # Ray and replay skip unreadable configs. A single entry can be
        # the secondary checkpoint, so use only the actual draft below.
        model_configs = ()
    if saved and not model_configs:
        from verl_speco.models.draft_norm import _checkpoint_config

        model_configs = (_checkpoint_config(path),)
    from verl_speco.models.draft_norm import (
        eagle3_checkpoint_layer_ids,
        eagle3_target_layer_ids,
    )

    explicit = eagle3_checkpoint_layer_ids(drafter_cfg, drafter=True)
    # An implicit selection in model_path also owns the layout.
    layers = eagle3_checkpoint_layer_ids(model_configs[0]) if model_configs else None
    requested = _get_nested(drafter_cfg, ("training", "eagle3_target_layer_ids"))
    if not model_configs and requested is not None:
        layers = eagle3_target_layer_ids(requested)
    if explicit is not None and layers is not None and explicit != layers:
        raise ValueError(
            f"EAGLE3 capture layers {explicit} conflict with draft layers {layers}"
        )
    selected = layers if layers is not None else explicit
    old_logprob = _get_nested(
        drafter_cfg, ("training", "collect_hidden_states_from_old_logprob")
    )
    native_sgl = capture_impl == "sglang"
    paired_vllm = rollout_engine == "vllm" and old_logprob
    if depth is None:
        if native_sgl or paired_vllm:
            raise ValueError(
                "EAGLE3 rollout layer validation requires the target depth."
            )
        if selected is not None and any(i < 0 for i in selected):
            raise ValueError(
                "Negative EAGLE3 target_layer_ids require the target depth"
            )
        return selected
    if selected is None:
        default = _default_eagle3_aux_layer_ids(depth)
        if (old_logprob or native_sgl) and default != sorted(set(default)):
            raise ValueError(
                "EAGLE3 default layer IDs must select three distinct layers in order."
            )
        return default
    # Native SGLang uses decoder indices and checks slot availability separately.
    if native_sgl:
        return selected
    # Full HF outputs and vLLM file replay expose the embedding at output 0.
    impl = capture_impl or _get_nested(
        drafter_cfg, ("training", "old_logprob_hidden_capture_impl")
    )
    first = 0 if impl == "output_hidden_states" else 1
    # Megatron maps output IDs to local stages and cannot consume negative indices.
    outputs = [i if i >= 0 else depth + 1 + i for i in selected]
    if any(not first <= i <= depth for i in outputs):
        raise ValueError(
            f"EAGLE3 target_layer_ids {selected} must select layer outputs for a target with {depth} layers"
        )
    # The independent teacher block still uses the normalized last state.
    if paired_vllm and depth in outputs:
        raise ValueError(
            "EAGLE3 old-logprob and vLLM capture opposite sides of the final norm. "
            "Select intermediate auxiliary layers."
        )
    return outputs


def resolve_oldlogprob_aux_layer_ids(
    drafter_cfg: Any,
    *,
    target_num_hidden_layers: int | None,
    model_configs: list[Any] | tuple[Any, ...] = (),
    capture_impl: str | None = None,
    rollout_engine: str | None = None,
) -> list[int] | None:
    """Resolve target layer ids to capture during old-logprob hidden collection."""

    model_configs = tuple(config for config in model_configs if config is not None)
    if _is_dflash_config(drafter_cfg, model_configs):
        algorithm = _drafter_algorithm(drafter_cfg)
        is_dspark = algorithm in ("DSPARK", "DSV4_DSPARK") or (
            algorithm not in ("DFLASH", "DSPARK", "DSV4_DSPARK")
            and any(_is_dspark_config(config) for config in model_configs)
        )
        for config in (drafter_cfg, *model_configs):
            layer_ids = _dflash_target_layer_ids_from_config(
                config, algorithm=algorithm
            )
            if layer_ids is not None:
                return layer_ids
        if algorithm == "DSPINE":
            raise ValueError(
                "DSpine requires dflash_config.target_layer_ids from the draft config"
            )
        training = _get_nested(drafter_cfg, ("training",)) or {}
        tv = uses_dflash_tv(algorithm, training)
        if tv:
            ids = dflash_training_layer_ids(training, algorithm)
            if ids:
                return ids
        if target_num_hidden_layers is None:
            return None
        count = _dflash_num_context_layers(
            drafter_cfg,
            model_configs,
            is_dspark=is_dspark,
            is_dflash2=algorithm == "DFLASH2",
            is_lilicorr=algorithm == "LILICORR",
        )
        if tv:
            # Use the model's spacing for shallow targets as well.
            from verl_speco.models.dflash import build_target_layer_ids

            return build_target_layer_ids(count, int(target_num_hidden_layers))
        return _build_dflash_target_layer_ids(count, int(target_num_hidden_layers))

    # EAGLE-1/2 fuse a single (last) target hidden layer, unlike EAGLE-3's
    # low/mid/high triple. The last-layer feature is also what the frozen target
    # head distills from, so collect only the final layer as the single aux. This
    # is resolved before the generic multi-layer config lookup so a stray
    # eagle3-style eagle_aux_hidden_state_layer_ids cannot silently select the
    # wrong (multi-layer) set while the draft fixes num_aux_hidden_states=1.
    if _drafter_algorithm(drafter_cfg) in {"EAGLE1", "EAGLE2"}:
        if target_num_hidden_layers is None:
            return None
        return [int(target_num_hidden_layers) - 1]
    if (_drafter_algorithm(drafter_cfg).strip() or "EAGLE3") == "EAGLE3":
        return _resolve_eagle3_capture(
            drafter_cfg,
            model_configs,
            target_num_hidden_layers,
            capture_impl,
            rollout_engine,
        )
    for config in (drafter_cfg, *model_configs):
        layer_ids = _generic_aux_layer_ids_from_config(config)
        if layer_ids is not None:
            return layer_ids
    if target_num_hidden_layers is None:
        return None
    return _default_eagle3_aux_layer_ids(target_num_hidden_layers)
