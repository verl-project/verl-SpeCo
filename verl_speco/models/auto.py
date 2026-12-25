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
import json
import os
from collections.abc import Mapping

from typing import Union
from transformers import AutoModelForCausalLM as AutoModelForCausalLMBase
from transformers import (
    LlamaConfig,
    PretrainedConfig,
    modeling_utils,
)

from .dflash import DFlashConfig
from .dflash.configuration_dflash import is_dspine_config
from .eagle.llama_eagle import LlamaForCausalLMEagle3
from .rope_config import resolve_rope_config, strip_mrope_config


_EAGLE3_ARCHITECTURE_ALIASES = {
    "LlamaForCausalLMEagle3",
    "Qwen3Eagle3Model",
}

_DSPARK_ARCHITECTURE_ALIASES = {
    "DSparkDraftModel",
    "Qwen3DSparkModel",
}

_DSV4_DSPARK_ARCHITECTURE_ALIASES = {
    "DSV4DSparkDraftModel",
}

_DOMINO_ARCHITECTURE_ALIASES = {
    "DominoDraftModel",
    "Qwen3DominoModel",
}

_DFLASH2_ARCHITECTURE_ALIASES = {
    "DFlash2DraftModel",
    "Qwen3DFlash2Model",
}

_LILICORR_ARCHITECTURE_ALIASES = {
    "LiLiCorrDraftModel",
    "LiLiCorrSpeculator",
}


def _normalize_int_list(value):
    if value is None:
        return None
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.startswith("["):
            value = json.loads(raw)
        else:
            value = [part.strip() for part in raw.split(",") if part.strip()]
    return [int(item) for item in list(value)]


def _first_present_eagle3_layer_ids(config: dict):
    eagle_config = config.get("eagle_config")
    candidates = []
    if isinstance(eagle_config, dict):
        candidates.extend(
            [
                eagle_config.get("target_hidden_layer_ids"),
                eagle_config.get("eagle_aux_hidden_state_layer_ids"),
            ]
        )
    candidates.extend(
        [
            config.get("target_hidden_layer_ids"),
            config.get("eagle_aux_hidden_state_layer_ids"),
            config.get("target_layer_ids"),
        ]
    )
    for candidate in candidates:
        layer_ids = _normalize_int_list(candidate)
        if layer_ids is not None:
            return layer_ids
    return None


def _normalize_eagle3_config_dict(config: dict) -> dict:
    layer_ids = _first_present_eagle3_layer_ids(config)
    if layer_ids is not None:
        configured_count = config.get("num_aux_hidden_states")
        if configured_count is not None and int(configured_count) != len(layer_ids):
            raise ValueError(
                "EAGLE3 num_aux_hidden_states does not match layer ids: "
                f"{configured_count} != {len(layer_ids)}"
            )
        config["num_aux_hidden_states"] = len(layer_ids)
        config["eagle_aux_hidden_state_layer_ids"] = layer_ids
        eagle_config = config.get("eagle_config")
        if not isinstance(eagle_config, dict):
            eagle_config = {}
            config["eagle_config"] = eagle_config
        eagle_config.setdefault("eagle_aux_hidden_state_layer_ids", layer_ids)
        eagle_config.setdefault("target_hidden_layer_ids", layer_ids)
    elif "num_aux_hidden_states" in config:
        config["num_aux_hidden_states"] = int(config["num_aux_hidden_states"])

    config["architectures"] = ["LlamaForCausalLMEagle3"]
    return config


class AutoDraftModel(AutoModelForCausalLMBase):
    @classmethod
    def from_config(cls, config: PretrainedConfig, torch_dtype=None, **config_kwargs):
        """
        This class method takes a configuration object and create its model based on the
        _model_mapping class variable.

        Args:
            config (PretrainedConfig): A configuration object.

        Returns:
            A model instance.
        """
        # get the model class from the
        _model_cls = cls._model_mapping[type(config)]
        model = _model_cls(config, **config_kwargs)

        # Convert model to specified dtype if provided
        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        return model

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike[str]],
        *model_args,
        **kwargs,
    ):
        original_warn = modeling_utils.logger.warning

        def filtered_warning(msg):
            if "embed_tokens.weight" in str(msg) and "initialized" in str(msg):
                return
            original_warn(msg)

        modeling_utils.logger.warning = filtered_warning

        try:
            model = super().from_pretrained(
                pretrained_model_name_or_path, *model_args, **kwargs
            )
        finally:
            modeling_utils.logger.warning = original_warn

        return model


class AutoEagle3DraftModel(AutoDraftModel):
    _model_mapping = {
        LlamaConfig: LlamaForCausalLMEagle3,
    }


def resolve_target_text_config(config):
    """Return the text sub-config for composite VL configs, else *config*."""
    if isinstance(config, Mapping):
        text_config = config.get("text_config")
        if isinstance(text_config, Mapping):
            return text_config
        return config
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        text_config = get_text_config()
        if text_config is not None and text_config is not config:
            return text_config
    text_config = getattr(config, "text_config", None)
    if text_config is not None and (
        isinstance(text_config, Mapping) or hasattr(text_config, "to_dict")
    ):
        return text_config
    return config


def _config_to_dict(config) -> dict:
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"Target config cannot be converted to dict: {type(config)!r}")


def _config_value(config, key: str, default=None):
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _normalize_eagle3_rope_fields(config: dict) -> dict:
    """Pre-resolve raw RoPE fields for LlamaConfig across transformers v4/v5.

    Transformers 4.x injects a default top-level ``rope_theta=10000`` when only
    v5 ``rope_parameters`` are present, and validates nested ``rope_scaling``
    eagerly. Resolve the raw dict first and write a flat representation both
    versions accept.
    """

    strip_mrope_config(config)
    base, scaling = resolve_rope_config(config)
    base = float(base)
    scaling = dict(scaling or {})
    scaling_type = (
        scaling.get("rope_type") or scaling.get("type") or scaling.get("scaling_type")
    )
    scaling_type = (
        str(scaling_type).strip().lower()
        if scaling_type is not None and str(scaling_type).strip()
        else "default"
    )
    for key in ("rope_theta", "rope_parameters", "rope_scaling"):
        config.pop(key, None)
    config["rope_theta"] = base
    if scaling_type == "default":
        config["rope_parameters"] = {
            "rope_type": "default",
            "rope_theta": base,
        }
    else:
        scaling["rope_type"] = scaling_type
        scaling.pop("type", None)
        scaling.pop("scaling_type", None)
        scaling.pop("rope_theta", None)
        config["rope_scaling"] = dict(scaling)
        config["rope_parameters"] = {**scaling, "rope_theta": base}
    return config


def eagle3_draft_config_from_target(
    target_config: PretrainedConfig, target_layer_ids=None
) -> LlamaConfig:
    """Convert a target-model config to the Llama-compatible EAGLE3 config."""
    if not isinstance(target_config, PretrainedConfig):
        raise TypeError(
            "EAGLE3 target config must be a transformers.PretrainedConfig, got "
            f"{type(target_config)!r}"
        )

    source_config = resolve_target_text_config(target_config)
    config = _config_to_dict(source_config)
    # The draft is text-only and receives 2-D position ids. A copied VL mRoPE
    # config would select LlamaMutiRotaryEmbedding and expect 3-D positions.
    strip_mrope_config(config)
    config.pop("text_config", None)
    config.pop("vision_config", None)
    # The EAGLE3 draft is a single decoder layer; target layer-type layouts are
    # not applicable and would fail LlamaConfig's layer_types validation.
    config.pop("layer_types", None)
    # These describe a draft, not the target's text backbone. Inheriting
    # nested layer IDs would override the trainer's explicit selection.
    for key in (
        "eagle_config",
        "target_hidden_layer_ids",
        "target_layer_ids",
        "eagle_aux_hidden_state_layer_ids",
        "num_aux_hidden_states",
        "use_aux_hidden_state",
        "norm_output",
        "norm_before_fc",
        "fc_norm",
        "use_aux_norm",
    ):
        config.pop(key, None)
    target_hidden_size = _config_value(source_config, "hidden_size")
    if target_hidden_size is None:
        target_hidden_size = getattr(target_config, "hidden_size", None)
    if target_hidden_size is None:
        raise ValueError("Cannot resolve target hidden_size for EAGLE3 draft")
    config.update(
        {
            "architectures": ["LlamaForCausalLMEagle3"],
            "model_type": "llama",
            "num_hidden_layers": 1,
            "pretraining_tp": int(config.get("pretraining_tp") or 1),
            "target_hidden_size": int(target_hidden_size),
            "tie_word_embeddings": False,
        }
    )
    if target_layer_ids is not None:
        layer_ids = _normalize_int_list(target_layer_ids)
        if not layer_ids:
            raise ValueError("EAGLE3 target_layer_ids must not be empty")
        config["target_hidden_layer_ids"] = layer_ids
        config["eagle_aux_hidden_state_layer_ids"] = layer_ids

    _normalize_eagle3_rope_fields(config)
    return LlamaConfig.from_dict(_normalize_eagle3_config_dict(config))


class AutoDraftModelConfig:
    _config_mapping = {
        "LlamaForCausalLMEagle3": LlamaConfig,
        "Qwen3Eagle3Model": LlamaConfig,
        "DFlashDraftModel": DFlashConfig,
    }

    @classmethod
    def from_file(cls, config_path: str):
        """
        This class method takes a configuration file path and create its configuration object based on the
        _config_mapping class variable.

        Args:
            config_path (str): A path to a configuration file.

        Returns:
            A configuration object.
        """
        with open(config_path, "r") as f:
            config = json.load(f)

        if "tie_word_embeddings" in config:
            print("Set draft model tie_word_embeddings to False")
            config["tie_word_embeddings"] = False

        # check for architectures
        architectures = config.get("architectures", None)

        if architectures is None:
            raise ValueError("No architectures found in the config file")

        if len(architectures) != 1:
            raise ValueError("Only one architecture is supported")

        architecture = architectures[0]
        if is_dspine_config(config):
            from .dspine import DSpineConfig

            return DSpineConfig.from_dict(config)

        if (
            architecture not in cls._config_mapping
            and architecture not in _DSPARK_ARCHITECTURE_ALIASES
            and architecture not in _DSV4_DSPARK_ARCHITECTURE_ALIASES
            and architecture not in _DOMINO_ARCHITECTURE_ALIASES
            and architecture not in _DFLASH2_ARCHITECTURE_ALIASES
            and architecture not in _LILICORR_ARCHITECTURE_ALIASES
        ):
            raise ValueError(f"Architecture {architecture} not supported")

        config_class = cls._config_mapping.get(architecture)
        if architecture == "DFlashDraftModel":
            config["model_type"] = DFlashConfig.model_type
            config["architectures"] = ["DFlashDraftModel"]
        elif architecture in _DSPARK_ARCHITECTURE_ALIASES:
            from .dspark import DSparkConfig

            return DSparkConfig.from_dspark_dict(config)
        elif architecture in _DSV4_DSPARK_ARCHITECTURE_ALIASES:
            from .dsv4_dspark import DSV4DSparkConfig

            return DSV4DSparkConfig.from_dsv4_dspark_dict(config)
        elif architecture in _DOMINO_ARCHITECTURE_ALIASES:
            from .domino import DominoConfig

            config_class = DominoConfig
            config["model_type"] = DominoConfig.model_type
            config["architectures"] = ["DominoDraftModel"]
            config.setdefault("projector_type", "domino")
        elif architecture in _DFLASH2_ARCHITECTURE_ALIASES:
            from .dflash2 import DFlash2Config

            config_class = DFlash2Config
            # Upstream z-lab checkpoints nest the DFlash2 knobs under
            # ``dflash_config``; lift them so they survive ``from_dict``.
            nested = config.get("dflash_config") or {}
            for key, value in nested.items():
                config.setdefault(key, value)
            config["model_type"] = DFlash2Config.model_type
            config["architectures"] = ["DFlash2DraftModel"]
        elif architecture in _EAGLE3_ARCHITECTURE_ALIASES:
            config = _normalize_eagle3_config_dict(config)
            config = _normalize_eagle3_rope_fields(config)
        elif architecture in _LILICORR_ARCHITECTURE_ALIASES:
            from .lilicorr import LiLiCorrConfig

            config_class = LiLiCorrConfig
            nested = config.get("dflash_config") or {}
            for key, value in nested.items():
                config.setdefault(key, value)
            config["model_type"] = LiLiCorrConfig.model_type
            config["architectures"] = ["LiLiCorrDraftModel"]

        if config_class is None:
            raise ValueError(f"Architecture {architecture} not supported")
        return config_class.from_dict(config)
