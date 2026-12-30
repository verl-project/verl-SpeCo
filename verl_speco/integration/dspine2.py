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
"""Qwen4 DSpine2 b8 checkpoint and target metadata (no Transformers import)."""

import json
from pathlib import Path
from typing import Any

from verl_speco.producer.target_config import resolve_num_hidden_layers_from_config

BLOCK_SIZE = 8
NUM_PROPOSALS = BLOCK_SIZE - 1
TARGET_LAYERS = (19, 23, 27, 31, 35)
QSA_LAYERS = (23, 27, 31, 35, 39)
GDN_MAP = (None, None, 34, 34, 38)
GDN_MODES = ("none", "none", "readonly", "inblock_wy", "inblock_wy")


def is_minimal_spine_config(config: dict[str, Any]) -> bool:
    """Return whether *config* uses the current drafter-new DSpine2 layout."""
    spec = config.get("dspine2_config", {})
    return bool(
        spec.get("qsp_minimal_spine")
        and "qsp_hop_layers" in spec
        and "qsp_num_clusters" not in spec
        and spec.get("clsm_gate_mode") == "static"
    )


def read_config(path: Path) -> dict[str, Any]:
    file = path / "config.json"
    if not file.is_file():
        raise ValueError(f"DSPINE2 checkpoint is missing config.json at {path}")
    config = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid DSPINE2 config.json at {path}")
    return config


def validate_draft_config(config: dict[str, Any]) -> None:
    spec = config.get("dspine2_config")
    if (
        config.get("architectures") != ["Qwen4DSpine2DraftModel"]
        or not isinstance(spec, dict)
        or spec.get("version", 2) != 2
    ):
        raise ValueError("Expected a Qwen4DSpine2DraftModel v2 checkpoint")
    expected = {
        "block_size": BLOCK_SIZE,
        "num_proposals": NUM_PROPOSALS,
        "target_layer_ids": list(TARGET_LAYERS),
        "qsa_target_layers": list(QSA_LAYERS),
        "gdn_layer_map": list(GDN_MAP),
        "gdn_modes": list(GDN_MODES),
        "num_target_layers": 40,
        "num_hidden_layers": 5,
        "aux_hidden_state": "hc_mix",
        "enable_qsp_bridge": True,
        "enable_clsm_gdn": True,
        "qsp_enable_tail_innovation": True,
        "tail_mode": "causal_dual",
    }
    for section in (config, config.get("dflash_config", {}), spec):
        if not isinstance(section, dict):
            raise ValueError("Invalid DSPINE2 checkpoint section")
        for key, value in expected.items():
            if key in section and section[key] != value:
                raise ValueError(f"DSPINE2 b8 requires {key}={value!r}")
    if is_minimal_spine_config(config):
        if spec.get("qsp_hop_layers") != [3, 4]:
            raise ValueError("Current DSpine2 minimal spine requires qsp_hop_layers=[3, 4]")
        if spec.get("qsp_top_m") != 16:
            raise ValueError("Current DSpine2 minimal spine requires qsp_top_m=16")
        if spec.get("qsp_inject_pos") != "pre_mlp":
            raise ValueError("Current DSpine2 minimal spine requires qsp_inject_pos='pre_mlp'")
        if spec.get("tail_use_self_attn", True):
            raise ValueError("Current drafter-new checkpoint requires tail_use_self_attn=false")
    elif "qsp_minimal_spine" in spec:
        raise ValueError(
            "Unsupported DSpine2 qsp_minimal_spine layout. Use the current drafter-new checkpoint."
        )


def validate_target_config(target: dict, draft: dict) -> None:
    """Check the actual ordered QSA/GDN sources, including shifted tap positions."""
    text = target.get("text_config", target)
    if not isinstance(text, dict) or target.get("model_type") not in {
        "qwen4",
        "qwen4_moe",
        "qwen4_exp",
    }:
        raise ValueError("DSPINE2 requires a Qwen4 target")
    if resolve_num_hidden_layers_from_config(target) != 40:
        raise ValueError("DSPINE2 requires 40 text layers")
    for key in ("hidden_size", "vocab_size"):
        if key not in draft or text.get(key) != draft[key]:
            raise ValueError(f"DSPINE2 target mismatch for {key}")
    layers = text.get("layer_types")
    if not isinstance(layers, list) or len(layers) != 40:
        raise ValueError("DSPINE2 requires a complete target layer_types list")
    for idx in QSA_LAYERS:
        if layers[idx] != "full_attention":
            raise ValueError(f"DSPINE2 requires QSA at layer {idx}")
    taps = {i + 1 for i in TARGET_LAYERS} | {i for i in GDN_MAP if i is not None}
    for idx in taps:
        if layers[idx] != "linear_attention":
            raise ValueError(f"DSPINE2 requires linear attention at layer {idx}")


def validate_local_pair(drafter, target_path):
    """Check local model geometry before launching workers. Engines resolve Hub IDs."""
    validate_dspine2(drafter)
    source = Path(drafter["model_path"])
    if target_path and source.is_dir() and Path(target_path).is_dir():
        validate_target_config(read_config(Path(target_path)), read_config(source))


def validate_dspine2(drafter: dict[str, Any]) -> int:
    """SpeCo counts the anchor in the verification block on both engines."""
    if drafter.get("enable_drafter_training"):
        raise ValueError("DSPINE2 rollout requires enable_drafter_training=false")
    path = drafter.get("model_path")
    if not path:
        raise ValueError("DSPINE2 requires drafter.model_path")
    verify = (drafter.get("rollout") or {}).get("spec_verify_tokens")
    if verify is not None and str(verify) != str(BLOCK_SIZE):
        raise ValueError(
            f"DSPINE2 requires drafter.rollout.spec_verify_tokens={BLOCK_SIZE}, got {verify}"
        )
    # Remote HF IDs are resolved by the engine on the rollout worker.
    directory = Path(path)
    if directory.exists() or directory.is_absolute() or str(path).startswith("."):
        validate_draft_config(read_config(directory))
    return BLOCK_SIZE
