# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""Contract tests for Tencent's current drafter-new DSpine2 export."""

import json
import os
from pathlib import Path

import pytest
from safetensors import safe_open

from verl_speco.integration.dspine2 import (
    is_minimal_spine_config,
    validate_draft_config,
)


_DEFAULT_ROOT = Path(r"D:\05_read\0502_dspine2\drafter-new")


def _root():
    value = os.environ.get("DSPINE2_NEW_DRAFTER_ROOT")
    return Path(value) if value else _DEFAULT_ROOT


def _checkpoint():
    root = _root()
    config = root / "config.json"
    weights = root / "model.safetensors"
    if not config.is_file() or not weights.is_file():
        pytest.skip(f"drafter-new checkpoint is unavailable at {root}")
    return root, json.loads(config.read_text(encoding="utf-8")), weights


def test_drafter_new_config_is_current_minimal_spine():
    _, config, _ = _checkpoint()
    validate_draft_config(config)
    assert is_minimal_spine_config(config)
    spec = config["dspine2_config"]
    assert spec["qsp_hop_layers"] == [3, 4]
    assert spec["qsp_top_m"] == 16
    assert spec["tail_use_self_attn"] is False


def test_drafter_new_key_shape_contract():
    _, config, weights = _checkpoint()
    spec = config["dspine2_config"]
    with safe_open(weights, framework="pt") as source:
        keys = set(source.keys())
        assert len(keys) == 181
        assert "bridge.core_ids" in keys
        assert source.get_tensor("bridge.core_ids").shape == (spec["qsp_core_k"],)
        assert source.get_tensor("bridge.raw_inv_temp").shape == (2,)
        assert source.get_tensor("bridge.write_scales").shape == (2,)
        assert "tail_corrector.pfx_q.weight" not in keys
        assert source.get_tensor("tail_corrector.gate_proj.weight").shape == (
            spec["tail_intermediate_size"],
            2 * config["hidden_size"],
        )
        # Every replayed layer has the exact static gate or the matching GDN
        # state required by its source layer map.
        for layer in range(5):
            prefix = f"layers.{layer}."
            assert prefix + "qsa_reader.q_proj.weight" in keys
            if layer >= 2:
                assert prefix + "clsm_gate.base_scale" in keys
            if layer in (2, 3, 4):
                assert prefix + "gdn_reader.q_proj.weight" in keys


@pytest.mark.skipif(
    os.environ.get("DSPINE2_LOAD_REAL_CHECKPOINT") != "1",
    reason="Set DSPINE2_LOAD_REAL_CHECKPOINT=1 for the multi-GB strict loader test",
)
def test_drafter_new_strict_model_load():
    _, config, weights = _checkpoint()
    from safetensors.torch import load_file

    from verl_speco.models.dspine2.backbone import DSpine2Full

    model = DSpine2Full(config)
    state = load_file(weights)
    model.bridge.install_tables({"core_ids": state["bridge.core_ids"]}, config)
    model.load_state_dict(state, strict=True)


def test_legacy_dspine_checkpoint_is_rejected():
    legacy = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "hidden_size": 2048,
        "vocab_size": 248320,
        "dspine2_config": {
            "version": 2,
            "block_size": 8,
            "num_proposals": 7,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "qsa_target_layers": [23, 27, 31, 35, 39],
            "gdn_layer_map": [None, None, 34, 34, 38],
            "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
            "num_target_layers": 40,
            "num_hidden_layers": 5,
            "aux_hidden_state": "hc_mix",
            "enable_qsp_bridge": True,
            "enable_clsm_gdn": True,
            "qsp_enable_tail_innovation": True,
            "tail_mode": "causal_dual",
            "clsm_use_sink_gate": True,
        },
    }
    validate_draft_config(legacy)
    legacy["dspine2_config"]["qsp_minimal_spine"] = True
    legacy["dspine2_config"]["clsm_gate_mode"] = "dynamic"
    with pytest.raises(ValueError, match="qsp_minimal_spine"):
        validate_draft_config(legacy)
