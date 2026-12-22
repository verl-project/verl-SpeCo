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
"""Qwen4 DSpine2 fixed-draft rollout contracts."""

import dataclasses
import json
from unittest.mock import Mock

import pytest

from verl_speco.integration import sglang_runtime as runtime


@pytest.fixture
def draft(tmp_path):
    checkpoint = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "block_size": 8,
        "dflash_config": {"block_size": 8},
        "dspine2_config": {"num_proposals": 7, "block_size": 8},
    }
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    return {
        "enable": True,
        "enable_drafter_training": False,
        "model_path": str(tmp_path),
        "speculative_algorithm": "DSPINE2",
        "rollout": {"spec_verify_tokens": 8, "spec_steps": 3, "spec_topk": 1},
    }


def test_scheduler_uses_dspine2_plugin(monkeypatch, draft):
    @dataclasses.dataclass
    class Args:
        speculative_algorithm: str = ""
        speculative_draft_model_path: str = ""
        speculative_num_draft_tokens: int = 0
        speculative_num_steps: int = 0
        speculative_eagle_topk: int = 0
        mamba_radix_cache_strategy: str = ""
        enable_return_hidden_states: bool = True

    monkeypatch.setattr(runtime, "_load_env_drafter_config", lambda: draft)
    args = Args()
    runtime._apply_drafter_config_at_scheduler_boundary(args)
    assert args == Args("DSPINE2", draft["model_path"], 8, 1, 1, "extra_buffer", False)


def test_inconsistent_block(draft):
    draft["rollout"]["spec_verify_tokens"] = 7
    with pytest.raises(ValueError, match="spec_verify_tokens=8"):
        runtime._server_args_overrides_from_drafter(draft, set())


@pytest.mark.parametrize(
    "config",
    [
        {"architectures": ["DFlash2DraftModel"]},
        {"dspine2_config": {"num_proposals": 8, "block_size": 8}},
        {"dspine2_config": {"block_size": 8}, "dflash_config": {"block_size": 7}},
        {"dspine2_config": {"target_layer_ids": [18, 22, 26, 30, 34]}},
        {"dspine2_config": {"qsa_target_layers": [19, 23, 27, 31, 35]}},
        {"dspine2_config": {"gdn_layer_map": [None, None, 33, 33, 37]}},
        {
            "dspine2_config": {},
            "dflash_config": {"target_layer_ids": [20, 24, 28, 32, 36]},
        },
        {"dspine2_config": {}, "aux_hidden_state": "block_input"},
    ],
)
def test_bad_checkpoint(tmp_path, draft, config):
    config.setdefault("architectures", ["Qwen4DSpine2DraftModel"])
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="DSpine2|DSPINE2"):
        runtime._server_args_overrides_from_drafter(draft, set())


def test_remote_draft(draft):
    draft.update(model_path="tencent/Qwen4-35B-A3B-DSpine2-b8", rollout={})
    key = "speculative_num_draft_tokens"
    assert runtime._server_args_overrides_from_drafter(draft, {key}) == {key: 8}


def test_unsupported_modes(draft, monkeypatch):
    from verl_speco.integration.vllm_runtime import _speculative_method_from_drafter

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    with pytest.raises(ValueError, match="VLLM_USE_V2_MODEL_RUNNER"):
        _speculative_method_from_drafter(draft)
    draft["enable_drafter_training"] = True
    with pytest.raises(ValueError, match="enable_drafter_training=false"):
        runtime._server_args_overrides_from_drafter(draft, set())


def test_target_sync_skips_dspine2():
    model = type("Qwen4DSpine2DraftModel", (), {"load_weights": Mock()})()
    runtime.speco_sglang_target_weight_loader(model, [("weight", None)])
    model.load_weights.assert_not_called()


def test_experimental_mrv2(draft, monkeypatch):
    from verl_speco.integration.vllm_runtime import (
        build_vllm_speculative_config_from_drafter as build,
    )

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "npu")
    assert build(draft) == {
        "method": "dspine2",
        "model": draft["model_path"],
        "num_speculative_tokens": 7,
        "enforce_eager": True,
        "draft_sample_method": "greedy",
        "draft_load_config": {"load_format": "auto"},
    }
    for key, value in [
        ("method", "dflash"),
        ("num_speculative_tokens", 8),
        ("enforce_eager", False),
        ("draft_sample_method", "probabilistic"),
    ]:
        draft["vllm"] = {"speculative_config_overrides": {key: value}}
        with pytest.raises(ValueError, match=key):
            build(draft)


def test_missing_plugin(monkeypatch, draft):
    monkeypatch.setattr(runtime, "_load_env_drafter_config", lambda: draft)
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **kwargs: [])
    with pytest.raises(RuntimeError, match="sglang-dspine"):
        runtime.install_sglang_server_actor_runtime()


def test_mrv2_engine_override_cannot_replace_draft(monkeypatch, draft):
    from verl_speco.integration import vllm_runtime

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: draft)
    rollout = {"engine_kwargs": {"vllm": {"speculative_config": {"model": "wrong"}}}}
    with pytest.raises(ValueError, match="DSPINE2 requires model"):
        vllm_runtime._ensure_vllm_drafter_speculative_config_from_env(rollout)


def test_tencent_reference_layout(monkeypatch):
    """Exercise Tencent's config reader without importing CUDA or SGLang."""
    import os
    import runpy
    from pathlib import Path
    from types import SimpleNamespace

    if not (root := os.environ.get("DSPINE2_REFERENCE_ROOT")):
        pytest.skip(
            "Set DSPINE2_REFERENCE_ROOT to the trusted local reference checkout"
        )
    root = Path(root)
    plugin = runpy.run_path(str(root / "DSpine/sglang_dspine/qwen4/config.py"))
    path = root / "drafter"
    assert plugin["server_args_uses_qwen4_dspine2"](
        SimpleNamespace(speculative_draft_model_path=str(path))
    )
    checkpoint = json.loads((path / "config.json").read_text(encoding="utf-8"))
    spec = plugin["Qwen4DSpine2Config"].from_hf_config(SimpleNamespace(**checkpoint))
    target = json.loads((root / "target/config.json").read_text(encoding="utf-8"))[
        "text_config"
    ]
    from verl_speco.integration.dspine2 import validate_local_pair

    validate_local_pair({"model_path": str(path)}, root / "target")
    assert (spec.hidden_size, spec.vocab_size) == (
        target["hidden_size"],
        target["vocab_size"],
    )
    assert all(
        target["layer_types"][i] == "full_attention" for i in spec.qsa_target_layers
    )
    assert all(
        target["layer_types"][i] == "linear_attention"
        for i in spec.gdn_layer_map
        if i is not None
    )

    from verl_speco.integration.vllm_runtime import (
        build_vllm_speculative_config_from_drafter,
    )

    cfg = dict(
        enable=True,
        model_path=str(path),
        speculative_algorithm="DSPINE2",
        rollout={"spec_verify_tokens": 8},
    )
    key = "speculative_num_draft_tokens"
    assert (
        runtime._server_args_overrides_from_drafter(cfg, {key})[key] == spec.block_size
    )
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    assert (
        build_vllm_speculative_config_from_drafter(cfg)["num_speculative_tokens"]
        == spec.num_proposals
    )
