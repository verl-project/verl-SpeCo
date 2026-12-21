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
"""vLLM 0.26.0 co-training & import-only model registration contracts for DFlare."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from verl_speco.integration import vllm_runtime
from verl_speco.integration.vllm_dflare_model import (
    DFLARE_STACKED_PARAM_MAPPINGS,
    DFLARE_VLLM_ARCHITECTURES,
    register_dflare_vllm_models,
)
from verl_speco.integration.vllm_runtime import (
    _draft_fused_param_candidates,
    _normalize_dflare_runtime_aliases,
    _validate_vllm_dflash_drafter_config,
    build_vllm_speculative_config_from_drafter,
    patch_vllm_dflash_draft_load_config,
)

_DFLARE_CONFIG = {
    "architectures": ["DFlareDraftModel"],
    "model_type": "qwen3",
    "num_hidden_layers": 7,
    "dflash_config": {
        "block_size": 16,
        "mask_token_id": 151669,
        "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29, 33],
        "num_context_layers": 9,
        "use_heterogeneous_kv": True,
        "use_fusion_softmax": True,
    },
}


def _write_drafter(tmp_path, config, name="dflare-drafter"):
    model_path = tmp_path / name
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return model_path


def _drafter(model_path, **overrides):
    config = {
        "enable": True,
        "enable_drafter_training": True,
        "speculative_algorithm": "DFLARE",
        "model_path": str(model_path),
        "rollout": {"spec_steps": 1, "spec_verify_tokens": 15},
        "training": {"dflare_block_size": 16},
        "vllm": {},
    }
    config.update(overrides)
    return config


def test_dflare_speculative_config_routes_to_dflash_and_sets_draft_load_config(
    tmp_path,
) -> None:
    model_path = _write_drafter(tmp_path, _DFLARE_CONFIG)
    spec_cfg = build_vllm_speculative_config_from_drafter(_drafter(model_path))

    assert spec_cfg == {
        "draft_load_config": {"load_format": "auto"},
        "draft_sample_method": "greedy",
        "method": "dflash",
        "model": str(model_path),
        "num_speculative_tokens": 15,
    }


def test_dflare_rejects_plain_dflash_checkpoint_and_oversized_verify_tokens(
    tmp_path,
) -> None:
    plain_path = _write_drafter(
        tmp_path,
        {
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "dflash_config": {"target_layer_ids": [1, 9, 17, 25, 33]},
        },
        name="plain-dflash",
    )
    with pytest.raises(ValueError, match="DFlareDraftModel"):
        _validate_vllm_dflash_drafter_config(plain_path, algorithm="DFLARE")

    dflare_path = _write_drafter(tmp_path, _DFLARE_CONFIG)
    with pytest.raises(ValueError, match="spec_verify_tokens"):
        build_vllm_speculative_config_from_drafter(
            _drafter(dflare_path, rollout={"spec_steps": 1, "spec_verify_tokens": 16})
        )


def test_dflare_fused_param_candidates_and_weights_mapper_trailing_dots() -> None:
    # Target projections map to kv_proj_target shards 0/1 and never collide with qkv_proj.
    k_target = _draft_fused_param_candidates("layers.0.self_attn.k_proj_target.weight")
    v_target = _draft_fused_param_candidates("layers.0.self_attn.v_proj_target.weight")
    k_draft = _draft_fused_param_candidates("layers.0.self_attn.k_proj.weight")

    assert ("model.layers.0.self_attn.kv_proj_target.weight", 0) in k_target
    assert ("model.layers.0.self_attn.kv_proj_target.weight", 1) in v_target
    assert not any("qkv_proj" in name for name, _ in k_target)
    assert ("model.layers.0.self_attn.qkv_proj.weight", "k") in k_draft
    assert not any("kv_proj_target" in name for name, _ in k_draft)

    # WeightsMapper keys all carry trailing dots so .k_proj. never matches .k_proj_target.
    for key in DFLARE_STACKED_PARAM_MAPPINGS:
        assert key.endswith("."), f"Expected trailing dot on {key!r}"
    assert DFLARE_STACKED_PARAM_MAPPINGS[".k_proj_target."] == (".kv_proj_target.", 0)
    assert DFLARE_STACKED_PARAM_MAPPINGS[".v_proj_target."] == (".kv_proj_target.", 1)


def test_dflare_model_registry_registers_both_canonical_and_eagle_prefixed_names() -> None:
    registered: dict[str, str] = {}

    class FakeRegistry:
        models = registered

        @staticmethod
        def register_model(arch: str, target: str) -> None:
            registered[arch] = target

    assert register_dflare_vllm_models(FakeRegistry) is True
    for arch in DFLARE_VLLM_ARCHITECTURES:
        assert arch in registered
        assert registered[arch] == (
            "verl_speco.integration.vllm_dflare_model:DFlareQwen3ForCausalLM"
        )


def test_dflare_runtime_alias_mirroring() -> None:
    cfg = {
        "architectures": ["DFlashDFlareDraftModel"],
        "block_size": 16,
        "use_heterogeneous_kv": True,
        "use_fusion_softmax": True,
        "mask_token_id": 151669,
        "num_context_layers": 9,
    }
    assert _normalize_dflare_runtime_aliases(cfg) is True
    assert cfg["dflash_config"]["block_size"] == 16
    assert cfg["dflash_config"]["use_heterogeneous_kv"] is True
    assert cfg["dflash_config"]["num_context_layers"] == 9


def test_patch_vllm_dflash_draft_load_config_swaps_and_restores_load_config() -> None:
    observed_load_formats = []

    def fake_load_dflash_model(target_model, vllm_config):
        del target_model
        observed_load_formats.append(vllm_config.load_config.load_format)
        return "loaded_draft"

    utils_mod = SimpleNamespace(load_dflash_model=fake_load_dflash_model)
    spec_mod = SimpleNamespace(load_dflash_model=fake_load_dflash_model)

    assert patch_vllm_dflash_draft_load_config(utils_mod, spec_mod) is True
    assert utils_mod.load_dflash_model is spec_mod.load_dflash_model

    target_load_cfg = SimpleNamespace(load_format="dummy")
    draft_load_cfg = SimpleNamespace(load_format="auto")
    vllm_cfg = SimpleNamespace(
        load_config=target_load_cfg,
        speculative_config=SimpleNamespace(draft_load_config=draft_load_cfg),
    )

    result = spec_mod.load_dflash_model("target", vllm_cfg)
    assert result == "loaded_draft"
    assert observed_load_formats == ["auto"]
    # Target load_config is restored afterwards.
    assert vllm_cfg.load_config is target_load_cfg


def test_fuse_dflare_hidden_states_matches_reference_and_tracks_live_updates() -> None:
    torch = pytest.importorskip("torch")
    from verl_speco.integration.vllm_dflare_model import fuse_dflare_hidden_states

    torch.manual_seed(11)
    n, num_target, num_layers, hidden = 12, 9, 7, 32
    raw = torch.randn(n, num_target * hidden)
    weights = torch.nn.Parameter(torch.randn(num_layers, num_target))

    fused = fuse_dflare_hidden_states(raw, weights, use_fusion_softmax=True)
    assert fused.shape == (num_layers, n, hidden)

    probs = torch.softmax(weights.float(), dim=-1)
    ref = torch.einsum(
        "dt,nth->dnh", probs, raw.view(n, num_target, hidden)
    )
    assert torch.allclose(fused, ref, atol=1e-5, rtol=1e-5)

    # In-place weight update (as in online hot publishing) takes effect immediately.
    with torch.no_grad():
        weights.data.zero_()
        weights.data[:, 3] = 100.0
    fused_after = fuse_dflare_hidden_states(raw, weights, use_fusion_softmax=True)
    expected_layer3 = raw.view(n, num_target, hidden)[:, 3, :]
    for d in range(num_layers):
        assert torch.allclose(fused_after[d], expected_layer3, atol=1e-4)


def test_speco_draft_method_fallback_recognizes_dflare_model_class() -> None:
    class DFlareQwen3ForCausalLM:
        pass

    ext = object.__new__(vllm_runtime.SpecoVLLMColocateWorkerExtension)
    ext._speco_resolve_draft_proposer = lambda: SimpleNamespace(
        speculative_config=SimpleNamespace(method="")
    )
    ext._speco_resolve_draft_model = lambda: (DFlareQwen3ForCausalLM(), None)
    assert ext._speco_draft_method() == "dflash"
    assert ext._speco_is_dflash_draft() is True
