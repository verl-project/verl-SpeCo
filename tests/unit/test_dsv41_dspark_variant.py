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
"""CPU tests for the DeepSeek-V4.1 DSpark variant (delayed mHC backbone).

The variant shares the ``DSV4_DSPARK`` algorithm/model type with DeepSeek-V4;
these tests pin the V4.1-specific behaviour (config detection/defaults, the
absence of a learned ``hc_head``, and the released-key remapping) without
touching the V4 path.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

dsv4_models = pytest.importorskip("verl_speco.models.dsv4_dspark")
dsv4_weights = pytest.importorskip("verl_speco.models.dsv4_dspark.weights")
dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
dsv4_backend = pytest.importorskip("verl_speco.backends.dsv4_dspark_trainer_backend")

DSV4DSparkConfig = dsv4_models.DSV4DSparkConfig
DSV4DSparkDraftModel = dsv4_models.DSV4DSparkDraftModel
DSparkTrainingModel = dspark_backend.DSparkTrainingModel
DSV4DSparkTrainerBackend = dsv4_backend.DSV4DSparkTrainerBackend
map_released_key = dsv4_weights.map_released_key


def _released_v41_config() -> dict:
    """A trimmed DeepSeek-V4.1-Flash released config (nested text_config)."""
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 2304,
            "num_attention_heads": 64,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "rms_norm_eps": 1e-20,
            "vocab_size": 129280,
            "max_position_embeddings": 1048576,
            "num_nextn_predict_layers": 3,
            "dspark_block_size": 5,
            "dspark_noise_token_id": 128799,
            "dspark_target_layer_ids": [37, 38, 39],
            "dspark_markov_rank": 256,
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": 3,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "sliding_window": 128,
            "rope_theta": 10000,
            "rope_scaling": {
                "type": "yarn",
                "factor": 16,
                "original_max_position_embeddings": 65536,
                "beta_fast": 32,
                "beta_slow": 1,
            },
            "scoring_func": "sqrtsoftplus",
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
        },
        "vision_config": {"model_type": "deepseek_v41_vision"},
    }


def _released_v4_config() -> dict:
    return {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "hidden_size": 4096,
        "num_hidden_layers": 43,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1024,
        "rms_norm_eps": 1e-6,
        "vocab_size": 129280,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [40, 41, 42],
        "dspark_markov_rank": 256,
        "hc_mult": 4,
    }


def _tiny_v41_config(**overrides) -> DSV4DSparkConfig:
    base = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        target_hidden_size=64,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[5, 6],
        mask_token_id=127,
        block_size=4,
        num_anchors=2,
        markov_rank=8,
        markov_head_type="vanilla",
        dsv4_num_heads=4,
        dsv4_head_dim=16,
        dsv4_rope_head_dim=8,
        dsv4_q_lora_rank=16,
        dsv4_o_lora_rank=16,
        dsv4_o_groups=2,
        dsv4_rope_theta=10000.0,
        dsv4_rope_factor=16.0,
        dsv4_original_seq_len=65536,
        dsv4_beta_fast=32.0,
        dsv4_beta_slow=1.0,
        dsv4_n_routed_experts=4,
        dsv4_n_shared_experts=1,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=32,
        dsv4_score_func="sqrtsoftplus",
        dsv4_route_scale=1.5,
        dsv4_swiglu_limit=10.0,
        dsv4_hc_mult=2,
        dsv4_hc_sinkhorn_iters=4,
        dsv4_hc_eps=1e-6,
    )
    base.update(overrides)
    return DSV4DSparkConfig(**base)


# --------------------------------------------------------------------------- #
# Config detection / defaults
# --------------------------------------------------------------------------- #


def test_v41_released_config_is_detected_and_flattened():
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(_released_v41_config())

    assert config.model_type == "dsv4_dspark"
    assert config.dsv4_dspark_variant == "v41"
    assert config.is_v41 is True
    # Flattened from text_config.
    assert config.hidden_size == 5120
    assert config.rms_norm_eps == 1e-20
    assert config.vocab_size == 129280
    # Draft hyperparameters (note the narrower draft MoE vs. the 384-expert target).
    assert config.dsv4_n_routed_experts == 128
    assert config.dsv4_n_activated_experts == 3
    assert config.dsv4_moe_inter_dim == 2304
    assert config.dsv4_q_lora_rank == 1280
    assert config.dsv4_o_lora_rank == 1024
    assert config.dsv4_head_dim == 512
    # Draft section.
    assert config.target_layer_ids == [37, 38, 39]
    assert config.block_size == 5
    assert config.markov_rank == 256
    assert config.mask_token_id == 128799
    assert config.dsv4_hc_mult == 4
    # DeepSeek-V4.1's draft layers are pure sliding-window (window 128) and use
    # PLAIN RoPE (factor=1), not the target's YaRN(factor=16). The RoPE table is
    # sized by the checkpoint's original_max_position_embeddings, NOT the 1M
    # context (which would materialise a ~256 MiB table).
    assert config.dsv4_rope_factor == 1.0
    assert config.dsv4_original_seq_len == 65536
    assert config.use_sliding_window is True
    assert config.sliding_window == 128
    # A nested text_config must not leak into the loaded config.
    assert not hasattr(config, "text_config")
    # The drafter config must not inherit the target's serving architectures
    # (M1): save_pretrained / Auto* dispatch would otherwise route a drafter
    # checkpoint to the target class.
    assert config.architectures == ["DSV4DSparkDraftModel"]
    # The target's per-layer attention types (40 mixed sliding/full entries)
    # are meaningless for a 3-layer draft and break the
    # ``len(layer_types) == num_hidden_layers`` contract once the trainer
    # rewrites the draft depth (L3): the single global window must apply.
    assert getattr(config, "layer_types", None) is None


def test_v4_released_config_stays_v4():
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(_released_v4_config())

    assert config.dsv4_dspark_variant == "v4"
    assert config.is_v41 is False
    # V4 backbone defaults are unchanged.
    assert config.dsv4_n_routed_experts == 256
    assert config.dsv4_n_activated_experts == 6
    assert config.dsv4_moe_inter_dim == 2048
    assert config.dsv4_q_lora_rank == 1024
    assert config.target_layer_ids == [40, 41, 42]
    # V4 keeps the sink-attention / YaRN defaults (sliding window forced off).
    assert config.dsv4_rope_factor == 16.0
    assert config.use_sliding_window is False
    assert config.sliding_window is None
    dumped = config.to_dict()
    assert dumped["use_sliding_window"] is False
    assert dumped["sliding_window"] is None


def test_v4_import_and_export_clear_target_sliding_window(tmp_path):
    released = _released_v4_config()
    released.update(
        {
            "sliding_window": 128,
            "use_sliding_window": True,
            "layer_types": ["sliding_attention"] * released["num_hidden_layers"],
        }
    )
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(released)
    assert config.use_sliding_window is False
    assert config.sliding_window is None

    dumped = config.to_dict()
    assert dumped["use_sliding_window"] is False
    assert dumped["sliding_window"] is None
    assert "layer_types" not in dumped

    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert saved["use_sliding_window"] is False
    assert saved["sliding_window"] is None
    assert "layer_types" not in saved

    # Direct construction must not let an inherited target option re-enable SWA.
    direct = DSV4DSparkConfig.from_dict(
        {
            **released,
            "model_type": "dsv4_dspark",
            "dsv4_dspark_variant": "v4",
            "architectures": ["DSV4DSparkDraftModel"],
        }
    )
    assert direct.use_sliding_window is False
    assert direct.sliding_window is None
    assert direct.to_dict()["use_sliding_window"] is False
    assert direct.to_dict()["sliding_window"] is None


def test_explicit_variant_overrides_autodetect():
    released = _released_v41_config()
    released["dsv4_dspark_variant"] = "v4"
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(released)
    assert config.dsv4_dspark_variant == "v4"
    assert config.is_v41 is False


def test_variant_detection_matches_between_config_and_weight_paths():
    """M2: the weights loader must see the same variant as the config path.

    A V4.1 packaging that only carries ``model_type`` under ``text_config``
    must not silently fall back to the v4 key mapping (markov_w1/w2 vs
    markov_head.embed/head, stale hc_head_*).
    """
    from verl_speco.standalone_layer_ids import (
        drafter_variant_from_config,
        flatten_released_config,
    )

    nested = {"text_config": {"model_type": "deepseek_v41"}, "vision_config": {}}
    flat = flatten_released_config(nested)
    assert drafter_variant_from_config(flat) == "v41"
    # And the config class resolves the same variant from the same source.
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(nested)
    assert config.dsv4_dspark_variant == "v41"
    # A flat V4 package keeps working.
    assert (
        drafter_variant_from_config(
            flatten_released_config({"model_type": "deepseek_v4"})
        )
        == "v4"
    )
    # No model_type anywhere -> None (callers keep their own default).
    assert drafter_variant_from_config(flatten_released_config({})) is None


def test_variant_spelling_is_canonicalised_on_construction():
    # Direct construction (bypassing from_dsv4_dspark_dict) must also canonicalise
    # so is_v41 agrees with the aux layer-ID convention.
    assert _tiny_v41_config(dsv4_dspark_variant="v4.1").is_v41 is True
    assert _tiny_v41_config(dsv4_dspark_variant="deepseek_v41").is_v41 is True
    assert _tiny_v41_config(dsv4_dspark_variant="deepseek_v41_text").is_v41 is True
    assert _tiny_v41_config(dsv4_dspark_variant="v4").is_v41 is False
    assert _tiny_v41_config(dsv4_dspark_variant="deepseek_v4").is_v41 is False


def test_v41_config_roundtrips_through_to_dict():
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(_released_v41_config())
    dumped = config.to_dict()
    assert dumped["dsv4_dspark_variant"] == "v41"
    assert dumped["dsv4_n_routed_experts"] == 128
    reloaded = DSV4DSparkConfig.from_dict(dumped)
    assert reloaded.is_v41 is True
    assert reloaded.dsv4_n_routed_experts == 128


# --------------------------------------------------------------------------- #
# Model structure / forward
# --------------------------------------------------------------------------- #


def test_v41_model_has_no_learned_hc_head():
    model = DSV4DSparkDraftModel(_tiny_v41_config(dsv4_dspark_variant="v41"))
    state_keys = set(model.state_dict())
    assert "fc.weight" in state_keys
    assert "hidden_norm.weight" in state_keys
    assert "norm.weight" in state_keys
    # DeepSeek-V4.1 collapses the streams with the last FFN's pre-mix (a
    # non-parameter op), so there is no learned head.
    assert "hc_head.hc_fn" not in state_keys
    assert not hasattr(model, "hc_head")
    assert len(model.layers) == 2


def test_v4_model_keeps_learned_hc_head():
    model = DSV4DSparkDraftModel(_tiny_v41_config(dsv4_dspark_variant="v4"))
    assert "hc_head.hc_fn" in set(model.state_dict())


def test_v41_training_forward_backward_cpu():
    config = _tiny_v41_config(dsv4_dspark_variant="v41")
    model = DSparkTrainingModel(
        draft_model=DSV4DSparkDraftModel(config),
        block_size=4,
        num_anchors=2,
        l1_loss_alpha=0.0,
        distribution_loss_impl="eager",
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    hidden_states = [torch.randn(1, 6, 64), torch.randn(1, 6, 64)]
    lm_head = torch.randn(128, 64)

    loss, _accuracy, _lp, _ap, _cp, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=loss_mask,
        lm_head_weight=lm_head,
    )
    assert torch.isfinite(loss)
    assert diagnostics["ce_weighted_token_count"].item() > 0
    loss.backward()
    finite = [
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    ]
    assert finite and all(finite)


def test_v41_matches_v4_when_delayed_state_is_disabled_structure():
    v41 = DSV4DSparkDraftModel(_tiny_v41_config(dsv4_dspark_variant="v41"))
    for block in v41.layers:
        assert hasattr(block, "attn")
        assert hasattr(block, "ffn")
        assert hasattr(block.ffn, "experts")
        assert hasattr(block.ffn, "shared_experts")
        assert hasattr(block, "attn_hc")
        assert hasattr(block, "ffn_hc")


# --------------------------------------------------------------------------- #
# Released-key mapping
# --------------------------------------------------------------------------- #


def test_v41_markov_and_vision_bias_mapping():
    assert map_released_key("mtp.2.markov_head.embed.weight", 3, "v41") == (
        "markov_head.markov_w1.weight"
    )
    assert map_released_key("mtp.2.markov_head.head.weight", 3, "v41") == (
        "markov_head.markov_w2.weight"
    )
    # Vision-router bias has no text-draft counterpart.
    assert map_released_key("mtp.0.ffn.gate.bias_vl", 3, "v41") is None
    # Regular router params still map.
    assert map_released_key("mtp.0.ffn.gate.weight", 3, "v41") == (
        "layers.0.ffn.router.weight"
    )
    assert map_released_key("mtp.0.ffn.gate.bias", 3, "v41") == (
        "layers.0.ffn.router.bias"
    )
    # V4.1 ships main_proj/main_norm under stage 0.
    assert map_released_key("mtp.0.main_proj.weight", 3, "v41") == "fc.weight"
    assert map_released_key("mtp.0.main_norm.weight", 3, "v41") == "hidden_norm.weight"
    # Experts and attention map like V4.
    assert map_released_key("mtp.1.ffn.experts.7.w3.weight", 3, "v41") == (
        "layers.1.ffn.experts.w3_idx_7"
    )
    assert map_released_key("mtp.0.attn.attn_sink", 3, "v41") == (
        "layers.0.attn.attn_sink"
    )
    # Confidence head: the released checkpoint uses ``.proj.``; accept the
    # ``.proj``-less packaging too (vLLM remaps it the same way).
    assert map_released_key("mtp.2.confidence_head.proj.weight", 3, "v41") == (
        "confidence_head.proj.weight"
    )
    assert map_released_key("mtp.2.confidence_head.weight", 3, "v41") == (
        "confidence_head.proj.weight"
    )


def test_v4_mapping_is_unchanged():
    # The V4 released naming (markov_w1/w2, hc_head, no bias_vl) still maps as before.
    assert map_released_key("mtp.2.markov_head.markov_w1.weight", 3, "v4") == (
        "markov_head.markov_w1.weight"
    )
    assert map_released_key("mtp.2.hc_head_fn", 3, "v4") == "hc_head.hc_fn"
    # ``bias_vl`` is not a V4 key; if present it maps positionally under v4.
    assert map_released_key("mtp.0.ffn.gate.bias", 3, "v4") == (
        "layers.0.ffn.router.bias"
    )


def test_v41_drops_stale_hc_head_keys():
    # DeepSeek-V4.1 ships no learned hc_head; stale packaged tensors must be
    # dropped by the loader mapping (mirroring the exporter) instead of failing
    # the load with "no matching model parameter".
    assert map_released_key("mtp.2.hc_head_fn", 3, "v41") is None
    assert map_released_key("mtp.2.hc_head_base", 3, "v41") is None
    assert map_released_key("mtp.2.hc_head_scale", 3, "v41") is None


# --------------------------------------------------------------------------- #
# final-hidden collapse (analysis-report G4 guard)
# --------------------------------------------------------------------------- #


def test_hc_collapse_reference_and_scale_invariance():
    """Guard ``hc_collapse`` and document the final-hidden approximation (G4).

    The DeepSeek-V4.1 target's ``final`` aux hidden state is the hc-stream
    *mean*, while its LM head consumes ``norm(hc_collapse(streams, pre_mix))``.
    Both pass through RMSNorm, which is invariant to a scalar scale, so a uniform
    pre-mix makes the two identical (proven below) and a near-uniform pre-mix
    keeps them very close. A faithful end-to-end parity check still needs the
    released target weights (it cannot run on this CPU sandbox); this test only
    pins the mechanism and the ``hc_collapse`` definition.
    """
    from verl_speco.models.dsv4_dspark.backbone.delayed_hyper import hc_collapse
    from verl_speco.models.dsv4_dspark.backbone.norm import RMSNorm

    torch.manual_seed(0)
    n, hc, hidden = 8, 4, 32
    streams = torch.randn(n, hc, hidden, dtype=torch.float32)
    norm = RMSNorm(hidden, 1e-6)

    # Reference definition of hc_collapse.
    pre = torch.sigmoid(torch.randn(n, hc) * 0.1) + 1e-6
    reference = (pre.unsqueeze(-1) * streams).sum(dim=-2)
    assert torch.allclose(hc_collapse(streams, pre), reference, atol=1e-6)

    # Uniform pre-mix -> norm(mean) and norm(collapse) are identical.
    uniform_pre = torch.full((n, hc), 0.5)
    mean_hidden = norm(streams.mean(dim=-2))
    collapse_hidden = norm(hc_collapse(streams, uniform_pre))
    assert torch.allclose(mean_hidden, collapse_hidden, atol=1e-5)

    # Near-uniform pre-mix (init-like) keeps the directions very close.
    near_uniform_pre = torch.sigmoid(torch.randn(n, hc) * 0.1) + 1e-6
    a = norm(streams.mean(dim=-2))
    b = norm(hc_collapse(streams, near_uniform_pre))
    cosine = torch.nn.functional.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0)
    assert cosine.item() > 0.99


# --------------------------------------------------------------------------- #
# Backend fallback defaults
# --------------------------------------------------------------------------- #


def _v41_target_hf_config():
    from types import SimpleNamespace

    text = SimpleNamespace(
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        num_key_value_heads=1,
        vocab_size=129280,
        intermediate_size=20480,
        rms_norm_eps=1e-20,
        max_position_embeddings=1048576,
        rope_theta=10000.0,
    )
    return SimpleNamespace(text_config=text, model_type="deepseek_v41")


def _v41_backend(training: dict) -> DSV4DSparkTrainerBackend:
    from types import SimpleNamespace

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training=training)),
        model=SimpleNamespace(path="/nonexistent"),
    )
    return backend


def test_v41_fallback_config_uses_narrow_draft_moe():
    # These keys exist in the merged speco_base.yaml as ``null`` so the V4.1
    # variant defaults (not the V4 ones) apply.
    backend = _v41_backend(
        {
            "dsv4_dspark_variant": "v41",
            "dsv4_dspark_num_target_layers": 3,
            "dsv4_dspark_num_hidden_layers": 3,
            "dsv4_dspark_block_size": 5,
            "dsv4_dspark_num_anchors": 4,
            "dsv4_dspark_markov_rank": 256,
            "dsv4_dspark_mask_token_id": 128799,
            "dsv4_dspark_backbone_q_lora_rank": None,
            "dsv4_dspark_backbone_o_lora_rank": None,
            "dsv4_dspark_backbone_n_routed_experts": None,
            "dsv4_dspark_backbone_n_activated_experts": None,
            "dsv4_dspark_backbone_moe_inter_dim": None,
        }
    )
    config = backend._build_fallback_config(_v41_target_hf_config())

    assert config.dsv4_dspark_variant == "v41"
    assert config.is_v41 is True
    assert config.hidden_size == 5120
    assert config.rms_norm_eps == 1e-20
    assert config.dsv4_n_routed_experts == 128
    assert config.dsv4_n_activated_experts == 3
    assert config.dsv4_moe_inter_dim == 2304
    assert config.dsv4_q_lora_rank == 1280
    # Last three decoder layers of a 40-layer target.
    assert config.target_layer_ids == [37, 38, 39]
    # DeepSeek-V4.1 draft: plain RoPE + pure sliding window.
    assert config.dsv4_rope_factor == 1.0
    assert config.use_sliding_window is True
    assert config.sliding_window == 128


def test_v41_fallback_explicit_override_wins():
    backend = _v41_backend(
        {
            "dsv4_dspark_variant": "v41",
            "dsv4_dspark_num_target_layers": 3,
            "dsv4_dspark_num_hidden_layers": 3,
            "dsv4_dspark_block_size": 5,
            "dsv4_dspark_num_anchors": 4,
            "dsv4_dspark_markov_rank": 256,
            "dsv4_dspark_mask_token_id": 128799,
            "dsv4_dspark_backbone_n_routed_experts": 192,
        }
    )
    config = backend._build_fallback_config(_v41_target_hf_config())
    assert config.dsv4_n_routed_experts == 192


def test_v41_fallback_rejects_out_of_range_target_layers():
    # The shared DeepSeek-V4 default ``[40, 41, 42]`` points past the end of a
    # 40-layer DeepSeek-V4.1 target and must fail closed.
    backend = _v41_backend(
        {
            "dsv4_dspark_variant": "v41",
            "dsv4_dspark_num_target_layers": 3,
            "dsv4_dspark_num_hidden_layers": 3,
            "dsv4_dspark_block_size": 5,
            "dsv4_dspark_num_anchors": 4,
            "dsv4_dspark_markov_rank": 256,
            "dsv4_dspark_mask_token_id": 128799,
            "dsv4_dspark_target_layer_ids": [40, 41, 42],
        }
    )
    with pytest.raises(ValueError, match="out of range"):
        backend._build_fallback_config(_v41_target_hf_config())


def test_v4_fallback_config_defaults_unchanged():
    from types import SimpleNamespace

    text = SimpleNamespace(
        hidden_size=4096,
        num_hidden_layers=43,
        num_attention_heads=64,
        num_key_value_heads=1,
        vocab_size=129280,
        intermediate_size=16384,
        rms_norm_eps=1e-6,
        max_position_embeddings=1048576,
        rope_theta=10000.0,
    )
    backend = _v41_backend(
        {
            "dsv4_dspark_num_target_layers": 3,
            "dsv4_dspark_num_hidden_layers": 3,
            "dsv4_dspark_block_size": 6,
            "dsv4_dspark_num_anchors": 4,
            "dsv4_dspark_markov_rank": 256,
            "dsv4_dspark_mask_token_id": 128799,
            "dsv4_dspark_backbone_q_lora_rank": None,
            "dsv4_dspark_backbone_n_routed_experts": None,
            "dsv4_dspark_backbone_n_activated_experts": None,
            "dsv4_dspark_backbone_moe_inter_dim": None,
        }
    )
    config = backend._build_fallback_config(
        SimpleNamespace(text_config=text, model_type="deepseek_v4")
    )
    assert config.dsv4_dspark_variant == "v4"
    assert config.dsv4_n_routed_experts == 256
    assert config.dsv4_n_activated_experts == 6
    assert config.dsv4_moe_inter_dim == 2048
    assert config.dsv4_q_lora_rank == 1024


def test_v41_normalize_config_keeps_checkpoint_noise_token():
    # A nested DeepSeek-V4.1 source config carries dspark_noise_token_id under
    # text_config; it must be recognised so the training default does not
    # silently override the checkpoint's token.
    backend = _v41_backend({"dsv4_dspark_mask_token_id": 999})
    config = _tiny_v41_config(dsv4_dspark_variant="v41", mask_token_id=128799)
    config._source_checkpoint_config = {
        "model_type": "deepseek_v41",
        "text_config": {"dspark_noise_token_id": 128799},
    }
    normalized = backend._normalize_dflash_config(
        config, _v41_target_hf_config(), None, ""
    )
    assert normalized.mask_token_id == 128799


def test_v41_normalize_config_rejects_out_of_range_training_default():
    # The shared default [40, 41, 42] points past the end of a 40-layer target
    # and must fail closed when it is the value actually applied.
    backend = _v41_backend(
        {
            "dsv4_dspark_mask_token_id": 128799,
            "dsv4_dspark_target_layer_ids": [40, 41, 42],
        }
    )
    config = _tiny_v41_config(dsv4_dspark_variant="v41", target_layer_ids=None)
    with pytest.raises(ValueError, match="out of range"):
        backend._normalize_dflash_config(config, _v41_target_hf_config(), None, "")


def test_v41_normalize_config_trusts_checkpoint_target_layer_ids():
    # A checkpoint-provided selection is not range-checked (legacy configs may
    # store output-index aux IDs == num_hidden_layers), so no false positive.
    backend = _v41_backend(
        {
            "dsv4_dspark_mask_token_id": 128799,
            "dsv4_dspark_target_layer_ids": [40, 41, 42],
        }
    )
    config = _tiny_v41_config(
        dsv4_dspark_variant="v41",
        target_layer_ids=[38, 39, 40],
        target_num_hidden_layers=40,
    )
    config._source_checkpoint_config = {
        "model_type": "deepseek_v41",
        "text_config": {"dspark_target_layer_ids": [38, 39, 40]},
    }
    normalized = backend._normalize_dflash_config(
        config, _v41_target_hf_config(), None, ""
    )
    assert normalized.target_layer_ids == [38, 39, 40]


def test_v41_loaded_config_forces_draft_sliding_window_and_sanitizes_to_dict():
    released = _released_v41_config()
    released["text_config"]["sliding_window"] = 2048
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(released)
    assert config.use_sliding_window is True
    assert config.sliding_window == 128
    # Direct construction must enforce the same draft window.
    direct = _tiny_v41_config(dsv4_dspark_variant="v41", sliding_window=2048)
    assert direct.use_sliding_window is True
    assert direct.sliding_window == 128

    dumped = config.to_dict()
    assert dumped["model_type"] == "dsv4_dspark"
    assert dumped["architectures"] == ["DSV4DSparkDraftModel"]
    for target_key in (
        "text_config",
        "vision_config",
        "layer_types",
        "rope_scaling",
        "rope_parameters",
    ):
        assert target_key not in dumped


def test_v41_save_pretrained_does_not_leak_target_config(tmp_path):
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(_released_v41_config())
    config.save_pretrained(tmp_path)
    dumped = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert dumped["model_type"] == "dsv4_dspark"
    assert dumped["architectures"] == ["DSV4DSparkDraftModel"]
    assert "text_config" not in dumped
    assert "vision_config" not in dumped
    reloaded = DSV4DSparkConfig.from_dict(dumped)
    assert reloaded.is_v41 is True
    assert reloaded.architectures == ["DSV4DSparkDraftModel"]
    assert reloaded.model_type == "dsv4_dspark"


def test_v41_rejects_unknown_variant_spelling():
    with pytest.raises(ValueError, match="Unsupported dsv4_dspark_variant"):
        _tiny_v41_config(dsv4_dspark_variant="v41x")
    bad = _released_v41_config()
    bad["dsv4_dspark_variant"] = "v41x"
    with pytest.raises(ValueError, match="Unsupported dsv4_dspark_variant"):
        DSV4DSparkConfig.from_dsv4_dspark_dict(bad)


def test_v41_fallback_infers_target_model_type_when_auto():
    backend = _v41_backend(
        {
            "dsv4_dspark_variant": "auto",
            "dsv4_dspark_num_target_layers": 3,
            "dsv4_dspark_num_hidden_layers": 3,
            "dsv4_dspark_block_size": 5,
            "dsv4_dspark_num_anchors": 4,
            "dsv4_dspark_markov_rank": 256,
            "dsv4_dspark_mask_token_id": 128799,
            "dsv4_dspark_target_layer_ids": [37, 38, 39],
            "dsv4_dspark_backbone_q_lora_rank": None,
            "dsv4_dspark_backbone_o_lora_rank": None,
            "dsv4_dspark_backbone_n_routed_experts": None,
            "dsv4_dspark_backbone_n_activated_experts": None,
            "dsv4_dspark_backbone_moe_inter_dim": None,
        }
    )
    config = backend._build_fallback_config(_v41_target_hf_config())
    assert config.dsv4_dspark_variant == "v41"
    assert config.is_v41 is True
    assert config.sliding_window == 128
    assert config.use_sliding_window is True

    with pytest.raises(ValueError, match="Unsupported dsv4_dspark_variant"):
        _v41_backend({"dsv4_dspark_variant": "v41x"})._build_fallback_config(
            _v41_target_hf_config()
        )


def test_v41_mapping_accepts_variant_aliases():
    assert (
        map_released_key("mtp.2.markov_head.embed.weight", 3, variant="deepseek_v41")
        == "markov_head.markov_w1.weight"
    )
    assert map_released_key("mtp.2.hc_head_fn", 3, variant="v4.1") is None
    assert map_released_key("mtp.2.confidence_head.weight", 3, "v4.1") == (
        "confidence_head.proj.weight"
    )


def test_v41_standalone_export_uses_nested_source_and_serving_identity(tmp_path):
    from types import SimpleNamespace

    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    config = DSV4DSparkConfig.from_dsv4_dspark_dict(_released_v41_config())
    config.num_hidden_layers = 3
    config.num_context_layers = 3
    config.target_num_hidden_layers = 40
    config.target_layer_ids = [37, 38, 39]
    checkpoint_dir = tmp_path / "draft_step_1"
    checkpoint_dir.mkdir()
    training_config = config.to_dict()
    # Force variant resolution to depend on the nested source config below.
    training_config.pop("dsv4_dspark_variant", None)
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config), encoding="utf-8"
    )
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_cfg = _released_v41_config()
    (source_dir / "config.json").write_text(
        json.dumps({"text_config": source_cfg["text_config"]}), encoding="utf-8"
    )
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dsv4_dspark_target_layer_ids": [37, 38, 39]},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    exported = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    assert exported["model_type"] == "deepseek_v41"
    assert exported["architectures"] == ["DSparkV41DraftModel"]
    assert exported["num_nextn_predict_layers"] == 3
    assert exported["eagle_aux_hidden_state_layer_ids"] == [37, 38, 39]
    assert exported["target_layer_ids"] == [37, 38, 39]
    assert exported["dspark_target_layer_ids"] == [37, 38, 39]


def test_v41_sink_attention_autocast_matches_fp32():
    from verl_speco.models.dsv4_dspark.backbone.attention import (
        _sink_block_attention_torch,
    )

    torch.manual_seed(23)
    q0 = torch.randn(1, 2, 3, 8)
    k0 = torch.randn(1, 4, 8)
    v0 = torch.randn(1, 4, 8)
    sink0 = torch.tensor([0.1, -0.2, 0.3])
    bias0 = torch.randn(1, 2, 4)
    scale = 8**-0.5

    def make_inputs():
        return tuple(
            t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, sink0, bias0)
        )

    def reference(q, k, v, sink, bias):
        with torch.autocast(device_type="cpu", enabled=False):
            s = torch.einsum("nqhd,nkd->nqhk", q.float(), k.float()) * scale
            s = s + bias.float().unsqueeze(2)
            sink_h = sink.float().reshape(1, 1, -1, 1)
            row_max = torch.maximum(s.max(dim=-1, keepdim=True).values, sink_h)
            e = torch.exp(s - row_max)
            denom = e.sum(dim=-1, keepdim=True) + torch.exp(sink_h - row_max)
            p = e / denom
            return torch.einsum("nqhk,nkd->nqhd", p, v.float()).to(q.dtype)

    q, k, v, sink, bias = make_inputs()
    with torch.autocast(device_type="cpu", enabled=False):
        ref = reference(q, k, v, sink, bias)
        ref_grads = torch.autograd.grad(ref.square().sum(), (q, k, v, sink, bias))

    for use_autocast in (False, True):
        q, k, v, sink, bias = make_inputs()
        context = (
            torch.autocast(device_type="cpu", dtype=torch.bfloat16)
            if use_autocast
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with context:
            got = _sink_block_attention_torch(q, k, v, sink, scale, bias)
            got_grads = torch.autograd.grad(got.square().sum(), (q, k, v, sink, bias))
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
        for actual, expected in zip(got_grads, ref_grads):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
