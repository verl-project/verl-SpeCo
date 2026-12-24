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
"""Contract and numerical tests for the DFlare drafter model, backend, and pipelines."""

from __future__ import annotations

import json
import math

import pytest


def _tiny_dflare_config(**overrides):
    from verl_speco.models.dflare import DFlareConfig

    kwargs = dict(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=3,
        vocab_size=64,
        num_target_layers=12,
        num_context_layers=5,
        target_hidden_size=16,
        target_num_hidden_layers=12,
        target_layer_ids=[1, 3, 5, 7, 9],
        mask_token_id=63,
        block_size=4,
        num_anchors=8,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )
    kwargs.update(overrides)
    return DFlareConfig(**kwargs)


def _dflare_backend(**training_overrides):
    from omegaconf import OmegaConf

    from verl_speco.backends.dflare_trainer_backend import DFlareTrainerBackend

    training = {
        "dflare_block_size": 4,
        "dflare_num_hidden_layers": 3,
        "dflare_num_target_layers": 5,
    }
    training.update(training_overrides)
    return DFlareTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DFLARE",
                        "model_path": "",
                        "training": training,
                    }
                },
                "model": {"path": ""},
            }
        ),
        None,
    )


def test_dflare_config_defaults_and_fail_closed_hidden_size() -> None:
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareConfig

    cfg = DFlareConfig()
    assert cfg.model_type == "dflare"
    assert cfg.architectures == ["DFlareDraftModel"]
    assert cfg.num_hidden_layers == 7
    assert cfg.num_context_layers == 9
    assert cfg.block_size == 16
    assert cfg.fusion_init_mode == "distance_prior"
    assert cfg.use_heterogeneous_kv is True
    assert cfg.use_fusion_softmax is True
    serialized = cfg.to_dict()
    assert serialized["dflash_config"]["block_size"] == 16
    assert serialized["dflash_config"]["use_heterogeneous_kv"] is True

    # Explicit target_layer_ids without num_context_layers infers length cleanly.
    custom = DFlareConfig(target_layer_ids=[1, 5, 9, 13, 17])
    assert custom.num_context_layers == 5

    # target_hidden_size != hidden_size must fail closed.
    with pytest.raises(ValueError, match="target_hidden_size must equal hidden_size"):
        DFlareConfig(hidden_size=16, target_hidden_size=32)


def test_dflare_model_architecture_fusion_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareDraftModel

    torch.manual_seed(0)
    cfg = _tiny_dflare_config()
    model = DFlareDraftModel(cfg)
    model.freeze_embedding()

    # No fc projection; adaptive layer fusion + heterogeneous target KV present.
    assert not hasattr(model, "fc")
    assert model.layer_fusion_weights.shape == (3, 5)
    assert model._no_split_modules == ["DFlareDecoderLayer"]
    for layer in model.layers:
        assert layer.self_attn.k_proj_target is not None
        assert layer.self_attn.v_proj_target is not None

    # Distance-prior initialization puts peak weight at the mapped target center.
    probs = model.get_fusion_probabilities()
    assert probs.shape == (3, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert int(probs[0].argmax()) == 0
    assert int(probs[1].argmax()) == 2
    assert int(probs[2].argmax()) == 4

    # Verify broadcast-sum fusion equals mathematical einsum reference.
    bsz, ctx_len, draft_len = 2, 6, 8
    raw_layers = [torch.randn(bsz, ctx_len, cfg.hidden_size) for _ in range(5)]
    ctx_4d = model.extract_context_feature(raw_layers)
    assert ctx_4d.shape == (bsz, ctx_len, 5, cfg.hidden_size)
    fused_layer0 = model._fuse_layer_context(ctx_4d, probs[0])
    einsum_ref = model.hidden_norm(torch.einsum("t,bstd->bsd", probs[0], ctx_4d))
    assert torch.allclose(fused_layer0, einsum_ref, atol=1e-5, rtol=1e-5)

    # Full forward + backward touches every trainable parameter (no dead params).
    draft_ids = torch.randint(0, cfg.vocab_size, (bsz, draft_len))
    ctx_pos = torch.arange(ctx_len).unsqueeze(0).expand(bsz, -1)
    draft_pos = torch.arange(draft_len).unsqueeze(0).expand(bsz, -1)
    out = model(
        draft_input_ids=draft_ids,
        context_feature=ctx_4d,
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
    )
    assert out.shape == (bsz, draft_len, cfg.hidden_size)
    out.pow(2).mean().backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"


def test_dflare_activation_checkpointing_matches_eager_gradients() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareDraftModel

    torch.manual_seed(7)
    cfg_eager = _tiny_dflare_config(activation_checkpointing=False)
    cfg_ckpt = _tiny_dflare_config(activation_checkpointing=True)

    m_eager = DFlareDraftModel(cfg_eager).train()
    m_ckpt = DFlareDraftModel(cfg_ckpt).train()
    m_ckpt.load_state_dict(m_eager.state_dict())
    m_eager.freeze_embedding()
    m_ckpt.freeze_embedding()

    bsz, ctx_len, draft_len = 2, 6, 8
    raw_layers = [torch.randn(bsz, ctx_len, cfg_eager.hidden_size) for _ in range(5)]
    draft_ids = torch.randint(0, cfg_eager.vocab_size, (bsz, draft_len))
    ctx_pos = torch.arange(ctx_len).unsqueeze(0).expand(bsz, -1)
    draft_pos = torch.arange(draft_len).unsqueeze(0).expand(bsz, -1)

    out_e = m_eager(
        draft_input_ids=draft_ids,
        context_feature=m_eager.extract_context_feature(raw_layers),
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
    )
    out_c = m_ckpt(
        draft_input_ids=draft_ids,
        context_feature=m_ckpt.extract_context_feature(raw_layers),
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
    )
    assert torch.allclose(out_e, out_c, atol=1e-5, rtol=1e-5)

    out_e.pow(2).mean().backward()
    out_c.pow(2).mean().backward()
    for (n1, p1), (n2, p2) in zip(
        m_eager.named_parameters(), m_ckpt.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), n1


def test_dflare_muon_optimizer_routes_layer_fusion_weights_to_adamw() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.optimizers import split_named_params_for_muon
    from verl_speco.models.dflare import DFlareDraftModel

    model = DFlareDraftModel(_tiny_dflare_config())
    model.freeze_embedding()
    muon_params, adamw_params = split_named_params_for_muon(model)
    muon_names = {name for name, _ in muon_params}
    adamw_names = {name for name, _ in adamw_params}

    assert "layer_fusion_weights" in adamw_names
    assert "layer_fusion_weights" not in muon_names
    assert "layers.0.self_attn.k_proj_target.weight" in muon_names
    assert "layers.0.self_attn.v_proj_target.weight" in muon_names


def test_dflare_gamma_schedules_and_training_model_forward() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.dflare_trainer_backend import (
        DFlareTrainingModel,
        compute_dflare_decay_gamma,
    )
    from verl_speco.models.dflare import DFlareDraftModel

    # Fixed (default)
    assert (
        compute_dflare_decay_gamma(schedule="fixed", step=0, base_gamma=7.0) == 7.0
    )
    assert (
        compute_dflare_decay_gamma(schedule="fixed", step=5000, base_gamma=7.0) == 7.0
    )

    # Linear schedule
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="linear",
            step=0,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            total_steps=100,
        ),
        4.5,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="linear",
            step=50,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            total_steps=100,
        ),
        7.0,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="linear",
            step=200,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            total_steps=100,
        ),
        9.5,
    )

    # Epoch-step schedule (Appendix A.1: 4.5 -> +1.0/epoch up to 9.5)
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="epoch_step",
            step=99,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            steps_per_epoch=100,
            epoch_increment=1.0,
        ),
        4.5,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="epoch_step",
            step=100,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            steps_per_epoch=100,
            epoch_increment=1.0,
        ),
        5.5,
    )
    assert math.isclose(
        compute_dflare_decay_gamma(
            schedule="epoch_step",
            step=999,
            base_gamma=7.0,
            gamma_start=4.5,
            gamma_max=9.5,
            steps_per_epoch=100,
            epoch_increment=1.0,
        ),
        9.5,
    )

    # Invalid schedule fails closed.
    with pytest.raises(ValueError, match="Unsupported dflare_gamma_schedule"):
        compute_dflare_decay_gamma(schedule="cosine", step=0, base_gamma=7.0)

    # Full DFlareTrainingModel forward + diagnostics.
    cfg = _tiny_dflare_config()
    draft = DFlareDraftModel(cfg)
    wrapper = DFlareTrainingModel(
        draft_model=draft,
        block_size=4,
        num_anchors=4,
        loss_decay_gamma=7.0,
        gamma_schedule="linear",
        gamma_start=4.5,
        gamma_max=9.5,
        gamma_total_steps=10,
    )
    wrapper.set_optimizer_step(5)

    bsz, seq_len = 2, 12
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    hidden_list = [torch.randn(bsz, seq_len, cfg.hidden_size) for _ in range(5)]
    loss_mask = torch.ones(bsz, seq_len)
    lm_head = torch.randn(cfg.vocab_size, cfg.hidden_size)
    loss, acc, _, _, _, diag = wrapper(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head,
    )
    assert torch.isfinite(loss)
    assert math.isclose(float(diag["decay_gamma"].item()), 7.0, rel_tol=1e-5)
    assert float(diag["fusion_entropy_mean"].item()) > 0.0
    assert float(diag["dflare_metric_count"].item()) == 1.0


def test_dflare_checkpoint_loader_validates_required_keys() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.dflare import DFlareDraftModel

    backend = _dflare_backend()
    cfg = _tiny_dflare_config()
    model = DFlareDraftModel(cfg)
    good_state = {k: v.clone() for k, v in model.state_dict().items()}

    assert backend._infer_num_context_layers_from_state(good_state, 16) == 5
    backend._load_draft_checkpoint(model, "/fake/ckpt", normalized_state=good_state)

    # Missing k_proj_target must fail closed.
    bad_state = dict(good_state)
    bad_state.pop("layers.0.self_attn.k_proj_target.weight")
    with pytest.raises(ValueError, match="k_proj_target"):
        backend._load_draft_checkpoint(model, "/fake/ckpt", normalized_state=bad_state)

    # Missing layer_fusion_weights must fail closed.
    bad_state2 = dict(good_state)
    bad_state2.pop("layer_fusion_weights")
    with pytest.raises(ValueError, match="layer_fusion_weights"):
        backend._load_draft_checkpoint(model, "/fake/ckpt", normalized_state=bad_state2)


def test_dflare_layer_ids_not_shadowed_by_domino_default() -> None:
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
        resolve_oldlogprob_aux_layer_ids,
    )
    from verl_speco.standalone_layer_ids import normalize_standalone_layer_ids

    # Simulate speco_base.yaml where domino_num_target_layers=5 is always present.
    drafter_cfg = {
        "speculative_algorithm": "DFLARE",
        "training": {
            "dflash_num_target_layers": 5,
            "domino_num_target_layers": 5,
            "dflash2_num_target_layers": 5,
            "dflare_num_target_layers": 9,
            "dflare_lk_loss_alpha": 0.0,
        },
    }
    layer_ids = resolve_oldlogprob_aux_layer_ids(
        drafter_cfg, target_num_hidden_layers=36
    )
    assert layer_ids == [1, 5, 9, 13, 17, 21, 25, 29, 33]
    assert resolve_drafter_hidden_states_layout("DFLARE", drafter_cfg["training"]) == (
        "dflash_aux"
    )
    assert (
        resolve_drafter_hidden_states_layout(
            "DFLARE", {"dflare_lk_loss_alpha": 0.5}
        )
        == "dflash_aux_plus_last"
    )

    train_ids, vllm_ids = normalize_standalone_layer_ids(
        "DFLARE",
        target_layer_ids=[1, 5, 9, 13, 17, 21, 25, 29, 33],
        vllm_aux_hidden_state_layer_ids=None,
        num_hidden_layers=36,
    )
    assert train_ids == (1, 5, 9, 13, 17, 21, 25, 29, 33)
    assert vllm_ids == (2, 6, 10, 14, 18, 22, 26, 30, 34)


def test_dflare_auto_config_and_factory_registration(tmp_path) -> None:
    pytest.importorskip("transformers")
    from verl_speco.backends.factory import SUPPORTED_DRAFTER_ALGORITHMS
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.dflare import DFlareConfig

    assert "DFLARE" in SUPPORTED_DRAFTER_ALGORITHMS

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "architectures": ["DFlareDraftModel"],
                "model_type": "qwen3",
                "hidden_size": 16,
                "target_hidden_size": 16,
                "num_hidden_layers": 7,
                "dflash_config": {
                    "block_size": 16,
                    "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29, 33],
                    "use_heterogeneous_kv": True,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = AutoDraftModelConfig.from_file(str(cfg_path))
    assert isinstance(loaded, DFlareConfig)
    assert loaded.num_hidden_layers == 7
    assert loaded.num_context_layers == 9
    assert loaded.target_layer_ids == [1, 5, 9, 13, 17, 21, 25, 29, 33]

    # Saving an online-trained checkpoint must preserve runtime model_type="qwen3"
    # and mirror updated DFlare fields into dflash_config without leaking internals.
    loaded.block_size = 8
    exported = loaded.to_diff_dict()
    assert exported["model_type"] == "qwen3"
    assert exported["architectures"] == ["DFlareDraftModel"]
    assert exported["block_size"] == 8
    assert exported["dflash_config"]["block_size"] == 8
    assert "_source_checkpoint_config" not in exported

    # External HF checkpoints omitting target_hidden_size inherit hidden_size cleanly.
    ext_cfg = DFlareConfig.from_dflare_dict(
        {
            "architectures": ["DFlareDraftModel"],
            "model_type": "qwen3",
            "hidden_size": 2560,
            "num_hidden_layers": 7,
            "dflash_config": {
                "block_size": 16,
                "target_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29, 33],
            },
        }
    )
    assert ext_cfg.target_hidden_size == 2560
    assert ext_cfg.to_dict()["model_type"] == "qwen3"
