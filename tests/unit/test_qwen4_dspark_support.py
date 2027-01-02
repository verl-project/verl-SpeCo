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
"""Unit and backend tests for Qwen4 no-final-norm DSpark drafter support."""

from __future__ import annotations

import json
import warnings
from types import SimpleNamespace

import pytest

from verl_speco.producer.target_config import (
    DEFAULT_AUX_HIDDEN_STATE,
    NO_FINAL_NORM_MODEL_TYPES,
    TARGET_AUX_EXTRACTION_SPECS,
    TargetAuxExtractionSpec,
    extract_target_text_config,
    load_local_target_config,
    load_target_config,
    resolve_local_num_hidden_layers,
    resolve_num_hidden_layers_from_config,
    resolve_target_feature_spec,
    target_aux_extraction_spec,
    target_aux_hidden_state_mode,
    target_uses_final_norm,
)
from verl_speco.standalone_layer_ids import normalize_standalone_layer_ids


def _qwen4_35b_config_dict(
    *,
    hidden_size: int = 2048,
    head_dim: int = 256,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 2,
    num_hidden_layers: int = 40,
    vocab_size: int = 248320,
    max_position_embeddings: int = 1048576,
) -> dict:
    """Real Qwen4-35B-A3B config schema (no final norm, explicit head_dim, no dense intermediate_size)."""
    layer_types = [
        "full_attention" if (idx + 1) % 4 == 0 else "linear_attention"
        for idx in range(num_hidden_layers)
    ]
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 248056,
        "language_model_only": False,
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 248044,
            "dtype": "bfloat16",
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": head_dim,
            "hidden_act": "silu",
            "hidden_size": hidden_size,
            "layer_types": layer_types,
            "max_position_embeddings": max_position_embeddings,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": num_attention_heads,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": num_hidden_layers,
            "num_key_value_heads": num_key_value_heads,
            "ple_embed_dim": hidden_size,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "shared_expert_intermediate_size": 512,
            "tie_word_embeddings": False,
            "vocab_size": vocab_size,
        },
        "vision_config": {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "model_type": "qwen4_moe_vision",
            "num_heads": 16,
            "out_hidden_size": hidden_size,
        },
    }


@pytest.mark.parametrize(
    ("model_type", "text_model_type", "expected_uses_norm"),
    [
        ("qwen4", None, False),
        ("qwen4", "qwen4_text", False),
        ("qwen4_exp", None, False),
        ("qwen4_exp", "qwen4_exp_text", False),
        ("qwen4_moe", None, False),
        ("qwen4_moe", "qwen4_moe_text", False),
        ("qwen3_5_moe", "qwen3_5_moe_text", True),
        ("qwen3_6_moe", "qwen3_6_moe_text", True),
        ("qwen3_moe", None, True),
        ("qwen3", None, True),
        ("llama", None, True),
    ],
)
def test_target_uses_final_norm_detection(
    tmp_path,
    model_type: str,
    text_model_type: str | None,
    expected_uses_norm: bool,
) -> None:
    raw = {"model_type": model_type}
    if text_model_type is not None:
        raw["text_config"] = {"model_type": text_model_type, "num_hidden_layers": 40}
    else:
        raw["num_hidden_layers"] = 40

    assert target_uses_final_norm(raw) is expected_uses_norm
    cfg_dir = tmp_path / f"{model_type}_{text_model_type or 'flat'}"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    assert target_uses_final_norm(cfg_dir) is expected_uses_norm
    assert (
        target_uses_final_norm(load_local_target_config(cfg_dir)) is expected_uses_norm
    )
    assert NO_FINAL_NORM_MODEL_TYPES >= {
        "qwen4",
        "qwen4_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
    }


def test_qwen4_checkpoint_key_resolution_and_dot_boundary_guards(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.checkpoint_tensor import (
        resolve_checkpoint_key,
        resolve_final_norm_key,
        resolve_lm_head_key,
    )
    from verl_speco.models.eagle.base import resolve_embedding_key

    # Exact Qwen4-35B-A3B safetensors key patterns: no language final norm,
    # plus vision/merger/PLE/HC/MTP decoys that must never hijack model.norm.weight.
    qwen4_keys = {
        "model.language_model.embed_tokens.weight": torch.randn(16, 8),
        "lm_head.weight": torch.randn(16, 8),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.randn(32),
        "model.language_model.layers.0.linear_attn.norm.weight": torch.randn(8),
        "model.language_model.layers.1.ple.norm_conv.weight": torch.randn(8),
        "model.language_model.layers.39.self_attn.q_norm.weight": torch.randn(8),
        "model.visual.blocks.0.norm1.weight": torch.randn(8),
        "model.visual.merger.norm.weight": torch.randn(8),
        "mtp.hyper_connection_mixer.hc_norm.weight": torch.randn(32),
        "mtp.layers.0.self_attn.q_norm.weight": torch.randn(8),
        "mtp.norm.weight": torch.randn(8),
        "model.custom_embed_tokens.weight": torch.randn(16, 8),
        "model.custom_lm_head.weight": torch.randn(16, 8),
    }
    ckpt_dir = tmp_path / "qwen4_ckpt"
    ckpt_dir.mkdir()
    safetensors_torch.save_file(
        qwen4_keys, str(ckpt_dir / "model-00001-of-00001.safetensors")
    )
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    key: "model-00001-of-00001.safetensors" for key in qwen4_keys
                }
            }
        ),
        encoding="utf-8",
    )

    assert (
        resolve_embedding_key(str(ckpt_dir))
        == "model.language_model.embed_tokens.weight"
    )
    assert resolve_lm_head_key(str(ckpt_dir)) == "lm_head.weight"
    assert resolve_final_norm_key(str(ckpt_dir)) is None
    assert resolve_checkpoint_key("model.norm.weight", qwen4_keys.keys()) is None

    # Partial segment names must never match across dot boundaries.
    partial_only = {
        "mtp.layers.0.self_attn.q_norm.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.audio.final_norm.weight",
        "model.custom_embed_tokens.weight",
        "model.custom_lm_head.weight",
    }
    assert resolve_checkpoint_key("model.norm.weight", partial_only) is None
    assert resolve_checkpoint_key("embed_tokens.weight", partial_only) is None
    assert resolve_checkpoint_key("lm_head.weight", partial_only) is None

    # Ambiguous suffix matches must fail closed rather than picking arbitrarily.
    assert (
        resolve_checkpoint_key(
            "model.embed_tokens.weight",
            ["alpha.embed_tokens.weight", "beta.embed_tokens.weight", "embed.weight"],
        )
        is None
    )


def test_qwen3_5_and_gemma3_multimodal_final_norm_regression_guard() -> None:
    pytest.importorskip("torch")
    from verl_speco.checkpoint_tensor import resolve_checkpoint_key

    qwen36_keys = [
        "mtp.norm.weight",
        "model.visual.merger.norm.weight",
        "model.language_model.layers.0.linear_attn.norm.weight",
        "model.language_model.norm.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ]
    assert (
        resolve_checkpoint_key("model.norm.weight", qwen36_keys)
        == "model.language_model.norm.weight"
    )
    assert (
        resolve_checkpoint_key("model.embed_tokens.weight", qwen36_keys)
        == "model.language_model.embed_tokens.weight"
    )
    assert resolve_checkpoint_key("lm_head.weight", qwen36_keys) == "lm_head.weight"

    gemma3_keys = [
        "vision_tower.vision_model.norm.weight",
        "language_model.model.norm.weight",
    ]
    assert (
        resolve_checkpoint_key("model.norm.weight", gemma3_keys)
        == "language_model.model.norm.weight"
    )


def _hide_qwen4_from_config_mapping(monkeypatch) -> None:
    """Simulate older Transformers builds that do not register qwen4_moe."""
    from transformers.models.auto import configuration_auto

    base_mapping = configuration_auto.CONFIG_MAPPING
    hidden = {"qwen4_moe", "qwen4_moe_text"}

    class _FilteredConfigMapping:
        def __contains__(self, key: object) -> bool:
            if isinstance(key, str) and key.lower() in hidden:
                return False
            return key in base_mapping

        def __getitem__(self, key: str):
            if isinstance(key, str) and key.lower() in hidden:
                raise KeyError(key)
            return base_mapping[key]

        def __getattr__(self, name: str):
            return getattr(base_mapping, name)

    monkeypatch.setattr(configuration_auto, "CONFIG_MAPPING", _FilteredConfigMapping())


def test_qwen4_40_layer_standalone_and_oldlogprob_layer_ids_and_replay(
    tmp_path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_oldlogprob_aux_layer_ids,
    )
    from verl_speco.trainer.feature_store import DraftReplaySample
    from verl_speco.trainer.target_feature_replay import (
        FeatureContract,
        feature_from_vllm_payload,
        load_vllm_final_norm,
    )

    target_dir = tmp_path / "qwen4_35b"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )

    assert resolve_local_num_hidden_layers(target_dir) == 40
    local_cfg = load_local_target_config(target_dir)
    assert local_cfg is not None
    assert resolve_num_hidden_layers_from_config(local_cfg) == 40
    text_cfg = extract_target_text_config(local_cfg)
    assert text_cfg.hidden_size == 2048
    assert text_cfg.head_dim == 256
    assert text_cfg.num_attention_heads == 16
    assert text_cfg.num_key_value_heads == 2
    assert text_cfg.vocab_size == 248320

    assert normalize_standalone_layer_ids("DSPARK", None, [2, 10, 20, 30, 37]) == (
        (1, 9, 19, 29, 36),
        (2, 10, 20, 30, 37),
    )
    drafter_cfg = {
        "speculative_algorithm": "DSPARK",
        "training": {"dspark_num_target_layers": 5},
    }
    assert resolve_oldlogprob_aux_layer_ids(
        drafter_cfg, target_num_hidden_layers=40
    ) == [1, 10, 19, 28, 37]

    # Simulate an older Transformers build that does not know qwen4_moe.
    import transformers

    _hide_qwen4_from_config_mapping(monkeypatch)

    def _refuse(*args, **kwargs):
        raise ValueError("Unrecognized model_type 'qwen4_moe'")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _refuse)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", _refuse)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        norm = load_vllm_final_norm(str(target_dir), dtype=torch.float32)

    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert type(norm) is torch.nn.Identity
    assert norm._speco_target_num_hidden_layers == 40

    rows, hidden_size = 4, 8
    raw = torch.randn(rows, 3, hidden_size) * 3.0
    request = DraftReplaySample(
        input_ids=torch.arange(rows, dtype=torch.long),
        loss_mask=torch.ones(rows, dtype=torch.float32),
        attention_mask=torch.ones(rows, dtype=torch.bool),
        position_ids=torch.arange(rows, dtype=torch.long),
        feature_positions=torch.arange(rows, dtype=torch.long),
        draft_position_ids=torch.arange(1, rows + 1, dtype=torch.long),
    )
    contract = FeatureContract(
        algorithm="DSPARK",
        target_layer_ids=[1, 9],
        vllm_aux_hidden_state_layer_ids=[2, 10],
        hidden_states_layout="dflash_aux_plus_last",
        dtype=torch.float32,
        target_model_id=str(target_dir),
        target_model_revision=None,
        tokenizer_fingerprint="unit",
        target_num_hidden_layers=40,
    )
    sample = feature_from_vllm_payload(
        {"token_ids": torch.arange(rows, dtype=torch.long), "hidden_states": raw},
        request,
        contract,
        final_norm=norm,
    )
    assert (
        sample.hidden_states[:, 2 * hidden_size :] - raw[:, 2]
    ).abs().max().item() == 0.0


def test_qwen4_fallback_config_geometry_and_bounded_rotary_init(
    tmp_path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    import transformers

    from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    target_dir = tmp_path / "qwen4_35b_meta"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )

    _hide_qwen4_from_config_mapping(monkeypatch)

    def _refuse(*args, **kwargs):
        raise ValueError("Unrecognized model_type 'qwen4_moe'")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _refuse)

    cfg = SimpleNamespace(
        model=SimpleNamespace(path=str(target_dir), trust_remote_code=False),
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                model_path="",
                training={
                    "dspark_num_hidden_layers": 5,
                    "dspark_num_target_layers": 5,
                    "dspark_mask_token_id": 248077,
                },
            )
        ),
    )
    backend = DSparkTrainerBackend(cfg, cfg.model)
    target_hf_cfg = backend._get_target_hf_config()
    draft_cfg = backend._build_fallback_config(target_hf_cfg)

    assert draft_cfg.hidden_size == 2048
    assert draft_cfg.head_dim == 256
    assert draft_cfg.num_attention_heads == 16
    assert draft_cfg.num_key_value_heads == 2
    assert draft_cfg.intermediate_size == 2048 * 4
    assert draft_cfg.num_target_layers == 40
    assert draft_cfg.target_num_hidden_layers == 40
    assert draft_cfg.vocab_size == 248320
    assert draft_cfg.rope_theta == pytest.approx(10000000.0)
    assert draft_cfg.max_position_embeddings == 1048576
    assert draft_cfg.architectures == ["Qwen3DSparkModel"]

    # 1M max_position_embeddings must not eagerly allocate a multi-GiB RoPE cache.
    rotary = DFlashRotaryEmbedding(
        dim=256, max_position_embeddings=1048576, base=10000000.0
    )
    assert rotary.max_seq_len_cached == DFlashRotaryEmbedding._MAX_INITIAL_CACHE_LEN
    cos_small, sin_small = rotary(torch.zeros(1, 1, 16, 256), seq_len=16)
    assert cos_small.shape == (1, 1, 16, 256)
    assert sin_small.shape == (1, 1, 16, 256)


def test_qwen4_dspark_backend_e2e_no_final_norm_training_and_export(
    tmp_path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    import transformers

    from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
    from verl_speco.integration.vllm_runtime import _validate_vllm_dflash_drafter_config
    from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    torch.manual_seed(0)
    hidden_size = 16
    head_dim = 16  # Deliberately != hidden_size // num_attention_heads (16 // 2 = 8)
    vocab_size = 64
    num_layers = 40

    target_dir = tmp_path / "qwen4_target"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(
            _qwen4_35b_config_dict(
                hidden_size=hidden_size,
                head_dim=head_dim,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=num_layers,
                vocab_size=vocab_size,
                max_position_embeddings=262144,
            )
        ),
        encoding="utf-8",
    )

    embed_weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32)
    lm_head_weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32)
    tensors = {
        "model.language_model.embed_tokens.weight": embed_weight,
        "lm_head.weight": lm_head_weight,
        "model.visual.merger.norm.weight": torch.randn(hidden_size),
        "model.language_model.layers.0.linear_attn.norm.weight": torch.randn(
            hidden_size
        ),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.randn(
            4 * hidden_size
        ),
        "mtp.layers.0.self_attn.q_norm.weight": torch.randn(head_dim),
    }
    safetensors_torch.save_file(
        tensors, str(target_dir / "model-00001-of-00001.safetensors")
    )
    (target_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}
        ),
        encoding="utf-8",
    )

    # Ensure build_model runs on CPU and survives Transformers without qwen4_moe.
    monkeypatch.setattr("verl.utils.device.get_device_name", lambda: "cpu")
    _hide_qwen4_from_config_mapping(monkeypatch)

    def _refuse(*args, **kwargs):
        raise ValueError("Unrecognized model_type 'qwen4_moe'")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _refuse)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", _refuse)

    training_cfg = {
        "mode": "offline",
        "use_logits": False,
        "feature_store": {"type": "ray_reference"},
        "transfer_queue": {
            "expected_feature": {
                "payload_kind": "vllm_reference",
                "hidden_states_layout": "dflash_aux_plus_last",
            }
        },
        "dspark_block_size": 4,
        "dspark_num_anchors": 4,
        "dspark_num_hidden_layers": 1,
        "dspark_num_target_layers": 5,
        "dspark_target_layer_ids": [1, 9, 19, 29, 36],
        "dspark_mask_token_id": vocab_size - 1,
        "dspark_markov_rank": 8,
        "dspark_markov_head_type": "vanilla",
        "dspark_ce_loss_alpha": 0.1,
        "dspark_l1_loss_alpha": 0.9,
        "dspark_confidence_head_alpha": 1.0,
        "dspark_confidence_loss_alpha": 1.0,
        "dspark_confidence_head_with_markov": True,
        "dspark_distribution_loss_impl": "eager",
    }
    model_cfg = {
        "path": str(target_dir),
        "trust_remote_code": False,
    }
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            path=str(target_dir),
            trust_remote_code=False,
            get=model_cfg.get,
        ),
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                model_path="",
                training=training_cfg,
            )
        ),
    )
    backend = DSparkTrainerBackend(cfg, cfg.model)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        training_model, drafter_config = backend.build_model()

    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert type(training_model.verifier_norm) is torch.nn.Identity
    assert drafter_config.head_dim == head_dim
    assert drafter_config.num_target_layers == num_layers
    assert drafter_config.target_layer_ids == [1, 9, 19, 29, 36]
    assert training_model.draft_model.layers[0].self_attn.head_dim == head_dim
    assert torch.equal(training_model.draft_model.embed_tokens.weight, embed_weight)
    assert not training_model.draft_model.embed_tokens.weight.requires_grad
    assert torch.equal(backend.target_lm_head.fc.weight, lm_head_weight)
    assert not backend.target_lm_head.fc.weight.requires_grad

    # Exact target_lm_head(h) parity with Identity verifier_norm (max_diff == 0.0).
    probe_h = torch.randn(2, 6, hidden_size) * 3.5
    direct_logits = backend.target_lm_head(probe_h)
    via_verifier_logits = torch.nn.functional.linear(
        training_model.verifier_norm(probe_h), backend.target_lm_head.fc.weight
    )
    assert (direct_logits - via_verifier_logits).abs().max().item() == 0.0

    # End-to-end compute_loss + backward on raw_target_residual Qwen4 hidden states.
    bsz, seq_len = 2, 12
    batch = {
        "input_ids": torch.randint(0, vocab_size - 1, (bsz, seq_len)),
        "hidden_states": torch.randn(bsz, seq_len, 5 * hidden_size),
        "target_last_hidden_states": torch.randn(bsz, seq_len, hidden_size) * 2.5,
        "loss_mask": torch.ones(bsz, seq_len, dtype=torch.float32),
        "last_hidden_state_norm": "raw_target_residual",
        "hidden_source": "standalone_vllm_reference",
    }
    output = backend.compute_loss(training_model, batch, 0)
    loss = output["total_local_ploss"] / output["local_num_tokens"].clamp_min(1.0)
    assert torch.isfinite(loss)
    loss.backward()

    assert training_model.draft_model.fc.weight.grad is not None
    assert training_model.draft_model.fc.weight.grad.abs().sum().item() > 0.0
    assert training_model.draft_model.markov_head.markov_w2.weight.grad is not None
    assert (
        training_model.draft_model.markov_head.markov_w2.weight.grad.abs().sum().item()
        > 0.0
    )
    assert training_model.draft_model.confidence_head.proj.weight.grad is not None
    assert (
        training_model.draft_model.confidence_head.proj.weight.grad.abs().sum().item()
        > 0.0
    )
    assert training_model.draft_model.embed_tokens.weight.grad is None
    assert backend.target_lm_head.fc.weight.grad is None

    # Export checkpoint -> standalone runtime config rewrite -> reload -> exact parity 0.0.
    export_dir = tmp_path / "exported_dspark"
    training_model.draft_model.save_pretrained(export_dir, safe_serialization=False)
    trainer_stub = SimpleNamespace(
        backend=backend,
        config=cfg,
    )
    _rewrite_standalone_block_runtime_config(trainer_stub, str(export_dir))

    exported_cfg = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    assert exported_cfg["model_type"] == "qwen3"
    assert exported_cfg["architectures"] == ["Qwen3DSparkModel"]
    assert exported_cfg["head_dim"] == head_dim
    assert exported_cfg["target_layer_ids"] == [1, 9, 19, 29, 36]
    assert exported_cfg["eagle_aux_hidden_state_layer_ids"] == [2, 10, 20, 30, 37]
    assert exported_cfg["aux_hidden_state"] == "block_input"
    assert exported_cfg["dflash_config"]["aux_hidden_state"] == "block_input"
    assert exported_cfg["dspark_config"]["aux_hidden_state"] == "block_input"
    assert exported_cfg["dflash_config"]["target_layer_ids"] == [1, 9, 19, 29, 36]
    assert exported_cfg["dspark_config"]["target_layer_ids"] == [1, 9, 19, 29, 36]
    assert exported_cfg["enable_confidence_head"] is True
    assert exported_cfg["markov_head_type"] == "vanilla"
    assert exported_cfg["confidence_head_with_markov"] is True

    # Default-valued cold-start DSparkConfig.to_diff_dict() must keep full keys
    # so vLLM Qwen3DSparkModel never sees missing defaults after model_type rewrite.
    default_diff = DSparkConfig().to_diff_dict()
    for required_key in (
        "architectures",
        "block_size",
        "markov_rank",
        "markov_head_type",
        "enable_confidence_head",
        "confidence_head_with_markov",
        "num_hidden_layers",
        "rms_norm_eps",
    ):
        assert required_key in default_diff, f"to_diff_dict stripped {required_key!r}"

    # vLLM runtime validator accepts the exported Qwen4 DSpark checkpoint cleanly.
    _validate_vllm_dflash_drafter_config(
        str(export_dir), algorithm="DSPARK", num_speculative_tokens=4
    )

    # Reload via DSparkConfig + DSparkDraftModel and verify bitwise forward parity.
    reloaded_cfg = DSparkConfig.from_dspark_pretrained(str(export_dir))
    assert reloaded_cfg.head_dim == head_dim
    assert reloaded_cfg.target_layer_ids == [1, 9, 19, 29, 36]
    reloaded_model = DSparkDraftModel(reloaded_cfg)
    reloaded_state = backend._normalize_draft_state_dict(
        backend._load_draft_state_dict(str(export_dir))
    )
    backend._load_draft_checkpoint(
        reloaded_model, str(export_dir), normalized_state=reloaded_state
    )
    reloaded_model.load_embedding(str(target_dir))

    training_model.draft_model.eval()
    reloaded_model.eval()
    with torch.no_grad():
        aux_inputs = [torch.randn(1, 6, hidden_size) for _ in range(5)]
        ctx_a = training_model.draft_model.extract_context_feature(aux_inputs)
        ctx_b = reloaded_model.extract_context_feature(aux_inputs)
        draft_ids = torch.randint(0, vocab_size, (1, 4))
        draft_pos = torch.arange(4).unsqueeze(0)
        ctx_pos = torch.arange(6).unsqueeze(0)
        out_a = training_model.draft_model(
            draft_input_ids=draft_ids,
            context_feature=ctx_a,
            draft_position_ids=draft_pos,
            context_position_ids=ctx_pos,
        )
        out_b = reloaded_model(
            draft_input_ids=draft_ids,
            context_feature=ctx_b,
            draft_position_ids=draft_pos,
            context_position_ids=ctx_pos,
        )
    assert (out_a - out_b).abs().max().item() == 0.0


def test_qwen4_dspark_null_num_target_layers_falls_back_to_target_depth():
    """Pretrained configs with ``num_target_layers: null`` must resolve to target depth."""
    from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
    from verl_speco.models.dspark import DSparkConfig

    cfg = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(training={"dspark_num_target_layers": 5})
        )
    )
    backend = DSparkTrainerBackend(cfg, SimpleNamespace(path="/unused"))
    draft_cfg = DSparkConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=None,
        num_context_layers=5,
        target_hidden_size=32,
        target_num_hidden_layers=40,
        target_layer_ids=[1, 9, 19, 29, 36],
        mask_token_id=63,
    )
    target_hf_config = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=32, num_hidden_layers=40)
    )
    backend._normalize_dflash_config(
        draft_cfg,
        target_hf_config=target_hf_config,
        normalized_state=None,
        spec_model_path="<null-num-target-layers>",
    )
    assert draft_cfg.num_target_layers == 40
    assert draft_cfg.num_context_layers == 5
    assert draft_cfg.target_layer_ids == [1, 9, 19, 29, 36]


def test_qwen4_standalone_launcher_sets_block_input_aux_hidden_state(tmp_path):
    """Standalone launcher passes ``aux_hidden_state='block_input'`` only for no-final-norm targets."""
    from verl_speco.standalone_tq_training_launcher import (
        PipelineConfig,
        build_pipeline_commands,
    )

    qwen4_dir = tmp_path / "qwen4"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 40}}
        ),
        encoding="utf-8",
    )
    qwen3_dir = tmp_path / "qwen3"
    qwen3_dir.mkdir()
    (qwen3_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 36}),
        encoding="utf-8",
    )
    prompts = tmp_path / "train.jsonl"
    prompts.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    def _spec_cfg(model_dir, target_ids, aux_ids):
        pipe_cfg = PipelineConfig(
            input_path=str(prompts),
            model_path=str(model_dir),
            tokenizer_path=str(model_dir),
            algorithm="DSPARK",
            target_layer_ids=target_ids,
            vllm_aux_hidden_state_layer_ids=aux_ids,
            vllm_endpoints=("http://127.0.0.1:8000/v1",),
            run_id="qwen4-test-run",
        )
        cmds = build_pipeline_commands(
            pipe_cfg,
            [],
            ray_address="127.0.0.1:6379",
            env={},
        )
        vllm_cmd = cmds.vllm
        assert vllm_cmd is not None
        idx = vllm_cmd.index("--speculative-config")
        return json.loads(vllm_cmd[idx + 1])

    q4_spec = _spec_cfg(qwen4_dir, (1, 9, 19, 29, 36), (2, 10, 20, 30, 37))
    assert (
        q4_spec["draft_model_config"]["hf_config"]["aux_hidden_state"] == "block_input"
    )
    assert q4_spec["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [2, 10, 20, 30, 37, 40]

    q3_spec = _spec_cfg(qwen3_dir, (0, 8, 16, 24, 32), (1, 9, 17, 25, 33))
    assert "aux_hidden_state" not in q3_spec["draft_model_config"]["hf_config"]


def test_target_head_falls_back_only_for_absent_keys(tmp_path):
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import save_file

    from verl_speco.models.target.target_head import TargetHead

    embedding = torch.arange(32, dtype=torch.float32).view(8, 4)
    key = "model.embed_tokens.weight"
    save_file({key: embedding}, tmp_path / "model.safetensors")
    head = TargetHead.from_pretrained(str(tmp_path))
    torch.testing.assert_close(head.fc.weight, embedding)

    # Sharded checkpoint without lm_head.weight legitimately falls back to embedding.
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors"}}), encoding="utf-8"
    )
    sharded_head = TargetHead.from_pretrained(str(tmp_path))
    torch.testing.assert_close(sharded_head.fc.weight, embedding)

    # Once an index names a head shard, an unreadable shard must fail closed.
    weight_map = {"lm_head.weight": "head.safetensors", key: "model.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError):
        TargetHead.from_pretrained(str(tmp_path))
    (tmp_path / "head.safetensors").write_bytes(b"corrupt")
    with pytest.raises(SafetensorError):
        TargetHead.from_pretrained(str(tmp_path))


def test_qwen4_rotary_extension_preserves_fp32_precision_for_bf16_and_fp16() -> None:
    """Extending the capped RoPE cache past 32768 must keep FP32 precision in BF16/FP16."""
    torch = pytest.importorskip("torch")
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    dim = 256
    base = 10000000.0
    seq_len = DFlashRotaryEmbedding._MAX_INITIAL_CACHE_LEN + 2
    ref_inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    ref_t = torch.arange(seq_len - 2, seq_len, dtype=torch.float32)
    ref_emb = torch.cat(
        (torch.outer(ref_t, ref_inv_freq), torch.outer(ref_t, ref_inv_freq)), dim=-1
    )
    ref_cos_fp32 = ref_emb.cos()[None, None, :, :]
    ref_sin_fp32 = ref_emb.sin()[None, None, :, :]

    for dtype in (torch.bfloat16, torch.float16):
        rotary = DFlashRotaryEmbedding(
            dim=dim, max_position_embeddings=1048576, base=base
        ).to(dtype)
        assert rotary.max_seq_len_cached == DFlashRotaryEmbedding._MAX_INITIAL_CACHE_LEN

        x = torch.zeros(1, 1, 1, dim, dtype=dtype)
        if dtype == torch.bfloat16:
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                cos, sin = rotary(x, seq_len=seq_len)
        else:
            cos, sin = rotary(x, seq_len=seq_len)

        assert cos.dtype == dtype
        assert sin.dtype == dtype
        assert rotary.max_seq_len_cached == seq_len
        assert not torch.equal(cos[:, :, 32768], cos[:, :, 32769])
        assert not torch.equal(sin[:, :, 32768], sin[:, :, 32769])
        torch.testing.assert_close(
            cos[:, :, 32768:32770], ref_cos_fp32.to(dtype), atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            sin[:, :, 32768:32770], ref_sin_fp32.to(dtype), atol=0.0, rtol=0.0
        )


def test_qwen4_export_overrides_conflicting_source_aux_hidden_state(
    tmp_path, caplog
) -> None:
    """Qwen4 export aligns aux_hidden_state='block_input' even when source says block_output."""
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    import logging

    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    qwen4_dir = tmp_path / "qwen4"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )
    qwen3_dir = tmp_path / "qwen3"
    qwen3_dir.mkdir()
    (qwen3_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 36}), encoding="utf-8"
    )

    source_dir = tmp_path / "source_drafter"
    source_dir.mkdir()
    source_cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3DSparkModel"],
        "aux_hidden_state": "block_output",
        "target_layer_ids": [1, 9, 19, 29, 36],
        "eagle_aux_hidden_state_layer_ids": [2, 10, 20, 30, 37],
        "dflash_config": {
            "aux_hidden_state": "block_output",
            "target_layer_ids": [1, 9, 19, 29, 36],
        },
        "dspark_config": {
            "aux_hidden_state": "block_output",
            "target_layer_ids": [1, 9, 19, 29, 36],
        },
    }
    (source_dir / "config.json").write_text(json.dumps(source_cfg), encoding="utf-8")

    def _run_export(target_dir, ckpt_name):
        ckpt_dir = tmp_path / ckpt_name
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "dspark",
                    "architectures": ["DSparkDraftModel"],
                    "aux_hidden_state": "block_output",
                    "target_layer_ids": [1, 9, 19, 29, 36],
                    "dflash_config": {"aux_hidden_state": "block_output"},
                    "dspark_config": {"aux_hidden_state": "block_output"},
                }
            ),
            encoding="utf-8",
        )
        trainer_stub = SimpleNamespace(
            backend=SimpleNamespace(model_type="dspark"),
            config=SimpleNamespace(
                model=SimpleNamespace(path=str(target_dir)),
                rollout=SimpleNamespace(
                    drafter=SimpleNamespace(
                        model_path=str(source_dir),
                        training={"dspark_target_layer_ids": [1, 9, 19, 29, 36]},
                    )
                ),
            ),
        )
        _rewrite_standalone_block_runtime_config(trainer_stub, str(ckpt_dir))
        return (
            json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8")),
            json.loads(
                (ckpt_dir / "speco_training_config.json").read_text(encoding="utf-8")
            ),
        )

    with caplog.at_level(logging.WARNING):
        q4_runtime, q4_training = _run_export(qwen4_dir, "qwen4_ckpt")
    assert q4_runtime["aux_hidden_state"] == "block_input"
    assert q4_runtime["dflash_config"]["aux_hidden_state"] == "block_input"
    assert q4_runtime["dspark_config"]["aux_hidden_state"] == "block_input"
    assert q4_training["aux_hidden_state"] == "block_input"
    assert q4_training["dflash_config"]["aux_hidden_state"] == "block_input"
    assert q4_training["dspark_config"]["aux_hidden_state"] == "block_input"
    assert "block_output" in caplog.text and "block_input" in caplog.text

    q3_runtime, _ = _run_export(qwen3_dir, "qwen3_ckpt")
    assert q3_runtime["aux_hidden_state"] == "block_output"
    assert q3_runtime["dflash_config"]["aux_hidden_state"] == "block_output"
    assert q3_runtime["dspark_config"]["aux_hidden_state"] == "block_output"


def test_target_architecture_three_state_resolution_hub_id_unreadable_and_local_qwen4(
    tmp_path, monkeypatch, caplog
) -> None:
    """Distinguish confirmed final-norm, confirmed no-final-norm, and unresolved states."""
    import logging
    from pathlib import Path

    import huggingface_hub

    from verl_speco.standalone_tq_training_launcher import (
        PipelineConfig,
        build_pipeline_commands,
    )
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )
    from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")

    qwen4_dir = tmp_path / "local_qwen4"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )
    qwen3_dir = tmp_path / "local_qwen3"
    qwen3_dir.mkdir()
    (qwen3_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 36}),
        encoding="utf-8",
    )
    corrupt_dir = tmp_path / "corrupt_cfg"
    corrupt_dir.mkdir()
    (corrupt_dir / "config.json").write_text("{not-valid-json", encoding="utf-8")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    typeless_dir = tmp_path / "typeless_cfg"
    typeless_dir.mkdir()
    (typeless_dir / "config.json").write_text(
        json.dumps({"num_hidden_layers": 40}), encoding="utf-8"
    )
    unreadable_dir = tmp_path / "unreadable_cfg"
    unreadable_dir.mkdir()
    unreadable_file = unreadable_dir / "config.json"
    unreadable_file.write_text(json.dumps(_qwen4_35b_config_dict()), encoding="utf-8")

    # 1. Local Qwen4 and standard Qwen3 resolve cleanly.
    q4_spec = resolve_target_feature_spec(qwen4_dir)
    assert q4_spec.is_resolved is True
    assert q4_spec.uses_final_norm is False
    assert q4_spec.aux_hidden_state == "block_input"
    assert target_uses_final_norm(qwen4_dir) is False
    assert target_aux_hidden_state_mode(qwen4_dir) == "block_input"

    q3_spec = resolve_target_feature_spec(qwen3_dir)
    assert q3_spec.is_resolved is True
    assert q3_spec.uses_final_norm is True
    assert q3_spec.aux_hidden_state == DEFAULT_AUX_HIDDEN_STATE
    assert target_uses_final_norm(qwen3_dir) is True
    assert target_aux_hidden_state_mode(qwen3_dir) == "block_output"

    # 2. Unreadable / malformed / empty / missing-model_type local configs are
    # explicitly unresolved (None), never silently treated as confirmed final-norm.
    assert target_uses_final_norm(corrupt_dir) is None
    assert target_aux_hidden_state_mode(corrupt_dir) is None
    assert resolve_target_feature_spec(corrupt_dir).is_resolved is False
    assert target_uses_final_norm(empty_dir) is None
    assert target_uses_final_norm(typeless_dir) is None
    assert target_aux_hidden_state_mode(typeless_dir) is None

    orig_read_text = Path.read_text

    def _deny_unreadable(self, *args, **kwargs):
        if self == unreadable_file:
            raise PermissionError("Permission denied")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _deny_unreadable)
    assert target_uses_final_norm(unreadable_dir) is None
    assert target_aux_hidden_state_mode(unreadable_dir) is None

    # 3. Uncached Hub repo ID returns None (unresolved), never silently True.
    uncached_repo = "Qwen/Qwen4-35B-A3B-Uncached-UnitTest"
    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda *a, **kw: None
    )
    assert target_uses_final_norm(uncached_repo) is None
    assert target_aux_hidden_state_mode(uncached_repo) is None
    assert resolve_target_feature_spec(uncached_repo).is_resolved is False

    prompts = tmp_path / "train.jsonl"
    prompts.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    def _pipe_cfg(model_path: str, algorithm: str = "DSPARK") -> PipelineConfig:
        return PipelineConfig(
            input_path=str(prompts),
            model_path=model_path,
            tokenizer_path=model_path,
            algorithm=algorithm,
            target_layer_ids=(1, 9, 19, 29, 36),
            vllm_aux_hidden_state_layer_ids=(2, 10, 20, 30, 37),
            vllm_endpoints=("http://127.0.0.1:8000/v1",),
            run_id="three-state-run",
        )

    # Uncached Hub ID without target_config logs a warning instead of silently
    # claiming confirmed final-norm / block_output.
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        cmds_uncached = build_pipeline_commands(
            _pipe_cfg(uncached_repo), [], ray_address="127.0.0.1:6379", env={}
        )
    assert "Could not identify target architecture" in caplog.text
    assert cmds_uncached.vllm is not None
    spec_uncached = json.loads(
        cmds_uncached.vllm[cmds_uncached.vllm.index("--speculative-config") + 1]
    )
    assert "aux_hidden_state" not in spec_uncached["draft_model_config"]["hf_config"]

    # Reusing an already-loaded target HF config resolves Hub ID cleanly (both
    # depth=40 and aux_hidden_state='block_input') with no warning.
    loaded_qwen4_cfg = load_local_target_config(qwen4_dir)
    assert loaded_qwen4_cfg is not None
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        cmds_reused = build_pipeline_commands(
            _pipe_cfg(uncached_repo),
            [],
            ray_address="127.0.0.1:6379",
            env={},
            target_config=loaded_qwen4_cfg,
        )
    assert "Could not identify target architecture" not in caplog.text
    assert cmds_reused.vllm is not None
    spec_reused = json.loads(
        cmds_reused.vllm[cmds_reused.vllm.index("--speculative-config") + 1]
    )
    assert (
        spec_reused["draft_model_config"]["hf_config"]["aux_hidden_state"]
        == "block_input"
    )
    assert spec_reused["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [2, 10, 20, 30, 37, 40]

    # Cached Hub repo ID resolves Qwen4 directly from local HF cache.
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: (
            str(qwen4_dir / "config.json")
            if repo_id == uncached_repo and filename == "config.json"
            else None
        ),
    )
    assert target_uses_final_norm(uncached_repo) is False
    assert target_aux_hidden_state_mode(uncached_repo) == "block_input"
    cmds_cached = build_pipeline_commands(
        _pipe_cfg(uncached_repo), [], ray_address="127.0.0.1:6379", env={}
    )
    assert cmds_cached.vllm is not None
    spec_cached = json.loads(
        cmds_cached.vllm[cmds_cached.vllm.index("--speculative-config") + 1]
    )
    assert (
        spec_cached["draft_model_config"]["hf_config"]["aux_hidden_state"]
        == "block_input"
    )

    # Corrupt / unreadable local config fails closed in launcher (including DFLASH2).
    for bad_dir in (corrupt_dir, unreadable_dir):
        for algo in ("DSPARK", "DFLASH2"):
            with pytest.raises(ValueError):
                build_pipeline_commands(
                    _pipe_cfg(str(bad_dir), algorithm=algo),
                    [],
                    ray_address="127.0.0.1:6379",
                    env={},
                )

    # load_vllm_final_norm reuses already-loaded target_config for uncached Hub ID
    # without touching AutoConfig or disk, and fails closed on corrupt local config.
    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda *a, **kw: None
    )
    norm_from_cfg = load_vllm_final_norm(
        uncached_repo, dtype=torch.float32, target_config=loaded_qwen4_cfg
    )
    assert type(norm_from_cfg) is torch.nn.Identity
    assert norm_from_cfg._speco_target_num_hidden_layers == 40

    with pytest.raises((OSError, ValueError)):
        load_vllm_final_norm(str(corrupt_dir), dtype=torch.float32)

    # Standalone export reuses already-loaded HF config on backend even when
    # config.model.path is an uncached Hub ID, and warns when unresolved.
    export_reused = tmp_path / "export_reused_hub"
    export_reused.mkdir()
    (export_reused / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark",
                "architectures": ["DSparkDraftModel"],
                "target_layer_ids": [1, 9, 19, 29, 36],
            }
        ),
        encoding="utf-8",
    )
    trainer_reused = SimpleNamespace(
        backend=SimpleNamespace(
            model_type="dspark",
            target_model_config=SimpleNamespace(hf_config=loaded_qwen4_cfg),
        ),
        config=SimpleNamespace(
            model=SimpleNamespace(path=uncached_repo),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path="",
                    training={"dspark_target_layer_ids": [1, 9, 19, 29, 36]},
                )
            ),
        ),
    )
    _rewrite_standalone_block_runtime_config(trainer_reused, str(export_reused))
    exported_reused_cfg = json.loads(
        (export_reused / "config.json").read_text(encoding="utf-8")
    )
    assert exported_reused_cfg["aux_hidden_state"] == "block_input"

    export_unknown = tmp_path / "export_unknown_hub"
    export_unknown.mkdir()
    (export_unknown / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark",
                "architectures": ["DSparkDraftModel"],
                "target_layer_ids": [1, 9, 19, 29, 36],
            }
        ),
        encoding="utf-8",
    )
    trainer_unknown = SimpleNamespace(
        backend=SimpleNamespace(model_type="dspark"),
        config=SimpleNamespace(
            model=SimpleNamespace(path=uncached_repo),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path="",
                    training={"dspark_target_layer_ids": [1, 9, 19, 29, 36]},
                )
            ),
        ),
    )
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        _rewrite_standalone_block_runtime_config(trainer_unknown, str(export_unknown))
    assert "could not identify target architecture" in caplog.text.lower()


def test_final_norm_and_aux_hidden_state_extraction_are_decoupled(
    tmp_path, monkeypatch
) -> None:
    """Final-norm presence and auxiliary hidden-state extraction are independently configurable."""
    from types import MappingProxyType

    import verl_speco.producer.target_config as target_config_mod
    from verl_speco.standalone_tq_training_launcher import (
        PipelineConfig,
        build_pipeline_commands,
    )
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )
    from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")

    # Hypothetical model A: HAS a final norm, yet extracts 'block_input'.
    # Hypothetical model B: has NO final norm, yet extracts standard 'block_output'.
    for qwen4_type in NO_FINAL_NORM_MODEL_TYPES:
        if qwen4_type.startswith("qwen4"):
            assert TARGET_AUX_EXTRACTION_SPECS[qwen4_type].aux_hidden_state == (
                "block_input"
            )

    custom_aux_specs = MappingProxyType(
        {
            **dict(TARGET_AUX_EXTRACTION_SPECS),
            "norm_with_block_input": TargetAuxExtractionSpec(
                aux_hidden_state="block_input"
            ),
        }
    )
    custom_no_norm = NO_FINAL_NORM_MODEL_TYPES | frozenset({"no_norm_block_output"})
    monkeypatch.setattr(
        target_config_mod, "TARGET_AUX_EXTRACTION_SPECS", custom_aux_specs
    )
    monkeypatch.setattr(target_config_mod, "NO_FINAL_NORM_MODEL_TYPES", custom_no_norm)

    spec_a = resolve_target_feature_spec({"model_type": "norm_with_block_input"})
    assert spec_a.is_resolved is True
    assert spec_a.uses_final_norm is True
    assert spec_a.aux_hidden_state == "block_input"
    assert spec_a.aux_extraction == TargetAuxExtractionSpec(
        aux_hidden_state="block_input"
    )

    spec_b = resolve_target_feature_spec({"model_type": "no_norm_block_output"})
    assert spec_b.is_resolved is True
    assert spec_b.uses_final_norm is False
    assert spec_b.aux_hidden_state == "block_output"
    assert target_aux_extraction_spec({"model_type": "no_norm_block_output"}) == (
        TargetAuxExtractionSpec(aux_hidden_state="block_output")
    )

    dir_a = tmp_path / "model_a"
    dir_a.mkdir()
    (dir_a / "config.json").write_text(
        json.dumps({"model_type": "norm_with_block_input", "num_hidden_layers": 32}),
        encoding="utf-8",
    )
    dir_b = tmp_path / "model_b"
    dir_b.mkdir()
    (dir_b / "config.json").write_text(
        json.dumps({"model_type": "no_norm_block_output", "num_hidden_layers": 32}),
        encoding="utf-8",
    )
    prompts = tmp_path / "train.jsonl"
    prompts.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    def _launcher_hf_cfg(model_dir):
        pipe_cfg = PipelineConfig(
            input_path=str(prompts),
            model_path=str(model_dir),
            tokenizer_path=str(model_dir),
            algorithm="DSPARK",
            target_layer_ids=(1, 9, 17),
            vllm_aux_hidden_state_layer_ids=(2, 10, 18),
            vllm_endpoints=("http://127.0.0.1:8000/v1",),
            run_id="decoupled-run",
        )
        cmds = build_pipeline_commands(
            pipe_cfg, [], ray_address="127.0.0.1:6379", env={}
        )
        assert cmds.vllm is not None
        spec = json.loads(cmds.vllm[cmds.vllm.index("--speculative-config") + 1])
        return spec["draft_model_config"]["hf_config"]

    # Model A sets block_input in launcher despite having a final norm.
    launcher_a = _launcher_hf_cfg(dir_a)
    assert launcher_a["aux_hidden_state"] == "block_input"
    assert launcher_a["eagle_aux_hidden_state_layer_ids"] == [2, 10, 18, 32]
    # Model B omits block_input in launcher despite having no final norm.
    launcher_b = _launcher_hf_cfg(dir_b)
    assert "aux_hidden_state" not in launcher_b
    assert launcher_b["eagle_aux_hidden_state_layer_ids"] == [2, 10, 18, 32]

    # Model B still gets nn.Identity for final norm because final norm is independent.
    norm_b = load_vllm_final_norm(str(dir_b), dtype=torch.float32)
    assert type(norm_b) is torch.nn.Identity
    assert norm_b._speco_target_num_hidden_layers == 32

    # Export agrees with launcher on both aux_hidden_state and +1 vLLM layer IDs.
    for target_dir, expected_aux, expected_vllm_ids in (
        (dir_a, "block_input", [2, 10, 18]),
        (dir_b, "block_output", [2, 10, 18]),
    ):
        ckpt_dir = tmp_path / f"ckpt_{target_dir.name}"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "dspark",
                    "architectures": ["DSparkDraftModel"],
                    "aux_hidden_state": "block_output",
                    "target_layer_ids": [1, 9, 17],
                }
            ),
            encoding="utf-8",
        )
        trainer_stub = SimpleNamespace(
            backend=SimpleNamespace(model_type="dspark"),
            config=SimpleNamespace(
                model=SimpleNamespace(path=str(target_dir)),
                rollout=SimpleNamespace(
                    drafter=SimpleNamespace(
                        model_path="",
                        training={"dspark_target_layer_ids": [1, 9, 17]},
                    )
                ),
            ),
        )
        _rewrite_standalone_block_runtime_config(trainer_stub, str(ckpt_dir))
        exported = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        assert exported["aux_hidden_state"] == expected_aux
        assert exported["eagle_aux_hidden_state_layer_ids"] == expected_vllm_ids


def test_autoconfig_fallback_only_for_unregistered_model_type(
    tmp_path, monkeypatch
) -> None:
    """Fallback to LocalTargetConfig only on unregistered model_type; re-raise corrupt known configs."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.producer.target_config import LocalTargetConfig
    from verl_speco.trainer.target_feature_replay import _load_target_config

    assert "qwen3" in CONFIG_MAPPING
    unregistered_type = "custom_unregistered_target_arch_v99"
    assert unregistered_type not in CONFIG_MAPPING

    # 1. Unknown / unregistered architecture falls back cleanly via real AutoConfig.
    unknown_dir = tmp_path / "unknown_arch"
    unknown_dir.mkdir()
    unknown_payload = _qwen4_35b_config_dict()
    unknown_payload["model_type"] = unregistered_type
    unknown_payload["text_config"]["model_type"] = f"{unregistered_type}_text"
    (unknown_dir / "config.json").write_text(
        json.dumps(unknown_payload), encoding="utf-8"
    )

    loaded_direct = load_target_config(str(unknown_dir))
    assert isinstance(loaded_direct, LocalTargetConfig)
    assert loaded_direct.model_type == unregistered_type
    assert loaded_direct.text_config.num_hidden_layers == 40

    loaded_replay = _load_target_config(str(unknown_dir))
    assert isinstance(loaded_replay, LocalTargetConfig)

    dflash_backend = DFlashTrainerBackend(
        SimpleNamespace(),
        SimpleNamespace(path=str(unknown_dir), trust_remote_code=False),
    )
    assert isinstance(dflash_backend._get_target_hf_config(), LocalTargetConfig)

    eagle_backend = Eagle3TrainerBackend(
        SimpleNamespace(),
        SimpleNamespace(path=str(unknown_dir), trust_remote_code=False),
    )
    assert isinstance(eagle_backend._get_target_hf_config(), LocalTargetConfig)

    # A non-dispatch synthetic KeyError matching the unregistered model_type
    # must propagate (never fall back without CONFIG_MAPPING dispatch provenance),
    # whereas a genuine CONFIG_MAPPING[unregistered_type] KeyError falls back.
    class _NonDispatchKeyErrorLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise KeyError(unregistered_type)

    with pytest.raises(KeyError):
        load_target_config(str(unknown_dir), auto_config_cls=_NonDispatchKeyErrorLoader)

    class _DispatchKeyErrorLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return CONFIG_MAPPING[unregistered_type]

    assert isinstance(
        load_target_config(str(unknown_dir), auto_config_cls=_DispatchKeyErrorLoader),
        LocalTargetConfig,
    )

    # 2. Known architecture with corrupted / invalid config MUST raise original error.
    bad_json_dir = tmp_path / "bad_json_known"
    bad_json_dir.mkdir()
    (bad_json_dir / "config.json").write_text("{corrupt-json", encoding="utf-8")
    for loader in (
        lambda: load_target_config(str(bad_json_dir)),
        lambda: _load_target_config(str(bad_json_dir)),
        lambda: DFlashTrainerBackend(
            SimpleNamespace(),
            SimpleNamespace(path=str(bad_json_dir), trust_remote_code=False),
        )._get_target_hf_config(),
        lambda: Eagle3TrainerBackend(
            SimpleNamespace(),
            SimpleNamespace(path=str(bad_json_dir), trust_remote_code=False),
        )._get_target_hf_config(),
    ):
        with pytest.raises((OSError, ValueError)):
            loader()

    # Known architecture (qwen3) with invalid field value causing real ValueError.
    corrupt_qwen3_dir = tmp_path / "corrupt_qwen3"
    corrupt_qwen3_dir.mkdir()
    (corrupt_qwen3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "vocab_size": 64,
                "layer_types": ["bogus_attn", "full_attention"],
            }
        ),
        encoding="utf-8",
    )
    # Confirm Transformers raises a validation error on this known-arch bad field
    # and that none of the entrypoints swallow it into LocalTargetConfig.
    with pytest.raises(Exception) as real_exc_info:
        transformers.AutoConfig.from_pretrained(str(corrupt_qwen3_dir))
    real_exc_type = type(real_exc_info.value)
    assert issubclass(real_exc_type, Exception)
    for loader in (
        lambda: load_target_config(str(corrupt_qwen3_dir)),
        lambda: _load_target_config(str(corrupt_qwen3_dir)),
        lambda: DFlashTrainerBackend(
            SimpleNamespace(),
            SimpleNamespace(path=str(corrupt_qwen3_dir), trust_remote_code=False),
        )._get_target_hf_config(),
        lambda: Eagle3TrainerBackend(
            SimpleNamespace(),
            SimpleNamespace(path=str(corrupt_qwen3_dir), trust_remote_code=False),
        )._get_target_hf_config(),
    ):
        with pytest.raises(real_exc_type):
            loader()

    # Explicitly verify ValueError and KeyError entering the except clause on a
    # registered architecture (qwen3) are re-raised unmodified, never swallowed.
    class _ValueErrorFieldLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise ValueError("corrupt qwen3 field: invalid layer_types")

    with pytest.raises(ValueError, match="corrupt qwen3 field"):
        load_target_config(
            str(corrupt_qwen3_dir), auto_config_cls=_ValueErrorFieldLoader
        )

    class _KeyErrorFieldLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise KeyError("hidden_size")

    with pytest.raises(KeyError, match="hidden_size"):
        load_target_config(str(corrupt_qwen3_dir), auto_config_cls=_KeyErrorFieldLoader)

    # Config missing model_type must raise original ValueError.
    missing_type_dir = tmp_path / "missing_model_type"
    missing_type_dir.mkdir()
    (missing_type_dir / "config.json").write_text(
        json.dumps({"hidden_size": 32, "num_hidden_layers": 2}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="model_type"):
        load_target_config(str(missing_type_dir))

    # Even for an unregistered architecture, a field-validation error (e.g. from
    # remote code) or unrelated KeyError must NOT be swallowed.
    class _FieldErrorOnUnknownLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise ValueError(
                f"invalid rope_scaling factor for {unregistered_type}: expected > 1"
            )

    with pytest.raises(ValueError, match="invalid rope_scaling"):
        load_target_config(str(unknown_dir), auto_config_cls=_FieldErrorOnUnknownLoader)
    with pytest.raises(KeyError, match="hidden_size"):
        load_target_config(str(unknown_dir), auto_config_cls=_KeyErrorFieldLoader)

    # Non-dispatch errors mentioning "model_type" (both "Unknown" and
    # "Unrecognized") must NOT be swallowed.
    for msg in (
        f"Unknown model_type '{unregistered_type}' in rope_scaling config",
        f"Unrecognized model_type '{unregistered_type}' in rope_scaling config",
    ):

        class _LooseKeywordFieldErrorLoader:
            _msg = msg

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise ValueError(cls._msg)

        with pytest.raises(ValueError, match="rope_scaling"):
            load_target_config(
                str(unknown_dir), auto_config_cls=_LooseKeywordFieldErrorLoader
            )

    # Registered outer architecture (e.g. llava) with nested unregistered type:
    # non-dispatch ValueError or KeyError("hidden_size") must NEVER fall back.
    from verl_speco.producer.target_config import is_unregistered_model_type_error

    if "llava" in CONFIG_MAPPING:
        llava_bad_backbone_cfg = {
            "model_type": "llava",
            "text_config": {"model_type": "unknown_backbone"},
        }
        assert not is_unregistered_model_type_error(
            ValueError(
                "Unrecognized model_type 'unknown_backbone' in rope_scaling config"
            ),
            llava_bad_backbone_cfg,
            CONFIG_MAPPING,
        )
        llava_hidden_size_cfg = {
            "model_type": "llava",
            "text_config": {"model_type": "hidden_size"},
        }
        assert not is_unregistered_model_type_error(
            KeyError("hidden_size"),
            llava_hidden_size_cfg,
            CONFIG_MAPPING,
        )
        llava_dir = tmp_path / "llava_nested_err"
        llava_dir.mkdir()
        (llava_dir / "config.json").write_text(
            json.dumps(llava_hidden_size_cfg), encoding="utf-8"
        )
        with pytest.raises(KeyError, match="hidden_size"):
            load_target_config(str(llava_dir), auto_config_cls=_KeyErrorFieldLoader)

        # Conversely, a genuine CONFIG_MAPPING dispatch KeyError raised inside
        # transformers.models.auto.configuration_auto for an unregistered nested
        # text_config model_type IS eligible for fallback.
        try:
            _ = CONFIG_MAPPING["unknown_backbone"]
        except KeyError as dispatch_exc:
            assert is_unregistered_model_type_error(
                dispatch_exc,
                llava_bad_backbone_cfg,
                CONFIG_MAPPING,
            )

    # When auto_map.AutoConfig runs under trust_remote_code=True, errors raised
    # inside remote code must propagate rather than falling back to LocalTargetConfig.
    remote_code_dir = tmp_path / "remote_code_arch"
    remote_code_dir.mkdir()
    remote_payload = dict(unknown_payload)
    remote_payload["auto_map"] = {"AutoConfig": "configuration_custom.CustomArchConfig"}
    (remote_code_dir / "config.json").write_text(
        json.dumps(remote_payload), encoding="utf-8"
    )

    class _RemoteCodeValidationLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise ValueError(
                f"Unrecognized model_type '{unregistered_type}' field validation failed"
            )

    with pytest.raises(ValueError, match="field validation failed"):
        load_target_config(
            str(remote_code_dir),
            trust_remote_code=True,
            auto_config_cls=_RemoteCodeValidationLoader,
        )

    # Word-boundary guard: short unregistered model_type 'v4' must not match 'v40'.
    assert not is_unregistered_model_type_error(
        ValueError("Transformers does not recognize this architecture: `v40`"),
        {"model_type": "v4"},
        CONFIG_MAPPING,
    )
    assert is_unregistered_model_type_error(
        ValueError("Transformers does not recognize this architecture: `v4`"),
        {"model_type": "v4"},
        CONFIG_MAPPING,
    )


def test_checkpoint_key_resolver_rejects_unrecognized_module_prefixes(tmp_path) -> None:
    """Missing language-model tensors must never bind to unrecognized module prefixes."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.checkpoint_tensor import (
        _load_checkpoint_tensor,
        resolve_checkpoint_key,
        resolve_final_norm_key,
        resolve_lm_head_key,
    )
    from verl_speco.models.eagle.base import resolve_embedding_key
    from verl_speco.models.target.target_head import TargetHead

    # Language-model norm, embed_tokens, and lm_head are ALL absent, while
    # unrecognized modules carry identical suffixes as the sole candidates.
    unrecognized_prefixes = (
        "audio_tower",
        "projector",
        "unknown_module",
        "model.unknown_module",
        "connector.model",
        "talker",
        "speech_encoder",
        "custom_adapter",
    )
    for prefix in unrecognized_prefixes:
        assert (
            resolve_checkpoint_key("model.norm.weight", [f"{prefix}.norm.weight"])
            is None
        )
        assert (
            resolve_checkpoint_key("model.norm.weight", [f"{prefix}.model.norm.weight"])
            is None
        )
        assert (
            resolve_checkpoint_key(
                "model.embed_tokens.weight", [f"{prefix}.embed_tokens.weight"]
            )
            is None
        )
        assert (
            resolve_checkpoint_key("lm_head.weight", [f"{prefix}.lm_head.weight"])
            is None
        )

    # Real safetensors checkpoint with ONLY unrecognized module decoys must fail closed.
    decoy_dir = tmp_path / "decoy_only_ckpt"
    decoy_dir.mkdir()
    decoy_tensors = {
        "projector.norm.weight": torch.randn(8),
        "audio_tower.embed_tokens.weight": torch.randn(16, 8),
        "unknown_module.lm_head.weight": torch.randn(16, 8),
        "model.unknown_module.norm.weight": torch.randn(8),
    }
    safetensors_torch.save_file(decoy_tensors, str(decoy_dir / "model.safetensors"))

    assert resolve_final_norm_key(str(decoy_dir)) is None
    assert resolve_lm_head_key(str(decoy_dir)) is None
    assert resolve_embedding_key(str(decoy_dir)) == "model.embed_tokens.weight"
    with pytest.raises(KeyError):
        _load_checkpoint_tensor(str(decoy_dir), "model.norm.weight")
    with pytest.raises(KeyError):
        _load_checkpoint_tensor(str(decoy_dir), "model.embed_tokens.weight")
    with pytest.raises(KeyError):
        _load_checkpoint_tensor(str(decoy_dir), "lm_head.weight")
    with pytest.raises(KeyError):
        TargetHead.from_pretrained(str(decoy_dir))

    # Known language-model root prefixes resolve cleanly even alongside unknown decoys.
    assert (
        resolve_checkpoint_key(
            "model.norm.weight",
            ["unknown_module.norm.weight", "transformer.norm.weight"],
        )
        == "transformer.norm.weight"
    )
    assert (
        resolve_checkpoint_key(
            "model.norm.weight",
            ["projector.norm.weight", "base_model.model.norm.weight"],
        )
        == "base_model.model.norm.weight"
    )
    assert (
        resolve_checkpoint_key(
            "model.norm.weight",
            ["projector.norm.weight", "base_model.model.model.norm.weight"],
        )
        == "base_model.model.model.norm.weight"
    )
    assert (
        resolve_checkpoint_key(
            "model.norm.weight",
            ["unknown_module.norm.weight", "module.model.norm.weight"],
        )
        == "module.model.norm.weight"
    )
    assert (
        resolve_checkpoint_key(
            "model.norm.weight",
            ["unknown_module.norm.weight", "_fsdp_wrapped_module.model.norm.weight"],
        )
        == "_fsdp_wrapped_module.model.norm.weight"
    )
    assert (
        resolve_checkpoint_key(
            "model.norm.weight",
            ["unknown_module.norm.weight", "_orig_mod.model.norm.weight"],
        )
        == "_orig_mod.model.norm.weight"
    )
    assert (
        resolve_checkpoint_key(
            "model.embed_tokens.weight",
            [
                "audio_tower.embed_tokens.weight",
                "model.language_model.model.embed_tokens.weight",
            ],
        )
        == "model.language_model.model.embed_tokens.weight"
    )

    # Ambiguity between two allowed language-model prefixes fails closed by
    # default with AmbiguousCheckpointKeyError (and returns None only when
    # raise_on_ambiguity=False is explicitly requested).
    from verl_speco.checkpoint_tensor import AmbiguousCheckpointKeyError

    with pytest.raises(AmbiguousCheckpointKeyError):
        resolve_checkpoint_key(
            "model.embed_tokens.weight",
            ["transformer.embed_tokens.weight", "backbone.embed_tokens.weight"],
        )
    assert (
        resolve_checkpoint_key(
            "model.embed_tokens.weight",
            ["transformer.embed_tokens.weight", "backbone.embed_tokens.weight"],
            raise_on_ambiguity=False,
        )
        is None
    )
    with pytest.raises(AmbiguousCheckpointKeyError):
        resolve_checkpoint_key(
            "model.norm.weight",
            ["base_model.model.norm.weight", "decoder.norm.weight"],
        )
    assert (
        resolve_checkpoint_key(
            "model.norm.weight",
            ["base_model.model.norm.weight", "decoder.norm.weight"],
            raise_on_ambiguity=False,
        )
        is None
    )


def test_dspark_config_export_reload_roundtrip_consistency(tmp_path) -> None:
    """Exporting and reloading DSparkConfig preserves all architecture and runtime fields."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from verl_speco.integration.vllm_runtime import _validate_vllm_dflash_drafter_config
    from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    torch.manual_seed(7)
    for target_name, target_payload, expected_aux in (
        (
            "qwen4_target",
            _qwen4_35b_config_dict(
                hidden_size=16,
                head_dim=16,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=12,
                vocab_size=64,
            ),
            "block_input",
        ),
        (
            "qwen3_target",
            {
                "model_type": "qwen3",
                "hidden_size": 16,
                "num_hidden_layers": 12,
                "vocab_size": 64,
            },
            None,
        ),
    ):
        target_dir = tmp_path / target_name
        target_dir.mkdir()
        (target_dir / "config.json").write_text(
            json.dumps(target_payload), encoding="utf-8"
        )

        # Use default values on several DSpark fields to prove to_diff_dict()
        # does not strip defaults needed after model_type -> "qwen3" rewrite.
        cfg = DSparkConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            vocab_size=64,
            rms_norm_eps=1e-6,
            rope_theta=10000000.0,
            max_position_embeddings=32768,
            num_target_layers=12,
            num_context_layers=3,
            target_hidden_size=16,
            target_num_hidden_layers=12,
            target_layer_ids=[1, 5, 9],
            mask_token_id=63,
            block_size=7,
            markov_rank=256,
            markov_head_type="vanilla",
            enable_confidence_head=True,
            confidence_head_alpha=1.0,
            confidence_head_with_markov=True,
        )
        model = DSparkDraftModel(cfg).eval()
        export_dir = tmp_path / f"export_{target_name}"
        model.save_pretrained(export_dir, safe_serialization=False)

        trainer_stub = SimpleNamespace(
            backend=SimpleNamespace(model_type="dspark"),
            config=SimpleNamespace(
                model=SimpleNamespace(path=str(target_dir)),
                rollout=SimpleNamespace(
                    drafter=SimpleNamespace(
                        model_path="",
                        training={"dspark_target_layer_ids": [1, 5, 9]},
                    )
                ),
            ),
        )
        _rewrite_standalone_block_runtime_config(trainer_stub, str(export_dir))

        exported_json = json.loads(
            (export_dir / "config.json").read_text(encoding="utf-8")
        )
        training_json = json.loads(
            (export_dir / "speco_training_config.json").read_text(encoding="utf-8")
        )
        assert exported_json["model_type"] == "qwen3"
        assert exported_json["architectures"] == ["Qwen3DSparkModel"]
        assert exported_json["target_layer_ids"] == [1, 5, 9]
        assert exported_json["eagle_aux_hidden_state_layer_ids"] == [2, 6, 10]
        assert exported_json["block_size"] == 7
        assert exported_json["markov_rank"] == 256
        assert exported_json["markov_head_type"] == "vanilla"
        assert exported_json["enable_confidence_head"] is True
        assert exported_json["confidence_head_with_markov"] is True
        assert exported_json["head_dim"] == 16
        assert exported_json["rms_norm_eps"] == pytest.approx(1e-6)
        assert training_json["target_layer_ids"] == [1, 5, 9]
        if expected_aux is not None:
            assert exported_json["aux_hidden_state"] == expected_aux
            assert exported_json["dflash_config"]["aux_hidden_state"] == expected_aux
            assert exported_json["dspark_config"]["aux_hidden_state"] == expected_aux
            assert training_json["aux_hidden_state"] == expected_aux
        else:
            assert "aux_hidden_state" not in exported_json

        _validate_vllm_dflash_drafter_config(
            str(export_dir), algorithm="DSPARK", num_speculative_tokens=7
        )

        reloaded_cfg = DSparkConfig.from_dspark_pretrained(str(export_dir))
        assert reloaded_cfg.hidden_size == cfg.hidden_size
        assert reloaded_cfg.intermediate_size == cfg.intermediate_size
        assert reloaded_cfg.head_dim == cfg.head_dim
        assert reloaded_cfg.num_hidden_layers == cfg.num_hidden_layers
        assert reloaded_cfg.num_attention_heads == cfg.num_attention_heads
        assert reloaded_cfg.num_key_value_heads == cfg.num_key_value_heads
        assert reloaded_cfg.vocab_size == cfg.vocab_size
        assert reloaded_cfg.rms_norm_eps == pytest.approx(cfg.rms_norm_eps)
        assert reloaded_cfg.rope_theta == pytest.approx(cfg.rope_theta)
        assert reloaded_cfg.block_size == cfg.block_size
        assert reloaded_cfg.markov_rank == cfg.markov_rank
        assert reloaded_cfg.markov_head_type == cfg.markov_head_type
        assert reloaded_cfg.enable_confidence_head is True
        assert reloaded_cfg.confidence_head_with_markov is True
        assert reloaded_cfg.target_layer_ids == [1, 5, 9]

        reloaded_model = DSparkDraftModel(reloaded_cfg).eval()
        safetensors_file = export_dir / "model.safetensors"
        if safetensors_file.is_file():
            safetensors_torch = pytest.importorskip("safetensors.torch")
            state = safetensors_torch.load_file(str(safetensors_file), device="cpu")
        else:
            state = torch.load(
                export_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
            )
        reloaded_model.load_state_dict(state, strict=True)
        with torch.no_grad():
            aux = [torch.randn(1, 5, 16) for _ in range(3)]
            draft_ids = torch.randint(0, 64, (1, 4))
            out_orig = model(
                draft_input_ids=draft_ids,
                context_feature=model.extract_context_feature(aux),
                draft_position_ids=torch.arange(4).unsqueeze(0),
                context_position_ids=torch.arange(5).unsqueeze(0),
            )
            out_reloaded = reloaded_model(
                draft_input_ids=draft_ids,
                context_feature=reloaded_model.extract_context_feature(aux),
                draft_position_ids=torch.arange(4).unsqueeze(0),
                context_position_ids=torch.arange(5).unsqueeze(0),
            )
        assert (out_orig - out_reloaded).abs().max().item() == 0.0


@pytest.mark.parametrize("model_type", ["llama", "qwen3"])
def test_non_qwen4_standard_final_norm_backends_regression(
    tmp_path, monkeypatch, model_type: str
) -> None:
    """Standard final-norm Llama/Qwen3 targets keep exact RMSNorm, loss, and launcher parity."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.standalone_tq_training_launcher import (
        PipelineConfig,
        build_pipeline_commands,
    )

    if model_type not in CONFIG_MAPPING:
        pytest.skip(f"Installed Transformers does not include {model_type}")

    torch.manual_seed(11)
    hidden_size = 16
    vocab_size = 64
    num_layers = 4
    target_cfg = transformers.AutoConfig.for_model(
        model_type,
        hidden_size=hidden_size,
        intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    target_model = transformers.AutoModelForCausalLM.from_config(target_cfg).eval()
    with torch.no_grad():
        target_model.model.norm.weight.copy_(torch.linspace(0.5, 1.5, hidden_size))
    target_dir = tmp_path / f"{model_type}_target"
    target_model.save_pretrained(target_dir)

    assert target_uses_final_norm(target_dir) is True
    assert target_aux_hidden_state_mode(target_dir) == "block_output"

    monkeypatch.setattr("verl.utils.device.get_device_name", lambda: "cpu")
    probe_h = torch.randn(2, 6, hidden_size, dtype=torch.bfloat16) * 2.0
    expected_normed = target_model.model.norm.to(torch.bfloat16)(probe_h)

    # 1. DSpark & DFlash backends both load real final norm (not Identity) and train cleanly.
    for backend_cls, algo_prefix, extra_cfg in (
        (
            DSparkTrainerBackend,
            "dspark",
            {
                "dspark_block_size": 4,
                "dspark_num_anchors": 4,
                "dspark_num_hidden_layers": 1,
                "dspark_num_target_layers": 2,
                "dspark_target_layer_ids": [0, 2],
                "dspark_mask_token_id": vocab_size - 1,
                "dspark_markov_rank": 8,
                "dspark_markov_head_type": "vanilla",
                "dspark_ce_loss_alpha": 0.1,
                "dspark_l1_loss_alpha": 0.9,
                "dspark_confidence_head_alpha": 1.0,
                "dspark_confidence_loss_alpha": 1.0,
                "dspark_confidence_head_with_markov": True,
                "dspark_distribution_loss_impl": "eager",
            },
        ),
        (
            DFlashTrainerBackend,
            "dflash",
            {
                "dflash_block_size": 4,
                "dflash_num_anchors": 4,
                "dflash_num_hidden_layers": 1,
                "dflash_num_target_layers": 2,
                "dflash_target_layer_ids": [0, 2],
                "dflash_mask_token_id": vocab_size - 1,
                "dflash_ce_loss_alpha": 1.0,
                "dflash_lk_loss_alpha": 0.0,
            },
        ),
    ):
        training_cfg = {
            "mode": "offline",
            "use_logits": False,
            "feature_store": {"type": "ray_reference"},
            "transfer_queue": {
                "expected_feature": {
                    "payload_kind": "vllm_reference",
                    "hidden_states_layout": "dflash_aux_plus_last",
                }
            },
            **extra_cfg,
        }
        model_dict = {"path": str(target_dir), "trust_remote_code": False}
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                path=str(target_dir), trust_remote_code=False, get=model_dict.get
            ),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(model_path="", training=training_cfg)
            ),
        )
        backend = backend_cls(cfg, cfg.model)
        training_model, _ = backend.build_model()
        assert type(training_model.verifier_norm) is not torch.nn.Identity
        torch.testing.assert_close(
            training_model.verifier_norm(probe_h), expected_normed, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            training_model.draft_model.embed_tokens.weight,
            target_model.model.embed_tokens.weight,
        )
        torch.testing.assert_close(
            backend.target_lm_head.fc.weight,
            target_model.lm_head.weight,
        )
        batch = {
            "input_ids": torch.randint(0, vocab_size - 1, (2, 10)),
            "hidden_states": torch.randn(2, 10, 2 * hidden_size),
            "target_last_hidden_states": torch.randn(2, 10, hidden_size),
            "loss_mask": torch.ones(2, 10, dtype=torch.float32),
            "last_hidden_state_norm": "raw_target_residual",
            "hidden_source": "standalone_vllm_reference",
        }
        out = backend.compute_loss(training_model, batch, 0)
        loss = out["total_local_ploss"] / out["local_num_tokens"].clamp_min(1.0)
        assert torch.isfinite(loss), f"{algo_prefix} loss non-finite on {model_type}"
        loss.backward()
        assert training_model.draft_model.fc.weight.grad is not None

    # 2. Eagle3 backend reuses target_hf_config and attaches the real final norm.
    eagle_model_dict = {"path": str(target_dir), "trust_remote_code": False}
    eagle_cfg = SimpleNamespace(
        model=SimpleNamespace(
            path=str(target_dir), trust_remote_code=False, get=eagle_model_dict.get
        ),
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                model_path="",
                training={
                    "mode": "offline",
                    "use_logits": False,
                    "feature_store": {"type": "tq"},
                    "transfer_queue": {
                        "expected_feature": {"payload_kind": "vllm_reference"}
                    },
                },
            )
        ),
    )
    eagle_backend = Eagle3TrainerBackend(eagle_cfg, eagle_cfg.model)
    eagle_target_hf_cfg = eagle_backend._get_target_hf_config()
    eagle_head = eagle_backend._build_target_model(
        str(target_dir), target_hf_config=eagle_target_hf_cfg
    )
    assert type(eagle_head.verifier_norm) is not torch.nn.Identity
    torch.testing.assert_close(
        eagle_head.verifier_norm(probe_h), expected_normed, atol=0.0, rtol=0.0
    )

    # 3. Standalone launcher omits aux_hidden_state for standard Llama/Qwen3 targets.
    prompts = tmp_path / f"train_{model_type}.jsonl"
    prompts.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    pipe_cfg = PipelineConfig(
        input_path=str(prompts),
        model_path=str(target_dir),
        tokenizer_path=str(target_dir),
        algorithm="DSPARK",
        target_layer_ids=(0, 2),
        vllm_aux_hidden_state_layer_ids=(1, 3),
        vllm_endpoints=("http://127.0.0.1:8000/v1",),
        run_id=f"std-{model_type}",
    )
    cmds = build_pipeline_commands(pipe_cfg, [], ray_address="127.0.0.1:6379", env={})
    assert cmds.vllm is not None
    spec_cfg = json.loads(cmds.vllm[cmds.vllm.index("--speculative-config") + 1])
    assert "aux_hidden_state" not in spec_cfg["draft_model_config"]["hf_config"]
    assert spec_cfg["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [1, 3, 4]


def test_cached_hub_target_resolves_true_depth_in_launcher_and_producer(
    tmp_path, monkeypatch
) -> None:
    """Cached Hub Qwen4 target resolves depth=40 (not 36) in both launcher and producer."""
    import huggingface_hub
    import transformers

    from verl_speco.standalone_tq_producer import _load_target_depth
    from verl_speco.standalone_tq_training_launcher import (
        PipelineConfig,
        build_pipeline_commands,
    )

    pytest.importorskip("omegaconf")
    cached_dir = tmp_path / "cached_qwen4"
    cached_dir.mkdir()
    (cached_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict(num_hidden_layers=40)), encoding="utf-8"
    )
    cached_repo = "Qwen/Qwen4-35B-A3B-CachedDepthTest"
    uncached_repo = "Qwen/Qwen3-DryRun-UncachedTest"

    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: (
            str(cached_dir / "config.json")
            if repo_id == cached_repo and filename == "config.json"
            else None
        ),
    )

    def _forbid_autoconfig(*args, **kwargs):
        raise AssertionError("AutoConfig.from_pretrained must not be called")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _forbid_autoconfig)

    prompts = tmp_path / "train.jsonl"
    prompts.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    # Even with default auxiliary IDs ending at 33, cached 40-layer Qwen4 must
    # capture final layer 40 (never 33 + 3 = 36) and aux_hidden_state='block_input'.
    pipe_cfg = PipelineConfig(
        input_path=str(prompts),
        model_path=cached_repo,
        tokenizer_path=cached_repo,
        algorithm="DSPARK",
        target_layer_ids=(0, 8, 16, 24, 32),
        vllm_aux_hidden_state_layer_ids=(1, 9, 17, 25, 33),
        vllm_endpoints=("http://127.0.0.1:8000/v1",),
        run_id="cached-hub-depth",
    )
    cmds = build_pipeline_commands(pipe_cfg, [], ray_address="127.0.0.1:6379", env={})
    assert cmds.vllm is not None
    spec_cfg = json.loads(cmds.vllm[cmds.vllm.index("--speculative-config") + 1])
    hf_cfg = spec_cfg["draft_model_config"]["hf_config"]
    assert hf_cfg["aux_hidden_state"] == "block_input"
    assert hf_cfg["eagle_aux_hidden_state_layer_ids"] == [1, 9, 17, 25, 33, 40]

    # Producer shares the same cached depth resolution without hitting AutoConfig.
    assert _load_target_depth(cached_repo, False) == 40

    # Uncached dry-run Hub ID retains the documented max(ids) + 3 fallback.
    dry_cfg = PipelineConfig(
        input_path=str(prompts),
        model_path=uncached_repo,
        tokenizer_path=uncached_repo,
        algorithm="DSPARK",
        target_layer_ids=(0, 8, 16, 24, 32),
        vllm_aux_hidden_state_layer_ids=(1, 9, 17, 25, 33),
        vllm_endpoints=("http://127.0.0.1:8000/v1",),
        run_id="dry-run-depth",
    )
    dry_cmds = build_pipeline_commands(
        dry_cfg, [], ray_address="127.0.0.1:6379", env={}
    )
    assert dry_cmds.vllm is not None
    dry_spec = json.loads(
        dry_cmds.vllm[dry_cmds.vllm.index("--speculative-config") + 1]
    )
    assert dry_spec["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [1, 9, 17, 25, 33, 36]

    # Real (non-dry-run) local vLLM launches must fail closed on uncached Hub
    # IDs rather than silently guessing max(ids) + 3.
    with pytest.raises(ValueError, match="Cannot determine target num_hidden_layers"):
        build_pipeline_commands(
            dry_cfg,
            [],
            ray_address="127.0.0.1:6379",
            env={},
            allow_unresolved_depth_heuristic=False,
        )

    # Cached Hub snapshots with invalid depth (<=0) or malformed JSON must fail
    # closed everywhere instead of collapsing into a cache miss + heuristic.
    zero_depth_dir = tmp_path / "cached_zero_depth"
    zero_depth_dir.mkdir()
    bad_depth_cfg = _qwen4_35b_config_dict()
    bad_depth_cfg["text_config"]["num_hidden_layers"] = 0
    bad_depth_cfg["num_hidden_layers"] = 0
    (zero_depth_dir / "config.json").write_text(
        json.dumps(bad_depth_cfg), encoding="utf-8"
    )
    malformed_cache_dir = tmp_path / "cached_malformed_json"
    malformed_cache_dir.mkdir()
    (malformed_cache_dir / "config.json").write_text("{corrupt-json", encoding="utf-8")

    zero_repo = "Qwen/Qwen4-CachedZeroDepth"
    malformed_repo = "Qwen/Qwen4-CachedMalformed"
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: (
            str(zero_depth_dir / "config.json")
            if repo_id == zero_repo and filename == "config.json"
            else str(malformed_cache_dir / "config.json")
            if repo_id == malformed_repo and filename == "config.json"
            else str(cached_dir / "config.json")
            if repo_id == cached_repo and filename == "config.json"
            else None
        ),
    )

    torch = pytest.importorskip("torch")
    from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

    for bad_repo in (zero_repo, malformed_repo):
        with pytest.raises(ValueError):
            _load_target_depth(bad_repo, False)
        bad_pipe = PipelineConfig(
            input_path=str(prompts),
            model_path=bad_repo,
            tokenizer_path=bad_repo,
            algorithm="DSPARK",
            target_layer_ids=(1, 9, 19, 29, 36),
            vllm_aux_hidden_state_layer_ids=(2, 10, 20, 30, 37),
            vllm_endpoints=("http://127.0.0.1:8000/v1",),
            run_id="bad-cached-hub",
        )
        with pytest.raises(ValueError):
            build_pipeline_commands(bad_pipe, [], ray_address="127.0.0.1:6379", env={})
        with pytest.raises(ValueError):
            load_vllm_final_norm(bad_repo, dtype=torch.float32)


def test_offline_target_resolution_never_calls_network_autoconfig_and_reuses_backend_cache(
    tmp_path, monkeypatch
) -> None:
    """Offline paths never touch network AutoConfig; backend getters reuse _loaded_target_hf_config."""
    import huggingface_hub
    import transformers

    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.trainer.draft_training_loop import _resolve_target_model_type
    from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

    torch = pytest.importorskip("torch")
    cached_qwen4_dir = tmp_path / "cached_q4"
    cached_qwen4_dir.mkdir()
    (cached_qwen4_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict(num_hidden_layers=40)), encoding="utf-8"
    )
    cached_repo = "Qwen/Qwen4-35B-A3B-OfflineSpy"
    uncached_repo = "Qwen/Qwen4-35B-A3B-UncachedSpy"

    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: (
            str(cached_qwen4_dir / "config.json")
            if repo_id == cached_repo and filename == "config.json"
            else None
        ),
    )

    calls: list[tuple[tuple, dict]] = []
    real_from_pretrained = transformers.AutoConfig.from_pretrained

    def _spy_from_pretrained(*args, **kwargs):
        calls.append((args, kwargs))
        return real_from_pretrained(*args, **kwargs)

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", _spy_from_pretrained
    )

    # 1. Cached Qwen4 Hub ID resolves Identity + depth=40 with ZERO AutoConfig calls.
    norm = load_vllm_final_norm(cached_repo, dtype=torch.float32)
    assert type(norm) is torch.nn.Identity
    assert norm._speco_target_num_hidden_layers == 40
    assert calls == []

    # 2. Uncached Hub ID fails explicitly offline with ZERO AutoConfig calls.
    with pytest.raises(ValueError, match="Cannot resolve target config offline"):
        load_vllm_final_norm(uncached_repo, dtype=torch.float32)
    assert calls == []

    with pytest.raises(ValueError, match="Cannot resolve target config offline"):
        load_target_config(uncached_repo, local_files_only=True)
    assert calls == []

    # 3. DFlash and Eagle3 backend getters cache _loaded_target_hf_config and do
    # not re-invoke AutoConfig on repeated calls or LiLiCorr export.
    qwen3_dir = tmp_path / "local_qwen3_cache"
    qwen3_dir.mkdir()
    (qwen3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "vocab_size": 64,
            }
        ),
        encoding="utf-8",
    )
    for backend_cls in (DFlashTrainerBackend, Eagle3TrainerBackend):
        calls.clear()
        backend = backend_cls(
            SimpleNamespace(),
            SimpleNamespace(path=str(qwen3_dir), trust_remote_code=False),
        )
        first = backend._get_target_hf_config()
        second = backend._get_target_hf_config()
        assert first is second
        assert len(calls) == 1
        trainer_stub = SimpleNamespace(backend=backend)
        assert _resolve_target_model_type(trainer_stub, {}, {}) == "qwen3"
        assert len(calls) == 1

    # 4. Offline LiLiCorr export with uncached vs cached Hub IDs on a backend
    # whose _loaded_target_hf_config is still None must NEVER touch AutoConfig.
    calls.clear()
    uncached_backend = DFlashTrainerBackend(
        SimpleNamespace(),
        SimpleNamespace(path=uncached_repo, trust_remote_code=False),
    )
    with pytest.raises(ValueError, match="Cannot determine the target model family"):
        _resolve_target_model_type(SimpleNamespace(backend=uncached_backend), {}, {})
    assert calls == []

    cached_backend = DFlashTrainerBackend(
        SimpleNamespace(),
        SimpleNamespace(path=cached_repo, trust_remote_code=False),
    )
    assert (
        _resolve_target_model_type(SimpleNamespace(backend=cached_backend), {}, {})
        == "qwen4_moe"
    )
    assert calls == []

    # 5. First-call Hub-ID loading on both DFlash and Eagle3 backends propagates
    # training.mode="offline" -> local_files_only=True while preserving online.
    offline_cfg = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={"mode": "offline"}))
    )
    online_cfg = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={"mode": "online"}))
    )
    cached_qwen3_repo = "Qwen/Qwen3-CachedOfflineFirstCall"
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kw: (
            str(cached_qwen4_dir / "config.json")
            if repo_id == cached_repo and filename == "config.json"
            else str(qwen3_dir / "config.json")
            if repo_id == cached_qwen3_repo and filename == "config.json"
            else None
        ),
    )
    for backend_cls in (DFlashTrainerBackend, Eagle3TrainerBackend):
        # Offline + uncached Hub ID: raises explicitly with ZERO AutoConfig calls.
        calls.clear()
        offline_uncached = backend_cls(
            offline_cfg,
            SimpleNamespace(path=uncached_repo, trust_remote_code=False),
        )
        with pytest.raises(ValueError, match="Cannot resolve target config offline"):
            offline_uncached._get_target_hf_config()
        assert calls == []

        # Offline + cached Hub ID: passes local_files_only=True on first call
        # and caches subsequent calls.
        calls.clear()
        offline_cached = backend_cls(
            offline_cfg,
            SimpleNamespace(path=cached_qwen3_repo, trust_remote_code=False),
        )

        def _fake_cached_loader(path, **kwargs):
            calls.append(((path,), kwargs))
            return real_from_pretrained(str(qwen3_dir), trust_remote_code=False)

        monkeypatch.setattr(
            transformers.AutoConfig, "from_pretrained", _fake_cached_loader
        )
        cfg1 = offline_cached._get_target_hf_config()
        cfg2 = offline_cached._get_target_hf_config()
        assert cfg1 is cfg2
        assert len(calls) == 1
        assert calls[0][1].get("local_files_only") is True

        # Online mode preserves online initialization (no local_files_only=True).
        calls.clear()
        online_backend = backend_cls(
            online_cfg,
            SimpleNamespace(path=uncached_repo, trust_remote_code=False),
        )
        _ = online_backend._get_target_hf_config()
        assert len(calls) == 1
        assert "local_files_only" not in calls[0][1]
        monkeypatch.setattr(
            transformers.AutoConfig, "from_pretrained", _spy_from_pretrained
        )


def test_loaded_target_config_does_not_bypass_broken_local_snapshot_validation(
    tmp_path,
) -> None:
    """Passing an in-memory target_config must still fail closed on corrupt local snapshots."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from verl_speco.standalone_tq_training_launcher import (
        PipelineConfig,
        _target_final_layer_id,
        build_pipeline_commands,
    )
    from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

    good_dir = tmp_path / "good_qwen4"
    good_dir.mkdir()
    (good_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )
    loaded_qwen4_cfg = load_local_target_config(good_dir)
    assert loaded_qwen4_cfg is not None

    corrupt_dir = tmp_path / "corrupt_local"
    corrupt_dir.mkdir()
    (corrupt_dir / "config.json").write_text("{malformed-json", encoding="utf-8")

    prompts = tmp_path / "train.jsonl"
    prompts.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    with pytest.raises(ValueError):
        _target_final_layer_id(
            str(corrupt_dir), (2, 10, 20, 30, 37), target_config=loaded_qwen4_cfg
        )

    for algo in ("DSPARK", "DFLASH2"):
        pipe_cfg = PipelineConfig(
            input_path=str(prompts),
            model_path=str(corrupt_dir),
            tokenizer_path=str(corrupt_dir),
            algorithm=algo,
            target_layer_ids=(1, 9, 19, 29, 36),
            vllm_aux_hidden_state_layer_ids=(2, 10, 20, 30, 37),
            vllm_endpoints=("http://127.0.0.1:8000/v1",),
            run_id="corrupt-with-loaded-cfg",
        )
        with pytest.raises(ValueError):
            build_pipeline_commands(
                pipe_cfg,
                [],
                ray_address="127.0.0.1:6379",
                env={},
                target_config=loaded_qwen4_cfg,
            )

    with pytest.raises(ValueError):
        load_vllm_final_norm(
            str(corrupt_dir),
            dtype=torch.float32,
            target_config=loaded_qwen4_cfg,
        )

    # Export must also fail closed on malformed local config.json even when an
    # in-memory _loaded_target_hf_config is already present on the backend.
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    corrupt_export_ckpt = tmp_path / "corrupt_export_ckpt"
    corrupt_export_ckpt.mkdir()
    (corrupt_export_ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark",
                "architectures": ["DSparkDraftModel"],
                "hidden_size": 16,
                "vocab_size": 32,
                "target_layer_ids": [1, 9, 19, 29, 36],
                "dflash_config": {"target_layer_ids": [1, 9, 19, 29, 36]},
            }
        ),
        encoding="utf-8",
    )
    corrupt_export_trainer = SimpleNamespace(
        backend=SimpleNamespace(
            model_type="dspark",
            _loaded_target_hf_config=loaded_qwen4_cfg,
            target_model_config=SimpleNamespace(path=str(corrupt_dir)),
        ),
        config=SimpleNamespace(
            model=SimpleNamespace(path=str(corrupt_dir)),
            rollout=SimpleNamespace(drafter=SimpleNamespace(model_path=None)),
        ),
    )
    with pytest.raises(ValueError):
        _rewrite_standalone_block_runtime_config(
            corrupt_export_trainer, str(corrupt_export_ckpt)
        )

    # Local-first precedence across launcher, replay, and export: a valid local
    # Qwen3 (36-layer, final-norm) snapshot must consistently win over a
    # conflicting in-memory Qwen4 (40-layer, no-final-norm) config.
    safetensors_torch = pytest.importorskip("safetensors.torch")
    qwen3_local = tmp_path / "local_qwen3_36"
    qwen3_local.mkdir()
    (qwen3_local / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 36,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
            }
        ),
        encoding="utf-8",
    )
    norm_weight = torch.full((16,), 2.5, dtype=torch.float32)
    safetensors_torch.save_file(
        {"model.norm.weight": norm_weight}, str(qwen3_local / "model.safetensors")
    )

    assert (
        _target_final_layer_id(
            str(qwen3_local), (1, 9, 17, 25, 33), target_config=loaded_qwen4_cfg
        )
        == 36
    )
    qwen3_pipe = PipelineConfig(
        input_path=str(prompts),
        model_path=str(qwen3_local),
        tokenizer_path=str(qwen3_local),
        algorithm="DSPARK",
        target_layer_ids=(0, 8, 16, 24, 32),
        vllm_aux_hidden_state_layer_ids=(1, 9, 17, 25, 33),
        vllm_endpoints=("http://127.0.0.1:8000/v1",),
        run_id="local-qwen3-wins",
    )
    qwen3_cmds = build_pipeline_commands(
        qwen3_pipe,
        [],
        ray_address="127.0.0.1:6379",
        env={},
        target_config=loaded_qwen4_cfg,
    )
    assert qwen3_cmds.vllm is not None
    qwen3_spec = json.loads(
        qwen3_cmds.vllm[qwen3_cmds.vllm.index("--speculative-config") + 1]
    )
    assert qwen3_spec["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [1, 9, 17, 25, 33, 36]
    assert "aux_hidden_state" not in qwen3_spec["draft_model_config"]["hf_config"]

    loaded_norm = load_vllm_final_norm(
        str(qwen3_local), dtype=torch.float32, target_config=loaded_qwen4_cfg
    )
    assert type(loaded_norm) is not torch.nn.Identity
    torch.testing.assert_close(loaded_norm.weight, norm_weight)

    conflict_export_ckpt = tmp_path / "conflict_export_ckpt"
    conflict_export_ckpt.mkdir()
    (conflict_export_ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark",
                "architectures": ["DSparkDraftModel"],
                "hidden_size": 16,
                "vocab_size": 64,
                "target_layer_ids": [0, 8, 16, 24, 32],
                "aux_hidden_state": "block_input",
                "dflash_config": {
                    "target_layer_ids": [0, 8, 16, 24, 32],
                    "aux_hidden_state": "block_input",
                },
            }
        ),
        encoding="utf-8",
    )
    conflict_trainer = SimpleNamespace(
        backend=SimpleNamespace(
            model_type="dspark",
            _loaded_target_hf_config=loaded_qwen4_cfg,
            target_model_config=SimpleNamespace(path=str(qwen3_local)),
        ),
        config=SimpleNamespace(
            model=SimpleNamespace(path=str(qwen3_local)),
            rollout=SimpleNamespace(drafter=SimpleNamespace(model_path=None)),
        ),
    )
    _rewrite_standalone_block_runtime_config(
        conflict_trainer, str(conflict_export_ckpt)
    )
    exported_conflict = json.loads(
        (conflict_export_ckpt / "config.json").read_text(encoding="utf-8")
    )
    assert exported_conflict["aux_hidden_state"] == "block_output"
    assert exported_conflict["dflash_config"]["aux_hidden_state"] == "block_output"


def test_checkpoint_ambiguity_multi_index_priority_and_untied_target_head(
    tmp_path, monkeypatch
) -> None:
    """Ambiguous aliases/suffixes fail closed, canonical wins across indexes, untied skips embed."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.checkpoint_tensor import (
        AmbiguousCheckpointKeyError,
        _load_checkpoint_tensor,
        resolve_checkpoint_key,
        resolve_final_norm_key,
        resolve_lm_head_key,
    )
    from verl_speco.models.target.target_head import TargetHead

    # 1. Two explicit norm aliases without the canonical key are ambiguous
    # (default raise_on_ambiguity=True raises; False returns None).
    two_aliases = [
        "model.language_model.norm.weight",
        "language_model.model.norm.weight",
    ]
    with pytest.raises(AmbiguousCheckpointKeyError):
        resolve_checkpoint_key("model.norm.weight", two_aliases)
    assert (
        resolve_checkpoint_key(
            "model.norm.weight", two_aliases, raise_on_ambiguity=False
        )
        is None
    )

    alias_dir = tmp_path / "two_aliases_ckpt"
    alias_dir.mkdir()
    safetensors_torch.save_file(
        {key: torch.ones(8) for key in two_aliases},
        str(alias_dir / "model.safetensors"),
    )
    with pytest.raises(AmbiguousCheckpointKeyError):
        _load_checkpoint_tensor(str(alias_dir), "model.norm.weight")

    # 2. Canonical exact key in a later index globally beats suffix match in earlier index.
    multi_idx_dir = tmp_path / "multi_index_priority"
    multi_idx_dir.mkdir()
    suffix_head = torch.full((16, 8), 1.0)
    canonical_head = torch.full((16, 8), 7.0)
    safetensors_torch.save_file(
        {"module.lm_head.weight": suffix_head},
        str(multi_idx_dir / "shard_a.safetensors"),
    )
    safetensors_torch.save_file(
        {"lm_head.weight": canonical_head}, str(multi_idx_dir / "shard_b.safetensors")
    )
    (multi_idx_dir / "01_a.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"module.lm_head.weight": "shard_a.safetensors"}}),
        encoding="utf-8",
    )
    (multi_idx_dir / "02_b.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": "shard_b.safetensors"}}),
        encoding="utf-8",
    )
    loaded_head = _load_checkpoint_tensor(str(multi_idx_dir), "lm_head.weight")
    torch.testing.assert_close(loaded_head, canonical_head)

    # 3. Ambiguous allowed LM-head suffixes must NOT silently fall back to embedding.
    ambig_head_dir = tmp_path / "ambig_head_with_embed"
    ambig_head_dir.mkdir()
    safetensors_torch.save_file(
        {
            "transformer.lm_head.weight": torch.ones(16, 8),
            "backbone.lm_head.weight": torch.full((16, 8), 2.0),
            "model.embed_tokens.weight": torch.full((16, 8), 9.0),
        },
        str(ambig_head_dir / "model.safetensors"),
    )
    with pytest.raises(AmbiguousCheckpointKeyError):
        TargetHead.from_pretrained(str(ambig_head_dir))
    with pytest.raises(AmbiguousCheckpointKeyError):
        resolve_lm_head_key(str(ambig_head_dir))
    with pytest.raises(AmbiguousCheckpointKeyError):
        resolve_final_norm_key(str(alias_dir))

    # 4. Explicitly untied target (tie_word_embeddings=False) must NEVER fall back
    # to embed_tokens when lm_head.weight is absent.
    untied_dir = tmp_path / "untied_qwen4_missing_head"
    untied_dir.mkdir()
    (untied_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict(hidden_size=8, vocab_size=16)),
        encoding="utf-8",
    )
    safetensors_torch.save_file(
        {"model.language_model.embed_tokens.weight": torch.randn(16, 8)},
        str(untied_dir / "model.safetensors"),
    )
    with pytest.raises(KeyError, match="tie_word_embeddings=False"):
        TargetHead.from_pretrained(str(untied_dir))

    untied_no_cfg_dir = tmp_path / "untied_via_target_config"
    untied_no_cfg_dir.mkdir()
    safetensors_torch.save_file(
        {"model.embed_tokens.weight": torch.randn(16, 8)},
        str(untied_no_cfg_dir / "model.safetensors"),
    )
    with pytest.raises(KeyError, match="tie_word_embeddings=False"):
        TargetHead.from_pretrained(
            str(untied_no_cfg_dir),
            target_config=SimpleNamespace(tie_word_embeddings=False),
        )

    # 5. Cold-cache Hub ID for an explicitly untied checkpoint must resolve the
    # snapshot first and refuse embedding fallback (never loading embed_tokens).
    huggingface_hub = pytest.importorskip("huggingface_hub")
    import verl_speco.checkpoint_tensor as ckpt_mod

    download_calls: list[str] = []
    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache", lambda *args, **kwargs: None
    )

    def _fake_snapshot_download(repo_id: str, **kwargs) -> str:
        download_calls.append(repo_id)
        return str(untied_dir)

    monkeypatch.setattr(ckpt_mod, "snapshot_download", _fake_snapshot_download)
    with pytest.raises(KeyError, match="tie_word_embeddings=False"):
        TargetHead.from_pretrained("Qwen/ColdCache-Untied-Qwen4")
    assert download_calls == ["Qwen/ColdCache-Untied-Qwen4"]


def test_dsv4_load_embedding_enforces_prefix_allowlist_and_rejects_auxiliary_modules(
    tmp_path,
) -> None:
    """DSV4 indexed embedding loader rejects unrecognized auxiliary module prefixes."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.models.dsv4_dspark import DSV4DSparkConfig, DSV4DSparkDraftModel

    cfg = DSV4DSparkConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[0, 2],
        mask_token_id=31,
        markov_rank=8,
        n_routed_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        n_shared_experts=1,
    )
    for bad_key in (
        "audio_tower.embed_tokens.weight",
        "projector.embed_tokens.weight",
        "mtp.embed_tokens.weight",
    ):
        ckpt_dir = tmp_path / bad_key.replace(".", "_")
        ckpt_dir.mkdir()
        safetensors_torch.save_file(
            {bad_key: torch.randn(32, 16)}, str(ckpt_dir / "a.safetensors")
        )
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {bad_key: "a.safetensors"}}), encoding="utf-8"
        )
        model = DSV4DSparkDraftModel(cfg)
        with pytest.raises(FileNotFoundError):
            model.load_embedding(str(ckpt_dir))

    # Allowed language-model key alongside auxiliary decoy loads cleanly.
    ok_dir = tmp_path / "dsv4_allowed_with_decoy"
    ok_dir.mkdir()
    real_embed = torch.arange(32 * 16, dtype=torch.float32).reshape(32, 16)
    safetensors_torch.save_file(
        {
            "audio_tower.embed_tokens.weight": torch.full_like(real_embed, -5.0),
            "model.language_model.embed_tokens.weight": real_embed,
        },
        str(ok_dir / "a.safetensors"),
    )
    (ok_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "audio_tower.embed_tokens.weight": "a.safetensors",
                    "model.language_model.embed_tokens.weight": "a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    ok_model = DSV4DSparkDraftModel(cfg)
    ok_model.load_embedding(str(ok_dir))
    torch.testing.assert_close(
        ok_model.embed_tokens.weight,
        real_embed.to(ok_model.embed_tokens.weight.dtype),
    )

    # One malformed index alongside a valid index containing embed.weight must
    # propagate JSONDecodeError (with the affected filename), never silently
    # discarding the unreadable index and loading embed.weight.
    broken_idx_dir = tmp_path / "dsv4_one_bad_one_good_index"
    broken_idx_dir.mkdir()
    safetensors_torch.save_file(
        {"embed.weight": real_embed}, str(broken_idx_dir / "valid.safetensors")
    )
    (broken_idx_dir / "01_corrupt.safetensors.index.json").write_text(
        "{not-valid-json", encoding="utf-8"
    )
    (broken_idx_dir / "02_valid.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": "valid.safetensors"}}),
        encoding="utf-8",
    )
    broken_model = DSV4DSparkDraftModel(cfg)
    with pytest.raises(json.JSONDecodeError, match="01_corrupt.safetensors.index.json"):
        broken_model.load_embedding(str(broken_idx_dir))


def test_standard_target_export_overrides_conflicting_block_input_source_mode(
    tmp_path, caplog
) -> None:
    """Standard Qwen3 export overrides conflicting source block_input with block_output."""
    import logging

    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    qwen3_dir = tmp_path / "qwen3_std"
    qwen3_dir.mkdir()
    (qwen3_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 36}),
        encoding="utf-8",
    )

    source_dir = tmp_path / "source_block_input"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3DSparkModel"],
                "aux_hidden_state": "block_input",
                "target_layer_ids": [0, 8, 16, 24, 32],
                "dflash_config": {
                    "aux_hidden_state": "block_input",
                    "target_layer_ids": [0, 8, 16, 24, 32],
                },
                "dspark_config": {
                    "aux_hidden_state": "block_input",
                    "target_layer_ids": [0, 8, 16, 24, 32],
                },
            }
        ),
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "qwen3_export_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark",
                "architectures": ["DSparkDraftModel"],
                "aux_hidden_state": "block_input",
                "target_layer_ids": [0, 8, 16, 24, 32],
                "dflash_config": {"aux_hidden_state": "block_input"},
                "dspark_config": {"aux_hidden_state": "block_input"},
            }
        ),
        encoding="utf-8",
    )
    trainer_stub = SimpleNamespace(
        backend=SimpleNamespace(model_type="dspark"),
        config=SimpleNamespace(
            model=SimpleNamespace(path=str(qwen3_dir)),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dspark_target_layer_ids": [0, 8, 16, 24, 32]},
                )
            ),
        ),
    )

    with caplog.at_level(logging.WARNING):
        caplog.clear()
        _rewrite_standalone_block_runtime_config(trainer_stub, str(ckpt_dir))

    runtime_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    training_cfg = json.loads(
        (ckpt_dir / "speco_training_config.json").read_text(encoding="utf-8")
    )
    assert runtime_cfg["aux_hidden_state"] == "block_output"
    assert runtime_cfg["dflash_config"]["aux_hidden_state"] == "block_output"
    assert runtime_cfg["dspark_config"]["aux_hidden_state"] == "block_output"
    assert training_cfg["aux_hidden_state"] == "block_output"
    assert training_cfg["dflash_config"]["aux_hidden_state"] == "block_output"
    assert training_cfg["dspark_config"]["aux_hidden_state"] == "block_output"
    assert "block_input" in caplog.text and "block_output" in caplog.text

    # Unresolved target still preserves source block_input with an unresolved warning.
    unknown_ckpt = tmp_path / "unknown_export_ckpt"
    unknown_ckpt.mkdir()
    (unknown_ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark",
                "architectures": ["DSparkDraftModel"],
                "target_layer_ids": [0, 8, 16, 24, 32],
            }
        ),
        encoding="utf-8",
    )
    unknown_trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dspark"),
        config=SimpleNamespace(
            model=SimpleNamespace(path="Qwen/Unresolved-Target-ExportTest"),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dspark_target_layer_ids": [0, 8, 16, 24, 32]},
                )
            ),
        ),
    )
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        _rewrite_standalone_block_runtime_config(unknown_trainer, str(unknown_ckpt))
    unknown_runtime = json.loads(
        (unknown_ckpt / "config.json").read_text(encoding="utf-8")
    )
    assert unknown_runtime["aux_hidden_state"] == "block_input"
    assert "could not identify target architecture" in caplog.text.lower()


def test_r3_closure_snapshot_depth_precedence_missing_weight_map_and_chained_key_error(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression coverage for strict cached depth, snapshot-first precedence,
    missing index weight_map rejection, and chained non-dispatch KeyError."""
    torch = pytest.importorskip("torch")
    import huggingface_hub
    from safetensors.torch import save_file
    from transformers import AutoConfig, Qwen3Config
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from verl_speco.models.dsv4_dspark.configuration_dsv4_dspark import (
        DSV4DSparkConfig,
    )
    from verl_speco.models.dsv4_dspark.modeling_dsv4_dspark import (
        DSV4DSparkDraftModel,
    )
    from verl_speco.producer.target_config import is_unregistered_model_type_error
    from verl_speco.standalone_tq_training_launcher import (
        PipelineConfig,
        _target_final_layer_id,
        build_pipeline_commands,
    )
    from verl_speco.trainer.draft_training_loop import (
        _resolve_target_model_type,
        _rewrite_standalone_block_runtime_config,
    )
    from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

    # 1. P1-1: Cached depth=0 fails closed for DFLASH2 launcher and standard replay;
    # explicit allow_heuristic=False fails closed (preserving documented True default
    # for upstream contract tests) and is not bypassed for remote endpoints.
    zero_q4_cache = tmp_path / "cached_qwen4_depth0" / "config.json"
    zero_q4_cache.parent.mkdir()
    zero_q4_cache.write_text(
        json.dumps({"model_type": "qwen4_moe", "num_hidden_layers": 0}),
        encoding="utf-8",
    )
    zero_q3_cache = tmp_path / "cached_qwen3_depth0" / "config.json"
    zero_q3_cache.parent.mkdir()
    zero_q3_cache.write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 0}),
        encoding="utf-8",
    )
    cache_map = {
        "Qwen/Cached-Qwen4-ZeroDepth": str(zero_q4_cache),
        "Qwen/Cached-Qwen3-ZeroDepth": str(zero_q3_cache),
    }
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, **kwargs: cache_map.get(repo_id)
        if filename == "config.json"
        else None,
    )

    dflash2_cfg = PipelineConfig(
        input_path="/data/train.jsonl",
        model_path="Qwen/Cached-Qwen4-ZeroDepth",
        tokenizer_path="Qwen/Cached-Qwen4-ZeroDepth",
        algorithm="DFLASH2",
        vllm_aux_hidden_state_layer_ids=(20, 24, 28, 32, 36),
        target_layer_ids=(19, 23, 27, 31, 35),
        vllm_endpoints=("http://127.0.0.1:8000/v1",),
        run_id="r3_dflash2_zero_depth",
    )
    with pytest.raises(ValueError, match="num_hidden_layers"):
        build_pipeline_commands(
            dflash2_cfg,
            ["actor_rollout_ref.rollout.drafter.speculative_algorithm=DFLASH2"],
            ray_address="127.0.0.1:6379",
            env={},
            allow_unresolved_depth_heuristic=False,
        )

    in_mem_q3 = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=36,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
        rms_norm_eps=1e-3,
    )
    with pytest.raises(ValueError, match="num_hidden_layers"):
        load_vllm_final_norm(
            "Qwen/Cached-Qwen3-ZeroDepth",
            dtype=torch.float32,
            target_config=in_mem_q3,
        )

    with pytest.raises(ValueError, match="Cannot determine target num_hidden_layers"):
        _target_final_layer_id(
            "Qwen/Uncached-ExplicitStrict",
            (1, 9, 17, 25, 33),
            allow_heuristic=False,
        )

    remote_dspark_cfg = PipelineConfig(
        input_path="/data/train.jsonl",
        model_path="Qwen/Uncached-RemoteEndpoint",
        tokenizer_path="Qwen/Uncached-RemoteEndpoint",
        algorithm="DSPARK",
        vllm_aux_hidden_state_layer_ids=(1, 9, 17, 25, 33),
        target_layer_ids=(0, 8, 16, 24, 32),
        vllm_endpoints=("http://192.0.2.1:8000/v1",),
        run_id="r3_remote_strict",
    )
    with pytest.raises(ValueError, match="Cannot determine target num_hidden_layers"):
        build_pipeline_commands(
            remote_dspark_cfg,
            ["actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK"],
            ray_address="127.0.0.1:6379",
            env={},
            allow_unresolved_depth_heuristic=False,
        )

    # 2. P1-3: Snapshot-first precedence for rms_norm_eps, typeless snapshot,
    # corrupt trainer path alongside valid hf_config_path, and LiLiCorr family override.
    q3_snap = tmp_path / "qwen3_eps_snap"
    q3_snap.mkdir()
    snap_q3_cfg = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=36,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
        rms_norm_eps=1e-6,
    )
    snap_q3_cfg.save_pretrained(q3_snap)
    norm_w = torch.ones(16, dtype=torch.float32) * 1.5
    save_file({"model.norm.weight": norm_w}, str(q3_snap / "model.safetensors"))
    loaded_norm = load_vllm_final_norm(
        str(q3_snap), dtype=torch.float32, target_config=in_mem_q3
    )
    assert getattr(loaded_norm, "variance_epsilon", None) == pytest.approx(1e-6)

    typeless_snap = tmp_path / "typeless_depth40"
    typeless_snap.mkdir()
    (typeless_snap / "config.json").write_text(
        json.dumps({"num_hidden_layers": 40}), encoding="utf-8"
    )
    in_mem_q4_36 = SimpleNamespace(model_type="qwen4_moe", num_hidden_layers=36)
    with pytest.raises(ValueError):
        load_vllm_final_norm(
            str(typeless_snap), dtype=torch.float32, target_config=in_mem_q4_36
        )

    valid_hf_dir = tmp_path / "valid_hf_qwen4"
    valid_hf_dir.mkdir()
    (valid_hf_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "num_hidden_layers": 40}),
        encoding="utf-8",
    )
    broken_trainer_dir = tmp_path / "broken_trainer_model"
    broken_trainer_dir.mkdir()
    (broken_trainer_dir / "config.json").write_text("{corrupt", encoding="utf-8")
    ckpt_dir = tmp_path / "export_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dspark",
                "architectures": ["DSparkDraftModel"],
                "target_layer_ids": [19, 23, 27, 31, 35],
            }
        ),
        encoding="utf-8",
    )
    mixed_trainer = SimpleNamespace(
        backend=SimpleNamespace(
            model_type="dspark",
            target_model_config=SimpleNamespace(hf_config_path=str(valid_hf_dir)),
        ),
        config=SimpleNamespace(
            model=SimpleNamespace(path=str(broken_trainer_dir)),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=None,
                    training={"dspark_target_layer_ids": [19, 23, 27, 31, 35]},
                )
            ),
        ),
    )
    with pytest.raises(ValueError, match="not a valid JSON object"):
        _rewrite_standalone_block_runtime_config(mixed_trainer, str(ckpt_dir))

    lilicorr_trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="lilicorr"),
        config=SimpleNamespace(model=SimpleNamespace(path=str(valid_hf_dir))),
    )
    resolved_family = _resolve_target_model_type(
        lilicorr_trainer,
        runtime_config={"target_model_type": "qwen3"},
        training_config={"target_model_type": "qwen3"},
    )
    assert resolved_family == "qwen4_moe"

    # Two-export LiLiCorr round-trip: authoritative qwen3_moe snapshot overrides
    # stale target_model_type="qwen3" in BOTH config.json and speco_training_config.json,
    # so a subsequent export without any snapshot or loaded config preserves qwen3_moe.
    q3_moe_dir = tmp_path / "qwen3_moe_snap"
    q3_moe_dir.mkdir()
    (q3_moe_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "num_hidden_layers": 36}),
        encoding="utf-8",
    )
    lilicorr_ckpt1 = tmp_path / "lilicorr_export_1"
    lilicorr_ckpt1.mkdir()
    base_lilicorr_cfg = {
        "model_type": "lilicorr",
        "architectures": ["LiLiCorrDraftModel"],
        "vocab_size": 64,
        "target_layer_ids": [0, 8, 16, 24, 32],
        "target_model_type": "qwen3",
        "dflash_config": {"block_size": 8},
    }
    (lilicorr_ckpt1 / "config.json").write_text(
        json.dumps(base_lilicorr_cfg), encoding="utf-8"
    )
    lilicorr_trainer_1 = SimpleNamespace(
        backend=SimpleNamespace(model_type="lilicorr"),
        config=SimpleNamespace(
            model=SimpleNamespace(path=str(q3_moe_dir)),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=None,
                    training={"lilicorr_target_layer_ids": [0, 8, 16, 24, 32]},
                )
            ),
        ),
    )
    _rewrite_standalone_block_runtime_config(lilicorr_trainer_1, str(lilicorr_ckpt1))
    rt1 = json.loads((lilicorr_ckpt1 / "config.json").read_text(encoding="utf-8"))
    tr1 = json.loads(
        (lilicorr_ckpt1 / "speco_training_config.json").read_text(encoding="utf-8")
    )
    assert rt1["model_type"] == "qwen3_moe"
    assert rt1["target_model_type"] == "qwen3_moe"
    assert tr1["target_model_type"] == "qwen3_moe"

    lilicorr_ckpt2 = tmp_path / "lilicorr_export_2"
    lilicorr_ckpt2.mkdir()
    (lilicorr_ckpt2 / "config.json").write_text(json.dumps(tr1), encoding="utf-8")
    lilicorr_trainer_2 = SimpleNamespace(
        backend=SimpleNamespace(model_type="lilicorr"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(lilicorr_ckpt1),
                    training={"lilicorr_target_layer_ids": [0, 8, 16, 24, 32]},
                )
            ),
        ),
    )
    _rewrite_standalone_block_runtime_config(lilicorr_trainer_2, str(lilicorr_ckpt2))
    rt2 = json.loads((lilicorr_ckpt2 / "config.json").read_text(encoding="utf-8"))
    tr2 = json.loads(
        (lilicorr_ckpt2 / "speco_training_config.json").read_text(encoding="utf-8")
    )
    assert rt2["model_type"] == "qwen3_moe"
    assert rt2["target_model_type"] == "qwen3_moe"
    assert tr2["target_model_type"] == "qwen3_moe"

    # P2-1 check: cache_path depth takes precedence over stale in-memory target_config.
    assert (
        _target_final_layer_id(
            "Qwen/Uncached-CachePrecedence",
            (20, 24, 28, 32, 36),
            cache_path=str(valid_hf_dir),
            target_config=in_mem_q3,
            allow_heuristic=False,
        )
        == 40
    )

    # 3. P1-5: DSV4 load_embedding rejects index files missing "weight_map".
    for idx_name, payload in (
        ("empty_obj", {}),
        ("metadata_only", {"metadata": {"total_size": 128}}),
    ):
        dsv4_dir = tmp_path / f"dsv4_missing_wm_{idx_name}"
        dsv4_dir.mkdir()
        shard_path = dsv4_dir / "model-00001.safetensors"
        save_file({"embed.weight": torch.ones((64, 16))}, str(shard_path))
        (dsv4_dir / "01_missing.safetensors.index.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        (dsv4_dir / "02_valid.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"embed.weight": shard_path.name}}),
            encoding="utf-8",
        )
        dsv4_cfg = DSV4DSparkConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            dsv4_num_heads=2,
            dsv4_head_dim=8,
            dsv4_rope_head_dim=4,
            dsv4_q_lora_rank=8,
            dsv4_o_lora_rank=8,
            dsv4_o_groups=1,
            dsv4_n_routed_experts=2,
            dsv4_n_shared_experts=1,
            dsv4_n_activated_experts=1,
            dsv4_moe_inter_dim=16,
            dsv4_hc_mult=2,
        )
        dsv4_model = DSV4DSparkDraftModel(dsv4_cfg)
        with pytest.raises(ValueError, match="weight_map"):
            dsv4_model.load_embedding(str(dsv4_dir))

    # 4. P2-2: Chained unrelated dispatch __context__/__cause__ must NOT bless
    # a non-dispatch KeyError raised outside configuration_auto.
    raw_unreg = {"model_type": "unreg_arch_xyz"}
    try:
        try:
            _ = CONFIG_MAPPING["other_missing_arch_abc"]
        except KeyError:
            raise KeyError("unreg_arch_xyz")
    except KeyError as chained_ctx_err:
        assert not is_unregistered_model_type_error(
            chained_ctx_err, raw_unreg, CONFIG_MAPPING
        )

    try:
        try:
            _ = CONFIG_MAPPING["other_missing_arch_abc"]
        except KeyError as cause_err:
            raise KeyError("unreg_arch_xyz") from cause_err
    except KeyError as chained_cause_err:
        assert not is_unregistered_model_type_error(
            chained_cause_err, raw_unreg, CONFIG_MAPPING
        )

    # Confirm real AutoConfig dispatch failure for unregistered type still qualifies.
    real_unreg_dir = tmp_path / "real_unreg_arch"
    real_unreg_dir.mkdir()
    (real_unreg_dir / "config.json").write_text(json.dumps(raw_unreg), encoding="utf-8")
    with pytest.raises(ValueError) as real_exc:
        AutoConfig.from_pretrained(str(real_unreg_dir), local_files_only=True)
    assert is_unregistered_model_type_error(real_exc.value, raw_unreg, CONFIG_MAPPING)
