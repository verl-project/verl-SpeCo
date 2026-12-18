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
    NO_FINAL_NORM_MODEL_TYPES,
    extract_target_text_config,
    load_local_target_config,
    resolve_local_num_hidden_layers,
    resolve_num_hidden_layers_from_config,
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
    assert target_uses_final_norm(load_local_target_config(cfg_dir)) is expected_uses_norm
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
    safetensors_torch.save_file(qwen4_keys, str(ckpt_dir / "model-00001-of-00001.safetensors"))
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

    assert resolve_embedding_key(str(ckpt_dir)) == "model.language_model.embed_tokens.weight"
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
    assert (sample.hidden_states[:, 2 * hidden_size :] - raw[:, 2]).abs().max().item() == 0.0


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

    from verl_speco.backends import dflash_trainer_backend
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
        "model.language_model.layers.0.linear_attn.norm.weight": torch.randn(hidden_size),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.randn(
            4 * hidden_size
        ),
        "mtp.layers.0.self_attn.q_norm.weight": torch.randn(head_dim),
    }
    safetensors_torch.save_file(tensors, str(target_dir / "model-00001-of-00001.safetensors"))
    (target_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}
        ),
        encoding="utf-8",
    )

    # Ensure build_model runs on CPU and survives Transformers without qwen4_moe.
    monkeypatch.setattr(dflash_trainer_backend, "device_name", "cpu")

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
