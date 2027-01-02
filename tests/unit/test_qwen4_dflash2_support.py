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
"""Unit and backend tests for Qwen4 no-final-norm DFlash2 drafter support."""

from __future__ import annotations

import json
import warnings
from types import SimpleNamespace

import pytest

from verl_speco.producer.target_config import (
    load_local_target_config,
    resolve_local_num_hidden_layers,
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


def test_qwen4_dflash2_target_config_and_layer_ids(tmp_path) -> None:
    """Pure-Python contract test for Qwen4 target depth, no-final-norm, and DFlash2 layer IDs."""
    target_dir = tmp_path / "qwen4_35b"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )

    assert resolve_local_num_hidden_layers(target_dir) == 40
    assert target_uses_final_norm(target_dir) is False
    assert target_uses_final_norm(load_local_target_config(target_dir)) is False

    assert normalize_standalone_layer_ids("DFLASH2", None, [2, 10, 20, 30, 37]) == (
        (1, 9, 19, 29, 36),
        (2, 10, 20, 30, 37),
    )


def test_qwen4_dflash2_launcher_and_oldlogprob_contract(tmp_path) -> None:
    """Launcher pipeline and old-logprob layer-ID contract for Qwen4 DFlash2."""
    pytest.importorskip("omegaconf")
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_oldlogprob_aux_layer_ids,
    )
    from verl_speco.standalone_tq_training_launcher import (
        build_pipeline_commands,
        resolve_pipeline_config,
    )

    target_dir = tmp_path / "qwen4_35b"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )
    train_file = tmp_path / "train.jsonl"
    train_file.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    assert resolve_oldlogprob_aux_layer_ids(
        {
            "speculative_algorithm": "DFLASH2",
            "training": {"dflash2_num_target_layers": 5},
        },
        target_num_hidden_layers=40,
    ) == [1, 10, 19, 28, 37]

    args = [
        f"data.train_files={train_file}",
        f"actor_rollout_ref.model.path={target_dir}",
        "actor_rollout_ref.rollout.drafter.speculative_algorithm=DFLASH2",
        "actor_rollout_ref.rollout.drafter.training.dflash2_block_size=8",
        "actor_rollout_ref.rollout.drafter.training.dflash2_num_target_layers=5",
        "speco.standalone_tq_producer.vllm_aux_hidden_state_layer_ids=[2,10,20,30,37]",
    ]
    pipeline_cfg = resolve_pipeline_config(args, environ={})
    commands = build_pipeline_commands(
        pipeline_cfg, args, ray_address="ray://unit", env={}
    )
    assert pipeline_cfg.target_layer_ids == (1, 9, 19, 29, 36)
    assert pipeline_cfg.vllm_aux_hidden_state_layer_ids == (2, 10, 20, 30, 37)
    assert (
        "actor_rollout_ref.rollout.drafter.training.dflash2_target_layer_ids=[1,9,19,29,36]"
        in commands.consumer_overrides
    )
    assert (
        "actor_rollout_ref.rollout.drafter.training.dflash2_num_target_layers=5"
        in commands.consumer_overrides
    )


def test_qwen4_dflash2_cold_start_runtime_config_rewrite(tmp_path) -> None:
    """Cold-start DFlash2 export rewrites model_type='dflash2' -> 'qwen3' for vLLM."""
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from verl_speco.integration.vllm_runtime import (
        _normalize_dflash2_runtime_aliases,
        _validate_vllm_dflash_drafter_config,
    )
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    target_dir = tmp_path / "qwen4_35b"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )

    checkpoint_dir = tmp_path / "cold_start_dflash2_ckpt"
    checkpoint_dir.mkdir()
    training_config = {
        "model_type": "dflash2",
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1048576,
        "rope_theta": 10000000.0,
        "tie_word_embeddings": False,
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "mask_token_id": 248077,
        "num_context_layers": 5,
        "num_target_layers": 40,
        "target_num_hidden_layers": 40,
        "target_layer_ids": [1, 9, 19, 29, 36],
        "dflash_config": {
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "mask_token_id": 248077,
            "target_layer_ids": [1, 9, 19, 29, 36],
        },
    }
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config), encoding="utf-8"
    )

    trainer_stub = SimpleNamespace(
        backend=SimpleNamespace(model_type="dflash2"),
        config=SimpleNamespace(
            model=SimpleNamespace(path=str(target_dir)),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path="",
                    training={"dflash2_target_layer_ids": [1, 9, 19, 29, 36]},
                )
            ),
        ),
    )
    _rewrite_standalone_block_runtime_config(trainer_stub, str(checkpoint_dir))

    exported = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    assert exported["model_type"] == "qwen3"
    assert exported["architectures"] == ["DFlash2DraftModel"]
    assert exported["speco_training_model_type"] == "dflash2"
    assert exported["head_dim"] == 256
    assert exported["rope_theta"] == pytest.approx(10000000.0)
    assert exported["vocab_size"] == 248320
    assert exported["mask_token_id"] == 248077
    assert exported["target_layer_ids"] == [1, 9, 19, 29, 36]
    assert exported["eagle_aux_hidden_state_layer_ids"] == [2, 10, 20, 30, 37]
    assert exported["dflash_config"]["block_size"] == 8
    assert exported["dflash_config"]["conv_kernel_size"] == 2
    assert exported["dflash_config"]["conv_group_size"] == 16
    assert exported["dflash_config"]["selector_rank"] == 256
    assert exported["dflash_config"]["selector_top_k"] == 16
    assert exported["dflash_config"]["mask_token_id"] == 248077
    assert exported["dflash_config"]["target_layer_ids"] == [1, 9, 19, 29, 36]

    _validate_vllm_dflash_drafter_config(str(checkpoint_dir), algorithm="DFLASH2")
    _validate_vllm_dflash_drafter_config(str(checkpoint_dir), algorithm="DFLASH")
    assert _normalize_dflash2_runtime_aliases(exported) is False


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


def test_qwen4_dflash2_fallback_config_geometry_and_bounded_rotary_init(
    tmp_path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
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
                    "dflash2_block_size": 8,
                    "dflash2_num_hidden_layers": 5,
                    "dflash2_num_target_layers": 5,
                    "dflash2_target_layer_ids": [1, 9, 19, 29, 36],
                    "dflash2_mask_token_id": 248077,
                    "dflash2_conv_kernel_size": 2,
                    "dflash2_conv_group_size": 16,
                    "dflash2_selector_rank": 256,
                    "dflash2_selector_top_k": 16,
                },
            )
        ),
    )
    backend = DFlash2TrainerBackend(cfg, cfg.model)
    target_hf_cfg = backend._get_target_hf_config()
    draft_cfg = backend._build_fallback_config(target_hf_cfg)

    assert draft_cfg.hidden_size == 2048
    assert draft_cfg.head_dim == 256
    assert draft_cfg.num_attention_heads == 16
    assert draft_cfg.num_key_value_heads == 2
    assert draft_cfg.intermediate_size == 2048 * 4
    assert draft_cfg.num_hidden_layers == 5
    assert draft_cfg.num_target_layers == 40
    assert draft_cfg.target_num_hidden_layers == 40
    assert draft_cfg.num_context_layers == 5
    assert draft_cfg.target_layer_ids == [1, 9, 19, 29, 36]
    assert draft_cfg.vocab_size == 248320
    assert draft_cfg.mask_token_id == 248077
    assert draft_cfg.rope_theta == pytest.approx(10000000.0)
    assert draft_cfg.max_position_embeddings == 1048576
    assert draft_cfg.block_size == 8
    assert draft_cfg.conv_kernel_size == 2
    assert draft_cfg.conv_group_size == 16
    assert draft_cfg.selector_rank == 256
    assert draft_cfg.selector_top_k == 16
    assert draft_cfg.architectures == ["DFlash2DraftModel"]

    # Explicit dflash2_intermediate_size overrides the absent target intermediate_size.
    cfg.rollout.drafter.training["dflash2_intermediate_size"] = 6144
    custom_cfg = backend._build_fallback_config(target_hf_cfg)
    assert custom_cfg.intermediate_size == 6144

    # to_diff_dict() must keep full geometry & default DFlash2 knobs for cold-start Qwen3 export.
    diff_serialized = json.loads(draft_cfg.to_json_string(use_diff=True))
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "rms_norm_eps",
        "max_position_embeddings",
        "rope_theta",
        "tie_word_embeddings",
        "block_size",
        "conv_kernel_size",
        "conv_group_size",
        "selector_rank",
        "selector_top_k",
        "mask_token_id",
        "target_layer_ids",
        "dflash_config",
    ):
        assert key in diff_serialized, f"to_diff_dict stripped {key!r}"

    # 1M max_position_embeddings must not eagerly allocate a multi-GiB RoPE cache.
    rotary = DFlashRotaryEmbedding(
        dim=256, max_position_embeddings=1048576, base=10000000.0
    )
    assert rotary.max_seq_len_cached == DFlashRotaryEmbedding._MAX_INITIAL_CACHE_LEN
    cos_small, sin_small = rotary(torch.zeros(1, 1, 16, 256), seq_len=16)
    assert cos_small.shape == (1, 1, 16, 256)
    assert sin_small.shape == (1, 1, 16, 256)


def test_qwen4_dflash2_backend_e2e_no_final_norm_training_mixed_dtype_and_export(
    tmp_path, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")

    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.integration.vllm_runtime import (
        _normalize_dflash2_runtime_aliases,
        _validate_vllm_dflash_drafter_config,
    )
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    torch.manual_seed(0)
    hidden_size = 32
    head_dim = 32  # Deliberately != hidden_size // num_attention_heads (32 // 2 = 16)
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

    monkeypatch.setattr("verl.utils.device.get_device_name", lambda: "cpu")
    _hide_qwen4_from_config_mapping(monkeypatch)

    def _refuse(*args, **kwargs):
        raise ValueError("Unrecognized model_type 'qwen4_moe'")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _refuse)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", _refuse)

    def _make_cfg(spec_model_path: str = "", layout: str = "dflash_aux_plus_last"):
        training_cfg = {
            "mode": "offline",
            "use_logits": False,
            "feature_store": {"type": "ray_reference"},
            "transfer_queue": {
                "expected_feature": {
                    "payload_kind": "vllm_reference",
                    "hidden_states_layout": layout,
                }
            },
            "dflash2_block_size": 4,
            "dflash2_num_anchors": 8,
            "dflash2_num_hidden_layers": 1,
            "dflash2_num_target_layers": 5,
            "dflash2_target_layer_ids": [1, 9, 19, 29, 36],
            "dflash2_mask_token_id": vocab_size - 1,
            "dflash2_conv_kernel_size": 2,
            "dflash2_conv_group_size": 16,
            "dflash2_selector_rank": 16,
            "dflash2_selector_top_k": 16,
            "dflash2_selector_loss_weight": 1.0,
        }
        model_cfg = {
            "path": str(target_dir),
            "trust_remote_code": False,
        }
        return SimpleNamespace(
            model=SimpleNamespace(
                path=str(target_dir),
                trust_remote_code=False,
                get=model_cfg.get,
            ),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=spec_model_path,
                    training=training_cfg,
                )
            ),
        )

    cfg = _make_cfg(spec_model_path="", layout="dflash_aux_plus_last")
    backend = DFlash2TrainerBackend(cfg, cfg.model)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        training_model, drafter_config = backend.build_model()

    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert type(training_model.verifier_norm) is torch.nn.Identity
    assert drafter_config.head_dim == head_dim
    assert drafter_config.num_target_layers == num_layers
    assert drafter_config.target_layer_ids == [1, 9, 19, 29, 36]
    assert training_model.draft_model.layers[0].self_attn.head_dim == head_dim
    assert training_model.draft_model.layers[0].attention_conv is not None
    assert training_model.draft_model.layers[0].mlp_conv is not None
    assert torch.equal(training_model.draft_model.embed_tokens.weight, embed_weight)
    assert not training_model.draft_model.embed_tokens.weight.requires_grad
    assert torch.equal(backend.target_lm_head.fc.weight, lm_head_weight)
    assert not backend.target_lm_head.fc.weight.requires_grad

    # Default dflash_aux layout also binds Identity verifier_norm on Qwen4 without warnings.
    aux_cfg = _make_cfg(spec_model_path="", layout="dflash_aux")
    aux_model, _ = DFlash2TrainerBackend(aux_cfg, aux_cfg.model).build_model()
    assert type(aux_model.verifier_norm) is torch.nn.Identity

    # Exact target_lm_head(h) parity with Identity verifier_norm (max_diff == 0.0).
    probe_h = torch.randn(2, 6, hidden_size) * 3.5
    direct_logits = backend.target_lm_head(probe_h)
    via_verifier_logits = torch.nn.functional.linear(
        training_model.verifier_norm(probe_h), backend.target_lm_head.fc.weight
    )
    assert (direct_logits - via_verifier_logits).abs().max().item() == 0.0

    # End-to-end compute_loss + backward on raw_target_residual Qwen4 hidden states.
    bsz, seq_len = 2, 16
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
    assert "selector_loss" in output["diagnostics"]
    assert float(output["diagnostics"]["selector_coverage_count"]) > 0
    loss.backward()

    assert training_model.draft_model.fc.weight.grad is not None
    assert training_model.draft_model.fc.weight.grad.abs().sum().item() > 0.0
    assert (
        training_model.draft_model.layers[0].attention_conv.base_kernel.grad is not None
    )
    assert (
        training_model.draft_model.layers[0]
        .attention_conv.base_kernel.grad.abs()
        .sum()
        .item()
        > 0.0
    )
    assert (
        training_model.draft_model.layers[
            0
        ].attention_conv.kernel_projection.weight.grad
        is not None
    )
    assert (
        training_model.draft_model.layers[0]
        .attention_conv.kernel_projection.weight.grad.abs()
        .sum()
        .item()
        > 0.0
    )
    assert (
        training_model.draft_model.candidate_selector.hidden_projection.weight.grad
        is not None
    )
    assert (
        training_model.draft_model.candidate_selector.hidden_projection.weight.grad.abs()
        .sum()
        .item()
        > 0.0
    )
    assert (
        training_model.draft_model.candidate_selector.predecessor_codebook.weight.grad
        is not None
    )
    assert (
        training_model.draft_model.candidate_selector.successor_codebook.weight.grad
        is not None
    )
    assert training_model.draft_model.embed_tokens.weight.grad is None
    assert backend.target_lm_head.fc.weight.grad is None

    # Non-autocast mixed-dtype check: BF16 draft model + BF16 hidden states vs FP32 target lm_head
    # (including adaptive_hybrid TV+KL loss with Identity verifier_norm and CandidateSelector).
    training_model.zero_grad(set_to_none=True)
    mixed_draft = DFlash2DraftModel(drafter_config).to(torch.bfloat16)
    mixed_draft.load_embedding(str(target_dir))
    mixed_draft.freeze_embedding()
    mixed_model = DFlash2TrainingModel(
        draft_model=mixed_draft,
        verifier_norm=torch.nn.Identity(),
        target_hidden_clip_value=1.0e4,
        block_size=4,
        num_anchors=8,
        lk_loss_alpha=0.5,
        lk_loss_type="adaptive_hybrid",
        selector_loss_weight=1.0,
    )
    mixed_batch = {
        **batch,
        "hidden_states": batch["hidden_states"].to(torch.bfloat16),
        "target_last_hidden_states": batch["target_last_hidden_states"].to(
            torch.bfloat16
        ),
    }
    assert backend.target_lm_head.fc.weight.dtype == torch.float32
    mixed_out = backend.compute_loss(mixed_model, mixed_batch, 0)
    mixed_loss = mixed_out["total_local_ploss"] / mixed_out[
        "local_num_tokens"
    ].clamp_min(1.0)
    assert torch.isfinite(mixed_loss)
    mixed_loss.backward()
    assert mixed_draft.fc.weight.grad is not None
    assert mixed_draft.fc.weight.grad.abs().sum().item() > 0.0
    assert mixed_draft.layers[0].attention_conv.base_kernel.grad is not None
    assert mixed_draft.candidate_selector.hidden_projection.weight.grad is not None

    # CandidateSelector.select() must also handle BF16 hidden states with FP32 logits.
    sel_path, sel_cands = mixed_draft.candidate_selector.select(
        torch.randn(2, 4, hidden_size, dtype=torch.bfloat16),
        torch.randn(2, 4, vocab_size, dtype=torch.float32),
        torch.randint(0, vocab_size, (2,)),
    )
    assert sel_path.shape == (2, 4)
    assert sel_cands.shape == (2, 4, 16)

    # Export checkpoint -> standalone runtime config rewrite -> vLLM validation -> warm-start reload parity 0.0.
    export_dir = tmp_path / "exported_dflash2"
    explicit_state = training_model.draft_model.state_dict()
    training_model.draft_model.save_pretrained(
        export_dir, state_dict=explicit_state, safe_serialization=True
    )
    # Caller's state_dict must not be mutated, while disk weights carry bare vLLM/z-lab codebook keys.
    assert "candidate_selector.predecessor_codebook.weight" in explicit_state
    assert "candidate_selector.successor_codebook.weight" in explicit_state
    exported_weights = safetensors_torch.load_file(
        str(export_dir / "model.safetensors")
    )
    assert "candidate_selector.predecessor_codebook" in exported_weights
    assert "candidate_selector.successor_codebook" in exported_weights
    assert "candidate_selector.predecessor_codebook.weight" not in exported_weights
    assert "candidate_selector.successor_codebook.weight" not in exported_weights
    assert torch.equal(
        exported_weights["candidate_selector.predecessor_codebook"],
        training_model.draft_model.candidate_selector.predecessor_codebook.weight,
    )
    assert torch.equal(
        exported_weights["candidate_selector.successor_codebook"],
        training_model.draft_model.candidate_selector.successor_codebook.weight,
    )
    trainer_stub = SimpleNamespace(
        backend=backend,
        config=cfg,
    )
    _rewrite_standalone_block_runtime_config(trainer_stub, str(export_dir))

    exported_cfg = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    assert exported_cfg["model_type"] == "qwen3"
    assert exported_cfg["architectures"] == ["DFlash2DraftModel"]
    assert exported_cfg["speco_training_model_type"] == "dflash2"
    assert exported_cfg["head_dim"] == head_dim
    assert exported_cfg["num_hidden_layers"] == 1
    assert exported_cfg["rms_norm_eps"] == pytest.approx(1e-6)
    assert exported_cfg["target_layer_ids"] == [1, 9, 19, 29, 36]
    assert exported_cfg["eagle_aux_hidden_state_layer_ids"] == [2, 10, 20, 30, 37]
    assert exported_cfg["aux_hidden_state"] == "block_input"
    assert exported_cfg["dflash_config"]["aux_hidden_state"] == "block_input"
    assert exported_cfg["dflash_config"]["block_size"] == 4
    assert exported_cfg["dflash_config"]["conv_kernel_size"] == 2
    assert exported_cfg["dflash_config"]["conv_group_size"] == 16
    assert exported_cfg["dflash_config"]["selector_rank"] == 16
    assert exported_cfg["dflash_config"]["selector_top_k"] == 16
    assert exported_cfg["dflash_config"]["mask_token_id"] == vocab_size - 1
    assert exported_cfg["dflash_config"]["target_layer_ids"] == [1, 9, 19, 29, 36]

    _validate_vllm_dflash_drafter_config(str(export_dir), algorithm="DFLASH2")
    _validate_vllm_dflash_drafter_config(str(export_dir), algorithm="DFLASH")
    assert _normalize_dflash2_runtime_aliases(exported_cfg) is False

    # Warm-start reload via DFlash2TrainerBackend.build_model() must bind Identity verifier_norm
    # and match exported backbone + candidate selector bitwise (max_diff == 0.0).
    warm_cfg = _make_cfg(spec_model_path=str(export_dir), layout="dflash_aux_plus_last")
    warm_backend = DFlash2TrainerBackend(warm_cfg, warm_cfg.model)
    warm_training_model, warm_drafter_config = warm_backend.build_model()
    assert type(warm_training_model.verifier_norm) is torch.nn.Identity
    assert warm_drafter_config.head_dim == head_dim
    assert warm_drafter_config.target_layer_ids == [1, 9, 19, 29, 36]

    reloaded_cfg = DFlash2Config.from_dflash2_pretrained(str(export_dir))
    assert reloaded_cfg.head_dim == head_dim
    assert reloaded_cfg.block_size == 4
    assert reloaded_cfg.selector_rank == 16

    training_model.draft_model.eval()
    warm_training_model.draft_model.eval()
    with torch.no_grad():
        aux_inputs = [torch.randn(1, 6, hidden_size) for _ in range(5)]
        ctx_a = training_model.draft_model.extract_context_feature(aux_inputs)
        ctx_b = warm_training_model.draft_model.extract_context_feature(aux_inputs)
        draft_ids = torch.randint(0, vocab_size, (1, 4))
        draft_pos = torch.arange(4).unsqueeze(0)
        ctx_pos = torch.arange(6).unsqueeze(0)
        out_a = training_model.draft_model(
            draft_input_ids=draft_ids,
            context_feature=ctx_a,
            draft_position_ids=draft_pos,
            context_position_ids=ctx_pos,
        )
        out_b = warm_training_model.draft_model(
            draft_input_ids=draft_ids,
            context_feature=ctx_b,
            draft_position_ids=draft_pos,
            context_position_ids=ctx_pos,
        )
        assert (out_a - out_b).abs().max().item() == 0.0

        logits = torch.nn.functional.linear(out_a, backend.target_lm_head.fc.weight)
        anchor_ids = torch.tensor([1])
        path_a, cands_a = training_model.draft_model.candidate_selector.select(
            out_a, logits, anchor_ids
        )
        path_b, cands_b = warm_training_model.draft_model.candidate_selector.select(
            out_b, logits, anchor_ids
        )
        assert torch.equal(path_a, path_b)
        assert torch.equal(cands_a, cands_b)


def test_qwen4_dflash2_warm_start_null_num_target_layers():
    """Pretrained DFlash2 configs with ``num_target_layers: null`` must resolve to target depth."""
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash2 import DFlash2Config

    cfg = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(training={"dflash2_num_target_layers": 5})
        )
    )
    backend = DFlash2TrainerBackend(cfg, SimpleNamespace(path="/unused"))
    draft_cfg = DFlash2Config.from_dflash2_dict(
        {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "num_target_layers": None,
            "target_hidden_size": 32,
            "target_num_hidden_layers": 40,
            "aux_hidden_state": "block_input",
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 63,
                "target_layer_ids": [19, 23, 27, 31, 35],
            },
        }
    )
    target_hf_config = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=32, num_hidden_layers=40)
    )
    backend._normalize_dflash_config(
        draft_cfg,
        target_hf_config=target_hf_config,
        normalized_state=None,
        spec_model_path="<null-num-target-layers-dflash2>",
    )
    assert draft_cfg.num_target_layers == 40
    assert draft_cfg.num_context_layers == 5
    assert draft_cfg.target_layer_ids == [19, 23, 27, 31, 35]


def test_dflash2_cpu_lk_chunk_recomputation_keeps_checkpointing_active(
    monkeypatch,
) -> None:
    """CPU LK chunk loss keeps activation checkpointing active and matches uncheckpointed grads."""
    torch = pytest.importorskip("torch")
    from verl_speco.backends import dflash_trainer_backend as dflash_mod
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    torch.manual_seed(0)
    vocab_size = 64
    hidden_size = 32
    cfg = DFlash2Config(
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        target_hidden_size=hidden_size,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[1, 5],
        mask_token_id=vocab_size - 1,
        block_size=4,
        num_anchors=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=8,
    )
    lm_head_weight = torch.randn(vocab_size, hidden_size)
    input_ids = torch.randint(0, vocab_size - 1, (1, 16))
    loss_mask = torch.ones(1, 16)
    hidden_states_list = [torch.randn(1, 16, hidden_size) for _ in range(2)]
    target_last_hidden = torch.randn(1, 16, hidden_size)

    model_ckpt = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(cfg),
        verifier_norm=torch.nn.Identity(),
        block_size=4,
        num_anchors=4,
        lk_loss_alpha=0.5,
        lk_loss_type="adaptive_hybrid",
        lk_chunk_size=2,
        selector_loss_weight=0.0,
    )
    model_ref = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(cfg),
        verifier_norm=torch.nn.Identity(),
        block_size=4,
        num_anchors=4,
        lk_loss_alpha=0.5,
        lk_loss_type="adaptive_hybrid",
        lk_chunk_size=2,
        selector_loss_weight=0.0,
    )
    model_ref.load_state_dict(model_ckpt.state_dict())

    orig_checkpoint = dflash_mod.checkpoint
    calls = 0

    def _counting_checkpoint(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_checkpoint(fn, *args, **kwargs)

    monkeypatch.setattr(dflash_mod, "checkpoint", _counting_checkpoint)
    torch.manual_seed(123)
    loss_ckpt, *_ = model_ckpt(
        input_ids=input_ids,
        hidden_states_list=hidden_states_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    loss_ckpt.backward()
    assert calls >= 2

    monkeypatch.setattr(dflash_mod, "checkpoint", lambda fn, *args, **kwargs: fn(*args))
    torch.manual_seed(123)
    loss_ref, *_ = model_ref(
        input_ids=input_ids,
        hidden_states_list=hidden_states_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    loss_ref.backward()

    torch.testing.assert_close(loss_ckpt, loss_ref, atol=1e-5, rtol=1e-5)
    assert model_ckpt.draft_model.fc.weight.grad is not None
    assert model_ref.draft_model.fc.weight.grad is not None
    torch.testing.assert_close(
        model_ckpt.draft_model.fc.weight.grad,
        model_ref.draft_model.fc.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )


def test_dflash2_cpu_lk_chunk_recomputation_skips_checkpointing_under_no_grad(
    monkeypatch,
) -> None:
    """CPU LK chunk loss skips activation checkpointing when torch.no_grad() is active."""
    torch = pytest.importorskip("torch")
    from verl_speco.backends import dflash_trainer_backend as dflash_mod
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    torch.manual_seed(0)
    vocab_size = 64
    hidden_size = 32
    cfg = DFlash2Config(
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        target_hidden_size=hidden_size,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[1, 5],
        mask_token_id=vocab_size - 1,
        block_size=4,
        num_anchors=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=8,
    )
    lm_head_weight = torch.randn(vocab_size, hidden_size)
    input_ids = torch.randint(0, vocab_size - 1, (1, 16))
    loss_mask = torch.ones(1, 16)
    hidden_states_list = [torch.randn(1, 16, hidden_size) for _ in range(2)]
    target_last_hidden = torch.randn(1, 16, hidden_size)

    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(cfg),
        verifier_norm=torch.nn.Identity(),
        block_size=4,
        num_anchors=4,
        lk_loss_alpha=0.5,
        lk_loss_type="adaptive_hybrid",
        lk_chunk_size=2,
        selector_loss_weight=0.0,
    )

    calls = 0

    def _forbid_checkpoint(fn, *args, **kwargs):
        nonlocal calls
        calls += 1
        return fn(*args)

    monkeypatch.setattr(dflash_mod, "checkpoint", _forbid_checkpoint)
    with torch.no_grad():
        torch.manual_seed(123)
        loss_no_grad, *_ = model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
            target_last_hidden_states=target_last_hidden,
        )
    assert calls == 0
    assert torch.isfinite(loss_no_grad)


def _published_zlab_dflash2_schema_dict(
    *,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 8,
    vocab_size: int = 64,
) -> dict:
    """Published z-lab DFlash2 config schema (e.g. Qwen3.8-27B-DFlash2 layout)."""
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1048576,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": 2048,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * num_hidden_layers,
        "num_target_layers": 64,
        "dflash_config": {
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 8,
            "mask_token_id": vocab_size - 1,
            "target_layer_ids": [5, 19, 33, 47, 61],
        },
    }


def _published_radixark_qwen4_dflash2_schema_dict(
    *,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 8,
    vocab_size: int = 64,
) -> dict:
    """Published RadixArk/SpecForge Qwen4 DFlash2 config schema (all 15 dflash_config fields)."""
    return {
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "draft_vocab_size": vocab_size,
        "max_position_embeddings": 1048576,
        "initializer_range": 0.02,
        "num_hidden_layers": num_hidden_layers,
        "model_type": "qwen3",
        "tie_word_embeddings": False,
        "intermediate_size": intermediate_size,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "use_gemma_norm": False,
        "num_attention_heads": num_attention_heads,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * num_hidden_layers,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "max_window_layers": num_hidden_layers,
        "rope_theta": 10000000,
        "partial_rotary_factor": 1.0,
        "rope_scaling": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        "rope_is_neox_style": True,
        "is_neox_style": True,
        "attention_sink_bias": False,
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "block_size": 8,
        "num_target_layers": None,
        "has_embed_tokens": False,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "num_target_layers": None,
            "mask_token_id": vocab_size - 1,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 8,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "projector_type": None,
            "attention_sink_bias": False,
            "attention_value_scale": None,
        },
        "architectures": ["DFlash2DraftModel"],
        "torch_dtype": "bfloat16",
        "specforge_artifact": {
            "format": "sglang",
            "version": 1,
            "converter_version": 1,
        },
        "dtype": "bfloat16",
    }


@pytest.mark.parametrize(
    "schema_name,schema_fn",
    [
        ("zlab_qwen38_dflash2", _published_zlab_dflash2_schema_dict),
        ("radixark_qwen4_dflash2", _published_radixark_qwen4_dflash2_schema_dict),
    ],
)
def test_published_dflash2_checkpoint_config_parity_export_reload_and_forward(
    tmp_path, schema_name, schema_fn
) -> None:
    """Published z-lab and RadixArk DFlash2 schemas match legacy full-lift config & forward parity."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    raw_cfg = schema_fn()
    source_dir = tmp_path / f"{schema_name}_src"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    # Compare legacy pre-PR AutoDraftModelConfig full-lift semantics vs current loaders.
    legacy_lifted = json.loads(json.dumps(raw_cfg))
    for k, v in (legacy_lifted.get("dflash_config") or {}).items():
        if legacy_lifted.get(k) is None and v is not None:
            legacy_lifted[k] = v
    legacy_lifted["model_type"] = DFlash2Config.model_type
    legacy_lifted["architectures"] = ["DFlash2DraftModel"]
    legacy_cfg = DFlash2Config.from_dict(legacy_lifted)

    from_pretrained_cfg = DFlash2Config.from_dflash2_pretrained(str(source_dir))
    from_auto_cfg = AutoDraftModelConfig.from_file(str(source_dir / "config.json"))
    from_hf_cfg = DFlash2Config.from_pretrained(str(source_dir))

    for candidate in (from_pretrained_cfg, from_auto_cfg, from_hf_cfg):
        assert isinstance(candidate, DFlash2Config)
        assert candidate.model_type == "dflash2"
        assert candidate.architectures == ["DFlash2DraftModel"]
        for key, value in raw_cfg["dflash_config"].items():
            if value is not None:
                assert getattr(candidate, key) == getattr(legacy_cfg, key)
                assert getattr(candidate, key) == value
            assert key in candidate.dflash_config
            assert candidate.dflash_config[key] == value
        assert candidate.head_dim == raw_cfg["head_dim"]
        assert candidate.rope_theta == pytest.approx(10000000.0)
        assert candidate.sliding_window == 2048
        assert candidate.use_sliding_window is True
        assert candidate.target_hidden_size == raw_cfg["hidden_size"]

    # Build a checkpoint on disk with bare serving codebooks (like z-lab / RadixArk).
    torch.manual_seed(17)
    ref_model = DFlash2DraftModel(from_pretrained_cfg)
    if raw_cfg.get("dtype") == "bfloat16":
        ref_model = ref_model.to(torch.bfloat16)
    with torch.no_grad():
        ref_model.candidate_selector.predecessor_codebook.weight.normal_()
        ref_model.candidate_selector.successor_codebook.weight.normal_()
        ref_model.layers[0].attention_conv.base_kernel.normal_()
    model_dtype = ref_model.fc.weight.dtype
    import transformers
    from packaging.version import Version

    dtype_load_kwargs = (
        {"dtype": model_dtype}
        if Version(transformers.__version__).major >= 5
        else {"torch_dtype": model_dtype}
    )

    omit_embed_on_disk = raw_cfg.get("has_embed_tokens") is False
    bare_state = {
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k
        ): v.detach().clone()
        for k, v in ref_model.state_dict().items()
        if not (omit_embed_on_disk and k == "embed_tokens.weight")
    }
    safetensors_torch.save_file(bare_state, str(source_dir / "model.safetensors"))

    # Load -> export -> reload via HF from_pretrained, asserting config, dtype, weights, and forward parity.
    loaded, load_info = DFlash2DraftModel.from_pretrained(
        source_dir, output_loading_info=True, **dtype_load_kwargs
    )
    assert not load_info["unexpected_keys"]
    assert loaded.fc.weight.dtype == model_dtype
    if omit_embed_on_disk:
        assert set(load_info["missing_keys"]) == {"embed_tokens.weight"}
    else:
        assert not load_info["missing_keys"]

    export_dir = tmp_path / f"{schema_name}_export"
    loaded.save_pretrained(export_dir, safe_serialization=True)
    exported_json = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    for key, value in raw_cfg["dflash_config"].items():
        assert key in exported_json["dflash_config"]
        assert exported_json["dflash_config"][key] == value
        if value is not None:
            assert exported_json[key] == value

    if omit_embed_on_disk:
        # P0-1 regression: explicit state_dict export must still omit unloaded embeddings.
        export_explicit_dir = tmp_path / f"{schema_name}_export_explicit_sd"
        explicit_sd = loaded.state_dict()
        loaded.save_pretrained(
            export_explicit_dir, state_dict=explicit_sd, safe_serialization=True
        )
        assert "embed_tokens.weight" in explicit_sd
        explicit_disk = safetensors_torch.load_file(
            str(export_explicit_dir / "model.safetensors")
        )
        assert "embed_tokens.weight" not in explicit_disk
        reloaded_explicit, explicit_info = DFlash2DraftModel.from_pretrained(
            export_explicit_dir, output_loading_info=True, **dtype_load_kwargs
        )
        assert set(explicit_info["missing_keys"]) == {"embed_tokens.weight"}
        assert reloaded_explicit._has_loaded_embed_tokens is False

    reloaded, reload_info = DFlash2DraftModel.from_pretrained(
        export_dir, output_loading_info=True, **dtype_load_kwargs
    )
    assert not reload_info["unexpected_keys"]
    assert reloaded.fc.weight.dtype == model_dtype
    if omit_embed_on_disk:
        assert set(reload_info["missing_keys"]) == {"embed_tokens.weight"}
    else:
        assert not reload_info["missing_keys"]
    for key, ref_tensor in ref_model.state_dict().items():
        if omit_embed_on_disk and key == "embed_tokens.weight":
            continue
        assert reloaded.state_dict()[key].dtype == ref_tensor.dtype, (
            f"dtype mismatch on {key}"
        )
        assert torch.equal(reloaded.state_dict()[key], ref_tensor), f"mismatch on {key}"

    ref_model.eval()
    reloaded.eval()
    with torch.no_grad():
        aux_hidden = [
            torch.randn(1, 6, raw_cfg["hidden_size"], dtype=model_dtype)
            for _ in raw_cfg["dflash_config"]["target_layer_ids"]
        ]
        ctx_ref = ref_model.extract_context_feature(aux_hidden)
        ctx_rel = reloaded.extract_context_feature(aux_hidden)
        draft_ids = torch.randint(0, raw_cfg["vocab_size"], (1, 8))
        draft_pos = torch.arange(8).unsqueeze(0)
        ctx_pos = torch.arange(6).unsqueeze(0)
        if omit_embed_on_disk:
            # Embedding-free checkpoint must refuse direct input-id forward until
            # external embeddings are provided or loaded.
            with pytest.raises(RuntimeError, match="has_embed_tokens=False"):
                reloaded(draft_ids, ctx_rel, draft_pos, ctx_pos)
            ext_embed = ref_model.embed_tokens(draft_ids)
            out_ref = ref_model(
                None, ctx_ref, draft_pos, ctx_pos, noise_embedding=ext_embed
            )
            out_rel = reloaded(
                None, ctx_rel, draft_pos, ctx_pos, noise_embedding=ext_embed
            )
            assert (out_ref - out_rel).abs().max().item() == 0.0

            # After loading target embeddings, draft_input_ids forward matches bitwise.
            target_emb_dir = tmp_path / f"{schema_name}_target_emb"
            target_emb_dir.mkdir()
            safetensors_torch.save_file(
                {
                    "model.embed_tokens.weight": ref_model.embed_tokens.weight.detach().clone()
                },
                str(target_emb_dir / "model.safetensors"),
            )
            reloaded.load_embedding(str(target_emb_dir))
            out_ref_ids = ref_model(draft_ids, ctx_ref, draft_pos, ctx_pos)
            out_rel_ids = reloaded(draft_ids, ctx_rel, draft_pos, ctx_pos)
            assert (out_ref_ids - out_rel_ids).abs().max().item() == 0.0
        else:
            out_ref = ref_model(draft_ids, ctx_ref, draft_pos, ctx_pos)
            out_rel = reloaded(draft_ids, ctx_rel, draft_pos, ctx_pos)
            assert (out_ref - out_rel).abs().max().item() == 0.0

        lm_head = torch.randn(
            raw_cfg["vocab_size"], raw_cfg["hidden_size"], dtype=model_dtype
        )
        logits = torch.nn.functional.linear(out_ref, lm_head)
        anchor = torch.tensor([1])
        path_ref, cands_ref = ref_model.candidate_selector.select(
            out_ref, logits, anchor
        )
        path_rel, cands_rel = reloaded.candidate_selector.select(
            out_rel, logits, anchor
        )
        assert torch.equal(path_ref, path_rel)
        assert torch.equal(cands_ref, cands_rel)


def test_dflash2_nested_config_respects_top_level_and_reserved_overrides(
    tmp_path,
) -> None:
    """Explicit top-level values (including False/0), reserved keys, and disk round-trip."""
    pytest.importorskip("transformers")
    from verl_speco.models.dflash2 import DFlash2Config

    raw = _published_radixark_qwen4_dflash2_schema_dict()
    raw["block_size"] = 4
    raw["attention_sink_bias"] = False
    raw["output_multiplier"] = 1.5
    raw["auto_map"] = {"AutoModel": "top.TopModel"}
    raw["transformers_version"] = "4.52.0"
    raw["dflash_config"]["block_size"] = 16
    raw["dflash_config"]["attention_sink_bias"] = True
    raw["dflash_config"]["output_multiplier"] = None
    raw["dflash_config"]["num_anchors"] = 128
    raw["dflash_config"]["loss_decay_gamma"] = 5.0
    raw["dflash_config"]["aux_hidden_state"] = "block_input"
    raw["dflash_config"]["model_type"] = "should_not_override"
    raw["dflash_config"]["architectures"] = ["InvalidArch"]
    raw["dflash_config"]["dflash_config"] = {"nested": "ignored"}
    raw["dflash_config"]["auto_map"] = {"AutoModel": "nested.HistoricalModel"}
    raw["dflash_config"]["transformers_version"] = "4.48.3"

    for candidate in (DFlash2Config.from_dflash2_dict(raw), DFlash2Config(**raw)):
        assert candidate.block_size == 4
        assert candidate.attention_sink_bias is False
        assert candidate.output_multiplier == pytest.approx(1.5)
        assert candidate.num_anchors == 128
        assert candidate.loss_decay_gamma == pytest.approx(5.0)
        assert candidate.aux_hidden_state == "block_input"
        assert candidate.model_type == "dflash2"
        assert candidate.architectures == ["DFlash2DraftModel"]
        assert candidate.auto_map == {"AutoModel": "top.TopModel"}
        # Nested reserved metadata must never be promoted or overwritten on serialization.
        serialized = candidate.to_dict()
        assert serialized["dflash_config"]["block_size"] == 4
        assert serialized["dflash_config"]["attention_sink_bias"] is False
        assert serialized["dflash_config"]["output_multiplier"] == pytest.approx(1.5)
        assert serialized["dflash_config"]["num_anchors"] == 128
        assert serialized["dflash_config"]["aux_hidden_state"] == "block_input"
        assert serialized["dflash_config"]["auto_map"] == {
            "AutoModel": "nested.HistoricalModel"
        }
        assert serialized["dflash_config"]["transformers_version"] == "4.48.3"
        assert serialized["auto_map"] == {"AutoModel": "top.TopModel"}

    # When top-level auto_map is absent, nested auto_map must still NOT be promoted.
    raw_no_top_auto = json.loads(json.dumps(raw))
    raw_no_top_auto.pop("auto_map")
    cfg_no_top = DFlash2Config.from_dflash2_dict(raw_no_top_auto)
    assert getattr(cfg_no_top, "auto_map", None) is None
    assert cfg_no_top.dflash_config["auto_map"] == {
        "AutoModel": "nested.HistoricalModel"
    }
    assert cfg_no_top.dflash_config["transformers_version"] == "4.48.3"

    # Disk round-trip preserves nested historical transformers_version and auto_map.
    rt_dir = tmp_path / "reserved_roundtrip"
    cfg_no_top.save_pretrained(rt_dir)
    saved_json = json.loads((rt_dir / "config.json").read_text(encoding="utf-8"))
    assert "auto_map" not in saved_json
    assert saved_json["dflash_config"]["auto_map"] == {
        "AutoModel": "nested.HistoricalModel"
    }
    assert saved_json["dflash_config"]["transformers_version"] == "4.48.3"
    reloaded_cfg = DFlash2Config.from_dflash2_pretrained(str(rt_dir))
    assert getattr(reloaded_cfg, "auto_map", None) is None
    assert reloaded_cfg.dflash_config["auto_map"] == {
        "AutoModel": "nested.HistoricalModel"
    }
    assert reloaded_cfg.dflash_config["transformers_version"] == "4.48.3"

    # External kwarg overrides in from_dict also win over nested values.
    overridden = DFlash2Config.from_dict(raw, selector_top_k=4)
    assert overridden.selector_top_k == 4
    assert overridden.to_dict()["dflash_config"]["selector_top_k"] == 4

    # Malformed non-mapping dflash_config fails closed with TypeError.
    with pytest.raises(TypeError, match="dflash_config must be a mapping"):
        DFlash2Config.from_dflash2_dict({**raw, "dflash_config": "invalid"})


def test_shared_dflash_and_dflash2_pretrained_roundtrip_and_tie_weights(
    tmp_path,
) -> None:
    """Verify both DFlashDraftModel and DFlash2DraftModel load, tie_weights, and save/reload."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
    from verl_speco.models.dflash.modeling_dflash import (
        _transformers_uses_dict_tied_weights,
    )
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    torch.manual_seed(23)
    expected_tied_type = dict if _transformers_uses_dict_tied_weights() else list
    assert isinstance(DFlashDraftModel._tied_weights_keys, expected_tied_type)
    assert isinstance(DFlashDraftModel.all_tied_weights_keys, expected_tied_type)

    # 1. Plain DFlashDraftModel round-trip + tie_weights (both tie_word_embeddings settings).
    for tie_flag in (False, True):
        dflash_cfg = DFlashConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            num_target_layers=8,
            target_layer_ids=[1, 5],
            mask_token_id=63,
            tie_word_embeddings=tie_flag,
        )
        dflash = DFlashDraftModel(dflash_cfg)
        assert isinstance(dflash._tied_weights_keys, expected_tied_type)
        assert isinstance(dflash.all_tied_weights_keys, expected_tied_type)
        dflash.tie_weights()
        if _transformers_uses_dict_tied_weights():
            dflash.tie_weights(recompute_mapping=False)

        dflash_dir = tmp_path / f"dflash_tie_{tie_flag}"
        dflash.save_pretrained(dflash_dir, safe_serialization=True)
        reloaded, info = DFlashDraftModel.from_pretrained(
            dflash_dir, output_loading_info=True
        )
        assert not info["missing_keys"]
        assert not info["unexpected_keys"]
        for key, tensor in dflash.state_dict().items():
            assert torch.equal(reloaded.state_dict()[key], tensor)
        # Non-persistent RoPE buffers must be materialized cleanly after meta-device load.
        assert torch.equal(
            reloaded.layers[0].self_attn.rotary_emb.inv_freq,
            dflash.layers[0].self_attn.rotary_emb.inv_freq,
        )
        dflash.eval()
        reloaded.eval()
        with torch.no_grad():
            aux = [torch.randn(1, 4, 32) for _ in range(2)]
            d_ids = torch.randint(0, 64, (1, 4))
            d_pos = torch.arange(4).unsqueeze(0)
            c_pos = torch.arange(4).unsqueeze(0)
            y_orig = dflash(d_ids, dflash.extract_context_feature(aux), d_pos, c_pos)
            y_rel = reloaded(d_ids, reloaded.extract_context_feature(aux), d_pos, c_pos)
            assert (y_orig - y_rel).abs().max().item() == 0.0

    # 2. DFlash2DraftModel round-trip across supported layouts:
    #    unprefixed bare, unprefixed .weight, model.-prefixed bare, model.-prefixed .weight,
    #    sharded safetensors, and explicit custom key_mapping.
    safetensors_torch = pytest.importorskip("safetensors.torch")
    dflash2_cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    ref = DFlash2DraftModel(dflash2_cfg)
    with torch.no_grad():
        ref.candidate_selector.predecessor_codebook.weight.fill_(0.625)
        ref.candidate_selector.successor_codebook.weight.fill_(-0.375)
    ref.tie_weights()
    if _transformers_uses_dict_tied_weights():
        ref.tie_weights(recompute_mapping=False)

    base_state = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    bare_state = {
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k
        ): v
        for k, v in base_state.items()
    }
    layouts = {
        "unprefixed_bare": (bare_state, None),
        "unprefixed_weight": (base_state, None),
        "model_prefixed_bare": ({f"model.{k}": v for k, v in bare_state.items()}, None),
        "model_prefixed_weight": (
            {f"model.{k}": v for k, v in base_state.items()},
            None,
        ),
        "custom_key_mapping": (
            {f"custom.{k}": v for k, v in bare_state.items()},
            {r"^custom\.": ""},
        ),
        "custom_model_prefixed_bare": (
            {f"custom.model.{k}": v for k, v in bare_state.items()},
            {r"^custom\.": ""},
        ),
        "custom_model_prefixed_weight": (
            {f"custom.model.{k}": v for k, v in base_state.items()},
            {r"^custom\.": ""},
        ),
    }
    for name, (state, custom_map) in layouts.items():
        ckpt_dir = tmp_path / f"dflash2_{name}"
        ckpt_dir.mkdir()
        dflash2_cfg.save_pretrained(ckpt_dir)
        safetensors_torch.save_file(state, str(ckpt_dir / "model.safetensors"))
        loaded, info = DFlash2DraftModel.from_pretrained(
            ckpt_dir, key_mapping=custom_map, output_loading_info=True
        )
        assert not info["missing_keys"], name
        assert not info["unexpected_keys"], name
        for key, tensor in base_state.items():
            assert torch.equal(loaded.state_dict()[key], tensor), f"{name}:{key}"
        # P1-1 regression: re-exporting a prefixed/remapped checkpoint must emit
        # clean canonical bare-codebook keys (no mixed model. prefix on 5.19+)
        # and reload cleanly.
        reexport_dir = tmp_path / f"dflash2_{name}_reexport"
        loaded.save_pretrained(reexport_dir, safe_serialization=True)
        reexported_weights = safetensors_torch.load_file(
            str(reexport_dir / "model.safetensors")
        )
        assert not any(
            k.startswith(("model.", "custom.")) for k in reexported_weights
        ), name
        assert "candidate_selector.predecessor_codebook" in reexported_weights, name
        assert "candidate_selector.successor_codebook" in reexported_weights, name
        reloaded_after_export, reexport_info = DFlash2DraftModel.from_pretrained(
            reexport_dir, output_loading_info=True
        )
        assert not reexport_info["missing_keys"], name
        assert not reexport_info["unexpected_keys"], name
        for key, tensor in base_state.items():
            assert torch.equal(reloaded_after_export.state_dict()[key], tensor), (
                f"{name}_reexport:{key}"
            )

    # Sharded safetensors layout with bare codebooks.
    sharded_dir = tmp_path / "dflash2_sharded"
    sharded_dir.mkdir()
    dflash2_cfg.save_pretrained(sharded_dir)
    all_items = list(bare_state.items())
    mid = len(all_items) // 2
    shard1 = dict(all_items[:mid])
    shard2 = dict(all_items[mid:])
    safetensors_torch.save_file(
        shard1, str(sharded_dir / "model-00001-of-00002.safetensors")
    )
    safetensors_torch.save_file(
        shard2, str(sharded_dir / "model-00002-of-00002.safetensors")
    )
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    sharded_loaded, sharded_info = DFlash2DraftModel.from_pretrained(
        sharded_dir, output_loading_info=True
    )
    assert not sharded_info["missing_keys"]
    assert not sharded_info["unexpected_keys"]
    for key, tensor in base_state.items():
        assert torch.equal(sharded_loaded.state_dict()[key], tensor)

    # Plain DFlash backbone-only checkpoints (unprefixed and model.-prefixed)
    # warm-loaded into DFlash2DraftModel stay allowed and export/reload cleanly.
    backbone_only = {
        k: v
        for k, v in base_state.items()
        if "candidate_selector" not in k
        and "attention_conv" not in k
        and "mlp_conv" not in k
    }
    for prefix_tag, warm_state in (
        ("unprefixed", backbone_only),
        ("model_prefixed", {f"model.{k}": v for k, v in backbone_only.items()}),
    ):
        backbone_only_dir = tmp_path / f"dflash2_backbone_only_{prefix_tag}"
        backbone_only_dir.mkdir()
        dflash2_cfg.save_pretrained(backbone_only_dir)
        safetensors_torch.save_file(
            warm_state, str(backbone_only_dir / "model.safetensors")
        )
        backbone_loaded, backbone_info = DFlash2DraftModel.from_pretrained(
            backbone_only_dir, output_loading_info=True
        )
        assert not backbone_info["unexpected_keys"], prefix_tag
        assert DFlash2DraftModel._CANONICAL_SELECTOR_KEYS.issubset(
            set(backbone_info["missing_keys"])
        )
        # Cold-started dynamic convolutions must initialize as identity passthrough
        # (tap 0 == 1, tap >= 1 == 0, kernel_projection == 0), never random normal weights.
        for conv in (
            backbone_loaded.layers[0].attention_conv,
            backbone_loaded.layers[0].mlp_conv,
        ):
            assert torch.all(conv.base_kernel[:, 0, :] == 1.0)
            assert torch.all(conv.base_kernel[:, 1:, :] == 0.0)
            assert conv.kernel_projection.weight.abs().max().item() == 0.0
        # P1-1 regression: saving a model.-prefixed warm-start emits clean canonical keys.
        warm_reexport = tmp_path / f"dflash2_backbone_reexport_{prefix_tag}"
        backbone_loaded.save_pretrained(warm_reexport, safe_serialization=True)
        warm_saved = safetensors_torch.load_file(
            str(warm_reexport / "model.safetensors")
        )
        assert not any(k.startswith("model.") for k in warm_saved), prefix_tag
        warm_reloaded, warm_reload_info = DFlash2DraftModel.from_pretrained(
            warm_reexport, output_loading_info=True
        )
        assert not warm_reload_info["missing_keys"], prefix_tag
        assert not warm_reload_info["unexpected_keys"], prefix_tag
        for key, tensor in backbone_loaded.state_dict().items():
            assert torch.equal(warm_reloaded.state_dict()[key], tensor), (
                f"{prefix_tag}:{key}"
            )


def test_dflash_and_dflash2_transformers_4x_tied_weights_and_key_mapping_gate(
    tmp_path, monkeypatch
) -> None:
    """Simulated transformers 4.x uses list _tied_weights_keys; <4.51 without key_mapping fails closed."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
    from verl_speco.models.dflash import modeling_dflash as dflash_modeling
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
    from verl_speco.models.dflash2 import modeling_dflash2 as dflash2_modeling

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    ref = DFlash2DraftModel(cfg)
    bare_dir = tmp_path / "tf4_bare"
    ref.save_pretrained(bare_dir, safe_serialization=True)

    # Simulate transformers 4.x tied-weights list contract on DFlashDraftModel & DFlash2DraftModel.
    with monkeypatch.context() as mp:
        mp.setattr(
            dflash_modeling, "_transformers_uses_dict_tied_weights", lambda: False
        )
        dflash_v4 = DFlashDraftModel(
            DFlashConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                vocab_size=64,
                num_target_layers=8,
                target_layer_ids=[1, 5],
                mask_token_id=63,
            )
        )
        dflash2_v4 = DFlash2DraftModel(cfg)
        assert isinstance(dflash_v4._tied_weights_keys, list)
        assert isinstance(dflash_v4.all_tied_weights_keys, list)
        assert isinstance(dflash2_v4._tied_weights_keys, list)
        assert isinstance(dflash2_v4.all_tied_weights_keys, list)
        assert ([] + dflash_v4._tied_weights_keys) == []
        assert ([] + dflash2_v4._tied_weights_keys) == []

    # Builds older than transformers 4.51 without native key_mapping fail closed.
    monkeypatch.setattr(
        dflash2_modeling, "_from_pretrained_supports_key_mapping", lambda: False
    )
    with pytest.raises(
        RuntimeError,
        match=r"requires transformers >= 4\.51.*native key_mapping support",
    ):
        DFlash2DraftModel.from_pretrained(bare_dir)


@pytest.mark.parametrize(
    ("case_name", "mutate_state", "error_match", "in_memory_only"),
    [
        (
            "unsupported_prefix",
            lambda st: {f"draft_model.{k}": v for k, v in st.items()},
            "unexpected/unrecognized keys",
            False,
        ),
        (
            "double_model_prefix",
            lambda st: {f"model.model.{k}": v for k, v in st.items()},
            "unexpected/unrecognized keys",
            False,
        ),
        (
            "missing_successor_codebook",
            lambda st: {
                k: v
                for k, v in st.items()
                if k != "candidate_selector.successor_codebook"
            },
            "Incomplete DFlash2 modules",
            False,
        ),
        (
            "renamed_codebook_key",
            lambda st: {
                (
                    "candidate_selector.prev_codebook"
                    if k == "candidate_selector.predecessor_codebook"
                    else k
                ): v
                for k, v in st.items()
            },
            "unexpected/unrecognized keys",
            False,
        ),
        (
            "mixed_backbone_and_selector_prefix",
            lambda st: {
                (f"model.{k}" if k.startswith("candidate_selector.") else k): v
                for k, v in st.items()
            },
            "Mixed DFlash2 checkpoint key prefixes",
            True,
        ),
        (
            "mixed_codebook_prefixes",
            lambda st: {
                (
                    f"model.{k}"
                    if k == "candidate_selector.predecessor_codebook"
                    else k
                ): v
                for k, v in st.items()
            },
            "Mixed DFlash2 checkpoint key prefixes",
            True,
        ),
        (
            "conflicting_bare_and_weight_codebook",
            lambda st: {
                **st,
                "candidate_selector.predecessor_codebook.weight": st[
                    "candidate_selector.predecessor_codebook"
                ].clone(),
            },
            "Conflicting DFlash2 checkpoint keys",
            True,
        ),
        (
            "conflicting_model_and_unprefixed_fc",
            lambda st: {**st, "model.fc.weight": st["fc.weight"].clone()},
            "Conflicting DFlash2 checkpoint keys",
            True,
        ),
    ],
)
def test_dflash2_from_pretrained_rejects_unsupported_key_layouts(
    tmp_path, case_name, mutate_state, error_match, in_memory_only
) -> None:
    """Unsupported, mixed, conflicting, or partial codebook layouts raise clear ValueError."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    model = DFlash2DraftModel(cfg)
    bare_state = {
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k
        ): v.detach().clone()
        for k, v in model.state_dict().items()
    }
    bad_state = mutate_state(bare_state)

    if in_memory_only:
        with pytest.raises(ValueError, match=error_match):
            DFlash2DraftModel.from_pretrained(None, config=cfg, state_dict=bad_state)
        return

    ckpt_dir = tmp_path / case_name
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)
    safetensors_torch.save_file(bad_state, str(ckpt_dir / "model.safetensors"))

    with pytest.raises(ValueError, match=error_match):
        DFlash2DraftModel.from_pretrained(ckpt_dir)


def test_dflash2_custom_key_mapping_collision_and_non_main_process_save(
    tmp_path, monkeypatch
) -> None:
    """R3 P1-3 & P1-6: custom.model collision fails closed; is_main_process=False still filters state_dict."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
        has_embed_tokens=False,
    )
    model = DFlash2DraftModel(cfg)
    bare_state = {
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k
        ): v.detach().clone()
        for k, v in model.state_dict().items()
    }
    # P1-3: fc.weight + custom.model.fc.weight under key_mapping={r"^custom\.": ""} collides.
    colliding = {
        **bare_state,
        "custom.model.fc.weight": bare_state["fc.weight"].clone(),
    }
    with pytest.raises(ValueError, match="Conflicting DFlash2 checkpoint keys"):
        DFlash2DraftModel.from_pretrained(
            None,
            config=cfg,
            state_dict=colliding,
            key_mapping={r"^custom\.": ""},
        )

    # P1-6: is_main_process=False with state_dict=None still strips unloaded embeddings and codebook .weight.
    model._has_loaded_embed_tokens = False
    captured: dict[str, object] = {}
    orig_save = transformers.PreTrainedModel.save_pretrained

    def _capture_save(self, save_directory, *args, **kwargs):
        captured["is_main_process"] = kwargs.get("is_main_process")
        state_arg = kwargs.get("state_dict")
        # Snapshot keys before orig_save (5.10 mutates/pops state_dict in place).
        captured["state_dict_keys"] = (
            set(state_arg.keys()) if isinstance(state_arg, dict) else None
        )
        return orig_save(self, save_directory, *args, **kwargs)

    monkeypatch.setattr(transformers.PreTrainedModel, "save_pretrained", _capture_save)
    out_dir = tmp_path / "non_main_save"
    model.save_pretrained(out_dir, is_main_process=False, safe_serialization=True)
    assert captured["is_main_process"] is False
    saved_keys = captured["state_dict_keys"]
    assert isinstance(saved_keys, set)
    assert "embed_tokens.weight" not in saved_keys
    assert "candidate_selector.predecessor_codebook" in saved_keys
    assert "candidate_selector.successor_codebook" in saved_keys
    assert "candidate_selector.predecessor_codebook.weight" not in saved_keys
    assert "candidate_selector.successor_codebook.weight" not in saved_keys
    safetensors_file = out_dir / "model.safetensors"
    if safetensors_file.is_file():
        safetensors_torch = pytest.importorskip("safetensors.torch")
        disk_keys = set(safetensors_torch.load_file(str(safetensors_file)).keys())
        assert "embed_tokens.weight" not in disk_keys
        assert "candidate_selector.predecessor_codebook" in disk_keys
        assert "candidate_selector.successor_codebook" in disk_keys
        assert "candidate_selector.predecessor_codebook.weight" not in disk_keys
        assert "candidate_selector.successor_codebook.weight" not in disk_keys


def test_dflash2_build_model_three_state_verifier_norm_and_snapshot_precedence(
    tmp_path, monkeypatch
) -> None:
    """DFlash2 build_model must honor three-state target_uses_final_norm and snapshot precedence."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash2 import DFlash2DraftModel

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hf_cache"))
    monkeypatch.setattr("verl.utils.device.get_device_name", lambda: "cpu")
    monkeypatch.setattr(DFlash2DraftModel, "load_embedding", lambda self, path: None)
    monkeypatch.setattr(
        DFlash2TrainerBackend,
        "_build_target_lm_head",
        lambda self, path, cfg=None: torch.nn.Linear(32, 64, bias=False),
    )

    def _geometry_cfg(model_type: str | None) -> SimpleNamespace:
        ns = SimpleNamespace(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=8,
            vocab_size=64,
            rms_norm_eps=1e-6,
            max_position_embeddings=64,
            rope_theta=10000.0,
        )
        if model_type is not None:
            ns.model_type = model_type
        return ns

    def _build(target_path: str, hf_config: SimpleNamespace):
        training_cfg = {
            "mode": "offline",
            "use_logits": False,
            "feature_store": {"type": "ray_reference"},
            "transfer_queue": {
                "expected_feature": {
                    "payload_kind": "vllm_reference",
                    "hidden_states_layout": "dflash_aux",
                }
            },
            "dflash2_block_size": 4,
            "dflash2_num_anchors": 8,
            "dflash2_num_hidden_layers": 1,
            "dflash2_num_target_layers": 2,
            "dflash2_target_layer_ids": [1, 5],
            "dflash2_mask_token_id": 63,
            "dflash2_conv_kernel_size": 2,
            "dflash2_conv_group_size": 16,
            "dflash2_selector_rank": 8,
            "dflash2_selector_top_k": 4,
            "dflash2_selector_loss_weight": 0.0,
        }
        model_ns = SimpleNamespace(
            path=target_path,
            trust_remote_code=False,
            hf_config=hf_config,
            get=lambda k, default=None: {
                "path": target_path,
                "trust_remote_code": False,
            }.get(k, default),
        )
        cfg = SimpleNamespace(
            model=model_ns,
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(model_path="", training=training_cfg)
            ),
        )
        backend = DFlash2TrainerBackend(cfg, model_ns)
        return backend.build_model()

    # 1. Local snapshot missing model_type (unresolved -> None): must NOT bind Identity.
    unknown_dir = tmp_path / "unknown_local"
    unknown_dir.mkdir()
    (unknown_dir / "config.json").write_text(
        json.dumps({"hidden_size": 32, "num_hidden_layers": 8, "vocab_size": 64}),
        encoding="utf-8",
    )
    model_unknown, _ = _build(str(unknown_dir), _geometry_cfg(None))
    assert model_unknown.verifier_norm is None

    # 2. Local qwen3 snapshot wins over stale in-memory qwen4_moe hf_config.
    qwen3_dir = tmp_path / "qwen3_local"
    qwen3_dir.mkdir()
    (qwen3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 32,
                "num_hidden_layers": 8,
                "vocab_size": 64,
            }
        ),
        encoding="utf-8",
    )
    model_qwen3, _ = _build(str(qwen3_dir), _geometry_cfg("qwen4_moe"))
    assert model_qwen3.verifier_norm is None

    # 3. Corrupt local snapshot config.json must fail closed with ValueError.
    corrupt_dir = tmp_path / "corrupt_local"
    corrupt_dir.mkdir()
    (corrupt_dir / "config.json").write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable or not a valid JSON object"):
        _build(str(corrupt_dir), _geometry_cfg("qwen4_moe"))

    # 4. Uncached Hub ID uses in-memory hf_config: qwen4_moe -> Identity; unresolved -> None.
    model_hub_qwen4, _ = _build("org/uncached-qwen4-target", _geometry_cfg("qwen4_moe"))
    assert type(model_hub_qwen4.verifier_norm) is torch.nn.Identity

    model_hub_unknown, _ = _build("org/uncached-unknown-target", _geometry_cfg(None))
    assert model_hub_unknown.verifier_norm is None


@pytest.mark.parametrize(
    ("case_name", "mutate_state", "error_match"),
    [
        (
            "renamed_attention_conv_proj",
            lambda st: {
                (
                    "layers.0.attention_conv.renamed_proj.weight"
                    if k == "layers.0.attention_conv.kernel_projection.weight"
                    else k
                ): v
                for k, v in st.items()
            },
            "unexpected|Incomplete DFlash2",
        ),
        (
            "selector_without_convs",
            lambda st: {
                k: v
                for k, v in st.items()
                if "attention_conv." not in k and "mlp_conv." not in k
            },
            "Incomplete DFlash2 modules",
        ),
        (
            "convs_without_selector",
            lambda st: {k: v for k, v in st.items() if "candidate_selector." not in k},
            "Incomplete DFlash2 modules",
        ),
        (
            "missing_fc_weight",
            lambda st: {k: v for k, v in st.items() if k != "fc.weight"},
            "Incomplete DFlash2 backbone",
        ),
        (
            "renamed_backbone_q_proj",
            lambda st: {
                (
                    "layers.0.self_attn.q_proj_renamed.weight"
                    if k == "layers.0.self_attn.q_proj.weight"
                    else k
                ): v
                for k, v in st.items()
            },
            "unexpected|Incomplete DFlash2 backbone",
        ),
        (
            "missing_embed_without_contract",
            lambda st: {k: v for k, v in st.items() if k != "embed_tokens.weight"},
            "missing 'embed_tokens.weight'",
        ),
    ],
)
def test_dflash2_from_pretrained_rejects_incomplete_or_mutated_checkpoints(
    tmp_path, case_name, mutate_state, error_match
) -> None:
    """Direct from_pretrained must fail closed on partial convs/selector, missing backbone, or uncontracted missing embeddings."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    model = DFlash2DraftModel(cfg)
    bare_state = {
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k
        ): v.detach().clone()
        for k, v in model.state_dict().items()
    }
    ckpt_dir = tmp_path / case_name
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)
    safetensors_torch.save_file(
        mutate_state(bare_state), str(ckpt_dir / "model.safetensors")
    )

    with pytest.raises(ValueError, match=error_match):
        DFlash2DraftModel.from_pretrained(ckpt_dir)


def test_dflash2_trainer_rejects_collisions_and_shape_mismatches() -> None:
    """Trainer normalization and load must reject key collisions and shape-mismatched DFlash2/backbone weights."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    model = DFlash2DraftModel(cfg)
    backend = DFlash2TrainerBackend(SimpleNamespace(), SimpleNamespace())
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 1. Both bare and .weight codebook present -> collision ValueError.
    both_codebooks = dict(base_state)
    both_codebooks["candidate_selector.predecessor_codebook"] = torch.zeros_like(
        base_state["candidate_selector.predecessor_codebook.weight"]
    )
    with pytest.raises(ValueError, match="Conflicting draft checkpoint keys"):
        backend._normalize_draft_state_dict(both_codebooks)

    # 2. Both fc.weight and module.fc.weight (or model.fc.weight) -> collision ValueError.
    dup_module = dict(base_state)
    dup_module["module.fc.weight"] = torch.zeros_like(base_state["fc.weight"])
    with pytest.raises(ValueError, match="Conflicting draft checkpoint keys"):
        backend._normalize_draft_state_dict(dup_module)

    dup_model = dict(base_state)
    dup_model["model.fc.weight"] = torch.zeros_like(base_state["fc.weight"])
    with pytest.raises(ValueError, match="Mixed 'model.'-prefixed"):
        backend._normalize_draft_state_dict(dup_model)

    # 3. Shape-mismatched selector codebook must fail closed instead of being dropped.
    bad_codebook_shape = dict(base_state)
    bad_codebook_shape["candidate_selector.predecessor_codebook.weight"] = torch.zeros(
        10, 8
    )
    with pytest.raises(ValueError, match="shape-mismatched DFlash2 module weights"):
        backend._load_draft_checkpoint(
            model, "<bad-selector-shape>", normalized_state=bad_codebook_shape
        )

    # 4. Shape-mismatched conv or backbone norm must fail closed.
    bad_conv_shape = dict(base_state)
    bad_conv_shape["layers.0.attention_conv.base_kernel"] = torch.zeros(1, 2, 32)
    with pytest.raises(ValueError, match="shape-mismatched DFlash2 module weights"):
        backend._load_draft_checkpoint(
            model, "<bad-conv-shape>", normalized_state=bad_conv_shape
        )

    bad_norm_shape = dict(base_state)
    bad_norm_shape["hidden_norm.weight"] = torch.zeros(16)
    with pytest.raises(ValueError, match="shape-mismatched backbone weights"):
        backend._load_draft_checkpoint(
            model, "<bad-norm-shape>", normalized_state=bad_norm_shape
        )

    # 5. P0-2 regressions: renaming ALL selector+conv namespaces or adding extra.weight must fail closed.
    all_renamed = {}
    for k, v in base_state.items():
        if k.startswith("candidate_selector."):
            all_renamed[k.replace("candidate_selector.", "alt_selector.")] = v
        elif ".attention_conv." in k:
            all_renamed[k.replace(".attention_conv.", ".alt_attn_conv.")] = v
        elif ".mlp_conv." in k:
            all_renamed[k.replace(".mlp_conv.", ".alt_mlp_conv.")] = v
        else:
            all_renamed[k] = v
    with pytest.raises(ValueError, match="unrecognized or renamed keys"):
        backend._load_draft_checkpoint(
            model, "<all-renamed-dflash2>", normalized_state=all_renamed
        )

    with_extra = {**base_state, "extra.weight": torch.zeros(4)}
    with pytest.raises(ValueError, match="unrecognized or renamed keys"):
        backend._load_draft_checkpoint(
            model, "<extra-weight>", normalized_state=with_extra
        )

    # 6. P0-2 embedding contract: malformed embed_tokens shape or uncontracted missing embed must fail closed.
    bad_embed_shape = {**base_state, "embed_tokens.weight": torch.zeros(1, 32)}
    with pytest.raises(ValueError, match="shape-mismatched embed_tokens.weight"):
        backend._load_draft_checkpoint(
            model, "<bad-embed-shape>", normalized_state=bad_embed_shape
        )

    no_embed = {k: v for k, v in base_state.items() if k != "embed_tokens.weight"}
    with pytest.raises(ValueError, match="missing 'embed_tokens.weight'"):
        backend._load_draft_checkpoint(
            model, "<missing-embed-default>", normalized_state=no_embed
        )

    embed_free_cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
        has_embed_tokens=False,
    )
    embed_free_model = DFlash2DraftModel(embed_free_cfg)
    backend._load_draft_checkpoint(
        embed_free_model, "<embed-free-allowed>", normalized_state=no_embed
    )
    assert embed_free_model._has_loaded_embed_tokens is False

    # 7. P0-2 geometry contract: explicit num_context_layers=2 must fail closed when fc.weight implies 3.
    declared_ctx_cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        num_context_layers=2,
        target_layer_ids=None,
        mask_token_id=63,
        block_size=4,
    )
    target_hf = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=32, num_hidden_layers=8)
    )
    with pytest.raises(ValueError, match="config declares num_context_layers=2"):
        backend._normalize_dflash_config(
            declared_ctx_cfg,
            target_hf_config=target_hf,
            normalized_state={"fc.weight": torch.zeros(32, 96)},
            spec_model_path="<fc-width-conflict>",
        )


def test_dflash2_variant_selection_and_sharded_index_integrity(
    tmp_path,
) -> None:
    """HF native variant selection and trainer sharded-index integrity (including duplicate JSON keys)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    ref_default = DFlash2DraftModel(cfg)
    ref_best = DFlash2DraftModel(cfg)
    with torch.no_grad():
        ref_default.candidate_selector.predecessor_codebook.weight.fill_(1.0)
        ref_best.candidate_selector.predecessor_codebook.weight.fill_(2.5)

    def _bare(m):
        return {
            (
                k[: -len(".weight")]
                if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
                else k
            ): v.detach().clone()
            for k, v in m.state_dict().items()
        }

    default_state = _bare(ref_default)
    best_state = _bare(ref_best)

    # 1. Default artifact only + variant="best" fails closed via HF native loader.
    default_only_dir = tmp_path / "default_only"
    default_only_dir.mkdir()
    cfg.save_pretrained(default_only_dir)
    safetensors_torch.save_file(
        default_state, str(default_only_dir / "model.safetensors")
    )
    with pytest.raises(OSError):
        DFlash2DraftModel.from_pretrained(default_only_dir, variant="best")

    # 2. Default sharded index + single best variant file -> variant="best" loads best file.
    mixed_var_dir = tmp_path / "mixed_variant"
    mixed_var_dir.mkdir()
    cfg.save_pretrained(mixed_var_dir)
    items = list(default_state.items())
    mid = len(items) // 2
    safetensors_torch.save_file(
        dict(items[:mid]), str(mixed_var_dir / "model-00001-of-00002.safetensors")
    )
    safetensors_torch.save_file(
        dict(items[mid:]), str(mixed_var_dir / "model-00002-of-00002.safetensors")
    )
    wm = {k: "model-00001-of-00002.safetensors" for k, _ in items[:mid]}
    wm.update({k: "model-00002-of-00002.safetensors" for k, _ in items[mid:]})
    (mixed_var_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8"
    )
    safetensors_torch.save_file(
        best_state, str(mixed_var_dir / "model.best.safetensors")
    )
    loaded_best = DFlash2DraftModel.from_pretrained(mixed_var_dir, variant="best")
    assert torch.all(loaded_best.candidate_selector.predecessor_codebook.weight == 2.5)

    # 3. Sharded variant index uses HF _add_variant naming: model.safetensors.index.best.json.
    sharded_best_dir = tmp_path / "sharded_best"
    sharded_best_dir.mkdir()
    cfg.save_pretrained(sharded_best_dir)
    best_items = list(best_state.items())
    safetensors_torch.save_file(
        dict(best_items[:mid]),
        str(sharded_best_dir / "model-00001-of-00002.best.safetensors"),
    )
    safetensors_torch.save_file(
        dict(best_items[mid:]),
        str(sharded_best_dir / "model-00002-of-00002.best.safetensors"),
    )
    best_wm = {k: "model-00001-of-00002.best.safetensors" for k, _ in best_items[:mid]}
    best_wm.update(
        {k: "model-00002-of-00002.best.safetensors" for k, _ in best_items[mid:]}
    )
    (sharded_best_dir / "model.safetensors.index.best.json").write_text(
        json.dumps({"metadata": {}, "weight_map": best_wm}), encoding="utf-8"
    )
    loaded_sharded_best = DFlash2DraftModel.from_pretrained(
        sharded_best_dir, variant="best"
    )
    assert torch.all(
        loaded_sharded_best.candidate_selector.predecessor_codebook.weight == 2.5
    )

    # 3b. R3 P1-4 regression: index lists fc.weight in shard 1, but shard 1 physically lacks fc.weight;
    #     must fail closed on both 4.51 (no lingering meta tensors) and 5.x.
    missing_tensor_dir = tmp_path / "sharded_missing_tensor"
    missing_tensor_dir.mkdir()
    cfg.save_pretrained(missing_tensor_dir)
    shard1_missing = {k: v for k, v in dict(items[:mid]).items() if k != "fc.weight"}
    shard2_missing = {k: v for k, v in dict(items[mid:]).items() if k != "fc.weight"}
    safetensors_torch.save_file(
        shard1_missing, str(missing_tensor_dir / "model-00001-of-00002.safetensors")
    )
    safetensors_torch.save_file(
        shard2_missing, str(missing_tensor_dir / "model-00002-of-00002.safetensors")
    )
    wm_missing = dict(wm)
    wm_missing["fc.weight"] = "model-00001-of-00002.safetensors"
    (missing_tensor_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wm_missing}), encoding="utf-8"
    )
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        DFlash2DraftModel.from_pretrained(missing_tensor_dir)


def test_dflash2_trainer_sharded_index_integrity(tmp_path) -> None:
    """Trainer _load_draft_state_dict enforces duplicate-shard, index mismatch, empty, and duplicate JSON key guards."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("verl")
    pytest.importorskip("omegaconf")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    items = [
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k,
            v.detach().clone(),
        )
        for k, v in DFlash2DraftModel(cfg).state_dict().items()
    ]
    mid = len(items) // 2
    wm = {k: "model-00001-of-00002.safetensors" for k, _ in items[:mid]}
    wm.update({k: "model-00002-of-00002.safetensors" for k, _ in items[mid:]})
    trainer_be = DFlash2TrainerBackend(SimpleNamespace(), SimpleNamespace())

    dup_shard_dir = tmp_path / "dup_shards"
    dup_shard_dir.mkdir()
    shard1 = dict(items[:mid])
    shard2 = dict(items[mid:])
    dup_key = next(iter(shard1))
    shard2[dup_key] = shard1[dup_key] + 1.0
    safetensors_torch.save_file(
        shard1, str(dup_shard_dir / "model-00001-of-00002.safetensors")
    )
    safetensors_torch.save_file(
        shard2, str(dup_shard_dir / "model-00002-of-00002.safetensors")
    )
    (dup_shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate tensor key"):
        trainer_be._load_draft_state_dict(str(dup_shard_dir))

    wrong_shard_dir = tmp_path / "wrong_shard"
    wrong_shard_dir.mkdir()
    safetensors_torch.save_file(
        dict(items[:mid]), str(wrong_shard_dir / "model-00001-of-00002.safetensors")
    )
    safetensors_torch.save_file(
        dict(items[mid:]), str(wrong_shard_dir / "model-00002-of-00002.safetensors")
    )
    bad_wm = dict(wm)
    first_key = next(iter(items))[0]
    bad_wm[first_key] = "model-00002-of-00002.safetensors"
    (wrong_shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": bad_wm}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="index/shard mismatch"):
        trainer_be._load_draft_state_dict(str(wrong_shard_dir))

    empty_wm_dir = tmp_path / "empty_wm"
    empty_wm_dir.mkdir()
    (empty_wm_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-empty"):
        trainer_be._load_draft_state_dict(str(empty_wm_dir))

    # P1-2 regression: duplicate JSON object keys inside weight_map must fail closed.
    dup_json_dir = tmp_path / "dup_json_keys"
    dup_json_dir.mkdir()
    safetensors_torch.save_file(
        dict(items[:mid]), str(dup_json_dir / "model-00001-of-00002.safetensors")
    )
    safetensors_torch.save_file(
        dict(items[mid:]), str(dup_json_dir / "model-00002-of-00002.safetensors")
    )
    (dup_json_dir / "model.safetensors.index.json").write_text(
        '{"weight_map": {"fc.weight": "model-00001-of-00002.safetensors", '
        '"fc.weight": "model-00002-of-00002.safetensors"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        trainer_be._load_draft_state_dict(str(dup_json_dir))


def test_dflash2_plain_dflash_warm_start_initializes_selector_under_fast_init(
    tmp_path,
) -> None:
    """Plain DFlash warm-start initializes selector weights finitely/deterministically under fast init (4.x and 5.x)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    base = DFlash2DraftModel(cfg)
    backbone_only = {
        k: v.detach().clone()
        for k, v in base.state_dict().items()
        if "candidate_selector." not in k
        and "attention_conv." not in k
        and "mlp_conv." not in k
    }
    ckpt_dir = tmp_path / "plain_dflash_warm_start"
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)
    safetensors_torch.save_file(backbone_only, str(ckpt_dir / "model.safetensors"))

    torch.manual_seed(99)
    loaded_a = DFlash2DraftModel.from_pretrained(ckpt_dir, _fast_init=True)
    torch.manual_seed(99)
    loaded_b = DFlash2DraftModel.from_pretrained(ckpt_dir, _fast_init=True)

    # Seeded warm-start selector initialization must be finite, non-degenerate, and deterministic.
    for name, param_a in loaded_a.candidate_selector.named_parameters():
        param_b = dict(loaded_b.candidate_selector.named_parameters())[name]
        assert torch.isfinite(param_a).all(), f"non-finite selector param {name}"
        assert param_a.float().std().item() > 0.0, f"degenerate selector param {name}"
        assert torch.equal(param_a, param_b), f"non-deterministic selector init {name}"

    # Verify selector forward + backward produces finite non-zero gradients.
    hidden = torch.randn(4, cfg.hidden_size)
    unary = torch.randn(4, cfg.selector_top_k)
    candidates = torch.randint(0, cfg.vocab_size, (4, cfg.selector_top_k))
    predecessors = torch.randint(0, cfg.vocab_size, (4,))
    scores = loaded_a.candidate_selector.pair_scores(
        hidden, unary, candidates, predecessors
    )
    loss = scores.square().mean()
    loss.backward()
    for name, param in loaded_a.candidate_selector.named_parameters():
        assert param.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"zero grad on {name}"

    # Also explicitly simulate 4.48.3 fast-init constructor suppression with NaN-filled memory.
    with torch.no_grad():
        for param in loaded_a.candidate_selector.parameters():
            param.fill_(float("nan"))
            setattr(param, "_is_hf_initialized", False)
        for mod in loaded_a.candidate_selector.modules():
            setattr(mod, "_is_hf_initialized", False)
    loaded_a._init_weights(loaded_a.candidate_selector)
    for name, param in loaded_a.candidate_selector.named_parameters():
        assert torch.isfinite(param).all(), f"4.48.3 init left NaN in {name}"


def test_dflash2_single_step_key_mapping_under_first_match_457_semantics() -> None:
    """Generated key_mapping must complete prefix strip + bare codebook rename in one match (4.57.x semantics)."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import re

    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    expected_keys = set(DFlash2DraftModel(cfg).state_dict().keys())
    bare_keys = [
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k
        )
        for k in expected_keys
    ]

    def _apply_first_match_457(keys, key_mapping):
        out = set()
        for key in keys:
            renamed = key
            for pattern, replacement in key_mapping.items():
                new_key, count = re.subn(pattern, replacement, renamed)
                if count > 0:
                    renamed = new_key
                    break  # Exact transformers 4.57.1 first-match-stops semantics
            out.add(renamed)
        return out

    def _apply_sequential_5x(keys, key_mapping):
        out = set()
        for key in keys:
            renamed = key
            for pattern, replacement in key_mapping.items():
                renamed = re.sub(pattern, replacement, renamed)
            out.add(renamed)
        return out

    default_mapping = DFlash2DraftModel._build_effective_key_mapping()
    for candidate_keys in (
        bare_keys,
        list(expected_keys),
        [f"model.{k}" for k in bare_keys],
        [f"model.{k}" for k in expected_keys],
    ):
        assert _apply_first_match_457(candidate_keys, default_mapping) == expected_keys
        assert _apply_sequential_5x(candidate_keys, default_mapping) == expected_keys

    # Custom prefix-stripping key_mapping composes in one step on 4.51/4.57 and 5.x.
    custom_prefixed = [f"custom_wrapper.{k}" for k in bare_keys]
    custom_mapping = DFlash2DraftModel._build_effective_key_mapping(
        {r"^custom_wrapper\.": ""}
    )
    assert _apply_first_match_457(custom_prefixed, custom_mapping) == expected_keys
    assert _apply_sequential_5x(custom_prefixed, custom_mapping) == expected_keys


def test_dflash2_trainer_model_prefix_and_explicit_path_contract(
    tmp_path, monkeypatch
) -> None:
    """Trainer loads uniformly model.-prefixed checkpoints and resolves/validates explicit paths."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("verl")
    pytest.importorskip("omegaconf")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.backends import dflash2_trainer_backend as dflash2_be_mod
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=8,
        selector_top_k=4,
    )
    ref = DFlash2DraftModel(cfg)
    with torch.no_grad():
        ref.candidate_selector.predecessor_codebook.weight.fill_(0.625)
    bare_prefixed = {
        f"model.{k[: -len('.weight')] if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES) else k}": v.detach().clone()
        for k, v in ref.state_dict().items()
    }
    hub_snap = tmp_path / "hub_model_prefixed_snap"
    hub_snap.mkdir()
    cfg.save_pretrained(hub_snap)
    safetensors_torch.save_file(bare_prefixed, str(hub_snap / "model.safetensors"))

    backend = DFlash2TrainerBackend(
        SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(training={"mode": "offline"})
            )
        ),
        SimpleNamespace(path="", local_files_only=True),
    )
    norm_state = backend._normalize_draft_state_dict(bare_prefixed)
    fresh = DFlash2DraftModel(cfg)
    backend._load_draft_checkpoint(fresh, str(hub_snap), normalized_state=norm_state)
    torch.testing.assert_close(
        fresh.candidate_selector.predecessor_codebook.weight,
        ref.candidate_selector.predecessor_codebook.weight,
    )

    # Intentional cold start: empty or /path/to/* placeholder returns None.
    assert backend._resolve_spec_model_path("") is None
    assert backend._resolve_spec_model_path(None) is None
    assert backend._resolve_spec_model_path("/path/to/drafter/model") is None

    # Explicit missing local path or directory without config.json fails closed.
    with pytest.raises(FileNotFoundError, match="does not exist"):
        backend._resolve_spec_model_path(str(tmp_path / "missing_ckpt_dir"))
    empty_dir = tmp_path / "empty_ckpt_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="missing config.json"):
        backend._resolve_spec_model_path(str(empty_dir))

    # Explicit Hub ID resolves through snapshot_download instead of silently cold-starting.
    monkeypatch.setattr(
        dflash2_be_mod, "snapshot_download", lambda repo_id, **kw: str(hub_snap)
    )
    assert backend._resolve_spec_model_path("org/dflash2-ckpt") == str(hub_snap)


def test_dflash2_direct_constructor_geometry_and_nested_replacement_overrides(
    tmp_path,
) -> None:
    """Direct DFlash2Config(**raw), from_dict geometry & replacement dflash_config overrides."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors.torch")
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    raw = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "dflash_config": {
            "block_size": 4,
            "selector_rank": 9,
            "selector_top_k": 5,
            "target_layer_ids": [1, 3],
        },
    }
    direct_cfg = DFlash2Config(**raw)
    assert direct_cfg.block_size == 4
    assert direct_cfg.selector_rank == 9
    assert direct_cfg.selector_top_k == 5
    assert direct_cfg.target_layer_ids == [1, 3]
    assert direct_cfg.num_context_layers == 2
    assert direct_cfg.to_dict()["dflash_config"]["block_size"] == 4

    # External from_dict override changing 2 target_layer_ids -> 3 must recompute num_context_layers=3.
    overridden, unused = DFlash2Config.from_dict(
        raw,
        target_layer_ids=[1, 3, 5],
        custom_unused_arg="preserve-me",
        return_unused_kwargs=True,
    )
    assert overridden.target_layer_ids == [1, 3, 5]
    assert overridden.num_context_layers == 3
    assert unused == {"custom_unused_arg": "preserve-me"}

    # P1-3 & R3 P1-1 regression: replacement dflash_config override must replace stale lifted values,
    # clear stale inferred depth (4 -> 6) so DFlash2DraftModel builds cleanly, and recompute geometry
    # on both nested-only and serialized flat+nested inputs.
    for base_dict in (raw, direct_cfg.to_dict()):
        replaced = DFlash2Config.from_dict(
            base_dict,
            dflash_config={"block_size": 12, "target_layer_ids": [1, 3, 5]},
        )
        assert replaced.block_size == 12
        assert replaced.target_layer_ids == [1, 3, 5]
        assert replaced.num_context_layers == 3
        assert replaced.target_num_hidden_layers == 6
        built = DFlash2DraftModel(replaced)
        assert built.target_layer_ids == [1, 3, 5]
        serialized = replaced.to_dict()
        assert serialized["block_size"] == 12
        assert serialized["target_layer_ids"] == [1, 3, 5]
        assert serialized["num_context_layers"] == 3
        assert serialized["dflash_config"]["block_size"] == 12
        assert serialized["dflash_config"]["target_layer_ids"] == [1, 3, 5]

    # R3 P1-1: direct target_layer_ids kwarg on serialized config also refreshes inferred depth,
    # while an authoritative depth (e.g. 40 > max([1, 3]) + 1) is preserved across replacement.
    direct_overridden = DFlash2Config.from_dict(
        direct_cfg.to_dict(), target_layer_ids=[1, 3, 5]
    )
    assert direct_overridden.target_num_hidden_layers == 6
    assert DFlash2DraftModel(direct_overridden).target_layer_ids == [1, 3, 5]

    auth_cfg = DFlash2Config(**raw, target_num_hidden_layers=40)
    auth_replaced = DFlash2Config.from_dict(
        auth_cfg.to_dict(),
        dflash_config={"block_size": 12, "target_layer_ids": [1, 3, 5]},
    )
    assert auth_replaced.target_num_hidden_layers == 40
    assert auth_replaced.num_target_layers == 40
    assert auth_replaced.num_context_layers == 3
    assert DFlash2DraftModel(auth_replaced).target_layer_ids == [1, 3, 5]

    # R4 P1-1: explicit target depth that happens to equal max(old_ids) + 1 (e.g. 40 with [1, 39])
    # must NEVER be overwritten or dropped when replacing target_layer_ids across all 8 combinations.
    from verl_speco.models.dflash.modeling_dflash import validate_target_layer_ids

    base_geom = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
    }
    for depth_key in ("num_target_layers", "target_num_hidden_layers"):
        for location in ("flat", "nested"):
            if location == "flat":
                src_dict = {
                    **base_geom,
                    depth_key: 40,
                    "target_layer_ids": [1, 39],
                }
            else:
                src_dict = {
                    **base_geom,
                    "dflash_config": {
                        depth_key: 40,
                        "target_layer_ids": [1, 39],
                    },
                }
            expanded = DFlash2Config.from_dict(src_dict, target_layer_ids=[1, 40])
            assert expanded.target_num_hidden_layers == 40, (depth_key, location)
            with pytest.raises(ValueError, match="target_layer_ids"):
                validate_target_layer_ids(
                    expanded.target_layer_ids, expanded.target_num_hidden_layers
                )
            with pytest.raises(ValueError, match="target_layer_ids"):
                DFlash2DraftModel(expanded)

            shrunk = DFlash2Config.from_dict(src_dict, target_layer_ids=[1, 20])
            assert shrunk.target_num_hidden_layers == 40, (depth_key, location)
            assert DFlash2DraftModel(shrunk).target_layer_ids == [1, 20]

    # Serialized explicit depth=40 with [1, 39] also preserves 40 across kwarg & dflash_config overrides.
    explicit_boundary = DFlash2Config(
        **base_geom, num_target_layers=40, target_layer_ids=[1, 39]
    )
    explicit_serialized = explicit_boundary.to_dict()
    assert explicit_serialized["num_target_layers"] == 40
    assert explicit_serialized["target_num_hidden_layers"] == 40
    explicit_expanded = DFlash2Config.from_dict(
        explicit_serialized, target_layer_ids=[1, 40]
    )
    assert explicit_expanded.target_num_hidden_layers == 40
    with pytest.raises(ValueError, match="target_layer_ids"):
        DFlash2DraftModel(explicit_expanded)
    explicit_shrunk = DFlash2Config.from_dict(
        explicit_serialized,
        dflash_config={"block_size": 12, "target_layer_ids": [1, 20]},
    )
    assert explicit_shrunk.target_num_hidden_layers == 40
    assert explicit_shrunk.block_size == 12
    assert DFlash2DraftModel(explicit_shrunk).target_layer_ids == [1, 20]

    # R5 P1: explicit depth mirrored into nested dflash_config by to_dict() / JSON
    # (or raw mirrored input) must stay preserved when replacing dflash_config.
    mirrored_cfg = DFlash2Config(
        **base_geom,
        target_num_hidden_layers=40,
        dflash_config={
            "target_layer_ids": [1, 39],
            "target_num_hidden_layers": None,
            "num_target_layers": None,
        },
    )
    mirrored_sources = (
        mirrored_cfg.to_dict(),
        json.loads(mirrored_cfg.to_json_string()),
        {
            **base_geom,
            "target_num_hidden_layers": 40,
            "num_target_layers": 40,
            "dflash_config": {
                "target_layer_ids": [1, 39],
                "target_num_hidden_layers": 40,
                "num_target_layers": 40,
            },
        },
    )
    for src in mirrored_sources:
        nested_expanded = DFlash2Config.from_dict(
            src, dflash_config={"target_layer_ids": [1, 40]}
        )
        assert nested_expanded.target_num_hidden_layers == 40
        assert nested_expanded.num_target_layers == 40
        with pytest.raises(ValueError, match="target_layer_ids"):
            validate_target_layer_ids(
                nested_expanded.target_layer_ids,
                nested_expanded.target_num_hidden_layers,
            )
        with pytest.raises(ValueError, match="target_layer_ids"):
            DFlash2DraftModel(nested_expanded)

        nested_shrunk = DFlash2Config.from_dict(
            src, dflash_config={"target_layer_ids": [1, 20]}
        )
        assert nested_shrunk.target_num_hidden_layers == 40
        assert nested_shrunk.num_target_layers == 40
        assert DFlash2DraftModel(nested_shrunk).target_layer_ids == [1, 20]

        # R6 P1: explicitly overriding only num_target_layers=48 (nested or kwarg)
        # reconciles its previously equal target_num_hidden_layers=40 counterpart.
        for single_override in (
            DFlash2Config.from_dict(
                src,
                dflash_config={"target_layer_ids": [1, 40], "num_target_layers": 48},
            ),
            DFlash2Config.from_dict(
                src,
                dflash_config={"target_layer_ids": [1, 40]},
                num_target_layers=48,
            ),
            DFlash2Config.from_dict(
                src,
                target_layer_ids=[1, 40],
                num_target_layers=48,
            ),
        ):
            assert single_override.target_num_hidden_layers == 48
            assert single_override.num_target_layers == 48
            assert DFlash2DraftModel(single_override).target_layer_ids == [1, 40]

    # R6 P1: overriding only target_num_hidden_layers=48 on mirrored 40/40 without IDs
    # keeps default 5 context layers (fc.in_features=160), NOT legacy 40 (1280), while
    # genuinely distinct legacy 40/7 preserves 7 context layers (fc.in_features=224).
    no_ids_mirrored = DFlash2Config(
        **base_geom,
        target_num_hidden_layers=40,
        dflash_config={"target_num_hidden_layers": None, "num_target_layers": None},
    ).to_dict()
    no_ids_mirrored_null_ctx = {**no_ids_mirrored, "num_context_layers": None}
    for base_src in (no_ids_mirrored, no_ids_mirrored_null_ctx):
        for upgraded in (
            DFlash2Config.from_dict(base_src, target_num_hidden_layers=48),
            DFlash2Config.from_dict(
                base_src, dflash_config={"target_num_hidden_layers": 48}
            ),
        ):
            assert upgraded.target_num_hidden_layers == 48
            assert upgraded.num_target_layers == 48
            built_upgraded = DFlash2DraftModel(upgraded)
            assert len(built_upgraded.target_layer_ids) == 5
            assert built_upgraded.fc.in_features == 5 * 32

    legacy_distinct = {
        **base_geom,
        "target_num_hidden_layers": 40,
        "num_target_layers": 7,
        "dflash_config": {"target_num_hidden_layers": 40, "num_target_layers": 7},
    }
    for legacy_upgraded in (
        DFlash2Config.from_dict(legacy_distinct, target_num_hidden_layers=48),
        DFlash2Config.from_dict(
            legacy_distinct, dflash_config={"target_num_hidden_layers": 48}
        ),
    ):
        assert legacy_upgraded.target_num_hidden_layers == 48
        assert legacy_upgraded.num_target_layers == 7
        assert legacy_upgraded.num_context_layers == 7
        built_legacy = DFlash2DraftModel(legacy_upgraded)
        assert len(built_legacy.target_layer_ids) == 7
        assert built_legacy.fc.in_features == 7 * 32

    # Explicit top-level kwarg alongside replacement dflash_config still wins.
    both_override = DFlash2Config.from_dict(
        raw,
        dflash_config={"block_size": 12, "target_layer_ids": [1, 3, 5]},
        block_size=16,
    )
    assert both_override.block_size == 16
    assert both_override.target_layer_ids == [1, 3, 5]
    assert both_override.num_context_layers == 3

    # Native from_pretrained config kwarg override (selector_top_k) reaches model cleanly.
    ckpt_dir = tmp_path / "override_ckpt"
    ckpt_dir.mkdir()
    ref_cfg = DFlash2Config(**raw)
    ref = DFlash2DraftModel(ref_cfg)
    ref.save_pretrained(ckpt_dir, safe_serialization=True)
    loaded = DFlash2DraftModel.from_pretrained(ckpt_dir, selector_top_k=3)
    assert loaded.config.selector_top_k == 3
    assert loaded.candidate_selector.top_k == 3


def test_dflash_omitted_vs_null_target_depth_and_legacy_context_count() -> None:
    """Omitted num_target_layers matches explicit None and never hijacks legacy context count."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    common = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
    )
    # 1. Shallow IDs [1, 5] with omitted or null depth must infer lower bound 6 (not 36).
    cfg_shallow_omitted = DFlashConfig(**common, target_layer_ids=[1, 5])
    assert cfg_shallow_omitted.target_num_hidden_layers == 6
    assert cfg_shallow_omitted.num_target_layers == 6
    assert cfg_shallow_omitted.num_context_layers == 2
    assert DFlashDraftModel(cfg_shallow_omitted).target_layer_ids == [1, 5]

    cfg_shallow_null = DFlashConfig(
        **common, num_target_layers=None, target_layer_ids=[1, 5]
    )
    assert cfg_shallow_null.target_num_hidden_layers == 6
    assert cfg_shallow_null.num_target_layers is None
    assert DFlashDraftModel(cfg_shallow_null).target_layer_ids == [1, 5]

    # 2. High IDs above 36 with omitted or null depth infer lower bound 62 and build cleanly.
    cfg_omitted = DFlashConfig(**common, target_layer_ids=[5, 19, 33, 47, 61])
    assert cfg_omitted.target_num_hidden_layers == 62
    assert cfg_omitted.num_target_layers == 62
    assert cfg_omitted.num_context_layers == 5
    model_omitted = DFlashDraftModel(cfg_omitted)
    assert model_omitted.target_layer_ids == [5, 19, 33, 47, 61]

    cfg_null = DFlashConfig(
        **common, num_target_layers=None, target_layer_ids=[5, 19, 33, 47, 61]
    )
    assert cfg_null.target_num_hidden_layers == 62
    assert cfg_null.num_target_layers is None
    model_null = DFlashDraftModel(cfg_null)
    assert model_null.target_layer_ids == [5, 19, 33, 47, 61]

    # 3. target_num_hidden_layers=40 with num_context_layers=None and omitted num_target_layers
    # must select 5 context layers (NOT 36!).
    cfg_40 = DFlashConfig(
        **common, target_num_hidden_layers=40, num_context_layers=None
    )
    assert cfg_40.num_target_layers == 40
    model_40 = DFlashDraftModel(cfg_40)
    assert model_40.num_context_layers == 5
    assert len(model_40.target_layer_ids) == 5

    # 4. P1-4 & R3 P2-1 regression: explicit legacy num_target_layers=7 below target_num_hidden_layers=40
    # must select 7 context layers and mark _num_context_layers_explicit=False consistently whether
    # num_context_layers is omitted or None.
    cfg_legacy_omitted = DFlashConfig(
        **common,
        target_num_hidden_layers=40,
        num_target_layers=7,
    )
    assert cfg_legacy_omitted.num_context_layers == 7
    assert cfg_legacy_omitted._num_context_layers_explicit is False
    model_legacy_omitted = DFlashDraftModel(cfg_legacy_omitted)
    assert model_legacy_omitted.num_context_layers == 7
    assert len(model_legacy_omitted.target_layer_ids) == 7

    cfg_legacy_null = DFlashConfig(
        **common,
        target_num_hidden_layers=40,
        num_target_layers=7,
        num_context_layers=None,
    )
    assert cfg_legacy_null._num_context_layers_explicit is False
    model_legacy_null = DFlashDraftModel(cfg_legacy_null)
    assert model_legacy_null.num_context_layers == 7
    assert len(model_legacy_null.target_layer_ids) == 7


def test_dflash_trainer_normalizes_legacy_omitted_and_null_context_layers() -> None:
    """R4 P2: trainer normalizes omitted and explicit None legacy num_context_layers identically."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("verl")
    pytest.importorskip("omegaconf")
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.models.dflash import DFlashConfig

    common = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
    )
    be = DFlashTrainerBackend(
        SimpleNamespace(rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))),
        SimpleNamespace(path="/unused"),
    )
    target_hf = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=32, num_hidden_layers=40)
    )
    norm_omitted = be._normalize_dflash_config(
        DFlashConfig(**common, target_num_hidden_layers=40, num_target_layers=7),
        target_hf,
        {"fc.weight": torch.zeros(32, 96)},
        "<legacy-omitted>",
    )
    norm_null = be._normalize_dflash_config(
        DFlashConfig(
            **common,
            target_num_hidden_layers=40,
            num_target_layers=7,
            num_context_layers=None,
        ),
        target_hf,
        {"fc.weight": torch.zeros(32, 96)},
        "<legacy-null>",
    )
    assert norm_omitted.num_context_layers == 3
    assert norm_null.num_context_layers == 3
    assert norm_omitted.target_layer_ids == norm_null.target_layer_ids


def test_dflash_family_fallback_config_aligns_num_context_layers_to_target_layer_ids() -> (
    None
):
    """R3 P1-2: cold-start fallback across DFlash-family backends aligns num_context_layers to target_layer_ids."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend
    from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )
    from verl_speco.backends.lilicorr_trainer_backend import LiLiCorrTrainerBackend

    target_hf = SimpleNamespace(
        text_config=SimpleNamespace(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=40,
            vocab_size=64,
            rms_norm_eps=1e-6,
            max_position_embeddings=64,
            rope_theta=10000.0,
        )
    )
    cases = (
        (
            DFlashTrainerBackend,
            {"dflash_target_layer_ids": [2, 10, 20]},
        ),
        (
            DominoTrainerBackend,
            {"domino_target_layer_ids": [2, 10, 20]},
        ),
        (
            DSparkTrainerBackend,
            {"dspark_target_layer_ids": [2, 10, 20]},
        ),
        (
            DSV4DSparkTrainerBackend,
            {
                "dsv4_dspark_target_layer_ids": [2, 10, 20],
                "dsv4_dspark_mask_token_id": 63,
            },
        ),
        (
            LiLiCorrTrainerBackend,
            {"lilicorr_target_layer_ids": [2, 10, 20]},
        ),
    )
    for backend_cls, training_cfg in cases:
        cfg = SimpleNamespace(
            model=SimpleNamespace(path="/unused"),
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(model_path="", training=training_cfg)
            ),
        )
        backend = backend_cls(cfg, cfg.model)
        draft_cfg = backend._build_fallback_config(target_hf)
        assert draft_cfg.target_layer_ids == [2, 10, 20], backend_cls.__name__
        assert draft_cfg.num_context_layers == 3, backend_cls.__name__
        normalized = backend._normalize_dflash_config(draft_cfg, target_hf, None, "")
        assert normalized.target_layer_ids == [2, 10, 20], backend_cls.__name__
        assert normalized.num_context_layers == 3, backend_cls.__name__


def test_dflash_load_embedding_rejects_broadcast_shape_mismatch(tmp_path) -> None:
    """P2-2 regression: load_embedding must reject broadcast-compatible wrong shapes like [1, hidden]."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    cfg = DFlash2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        num_target_layers=8,
        target_layer_ids=[1, 5],
        mask_token_id=63,
        block_size=4,
        has_embed_tokens=False,
    )
    model = DFlash2DraftModel(cfg)
    model._has_loaded_embed_tokens = False

    bad_dir = tmp_path / "bad_broadcast_embed"
    bad_dir.mkdir()
    safetensors_torch.save_file(
        {"model.embed_tokens.weight": torch.ones(1, 32)},
        str(bad_dir / "model.safetensors"),
    )
    with pytest.raises(ValueError, match=r"has shape \(1, 32\), expected \(64, 32\)"):
        model.load_embedding(str(bad_dir))
    assert model._has_loaded_embed_tokens is False


def test_dflash2_standalone_warm_start_export_syncs_geometry_and_upgrades_architecture(
    tmp_path,
) -> None:
    """Standalone DFlash2 export syncs effective geometry, runtime identity, target_hidden_size, and Hub sources."""
    pytest.importorskip("torch")
    pytest.importorskip("omegaconf")
    from verl_speco.integration.vllm_runtime import (
        _normalize_dflash2_runtime_aliases,
        _validate_vllm_dflash_drafter_config,
    )
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    target_dir = tmp_path / "qwen4_target"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps(_qwen4_35b_config_dict()), encoding="utf-8"
    )

    training_cfg_template = {
        "model_type": "dflash2",
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 32,
        "target_hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "block_size": 4,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
        "selector_top_k": 8,
        "mask_token_id": 63,
        "num_context_layers": 2,
        "num_target_layers": 40,
        "target_num_hidden_layers": 40,
        "target_layer_ids": [1, 9],
        "dflash_config": {
            "block_size": 4,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 8,
            "mask_token_id": 63,
            "target_layer_ids": [1, 9],
        },
    }

    def _run_export(
        case_name: str,
        source_cfg: dict,
        *,
        drafter_model_path_override: str | None = None,
        use_resolved_spec_path: bool = False,
    ) -> dict:
        src_dir = tmp_path / f"{case_name}_src"
        src_dir.mkdir()
        (src_dir / "config.json").write_text(json.dumps(source_cfg), encoding="utf-8")
        ckpt_dir = tmp_path / f"{case_name}_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps(training_cfg_template), encoding="utf-8"
        )
        backend_ns = SimpleNamespace(model_type="dflash2")
        if use_resolved_spec_path:
            backend_ns.resolved_spec_model_path = str(src_dir)
        trainer_stub = SimpleNamespace(
            backend=backend_ns,
            config=SimpleNamespace(
                model=SimpleNamespace(path=str(target_dir)),
                rollout=SimpleNamespace(
                    drafter=SimpleNamespace(
                        model_path=(
                            drafter_model_path_override
                            if drafter_model_path_override is not None
                            else str(src_dir)
                        ),
                        training={"dflash2_target_layer_ids": [1, 9]},
                    )
                ),
            ),
        )
        _rewrite_standalone_block_runtime_config(trainer_stub, str(ckpt_dir))
        return json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))

    # Case 1: Plain Qwen DFlash source -> upgraded to DFlash2DraftModel and accepted by rollout validator.
    plain_exported = _run_export(
        "plain_qwen_dflash",
        {
            "model_type": "qwen3",
            "architectures": ["DFlashDraftModel"],
            "hidden_size": 32,
            "custom_metadata": "keep",
        },
    )
    assert plain_exported["model_type"] == "qwen3"
    assert plain_exported["architectures"] == ["DFlash2DraftModel"]
    assert plain_exported["custom_metadata"] == "keep"
    assert plain_exported["block_size"] == 4
    assert plain_exported["dflash_config"]["block_size"] == 4
    assert plain_exported["dflash_config"]["selector_rank"] == 16
    _validate_vllm_dflash_drafter_config(
        str(tmp_path / "plain_qwen_dflash_ckpt"), algorithm="DFLASH2"
    )
    assert _normalize_dflash2_runtime_aliases(plain_exported) is False

    # Case 2: Stale source block_size=8 overridden by effective training block_size=4.
    stale_exported = _run_export(
        "stale_block_size",
        {
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "block_size": 8,
            "dflash_config": {"block_size": 8, "mask_token": "<|MASK|>"},
        },
    )
    assert stale_exported["block_size"] == 4
    assert stale_exported["dflash_config"]["block_size"] == 4
    assert stale_exported["dflash_config"]["mask_token"] == "<|MASK|>"
    assert _normalize_dflash2_runtime_aliases(stale_exported) is False

    # Case 3: Conflicting flat block_size=4 vs nested 16 normalized to effective training 4.
    conflict_exported = _run_export(
        "conflicting_block_size",
        {
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "block_size": 4,
            "dflash_config": {"block_size": 16},
        },
    )
    assert conflict_exported["block_size"] == 4
    assert conflict_exported["dflash_config"]["block_size"] == 4
    assert _normalize_dflash2_runtime_aliases(conflict_exported) is False

    # Case 4: Unrelated non-Qwen source family identity and metadata preserved.
    unrelated_exported = _run_export(
        "unrelated_family",
        {
            "model_type": "llama",
            "architectures": ["LlamaDFlashDraftModel"],
            "custom_family_meta": "unchanged",
        },
    )
    assert unrelated_exported["model_type"] == "llama"
    assert unrelated_exported["architectures"] == ["LlamaDFlashDraftModel"]
    assert unrelated_exported["custom_family_meta"] == "unchanged"
    assert unrelated_exported["block_size"] == 4
    assert unrelated_exported["dflash_config"]["block_size"] == 4

    # Case 5 (P1-5): SpeCo-native DFlash2 source (model_type='dflash2') normalized to registered 'qwen3'.
    native_exported = _run_export(
        "speco_native_dflash2",
        {
            "model_type": "dflash2",
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 32,
        },
    )
    assert native_exported["model_type"] == "qwen3"
    assert native_exported["architectures"] == ["DFlash2DraftModel"]
    _validate_vllm_dflash_drafter_config(
        str(tmp_path / "speco_native_dflash2_ckpt"), algorithm="DFLASH2"
    )

    # Case 6 (P1-5): Qwen3DFlash2Model alias normalized to rollout-accepted DFlash2DraftModel.
    alias_exported = _run_export(
        "qwen3_dflash2_alias",
        {
            "model_type": "qwen3",
            "architectures": ["Qwen3DFlash2Model"],
            "hidden_size": 32,
        },
    )
    assert alias_exported["model_type"] == "qwen3"
    assert alias_exported["architectures"] == ["DFlash2DraftModel"]
    _validate_vllm_dflash_drafter_config(
        str(tmp_path / "qwen3_dflash2_alias_ckpt"), algorithm="DFLASH2"
    )

    # Case 7 (P1-5): Stale source target_hidden_size=64 synchronized to effective training 32.
    stale_width_exported = _run_export(
        "stale_target_hidden_size",
        {
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 32,
            "target_hidden_size": 64,
            "dflash_config": {"target_hidden_size": 64},
        },
    )
    assert stale_width_exported["target_hidden_size"] == 32
    assert stale_width_exported["dflash_config"]["target_hidden_size"] == 32

    # Case 8 (P1-5): Hub-resolved unrelated family reads backend.resolved_spec_model_path.
    hub_unrelated_exported = _run_export(
        "hub_unrelated_family",
        {
            "model_type": "llama",
            "architectures": ["LlamaDFlashDraftModel"],
            "custom_hub_meta": "preserved",
        },
        drafter_model_path_override="org/non-local-llama-dflash2",
        use_resolved_spec_path=True,
    )
    assert hub_unrelated_exported["model_type"] == "llama"
    assert hub_unrelated_exported["architectures"] == ["LlamaDFlashDraftModel"]
    assert hub_unrelated_exported["custom_hub_meta"] == "preserved"
    assert hub_unrelated_exported["target_hidden_size"] == 32
    assert hub_unrelated_exported["block_size"] == 4

    # Cases 9 & 10 (R3 P1-5): SpeCo-native model_type='dflash2' with empty or missing architectures.
    for tag, src_cfg in (
        (
            "speco_native_empty_arch",
            {"model_type": "dflash2", "architectures": [], "hidden_size": 32},
        ),
        (
            "speco_native_missing_arch",
            {"model_type": "dflash2", "hidden_size": 32},
        ),
    ):
        exported_no_arch = _run_export(tag, src_cfg)
        assert exported_no_arch["model_type"] == "qwen3", tag
        assert exported_no_arch["architectures"] == ["DFlash2DraftModel"], tag
        _validate_vllm_dflash_drafter_config(
            str(tmp_path / f"{tag}_ckpt"), algorithm="DFLASH2"
        )
