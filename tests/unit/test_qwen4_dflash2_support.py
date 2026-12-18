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

    from verl_speco.backends import dflash_trainer_backend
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
        "model.language_model.layers.0.linear_attn.norm.weight": torch.randn(hidden_size),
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

    monkeypatch.setattr(dflash_trainer_backend, "device_name", "cpu")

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
    assert training_model.draft_model.layers[0].attention_conv.base_kernel.grad is not None
    assert (
        training_model.draft_model.layers[0]
        .attention_conv.base_kernel.grad.abs()
        .sum()
        .item()
        > 0.0
    )
    assert (
        training_model.draft_model.layers[0]
        .attention_conv.kernel_projection.weight.grad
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

    monkeypatch.setattr(
        dflash_mod, "checkpoint", lambda fn, *args, **kwargs: fn(*args)
    )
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
