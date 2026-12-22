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

    # Disabling grad skips checkpointing cleanly on CPU as well.
    calls = 0
    monkeypatch.setattr(dflash_mod, "checkpoint", _counting_checkpoint)
    with torch.no_grad():
        torch.manual_seed(123)
        loss_no_grad, *_ = model_ckpt(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
            target_last_hidden_states=target_last_hidden,
        )
    assert calls == 0
    torch.testing.assert_close(loss_no_grad, loss_ref.detach(), atol=1e-5, rtol=1e-5)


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
    bare_state = {
        (
            k[: -len(".weight")]
            if k.endswith(DFlash2DraftModel._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
            else k
        ): v.detach().clone()
        for k, v in ref_model.state_dict().items()
    }
    safetensors_torch.save_file(bare_state, str(source_dir / "model.safetensors"))

    # Load -> export -> reload via HF from_pretrained, asserting config, weights, and forward parity.
    loaded, load_info = DFlash2DraftModel.from_pretrained(
        source_dir, output_loading_info=True
    )
    assert not load_info["missing_keys"]
    assert not load_info["unexpected_keys"]

    export_dir = tmp_path / f"{schema_name}_export"
    loaded.save_pretrained(export_dir, safe_serialization=True)
    exported_json = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    for key, value in raw_cfg["dflash_config"].items():
        assert key in exported_json["dflash_config"]
        assert exported_json["dflash_config"][key] == value
        if value is not None:
            assert exported_json[key] == value

    reloaded, reload_info = DFlash2DraftModel.from_pretrained(
        export_dir, output_loading_info=True
    )
    assert not reload_info["missing_keys"]
    assert not reload_info["unexpected_keys"]
    for key, ref_tensor in ref_model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], ref_tensor), f"mismatch on {key}"

    ref_model.eval()
    reloaded.eval()
    with torch.no_grad():
        model_dtype = ref_model.fc.weight.dtype
        aux_hidden = [
            torch.randn(1, 6, raw_cfg["hidden_size"], dtype=model_dtype)
            for _ in raw_cfg["dflash_config"]["target_layer_ids"]
        ]
        ctx_ref = ref_model.extract_context_feature(aux_hidden)
        ctx_rel = reloaded.extract_context_feature(aux_hidden)
        draft_ids = torch.randint(0, raw_cfg["vocab_size"], (1, 8))
        draft_pos = torch.arange(8).unsqueeze(0)
        ctx_pos = torch.arange(6).unsqueeze(0)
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


def test_dflash2_nested_config_respects_top_level_and_reserved_overrides() -> None:
    """Explicit top-level values (including False/0) and external kwargs win over dflash_config."""
    pytest.importorskip("transformers")
    from verl_speco.models.dflash2 import DFlash2Config

    raw = _published_radixark_qwen4_dflash2_schema_dict()
    raw["block_size"] = 4
    raw["attention_sink_bias"] = False
    raw["output_multiplier"] = 1.5
    raw["dflash_config"]["block_size"] = 16
    raw["dflash_config"]["attention_sink_bias"] = True
    raw["dflash_config"]["output_multiplier"] = None
    raw["dflash_config"]["num_anchors"] = 128
    raw["dflash_config"]["loss_decay_gamma"] = 5.0
    raw["dflash_config"]["aux_hidden_state"] = "block_input"
    raw["dflash_config"]["model_type"] = "should_not_override"
    raw["dflash_config"]["architectures"] = ["InvalidArch"]
    raw["dflash_config"]["dflash_config"] = {"nested": "ignored"}

    cfg = DFlash2Config.from_dflash2_dict(raw)
    assert cfg.block_size == 4
    assert cfg.attention_sink_bias is False
    assert cfg.output_multiplier == pytest.approx(1.5)
    assert cfg.num_anchors == 128
    assert cfg.loss_decay_gamma == pytest.approx(5.0)
    assert cfg.aux_hidden_state == "block_input"
    assert cfg.model_type == "dflash2"
    assert cfg.architectures == ["DFlash2DraftModel"]

    serialized = cfg.to_dict()
    assert serialized["dflash_config"]["block_size"] == 4
    assert serialized["dflash_config"]["attention_sink_bias"] is False
    assert serialized["dflash_config"]["output_multiplier"] == pytest.approx(1.5)
    assert serialized["dflash_config"]["num_anchors"] == 128
    assert serialized["dflash_config"]["aux_hidden_state"] == "block_input"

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

    # Plain DFlash backbone-only checkpoint warm-loaded into DFlash2DraftModel stays allowed.
    backbone_only_dir = tmp_path / "dflash2_backbone_only"
    backbone_only_dir.mkdir()
    dflash2_cfg.save_pretrained(backbone_only_dir)
    backbone_only = {
        k: v
        for k, v in base_state.items()
        if "candidate_selector" not in k
        and "attention_conv" not in k
        and "mlp_conv" not in k
    }
    safetensors_torch.save_file(
        backbone_only, str(backbone_only_dir / "model.safetensors")
    )
    backbone_loaded, backbone_info = DFlash2DraftModel.from_pretrained(
        backbone_only_dir, output_loading_info=True
    )
    assert not backbone_info["unexpected_keys"]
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


def test_dflash_and_dflash2_transformers_4x_compatibility_fallback(
    tmp_path, monkeypatch
) -> None:
    """Simulated transformers 4.x uses list _tied_weights_keys and loads without key_mapping."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    safetensors_torch = pytest.importorskip("safetensors.torch")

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
    with torch.no_grad():
        ref.candidate_selector.predecessor_codebook.weight.fill_(0.875)
        ref.candidate_selector.successor_codebook.weight.fill_(-0.125)

    # Save both unprefixed bare and model.-prefixed bare checkpoints on disk.
    bare_dir = tmp_path / "tf4_bare"
    ref.save_pretrained(bare_dir, safe_serialization=True)

    prefixed_dir = tmp_path / "tf4_prefixed"
    prefixed_dir.mkdir()
    cfg.save_pretrained(prefixed_dir)
    bare_saved = safetensors_torch.load_file(str(bare_dir / "model.safetensors"))
    safetensors_torch.save_file(
        {f"model.{k}": v for k, v in bare_saved.items()},
        str(prefixed_dir / "model.safetensors"),
    )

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

    # Simulate a transformers 4.x PreTrainedModel.from_pretrained that rejects key_mapping
    # and verify hub kwargs are not leaked into the state_dict load call.
    monkeypatch.setattr(
        dflash2_modeling, "_from_pretrained_supports_key_mapping", lambda: False
    )
    real_from_pretrained = transformers.PreTrainedModel.from_pretrained.__func__

    def _forbid_key_mapping(cls, *args, **kwargs):
        if "key_mapping" in kwargs:
            raise TypeError(
                "PreTrainedModel.from_pretrained() got an unexpected keyword argument 'key_mapping'"
            )
        if "local_files_only" in kwargs or "use_safetensors" in kwargs:
            raise TypeError(
                "Hub/format kwargs should be consumed before state_dict fallback load"
            )
        return real_from_pretrained(cls, *args, **kwargs)

    monkeypatch.setattr(
        transformers.PreTrainedModel,
        "from_pretrained",
        classmethod(_forbid_key_mapping),
    )

    for ckpt_dir in (bare_dir, prefixed_dir):
        loaded, info = DFlash2DraftModel.from_pretrained(
            ckpt_dir,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        assert not info["missing_keys"]
        assert not info["unexpected_keys"]
        torch.testing.assert_close(
            loaded.candidate_selector.predecessor_codebook.weight,
            ref.candidate_selector.predecessor_codebook.weight,
        )
        torch.testing.assert_close(
            loaded.candidate_selector.successor_codebook.weight,
            ref.candidate_selector.successor_codebook.weight,
        )


@pytest.mark.parametrize(
    ("case_name", "mutate_state", "error_match"),
    [
        (
            "unsupported_prefix",
            lambda st: {f"draft_model.{k}": v for k, v in st.items()},
            "Unsupported DFlash2 checkpoint key prefix",
        ),
        (
            "double_model_prefix",
            lambda st: {f"model.model.{k}": v for k, v in st.items()},
            "Unsupported DFlash2 checkpoint key prefix",
        ),
        (
            "mixed_backbone_and_selector_prefix",
            lambda st: {
                (f"model.{k}" if k.startswith("candidate_selector.") else k): v
                for k, v in st.items()
            },
            "Mixed DFlash2 checkpoint key prefixes",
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
        ),
        (
            "conflicting_bare_and_weight_codebook",
            lambda st: {
                **st,
                "candidate_selector.predecessor_codebook.weight": st[
                    "candidate_selector.predecessor_codebook"
                ].clone(),
            },
            "Conflicting DFlash2 codebook keys",
        ),
        (
            "missing_successor_codebook",
            lambda st: {
                k: v
                for k, v in st.items()
                if k != "candidate_selector.successor_codebook"
            },
            "Incomplete DFlash2 candidate_selector checkpoint layout",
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
            "Unsupported DFlash2 selector/codebook checkpoint key layout",
        ),
    ],
)
def test_dflash2_from_pretrained_rejects_unsupported_key_layouts(
    tmp_path, case_name, mutate_state, error_match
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

    ckpt_dir = tmp_path / case_name
    ckpt_dir.mkdir()
    cfg.save_pretrained(ckpt_dir)
    safetensors_torch.save_file(bad_state, str(ckpt_dir / "model.safetensors"))

    with pytest.raises(ValueError, match=error_match):
        DFlash2DraftModel.from_pretrained(ckpt_dir)


def test_dflash2_build_model_three_state_verifier_norm_and_snapshot_precedence(
    tmp_path, monkeypatch
) -> None:
    """DFlash2 build_model must honor three-state target_uses_final_norm and snapshot precedence."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")

    from verl_speco.backends import dflash_trainer_backend
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash2 import DFlash2DraftModel

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hf_cache"))
    monkeypatch.setattr(dflash_trainer_backend, "device_name", "cpu")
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
