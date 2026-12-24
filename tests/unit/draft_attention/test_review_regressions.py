# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Behavioral regressions found during the P0/P1 review."""

from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf

from verl_speco.models.dflash.rope import DFlashRotaryEmbedding
from verl_speco.models.dflash.draft_attention.cache import cache_bytes
from verl_speco.models.dspark import DSparkConfig
from verl_speco.trainer.draft_training_loop import (
    _standalone_recipe,
    _validate_resume_training_plan,
)


def test_optional_attention_defaults_preserve_resume():
    old = OmegaConf.create({"dflash_num_hidden_layers": 1})
    new = OmegaConf.create(
        {
            **OmegaConf.to_container(old),
            "dspark_target_aware_attn": None,
            "dflash_target_aware_attn": None,
            "dflash2_target_aware_attn": None,
            "domino_target_aware_attn": None,
            "dflash2_sliding_window": None,
            "domino_sliding_window": None,
        }
    )
    saved = {
        "optimizer_step": 2,
        "training_plan": {"recipe": _standalone_recipe(old, None)},
    }
    current = {"recipe": _standalone_recipe(new, None)}
    _validate_resume_training_plan(saved, 2, current)
    # Null fields in intermediate development checkpoints are also compatible.
    intermediate = deepcopy(saved)
    intermediate["training_plan"]["recipe"]["settings"]["dspark_target_aware_attn"] = (
        None
    )
    _validate_resume_training_plan(intermediate, 2, current)
    new.dspark_target_aware_attn = "mla"
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(
            saved, 2, {"recipe": _standalone_recipe(new, None)}
        )


def test_rotary_offset_positions_match_full_reference():
    rotary = DFlashRotaryEmbedding(8, max_position_embeddings=16)
    x = torch.zeros(2, 1, 3, 8)
    positions = torch.tensor([[0, 90, 200], [33, 45, 66]])
    actual = rotary.at_positions(x, positions)
    reference = rotary(x, seq_len=201)
    for value, table in zip(actual, reference, strict=True):
        torch.testing.assert_close(value, table[0, 0, positions].unsqueeze(1))


def test_nested_checkpoint_cache_matches_training_config():
    raw = dict(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        target_layer_ids=[1, 3],
        num_context_layers=2,
        transformer_layer_config=dict(
            kv_lora_rank=8,
            q_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            rope_interleave=True,
        ),
    )
    config = DSparkConfig.from_dspark_dict(raw)
    assert cache_bytes(raw, 32) == cache_bytes(config, 32) == 768
    config.kv_lora_rank = 12
    config.target_layer_ids = [2, 4]
    exported = config.to_dict()
    restored = DSparkConfig.from_dspark_dict(exported)
    assert restored.kv_lora_rank == 12
    assert restored.target_layer_ids == [2, 4]
    assert restored.to_dict()["transformer_layer_config"]["kv_lora_rank"] == 12


def test_window_requires_explicit_enable():
    config = dict(
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=8,
    )
    assert cache_bytes(config, 32) == 2048
    assert cache_bytes(dict(config, use_sliding_window=True), 32) == 512


def test_default_gqa_does_not_validate_target_layer_layout():
    from types import SimpleNamespace
    from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend

    backend = DSparkTrainerBackend(
        OmegaConf.create({"rollout": {"drafter": {"training": {}}}}), None
    )
    target = SimpleNamespace(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=12,
        vocab_size=64,
        head_dim=8,
        layer_types=["custom_attention"],
    )
    assert backend._build_fallback_config(target).draft_attn == "gqa"
    backend.standalone_training = True
    backend.config.rollout.drafter.training.dspark_target_aware_attn = "target"
    with pytest.raises(ValueError, match="layer_types length"):
        backend._build_fallback_config(target)


def test_frozen_gqa_outputs_and_gradients():
    import runpy
    from pathlib import Path
    from verl_speco.models.dflash import DFlashConfig
    from verl_speco.models.dflash.modeling_dflash import DFlashAttention

    legacy = runpy.run_path(str(Path(__file__).with_name("legacy_gqa_reference.py")))
    config = DFlashConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    reference = legacy["DFlashAttention"](config)
    actual = DFlashAttention(config)
    actual.load_state_dict(reference.state_dict(), strict=True)
    hidden = torch.randn(1, 4, 32)
    context = torch.randn(1, 5, 32)
    outputs, grads = [], []
    for attention in (reference, actual):
        h = hidden.clone().requires_grad_()
        c = context.clone().requires_grad_()
        result = attention(h, c, torch.arange(5, 9)[None], torch.arange(5)[None])
        result.square().sum().backward()
        outputs.append(result)
        grads.append((h.grad, c.grad, [p.grad for p in attention.parameters()]))
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0)
