# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for released DSpark configs and HF-backed MLA construction."""

import pytest
import torch

from verl_speco.models.dspark.configuration_dspark import DSparkConfig
from verl_speco.models.dflash.configuration_dflash import DFlashConfig
from verl_speco.models.dflash.draft_attention import get_draft_attention


def checkpoint(**kwargs):
    transformer = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
    )
    transformer.update(kwargs)
    return dict(
        architectures=["Qwen3DSparkModel"], transformer_layer_config=transformer
    )


def test_nested_gqa_sliding_window_survives_import():
    config = DSparkConfig.from_dspark_dict(
        checkpoint(
            sliding_window=128,
            use_sliding_window=True,
            layer_types=["sliding_attention", "full_attention"],
        )
    )
    assert config.sliding_window == 128
    assert config.use_sliding_window is True
    assert config.layer_types == ["sliding_attention", "full_attention"]


@pytest.mark.parametrize("ids", [[2, 10, 20, 30, 37], [0, 1]])
def test_released_auxiliary_layer_ids_round_trip(ids):
    source = checkpoint()
    source["aux_hidden_state_layer_ids"] = ids
    config = DSparkConfig.from_dspark_dict(source)
    assert config.target_layer_ids == ids
    exported = config.to_dict()
    assert exported["aux_hidden_state_layer_ids"] == ids
    assert DSparkConfig.from_dspark_dict(exported).target_layer_ids == ids


def test_conflicting_auxiliary_ids_are_rejected():
    source = checkpoint()
    source.update(aux_hidden_state_layer_ids=[2, 10], target_layer_ids=[1, 9])
    with pytest.raises(ValueError, match="disagree"):
        DSparkConfig.from_dspark_dict(source)


def mla_config(**kwargs):
    options = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        vocab_size=32,
        draft_attn="mla",
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        max_position_embeddings=32,
    )
    options.update(kwargs)
    return DFlashConfig(**options)


def test_mla_still_rejects_sliding_window():
    with pytest.raises(ValueError, match="sliding"):
        mla_config(sliding_window=128)


def test_nested_rope_and_layer_index_reach_hf_attention():
    pytest.importorskip("transformers", minversion="5.10.4")
    config = mla_config(
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 12345.0}
        }
    )
    module = get_draft_attention("mla").build_attention(config, 1)
    assert module.layer_idx == 1
    assert module.config.rope_parameters["rope_theta"] == 12345.0
    assert "full_attention" not in module.config.rope_parameters
    draft = torch.randn(1, 2, 16, requires_grad=True)
    context = torch.randn(1, 3, 16, requires_grad=True)
    result = module(draft, context, torch.tensor([[3, 4]]), torch.tensor([[0, 1, 2]]))
    result.square().mean().backward()
    assert torch.isfinite(draft.grad).all()
    assert torch.isfinite(context.grad).all()


def test_missing_nested_rope_type_is_rejected():
    pytest.importorskip("transformers", minversion="5.10.4")
    config = mla_config(
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 12345.0}
        }
    )
    with pytest.raises(ValueError, match="Missing MLA rope_parameters"):
        get_draft_attention("mla").build_attention(config, 0)


def test_null_rope_type_target_initialization_and_lr_round_trip(tmp_path):
    from omegaconf import OmegaConf
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from verl_speco.backends.target_init import initialize_from_target
    from verl_speco.backends.optimizers import build_drafter_optimizer
    from verl_speco.models.dflash import DFlashDraftModel

    teacher = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
            rope_theta=10000.0,
        )
    )
    save_file(teacher.state_dict(), tmp_path / "model.safetensors")
    config = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        mask_token_id=31,
        rope_theta=10000.0,
        target_hidden_size=16,
        target_num_hidden_layers=2,
        num_context_layers=1,
        target_layer_ids=[0],
    )
    model = DFlashDraftModel(config)
    teacher.config.rope_parameters = {"rope_type": None, "rope_theta": 10000.0}
    report = initialize_from_target(
        model, teacher.config, str(tmp_path), {"enabled": True, "lr_scale": 0.2}
    )
    for row in report["tensors"]:
        assert torch.equal(
            model.get_parameter(row["destination"]),
            teacher.get_parameter(row["source"]),
        )
    training = OmegaConf.create({"lr": 0.001, "target_init": {"lr_scale": 0.2}})
    optimizer = build_drafter_optimizer(model, training)
    assert {g["lr"] for g in optimizer.param_groups} == {0.001, 0.0002}
    saved = tmp_path / "draft"
    model.save_pretrained(saved)
    loaded = DFlashDraftModel(DFlashConfig.from_dflash_pretrained(str(saved)))
    loaded.load_state_dict(load_file(saved / "model.safetensors"), strict=True)
    assert loaded.config.target_init_manifest == report
    assert all(
        torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items()
    )


@pytest.mark.parametrize(
    "timeout", [True, False, 0, -1, float("inf"), float("nan"), "30"]
)
def test_invalid_worker_timeout_rejected_before_engine_import(timeout):
    # The runtime imports Linux-only engine packages. Execute its actual method
    # in isolation to verify rejection before any engine import or worker IO.
    import ast
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[2] / "verl_speco/integration/vllm_runtime.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "prepare_mla_weights_from_ipc"
    )
    namespace = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    with pytest.raises(ValueError, match="timeout"):
        namespace[method.name](None, revision=1, timeout_s=timeout)


def test_loss_chunking_is_opt_in():
    from pathlib import Path
    from omegaconf import OmegaConf

    path = Path(__file__).resolve().parents[2] / "verl_speco/config/speco_base.yaml"
    config = OmegaConf.load(path)
    assert config.actor_rollout_ref.rollout.drafter.training.dspark_loss_chunk_size == 0


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"model_type": "deepseek_v2"}, False),
        (
            {"model_type": "deepseek_v2", "architectures": ["DeepseekV2ForCausalLM"]},
            False,
        ),
        ({"model_type": "glm5_dspark"}, True),
        ({"model_type": "deepseek_v2", "draft_attn": "mla"}, True),
        ({"model_type": "deepseek_v2", "architectures": ["Glm5DSparkModel"]}, True),
        ({"model_type": "dflash", "draft_attn": "mla"}, False),
    ],
)
def test_mla_runtime_requires_explicit_draft_identity(fields, expected):
    import ast
    from pathlib import Path
    from typing import Any
    from verl_speco.draft_attention_runtime import MLA_DSPARK

    path = (
        Path(__file__).resolve().parents[2] / "verl_speco/integration/vllm_runtime.py"
    )
    source = ast.parse(path.read_text(encoding="utf-8"))
    names = {"_get_nested", "_is_dflash_mla", "_is_mla_dspark"}
    nodes = [
        n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    namespace = {"Any": Any, "MLA_DSPARK": MLA_DSPARK}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    if fields.get("architectures") == ["Glm5DSparkModel"]:
        fields = dict(fields, architectures=[MLA_DSPARK.architecture])
    assert namespace["_is_mla_dspark"](fields) is expected


def test_explicit_null_mla_rope_theta_uses_config_default():
    pytest.importorskip("transformers", minversion="5.10.4")
    config = mla_config(
        rope_theta=12345.0, rope_parameters={"rope_type": "default", "rope_theta": None}
    )
    module = get_draft_attention("mla").build_attention(config, 0)
    assert module.config.rope_parameters["rope_theta"] == 12345.0
