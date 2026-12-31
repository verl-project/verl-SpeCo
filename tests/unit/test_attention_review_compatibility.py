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


@pytest.mark.parametrize("target_ids", [[1, 9], [2, 10]])
def test_decoder_and_legacy_auxiliary_ids_round_trip(target_ids):
    source = checkpoint()
    source.update(aux_hidden_state_layer_ids=[2, 10], target_layer_ids=target_ids)
    config = DSparkConfig.from_dspark_dict(source)
    exported = config.to_dict()
    assert exported["aux_hidden_state_layer_ids"] == [2, 10]
    assert exported["target_layer_ids"] == target_ids
    assert DSparkConfig.from_dspark_dict(exported).target_layer_ids == target_ids


def test_conflicting_auxiliary_ids_are_rejected():
    source = checkpoint()
    source.update(aux_hidden_state_layer_ids=[2, 11], target_layer_ids=[1, 9])
    with pytest.raises(ValueError, match="do not match"):
        DSparkConfig.from_dspark_dict(source)


def _standalone_config_exporter():
    """Run the real exporter and JSON writer without importing the verl trainer stack."""
    import ast
    import json
    import logging
    import os
    from copy import deepcopy
    from pathlib import Path
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[2]
    path = root / "verl_speco/trainer/draft_training_loop.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "_ensure_dict_child",
        "_load_source_drafter_config",
        "_fill_if_missing",
        "_VARIANT_RUNTIME_ALIASES",
        "_STANDALONE_TRAINING_LAYER_KEYS",
        "_standalone_training_layer_ids",
        "_source_vllm_aux_layer_ids",
        "_rewrite_standalone_block_runtime_config",
    }
    nodes = [
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        )
    ]
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            nodes.append(node)
    base = root / "verl_speco/trainer/base_trainer.py"
    writer = next(
        node
        for node in ast.walk(ast.parse(base.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == "_atomic_json_dump"
    )
    writer.decorator_list = []
    nodes.append(writer)
    namespace = dict(
        json=json, os=os, deepcopy=deepcopy, logger=logging.getLogger(__name__)
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(path),
            "exec",
        ),
        namespace,
    )
    namespace["DrafterBaseTrainer"] = SimpleNamespace(
        _atomic_json_dump=namespace["_atomic_json_dump"]
    )
    return namespace["_rewrite_standalone_block_runtime_config"]


@pytest.mark.parametrize("explicit_target_ids", [False, True])
def test_dspark_load_standalone_export_reload(tmp_path, explicit_target_ids):
    import json
    from types import SimpleNamespace
    from safetensors.torch import load_file
    from verl_speco.models.dspark import DSparkDraftModel

    source_dir = tmp_path / "source"
    output_dir = tmp_path / "exported"
    source_dir.mkdir()
    source = DSparkConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        num_target_layers=12,
        target_num_hidden_layers=12,
        num_context_layers=2,
        target_hidden_size=16,
        mask_token_id=31,
    ).to_dict()
    source.update(
        model_type="qwen3",
        architectures=["Qwen3DSparkModel"],
        aux_hidden_state_layer_ids=[2, 10],
        source_only_field={"preserved": True},
    )
    source.pop("target_layer_ids", None)
    if explicit_target_ids:
        source["target_layer_ids"] = [1, 9]
    (source_dir / "config.json").write_text(json.dumps(source), encoding="utf-8")
    initial = DSparkDraftModel(DSparkConfig.from_dspark_pretrained(str(source_dir)))
    initial.save_pretrained(source_dir)

    loaded_config = DSparkConfig.from_dspark_pretrained(str(source_dir))
    loaded = DSparkDraftModel(loaded_config)
    loaded.load_state_dict(
        load_file(str(source_dir / "model.safetensors")), strict=True
    )
    loaded.save_pretrained(output_dir)
    assert loaded_config.to_dict()["model_type"] == "qwen3"
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={
                        "dspark_target_layer_ids": [1, 9],
                        "export_platform": "vllm",
                    },
                )
            )
        ),
    )
    _standalone_config_exporter()(trainer, str(output_dir))
    exported = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert exported["model_type"] == "qwen3"
    assert exported["source_only_field"] == {"preserved": True}
    assert exported["target_layer_ids"] == [1, 9]
    assert exported["aux_hidden_state_layer_ids"] == [2, 10]
    assert exported["eagle_aux_hidden_state_layer_ids"] == [2, 10]
    for child in ("dflash_config", "dspark_config"):
        assert exported[child]["target_layer_ids"] == [1, 9]
    sidecar = json.loads(
        (output_dir / "speco_training_config.json").read_text(encoding="utf-8")
    )
    assert DSparkConfig.from_dspark_dict(sidecar).target_layer_ids == [1, 9]
    reloaded_config = DSparkConfig.from_dspark_pretrained(str(output_dir))
    assert reloaded_config.target_layer_ids == [1, 9]
    assert reloaded_config.to_dict()["aux_hidden_state_layer_ids"] == [2, 10]
    reloaded = DSparkDraftModel(reloaded_config)
    reloaded.load_state_dict(
        load_file(str(output_dir / "model.safetensors")), strict=True
    )
    for key, weight in loaded.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], weight, rtol=0, atol=0)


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


def test_mla_serialization_still_converts_source_identity():
    from verl_speco.draft_attention_runtime import MLA_DSPARK

    source = mla_config().to_dict()
    source["model_type"] = "qwen3"
    config = DSparkConfig.from_dspark_dict(source)
    exported = config.to_dict()
    assert exported["model_type"] == "dspark"
    assert exported["architectures"] == [MLA_DSPARK.architecture]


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


@pytest.mark.parametrize("query_rank", ["missing", None, 8])
def test_mla_query_projection_optional_rank_forward_backward(query_rank):
    config = mla_config(q_lora_rank=None if query_rank == "missing" else query_rank)
    if query_rank == "missing":
        del config.q_lora_rank
    kind = get_draft_attention("mla")
    kind.validate(config)
    module = kind.build_attention(config, 0)
    assert hasattr(module, "q_proj") == (query_rank != 8)
    draft = torch.randn(1, 2, 16, requires_grad=True)
    context = torch.randn(1, 3, 16, requires_grad=True)
    output = module(draft, context, torch.tensor([[3, 4]]), torch.tensor([[0, 1, 2]]))
    assert torch.isfinite(output).all()
    output.square().mean().backward()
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
