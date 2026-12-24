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
import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("verl")
from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend
from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
from verl_speco.draft_attention_runtime import (
    UnsupportedDraftRuntime,
    MLA_DSPARK,
    RuntimeBinding,
)
from verl_speco.integration import vllm_runtime
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.trainer.draft_training_loop import (
    _finalize_standalone_checkpoint_files,
    _rewrite_standalone_block_runtime_config,
)


def backend(cls=DSparkTrainerBackend, **training):
    cfg = OmegaConf.create(
        {
            "rollout": {
                "name": "vllm",
                "drafter": {"model_path": None, "training": training},
            }
        }
    )
    b = cls(cfg, None)
    b.standalone_training = True
    return b


def target(**kwargs):
    return SimpleNamespace(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=12,
        vocab_size=64,
        max_position_embeddings=64,
        head_dim=8,
        **kwargs,
    )


def glm():
    return target(
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
    )


@pytest.mark.parametrize(
    "cls",
    [
        DFlashTrainerBackend,
        DSparkTrainerBackend,
        DominoTrainerBackend,
        DFlash2TrainerBackend,
    ],
)
def test_fallback_and_per_model_options(cls):
    b = backend(cls, dflash_target_aware_attn="target", dflash_sliding_window=128)
    b.config.rollout.drafter.training[b.model_type + "_sliding_window"] = 32
    cfg = b._build_fallback_config(target())
    assert cfg.draft_attn == "gqa"
    assert cfg.sliding_window == 32
    assert cfg.layer_types == ["sliding_attention"] * cfg.num_hidden_layers
    if cls in (DFlashTrainerBackend, DSparkTrainerBackend):
        with pytest.raises(ValueError, match="sliding_window"):
            b._build_fallback_config(glm())
    else:
        with pytest.raises(ValueError, match=b.model_type):
            b._build_fallback_config(glm())


def test_dspark_precedence_and_checkpoint_warning(caplog):
    b = backend(dflash_target_aware_attn="mla", dspark_target_aware_attn="target")
    assert b._build_fallback_config(target()).draft_attn == "gqa"
    assert b._build_fallback_config(glm()).draft_attn == "mla"
    b._warn_checkpoint_attention("existing")
    assert "Ignoring" in caplog.text and "target_aware_attn" in caplog.text


def test_export_and_reload(tmp_path, monkeypatch):
    b = backend(dflash_target_aware_attn="target", export_platform="vllm_ascend")
    cfg = b._build_fallback_config(glm())
    model = DSparkDraftModel(cfg)
    state = b.pretrained_export_weights(cfg, model.state_dict())
    assert "context_proj.weight" in state and "context_norm.weight" in state
    model.save_pretrained(tmp_path, state_dict=state)
    trainer = SimpleNamespace(config=b.config, backend=b)
    _rewrite_standalone_block_runtime_config(trainer, str(tmp_path))
    exported = json.loads((tmp_path / "config.json").read_text())
    assert exported["architectures"] == [MLA_DSPARK.architecture]
    assert exported["model_type"] == MLA_DSPARK.model_type
    assert exported["kv_lora_rank"] == 8
    from transformers import AutoConfig

    serving = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    assert serving.architectures == [MLA_DSPARK.architecture]
    assert serving.hidden_act == "silu"
    assert serving.kv_lora_rank == cfg.kv_lora_rank
    assert serving.qk_rope_head_dim == cfg.qk_rope_head_dim
    restored = DSparkDraftModel(DSparkConfig.from_dspark_pretrained(tmp_path))
    restored.load_state_dict(
        b._normalize_draft_state_dict(b._load_draft_state_dict(str(tmp_path))),
        strict=True,
    )
    torch.testing.assert_close(model.state_dict(), restored.state_dict())
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: True)
    monkeypatch.setattr(RuntimeBinding, "probe", lambda self: None)
    vllm_runtime._validate_vllm_dflash_drafter_config(tmp_path, "DSPARK", exported)
    exported["architectures"] = ["Qwen3DSparkModel"]
    with pytest.raises(UnsupportedDraftRuntime, match="Glm5DSpark"):
        vllm_runtime._validate_vllm_dflash_drafter_config(tmp_path, "DSPARK", exported)


def test_export_failure_preserves_training_checkpoint(tmp_path, caplog):
    b = backend(dspark_target_aware_attn="target", export_platform="vllm")
    cfg = b._build_fallback_config(glm())
    b.standalone_training = True
    b._check_draft_runtime(cfg, glm())
    assert "Training only" in caplog.text
    model = DSparkDraftModel(cfg)
    state = b.pretrained_export_weights(cfg, model.state_dict())
    assert "fc.weight" in state
    model.save_pretrained(tmp_path, state_dict=state)
    before = (tmp_path / "config.json").read_bytes()
    (tmp_path / "metadata.json").write_text('{"complete":false}')
    _finalize_standalone_checkpoint_files(
        SimpleNamespace(config=b.config, backend=b),
        str(tmp_path),
        consumed_snapshot=None,
        step=2,
        input_path=None,
    )
    assert (tmp_path / "config.json").read_bytes() == before
    assert json.loads((tmp_path / "metadata.json").read_text())["complete"] is True
    assert (
        json.loads((tmp_path / "runtime_export.json").read_text())["status"]
        == "training_only"
    )


def test_cotrain_uses_local_platform(monkeypatch):
    b = backend(dspark_target_aware_attn="target", export_platform="vllm_ascend")
    cfg = b._build_fallback_config(glm())
    b.standalone_training = False
    monkeypatch.setattr(
        "verl_speco.draft_attention_runtime.resolve_export_platform", lambda _: "vllm"
    )
    with pytest.raises(UnsupportedDraftRuntime, match="No vllm binding"):
        b._check_draft_runtime(cfg, glm())


def test_noncausal_window_export(tmp_path):
    b = backend(dflash_sliding_window=32)
    cfg = b._build_fallback_config(target())
    cfg.save_pretrained(tmp_path)
    _rewrite_standalone_block_runtime_config(
        SimpleNamespace(config=b.config, backend=b), str(tmp_path)
    )
    assert json.loads((tmp_path / "config.json").read_text())["is_causal"] is False


def test_build_model_from_scratch_then_reload_ignores_switch(tmp_path, caplog):
    from safetensors.torch import save_file

    b = backend(dspark_target_aware_attn="target", export_platform="vllm_ascend")
    b.standalone_training = True
    b.target_model_config = glm()
    b.config.model = {"path": str(tmp_path)}
    b._initial_target_lm_head_shape = (64, 32)
    embedding = torch.randn(64, 32)
    save_file({"model.embed_tokens.weight": embedding}, tmp_path / "model.safetensors")
    model = b.build_model()[0].draft_model
    assert model.config.draft_attn == "mla"
    assert not model.embed_tokens.weight.requires_grad
    torch.testing.assert_close(model.embed_tokens.weight, embedding)
    folder = tmp_path / "draft"
    model.save_pretrained(folder)
    b.config.rollout.drafter.model_path = str(folder)
    b.config.rollout.drafter.training.dspark_target_aware_attn = "invalid"
    reloaded = b.build_model()[0].draft_model
    assert "Ignoring" in caplog.text
    torch.testing.assert_close(reloaded.state_dict(), model.state_dict())


def test_cotrain_checks_module_and_logs_tp_cost(monkeypatch, caplog):
    b = backend(dspark_target_aware_attn="mla")
    b.config.rollout.tensor_model_parallel_size = 4
    cfg = b._build_fallback_config(target())
    b.standalone_training = False
    monkeypatch.setattr(
        "verl_speco.draft_attention_runtime.resolve_export_platform",
        lambda _: "vllm_ascend",
    )
    monkeypatch.setattr(
        "verl_speco.draft_attention_runtime.import_module", lambda _: SimpleNamespace()
    )
    with pytest.raises(UnsupportedDraftRuntime, match="Missing draft implementation"):
        b._check_draft_runtime(cfg, target())
    monkeypatch.setattr(
        "verl_speco.draft_attention_runtime.import_module",
        lambda _: SimpleNamespace(Glm5DSparkForCausalLM=object),
    )
    with pytest.raises(UnsupportedDraftRuntime, match="online weight updates"):
        b._check_draft_runtime(cfg, target())
    assert "MLA=1152 > GQA=32" in caplog.text


def test_vllm_alias_keeps_mla_separate(monkeypatch):
    import sys

    class Eagle:
        def __init__(self, **kwargs):
            self.markov_head_type = "vanilla"
            self.draft_attn = kwargs["draft_attn"]
            self.architectures = ["DFlashDraftModel"]

    monkeypatch.setitem(
        sys.modules,
        "vllm.transformers_utils.configs.eagle",
        SimpleNamespace(EAGLEConfig=Eagle),
    )
    monkeypatch.setattr(vllm_runtime, "_VLLM_DFLASH_CONFIG_ALIASES_PATCHED", False)
    assert vllm_runtime.patch_vllm_dflash_config_aliases()
    assert Eagle(method="dflash", draft_attn="mla").architectures == [
        MLA_DSPARK.architecture
    ]
    assert Eagle(method="dflash", draft_attn="gqa").architectures == [
        "DFlashDraftModel"
    ]
