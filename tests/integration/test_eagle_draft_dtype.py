# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""EAGLE drafts load in fp32, whatever type their config.json names."""

import pytest
from omegaconf import OmegaConf

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaForCausalLM

from verl_speco.backends.factory import build_trainer_backend
from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3
from verl_speco.models.eagle1 import LlamaForCausalLMEagle1
from verl_speco.models.peagle import LlamaForCausalLMPeagle

SIZES = {
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "vocab_size": 32,
}


@pytest.mark.parametrize(
    "algorithm,draft_cls",
    [
        ("EAGLE1", LlamaForCausalLMEagle1),
        ("EAGLE3", LlamaForCausalLMEagle3),
        ("PEAGLE", LlamaForCausalLMPeagle),
    ],
)
def test_bf16_config(tmp_path, algorithm, draft_cls):
    target = LlamaForCausalLM(LlamaConfig(**SIZES)).bfloat16()
    target.save_pretrained(tmp_path / "target")
    draft = draft_cls(draft_cls.config_class(**SIZES)).half()
    draft.save_pretrained(tmp_path / "draft")
    draft.config.torch_dtype = torch.bfloat16
    draft.config.save_pretrained(tmp_path / "draft")
    drafter = {
        "speculative_algorithm": algorithm,
        "model_path": str(tmp_path / "draft"),
        "training": {},
    }
    config = OmegaConf.create(
        {
            "model": {"path": str(tmp_path / "target")},
            "rollout": {"drafter": drafter},
        }
    )
    model, _ = build_trainer_backend(config, target.config).build_model()
    assert {weight.dtype for weight in model.parameters()} == {torch.float32}
    trained = getattr(model, "draft_model", model)
    assert torch.equal(trained.fc.weight, draft.fc.weight.float())
