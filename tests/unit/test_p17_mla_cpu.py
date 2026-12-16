# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""P1.7 CPU coverage of actual DSpark MLA training and checkpoint round trips."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from transformers import AutoConfig

from mla_test_utils import make_mla_training_model, mla_training_inputs, wrap_mla_draft
from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.trainer.draft_training_loop import (
    _rewrite_standalone_block_runtime_config,
)


def _step(model, optimizer, scheduler, inputs):
    optimizer.zero_grad(set_to_none=True)
    result = model(**inputs)
    loss, diagnostics = result[0], result[5]
    assert torch.isfinite(loss) and loss.item() > 0
    assert diagnostics["ce_weighted_token_count"] > 0
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients and all(
        g is not None and torch.isfinite(g).all() for g in gradients
    )
    optimizer.step()
    scheduler.step()
    return loss.detach()


@pytest.mark.parametrize("shape", ["tiny", "glm_rope", "glm_zero_rope"])
def test_mla_training_resume_and_serving_export(tmp_path, shape):
    torch.manual_seed(73)
    backend = DSparkTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "model_path": None,
                        "training": {"export_platform": "vllm_ascend"},
                    }
                }
            }
        ),
        None,
    )
    model = make_mla_training_model(shape)
    inputs = mla_training_inputs()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    initial = deepcopy(model.draft_model.layers[0].self_attn.o_proj.weight.detach())
    for _ in range(2):
        _step(model, optimizer, scheduler, inputs)
    assert not torch.equal(initial, model.draft_model.layers[0].self_attn.o_proj.weight)

    training = tmp_path / "training"
    model.draft_model.save_pretrained(training)
    torch.save(
        dict(
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=torch.get_rng_state(),
        ),
        training / "test_training_state.pt",
    )
    # Compare the very next update to an uninterrupted run, including stochastic anchors.
    expected_loss = _step(model, optimizer, scheduler, inputs)
    draft = DSparkDraftModel(DSparkConfig.from_dspark_pretrained(training))
    draft.load_state_dict(backend._load_draft_state_dict(str(training)), strict=True)
    restored = wrap_mla_draft(draft)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(
        restored_optimizer, step_size=1, gamma=0.9
    )
    saved = torch.load(training / "test_training_state.pt", weights_only=True)
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_scheduler.load_state_dict(saved["scheduler"])
    torch.set_rng_state(saved["rng"])
    actual_loss = _step(restored, restored_optimizer, restored_scheduler, inputs)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(
        restored.state_dict(), model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        restored_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0
    )
    assert restored_scheduler.state_dict() == scheduler.state_dict()

    serving = tmp_path / "serving"
    state = backend.pretrained_export_weights(draft.config, draft.state_dict())
    assert state["context_proj.weight"].shape == draft.fc.weight.shape
    assert state["context_norm.weight"].shape == draft.hidden_norm.weight.shape
    draft.save_pretrained(serving, state_dict=state)
    _rewrite_standalone_block_runtime_config(
        SimpleNamespace(config=backend.config, backend=backend), str(serving)
    )
    config = AutoConfig.from_pretrained(serving, local_files_only=True)
    assert config.architectures == ["Glm5DSparkForCausalLM"]
    assert config.qk_rope_head_dim == (4 if shape == "tiny" else 64)
    exported = json.loads((serving / "config.json").read_text(encoding="utf-8"))
    assert exported["block_size"] == restored.block_size == 2
    assert exported["enable_confidence_head"] is True
    assert exported["target_layer_ids"] == [1]
    assert exported["eagle_aux_hidden_state_layer_ids"] == [2]
    reloaded = DSparkDraftModel(DSparkConfig.from_dspark_pretrained(serving))
    reloaded.load_state_dict(
        backend._normalize_draft_state_dict(
            backend._load_draft_state_dict(str(serving))
        ),
        strict=True,
    )
    final = wrap_mla_draft(reloaded)
    rng = torch.get_rng_state()
    expected = restored(**inputs)
    torch.set_rng_state(rng)
    actual = final(**inputs)
    torch.testing.assert_close(actual[:5], expected[:5], rtol=0, atol=0)
