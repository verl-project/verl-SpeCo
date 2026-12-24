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

"""Decoder layer checkpoint routing and forward/backward equivalence."""

import os
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend
from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
from verl_speco.models.dflash import DFlashDraftModel
from verl_speco.models.dflash2 import DFlash2DraftModel
from verl_speco.models.domino import DominoDraftModel
from verl_speco.models.dspark import DSparkDraftModel


def _draft(model_type=DFlashDraftModel):
    kwargs = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=16,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    if model_type is DFlash2DraftModel:
        kwargs.update(block_size=4, conv_group_size=4, selector_rank=4)
    return model_type(model_type.config_class(**kwargs))


def _inputs(device, dtype, *, context_grad=True):
    context = torch.randn(
        (1, 12, 16), device=device, dtype=dtype, requires_grad=context_grad
    )
    mask = torch.ones((1, 1, 8, 20), device=device, dtype=torch.bool)
    other_mask = mask.clone()
    other_mask[..., 0] = False
    return {
        "draft_input_ids": None,
        "context_feature": context,
        "draft_position_ids": torch.arange(4, 12, device=device).unsqueeze(0),
        "context_position_ids": torch.arange(12, device=device).unsqueeze(0),
        "dense_attention_mask": [mask, other_mask],
        "noise_embedding": torch.randn((1, 8, 16), device=device, dtype=dtype),
    }


@pytest.fixture(params=("cpu", "npu") if os.environ.get("SPECO_TEST_NPU") else ("cpu",))
def replay_device(request):
    if request.param == "cpu":
        return torch.device("cpu"), torch.float32
    import torch_npu  # noqa: F401

    assert torch.npu.is_available(), "SPECO_TEST_NPU requires a working NPU"
    device = torch.device(f"npu:{os.environ['SPECO_TEST_NPU']}")
    torch.npu.set_device(device)
    return device, torch.bfloat16


def _flex_draft():
    config = DFlashDraftModel.config_class(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=64,
        target_layer_ids=[1, 3],
        mask_token_id=63,
        max_position_embeddings=64,
    )
    return DFlashDraftModel(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Triton")
@pytest.mark.parametrize("context_grad", [False, True])
def test_checkpoint_matches_flex_attention_on_cuda(context_grad):
    from torch.nn.attention.flex_attention import create_block_mask

    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(17)
    plain = _flex_draft().train()
    replay = deepcopy(plain)
    plain.to(device=device, dtype=dtype)
    replay.to(device=device, dtype=dtype)
    replay.gradient_checkpointing_enable()

    def _flex_inputs():
        context = torch.randn((1, 12, 64), device=device, dtype=dtype)
        context.requires_grad_(context_grad)
        block_mask = create_block_mask(
            lambda b, h, q_idx, kv_idx: (kv_idx < 12) | ((kv_idx - 12) <= q_idx),
            B=1,
            H=None,
            Q_LEN=8,
            KV_LEN=20,
            device=device,
        )
        return {
            "draft_input_ids": None,
            "context_feature": context,
            "draft_position_ids": torch.arange(4, 12, device=device).unsqueeze(0),
            "context_position_ids": torch.arange(12, device=device).unsqueeze(0),
            "block_mask": block_mask,
            "noise_embedding": torch.randn((1, 8, 64), device=device, dtype=dtype),
        }

    plain_input = _flex_inputs()
    replay_input = {
        **plain_input,
        "context_feature": plain_input["context_feature"].detach().clone(),
    }
    replay_input["context_feature"].requires_grad_(context_grad)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        expected = plain(**plain_input)
        actual = replay(**replay_input)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)
    torch.testing.assert_close(
        replay_input["context_feature"].grad,
        plain_input["context_feature"].grad,
        rtol=2e-2,
        atol=2e-2,
    )
    expected_parameters = dict(plain.named_parameters())
    for name, parameter in replay.named_parameters():
        torch.testing.assert_close(
            parameter.grad,
            expected_parameters[name].grad,
            rtol=2e-2,
            atol=2e-2,
            msg=lambda msg: f"{name}: {msg}",
        )


@pytest.mark.parametrize(
    "model_type",
    [DFlashDraftModel, DFlash2DraftModel, DSparkDraftModel, DominoDraftModel],
)
@pytest.mark.parametrize("context_grad", [False, True])
def test_checkpoint_matches_forward_and_backward(
    replay_device, model_type, context_grad
):
    device, dtype = replay_device
    torch.manual_seed(17)
    plain = _draft(model_type).train()
    replay = deepcopy(plain)
    plain.to(device=device, dtype=dtype)
    replay.to(device=device, dtype=dtype)
    replay.gradient_checkpointing_enable()
    plain_input = _inputs(device, dtype, context_grad=context_grad)
    replay_context = plain_input["context_feature"].detach().clone()
    replay_context.requires_grad_(context_grad)
    replay_input = {**plain_input, "context_feature": replay_context}
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
    ):
        expected = plain(**plain_input)
        actual = replay(**replay_input)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)
    torch.testing.assert_close(
        replay_context.grad, plain_input["context_feature"].grad, rtol=0, atol=0
    )
    expected_parameters = dict(plain.named_parameters())
    for name, parameter in replay.named_parameters():
        torch.testing.assert_close(
            parameter.grad,
            expected_parameters[name].grad,
            rtol=0,
            atol=0,
            msg=lambda msg: f"{name}: {msg}",
        )


def test_checkpoint_only_runs_during_gradient_enabled_training():
    model = _draft()
    assert not model.is_gradient_checkpointing
    data = _inputs(torch.device("cpu"), torch.float32)
    with patch(
        "verl_speco.models.dflash.modeling_dflash.checkpoint", wraps=checkpoint
    ) as run:
        model(**data)
        run.assert_not_called()
        model.gradient_checkpointing_enable()
        assert model.is_gradient_checkpointing
        model.train()
        model(**data).sum().backward()
        assert run.call_count == len(model.layers)
        assert all(call.kwargs["use_reentrant"] is False for call in run.call_args_list)
        run.reset_mock()
        with torch.no_grad():
            model(**data)
        model.eval()
        model(**data)
        model.train()
        model.gradient_checkpointing_disable()
        model(**data)
        assert not model.is_gradient_checkpointing
        run.assert_not_called()


def test_checkpoint_rejects_unsupported_options():
    model = _draft()
    with pytest.raises(ValueError, match="use_reentrant=False"):
        model.gradient_checkpointing_enable({"use_reentrant": True})
    with pytest.raises(ValueError, match="extra checkpoint kwargs"):
        model.gradient_checkpointing_enable({"preserve_rng_state": False})
    with pytest.raises(ValueError, match="every_n_layers or offload"):
        model.gradient_checkpointing_enable(every_n_layers=2)
    with pytest.raises(ValueError, match="every_n_layers or offload"):
        model.gradient_checkpointing_enable(offload=True)


@pytest.mark.parametrize(
    ("backend_type", "model_type"),
    [
        (DFlashTrainerBackend, DFlashDraftModel),
        (DFlash2TrainerBackend, DFlash2DraftModel),
        (DSparkTrainerBackend, DSparkDraftModel),
        (DominoTrainerBackend, DominoDraftModel),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_backend_configures_decoder_checkpoint(
    monkeypatch, tmp_path, backend_type, model_type, enabled
):
    draft_config = _draft(model_type).config
    config = OmegaConf.create(
        {
            "model": {"path": str(tmp_path)},
            "rollout": {
                "drafter": {
                    "model_path": str(tmp_path),
                    "training": {"enable_drafter_gradient_checkpointing": enabled},
                }
            },
        }
    )
    backend = backend_type(config, SimpleNamespace())
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: SimpleNamespace())
    monkeypatch.setattr(backend, "_build_fallback_config", lambda _: draft_config)
    monkeypatch.setattr(
        backend, "_normalize_dflash_config", lambda draft_config, *args: draft_config
    )
    monkeypatch.setattr(backend, "_build_target_lm_head", lambda *args: None)
    monkeypatch.setattr(DFlashDraftModel, "load_embedding", lambda *args: None)
    training_model, *_ = backend.build_model()
    assert training_model.draft_model.is_gradient_checkpointing is enabled


def test_dsv4_keeps_its_own_decoder_checkpoint_setting():
    pytest.importorskip("safetensors.torch")
    from tests.unit.test_dsv4_dspark_weights import _tiny_dsv4_model

    model = _tiny_dsv4_model()
    with pytest.raises(ValueError, match="separate decoder"):
        model.gradient_checkpointing_enable()
    assert not model.is_gradient_checkpointing
