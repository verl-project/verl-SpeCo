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
"""Host-context projection keeps the affine equation and its gradients."""

from __future__ import annotations

import os
from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
from verl_speco.models.dflash.modeling_dflash import (
    _ChunkedLinear,
    _HostChunkedLinear,
)


def _config() -> DFlashConfig:
    return DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=17,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=4,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=16,
        context_projection_chunk_size=2,
    )


def test_host_context_projection_matches_chunked_device_path() -> None:
    torch.manual_seed(991)
    device_path = DFlashDraftModel(_config()).train()
    host_path = deepcopy(device_path)
    host_path.config.context_cpu_offload = True
    features = torch.randn(1, 7, device_path.fc.in_features, dtype=torch.float32)
    expected = device_path.extract_context_feature(features)
    actual = host_path.extract_context_feature(features)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)
    for (device_name, device_param), (host_name, host_param) in zip(
        device_path.named_parameters(),
        host_path.named_parameters(),
        strict=True,
    ):
        assert device_name == host_name
        assert (device_param.grad is None) == (host_param.grad is None), host_name
        if device_param.grad is not None:
            torch.testing.assert_close(
                host_param.grad,
                device_param.grad,
                rtol=0,
                atol=0,
            )


def test_host_context_requires_positive_projection_chunk() -> None:
    config = _config()
    config.context_projection_chunk_size = 0
    config.context_cpu_offload = True
    model = DFlashDraftModel(config)
    features = torch.randn(1, 3, model.fc.in_features)
    with pytest.raises(ValueError, match="positive context_projection_chunk_size"):
        model.extract_context_feature(features)


def test_host_context_config_defaults_off_and_round_trips() -> None:
    config = _config()
    assert config.context_cpu_offload is False
    assert config.context_projection_chunk_size == 2
    config.context_cpu_offload = True
    restored = DFlashConfig.from_dict(config.to_dict())
    assert restored.context_cpu_offload is True
    assert restored.context_projection_chunk_size == 2


@pytest.mark.skipif(
    "SPECO_TEST_NPU" not in os.environ, reason="set SPECO_TEST_NPU to run on Ascend"
)
@pytest.mark.parametrize("grad_enabled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_host_context_projection_matches_on_ascend(grad_enabled, dtype) -> None:
    import torch_npu  # noqa: F401

    device = torch.device(f"npu:{os.environ['SPECO_TEST_NPU']}")
    torch.npu.set_device(device)
    torch.manual_seed(991)
    device_model = DFlashDraftModel(_config()).to(device=device, dtype=dtype)
    host_model = deepcopy(device_model)
    host_model.config.context_cpu_offload = True
    device_model.train(grad_enabled)
    host_model.train(grad_enabled)
    host_input = torch.randn(
        1, 7, device_model.fc.in_features, dtype=dtype, requires_grad=grad_enabled
    )
    device_input = host_input.detach().to(device).requires_grad_(grad_enabled)

    with torch.set_grad_enabled(grad_enabled):
        expected = device_model.extract_context_feature(device_input)
        actual = host_model.extract_context_feature(host_input)
        assert actual.device == device
        assert actual.requires_grad == grad_enabled
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if grad_enabled:
            grad_output = torch.randn_like(expected)
            expected.backward(grad_output)
            actual.backward(grad_output)
            torch.testing.assert_close(
                host_input.grad, device_input.grad.cpu(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                host_model.fc.weight.grad, device_model.fc.weight.grad, rtol=0, atol=0
            )
            torch.testing.assert_close(
                host_model.hidden_norm.weight.grad,
                device_model.hidden_norm.weight.grad,
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("linear_cls", [_ChunkedLinear, _HostChunkedLinear])
def test_chunked_linear_preserves_fp32_bf16_autocast_semantics(linear_cls) -> None:
    torch.manual_seed(1)
    weight_base = torch.randn(16, 8, dtype=torch.float32)
    features_base = torch.randn(1, 7, 8, dtype=torch.float32)
    reference_input = features_base.clone().requires_grad_()
    reference_weight = weight_base.clone().requires_grad_()
    chunked_input = features_base.clone().requires_grad_()
    chunked_weight = weight_base.clone().requires_grad_()

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        reference = F.linear(reference_input, reference_weight)
        chunked = linear_cls.apply(chunked_input, chunked_weight, 2)

    assert reference.dtype == torch.bfloat16
    assert chunked.dtype == reference.dtype
    torch.testing.assert_close(chunked, reference, rtol=0, atol=0)

    grad_output = torch.randn(reference.shape, dtype=torch.float32)
    reference.backward(grad_output)
    chunked.backward(grad_output)
    assert chunked_input.grad.dtype == reference_input.grad.dtype == torch.float32
    assert chunked_weight.grad.dtype == reference_weight.grad.dtype == torch.float32
    torch.testing.assert_close(chunked_input.grad, reference_input.grad, rtol=0, atol=0)
    torch.testing.assert_close(
        chunked_weight.grad, reference_weight.grad, rtol=0, atol=0
    )


@pytest.mark.parametrize("host_offload", [False, True])
def test_fp32_autocast_chunked_context_matches_unckunked(host_offload) -> None:
    torch.manual_seed(991)
    reference_model = DFlashDraftModel(_config()).train()
    chunked_model = deepcopy(reference_model)
    reference_model.context_projection_chunk_size = 0
    chunked_model.config.context_cpu_offload = host_offload
    features = torch.randn(1, 7, reference_model.fc.in_features, dtype=torch.float32)
    reference_input = features.clone().requires_grad_()
    chunked_input = features.clone().requires_grad_()

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        expected = reference_model.extract_context_feature(reference_input)
        actual = chunked_model.extract_context_feature(chunked_input)

    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    grad_output = torch.randn_like(expected)
    expected.backward(grad_output)
    actual.backward(grad_output)
    torch.testing.assert_close(chunked_input.grad, reference_input.grad, rtol=0, atol=0)
    for (reference_name, reference_param), (
        chunked_name,
        chunked_param,
    ) in zip(
        reference_model.named_parameters(),
        chunked_model.named_parameters(),
        strict=True,
    ):
        assert chunked_name == reference_name
        assert (chunked_param.grad is None) == (reference_param.grad is None)
        if reference_param.grad is not None:
            torch.testing.assert_close(
                chunked_param.grad, reference_param.grad, rtol=0, atol=0
            )
