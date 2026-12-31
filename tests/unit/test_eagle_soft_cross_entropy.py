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
"""Check masked distillation with soft probabilities and invalid positions."""

import os

import pytest


@pytest.mark.parametrize("device_name", ["cpu", "npu"])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("enabled", [True, False])
def test_soft_cross_entropy_mask_preserves_loss_and_gradients(
    device_name, dtype_name, enabled
):
    import torch
    from torch.nn.functional import log_softmax

    from verl_speco.backends.eagle3_trainer_backend import _masked_soft_cross_entropy

    if device_name == "npu":
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            pytest.skip("Ascend NPU is not available")
        device = f"npu:{os.environ.get('SPECO_TEST_NPU', '0')}"
        torch.npu.set_device(device)
    else:
        device = "cpu"
    dtype = getattr(torch, dtype_name)
    logits = torch.tensor(
        [
            [1, 2, 4],
            [0.5, -1, 2],
            [0, float("nan"), 1],
            [1, 2, 3],
            [1, 2, 3],
            [1, 2, 3],
            [3, 2, 1],
            [float("inf"), 2, 1],
        ],
        device=device,
        dtype=dtype,
        requires_grad=True,
    ).view(2, 4, 3)
    target = torch.tensor(
        [
            [0.25, 0.5, 0.25],
            [0.5, 0.375, 0.25],
            [0.5, 0.25, 0.25],
            [0.25, float("inf"), 0.5],
            [0, 0, 0],
            [0.5, 0.25, 0.25],
            [0.5, 0.25, 0.25],
            [0.5, 0.25, 0.25],
        ],
        device=device,
        dtype=dtype,
        requires_grad=True,
    ).view(2, 4, 3)
    mask = torch.tensor([[1.0, 0.5, 1.0, 1.0], [1.0, 0.0, -1.0, 0.0]], device=device)
    if not enabled:
        mask.zero_()
    expected_valid = torch.zeros_like(mask, dtype=torch.bool)
    expected_valid[0, :2] = enabled
    actual, valid = _masked_soft_cross_entropy(logits, target, mask)
    torch.testing.assert_close(valid, expected_valid)
    torch.testing.assert_close(actual[~valid], torch.zeros_like(actual[~valid]))
    actual_grads = torch.autograd.grad((actual * mask).sum(), (logits, target))
    for grad in actual_grads:
        torch.testing.assert_close(grad[~valid], torch.zeros_like(grad[~valid]))
    if enabled:
        ref_logits = logits[valid].detach().requires_grad_()
        ref_target = target[valid].detach().requires_grad_()
        expected = -(ref_target.float() * log_softmax(ref_logits.float(), dim=-1)).sum(
            -1
        )
        expected_grads = torch.autograd.grad(
            (expected * mask[valid]).sum(), (ref_logits, ref_target)
        )
        torch.testing.assert_close(actual[valid], expected, rtol=0, atol=0)
        for actual_grad, expected_grad in zip(
            actual_grads, expected_grads, strict=True
        ):
            torch.testing.assert_close(
                actual_grad[valid], expected_grad, rtol=0, atol=0
            )


@pytest.mark.parametrize("device_name", ["cpu", "npu"])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("all_masked", [False, True])
def test_blockwise_soft_cross_entropy_matches_dense(
    device_name, dtype_name, all_masked, monkeypatch
):
    import torch

    from verl_speco.backends.eagle3_trainer_backend import _masked_soft_cross_entropy
    from verl_speco.ops.eagle_soft_cross_entropy import (
        EAGLE_SOFT_CE_BLOCK_ROWS,
        BlockwiseSoftCrossEntropy,
    )

    if device_name == "npu":
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            pytest.skip("Ascend NPU is not available")
        device = f"npu:{os.environ.get('SPECO_TEST_NPU', '0')}"
        torch.npu.set_device(device)
    else:
        device = "cpu"
    dtype = getattr(torch, dtype_name)
    rows = EAGLE_SOFT_CE_BLOCK_ROWS + 17
    torch.manual_seed(31)
    scores = torch.randn(2, rows, 37, dtype=dtype, device=device)
    target = torch.rand(2, rows, 37, dtype=dtype, device=device)
    mask = torch.rand(2, rows, device=device)
    mask[:, ::5] = 0
    scores[:, 1, 2] = float("nan")
    target[:, 2, 1] = float("inf")
    target[:, -1] = 0
    if all_masked:
        mask.zero_()

    blockwise = BlockwiseSoftCrossEntropy.apply
    blockwise_calls = []

    def record_blockwise(*args):
        blockwise_calls.append(True)
        return blockwise(*args)

    monkeypatch.setattr(BlockwiseSoftCrossEntropy, "apply", record_blockwise)
    scores.requires_grad_()
    if device_name == "npu":
        actual, valid = _masked_soft_cross_entropy(scores, target, mask)
    else:
        actual, valid = BlockwiseSoftCrossEntropy.apply(
            scores.flatten(0, -2), target.flatten(0, -2), mask.flatten()
        )
        actual, valid = actual.reshape_as(mask), valid.reshape_as(mask)
    expected, expected_valid = _masked_soft_cross_entropy(
        scores, target.detach().requires_grad_(), mask
    )
    assert blockwise_calls == [True]
    grad = torch.randn_like(mask)
    actual_grad = torch.autograd.grad(actual, scores, grad_outputs=grad)[0]
    expected_grad = torch.autograd.grad(expected, scores, grad_outputs=grad)[0]
    torch.testing.assert_close(valid, expected_valid, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
