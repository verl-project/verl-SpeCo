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
"""Validate loss replay on Ascend using the training path and a large vocabulary."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from tests.unit.test_loss_recompute import _assert_loss_replay_parity
from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel


@pytest.fixture
def npu_device():
    requested = os.environ.get("SPECO_TEST_NPU")
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        if requested is not None:
            pytest.fail("SPECO_TEST_NPU requires torch_npu")
        pytest.skip("Ascend NPU is unavailable")
    if not torch.npu.is_available():
        if requested is not None:
            pytest.fail("SPECO_TEST_NPU requires an available Ascend NPU")
        pytest.skip("Ascend NPU is unavailable")
    device = torch.device(f"npu:{requested or '0'}")
    torch.npu.set_device(device)
    return device


@pytest.mark.parametrize(
    ("dflash2", "adaptive"), [(False, False), (True, False), (False, True)]
)
def test_training_loss_replay_on_ascend(npu_device, dflash2, adaptive):
    _assert_loss_replay_parity(
        npu_device, torch.bfloat16, dflash2=dflash2, adaptive=adaptive
    )
    torch.npu.synchronize(npu_device)


def test_dspark_loss_replay_on_ascend(npu_device):
    _assert_loss_replay_parity(npu_device, torch.bfloat16, dspark=True)
    torch.npu.synchronize(npu_device)


def test_loss_replay_with_qwen_vocabulary(npu_device):
    torch.manual_seed(101)
    rows, hidden_size, vocab_size, chunk_size = 1792, 256, 151936, 128
    hidden = torch.randn(
        rows, hidden_size, device=npu_device, dtype=torch.bfloat16, requires_grad=True
    )
    head = (
        torch.randn(vocab_size, hidden_size, device=npu_device, dtype=torch.bfloat16)
        / hidden_size**0.5
    )
    labels = torch.randint(vocab_size, (rows,), device=npu_device)
    weights = torch.rand(rows, device=npu_device, dtype=torch.float32)
    with torch.autocast("npu", dtype=torch.bfloat16):
        logits = F.linear(hidden, head)
        expected_ce = F.cross_entropy(logits, labels, reduction="none")
        expected = (expected_ce * weights).sum() / weights.sum()
        expected_top1 = logits.detach().argmax(dim=-1)
    expected.backward()
    expected_grad = hidden.grad
    hidden.grad = None
    del expected_ce, logits
    with torch.autocast("npu", dtype=torch.bfloat16):
        ce, actual_top1, _, _ = DFlashTrainingModel._replay_ce_chunks(
            hidden, labels, head, chunk_size
        )
        actual = (ce * weights).sum() / weights.sum()
    actual.backward()
    torch.npu.synchronize(npu_device)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    # Chunked and full GEMMs can round differently in BF16, so a near-tie can
    # swap Top-1. Allow a swap only when the two candidate logits differ by no
    # more than BF16 rounding error; a wider margin must keep the same argmax.
    mismatched = actual_top1 != expected_top1
    if bool(mismatched.any()):
        mismatch_rows = mismatched.nonzero(as_tuple=True)[0]
        # Recompute the reference projection only for the swapped rows, in small
        # batches, to check the candidate logits without keeping all logits alive.
        for start in range(0, mismatch_rows.numel(), 64):
            rows_idx = mismatch_rows[start : start + 64]
            with torch.no_grad(), torch.autocast("npu", dtype=torch.bfloat16):
                ref_logits = F.linear(hidden[rows_idx], head)
                expected_logit = ref_logits.gather(
                    1, expected_top1[rows_idx].unsqueeze(1)
                ).squeeze(1)
                actual_logit = ref_logits.gather(
                    1, actual_top1[rows_idx].unsqueeze(1)
                ).squeeze(1)
            delta = (actual_logit - expected_logit).abs().float()
            limit = 1e-2 + 2e-2 * expected_logit.abs().float()
            assert bool((delta <= limit).all()), (
                f"{int((delta > limit).sum())} Top-1 swaps and max candidate "
                f"delta {delta.max().item():.4g} exceed BF16 rounding tolerance"
            )
    # The gradient tolerance is loose on purpose: BF16 GEMMs round differently
    # when the row count per call changes, and this run uses a 151,936-entry
    # vocabulary. Tighten only if a smaller-vocabulary regression appears.
    torch.testing.assert_close(hidden.grad, expected_grad, rtol=0.02, atol=5e-6)
