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
"""The vLLM draft publish stages its CUDA-IPC buckets in non-expandable segments."""

from __future__ import annotations

import sys
import types

import pytest

from verl_speco.integration.vllm_runtime import _ipc_safe_allocator


@pytest.fixture
def fake_verl_device(monkeypatch):
    calls: list[bool] = []
    # The CPU CI runs without verl installed; stub the parents so the import
    # machinery reaches the fake leaf module.
    for parent in ("verl", "verl.utils"):
        if parent not in sys.modules:
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    module = types.ModuleType("verl.utils.device")
    module.set_expandable_segments = calls.append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "verl.utils.device", module)
    return calls


def test_ipc_send_disables_expandable_segments_and_leaves_them_off(
    fake_verl_device, monkeypatch
) -> None:
    """Torch has no getter for the prior state, so nothing is restored unless
    the process explicitly asked for expandable segments via the env; verl's
    own sync re-enables them per step where it wants them."""
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    with _ipc_safe_allocator(True):
        assert fake_verl_device == [False]
    assert fake_verl_device == [False]


def test_ipc_send_restores_env_requested_expandable_segments(
    fake_verl_device, monkeypatch
) -> None:
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with _ipc_safe_allocator(True):
        assert fake_verl_device == [False]
    assert fake_verl_device == [False, True]


def test_ipc_send_keeps_expandable_segments_off_on_failure(
    fake_verl_device, monkeypatch
) -> None:
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    with pytest.raises(RuntimeError, match="send failed"):
        with _ipc_safe_allocator(True):
            raise RuntimeError("send failed")
    assert fake_verl_device == [False]


def test_shm_transport_leaves_the_allocator_alone(fake_verl_device) -> None:
    with _ipc_safe_allocator(False):
        pass
    assert fake_verl_device == []


def test_verl_without_the_helper_is_a_no_op(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "verl.utils.device", None)
    with _ipc_safe_allocator(True):
        pass


def test_publish_bucket_plan_bounds_storage_without_consuming_iterator():
    from types import SimpleNamespace

    from verl_speco.integration.vllm_runtime import _draft_publish_bucket_plan

    def tensor(size):
        return SimpleNamespace(numel=lambda: size, element_size=lambda: 2)

    weights = {"a": tensor(700000), "b": tensor(200000)}
    assert _draft_publish_bucket_plan(weights, 128) == (2, 1800000, 2)
    assert _draft_publish_bucket_plan(weights, 1) == (1, 1800000, 2)
    stream = iter(weights.items())
    assert _draft_publish_bucket_plan(stream, 128) == (128, -1, -1)
    assert list(stream) == list(weights.items())
    assert _draft_publish_bucket_plan({}, 128) == (1, 0, 0)


def test_draft_staging_fences_reuse_and_preserves_layout(monkeypatch):
    import torch

    from verl_speco.integration.vllm_runtime import _stage_draft_weights

    fences = []
    stream = types.SimpleNamespace(synchronize=lambda: fences.append(True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda n, dtype, pin_memory: empty(n, dtype=dtype)
    )
    items = [
        ("a", torch.tensor([1], dtype=torch.uint8)),
        ("b", torch.arange(4.0).view(2, 2).T),
        ("c", torch.tensor(3)),
        ("large", torch.zeros(32)),
    ]
    actual = [
        (key, value.clone()) for key, value in _stage_draft_weights(iter(items), 20)
    ]
    assert fences == [True]
    for (key, tensor), (expected_key, expected) in zip(actual, items, strict=True):
        assert key == expected_key
        torch.testing.assert_close(tensor, expected)


def test_draft_pinning_failure_does_not_drop_weights(monkeypatch):
    import torch

    from verl_speco.integration.vllm_runtime import _stage_draft_weights

    items = [("a", torch.ones(1)), ("b", torch.ones(1))]

    def fail(*args, **kwargs):
        raise RuntimeError("pin limit")

    monkeypatch.setattr(torch, "empty", fail)
    assert list(_stage_draft_weights(iter(items), 16)) == items
