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

import pytest

torch = pytest.importorskip("torch")

from verl_speco.utils.device import (  # noqa: E402
    accelerator_type,
    current_stream_sync,
    device_module,
    empty_cache,
    synchronize,
)


def test_accelerator_helpers_are_device_agnostic() -> None:
    kind = accelerator_type()
    assert kind in {"cpu", "cuda", "npu"}

    module = device_module("cpu")
    assert module is torch

    # CPU has no stream/device allocator; the helpers must be no-ops instead of
    # raising or touching torch.cuda.
    synchronize("cpu")
    current_stream_sync(torch.device("cpu"))
    empty_cache("cpu")


def test_device_helpers_preserve_string_device_index(monkeypatch) -> None:
    import verl_speco.utils.device as device_utils

    sync_devices = []
    stream_devices = []
    memory_devices = []
    name_devices = []

    class FakeStream:
        def synchronize(self):
            return None

    class FakeModule:
        @staticmethod
        def synchronize(device=None):
            sync_devices.append(device)

        @staticmethod
        def current_stream(device):
            stream_devices.append(device)
            return FakeStream()

        @staticmethod
        def mem_get_info(device):
            memory_devices.append(device)
            return (1024, 2048)

        @staticmethod
        def get_device_name(device):
            name_devices.append(device)
            return "fake-device"

    monkeypatch.setattr(device_utils, "device_module", lambda device: FakeModule)

    device_utils.synchronize("cuda:1")
    device_utils.current_stream_sync("cuda:1")
    device_utils.mem_get_info("cuda:1")
    assert device_utils.device_name("cuda:1") == "fake-device"

    expected = torch.device("cuda:1")
    assert sync_devices == [expected]
    assert stream_devices == [expected]
    assert memory_devices == [expected]
    assert name_devices == [expected]


def test_is_accelerator_device() -> None:
    import verl_speco.utils.device as device_utils

    assert device_utils.is_accelerator_device("cpu") is False
    assert device_utils.is_accelerator_device(torch.device("cpu")) is False
    assert device_utils.is_accelerator_device("cuda:1") is True
    assert device_utils.is_accelerator_device(torch.device("cuda:1")) is True


def test_npu_string_device_index_when_available(monkeypatch) -> None:
    npu = getattr(torch, "npu", None)
    if (
        npu is None
        or not callable(getattr(npu, "is_available", None))
        or not npu.is_available()
    ):
        pytest.skip("NPU backend is not available")

    import verl_speco.utils.device as device_utils

    expected = torch.device("npu:1")
    devices = []

    class FakeModule:
        @staticmethod
        def synchronize(device=None):
            devices.append(device)

    monkeypatch.setattr(device_utils, "device_module", lambda device: FakeModule)
    assert device_utils.is_accelerator_device("npu:1") is True
    device_utils.synchronize("npu:1")
    assert devices == [expected]


def test_accelerator_type_requires_available_backend(monkeypatch) -> None:
    from types import SimpleNamespace

    import verl_speco.utils.device as device_utils
    from verl_speco.trainer.performance_diagnostics import (
        accelerator_runtime_metadata,
    )

    monkeypatch.setattr(
        torch,
        "accelerator",
        SimpleNamespace(
            is_available=lambda: False,
            current_accelerator=lambda: torch.device("npu"),
        ),
    )
    if hasattr(torch, "npu"):
        monkeypatch.setattr(torch.npu, "is_available", lambda: False)
    if getattr(torch, "cuda", None) is not None:
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    assert device_utils.accelerator_type() == "cpu"
    assert device_utils.is_accelerator_device(None) is False
    assert device_utils.device_name() == "cpu"
    device_utils.synchronize()
    metadata = accelerator_runtime_metadata()
    assert metadata["accelerator"] == "cpu"
    assert "npu" not in metadata


def test_performance_metadata_reports_backend_without_cuda_only_fields() -> None:
    from verl_speco.trainer.performance_diagnostics import (
        accelerator_runtime_metadata,
    )

    metadata = accelerator_runtime_metadata()

    assert metadata["accelerator"] in {"cpu", "cuda", "npu"}
    assert isinstance(metadata["cuda_initialized"], bool)
    if metadata["accelerator"] == "cpu":
        assert "cuda" not in metadata


@pytest.mark.parametrize("cuda_initialized", [False, True])
def test_performance_metadata_keeps_cuda_initialized_on_cpu(
    monkeypatch, cuda_initialized
) -> None:
    """CPU-only rollout diagnostics still require the legacy cuda_initialized key."""
    from types import SimpleNamespace

    import verl_speco.utils.device as device_utils
    from verl_speco.trainer.performance_diagnostics import (
        accelerator_runtime_metadata,
    )

    monkeypatch.setattr(device_utils, "accelerator_type", lambda: "cpu")
    cuda_module = getattr(torch, "cuda", None)
    if cuda_module is not None:
        monkeypatch.setattr(
            cuda_module, "is_initialized", lambda: cuda_initialized
        )
    else:
        monkeypatch.setattr(
            torch,
            "cuda",
            SimpleNamespace(is_initialized=lambda: cuda_initialized),
        )
    metadata = accelerator_runtime_metadata()

    assert metadata["accelerator"] == "cpu"
    assert metadata["cuda_initialized"] is cuda_initialized
