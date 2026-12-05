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


def test_performance_metadata_reports_backend_without_cuda_only_fields() -> None:
    from verl_speco.trainer.performance_diagnostics import (
        accelerator_runtime_metadata,
    )

    metadata = accelerator_runtime_metadata()

    assert metadata["accelerator"] in {"cpu", "cuda", "npu"}
    assert isinstance(metadata["cuda_initialized"], bool)
    if metadata["accelerator"] == "cpu":
        assert "cuda" not in metadata


def test_performance_metadata_keeps_cuda_initialized_on_cpu(monkeypatch) -> None:
    """CPU-only rollout diagnostics still require the legacy cuda_initialized key."""
    import verl_speco.utils.device as device_utils
    from verl_speco.trainer.performance_diagnostics import (
        accelerator_runtime_metadata,
    )

    monkeypatch.setattr(device_utils, "accelerator_type", lambda: "cpu")
    metadata = accelerator_runtime_metadata()

    assert metadata["accelerator"] == "cpu"
    assert metadata["cuda_initialized"] is False
