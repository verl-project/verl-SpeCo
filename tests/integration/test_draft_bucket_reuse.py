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
"""Check the sender-side IPC bucket lease without requiring CUDA."""

import types


def test_cuda_draft_bucket_requires_success_and_fresh_handshake(monkeypatch):
    from torch.multiprocessing import reductions

    from verl_speco.integration.vllm_runtime import _reusable_draft_sender

    adapter = types.SimpleNamespace()
    events = []
    monkeypatch.setattr(reductions, "reduce_tensor", lambda buf: ("handle", buf))

    class Base:
        bucket_size = 8
        zmq_handle = "draft"
        socket = types.SimpleNamespace(send_pyobj=events.append, recv=lambda: events.append("ack"))

        def _init_buffer(self):
            self.buffer = object()

    sender = _reusable_draft_sender(Base, adapter, 0)
    first = sender()
    first._init_buffer()
    assert adapter._speco_draft_bucket is None
    adapter._speco_draft_bucket = first.draft_lease
    second = sender()
    second._init_buffer()
    assert events == [("handle", first.buffer), "ack"]
    assert second.buffer is first.buffer
    # Failure after checkout: nothing to reuse until the caller commits.
    third = sender()
    third._init_buffer()
    assert third.buffer is not first.buffer
    adapter._speco_draft_bucket = third.draft_lease
    resized = sender()
    resized.bucket_size *= 2
    resized._init_buffer()
    assert resized.buffer is not third.buffer
