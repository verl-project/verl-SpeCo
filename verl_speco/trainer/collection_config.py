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

"""Runtime-independent settings shared by collection and config validation."""


def resolve_oldlogprob_window_train_rows(training) -> int:
    """Resolve the training rows; explicit zero must not fall back to min_rows."""
    window_rows = training.get("hidden_state_window_tokens_per_sample")
    if window_rows is None:
        window_rows = training.get("hidden_state_window_min_rows", 64)
    return int(window_rows or 0)
