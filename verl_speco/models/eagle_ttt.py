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
"""Prediction lengths shared by EAGLE training and standalone resume."""


def eagle_ttt_length(value: object, *, single_step: bool = False) -> int:
    """Accept only positive integers and decimal strings in training config."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"EAGLE ttt_length must be a positive integer, got {value!r}")
    if single_step and value != 1:
        raise ValueError("EAGLE-1/2 only supports ttt_length=1")
    return value
