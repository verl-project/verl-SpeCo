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
"""SpeCo accelerator operations."""

from verl_speco.ops.dspark_fused_loss import (
    FusedLossCapability,
    fused_chunked_vocab_loss,
    fused_label_cross_entropy,
    fused_label_cross_entropy_with_metrics,
    fused_loss_capability,
    fused_total_variation,
    fused_total_variation_and_label_ce_with_metrics,
    fused_total_variation_and_teacher_ce,
    fused_total_variation_and_teacher_ce_with_metrics,
)

__all__ = [
    "FusedLossCapability",
    "fused_chunked_vocab_loss",
    "fused_label_cross_entropy",
    "fused_label_cross_entropy_with_metrics",
    "fused_loss_capability",
    "fused_total_variation",
    "fused_total_variation_and_label_ce_with_metrics",
    "fused_total_variation_and_teacher_ce",
    "fused_total_variation_and_teacher_ce_with_metrics",
]
