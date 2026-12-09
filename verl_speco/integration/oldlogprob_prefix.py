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

"""Plan Actor hidden windows in unpadded input-token coordinates."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PrefixWindow:
    context_rows: int
    response_rows: int
    block_size: int

    @classmethod
    def from_config(cls, training, train_rows: int):
        if not training.get("speco_rollout_prefix_windows", False):
            return None
        context_rows = int(training.get("oldlogprob_prefix_context_rows", 2048))
        response_rows = train_rows - context_rows
        block_size = int(training.get("dspark_block_size", 16))
        if context_rows < 1 or not 1 <= block_size <= response_rows:
            raise ValueError(
                "Actor prefix windows require positive context and room for a DSpark response block"
            )
        return cls(context_rows, response_rows, block_size)

    def supervised_offsets(self, assistant_mask: torch.Tensor) -> torch.Tensor:
        """Require a complete shifted-label block before choosing an anchor."""
        max_offset = assistant_mask.numel() - self.response_rows - 1
        if max_offset < 0:
            return assistant_mask.new_empty((0,), dtype=torch.long)
        complete = assistant_mask.unfold(0, self.block_size + 1, 1).all(dim=-1)
        return complete[: max_offset + 1].nonzero(as_tuple=True)[0]

    def bounds(self, prompt_len: int, offset: int) -> tuple[int, int]:
        anchor = prompt_len + offset
        return max(0, anchor - self.context_rows), anchor + self.response_rows + 1

    def loss_mask(
        self, positions: torch.Tensor, assistant_mask: torch.Tensor
    ) -> torch.Tensor:
        if positions.numel() < self.response_rows + 2 or not bool(
            (positions[1:] == positions[:-1] + 1).all()
        ):
            raise ValueError(
                "Actor prefix window must contain continuous context and response rows"
            )
        start, end = int(positions[0]), int(positions[-1]) + 1
        anchor = end - self.response_rows - 1
        if not 0 <= start < anchor < end <= assistant_mask.numel():
            raise ValueError("Actor prefix window is out of bounds")
        if anchor - start != min(self.context_rows, anchor):
            raise ValueError(
                "Actor prefix window does not retain its available context"
            )
        result = torch.zeros_like(assistant_mask, dtype=torch.bool)
        result[anchor:end] = assistant_mask[anchor:end]
        return result


def unpack_response_mask(
    attention_mask: torch.Tensor, response_mask: torch.Tensor | None
) -> torch.Tensor:
    """Remove padding and keep masked tool and user tokens in the Actor sequence."""
    valid = attention_mask.bool()
    return valid[valid] if response_mask is None else response_mask[valid].bool()
