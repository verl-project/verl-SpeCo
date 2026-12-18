# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep DSpark old-logprob windows in the actor's unpadded token coordinates."""

from dataclasses import dataclass

import torch


DSPARK_RESPONSE_WINDOW_CONTEXT_TOKENS = 2048


def resolve_dspark_block_size(training_config, checkpoint_block_size: int = 7) -> int:
    """Prefer the training override, then the checkpoint's block size."""
    return int(training_config.get("dspark_block_size", checkpoint_block_size))


@dataclass(frozen=True)
class PrefixWindow:
    context_rows: int
    response_rows: int

    def offsets(self, assistant_mask: torch.Tensor, block_size: int) -> torch.Tensor:
        """Find anchors with a complete shifted-label block and window."""
        stop = assistant_mask.numel() - self.response_rows
        if stop <= 0:
            return assistant_mask.new_empty((0,), dtype=torch.long)
        complete = assistant_mask.unfold(0, block_size + 1, 1).all(dim=-1)
        return complete[:stop].nonzero(as_tuple=True)[0]

    def bounds(self, anchor: int) -> tuple[int, int]:
        return max(0, anchor - self.context_rows), anchor + self.response_rows + 1

    def loss_mask(
        self, assistant_mask: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Keep the real context and supervise assistant tokens from the anchor through the window."""
        if positions.numel() <= self.response_rows + 1:
            raise ValueError(
                "DSpark prefix window requires a complete block and context"
            )
        end = int(positions[-1]) + 1
        anchor = end - self.response_rows - 1
        start, _ = self.bounds(anchor)
        if not 0 <= start < anchor < end <= assistant_mask.numel() or not torch.equal(
            positions, torch.arange(start, end, device=positions.device)
        ):
            raise ValueError(
                "DSpark prefix window positions do not match the actor tokens"
            )
        loss_mask = torch.zeros_like(assistant_mask)
        loss_mask[anchor:end] = assistant_mask[anchor:end]
        return loss_mask


def unpack_response_mask(
    attention_mask: torch.Tensor, response_mask: torch.Tensor | None
) -> torch.Tensor:
    """Remove padding while retaining tool and user positions as unsupervised."""
    valid = attention_mask.bool()
    return valid[valid] if response_mask is None else response_mask[valid].bool()
