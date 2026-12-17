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

import torch
from torch.autograd.function import once_differentiable


EAGLE_SOFT_CE_BLOCK_ROWS = 512


class BlockwiseSoftCrossEntropy(torch.autograd.Function):
    """Keep only log probabilities and a reference to the frozen teacher targets."""

    @staticmethod
    def forward(ctx, logits, target, position_mask):
        losses = logits.new_empty(logits.size(0), dtype=torch.float32)
        valid = position_mask.new_empty(position_mask.shape, dtype=torch.bool)
        log_probs = torch.empty_like(logits, dtype=torch.float32)
        for start in range(0, logits.size(0), EAGLE_SOFT_CE_BLOCK_ROWS):
            rows = slice(start, start + EAGLE_SOFT_CE_BLOCK_ROWS)
            scores = logits[rows].float()
            probs = target[rows].float()
            keep = (
                (position_mask[rows] > 0)
                & torch.isfinite(scores).all(dim=-1)
                & torch.isfinite(probs).all(dim=-1)
                & (probs.sum(dim=-1) > 0)
            )
            safe_scores = torch.where(keep.unsqueeze(-1), scores, 0.0)
            block_log_probs = safe_scores.log_softmax(dim=-1)
            product = torch.where(keep.unsqueeze(-1), probs, 0.0)
            product.mul_(block_log_probs)
            losses[rows] = torch.where(keep, -product.sum(dim=-1), 0.0)
            valid[rows] = keep
            log_probs[rows] = block_log_probs
        ctx.save_for_backward(log_probs, target, valid)
        ctx.logits_dtype = logits.dtype
        ctx.mark_non_differentiable(valid)
        return losses, valid

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, _grad_valid):
        log_probs, target, valid = ctx.saved_tensors
        grad_logits = torch.empty_like(log_probs, dtype=ctx.logits_dtype)
        for start in range(0, log_probs.size(0), EAGLE_SOFT_CE_BLOCK_ROWS):
            rows = slice(start, start + EAGLE_SOFT_CE_BLOCK_ROWS)
            keep = valid[rows].unsqueeze(-1)
            grad = -torch.where(keep, grad_loss[rows].unsqueeze(-1), 0.0)
            grad_log_probs = torch.where(keep, target[rows].float(), 0.0)
            grad_log_probs.mul_(grad)
            # Dispatch the same backward operator as autograd for log_softmax.
            block_grad = torch.ops.aten._log_softmax_backward_data(
                grad_log_probs, log_probs[rows], -1, torch.float32
            )
            grad_logits[rows] = torch.where(keep, block_grad, 0.0)
        return grad_logits, None, None
