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
"""Differentiable replay of Tencent DSpine's Qwen4 causal tail.

Reference: Tencent/DSpine, sglang_dspine/qwen4/tail_and_commit.py (Apache-2.0).
This implementation uses FP32 teacher forcing and a causal mask in place of
the quantized seven-step sampling loop. The backbone or a trace supplies the
normalized draft state, last predicted embedding and recurrent spine.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from verl_speco.integration.dspine2 import NUM_PROPOSALS, validate_draft_config
from verl_speco.integration.dspine2 import is_minimal_spine_config


def causal_bias(heads):
    positions = torch.arange(NUM_PROPOSALS)
    distance = positions[:, None] - positions[None, :]
    slopes = -0.25 * 2 ** (torch.arange(heads) / max(heads - 1, 1))
    return (slopes[:, None, None] * distance).masked_fill(distance < 0, -torch.inf)


class DSpine2Base(nn.Module):
    """Common correction path with the original serving checkpoint key layout."""

    def __init__(self, config, bridge=None):
        super().__init__()
        validate_draft_config(config)
        spec = config["dspine2_config"]
        h, spine = config["hidden_size"], spec["qsp_spine_dim"]
        rank, width = spec["qsp_translator_rank"], spec["tail_intermediate_size"]
        self.heads = spec["tail_num_heads"]
        eps = config["rms_norm_eps"]
        if not math.isfinite(eps) or eps <= 0 or self.heads <= 0 or h % self.heads:
            raise ValueError("Invalid DSPINE2 tail geometry or RMSNorm epsilon")
        self.bridge = nn.Module() if bridge is None else bridge
        self.minimal_spine = is_minimal_spine_config(config)
        if not self.minimal_spine:
            self.bridge.innov_norm = nn.RMSNorm(h, eps=eps)
            self.bridge.spine_norm = nn.RMSNorm(spine, eps=eps)
            self.bridge.innov_down = nn.Linear(h + spine, rank, bias=False)
            self.bridge.innov_up = nn.Linear(rank, h, bias=False)
        tail = self.tail_corrector = nn.Module()
        norm_names = ("h_norm", "embed_norm") if self.minimal_spine else ("h_norm", "embed_norm", "lm_norm", "pfx_norm")
        for name in norm_names:
            setattr(tail, name, nn.RMSNorm(h, eps=eps))
        feature_width = 2 * h if self.minimal_spine else 3 * h
        tail.gate_proj = nn.Linear(feature_width, width, bias=False)
        tail.up_proj = nn.Linear(feature_width, width, bias=False)
        tail.down_proj = nn.Linear(width, h, bias=False)
        if not self.minimal_spine or spec.get("tail_use_self_attn", True):
            for name in ("pfx_q", "pfx_k", "pfx_v", "pfx_o"):
                setattr(tail, name, nn.Linear(h, h, bias=False))

        self.register_buffer("bias", causal_bias(self.heads), persistent=False)

    def correct(self, hidden, predicted, spine, previous_embed, previous_head):
        bridge, tail = self.bridge, self.tail_corrector
        if self.minimal_spine:
            base = hidden
        else:
            innovation = torch.cat(
                (
                    bridge.innov_norm(previous_embed - predicted),
                    bridge.spine_norm(spine),
                ),
                dim=-1,
            )
            base = hidden + bridge.innov_up(F.silu(bridge.innov_down(innovation)))
        features = [tail.h_norm(base), tail.embed_norm(previous_embed)]
        if not self.minimal_spine:
            features.append(tail.lm_norm(previous_head))
        features = torch.cat(features, dim=-1)
        state = base + tail.down_proj(
            F.silu(tail.gate_proj(features)) * tail.up_proj(features)
        )
        if self.minimal_spine and not getattr(tail, "pfx_q", None):
            return state
        normalized = tail.pfx_norm(state)
        b, slots, h = normalized.shape

        def heads(projection):
            return projection(normalized).view(b, slots, self.heads, -1).transpose(1, 2)

        q, k, v = heads(tail.pfx_q), heads(tail.pfx_k), heads(tail.pfx_v)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + self.bias
        context = (scores.softmax(-1) @ v).transpose(1, 2).reshape_as(state)
        return state + tail.pfx_o(context)


class DSpine2Tail(DSpine2Base):
    def forward(self, hidden, predicted, spine, previous_embed, previous_head):
        return self.correct(hidden, predicted, spine, previous_embed, previous_head)


def shortlist_loss(states, candidate_ids, labels, valid, head, chunk_rows):
    """Return summed CE, supervised slots and top-1 hits on the actual shortlist.

    Keep the frozen head memory-mapped on CPU. Re-gather at most chunk_rows
    positions in backward instead of retaining [batch, 7, K, H] on device.
    """
    if chunk_rows < 1:
        raise ValueError("DSPINE2 chunk_rows must be positive")
    candidates = candidate_ids.flatten(0, 1)
    matches = candidates == labels.reshape(-1, 1)
    selected = (valid.flatten() & matches.any(-1)).nonzero().flatten()
    total = states.sum() * 0
    hits = 0
    flat = states.flatten(0, 1)

    def score(x, ids):
        weights = head[ids].to(device=x.device, dtype=x.dtype)
        return torch.bmm(weights, x.unsqueeze(-1)).squeeze(-1)

    for rows in selected.split(chunk_rows):
        if not rows.numel():
            continue
        x = flat.index_select(0, rows.to(flat.device))
        logits = checkpoint(score, x, candidates[rows], use_reentrant=False)
        gold = matches[rows].long().argmax(-1).to(x.device)
        total = total + F.cross_entropy(logits, gold, reduction="sum")
        hits = hits + (logits.detach().argmax(-1) == gold).sum()
    return total, selected.numel(), hits
