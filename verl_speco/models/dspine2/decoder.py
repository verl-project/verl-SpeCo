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
"""FP32 Qwen4 draft decoder following the current Tencent DSpine2 export.

See sglang_dspine/models/qwen4_dspine2.py and qwen4/kernels.py. Prefix
K/V are already RoPE transformed. The temporal state uses [key, value].
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from verl_speco.integration.dspine2 import is_minimal_spine_config


class SublayerConv(nn.Module):
    """Predict both the input and output filters from the pre-sublayer state."""

    def __init__(self, hidden, group):
        super().__init__()
        self.group = group
        self.kernel_projection = nn.Linear(hidden, 4 * (hidden // group), bias=False)
        self.base_kernel = nn.Parameter(torch.zeros(2, 2, hidden))

    def forward(self, x):
        kernels = self.kernel_projection(x).unflatten(-1, (2, 2, -1))
        return (kernels.repeat_interleave(self.group, -1) + self.base_kernel).unbind(2)

    @staticmethod
    def apply_filter(x, kernel):
        previous = F.pad(x[:, :-1], (0, 0, 1, 0))
        return kernel[:, :, 0] * x + kernel[:, :, 1] * previous


class QSAReader(nn.Module):
    def __init__(self, config):
        super().__init__()
        spec = config["dspine2_config"]
        h = config["hidden_size"]
        self.eps = config["rms_norm_eps"]
        self.heads, self.kv_heads = spec["qsa_num_heads"], spec["qsa_num_kv_heads"]
        self.dim = d = spec["qsa_head_dim"]
        r = spec["qsa_rotary_dim"]
        freq = config["rope_theta"] ** (-torch.arange(0, r, 2).float() / r)
        self.register_buffer("freq", freq, persistent=False)
        self.q_proj = nn.Linear(h, 2 * self.heads * d, bias=False)
        self.k_proj = nn.Linear(h, self.kv_heads * d, bias=False)
        self.v_proj = nn.Linear(h, self.kv_heads * d, bias=False)
        self.o_proj = nn.Linear(self.heads * d, h, bias=False)
        self.o_adapt_down = nn.Linear(h, d, bias=False)
        self.o_adapt_up = nn.Linear(d, h, bias=False)
        self.q_norm = nn.RMSNorm(d, eps=self.eps)
        self.k_norm = nn.RMSNorm(d, eps=self.eps)
        nn.init.zeros_(self.q_norm.weight)
        nn.init.zeros_(self.k_norm.weight)
        self.q_scale = nn.Parameter(torch.zeros(self.heads, d))
        self.sink_logits = nn.Parameter(torch.zeros(self.heads))

    def rotate(self, x, norm, angles):
        x = F.rms_norm(x, (self.dim,), 1 + norm.weight, self.eps)
        r = angles.size(-1)
        a, b, rest = x.split([r, r, self.dim - 2 * r], -1)
        cos, sin = angles.cos(), angles.sin()
        return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1)

    def forward(self, x, steer, position, prefix, mask):
        n = x.size(1)
        slots = torch.arange(n, device=x.device)
        angles = (position[:, None] + slots)[:, :, None, None] * self.freq
        q, gate = (
            self.q_proj(x + steer)
            .unflatten(-1, (self.heads, 2 * self.dim))
            .chunk(2, -1)
        )
        q = self.rotate(q, self.q_norm, angles) * (1 + self.q_scale)
        kv_input = x + 0.5 * steer
        k = self.k_proj(kv_input).unflatten(-1, (self.kv_heads, self.dim))
        k = self.rotate(k, self.k_norm, angles)
        v = self.v_proj(kv_input).reshape_as(k)
        # Keep prefix KV grouped. Replicating thousands of slots per query head
        # would dominate both replay memory and activation recomputation.
        group = self.heads // self.kv_heads
        q = q.unflatten(2, (self.kv_heads, group))
        keys = torch.cat((prefix[:, 0], k), dim=1)
        values = torch.cat((prefix[:, 1], v), dim=1)
        scores = torch.einsum("bsngd,btnd->bsngt", q, keys) / math.sqrt(self.dim)
        causal = (slots[:, None] >= slots).expand(x.size(0), -1, -1)
        valid = torch.cat((mask[:, None].expand(-1, n, -1), causal), -1)
        scores = scores.masked_fill(~valid[:, :, None, None, :], -torch.inf)
        lse = scores.logsumexp(-1).flatten(2)
        sink = self.sink_logits.view(1, 1, self.kv_heads, group, 1).expand(
            *scores.shape[:-1], 1
        )
        probs = torch.cat((scores, sink), -1).softmax(-1)
        stats = torch.cat((probs[..., -1].flatten(2), (lse * 0.1).tanh()), -1)
        out = torch.einsum("bsngt,btnd->bsngd", probs[..., :-1], values)
        out = self.o_proj((out.reshape_as(gate) * gate.sigmoid()).flatten(2))
        return out + self.o_adapt_up(F.silu(self.o_adapt_down(out))), stats


def delta_rule(q, k, v, decay, beta, state):
    """Sequential equivalent of the seven-slot WY update, with no pool writes."""
    outputs = []
    for i in range(q.size(1)):
        state = state * decay[:, i, :, None, None]
        key = k[:, i]
        delta = v[:, i] - torch.einsum("bhd,bhdv->bhv", key, state)
        state = state + key.unsqueeze(-1) * (delta * beta[:, i, :, None]).unsqueeze(-2)
        outputs.append(torch.einsum("bhd,bhdv->bhv", q[:, i], state))
    return torch.stack(outputs, dim=1)


class GDNReader(nn.Module):
    def __init__(self, config, update):
        super().__init__()
        h = config["hidden_size"]
        self.heads = 2 * config["dspine2_config"]["qsa_num_heads"]
        self.dim = 2 * h // self.heads
        self.q_proj = nn.Linear(h, h, bias=False)
        self.conv_q_weight = nn.Parameter(torch.randn(h, 4) * 0.5)
        self.in_proj_z = nn.Linear(h, 2 * h, bias=False)
        self.norm = nn.RMSNorm(self.dim, eps=config["rms_norm_eps"])
        self.out_proj = nn.Linear(2 * h, h, bias=False)
        self.update = update
        if update:
            self.kv_proj = nn.Linear(h, 3 * h, bias=False)
            self.conv_kv_weight = nn.Parameter(torch.randn(3 * h, 4) * 0.5)
            self.in_proj_a = nn.Linear(h, self.heads, bias=False)
            self.in_proj_b = nn.Linear(h, self.heads, bias=False)
            self.A_log = nn.Parameter(torch.zeros(self.heads))
            self.dt_bias = nn.Parameter(torch.zeros(self.heads))

    @staticmethod
    def convolve(prefix, draft, kernel):
        windows = torch.cat((prefix, draft), dim=1).unfold(1, 4, 1)
        return F.silu((windows * kernel).sum(-1))

    def normalized(self, x):
        x = x.unflatten(-1, (-1, self.dim))
        x = x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        return x.repeat_interleave(2, dim=2)

    def forward(self, x, steer, boundary, state):
        q = self.normalized(
            self.convolve(
                self.q_proj(boundary), self.q_proj(x + steer), self.conv_q_weight
            )
        )
        q = q / math.sqrt(self.dim)
        if self.update:
            kv = self.convolve(
                self.kv_proj(boundary), self.kv_proj(x), self.conv_kv_weight
            )
            k, v = kv.split([x.size(-1), 2 * x.size(-1)], dim=-1)
            decay = torch.exp(
                -self.A_log.exp() * F.softplus(self.in_proj_a(x) + self.dt_bias)
            )
            out = delta_rule(
                q,
                self.normalized(k),
                v.reshape_as(q),
                decay,
                self.in_proj_b(x).sigmoid(),
                state,
            )
        else:
            out = torch.einsum("bshd,bhdv->bshv", q, state)
        return self.out_proj(self.norm(out).flatten(2) * self.in_proj_z(x).sigmoid())


class Decoder(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.index = index
        spec = config["dspine2_config"]
        self.minimal_spine = is_minimal_spine_config(config)
        h, width = config["hidden_size"], config["intermediate_size"]
        self.ctx_inject_proj = nn.Linear(h, h, bias=False)
        self.ctx_inject_gate = nn.Parameter(torch.ones(h))
        self.input_layernorm = nn.RMSNorm(h, eps=config["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(h, eps=config["rms_norm_eps"])
        self.attn_conv = SublayerConv(h, spec["conv_group_size"])
        self.mlp_conv = SublayerConv(h, spec["conv_group_size"])
        self.qsa_reader = QSAReader(config)
        if index >= 2:
            self.gdn_reader = GDNReader(config, update=index >= 3)
            gate = self.clsm_gate = nn.Module()
            gate.base_scale = nn.Parameter(
                torch.full((h,), spec.get("clsm_gate_base_init", 0.15))
            )
            if not self.minimal_spine:
                rank = h // spec["qsa_num_heads"]
                gate.h_down = nn.Linear(h, rank, bias=False)
                gate.s_down = nn.Linear(2 * spec["qsa_num_heads"], rank)
                gate.gate_up = nn.Linear(rank, h, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(h, width, bias=False)
        self.mlp.up_proj = nn.Linear(h, width, bias=False)
        self.mlp.down_proj = nn.Linear(width, h, bias=False)

    def forward(self, h, context, steer, trace, bridge_fn=None):
        i = self.index
        h = h + (self.ctx_inject_proj(context) * self.ctx_inject_gate)[:, None]
        x = self.input_layernorm(h)
        pre, post = self.attn_conv(x)
        x = self.attn_conv.apply_filter(x, pre)
        out, stats = self.qsa_reader(
            x, steer, trace["position"], trace["kv"][:, i], trace["kv_mask"][:, i]
        )
        if i >= 2:
            # Layers 2 and 3 read independent snapshots of the same layer-34 state.
            slot = int(i == 4)
            gdn = self.gdn_reader(
                x, steer, trace["boundary"][:, slot], trace["state"][:, slot]
            )
            gate = self.clsm_gate
            if self.minimal_spine:
                out = out + gdn * gate.base_scale
            else:
                dynamic = gate.gate_up(F.silu(gate.h_down(x) + gate.s_down(stats)))
                out = out + gdn * (gate.base_scale + 0.5 * dynamic.tanh())
        h = h + self.attn_conv.apply_filter(out, post)
        bridge_result = None
        if bridge_fn is not None:
            h, steer, bridge_result = bridge_fn(h, steer)
        x = self.post_attention_layernorm(h)
        pre, post = self.mlp_conv(x)
        x = self.mlp_conv.apply_filter(x, pre)
        out = self.mlp.down_proj(F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))
        h = h + self.mlp_conv.apply_filter(out, post)
        return (h, steer, bridge_result) if bridge_result is not None else h
