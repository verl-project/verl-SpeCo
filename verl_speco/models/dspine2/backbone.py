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
"""Differentiable five-layer Qwen4 DSpine2 b8 replay.

The parameter names and forward equations follow the current Tencent DSpine2 export.
Only frozen target context crosses a trace boundary. No draft activations
or candidate IDs from the collector participate in the forward pass.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .decoder import Decoder
from .modeling_dspine2 import DSpine2Base, causal_bias
from verl_speco.integration.dspine2 import is_minimal_spine_config


class QSPBridge(nn.Module):
    """Four hops with a shared causal prefix reader and hard cluster routing."""

    def __init__(self, config):
        super().__init__()
        s = config["dspine2_config"]
        h, r, d = config["hidden_size"], s["qsp_translator_rank"], s["qsp_spine_dim"]
        self.heads = s["qsp_num_heads"]
        self.top = s["qsp_top_clusters"]
        self.register_buffer("bias", causal_bias(self.heads), persistent=False)
        for name in ("pfx_q", "pfx_k", "pfx_v", "adj_v", "gate_q", "gate_e"):
            setattr(self, name, nn.Linear(h, d, bias=False))
        for name in ("state_norms", "emb_norms", "read_norms"):
            setattr(
                self,
                name,
                nn.ModuleList(
                    nn.RMSNorm(h, eps=config["rms_norm_eps"]) for _ in range(4)
                ),
            )
        for name, width, out in (
            ("read_gate", h, r),
            ("read_down", h, r),
            ("read_up", r, h),
            ("cluster_routers", h, s["qsp_num_clusters"]),
            ("ctx_mods", h, d),
            ("steer_e_projs", h, d),
            ("steer_out_projs", 2 * d, h),
            ("write_projs", d, h),
        ):
            setattr(
                self,
                name,
                nn.ModuleList(nn.Linear(width, out, bias=False) for _ in range(4)),
            )
        self.gate_biases = nn.Parameter(torch.zeros(4, d))
        self.rec_gate_biases = nn.Parameter(torch.zeros(3, d))
        self.raw_inv_temp = nn.Parameter(torch.zeros(4))
        self.read_res_scales = nn.Parameter(torch.ones(4))
        self.write_scales = nn.Parameter(torch.full((4,), 0.02))
        self.steer_scales = nn.Parameter(torch.full((4,), 0.02))

    def install_tables(self, tables, config):
        """Keep immutable token partition out of the optimizer and resume state."""
        spec = config["dspine2_config"]
        size = config["vocab_size"]
        for key in ("cluster_token_ids", "core_ids"):
            if tables[key].dtype not in (torch.int32, torch.int64):
                raise ValueError(f"DSPINE2 {key} must contain integer IDs")
        ids = tables["cluster_token_ids"].long()
        core = tables["core_ids"].long()
        valid, novel = tables["cluster_valid_mask"], tables["cluster_is_novel"]
        if (
            ids.shape != (spec["qsp_num_clusters"], spec["qsp_cluster_cap"])
            or core.shape != (spec["qsp_core_k"],)
            or valid.shape != ids.shape
            or novel.shape != ids.shape
            or valid.dtype != torch.bool
            or novel.dtype != torch.bool
            or not torch.equal(ids[valid].sort().values, torch.arange(size))
            or (novel & ~valid).any()
            or not torch.equal(
                torch.cat((ids[novel], core)).sort().values, torch.arange(size)
            )
        ):
            raise ValueError("Invalid DSPINE2 cluster partition")
        target_cluster = torch.empty(size, dtype=torch.long)
        target_cluster[ids[valid]] = valid.nonzero()[:, 0]
        for name, tensor in (
            ("core_ids", core),
            ("cluster_token_ids", ids.masked_fill(~valid, 0)),
            ("cluster_is_novel", novel),
            ("target_cluster", target_cluster),
        ):
            self.register_buffer(name, tensor, persistent=False)

    def translate(self, i, hidden, vocab):
        x = self.read_norms[i](hidden[:, :-1])
        x = x + self.read_res_scales[i] * self.read_up[i](
            F.silu(self.read_gate[i](x)) * self.read_down[i](x)
        )
        routers = self.cluster_routers[i](x)
        clusters = routers.topk(self.top, dim=-1).indices
        ids = self.cluster_token_ids[clusters].flatten(-2)
        mask = self.cluster_is_novel[clusters].flatten(-2)
        head, embedding = vocab["head"], vocab["embedding"]
        core = F.linear(x, head[self.core_ids])
        dynamic = torch.einsum("bsdh,bsh->bsd", head[ids], x)
        beta = 0.5 + 11.5 * self.raw_inv_temp[i].sigmoid()
        # Mask after scaling to keep the inverse-temperature gradient finite.
        logits = torch.cat(
            (
                core * beta,
                (dynamic * beta).masked_fill(~mask, -torch.inf),
            ),
            -1,
        )
        p_core, p_dyn = logits.softmax(-1).split((core.size(-1), ids.size(-1)), -1)
        predicted = p_core @ embedding[self.core_ids] + torch.einsum(
            "bsd,bsdh->bsh", p_dyn, embedding[ids]
        )
        return predicted, routers

    def forward(self, i, hidden, anchor, previous, vocab):
        predicted, routers = self.translate(i, hidden, vocab)
        shifted = torch.cat((anchor[:, None], predicted), 1)
        e = self.emb_norms[i](shifted)
        x = self.state_norms[i](hidden)

        def heads(a):
            return a.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = heads(self.pfx_q(x)), heads(self.pfx_k(e)), heads(self.pfx_v(e))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1)) + self.bias
        context = (scores.softmax(-1) @ v).transpose(1, 2).flatten(2)
        gate = (self.gate_q(x) + self.gate_e(e) + self.gate_biases[i]).sigmoid()
        spine = gate * (context + self.adj_v(e))
        if previous is not None:
            spine = spine + self.rec_gate_biases[i - 1].sigmoid() * previous
        steer = self.steer_scales[i] * self.steer_out_projs[i](
            torch.cat((self.steer_e_projs[i](e), spine), -1)
        )
        mod = spine * (1 + self.ctx_mods[i](x).tanh())
        rms = hidden.square().mean(-1, keepdim=True).clamp_min(1e-30).sqrt()
        hidden = hidden + rms * self.write_scales[i] * self.write_projs[i](mod)
        return hidden, steer, spine, shifted, routers


class MinimalQSPBridge(nn.Module):
    """The two-hop, static top-16 spine used by the current drafter-new export."""

    def __init__(self, config):
        super().__init__()
        spec = config["dspine2_config"]
        h, rank, spine = config["hidden_size"], spec["qsp_translator_rank"], spec["qsp_spine_dim"]
        self.heads = spec["qsp_num_heads"]
        self.hops = tuple(spec["qsp_hop_layers"])
        self.top = spec["qsp_top_m"]
        self.register_buffer("bias", causal_bias(self.heads), persistent=False)
        for name in ("pfx_q", "pfx_k", "pfx_v"):
            setattr(self, name, nn.Linear(h, spine, bias=False))
        self.read_gate = nn.ModuleList(nn.Linear(h, rank, bias=False) for _ in self.hops)
        self.read_down = nn.ModuleList(nn.Linear(h, rank, bias=False) for _ in self.hops)
        self.read_up = nn.ModuleList(nn.Linear(rank, h, bias=False) for _ in self.hops)
        self.read_norms = nn.ModuleList(nn.RMSNorm(h, eps=config["rms_norm_eps"]) for _ in self.hops)
        self.emb_norms = nn.ModuleList(nn.RMSNorm(h, eps=config["rms_norm_eps"]) for _ in self.hops)
        self.state_norms = nn.ModuleList(nn.RMSNorm(h, eps=config["rms_norm_eps"]) for _ in self.hops)
        self.write_projs = nn.ModuleList(nn.Linear(spine, h, bias=False) for _ in self.hops)
        self.raw_inv_temp = nn.Parameter(torch.zeros(len(self.hops)))
        self.read_res_scales = nn.Parameter(torch.ones(len(self.hops)))
        self.write_scales = nn.Parameter(torch.full((len(self.hops),), 0.02))

    def install_tables(self, tables, config):
        core = tables["core_ids"].long()
        expected = (config["dspine2_config"]["qsp_core_k"],)
        if core.shape != expected or core.min() < 0 or core.max() >= config["vocab_size"]:
            raise ValueError("Invalid DSPINE2 minimal spine core_ids")
        self.register_buffer("core_ids", core, persistent=True)

    def forward(self, i, hidden, anchor, previous, vocab):
        hop = self.hops.index(i)
        x = self.read_norms[hop](hidden[:, :-1])
        x = x + self.read_res_scales[hop] * self.read_up[hop](
            F.silu(self.read_gate[hop](x)) * self.read_down[hop](x)
        )
        head, embedding = vocab["head"], vocab["embedding"]
        logits = F.linear(x, head[self.core_ids])
        beta = 0.5 + 11.5 * self.raw_inv_temp[hop].sigmoid()
        probs = (logits * beta).softmax(-1)
        predicted = probs @ embedding[self.core_ids]
        shifted = torch.cat((anchor[:, None], predicted), 1)
        e = self.emb_norms[hop](shifted)
        state = self.state_norms[hop](hidden)

        def heads(value):
            return value.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = heads(self.pfx_q(state)), heads(self.pfx_k(e)), heads(self.pfx_v(e))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1)) + self.bias
        context = (scores.softmax(-1) @ v).transpose(1, 2).flatten(2)
        spine = context
        if previous is not None:
            spine = spine + previous
        rms = hidden.square().mean(-1, keepdim=True).clamp_min(1e-30).sqrt()
        hidden = hidden + rms * self.write_scales[hop] * self.write_projs[hop](spine)
        # The current reference has no query-steer projection. A zero steer keeps
        # the decoder interface shared with the legacy replay implementation.
        steer = torch.zeros_like(hidden)
        return hidden, steer, spine, shifted, logits


class DSpine2Full(DSpine2Base):
    """Train every floating-point serving parameter except immutable cluster metadata."""

    def __init__(self, config):
        s = config["dspine2_config"]
        self.minimal_spine = is_minimal_spine_config(config)
        h, eps = config["hidden_size"], config["rms_norm_eps"]
        fields = [
            "conv_group_size",
            "qsa_num_heads",
            "qsa_num_kv_heads",
            "qsp_num_heads",
            "qsp_spine_dim",
            "aux_fusion_rank",
            "ctx_slot_rank",
            "qsp_translator_rank",
            "k_sel",
            "qsp_core_k",
        ]
        if not self.minimal_spine:
            fields.append("qsp_cluster_cap")
        for field in fields:
            if type(s.get(field)) is not int or s[field] < 1:
                raise ValueError(f"Invalid DSPINE2 {field}")
        if (
            h % s["conv_group_size"]
            or h % s["qsa_num_heads"]
            or s["qsa_num_heads"] % s["qsa_num_kv_heads"]
            or s["qsp_spine_dim"] % s["qsp_num_heads"]
            or s["qsa_rotary_dim"] % 2
            or not 0 < s["qsa_rotary_dim"] <= s["qsa_head_dim"]
            or (not self.minimal_spine and not 0 < s["qsp_top_clusters"] <= s["qsp_num_clusters"])
            or not 0 < s["pass1_topk_cand"] <= config["vocab_size"]
            or s.get("conv_kernel_size", 2) != 2
        ):
            raise ValueError("Unsupported DSPINE2 backbone geometry")
        for flag in (
            "qsa_use_qo_adapter",
            "qsp_enable_query_steer",
            "qsp_enable_dynamic_clusters",
            "use_sublayer_conv",
            "gdn_use_conv_silu",
            "clsm_use_sink_gate",
        ):
            if not self.minimal_spine and not s.get(flag, True):
                raise ValueError(f"DSPINE2 full replay requires {flag}")
        bridge = MinimalQSPBridge(config) if self.minimal_spine else QSPBridge(config)
        super().__init__(config, bridge)
        aux = self.aux_fusion = nn.Module()
        aux.norms = nn.ModuleList(nn.RMSNorm(h, eps=eps) for _ in range(5))
        aux.down = nn.Linear(5 * h, s["aux_fusion_rank"], bias=False)
        aux.up = nn.Linear(s["aux_fusion_rank"], h, bias=False)
        mtp = self.mtp_slot0 = nn.Module()
        slot = self.slot_init = nn.Module()
        for m in (mtp, slot):
            m.enorm = nn.RMSNorm(h, eps=eps)
            m.hnorm = nn.RMSNorm(h, eps=eps)
        mtp.eh_proj = nn.Linear(2 * h, h, bias=False)
        mtp.gate = nn.Parameter(torch.ones(h))
        slot.down = nn.Linear(2 * h, 6 * s["ctx_slot_rank"], bias=False)
        slot.up = nn.Parameter(torch.randn(6, s["ctx_slot_rank"], h) * 0.02)
        slot.slot_embed = nn.Parameter(torch.randn(6, h) * 0.02)
        self.context_proj = nn.Linear(6 * h, h, bias=False)
        self.context_norm = nn.RMSNorm(h, eps=eps)
        self.layer_fusion_weights = nn.Parameter(torch.zeros(5, 6))
        self.layers = nn.ModuleList(Decoder(config, i) for i in range(5))
        self.norm = nn.RMSNorm(h, eps=eps)

    def entry(self, trace, anchor):
        valid = trace["valid_prev"][:, None]
        prev = trace["h_prev"] * valid
        aux = trace["aux_prev"] * valid[:, :, None]
        fusion = self.aux_fusion
        features = torch.cat(
            [norm(aux[:, i]) for i, norm in enumerate(fusion.norms)], -1
        )
        fused = prev + fusion.up(F.silu(fusion.down(features)))
        mtp, slot = self.mtp_slot0, self.slot_init
        first = anchor + valid * mtp.gate * mtp.eh_proj(
            torch.cat((mtp.enorm(anchor), mtp.hnorm(fused)), -1)
        )
        latent = F.silu(
            slot.down(torch.cat((slot.enorm(anchor), slot.hnorm(fused)), -1))
        )
        delta = torch.einsum("bsr,srh->bsh", latent.unflatten(-1, (6, -1)), slot.up)
        rms = anchor.square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
        rest = rms[:, None] * (slot.slot_embed + valid[:, :, None] * delta)
        taps = torch.cat((aux, prev[:, None]), dim=1)
        context = (
            self.context_proj(taps.flatten(1))[:, None]
            + self.layer_fusion_weights.softmax(-1) @ taps
        )
        return torch.cat((first[:, None], rest), dim=1), self.context_norm(context)

    def forward(self, trace, vocab, previous, *, recompute=True):
        embedding = vocab["embedding"][previous]
        anchor = embedding[:, 0]
        h, ctx = self.entry(trace, anchor)
        steer, spine = torch.zeros_like(h), None
        predictions, routers = [], []

        def run(module, *args):
            if recompute and torch.is_grad_enabled():
                return checkpoint(
                    module, *args, use_reentrant=False, preserve_rng_state=False
                )
            return module(*args)

        for i, layer in enumerate(self.layers):
            if self.minimal_spine and i in self.bridge.hops:
                def bridge_fn(current, current_steer, layer_index=i):
                    updated, new_steer, new_spine, new_shifted, new_router = self.bridge(
                        layer_index, current, anchor, spine, vocab
                    )
                    return updated, new_steer, (new_spine, new_shifted, new_router)

                h, steer, result = layer(h, ctx[:, i], steer, trace, bridge_fn)
                spine, shifted, router = result
                predictions.append(shifted[:, 1:])
                routers.append(router)
                continue
            h = run(layer, h, ctx[:, i], steer, trace)
            if not self.minimal_spine and i < 4:
                h, steer, spine, shifted, router = run(
                    self.bridge, i, h, anchor, spine, vocab
                )
                predictions.append(shifted[:, 1:])
                routers.append(router)
        hidden = self.norm(h)
        corrected = self.correct(
            hidden, shifted, spine, embedding, vocab["head"][previous]
        )
        return hidden, corrected, torch.stack(predictions), torch.stack(routers)
