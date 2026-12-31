# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Unoptimized latent-cache inference reference for DSpark MLA.

Context contains only committed target features. Speculative block KV is local
to a forward call. This module is a numerical oracle, not a vLLM backend.
"""

import torch
from torch.nn import functional as F
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_interleave,
)


from .mla_update import MLAWeightUpdate, derive_mla_weights

def _rotate(attention, states, positions):
    cos, sin = attention.rotary_emb(states, positions)
    apply = (
        apply_rotary_pos_emb_interleave
        if attention.config.rope_interleave
        else apply_rotary_pos_emb
    )
    return apply(states, states, cos, sin)[0]



class DSparkMLAReference:
    def __init__(self, model):
        if model.config.draft_attn != "mla":
            raise ValueError("The reference requires an MLA draft")
        self.model = model
        self.derived = derive_mla_weights(model.config, model.state_dict())
        # Detach and clone even contiguous views, keeping derived storage
        # independent of source parameters and stable across updates.
        self.derived = {
            name: value.detach().clone() for name, value in self.derived.items()
        }
        self.revision = 0
        self.valid = True
        self._record_versions()
        self.reset()

    def _record_versions(self):
        self._versions = tuple((id(p), p._version) for p in self.model.parameters())

    def _ensure_current(self):
        if not self.valid or self._versions != tuple(
            (id(p), p._version) for p in self.model.parameters()
        ):
            raise RuntimeError(
                "MLA reference weights changed without a committed update"
            )

    def begin_weight_update(self, revision):
        return MLAWeightUpdate(self, revision)

    def update_weights(self, weights, revision):
        update = self.begin_weight_update(revision)
        try:
            update.add_bucket(weights)
            return update.commit()
        except Exception:
            update.abort()
            raise

    def reset(self):
        self.cache = []
        self.context_length = 0
        self.needs_context_rebuild = False

    def truncate_context(self, length):
        if type(length) is not int or not 0 <= length <= self.context_length:
            raise ValueError("Invalid committed context length")
        self.cache = [(c[:, :length], k[:, :, :length]) for c, k in self.cache]
        self.context_length = length

    @staticmethod
    def _project_kv(attention, hidden, positions):
        latent, rotary = attention.kv_a_proj_with_mqa(hidden).split(
            [attention.kv_lora_rank, attention.qk_rope_head_dim], dim=-1
        )
        latent = attention.kv_a_layernorm(latent)
        rotary = rotary.unsqueeze(1)
        return latent, _rotate(attention, rotary, positions)

    @torch.no_grad()
    def append_context(self, hidden_states_list, positions):
        self._ensure_current()
        context = self.model.extract_context_feature(hidden_states_list)
        if positions.shape != context.shape[:2]:
            raise ValueError("Context positions must match context features")
        updates = []
        for index, layer in enumerate(self.model.layers):
            c, k = self._project_kv(layer.self_attn, context, positions)
            if self.cache:
                old_c, old_k = self.cache[index]
                c, k = torch.cat((old_c, c), dim=1), torch.cat((old_k, k), dim=2)
            updates.append((c, k))
        self.cache = updates
        self.context_length += context.shape[1]
        self.needs_context_rebuild = False

    def _attention(self, index, hidden, positions, mask):
        attention = self.model.layers[index].self_attn
        batch, length = hidden.shape[:2]
        q = (
            (
                attention.q_b_proj(attention.q_a_layernorm(attention.q_a_proj(hidden)))
                if attention.q_lora_rank
                else attention.q_proj(hidden)
            )
            .view(batch, length, attention.num_heads, attention.qk_head_dim)
            .transpose(1, 2)
        )
        q_nope, q_rotary = q.split(
            [attention.qk_nope_head_dim, attention.qk_rope_head_dim], dim=-1
        )
        q_rotary = _rotate(attention, q_rotary, positions)
        latent, rotary = self._project_kv(attention, hidden, positions)
        if self.cache:
            context_latent, context_rotary = self.cache[index]
            latent = torch.cat((context_latent, latent), dim=1)
            rotary = torch.cat((context_rotary, rotary), dim=2)

        # Absorb K expansion into Q and V expansion into the attention output.
        # The cache itself holds only the normalized latent and rotary key.
        wk = self.derived[f"layers.{index}.self_attn.W_UK_T"]
        wv = self.derived[f"layers.{index}.self_attn.W_UV"]
        latent_query = torch.einsum("bhqd,hdr->bhqr", q_nope, wk)
        scores = torch.einsum("bhqr,bkr->bhqk", latent_query, latent)
        scores += torch.matmul(q_rotary, rotary.transpose(-2, -1))
        scores *= attention.scaling
        if mask is not None:
            if mask.dtype != torch.bool:
                raise ValueError("The reference expects a boolean visibility mask")
            scores = scores.masked_fill(~mask, -torch.inf)
        probabilities = scores.float().softmax(-1).nan_to_num().to(hidden.dtype)
        output_latent = torch.einsum("bhqk,bkr->bhqr", probabilities, latent)
        output = torch.einsum("bhqr,hrv->bhqv", output_latent, wv)
        return attention.o_proj(output.transpose(1, 2).reshape(batch, length, -1))

    @torch.no_grad()
    def forward_block(self, input_ids, positions, *, mask=None):
        self._ensure_current()
        if self.needs_context_rebuild:
            raise RuntimeError("Rebuild committed context after the MLA weight update")
        if positions.shape != input_ids.shape:
            raise ValueError("Draft positions must match input IDs")
        hidden = self.model.embed_tokens(input_ids)
        for index, layer in enumerate(self.model.layers):
            hidden = hidden + self._attention(
                index, layer.input_layernorm(hidden), positions, mask
            )
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return self.model.norm(hidden)

    @torch.no_grad()
    def logits(self, input_ids, positions, lm_head_weight, *, mask=None):
        hidden = self.forward_block(input_ids, positions, mask=mask)
        return self.model.apply_markov_logits(
            F.linear(hidden, lm_head_weight),
            prev_token_ids=input_ids,
            draft_hidden=hidden,
        )
