# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Staged weight updates for the CPU MLA numerical reference.

This intentionally stages a complete update. The device IPC implementation has
different memory and synchronization requirements and remains disabled.
"""

import torch

from verl_speco.draft_attention_runtime import MLA_WEIGHT_NAMES


def training_weight_name(name):
    prefixes = ("module.", "_orig_mod.", "model.draft_model.", "draft_model.", "model.")
    while True:
        prefix = next((p for p in prefixes if name.startswith(p)), None)
        if prefix is None:
            break
        name = name[len(prefix) :]
    return {value: key for key, value in MLA_WEIGHT_NAMES.items()}.get(name, name)


def derive_mla_weights(config, state):
    derived = {}
    kv_projections, norms = [], []
    for index in range(config.num_hidden_layers):
        prefix = f"layers.{index}.self_attn."
        weight = state[prefix + "kv_b_proj.weight"].view(
            config.num_attention_heads,
            config.qk_nope_head_dim + config.v_head_dim,
            config.kv_lora_rank,
        )
        key, value = weight.split([config.qk_nope_head_dim, config.v_head_dim], dim=1)
        derived[prefix + "W_UK_T"] = key.contiguous()
        derived[prefix + "W_UV"] = value.transpose(1, 2).contiguous()
        kv_projections.append(state[prefix + "kv_a_proj_with_mqa.weight"])
        norms.append(state[prefix + "kv_a_layernorm.weight"])
    derived["context_kv_proj.weight"] = torch.cat(kv_projections, dim=0)
    derived["context_kv_norm_weights"] = torch.stack(norms)
    return derived


class MLAWeightUpdate:
    def __init__(self, reference, revision):
        if type(revision) is not int or revision <= reference.revision:
            raise ValueError("The new weight revision must increase monotonically")
        reference._ensure_current()
        self.reference, self.revision = reference, revision
        self.base_revision = reference.revision
        self.pending = {}
        self.closed = False

    def add_bucket(self, weights):
        if self.closed:
            raise RuntimeError("Weight update is closed")
        state = self.reference.model.state_dict()
        bucket = {}
        for name, tensor in weights:
            name = training_weight_name(str(name))
            if name in self.pending or name in bucket:
                raise ValueError(f"Duplicate weight {name}")
            if name not in state:
                raise ValueError(f"Unknown weight {name}")
            target = state[name]
            if (
                tensor.shape != target.shape
                or tensor.dtype != target.dtype
                or tensor.device != target.device
            ):
                raise ValueError(f"Weight shape, dtype or device mismatch for {name}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite weight {name}")
            bucket[name] = tensor.detach().clone()
        self.pending.update(bucket)

    @torch.no_grad()
    def commit(self):
        if self.closed:
            raise RuntimeError("Weight update is closed")
        reference = self.reference
        reference._ensure_current()
        if reference.revision != self.base_revision:
            raise RuntimeError("The base weight revision changed during staging")
        required = {
            name for name, p in reference.model.named_parameters() if p.requires_grad
        }
        missing = required - self.pending.keys()
        if missing:
            raise ValueError(f"Incomplete MLA update, missing {sorted(missing)}")
        state = dict(reference.model.state_dict())
        state.update(self.pending)
        derived = derive_mla_weights(reference.model.config, state)
        for name, old in reference.derived.items():
            new = derived[name]
            if (
                old.shape != new.shape
                or old.dtype != new.dtype
                or old.device != new.device
            ):
                raise ValueError(f"Derived weight contract changed for {name}")
        # All expected validation precedes mutation. Invalidate old KV before
        # copying weights. Unexpected copy failures poison the reference so a
        # mixed generation cannot accidentally be used for inference.
        reference.reset()
        reference.valid = False
        try:
            reference.model.load_state_dict(state, strict=True, assign=False)
            for name, tensor in derived.items():
                reference.derived[name].copy_(tensor)
            reference.revision = self.revision
            reference._record_versions()
            reference.valid = True
            reference.needs_context_rebuild = True
        finally:
            self.closed = True
            self.pending.clear()
        return reference.revision

    def abort(self):
        self.pending.clear()
        self.closed = True
