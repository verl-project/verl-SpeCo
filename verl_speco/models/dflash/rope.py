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
"""Rotary embeddings shared by GQA and MLA draft attention."""

import math
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

DEFAULT_ROPE_THETA = 10000.0
_UNSCALED_ROPE_TYPES = frozenset({"default", "", "mrope"})


class DFlashRotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 32768,
        base: float = 10000.0,
        rope_parameters: Optional[dict] = None,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.attention_scaling = 1.0
        rope_type = "default"
        if isinstance(rope_parameters, dict):
            rope_type = str(rope_parameters.get("rope_type") or "default")
        if rope_type in _UNSCALED_ROPE_TYPES:
            inv_freq = 1.0 / (
                self.base ** (torch.arange(0, self.dim, 2).float() / self.dim)
            )
        else:
            # Delegate to transformers so the draft rotary matches the upstream
            # YaRN/linear/llama3 frequencies and the attention-factor scaling.
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            if rope_type not in ROPE_INIT_FUNCTIONS:
                raise ValueError(
                    f"Unsupported rope_type={rope_type!r} for the DFlash draft rotary"
                )
            rope_kwargs = dict(rope_parameters or {})
            rope_kwargs["rope_theta"] = base
            rope_kwargs["rope_type"] = rope_type
            rope_config = PretrainedConfig(
                rope_parameters=rope_kwargs,
                hidden_size=self.dim,
                head_dim=self.dim,
                num_attention_heads=1,
                max_position_embeddings=max_position_embeddings,
            )
            inv_freq, self.attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](
                rope_config, device="cpu", seq_len=max_position_embeddings
            )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(
            max_position_embeddings + 20, self.inv_freq.device, torch.float32
        )

    def _set_cos_sin_cache(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached",
            (emb.cos() * self.attention_scaling)[None, None, :, :].to(dtype),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            (emb.sin() * self.attention_scaling)[None, None, :, :].to(dtype),
            persistent=False,
        )

    def at_positions(self, x: torch.Tensor, positions: torch.Tensor):
        # Compute only requested absolute positions. This avoids data-dependent
        # cache resizing and host synchronization inside compiled training.
        with torch.autocast(device_type=x.device.type, enabled=False):
            angles = (
                positions.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
                * self.inv_freq.float()
            )
            angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
            return tuple(
                (value * self.attention_scaling).to(dtype=x.dtype)
                for value in (angles.cos(), angles.sin())
            )

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_neox(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """NeoX-style rotary where the two halves of the last dim are paired."""
    return (x * cos) + (rotate_half(x) * sin)


def _apply_rotary_interleaved(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """DeepSeek-style rotary where adjacent dims ``(x0, x1), (x2, x3)`` are paired.

    ``cos``/``sin`` are ``cat(freqs, freqs)``; the first half holds the per-pair
    angle. Computed directly on the even/odd slices, matching upstream.
    """
    cos = cos[..., : cos.shape[-1] // 2]
    sin = sin[..., : sin.shape[-1] // 2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    # Interleave the rotated even/odd pairs back into adjacent channels; a plain
    # ``cat`` would place all even outputs before all odd ones.
    return torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).flatten(-2)


def _yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_apply_mscale(rope_parameters: Optional[dict], base_scale: float) -> float:
    """Replicate the upstream DeepSeek-V3 YaRN attention scaling."""
    if not isinstance(rope_parameters, dict):
        return base_scale
    if str(rope_parameters.get("rope_type") or "default") in _UNSCALED_ROPE_TYPES:
        return base_scale
    factor = float(rope_parameters.get("factor", 1.0))
    mscale_all_dim = float(rope_parameters.get("mscale_all_dim", 0.0))
    if mscale_all_dim:
        base_scale = base_scale * _yarn_get_mscale(factor, mscale_all_dim) ** 2
    return base_scale
