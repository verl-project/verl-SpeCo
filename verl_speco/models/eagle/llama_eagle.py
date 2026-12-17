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
import os
import math
import warnings
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.models.llama.configuration_llama import LlamaConfig
# from yunchang.comm import SeqAllToAll4D

from verl_speco.models.rope_config import resolve_rope_config

from .flex_attention import (
    compile_friendly_create_block_mask,
    compile_friendly_flex_attention,
    generate_eagle3_mask,
)
from .base import Eagle3DraftModel
from ..draft_norm import eagle3_norm_before_fc, norm_flag

try:
    from flash_attn import flash_attn_func
except ImportError:
    warnings.warn(
        "flash_attn is not found; the flash attention backend is unavailable. "
        "Please install flash_attn if you want to use the flash attention backend."
    )
    flash_attn_func = None

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _eagle_torch_compile(*args, **kwargs):
    disabled = os.getenv("SPECO_EAGLE3_DISABLE_TORCH_COMPILE", "").lower()
    if disabled in {"1", "true", "yes", "on"}:
        return lambda fn: fn
    return torch.compile(*args, **kwargs)


def _get_config_value(config, key: str, default=None):
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _normalize_layer_ids(layer_ids) -> list[int] | None:
    if layer_ids is None:
        return None
    if isinstance(layer_ids, int):
        return [int(layer_ids)]
    if isinstance(layer_ids, str):
        raw = layer_ids.strip()
        if not raw:
            return None
        if raw.startswith("["):
            import json

            layer_ids = json.loads(raw)
        else:
            layer_ids = [part.strip() for part in raw.split(",") if part.strip()]
    return [int(layer_id) for layer_id in list(layer_ids)]


def _eagle3_aux_layer_ids_from_config(config) -> list[int] | None:
    eagle_config = _get_config_value(config, "eagle_config", None)
    candidates = (
        _get_config_value(eagle_config, "target_hidden_layer_ids", None),
        _get_config_value(eagle_config, "eagle_aux_hidden_state_layer_ids", None),
        _get_config_value(config, "target_hidden_layer_ids", None),
        _get_config_value(config, "eagle_aux_hidden_state_layer_ids", None),
        _get_config_value(config, "target_layer_ids", None),
    )
    for layer_ids in candidates:
        normalized = _normalize_layer_ids(layer_ids)
        if normalized is not None:
            return normalized
    return None


def resolve_eagle3_num_aux_hidden_states(config) -> int:
    num_aux_hidden_states = _get_config_value(config, "num_aux_hidden_states", None)
    if num_aux_hidden_states is None:
        layer_ids = _eagle3_aux_layer_ids_from_config(config)
        num_aux_hidden_states = len(layer_ids) if layer_ids else 3
    num_aux_hidden_states = int(num_aux_hidden_states)
    if num_aux_hidden_states <= 0:
        raise ValueError(
            f"EAGLE3 num_aux_hidden_states must be positive, got {num_aux_hidden_states}"
        )
    return num_aux_hidden_states


def validate_eagle3_attention_backend_ttt(
    attention_backend: str | None, ttt_length: int
) -> str:
    if (
        isinstance(ttt_length, bool)
        or not isinstance(ttt_length, int)
        or ttt_length < 1
    ):
        raise ValueError(
            f"EAGLE3 ttt_length must be a positive integer, got {ttt_length!r}"
        )
    if attention_backend is not None and not isinstance(attention_backend, str):
        raise ValueError("EAGLE3 attention_backend must be a string or None")
    backend = (attention_backend or "auto").strip().lower()
    if backend == "auto":
        # The EAGLE3 training forward does not provide the KV cache or 2D
        # padding mask that LlamaFlexAttention requires, so keep auto on
        # the portable SDPA path until flex training inputs are wired in.
        backend = "sdpa"
    elif backend == "flex_attention":
        raise ValueError(
            "EAGLE3 attention_backend='flex_attention' is disabled: the training "
            "forward does not provide the KV cache and 2D padding mask required "
            "by LlamaFlexAttention; use 'auto', 'sdpa', 'eager' or 'fa'."
        )
    if backend not in {"sdpa", "eager", "fa"}:
        raise ValueError(
            f"EAGLE3 attention_backend must be auto, sdpa, eager or fa, got {backend!r}"
        )
    if backend == "fa" and ttt_length > 1:
        raise ValueError(
            "EAGLE3 attention_backend='fa' only supports ttt_length=1: multi-step "
            "TTT requires gradients through softmax_lse, which flash_attn does not "
            "provide; use 'sdpa' or 'eager' for ttt_length > 1."
        )
    if backend == "fa" and flash_attn_func is None:
        raise ImportError(
            "EAGLE3 attention_backend='fa' requires flash_attn; install "
            "flash_attn or use 'auto', 'sdpa' or 'eager'."
        )
    return backend


def _is_pure_causal_attention_mask(
    attention_mask: Optional[torch.Tensor], q_len: int
) -> bool:
    if attention_mask is None:
        return True
    if attention_mask.ndim not in (2, 3, 4):
        return False
    if attention_mask.shape[-2:] != (q_len, q_len):
        return False
    causal = torch.ones(
        (q_len, q_len), dtype=torch.bool, device=attention_mask.device
    ).tril()
    lower = causal.expand_as(attention_mask)
    if attention_mask.dtype == torch.bool:
        return torch.equal(attention_mask, lower)
    if not torch.is_floating_point(attention_mask):
        return False
    masked_value = torch.finfo(attention_mask.dtype).min
    matches_causal = torch.where(
        lower,
        attention_mask == 0,
        attention_mask <= masked_value,
    )
    return bool(matches_causal.all())


# Copied from transformers.models.bart.modeling_bart._make_causal_mask
def _make_causal_mask(
    input_ids_shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    past_key_values_length: int = 0,
):
    """
    Make causal mask used for bi-directional self-attention.
    """
    bsz, tgt_len = input_ids_shape
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat(
            [
                torch.zeros(
                    tgt_len, past_key_values_length, dtype=dtype, device=device
                ),
                mask,
            ],
            dim=-1,
        )
    return mask[None, None, :, :].expand(
        bsz, 1, tgt_len, tgt_len + past_key_values_length
    )


# Copied from transformers.models.bart.modeling_bart._expand_mask
def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    """
    Expands attention_mask from `[bsz, seq_len]` to `[bsz, 1, tgt_seq_len, src_seq_len]`.
    """
    bsz, src_len = mask.size()
    tgt_len = tgt_len if tgt_len is not None else src_len

    expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)

    inverted_mask = 1.0 - expanded_mask

    return inverted_mask.masked_fill(
        inverted_mask.to(torch.bool), torch.finfo(dtype).min
    )


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@_eagle_torch_compile(dynamic=True)
def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)  # [bs, 1, seq_len, dim]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def _rotary_seq_len_for_position_ids(
    seq_len: int, position_ids: Optional[torch.Tensor]
) -> int:
    if position_ids is None or position_ids.numel() == 0:
        return int(seq_len)
    return max(int(seq_len), int(position_ids.detach().max().item()) + 1)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Applies Rotary Position Embedding with Multimodal Sections to the query and key tensors (https://qwenlm.github.io/blog/qwen2-vl/).

    Explanation:
        Multimodal 3D rotary position embedding is an extension to 1D rotary position embedding. The input embedding
        sequence contains vision (images / videos) embedding and text embedding or just contains text embedding. For
        vision embedding part, we apply rotary position embedding on temporal, height and width dimension separately.
        Here we split the channel dimension to 3 chunks for the temporal, height and width rotary position embedding.
        For text embedding part, we just apply 1D rotary position embedding. The three rotary position index (temporal,
        height and width) of text embedding is always the same, so the text embedding rotary position embedding has no
        difference with modern LLMs.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        mrope_section(`List(int)`):
            Multimodal rope section is for channel dimension of temporal, height and width in rope calculation.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    mrope_section = mrope_section * 2
    cos = torch.cat(
        [m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)
    sin = torch.cat(
        [m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1
    ).unsqueeze(unsqueeze_dim)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def prepare_decoder_attention_mask(
    attention_mask, input_shape, inputs_embeds, past_key_values_length
):
    # create causal mask
    # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
    combined_attention_mask = None
    if input_shape[-1] > 1:
        combined_attention_mask = _make_causal_mask(
            input_shape,
            inputs_embeds.dtype,
            device=inputs_embeds.device,
            past_key_values_length=past_key_values_length,
        )

    if attention_mask is not None:
        # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
        expanded_attn_mask = _expand_mask(
            attention_mask, inputs_embeds.dtype, tgt_len=input_shape[-1]
        ).to(inputs_embeds.device)
        combined_attention_mask = (
            expanded_attn_mask
            if combined_attention_mask is None
            else expanded_attn_mask + combined_attention_mask
        )

    return combined_attention_mask


class LlamaRotaryEmbedding(torch.nn.Module):
    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=None,
        low_freq_factor=None,
        high_freq_factor=None,
        orig_max_position=None,
    ):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)
        )
        # Llama3 style rotary embedding frequency scaling
        if all(
            v is not None
            for v in [
                scaling_factor,
                low_freq_factor,
                high_freq_factor,
                orig_max_position,
            ]
        ):
            logger.info(
                f"Using Llama3 style rotary embedding with scaling_factor={scaling_factor}, low_freq_factor={low_freq_factor}, high_freq_factor={high_freq_factor}, orig_max_position={orig_max_position}"
            )
            self.scaling_factor = scaling_factor
            self.low_freq_factor = low_freq_factor
            self.high_freq_factor = high_freq_factor
            self.orig_max_position = orig_max_position

            low_freq_wavelen = orig_max_position / low_freq_factor
            high_freq_wavelen = orig_max_position / high_freq_factor
            wave_len = 2 * math.pi / inv_freq

            if low_freq_factor != high_freq_factor:
                smooth = (orig_max_position / wave_len - low_freq_factor) / (
                    high_freq_factor - low_freq_factor
                )
            else:
                smooth = 0

            new_freqs = torch.where(
                wave_len < high_freq_wavelen,
                inv_freq,
                torch.where(
                    wave_len > low_freq_wavelen,
                    inv_freq / self.scaling_factor,
                    (1 - smooth) * inv_freq / self.scaling_factor + smooth * inv_freq,
                ),
            )
            inv_freq = new_freqs

        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings + 20,
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype(),
        )

    def reset_inv_freq(self, device=None, dtype=torch.float32):
        device = device if device is not None else self.inv_freq.device
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
                / self.dim
            )
        )

        if all(
            getattr(self, attr, None) is not None
            for attr in (
                "scaling_factor",
                "low_freq_factor",
                "high_freq_factor",
                "orig_max_position",
            )
        ):
            low_freq_wavelen = self.orig_max_position / self.low_freq_factor
            high_freq_wavelen = self.orig_max_position / self.high_freq_factor
            wave_len = 2 * math.pi / inv_freq
            if self.low_freq_factor != self.high_freq_factor:
                smooth = (self.orig_max_position / wave_len - self.low_freq_factor) / (
                    self.high_freq_factor - self.low_freq_factor
                )
            else:
                smooth = 0
            inv_freq = torch.where(
                wave_len < high_freq_wavelen,
                inv_freq,
                torch.where(
                    wave_len > low_freq_wavelen,
                    inv_freq / self.scaling_factor,
                    (1 - smooth) * inv_freq / self.scaling_factor + smooth * inv_freq,
                ),
            )

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        seq_len = int(
            getattr(self, "max_seq_len_cached", self.max_position_embeddings + 20)
        )
        self._set_cos_sin_cache(seq_len=seq_len, device=device, dtype=dtype)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False
        )

    @_eagle_torch_compile(dynamic=True)
    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len and seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


class LlamaLinearScalingRotaryEmbedding(LlamaRotaryEmbedding):
    """LlamaRotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
    ):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )
        t = t / self.scaling_factor

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False
        )


class LlamaDynamicNTKScalingRotaryEmbedding(LlamaRotaryEmbedding):
    """LlamaRotaryEmbedding extended with Dynamic NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla"""

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
    ):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len

        if seq_len > self.max_position_embeddings:
            base = self.base * (
                (self.scaling_factor * seq_len / self.max_position_embeddings)
                - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (
                base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )

        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False
        )


class LlamaMutiRotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
    ):
        super().__init__(dim, max_position_embeddings, base, device)
        self.scaling_factor = scaling_factor

    def forward(self, x, position_ids):
        # In contrast to other models, Qwen2_5_VL has different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
        )
        position_ids_expanded = position_ids[
            :, :, None, :
        ].float()  # shape (3, bs, 1, positions)

        device_type = (
            x.device.type
            if isinstance(x.device.type, str) and x.device.type != "mps"
            else "cpu"
        )
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.scaling_factor
            sin = emb.sin() * self.scaling_factor

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# Inverse dim formula to find dim based on number of rotations
def yarn_find_correction_dim(
    num_rotations, dim, base=10000, max_position_embeddings=2048
):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


# Find dim range bounds based on rotations
def yarn_find_correction_range(
    low_rot, high_rot, dim, base=10000, max_position_embeddings=2048
):
    low = math.floor(
        yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    )
    high = math.ceil(
        yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    )
    return max(low, 0), min(high, dim - 1)  # Clamp values just in case


def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def yarn_linear_ramp_mask(min_val, max_val, dim):
    if min_val == max_val:
        max_val += 0.001  # Prevent singularity
    linear_func = (torch.arange(dim, dtype=torch.float32) - min_val) / (
        max_val - min_val
    )
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


class LlamaYarnRotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
        original_max_position_embeddings=4096,
        beta_fast=32,
        beta_slow=1,
        mscale=1,
        mscale_all_dim=0,
    ):
        self.scaling_factor = scaling_factor
        self.original_max_position_embeddings = original_max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale = mscale
        self.mscale_all_dim = mscale_all_dim
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        dim = self.dim

        freq_extra = 1.0 / (
            self.base
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        freq_inter = 1.0 / (
            self.scaling_factor
            * self.base
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )

        low, high = yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            dim,
            self.base,
            self.original_max_position_embeddings,
        )
        inv_freq_mask = 1.0 - yarn_linear_ramp_mask(low, high, dim // 2).to(
            device=device, dtype=torch.float32
        )
        inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(seq_len, device=device, dtype=torch.float32)

        freqs = torch.outer(t, inv_freq)

        _mscale = float(
            yarn_get_mscale(self.scaling_factor, self.mscale)
            / yarn_get_mscale(self.scaling_factor, self.mscale_all_dim)
        )

        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached",
            (emb.cos() * _mscale)[None, None, :, :].to(dtype),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            (emb.sin() * _mscale)[None, None, :, :].to(dtype),
            persistent=False,
        )


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config, eager_attention: bool = False):
        super().__init__()
        self.config = config
        self.eager_attention = bool(eager_attention)
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        if hasattr(config, "head_dim"):
            self.head_dim = config.head_dim
        else:
            self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings

        self.q_proj = nn.Linear(
            self.hidden_size * 2, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size * 2, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )
        self._init_rope()

    def _init_rope(self):
        base, rope_scaling = resolve_rope_config(self.config)
        self.rope_theta = base
        self.mrope_section = None
        if rope_scaling is None:
            self.rotary_emb = LlamaRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=base,
            )
            return

        def rope_get(key, default=None):
            return rope_scaling.get(key, default)

        scaling_type = str(
            rope_get("rope_type", rope_get("type", "default")) or "default"
        ).lower()
        scaling_factor = rope_get("factor")

        if scaling_type in {"default", ""}:
            self.rotary_emb = LlamaRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=base,
            )
        elif scaling_type == "linear":
            if scaling_factor is None:
                raise ValueError(
                    "Linear RoPE scaling requires 'factor' in rope_scaling config."
                )
            self.rotary_emb = LlamaLinearScalingRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=base,
                scaling_factor=scaling_factor,
            )
        elif scaling_type == "dynamic":
            if scaling_factor is None:
                raise ValueError(
                    "Dynamic RoPE scaling requires 'factor' in rope_scaling config."
                )
            self.rotary_emb = LlamaDynamicNTKScalingRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=base,
                scaling_factor=scaling_factor,
            )
        elif scaling_type == "llama3":
            # for nv type
            self.rotary_emb = LlamaRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=base,
                scaling_factor=(scaling_factor if scaling_factor is not None else 1.0),
                low_freq_factor=rope_get("low_freq_factor"),
                high_freq_factor=rope_get("high_freq_factor"),
                orig_max_position=rope_get("original_max_position_embeddings"),
            )
        elif scaling_type == "mrope":
            if "mrope_section" not in rope_scaling:
                raise ValueError("mRoPE config requires 'mrope_section'")
            self.mrope_section = rope_scaling["mrope_section"]
            self.rotary_emb = LlamaMutiRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=base,
            )
        elif scaling_type == "yarn":
            if scaling_factor is None:
                raise ValueError(
                    "YaRN RoPE scaling requires 'factor' in rope_scaling config."
                )
            yarn_kwargs = {}
            for key in (
                "original_max_position_embeddings",
                "beta_fast",
                "beta_slow",
                "mscale",
                "mscale_all_dim",
            ):
                value = rope_get(key)
                if value is not None:
                    yarn_kwargs[key] = value
            self.rotary_emb = LlamaYarnRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=base,
                scaling_factor=scaling_factor,
                **yarn_kwargs,
            )
        else:
            raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return (
            tensor.view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_hidden: Optional[List[torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        attention_mask_is_causal_only: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        assert position_ids is not None, "position_ids must be provided"
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if cache_hidden is None:
            if isinstance(self.rotary_emb, LlamaMutiRotaryEmbedding):
                cos, sin = self.rotary_emb(query_states, position_ids)
                cos, sin = cos.to(query_states.device), sin.to(query_states.device)
                query_states, key_states = apply_multimodal_rotary_pos_emb(
                    query_states,
                    key_states,
                    cos,
                    sin,
                    self.mrope_section,
                )
            else:
                rotary_seq_len = _rotary_seq_len_for_position_ids(q_len, position_ids)
                cos, sin = self.rotary_emb(query_states, seq_len=rotary_seq_len)
                cos, sin = cos.to(query_states.device), sin.to(query_states.device)
                query_states, key_states = apply_rotary_pos_emb(
                    query_states, key_states, cos, sin, position_ids
                )

            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)

            if self.eager_attention:
                attn_weights = torch.matmul(
                    query_states, key_states.transpose(2, 3)
                ) / math.sqrt(self.head_dim)
                if attention_mask is not None:
                    if attention_mask.dtype == torch.bool:
                        attn_weights = attn_weights.masked_fill(
                            ~attention_mask, torch.finfo(attn_weights.dtype).min
                        )
                    else:
                        attn_weights = attn_weights + attention_mask
                elif q_len > 1:
                    causal_mask = torch.triu(
                        torch.ones(
                            q_len,
                            q_len,
                            dtype=torch.bool,
                            device=query_states.device,
                        ),
                        diagonal=1,
                    )
                    attn_weights = attn_weights.masked_fill(
                        causal_mask, torch.finfo(attn_weights.dtype).min
                    )
                attn_weights = nn.functional.softmax(
                    attn_weights, dim=-1, dtype=torch.float32
                ).to(query_states.dtype)
                attn_output = torch.matmul(attn_weights, value_states)
            else:
                attn_output = torch.nn.functional.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=attention_mask,
                    is_causal=attention_mask is None,
                    dropout_p=0.0,
                )

        else:
            lck = len(cache_hidden[0])
            if isinstance(self.rotary_emb, LlamaMutiRotaryEmbedding):
                cos, sin = self.rotary_emb(query_states, position_ids + lck)
                cos, sin = cos.to(query_states.device), sin.to(query_states.device)
                query_states, key_states = apply_multimodal_rotary_pos_emb(
                    query_states,
                    key_states,
                    cos,
                    sin,
                    self.mrope_section,
                )
            else:
                shifted_position_ids = position_ids + lck
                rotary_seq_len = _rotary_seq_len_for_position_ids(
                    q_len + lck, shifted_position_ids
                )
                cos, sin = self.rotary_emb(query_states, seq_len=rotary_seq_len)
                cos, sin = cos.to(query_states.device), sin.to(query_states.device)
                query_states, key_states = apply_rotary_pos_emb(
                    query_states, key_states, cos, sin, shifted_position_ids
                )

            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)

            cache_hidden[0] = cache_hidden[0] + [key_states]
            cache_hidden[1] = cache_hidden[1] + [value_states]

            cache_k = cache_hidden[0]
            cache_v = cache_hidden[1]

            k0 = cache_k[0]
            v0 = cache_v[0]

            # causal
            attn_weights = torch.matmul(query_states, k0.transpose(2, 3)) / math.sqrt(
                self.head_dim
            )
            lck = len(cache_k)

            attn_weights = attn_weights + attention_mask

            for i in range(1, lck):
                ki = cache_k[i]
                qi = query_states
                kiq = ki

                attn_weightsi = (qi * kiq).sum(-1) / math.sqrt(self.head_dim)
                attn_weights = torch.cat(
                    (attn_weights, attn_weightsi[..., None]), dim=-1
                )

            # upcast attention to fp32
            attn_weights = nn.functional.softmax(
                attn_weights, dim=-1, dtype=torch.float32
            ).to(query_states.dtype)
            attn_weights0 = attn_weights[..., :q_len]

            attn_output = torch.matmul(attn_weights0, v0)

            for i in range(1, lck):
                vi = cache_v[i]
                attn_weightsi = attn_weights[..., q_len + i - 1]
                attn_outputi = attn_weightsi[..., None] * vi
                attn_output = attn_output + attn_outputi

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.head_dim * self.num_heads)

        attn_output = self.o_proj(attn_output)

        return attn_output


class LlamaFlexAttention(LlamaAttention):
    """
    Attention layer implemented with flex attention. We keep the parameters consistent with LlamaAttention.
    The used parameters are:
        - hidden_states: input hidden states
        - attention_mask: attention mask not expanded, straight from data loader.
        - position_ids: position ids
        - past_key_values: dynamic cache used for storing past key and value states.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_hidden: Optional[List[torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        attention_mask_is_causal_only: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        assert position_ids is not None, "position_ids must be provided"
        assert attention_mask is not None, "attention_mask must be provided"
        assert past_key_values is not None, "past_key_values must be provided"
        bsz, q_len, _ = hidden_states.size()

        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        lck = past_seen_tokens // q_len
        if isinstance(self.rotary_emb, LlamaMutiRotaryEmbedding):
            cos, sin = self.rotary_emb(query_states, position_ids + lck)
            cos, sin = cos.to(query_states.device), sin.to(query_states.device)
            query_states, key_states = apply_multimodal_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                self.mrope_section,
            )
        else:
            shifted_position_ids = position_ids + lck
            rotary_seq_len = _rotary_seq_len_for_position_ids(
                q_len + lck, shifted_position_ids
            )
            cos, sin = self.rotary_emb(query_states, seq_len=rotary_seq_len)
            cos, sin = cos.to(query_states.device), sin.to(query_states.device)
            # Keep positions ids aligned when padding so the KV cache is unaffected.
            query_states, key_states = apply_rotary_pos_emb(
                query_states, key_states, cos, sin, shifted_position_ids
            )

        cache_position: torch.Tensor = torch.arange(
            past_seen_tokens, past_seen_tokens + q_len, device=hidden_states.device
        )
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}

        key_cache, value_cache = past_key_values.update(
            key_states,
            value_states,
            layer_idx=0,  # TODO: support multiple layers
            cache_kwargs=cache_kwargs,
        )

        seq_lengths = attention_mask.sum(dim=-1)
        # Shrink the attention mask to align with the padding to the right.
        # This is equivalent to the shrinking logic in eagle3.py
        seq_lengths -= lck
        # TODO: Remove the usage of uncompiled create_block_mask after
        # https://github.com/pytorch/pytorch/issues/160018
        if q_len <= 128:
            create_block_mask_func = create_block_mask
            flex_attention_func = flex_attention
        else:
            create_block_mask_func = compile_friendly_create_block_mask
            flex_attention_func = compile_friendly_flex_attention

        block_mask = create_block_mask_func(
            mask_mod=generate_eagle3_mask(
                seq_lengths=seq_lengths,
                Q_LEN=q_len,
                KV_LEN=key_cache.shape[-2],
                lck=lck,
            ),
            B=bsz,
            H=1,  # Rely on broadcast
            Q_LEN=q_len,
            KV_LEN=key_cache.shape[-2],
            device=query_states.device,
        )
        attn_output = flex_attention_func(
            query=query_states,
            key=key_cache.contiguous(),
            value=value_cache.contiguous(),
            block_mask=block_mask,
            enable_gqa=True,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.head_dim * self.num_heads)
        attn_output = self.o_proj(attn_output)
        return attn_output


class LlamaFlashAttention(LlamaAttention):
    """
    Attention layer implemented with flash attention. We keep the parameters consistent with LlamaAttention.
    The used parameters are:
        - hidden_states: input hidden states
        - position_ids: position ids
        - attention_mask: only pure causal masks use flash; others fall back to SDPA
        - attention_mask_is_causal_only: optional precomputed mask classification
          from LlamaForCausalLMEagle3.forward; direct callers leave it None and
          pay the one-time mask probe.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_hidden: Optional[List[torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        attention_mask_is_causal_only: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if cache_hidden is not None:
            raise ValueError(
                "LlamaFlashAttention only supports ttt_length=1 (cache_hidden must "
                "be None); multi-step TTT requires softmax_lse gradients that "
                "flash_attn does not provide."
            )
        q_len = hidden_states.size(1)
        if attention_mask_is_causal_only is None:
            attention_mask_is_causal_only = _is_pure_causal_attention_mask(
                attention_mask, q_len
            )
        if not attention_mask_is_causal_only:
            return super().forward(
                hidden_states=hidden_states,
                cache_hidden=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )
        assert position_ids is not None, "position_ids must be provided"
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        )
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        )

        if isinstance(self.rotary_emb, LlamaMutiRotaryEmbedding):
            cos, sin = self.rotary_emb(query_states, position_ids)
            cos, sin = cos.to(query_states.device), sin.to(query_states.device)
            query_states, key_states = apply_multimodal_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                self.mrope_section,
                unsqueeze_dim=2,
            )
        else:
            rotary_seq_len = _rotary_seq_len_for_position_ids(q_len, position_ids)
            cos, sin = self.rotary_emb(query_states, seq_len=rotary_seq_len)
            cos, sin = cos.to(query_states.device), sin.to(query_states.device)
            query_states, key_states = apply_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                position_ids,
                unsqueeze_dim=2,
            )

        assert flash_attn_func is not None, (
            "flash_attn is not installed, please install flash_attn if you want to use the flash attention backend"
        )
        attn_output = flash_attn_func(
            query_states,
            key_states,
            value_states,
            dropout_p=0.0,
            softmax_scale=1.0 / math.sqrt(self.head_dim),
            causal=True,
        )
        attn_output = attn_output.reshape(bsz, q_len, self.head_dim * self.num_heads)
        attn_output = self.o_proj(attn_output)
        return attn_output


# class LlamaUSPFlashAttention(LlamaAttention):
#     """
#     LlamaUSPFlashAttention with Trainable Ring Attention & Correct Eagle3 Branch Merging.
#     """

#     def __init__(self, config):
#         super().__init__(config)
#         assert (
#             dist.is_initialized()
#         ), f"LlamaUSPAttention requires torch.distributed; call init_distributed first."
#         if isinstance(self.rotary_emb, LlamaMutiRotaryEmbedding):
#             raise NotImplementedError(
#                 f"LlamaMutiRotaryEmbedding is currently not supported for LlamaUSPFlashAttention."
#             )
#         # self.ring_pg = get_sp_ring_group()
#         # self.ulysses_pg = get_sp_ulysses_group()
#         self.sp_ring_degree = torch.distributed.get_world_size(self.ring_pg)
#         self.sp_ulysses_degree = torch.distributed.get_world_size(self.ulysses_pg)
#         self.ring_rank = torch.distributed.get_rank(self.ring_pg)

#         self.scatter_idx = 2
#         self.gather_idx = 1
#         self.use_sync = False

#     def forward(
#         self,
#         hidden_states: torch.Tensor,
#         cache_hidden: Optional[List[torch.Tensor]] = None,
#         attention_mask: Optional[torch.Tensor] = None,
#         position_ids: Optional[torch.LongTensor] = None,
#         past_key_values: Optional[Cache] = None,
#         output_attentions: bool = False,
#         use_cache: bool = False,
#     ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

#         bsz, q_len, _ = hidden_states.size()
#         local_q_len = q_len

#         # =============================================================
#         # 1. Projections & Ulysses Scatter
#         # =============================================================
#         query_states = self.q_proj(hidden_states)
#         query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
#         query_states = SeqAllToAll4D.apply(
#             self.ulysses_pg,
#             query_states,
#             self.scatter_idx,
#             self.gather_idx,
#             self.use_sync,
#         )

#         key_states = self.k_proj(hidden_states)
#         key_states = key_states.view(
#             bsz, q_len, self.num_key_value_heads, self.head_dim
#         )
#         key_states = SeqAllToAll4D.apply(
#             self.ulysses_pg,
#             key_states,
#             self.scatter_idx,
#             self.gather_idx,
#             self.use_sync,
#         )

#         value_states = self.v_proj(hidden_states)
#         value_states = value_states.view(
#             bsz, q_len, self.num_key_value_heads, self.head_dim
#         )
#         value_states = SeqAllToAll4D.apply(
#             self.ulysses_pg,
#             value_states,
#             self.scatter_idx,
#             self.gather_idx,
#             self.use_sync,
#         )

#         current_q_len = query_states.shape[1]
#         local_num_heads = query_states.shape[2]

#         # Global length calculation (for RoPE)
#         global_q_len = q_len * self.sp_ring_degree * self.sp_ulysses_degree
#         # =============================================================
#         # 2. RoPE & Cache Management
#         # =============================================================
#         lck = 0 if cache_hidden is None else len(cache_hidden[0])

#         cos, sin = self.rotary_emb(query_states, seq_len=global_q_len + lck)
#         cos, sin = cos.to(query_states.device), sin.to(query_states.device)
#         query_states, key_states = apply_rotary_pos_emb(
#             query_states, key_states, cos, sin, position_ids + lck, unsqueeze_dim=2
#         )

#         # Update Cache (Eagle3 Logic: Cache is a list of tensors for tree branches)
#         if cache_hidden is not None:
#             cache_hidden[0] = cache_hidden[0] + [key_states]
#             cache_hidden[1] = cache_hidden[1] + [value_states]
#             cache_k = cache_hidden[0]
#             cache_v = cache_hidden[1]
#         else:
#             cache_k = [key_states]
#             cache_v = [value_states]

#         # =============================================================
#         # 3. Hybrid Attention Computation
#         # =============================================================

#         # 3.1 Main Sequence (Ring Attention)
#         out_ring, lse_ring, _ = ring_flash_attn_func(
#             query_states,
#             cache_k[0],
#             cache_v[0],
#             dropout_p=0.0,
#             softmax_scale=1.0 / math.sqrt(self.head_dim),
#             causal=True,
#             window_size=(-1, -1),
#             alibi_slopes=None,
#             deterministic=False,
#             return_attn_probs=True,
#             group=self.ring_pg,
#         )

#         if lse_ring.dim() == 3 and lse_ring.shape[1] == local_num_heads:
#             acc_lse = lse_ring.transpose(1, 2).contiguous()  # -> [B, S, H]
#         else:
#             acc_lse = lse_ring

#         assert (
#             acc_lse.shape[1] == current_q_len
#         ), f"LSE seq_len {acc_lse.shape[1]} mismatch with Query seq_len {current_q_len}"

#         acc_out = out_ring

#         # 3.2 Extras Branches (Eagle3 Point-wise Update)
#         if len(cache_k) > 1:
#             num_kv_heads_local = cache_k[0].shape[2]
#             local_groups = local_num_heads // num_kv_heads_local

#             q_shape_expanded = (
#                 bsz,
#                 current_q_len,
#                 num_kv_heads_local,
#                 local_groups,
#                 self.head_dim,
#             )
#             qi_reshaped = query_states.view(q_shape_expanded)  # [B, S, KV, G, D]

#             for i in range(1, len(cache_k)):
#                 ki = cache_k[i]  # [B, S, KV, D]
#                 vi = cache_v[i]  # [B, S, KV, D]

#                 ki_expanded = ki.unsqueeze(-2)  # [B, S, KV, 1, D]

#                 # Dot Product: [B, S, KV, G]
#                 score_i = (qi_reshaped * ki_expanded).sum(-1) / math.sqrt(self.head_dim)

#                 # Flatten back to [B, S, H_local]
#                 step_lse = score_i.view(bsz, current_q_len, -1)

#                 vi_expanded = vi.unsqueeze(-2)
#                 step_out = vi_expanded.expand(q_shape_expanded).reshape(acc_out.shape)

#                 # Online Softmax Update
#                 new_lse = torch.logaddexp(acc_lse, step_lse)

#                 acc_out = acc_out * torch.exp(acc_lse - new_lse).unsqueeze(
#                     -1
#                 ) + step_out * torch.exp(step_lse - new_lse).unsqueeze(-1)

#                 acc_lse = new_lse

#         attn_output = acc_out.to(query_states.dtype)

#         # =============================================================
#         # 4. Ulysses Gather & Output Projection
#         # =============================================================
#         attn_output = SeqAllToAll4D.apply(
#             self.ulysses_pg,
#             attn_output,
#             self.gather_idx,  # Scatter idx: 1 (Seq)
#             self.scatter_idx,  # Gather idx: 2 (Heads)
#             self.use_sync,
#         )

#         attn_output = attn_output.reshape(
#             bsz, local_q_len, self.head_dim * self.num_heads
#         )
#         attn_output = self.o_proj(attn_output)

#         return attn_output


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        pretraining_tp = int(getattr(self.config, "pretraining_tp", 1))
        if pretraining_tp > 1:
            slice = self.intermediate_size // pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [F.linear(x, gate_proj_slices[i]) for i in range(pretraining_tp)],
                dim=-1,
            )
            up_proj = torch.cat(
                [F.linear(x, up_proj_slices[i]) for i in range(pretraining_tp)],
                dim=-1,
            )

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=2)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i])
                for i in range(pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    @_eagle_torch_compile(dynamic=True)
    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config, attention_backend: str = "sdpa"):
        super().__init__()
        self.hidden_size = config.hidden_size

        if attention_backend == "sdpa":
            self.self_attn = LlamaAttention(config=config)
        elif attention_backend == "eager":
            self.self_attn = LlamaAttention(config=config, eager_attention=True)
        elif attention_backend == "flex_attention":
            raise ValueError(
                "EAGLE3 attention_backend='flex_attention' is disabled: the training "
                "forward does not provide the KV cache and 2D padding mask required "
                "by LlamaFlexAttention."
            )
        elif attention_backend == "fa":
            self.self_attn = LlamaFlashAttention(config=config)
        # elif attention_backend == "usp":
        #     self.self_attn = LlamaUSPFlashAttention(config=config)
        else:
            raise ValueError(f"Unknown attention backend {attention_backend}")

        self.attention_backend = attention_backend
        self.mlp = LlamaMLP(config)
        # self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.hidden_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # if self.index!=0:

        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        input_emb: torch.Tensor,
        hidden_states: torch.Tensor,
        cache_hidden: Optional[List[List[torch.Tensor]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        attention_mask_is_causal_only: Optional[bool] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*): attention mask of size
                `(batch, 1, tgt_len, src_len)` where padding elements are indicated by very large negative values.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_values (`Cache`, *optional*): cached past key and value projection states
        """

        residual = hidden_states

        hidden_states = self.hidden_norm(hidden_states)
        input_emb = self.input_layernorm(input_emb)

        hidden_states = torch.cat((input_emb, hidden_states), dim=-1)
        # Self Attention
        cached_steps = len(cache_hidden[0]) if cache_hidden is not None else 0
        hidden_states = self.self_attn(
            cache_hidden=cache_hidden,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            attention_mask_is_causal_only=attention_mask_is_causal_only,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        new_kv = None
        if cache_hidden is not None and len(cache_hidden[0]) > cached_steps:
            new_kv = cache_hidden[0][-1], cache_hidden[1][-1]
        return hidden_states, new_kv


class LlamaForCausalLMEagle3(Eagle3DraftModel):
    config_class = LlamaConfig
    _no_split_modules = ["LlamaDecoderLayer"]

    def __init__(self, config, quant_config=None, attention_backend=None) -> None:
        super().__init__(config)

        self.config = config
        self.quant_config = quant_config
        requested_backend = (
            getattr(config, "attention_backend", "auto")
            if attention_backend is None
            or (isinstance(attention_backend, str) and attention_backend == "")
            else attention_backend
        )
        self.attention_backend = validate_eagle3_attention_backend_ttt(
            requested_backend, 1
        )

        self.vocab_size = config.vocab_size
        self.draft_vocab_size = getattr(config, "draft_vocab_size", config.vocab_size)
        self.target_hidden_size = getattr(
            config, "target_hidden_size", config.hidden_size
        )
        self.num_aux_hidden_states = resolve_eagle3_num_aux_hidden_states(config)
        pad = config.pad_token_id
        if pad is not None and (
            isinstance(pad, bool)
            or not isinstance(pad, int)
            or not 0 <= pad < self.vocab_size
        ):
            raise ValueError(
                "EAGLE3 pad_token_id must be None or an integer in [0, vocab_size)"
            )
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, pad)
        self.midlayer = LlamaDecoderLayer(
            config, attention_backend=self.attention_backend
        )

        self.fc = torch.nn.Linear(
            self.target_hidden_size * self.num_aux_hidden_states,
            config.hidden_size,
            bias=False,
        )
        self.norm_before_fc = eagle3_norm_before_fc(config)
        self.input_norm = (
            LlamaRMSNorm(self.fc.in_features, eps=config.rms_norm_eps)
            if self.norm_before_fc
            else None
        )
        self.norm_output = norm_flag(
            getattr(config, "norm_output", None), "norm_output"
        )
        if norm_flag(getattr(config, "fc_norm", None), "fc_norm"):
            self.fc_norm = nn.ModuleList(
                [
                    LlamaRMSNorm(self.target_hidden_size, eps=config.rms_norm_eps)
                    for _ in range(self.num_aux_hidden_states)
                ]
            )
        else:
            self.fc_norm = None

        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, self.draft_vocab_size, bias=False)

        self.post_init()

        # Create vocab buffers. d2t holds OFFSETS, not absolute ids: the target id
        # of draft id i is `i + d2t[i]`. That is what
        # `preprocessing.process_token_dict_to_mappings` emits (`used_tokens[i] - i`)
        # and what the serving engines apply, so the identity mapping used when no
        # frequency mapping is supplied is all zeros.
        t2d = torch.zeros(self.vocab_size, dtype=torch.bool)
        t2d[: self.draft_vocab_size] = True
        d2t = torch.zeros(self.draft_vocab_size, dtype=torch.int64)
        self.register_buffer("t2d", t2d)
        self.register_buffer("d2t", d2t)

    def reset_rope_buffers(self, dtype=torch.float32) -> int:
        reset_count = 0
        device = next(self.parameters()).device
        for module in self.modules():
            reset_inv_freq = getattr(module, "reset_inv_freq", None)
            if module is not self and callable(reset_inv_freq):
                reset_inv_freq(device=device, dtype=dtype)
                reset_count += 1
        return reset_count

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        ttt_length: int = 1,
        *,
        hidden_states_sanitized: bool = False,
    ):
        """
        Arguments:
            hidden_states (`torch.FloatTensor`): concatenated target aux hidden states of shape
                `(batch, seq_len, target_hidden_size * num_aux_hidden_states)`
            input_ids (`torch.LongTensor`): input ids of shape `(batch, seq_len)`
            attention_mask: (batch, seq_len), zero for padding. If omitted,
                padding is inferred from pad_token_id when configured. Pass an
                explicit mask to distinguish real EOS tokens sharing the PAD ID.
            hidden_states_sanitized: the trainer already zeroed masked rows using
                the explicit attention mask. Ignored for inferred padding.
            position_ids (`torch.LongTensor`, *optional*): (batch or 1, seq_len).
                Multimodal RoPE requires (3, batch or 1, seq_len).
            ttt_length (`int`): 棰勬祴闀垮害
        """
        validate_eagle3_attention_backend_ttt(self.attention_backend, ttt_length)
        if ttt_length == 1:
            logger.info("using ttt_length 1, no need to cache hidden states")
            cache_hidden = None
        else:
            logger.info(f"using ttt_length {ttt_length}, caching hidden states")
            cache_hidden = [[], []]

        batch_size, seq_length, _ = hidden_states.size()

        # make position ids
        device = hidden_states.device

        # Padding can contain non-finite values. Mask before RMSNorm and the
        # projection, since a zero loss weight cannot prevent NaN gradients.
        # Prompt tokens with zero loss weight still provide attention context.
        for name, tensor in (
            ("input_ids", input_ids),
            ("loss_mask", loss_mask),
            ("attention_mask", attention_mask),
        ):
            if tensor is not None and tensor.shape != (batch_size, seq_length):
                raise ValueError(f"EAGLE3 {name} must have shape [batch, sequence]")
        # Position IDs may be shared across the batch. Multimodal RoPE
        # additionally needs one grid each for time, height and width.
        if isinstance(self.midlayer.self_attn.rotary_emb, LlamaMutiRotaryEmbedding):
            if position_ids is None or position_ids.shape not in (
                (3, 1, seq_length),
                (3, batch_size, seq_length),
            ):
                raise ValueError(
                    "EAGLE3 mRoPE position_ids must have shape [3, batch or 1, sequence]"
                )
        elif position_ids is not None and position_ids.shape not in (
            (1, seq_length),
            (batch_size, seq_length),
        ):
            raise ValueError(
                "EAGLE3 position_ids must have shape [batch or 1, sequence]"
            )

        if attention_mask is not None:
            valid = attention_mask.to(device).eq(1)
        elif self.embed_tokens.padding_idx is not None:
            pad = self.embed_tokens.padding_idx
            eos = getattr(self.config, "eos_token_id", None)
            if pad == eos or (isinstance(eos, (list, tuple)) and pad in eos):
                warnings.warn(
                    "EAGLE3 PAD and EOS share an ID. Without attention_mask all "
                    "occurrences are treated as padding. Pass attention_mask to retain real EOS tokens.",
                    stacklevel=2,
                )
            valid = input_ids.ne(pad).to(device)
        else:
            valid = None
        if valid is not None and (
            attention_mask is None or not hidden_states_sanitized
        ):
            hidden_states = hidden_states.masked_fill(~valid.unsqueeze(-1), 0)
        current_hidden_states = self.project_hidden_states(hidden_states)

        if position_ids is None:
            if past_key_value is not None:
                past_length = past_key_value.get_usable_length(seq_length)
            else:
                past_length = 0
            position_ids = torch.arange(
                past_length, seq_length + past_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0)

        # Attention and supervision must agree on which positions are padding.
        valid_was_none = valid is None
        if valid_was_none:
            valid = torch.ones(
                (batch_size, seq_length), dtype=torch.bool, device=device
            )
        attention_mask_is_causal_only = None
        if self.attention_backend == "fa":
            attention_mask_is_causal_only = valid_was_none or bool(valid.all().item())
        elif (
            self.attention_backend == "sdpa"
            and ttt_length == 1
            and past_key_value is None
        ):
            # Only skip a 2D padding mask when all positions are visible.
            # Avoid reading tensor values while compiling or tracing a graph.
            attention_mask_is_causal_only = valid_was_none or (
                valid.shape == (batch_size, seq_length)
                and not torch.compiler.is_compiling()
                and not torch.jit.is_tracing()
                and bool(valid.all().item())
            )
        if attention_mask_is_causal_only is True:
            # FlashAttention and single-step SDPA handle causality internally.
            # An explicit dense mask can prevent dispatch to a fused kernel.
            attention_mask = None
        else:
            attention_mask = prepare_decoder_attention_mask(
                valid, (batch_size, seq_length), hidden_states, 0
            )

        current_position_mask = valid.float().unsqueeze(-1)
        current_loss_mask = loss_mask
        current_input_ids = input_ids

        all_step_logits = []
        all_step_loss_masks = []
        all_step_position_masks = []

        # TTT澶氭寰幆
        for idx in range(ttt_length):
            is_last = idx == ttt_length - 1

            inputs_embeds = self.embed_input_ids(current_input_ids)

            # run the draft model backbone
            current_hidden_states = self.backbone(
                input_embeds=inputs_embeds,
                hidden_states=current_hidden_states,
                cache_hidden=cache_hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                output_attentions=False,
                use_cache=False,
                attention_mask_is_causal_only=attention_mask_is_causal_only,
            )

            # The head always consumes post-norm features. The checkpoint
            # determines which state is carried across prediction depths.
            normalized, logits = self._norm_and_logits(current_hidden_states)
            if self.norm_output:
                current_hidden_states = normalized

            # 淇濆瓨褰撳墠鐘舵€佷緵澶栧眰Loss浣跨敤
            all_step_logits.append(logits)
            all_step_loss_masks.append(current_loss_mask)
            all_step_position_masks.append(current_position_mask)

            # 鏇存柊 Mask 鍜?Input
            if not is_last:
                # 鍘熷洜锛氫负浜嗘ā鎷熲€滈娴嬩笅涓€涓瘝鈥濈殑杩囩▼锛屾垜浠渶瑕佸皢杈撳叆搴忓垪鍚戝彸骞崇Щ銆?
                # 杩欐牱鍦?idx+1 姝ユ椂锛屾ā鍨嬪疄闄呬笂鏄湪鍩轰簬 Token[n+idx] 棰勬祴 Token[n+idx+1]
                current_input_ids = self._shift_right(current_input_ids)
                current_loss_mask = self._shift_right(current_loss_mask)
                # A prediction needs a valid origin and every intervening token.
                # Shifting alone would promote left padding or bridge a gap.
                current_position_mask = current_position_mask * self._shift_right(
                    current_position_mask
                )

        return {
            "logits": all_step_logits,
            "loss_masks": all_step_loss_masks,
            "position_masks": all_step_position_masks,
            "last_hidden_states": current_hidden_states,
        }

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        expected_hidden_size = self.target_hidden_size * self.num_aux_hidden_states
        if hidden_states.size(-1) != expected_hidden_size:
            raise ValueError(
                f"EAGLE3 expects hidden_states last dim {expected_hidden_size}, "
                f"got {hidden_states.size(-1)} "
                f"(target_hidden_size={self.target_hidden_size}, "
                f"num_aux_hidden_states={self.num_aux_hidden_states})"
            )
        if self.input_norm is not None:
            hidden_states = self.input_norm(hidden_states)
        if self.fc_norm is not None:
            chunks = hidden_states.chunk(self.num_aux_hidden_states, dim=-1)
            hidden_states = torch.cat(
                [norm(chunk) for norm, chunk in zip(self.fc_norm, chunks)], dim=-1
            )
        return self.fc(hidden_states)

    def _norm_and_logits(
        self, hidden_states: torch.Tensor, *, hidden_is_post_norm: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = hidden_states if hidden_is_post_norm else self.norm(hidden_states)
        return features, self.lm_head(features)

    def compute_logits(
        self, hidden_states: torch.Tensor, *, hidden_is_post_norm: bool = False
    ) -> torch.Tensor:
        _, logits = self._norm_and_logits(
            hidden_states, hidden_is_post_norm=hidden_is_post_norm
        )
        return logits

    def backbone(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        cache_hidden: list[list[torch.Tensor]] | None,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = True,
        attention_mask_is_causal_only: Optional[bool] = None,
    ) -> torch.Tensor:
        # FSDP2 reconstructs the input containers when it adds autograd hooks.
        # Return the new cache tensors through the wrapped layer's output.
        hidden_states, new_kv = self.midlayer(
            input_emb=input_embeds,
            hidden_states=hidden_states,
            cache_hidden=cache_hidden.copy() if cache_hidden is not None else None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            use_cache=use_cache,
            attention_mask_is_causal_only=attention_mask_is_causal_only,
        )
        if cache_hidden is not None and new_kv is not None:
            key_states, value_states = new_kv
            cache_hidden[0].append(key_states)
            cache_hidden[1].append(value_states)
        return hidden_states

    def _shift_right(self, x: torch.Tensor):
        """瀹炵幇 Teacher Forcing 涓嬬殑鍙崇Щ濉厖锛氳垗寮冮浣嶏紝鏈綅琛?"""
        # x: (batch, seq) -> (batch, seq)
        # 閫昏緫锛氬皢搴忓垪鏁翠綋鍚戝乏鎺ㄤ竴鏍硷紝妯℃嫙搴忓垪鐨勬杩?
        return torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], dim=1)
