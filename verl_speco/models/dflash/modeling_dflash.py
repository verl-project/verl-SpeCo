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
import contextlib
import math
import os
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import PretrainedConfig, PreTrainedModel

from ..eagle.base import resolve_embedding_key
from .configuration_dflash import DFlashConfig, resolve_rope_theta
from .flex_attention import compile_friendly_flex_attention


class DFlashRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class DFlashRotaryEmbedding(nn.Module):
    # Cap eager cos/sin cache pre-allocation so 1M-context targets (e.g. Qwen4
    # with max_position_embeddings=1048576 and head_dim=256) do not materialize
    # multi-gigabyte unused buffers per draft layer at init; ``forward()``
    # extends the cache dynamically whenever a longer sequence is requested.
    _MAX_INITIAL_CACHE_LEN = 32768

    def __init__(
        self, dim: int, max_position_embeddings: int = 32768, base: float = 10000.0
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = self._compute_inv_freq()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        initial_cache_len = min(
            max(int(max_position_embeddings) + 20, 1),
            self._MAX_INITIAL_CACHE_LEN,
        )
        self._set_cos_sin_cache(initial_cache_len, self.inv_freq.device, torch.float32)

    def _compute_inv_freq(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return 1.0 / (
            self.base
            ** (
                torch.arange(0, self.dim, 2, device=device, dtype=torch.float32)
                / self.dim
            )
        )

    def _set_cos_sin_cache(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ):
        self.max_seq_len_cached = seq_len
        # Recompute inv_freq and position indices in FP32 with autocast disabled
        # so casting the drafter to BF16/FP16 cannot quantize inv_freq or
        # collapse positions > 32768 when extending the capped initial cache.
        autocast_ctx = (
            torch.autocast(device_type=device.type, enabled=False)
            if device.type != "meta"
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            inv_freq = (
                self.inv_freq.to(device=device, dtype=torch.float32)
                if self.inv_freq.dtype == torch.float32
                else self._compute_inv_freq(device=device)
            )
            t = torch.arange(
                self.max_seq_len_cached, device=device, dtype=torch.float32
            )
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()[None, None, :, :].to(dtype)
            sin = emb.sin()[None, None, :, :].to(dtype)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def reset_buffers(self, device: Optional[torch.device] = None) -> None:
        """Recompute non-persistent RoPE buffers (e.g. after meta-device init)."""
        target_device = self.inv_freq.device if device is None else device
        inv_freq = self._compute_inv_freq(device=target_device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        initial_cache_len = min(
            max(int(self.max_position_embeddings) + 20, 1),
            self._MAX_INITIAL_CACHE_LEN,
        )
        self._set_cos_sin_cache(initial_cache_len, target_device, torch.float32)

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(
                seq_len=seq_len, device=x.device, dtype=torch.float32
            )
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def build_target_layer_ids(num_target_layers: int, num_hidden_layers: int) -> list[int]:
    """Select uniformly spaced target layers following the TorchSpec DFlash convention.

    The TorchSpec window (``1 .. num_hidden_layers - 3``) only exists for deep
    targets. A shallow (mostly tiny-test) target would otherwise produce a
    negative or repeated id there, so keep the historical spacing when it is a
    valid decoder-indexed plan and spread over every layer only when it is not.
    """
    if num_target_layers < 1:
        raise ValueError("num_target_layers must be >= 1")
    if num_hidden_layers < 1:
        raise ValueError("num_hidden_layers must be >= 1")
    if num_target_layers == 1:
        return [num_hidden_layers // 2]
    start = 1
    end = num_hidden_layers - 3
    span = end - start
    layer_ids = [
        int(round(start + (i * span) / (num_target_layers - 1)))
        for i in range(num_target_layers)
    ]
    if all(0 <= layer_id < num_hidden_layers for layer_id in layer_ids) and len(
        set(layer_ids)
    ) == len(layer_ids):
        return layer_ids
    span = num_hidden_layers - 1
    return [
        int(round((i * span) / (num_target_layers - 1)))
        for i in range(num_target_layers)
    ]


def validate_target_layer_ids(
    target_layer_ids: list[int],
    target_num_hidden_layers: int,
) -> list[int]:
    """Validate decoder-indexed target layers before they build the FC input.

    Duplicate IDs silently concatenate the same hidden state twice, while an
    out-of-range decoder ID reads the wrong layer or fails much later. The final
    transformer layer is decoder ID ``num_hidden_layers - 1``; vLLM's output ID
    for that layer is ``num_hidden_layers`` and must be shifted before it
    reaches this function.
    """

    if not target_layer_ids:
        raise ValueError("target_layer_ids must not be empty")
    if any(layer_id < 0 for layer_id in target_layer_ids):
        raise ValueError("target_layer_ids must contain non-negative decoder IDs")
    if len(set(target_layer_ids)) != len(target_layer_ids):
        raise ValueError(
            "target_layer_ids must not contain duplicate decoder IDs, got "
            f"{target_layer_ids}"
        )
    if target_num_hidden_layers < 1:
        raise ValueError("target_num_hidden_layers must be positive")
    if max(target_layer_ids) >= target_num_hidden_layers:
        raise ValueError(
            "target_layer_ids must be decoder IDs in "
            f"[0, {target_num_hidden_layers - 1}] for a "
            f"{target_num_hidden_layers}-layer target model, got {target_layer_ids}"
        )
    return target_layer_ids


class DFlashAttention(nn.Module):
    """Dual-source KV attention.

    Query comes from draft hidden states. Key/value are concatenated from
    target-context features and draft hidden states, so a draft block can see
    target context before its anchor and its own block tokens under the training
    mask generated by the backend.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        head_dim = getattr(config, "head_dim", None)
        self.head_dim = (
            int(head_dim)
            if head_dim is not None
            else self.hidden_size // self.num_heads
        )
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )
        self.q_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = DFlashRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=getattr(config, "max_position_embeddings", 32768),
            base=resolve_rope_theta(config),
        )

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, draft_len, _ = draft_hidden.shape
        ctx_len = context_hidden.shape[1]

        q = self.q_proj(draft_hidden).view(
            bsz, draft_len, self.num_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)

        k_ctx = self.k_proj(context_hidden)
        v_ctx = self.v_proj(context_hidden)
        k_draft = self.k_proj(draft_hidden)
        v_draft = self.v_proj(draft_hidden)
        k = torch.cat([k_ctx, k_draft], dim=1)
        v = torch.cat([v_ctx, v_draft], dim=1)

        total_len = ctx_len + draft_len
        k = k.view(bsz, total_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.view(bsz, total_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
        cos, sin = self.rotary_emb(q, seq_len=total_len)
        cos = cos.to(q.device).squeeze(1).squeeze(0)
        sin = sin.to(q.device).squeeze(1).squeeze(0)

        cos_q = cos[draft_position_ids].unsqueeze(1)
        sin_q = sin[draft_position_ids].unsqueeze(1)
        q = (q * cos_q) + (rotate_half(q) * sin_q)

        cos_k = cos[full_position_ids].unsqueeze(1)
        sin_k = sin[full_position_ids].unsqueeze(1)
        k = (k * cos_k) + (rotate_half(k) * sin_k)

        if block_mask is not None:
            if dense_attention_mask is not None:
                raise ValueError(
                    "DFlash attention received both block_mask and dense_attention_mask"
                )
            attn_output = compile_friendly_flex_attention(
                q,
                k.contiguous(),
                v.contiguous(),
                block_mask=block_mask,
                enable_gqa=True,
            )
        else:
            k = repeat_kv(k, self.num_kv_groups)
            v = repeat_kv(v, self.num_kv_groups)
            attn_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=dense_attention_mask,
                is_causal=False,
                dropout_p=0.0,
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(
            bsz, draft_len, self.num_heads * self.head_dim
        )
        return self.o_proj(attn_output)


class DFlashMLP(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlashDecoderLayer(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.self_attn = DFlashAttention(config)
        self.mlp = DFlashMLP(config)
        self.input_layernorm = DFlashRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = DFlashRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # Optional dynamic-convolution hooks, populated only by DFlash2. Every
        # other DFlash-family drafter leaves them None, so their forward is
        # unchanged.
        self.attention_conv = None
        self.mlp_conv = None

    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = draft_hidden
        draft_hidden = self.input_layernorm(draft_hidden)
        attention_kernel = None
        if self.attention_conv is not None:
            draft_hidden, attention_kernel = self.attention_conv.prepare(draft_hidden)
        draft_hidden = self.self_attn(
            draft_hidden=draft_hidden,
            context_hidden=context_hidden,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
            dense_attention_mask=dense_attention_mask,
        )
        if attention_kernel is not None:
            draft_hidden = self.attention_conv.finish(draft_hidden, attention_kernel)
        draft_hidden = residual + draft_hidden

        residual = draft_hidden
        draft_hidden = self.post_attention_layernorm(draft_hidden)
        mlp_kernel = None
        if self.mlp_conv is not None:
            draft_hidden, mlp_kernel = self.mlp_conv.prepare(draft_hidden)
        draft_hidden = self.mlp(draft_hidden)
        if mlp_kernel is not None:
            draft_hidden = self.mlp_conv.finish(draft_hidden, mlp_kernel)
        return residual + draft_hidden


def _transformers_uses_dict_tied_weights() -> bool:
    """Return True on transformers >= 5 where tied-weight keys are dicts.

    ``transformers`` 4.x models declare ``_tied_weights_keys`` as a
    ``list[str]`` (or ``None``), whereas ``transformers`` 5.x switched both
    ``_tied_weights_keys`` and ``all_tied_weights_keys`` to ``dict[str, str]``
    and calls ``.keys()`` / ``.items()`` during ``from_pretrained()``,
    ``tie_weights()``, and ``save_pretrained()``. Detecting the runtime
    ``PreTrainedModel`` contract (with a version fallback) keeps shared
    ``DFlashDraftModel`` subclasses compatible across both major versions.
    """
    if hasattr(PreTrainedModel, "get_expanded_tied_weights_keys"):
        return True
    try:
        from packaging.version import Version
        import transformers

        return Version(transformers.__version__).major >= 5
    except Exception:
        return False


def _empty_tied_weights_keys() -> Union[dict[str, str], list[str]]:
    return {} if _transformers_uses_dict_tied_weights() else []


class DFlashDraftModel(PreTrainedModel):
    """DFlash draft model with target-context feature injection."""

    config_class = DFlashConfig
    _no_split_modules = ["DFlashDecoderLayer"]
    _tied_weights_keys: Any = _empty_tied_weights_keys()
    all_tied_weights_keys: Any = _empty_tied_weights_keys()

    def __init__(self, config: PretrainedConfig, _stack_depth: int | None = None):
        """``_stack_depth`` optionally overrides the decoder-stack depth without
        mutating the (shared) config object: DSV4 passes 0 because its sparse
        backbone replaces the DFlash stack entirely."""
        super().__init__(config)
        self._tied_weights_keys = _empty_tied_weights_keys()
        self.all_tied_weights_keys = _empty_tied_weights_keys()
        self._has_loaded_embed_tokens: bool = True
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_layers = (
            config.num_hidden_layers if _stack_depth is None else int(_stack_depth)
        )
        raw_target_layer_ids = getattr(config, "target_layer_ids", None)
        raw_target_num_hidden = getattr(config, "target_num_hidden_layers", None)
        raw_num_target_layers = getattr(config, "num_target_layers", None)
        if raw_target_num_hidden is not None:
            target_num_hidden = int(raw_target_num_hidden)
        elif raw_num_target_layers is not None:
            target_num_hidden = int(raw_num_target_layers)
        elif raw_target_layer_ids:
            target_num_hidden = (
                max(int(layer_id) for layer_id in raw_target_layer_ids) + 1
            )
        else:
            target_num_hidden = 36
        self.num_target_layers = int(
            raw_num_target_layers
            if raw_num_target_layers is not None
            else target_num_hidden
        )
        raw_target_hidden_size = getattr(config, "target_hidden_size", None)
        self.target_hidden_size = int(
            raw_target_hidden_size
            if raw_target_hidden_size is not None
            else config.hidden_size
        )
        raw_mask_token_id = getattr(config, "mask_token_id", None)
        self.mask_token_id = int(
            raw_mask_token_id
            if raw_mask_token_id is not None
            else config.vocab_size - 1
        )
        self.target_layer_ids = raw_target_layer_ids
        self.num_context_layers = getattr(config, "num_context_layers", None)
        if self.target_layer_ids is not None:
            self.target_layer_ids = [
                int(layer_id) for layer_id in self.target_layer_ids
            ]
            if self.num_context_layers is None:
                self.num_context_layers = len(self.target_layer_ids)
        else:
            if self.num_context_layers is None:
                # Only treat ``num_target_layers`` as a legacy context count
                # when it was explicitly supplied below the authoritative
                # target depth (e.g. ``num_target_layers=5, target_num_hidden_layers=40``).
                if (
                    raw_num_target_layers is not None
                    and 0 < int(raw_num_target_layers) < target_num_hidden
                ):
                    self.num_context_layers = int(raw_num_target_layers)
                else:
                    self.num_context_layers = 5
            self.target_layer_ids = build_target_layer_ids(
                int(self.num_context_layers), target_num_hidden
            )
        self.num_context_layers = int(self.num_context_layers)
        if len(self.target_layer_ids) != self.num_context_layers:
            raise ValueError(
                f"DFlash expected {self.num_context_layers} target layer ids, got {len(self.target_layer_ids)}"
            )
        validate_target_layer_ids(self.target_layer_ids, target_num_hidden)
        self.fc = nn.Linear(
            self.num_context_layers * self.target_hidden_size,
            self.hidden_size,
            bias=False,
        )
        self.hidden_norm = DFlashRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DFlashDecoderLayer(config) for _ in range(self.num_layers)]
        )
        self.norm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @staticmethod
    def _is_param_hf_initialized(module: nn.Module, param: nn.Parameter) -> bool:
        return bool(
            getattr(module, "_is_hf_initialized", False)
            or getattr(param, "_is_hf_initialized", False)
        )

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, DFlashRotaryEmbedding):
            if module.inv_freq.device.type != "meta":
                module.reset_buffers(device=module.inv_freq.device)
            return
        if isinstance(module, DFlashRMSNorm):
            if (
                module.weight.device.type != "meta"
                and not self._is_param_hf_initialized(module, module.weight)
            ):
                module.weight.fill_(1.0)
                setattr(module.weight, "_is_hf_initialized", True)
                setattr(module, "_is_hf_initialized", True)
            return
        if isinstance(module, nn.Embedding):
            if (
                module.weight.device.type != "meta"
                and not self._is_param_hf_initialized(module, module.weight)
            ):
                nn.init.normal_(module.weight)
                if module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()
                setattr(module.weight, "_is_hf_initialized", True)
                setattr(module, "_is_hf_initialized", True)
            return
        if isinstance(module, nn.Linear):
            if (
                module.weight.device.type != "meta"
                and not self._is_param_hf_initialized(module, module.weight)
            ):
                if getattr(module, "_dflash2_zero_init", False):
                    module.weight.zero_()
                else:
                    nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                setattr(module.weight, "_is_hf_initialized", True)
                if module.bias is not None and not self._is_param_hf_initialized(
                    module, module.bias
                ):
                    if getattr(module, "_dflash2_zero_init", False):
                        module.bias.zero_()
                    else:
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                        nn.init.uniform_(module.bias, -bound, bound)
                    setattr(module.bias, "_is_hf_initialized", True)
                setattr(module, "_is_hf_initialized", True)
            return
        super()._init_weights(module)

    def extract_context_feature(
        self, all_hidden_states: torch.Tensor | list[torch.Tensor]
    ) -> torch.Tensor:
        """Project auxiliary target-layer features into the draft hidden space.

        ``all_hidden_states`` is either the already concatenated tensor of
        shape ``[batch, context_tokens, num_context_layers * target_hidden_size]``
        or the legacy list of per-layer tensors. The Tensor path validates rank
        and width and avoids the split-plus-concatenate round trip; the list
        path keeps the existing layer-count contract.
        """
        if isinstance(all_hidden_states, torch.Tensor):
            if (
                all_hidden_states.ndim != 3
                or all_hidden_states.shape[-1] != self.fc.in_features
            ):
                raise ValueError(
                    "Expected concatenated auxiliary hidden states with shape "
                    f"[batch, context_tokens, {self.fc.in_features}], "
                    f"got {tuple(all_hidden_states.shape)}"
                )
            features = all_hidden_states.contiguous()
        else:
            if len(all_hidden_states) != self.num_context_layers:
                raise ValueError(
                    f"DFlash expected {self.num_context_layers} hidden-state tensors, got {len(all_hidden_states)}"
                )
            features = torch.cat(all_hidden_states, dim=-1)
        return self.hidden_norm(self.fc(features.to(self.fc.weight.dtype)))

    def forward(
        self,
        draft_input_ids: Optional[torch.Tensor],
        context_feature: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        dense_attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise_embedding is not None:
            draft_hidden = noise_embedding.to(context_feature.dtype)
        else:
            if not getattr(self, "_has_loaded_embed_tokens", True):
                raise RuntimeError(
                    "DFlash draft model was loaded without embed_tokens.weight "
                    "(has_embed_tokens=False). Call load_embedding(target_model_path) "
                    "or pass noise_embedding=... to forward()."
                )
            draft_hidden = self.embed_tokens(draft_input_ids).to(context_feature.dtype)

        block_masks = block_mask if isinstance(block_mask, list) else None
        dense_masks = (
            dense_attention_mask if isinstance(dense_attention_mask, list) else None
        )
        for index, layer in enumerate(self.layers):
            draft_hidden = layer(
                draft_hidden=draft_hidden,
                context_hidden=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_masks[index]
                if block_masks is not None
                else block_mask,
                dense_attention_mask=(
                    dense_masks[index]
                    if dense_masks is not None
                    else dense_attention_mask
                ),
            )
        return self.norm(draft_hidden)

    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad = False

    @torch.no_grad()
    def load_embedding(
        self, model_path: str, embedding_key: str = "model.embed_tokens.weight"
    ) -> None:
        from verl_speco.checkpoint_tensor import _load_checkpoint_tensor

        if not os.path.exists(model_path):
            model_path = snapshot_download(repo_id=model_path)
        # Multimodal / MoE targets nest the text embedding under a different key.
        embedding_key = resolve_embedding_key(model_path, embedding_key)
        source_weight = _load_checkpoint_tensor(model_path, embedding_key)
        expected_shape = tuple(self.embed_tokens.weight.shape)
        actual_shape = tuple(source_weight.shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"External embedding tensor {embedding_key!r} from {model_path!r} "
                f"has shape {actual_shape}, expected {expected_shape}"
            )
        self.embed_tokens.weight.copy_(source_weight)
        self._has_loaded_embed_tokens = True
