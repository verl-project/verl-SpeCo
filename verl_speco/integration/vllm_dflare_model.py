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
"""Import-only vLLM 0.26.0 DFlare draft model for ``method="dflash"``.

``vllm 0.26.0`` splits DFlash execution into two phases:
1. Phase A (context precomputation): ``combine_hidden_states`` +
   ``precompute_and_store_context_kv`` write target-context K/V directly into
   each draft layer's KV cache.
2. Phase B (query forward): ``model.forward(input_ids, positions)`` runs
   non-causal attention over the query block (1 anchor + ``num_speculative_tokens``
   mask tokens) using the draft's ``qkv_proj``.

Because DFlare keeps Phase B identical to DFlash and places both architectural
changes (adaptive per-layer target fusion via ``layer_fusion_weights`` and
heterogeneous target KV projections via ``kv_proj_target``) inside Phase A,
subclassing ``DFlashQwen3ForCausalLM`` / ``DFlashQwen3Model`` lets DFlare run
on unmodified ``vllm 0.26.0`` in both MRV1 (``DFlashProposer``) and MRV2
(``DFlashSpeculator``) while satisfying all upstream ``isinstance`` and hidden
dimension checks.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # pragma: no cover - lightweight contract test environments
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DFLARE_VLLM_ARCHITECTURES = ("DFlareDraftModel", "DFlashDFlareDraftModel")

# Trailing dots prevent ``.k_proj`` / ``.v_proj`` from matching
# ``.k_proj_target.`` / ``.v_proj_target.`` during WeightsMapper substring checks.
DFLARE_STACKED_PARAM_MAPPINGS: dict[str, tuple[str, Any]] = {
    ".k_proj_target.": (".kv_proj_target.", 0),
    ".v_proj_target.": (".kv_proj_target.", 1),
    ".q_proj.": (".qkv_proj.", "q"),
    ".k_proj.": (".qkv_proj.", "k"),
    ".v_proj.": (".qkv_proj.", "v"),
    ".gate_proj.": (".gate_up_proj.", 0),
    ".up_proj.": (".gate_up_proj.", 1),
}


def fuse_dflare_hidden_states(
    hidden_states: torch.Tensor,
    layer_fusion_weights: torch.Tensor,
    *,
    use_fusion_softmax: bool = True,
) -> torch.Tensor:
    """Fuse concatenated ``[N, T * H]`` target hidden states into ``[D, N, H]``.

    Uses a single batched ``torch.matmul`` (``[N, H, T] @ [T, D]``) with
    ``fp32`` softmax over the live ``layer_fusion_weights`` parameter so hot
    weight updates take effect immediately without stale caches.
    """
    num_layers, num_target_layers = layer_fusion_weights.shape
    if hidden_states.ndim == 1:
        hidden_states = hidden_states.unsqueeze(0)
    if hidden_states.ndim != 2:
        raise ValueError(
            "DFlare combine_hidden_states expects a 2D [N, T*H] tensor, "
            f"got shape {tuple(hidden_states.shape)}"
        )
    num_tokens, total_dim = hidden_states.shape
    if total_dim % num_target_layers != 0:
        raise ValueError(
            f"DFlare hidden_states last dim {total_dim} is not divisible by "
            f"num_target_layers={num_target_layers}"
        )
    hidden_size = total_dim // num_target_layers

    raw_weights = layer_fusion_weights.float()
    alpha = (F.softmax(raw_weights, dim=-1) if use_fusion_softmax else raw_weights).to(
        device=hidden_states.device, dtype=hidden_states.dtype
    )

    # [N, T, H] -> [N, H, T] @ [T, D] -> [N, H, D] -> [D, N, H]
    stacked = hidden_states.view(num_tokens, num_target_layers, hidden_size)
    fused = torch.matmul(stacked.transpose(1, 2), alpha.transpose(0, 1))
    return fused.permute(2, 0, 1).contiguous()


def _resolve_dflare_num_target_layers(config: Any) -> int:
    drafter_cfg = {}
    eagle_cfg = getattr(config, "eagle_config", None)
    if isinstance(eagle_cfg, dict):
        drafter_cfg.update(eagle_cfg)
    dflash_cfg = getattr(config, "dflash_config", None)
    if isinstance(dflash_cfg, dict):
        drafter_cfg.update(dflash_cfg)

    for candidate in (
        getattr(config, "target_layer_ids", None),
        drafter_cfg.get("target_layer_ids"),
        drafter_cfg.get("layer_ids"),
    ):
        if candidate is not None:
            return len(candidate)
    for candidate in (
        getattr(config, "num_context_layers", None),
        drafter_cfg.get("num_context_layers"),
    ):
        if candidate is not None:
            return int(candidate)
    return 9


def _resolve_dflare_bool(config: Any, key: str, default: bool) -> bool:
    dflash_cfg = getattr(config, "dflash_config", None)
    if (
        isinstance(dflash_cfg, dict)
        and key in dflash_cfg
        and dflash_cfg[key] is not None
    ):
        return bool(dflash_cfg[key])
    value = getattr(config, key, None)
    if value is not None:
        return bool(value)
    return bool(default)


try:
    from vllm import _custom_ops as ops
    from vllm.compilation.decorators import support_torch_compile
    from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        ReplicatedLinear,
    )
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.qwen3_dflash import (
        DFlashQwen3Attention,
        DFlashQwen3DecoderLayer,
        DFlashQwen3ForCausalLM,
        DFlashQwen3Model,
        _resolve_layer_attention,
    )
    from vllm.model_executor.models.qwen2 import Qwen2MLP as Qwen3MLP
    from vllm.model_executor.models.utils import (
        AutoWeightsLoader,
        WeightsMapper,
        get_draft_quant_config,
        maybe_prefix,
        process_eagle_weight,
    )
    from vllm.transformers_utils.config import set_default_rope_theta
    from vllm.v1.attention.backend import AttentionType

    _VLLM_DFLARE_AVAILABLE = True
except Exception:  # noqa: BLE001
    _VLLM_DFLARE_AVAILABLE = False


if _VLLM_DFLARE_AVAILABLE:

    class _ReplicatedKVTargetLinear(ReplicatedLinear):
        """Fallback target KV projection when ``tp_size > total_num_kv_heads``.

        Matches ``QKVParallelLinear`` KV-head replication semantics: each TP
        rank holds ``num_kv_heads=1`` replicated across ``tp_size // total_kv``
        consecutive ranks, accepting ``shard_id in (0, 1)`` for
        ``(k_proj_target, v_proj_target)``.
        """

        def __init__(
            self,
            input_size: int,
            total_num_kv_heads: int,
            head_dim: int,
            *,
            bias: bool = False,
            quant_config: QuantizationConfig | None = None,
            prefix: str = "",
        ) -> None:
            self.total_num_kv_heads = int(total_num_kv_heads)
            self.head_dim = int(head_dim)
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            self.kv_head_replica_ratio = tp_size // self.total_num_kv_heads
            self.local_kv_head_idx = tp_rank // self.kv_head_replica_ratio
            super().__init__(
                input_size=input_size,
                output_size=2 * self.head_dim,
                bias=bias,
                quant_config=quant_config,
                prefix=prefix,
            )
            self.weight.weight_loader = self._kv_replica_weight_loader
            if self.bias is not None:
                self.bias.weight_loader = self._kv_replica_weight_loader

        def _kv_replica_weight_loader(
            self,
            param: nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: int | None = None,
        ) -> None:
            if loaded_shard_id not in (0, 1):
                raise ValueError(
                    f"Expected loaded_shard_id in (0, 1) for kv_proj_target, got {loaded_shard_id!r}"
                )
            start = self.local_kv_head_idx * self.head_dim
            src = loaded_weight.narrow(0, start, self.head_dim)
            dst = param.data.narrow(
                0, int(loaded_shard_id) * self.head_dim, self.head_dim
            )
            dst.copy_(src)

    class DFlareQwen3Attention(DFlashQwen3Attention):
        """DFlash attention plus heterogeneous target-context KV projection."""

        def __init__(
            self,
            *args,
            use_heterogeneous_kv: bool = True,
            quant_config: QuantizationConfig | None = None,
            prefix: str = "",
            attention_bias: bool = False,
            **kwargs,
        ) -> None:
            super().__init__(
                *args,
                attention_bias=attention_bias,
                quant_config=quant_config,
                prefix=prefix,
                **kwargs,
            )
            self.use_heterogeneous_kv = bool(use_heterogeneous_kv)
            if self.use_heterogeneous_kv:
                tp_size = get_tensor_model_parallel_world_size()
                total_kv_size = self.total_num_kv_heads * self.head_dim
                if self.total_num_kv_heads >= tp_size:
                    self.kv_proj_target: nn.Module | None = MergedColumnParallelLinear(
                        self.hidden_size,
                        [total_kv_size, total_kv_size],
                        bias=attention_bias,
                        quant_config=quant_config,
                        prefix=f"{prefix}.kv_proj_target",
                    )
                else:
                    self.kv_proj_target = _ReplicatedKVTargetLinear(
                        self.hidden_size,
                        self.total_num_kv_heads,
                        self.head_dim,
                        bias=attention_bias,
                        quant_config=quant_config,
                        prefix=f"{prefix}.kv_proj_target",
                    )
            else:
                self.kv_proj_target = None

    class DFlareQwen3DecoderLayer(DFlashQwen3DecoderLayer):
        """DFlare decoder layer backed by ``DFlareQwen3Attention``."""

        def __init__(
            self,
            vllm_config: VllmConfig,
            *,
            config: Any,
            layer_idx: int,
            cache_config: CacheConfig | None = None,
            quant_config: QuantizationConfig | None = None,
            prefix: str = "",
        ) -> None:
            nn.Module.__init__(self)
            self.hidden_size = config.hidden_size
            set_default_rope_theta(config, default_theta=1000000)
            attn_type = AttentionType.DECODER

            dflash_config = getattr(config, "dflash_config", None) or {}
            add_swa_attention_sink_bias = dflash_config.get(
                "attention_sink_bias",
                getattr(config, "add_swa_attention_sink_bias", False),
            )
            sliding_window, causal = _resolve_layer_attention(config, layer_idx)
            use_heterogeneous_kv = _resolve_dflare_bool(
                config, "use_heterogeneous_kv", True
            )

            self.self_attn = DFlareQwen3Attention(
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                max_position=config.max_position_embeddings,
                num_kv_heads=config.num_key_value_heads,
                rms_norm_eps=config.rms_norm_eps,
                attention_bias=getattr(config, "attention_bias", False),
                add_swa_attention_sink_bias=add_swa_attention_sink_bias,
                sliding_window=sliding_window,
                causal=causal,
                head_dim=getattr(config, "head_dim", None),
                cache_config=cache_config,
                quant_config=quant_config,
                rope_parameters=config.rope_parameters,
                prefix=f"{prefix}.self_attn",
                attn_type=attn_type,
                use_heterogeneous_kv=use_heterogeneous_kv,
            )
            self.mlp = Qwen3MLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
            self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

    @support_torch_compile
    class DFlareQwen3Model(DFlashQwen3Model):
        """DFlare vLLM 0.26.0 draft model with adaptive fusion and live target KV."""

        hf_to_vllm_mapper = WeightsMapper(
            orig_to_new_substr={"midlayer.": "layers.0."},
            orig_to_new_stacked=DFLARE_STACKED_PARAM_MAPPINGS,
        )

        def __init__(
            self,
            *,
            vllm_config: VllmConfig,
            start_layer_id: int = 0,
            prefix: str = "",
        ) -> None:
            nn.Module.__init__(self)
            self.config = vllm_config.speculative_config.draft_model_config.hf_config
            self.vocab_size = self.config.vocab_size
            self.quant_config = get_draft_quant_config(vllm_config)
            self.use_aux_hidden_state = True
            self.use_fusion_softmax = _resolve_dflare_bool(
                self.config, "use_fusion_softmax", True
            )
            self.use_heterogeneous_kv = _resolve_dflare_bool(
                self.config, "use_heterogeneous_kv", True
            )
            self.num_target_layers = _resolve_dflare_num_target_layers(self.config)

            drafter_config = dict(getattr(self.config, "eagle_config", None) or {})
            drafter_config.update(getattr(self.config, "dflash_config", None) or {})

            current_vllm_config = get_current_vllm_config()

            self.embed_tokens = VocabParallelEmbedding(
                self.config.vocab_size,
                self.config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
            self.mask_token_id = drafter_config.get(
                "mask_token_id", getattr(self.config, "mask_token_id", None)
            )
            self.mask_embedding = nn.Parameter(
                torch.zeros(
                    self.config.hidden_size, dtype=vllm_config.model_config.dtype
                ),
                requires_grad=False,
            )
            self.has_separate_mask_embedding = False

            self.layers = nn.ModuleList(
                [
                    DFlareQwen3DecoderLayer(
                        current_vllm_config,
                        config=self.config,
                        layer_idx=layer_idx,
                        cache_config=current_vllm_config.cache_config,
                        quant_config=self.quant_config,
                        prefix=maybe_prefix(
                            prefix, f"layers.{layer_idx + start_layer_id}"
                        ),
                    )
                    for layer_idx in range(self.config.num_hidden_layers)
                ]
            )
            self.layer_fusion_weights = nn.Parameter(
                torch.zeros(
                    self.config.num_hidden_layers,
                    self.num_target_layers,
                    dtype=vllm_config.model_config.dtype,
                ),
                requires_grad=False,
            )
            self.hidden_norm = RMSNorm(
                self.config.hidden_size,
                eps=self.config.rms_norm_eps,
            )
            self.norm = RMSNorm(
                self.config.hidden_size,
                eps=self.config.rms_norm_eps,
            )
            self._pending_dflare_context: torch.Tensor | None = None

        def _store_fused_context(self, fused: torch.Tensor) -> None:
            self._pending_dflare_context = fused

        def _consume_fused_context(
            self,
            context_states: torch.Tensor,
            context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
        ) -> torch.Tensor:
            num_ctx = context_states.shape[0]
            pending = self._pending_dflare_context
            if pending is not None:
                self._pending_dflare_context = None
                if pending.shape[1] < num_ctx:
                    raise RuntimeError(
                        "DFlare fused context shorter than precompute num_ctx: "
                        f"fused={pending.shape[1]} < num_ctx={num_ctx}"
                    )
                return pending[:, :num_ctx, :]
            if context_slot_mapping is not None:
                raise RuntimeError(
                    "DFlare precompute_and_store_context_kv called with live "
                    "context_slot_mapping before combine_hidden_states populated "
                    "per-layer fused context."
                )
            # Memory profiling / dummy_run invokes precompute directly with
            # [num_ctx, hidden_size]; expand across draft layers for profiling.
            return context_states.unsqueeze(0).expand(self._num_attn_layers, -1, -1)

        def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
            needs_squeeze = hidden_states.dim() == 1
            if needs_squeeze:
                hidden_states = hidden_states.unsqueeze(0)
            expected = self.num_target_layers * self.config.hidden_size
            if hidden_states.shape[-1] != expected:
                raise ValueError(
                    f"DFlare drafter expects {expected} concatenated aux hidden "
                    f"features ({self.num_target_layers} x {self.config.hidden_size}) "
                    f"but received {hidden_states.shape[-1]}."
                )
            fused = fuse_dflare_hidden_states(
                hidden_states,
                self.layer_fusion_weights,
                use_fusion_softmax=self.use_fusion_softmax,
            )
            self._store_fused_context(fused)
            # Return [N, H] to satisfy vLLM 0.26.0 proposer hidden_size assertions.
            out = fused[0]
            return out.squeeze(0) if needs_squeeze else out

        def _build_fused_kv_buffers(self) -> None:
            """Refresh attention/RoPE metadata without copying KV projection weights.

            DFlare calls each layer's live ``kv_proj_target`` directly so
            in-place hot weight publishing never leaves stale copied buffers.
            """
            layers_attn = [layer.self_attn for layer in self.layers]
            attn0 = layers_attn[0]

            self._hidden_norm_weight = self.hidden_norm.weight.data
            self._k_norm_weights = torch.stack(
                [a.k_norm.weight.data for a in layers_attn], dim=0
            ).contiguous()

            self._rope_head_size = attn0.rotary_emb.head_size
            self._rope_cos_sin_cache = attn0.rotary_emb.cos_sin_cache
            self._rope_is_neox = attn0.rotary_emb.is_neox_style
            for attn in layers_attn[1:]:
                assert (
                    attn.rotary_emb.head_size == self._rope_head_size
                    and attn.rotary_emb.is_neox_style == self._rope_is_neox
                ), "All DFlare layers must share identical RoPE parameters"

            self._num_attn_layers = len(layers_attn)
            self._kv_size = attn0.kv_size
            self._head_dim = attn0.head_dim
            self._num_kv_heads = attn0.num_kv_heads
            self._rms_norm_eps = attn0.q_norm.variance_epsilon
            for attn in layers_attn[1:]:
                assert (
                    attn.kv_size == self._kv_size
                    and attn.head_dim == self._head_dim
                    and attn.num_kv_heads == self._num_kv_heads
                    and attn.q_norm.variance_epsilon == self._rms_norm_eps
                ), "All DFlare layers must share identical attention geometry"

            self._attn_layers = [layer.self_attn.attn for layer in self.layers]

        def _project_per_layer_context_kv(
            self,
            per_layer_ctx: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            num_layers, num_ctx, _ = per_layer_ctx.shape
            nkv = self._num_kv_heads
            hd = self._head_dim
            kv = self._kv_size

            normed = self.hidden_norm(per_layer_ctx)
            all_k = torch.empty(
                (num_layers, num_ctx, nkv, hd),
                dtype=normed.dtype,
                device=normed.device,
            )
            all_v = torch.empty_like(all_k)
            for i in range(num_layers):
                attn = self.layers[i].self_attn
                if attn.use_heterogeneous_kv and attn.kv_proj_target is not None:
                    kv_out, _ = attn.kv_proj_target(normed[i])
                    k_i, v_i = kv_out.split([kv, kv], dim=-1)
                else:
                    qkv_out, _ = attn.qkv_proj(normed[i])
                    _, k_i, v_i = qkv_out.split([attn.q_size, kv, kv], dim=-1)
                all_k[i] = k_i.view(num_ctx, nkv, hd)
                all_v[i] = v_i.view(num_ctx, nkv, hd)
            return all_k, all_v

        def _apply_context_k_norm_and_rope(
            self,
            all_k: torch.Tensor,
            context_positions: torch.Tensor,
        ) -> torch.Tensor:
            num_layers, num_ctx, nkv, hd = all_k.shape
            kv = self._kv_size
            all_k_normed = torch.empty_like(all_k)
            ops.rms_norm(
                all_k_normed,
                all_k,
                self._k_norm_weights,
                self._rms_norm_eps,
            )
            all_k_flat = all_k_normed.view(num_layers * num_ctx, kv)
            positions_repeated = context_positions.repeat(num_layers)
            cos_sin_cache = self._rope_cos_sin_cache
            if cos_sin_cache.dtype != all_k_flat.dtype:
                cos_sin_cache = cos_sin_cache.to(dtype=all_k_flat.dtype)
            ops.rotary_embedding(
                positions_repeated,
                all_k_flat,
                None,
                self._rope_head_size,
                cos_sin_cache,
                self._rope_is_neox,
            )
            return all_k_flat.view(num_layers, num_ctx, nkv, hd)

        def precompute_and_store_context_kv(
            self,
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            context_slot_mapping: torch.Tensor
            | list[torch.Tensor | None]
            | None = None,
        ) -> None:
            if not hasattr(self, "_num_attn_layers"):
                self._build_fused_kv_buffers()

            per_layer_ctx = self._consume_fused_context(
                context_states, context_slot_mapping
            )
            all_k, all_v = self._project_per_layer_context_kv(per_layer_ctx)
            all_k_final = self._apply_context_k_norm_and_rope(all_k, context_positions)

            if context_slot_mapping is None:
                return

            per_layer = isinstance(context_slot_mapping, (list, tuple))
            for i in range(self._num_attn_layers):
                slot_mapping = (
                    context_slot_mapping[i] if per_layer else context_slot_mapping
                )
                if slot_mapping is None:
                    continue
                attn = self._attn_layers[i]
                attn.impl.do_kv_cache_update(
                    attn,
                    all_k_final[i],
                    all_v[i],
                    attn.kv_cache,
                    slot_mapping,
                )

    class DFlareQwen3ForCausalLM(DFlashQwen3ForCausalLM):
        """Top-level vLLM 0.26.0 DFlare draft model wrapper."""

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            nn.Module.__init__(self)
            self.draft_model_config = vllm_config.speculative_config.draft_model_config
            self.config = self.draft_model_config.hf_config
            if getattr(self.config, "draft_vocab_size", None) is None:
                self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
            target_layer_num = vllm_config.model_config.get_num_layers(
                vllm_config.parallel_config
            )
            self.model = DFlareQwen3Model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "model"),
                start_layer_id=target_layer_num,
            )

            logit_scale = getattr(self.config, "logit_scale", 1.0)
            self.lm_head = ParallelLMHead(
                self.config.draft_vocab_size,
                self.config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            self.logits_processor = LogitsProcessor(
                self.config.draft_vocab_size, scale=logit_scale
            )
            target_vocab_size = vllm_config.model_config.get_vocab_size()
            if self.config.draft_vocab_size != target_vocab_size:
                self.draft_id_to_target_id = nn.Parameter(
                    torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
                    requires_grad=False,
                )
            else:
                self.draft_id_to_target_id = None

        def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.model.combine_hidden_states(hidden_states)

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
            model_weights: dict[str, torch.Tensor] = {}
            includes_draft_id_mapping = False
            includes_embed_tokens = False
            for name, loaded_weight in weights:
                if "t2d" in name:
                    continue
                if "d2t" in name:
                    name = name.replace("d2t", "draft_id_to_target_id")
                    includes_draft_id_mapping = True
                elif "lm_head" not in name and not name.startswith("model."):
                    name = "model." + name
                if "embed_tokens" in name:
                    includes_embed_tokens = True
                model_weights[name] = loaded_weight
                process_eagle_weight(self, name)

            mask_embedding = self._read_mask_embedding()
            if mask_embedding is not None:
                model_weights["model.mask_embedding"] = mask_embedding
                self.model.has_separate_mask_embedding = True

            skip_substrs = []
            if not includes_draft_id_mapping:
                skip_substrs.append("draft_id_to_target_id")
            if not includes_embed_tokens:
                skip_substrs.append("embed_tokens")
            if not self.model.has_separate_mask_embedding:
                skip_substrs.append("mask_embedding")
            loader = AutoWeightsLoader(
                self,
                skip_prefixes=None,
                skip_substrs=skip_substrs,
            )
            loaded = loader.load_weights(model_weights.items())
            self.model._build_fused_kv_buffers()
            return loaded


def register_dflare_vllm_models(model_registry: Any = None) -> bool:
    """Register DFlare draft architecture aliases in vLLM's ``ModelRegistry``."""
    if model_registry is None:
        try:
            from vllm.model_executor.models import registry

            model_registry = getattr(registry, "ModelRegistry", None)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Unable to import vLLM ModelRegistry for DFlare: %s", exc)
            return False

    register_model = getattr(model_registry, "register_model", None)
    if not callable(register_model):
        return False

    existing_models = getattr(model_registry, "models", {}) or {}
    target_cls = "verl_speco.integration.vllm_dflare_model:DFlareQwen3ForCausalLM"
    for architecture in DFLARE_VLLM_ARCHITECTURES:
        if architecture not in existing_models:
            register_model(architecture, target_cls)
    return True


__all__ = [
    "DFLARE_STACKED_PARAM_MAPPINGS",
    "DFLARE_VLLM_ARCHITECTURES",
    "fuse_dflare_hidden_states",
    "register_dflare_vllm_models",
]
if _VLLM_DFLARE_AVAILABLE:
    __all__ += [
        "DFlareQwen3Attention",
        "DFlareQwen3DecoderLayer",
        "DFlareQwen3ForCausalLM",
        "DFlareQwen3Model",
    ]
