# SPDX-License-Identifier: Apache-2.0
"""Experimental GLM dense MLA DSpark adapter, based on vLLM's K3 draft.

Install with the accompanying upstream patch. Device validation is pending.
"""

import torch

from vllm.model_executor.utils import is_weights_pre_processed
from vllm.model_executor.layers.attention.mla_attention import (
    accumulate_mla_context_chunk,
    init_mla_context_partial,
)
from vllm.models.kimi_k3.nvidia.dspark_mla import (
    K3DSparkAttention,
    K3DSparkDecoderLayer,
    K3DSparkForCausalLM,
    K3DSparkModel,
)
from vllm.models.kimi_k3.nvidia.glm5_dspark_ops import (
    canonical_weights,
    confirm_loaded_weights,
    expand_kv,
    normalize_config,
    online_weight_shapes,
    rotate_query_key,
)
from vllm.models.kimi_k3.nvidia.glm5_dspark_update import (
    StreamingWeightUpdate,
    refresh_with_stable_storage,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

if not (
    hasattr(K3DSparkDecoderLayer, "attention_class")
    and hasattr(K3DSparkModel, "decoder_layer_class")
    and hasattr(K3DSparkForCausalLM, "model_class")
    and callable(getattr(K3DSparkModel, "get_context_input_size", None))
):
    raise ImportError(
        "GLM DSpark requires the complete upstream patch, including K3 extension hooks"
    )


class Glm5DSparkAttention(K3DSparkAttention):
    def process_weights_after_loading(self):
        refresh_with_stable_storage(self, super().process_weights_after_loading)

    def _forward_prefill_fused(
        self,
        q,
        kv_c_normed,
        k_pe,
        positions,
        cos_sin_cache,
        slot_mapping,
        attn_metadata,
        out,
    ):
        # Use shape-independent PyTorch packing in place of K3's fixed-width
        # fused prefill epilogue. Decode still uses the latent attention backend.
        q, k_pe = rotate_query_key(
            q, k_pe, positions, cos_sin_cache, self.qk_nope_head_dim
        )
        projected = self.kv_b_proj(kv_c_normed)[0].view(
            -1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k, v = expand_kv(projected, k_pe, self.qk_nope_head_dim, self.v_head_dim)
        self.impl.do_kv_cache_update(
            kv_c_normed,
            k_pe,
            self.kv_cache,
            slot_mapping,
            self.kv_cache_dtype,
            self._k_scale,
        )
        prefill = attn_metadata.prefill
        if prefill.q_data_type != q.dtype:
            raise ValueError("GLM DSpark does not support quantized prefill queries")
        has_context = prefill.chunked_context is not None
        suffix = prefill.prefill_backend.run_prefill_new_tokens(
            q=q, k=k, v=v, return_softmax_lse=has_context, out=None
        )
        if has_context:
            context, context_lse = self._compute_prefill_context(q, attn_metadata)
            suffix, suffix_lse = suffix
            merge_attn_states(
                output=out.view(-1, self.num_local_heads, self.v_head_dim),
                prefix_output=context[..., : self.v_head_dim],
                prefix_lse=context_lse,
                suffix_output=suffix[..., : self.v_head_dim],
                suffix_lse=suffix_lse,
            )
        else:
            out.copy_(suffix[..., : self.v_head_dim].flatten(start_dim=-2))

    def _compute_prefill_context(self, q, attn_metadata):
        prefill = attn_metadata.prefill
        chunked = prefill.chunked_context
        cache = self._attn_read_kv_cache()
        output = output_lse = None
        for chunk in chunked.chunks:
            self._gather_context_latent(chunk, cache, prefill, False)
            gathered = chunked.workspace[: chunk.num_context_tokens]
            latent = gathered[..., : self.kv_lora_rank]
            projected = self.kv_b_proj(latent)[0].view(
                -1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            k, v = expand_kv(
                projected,
                gathered[..., self.kv_lora_rank :],
                self.qk_nope_head_dim,
                self.v_head_dim,
            )
            partial, lse = prefill.prefill_backend.run_prefill_context_chunk(
                chunk=chunk, q=q[chunk.token_slice], k=k, v=v, out=None
            )
            partial = partial[..., : self.v_head_dim]
            if output is None:
                output, output_lse = init_mla_context_partial(
                    chunked, partial, lse, num_tokens=q.shape[0]
                )
            accumulate_mla_context_chunk(chunk, partial, lse, output, output_lse)
        if output is None:
            output = q.new_zeros(q.shape[0], self.num_local_heads, self.v_head_dim)
            output_lse = torch.full(
                (self.num_local_heads, q.shape[0]),
                -torch.inf,
                device=q.device,
                dtype=torch.float32,
            )
        return output, output_lse


class Glm5DSparkDecoderLayer(K3DSparkDecoderLayer):
    attention_class = Glm5DSparkAttention


class Glm5DSparkModel(K3DSparkModel):
    decoder_layer_class = Glm5DSparkDecoderLayer

    def get_context_input_size(self):
        return self.config.target_hidden_size * self.config.num_context_layers


class Glm5DSparkForCausalLM(K3DSparkForCausalLM):
    model_class = Glm5DSparkModel
    # Set only in an engine implementation which passed device acceptance.
    supports_speco_mla_online_update = False

    def __init__(self, *, vllm_config, prefix=""):
        parallel = vllm_config.parallel_config
        if (
            parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
        ):
            raise ValueError("GLM DSpark context parallelism is not implemented")
        if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16", "float16"):
            raise ValueError("GLM DSpark requires an unquantized draft KV cache")
        draft = vllm_config.speculative_config.draft_model_config
        if draft.quantization is not None:
            raise ValueError("GLM DSpark quantized draft weights are not implemented")
        normalize_config(draft.hf_config, vllm_config.model_config.hf_text_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._mla_weights_valid = True

    def load_weights(self, weights):
        return super().load_weights(canonical_weights(weights))

    def process_weights_after_loading(self):
        refresh_with_stable_storage(self.model, super().process_weights_after_loading)

    def begin_weight_update(self, revision, *, synchronize, invalidate_cache):
        """Experimental receiver seam; caller must pause all model execution.

        Transport/scheduler integration is deliberately not enabled by this API.
        The first bucket must follow a successful begin, and any failure requires
        worker reload. Only full, unsharded, trainable source weights are accepted.
        """
        if is_weights_pre_processed():
            raise RuntimeError(
                "MLA hot updates do not support preprocessed shared weights"
            )
        parameter = self.model.context_proj.weight
        return StreamingWeightUpdate(
            self,
            revision,
            shapes=online_weight_shapes(self.config),
            dtype=parameter.dtype,
            device=parameter.device,
            canonicalize=canonical_weights,
            load_bucket=self._load_online_bucket,
            refresh=self._refresh_derived_weights,
            synchronize=synchronize,
            invalidate_cache=invalidate_cache,
        )

    def _load_online_bucket(self, weights):
        bucket = list(weights)
        loaded = self.load_weights(iter(bucket))
        return confirm_loaded_weights([name for name, _ in bucket], loaded)

    def _refresh_derived_weights(self):
        if is_weights_pre_processed():
            raise RuntimeError(
                "MLA hot updates do not support preprocessed shared weights"
            )
        for layer in self.model.layers:
            layer.self_attn.process_weights_after_loading()
        self.process_weights_after_loading()

    def refresh_after_weight_update(self, invalidate_cache):
        """Caller must stop inference and invalidate scheduler/cache metadata.

        This hook alone does not enable online serving. SpeCo's device path is
        gated until cache invalidation and device synchronization are validated.
        """
        if not getattr(self, "_mla_weights_valid", True):
            raise RuntimeError("MLA weights are invalid; reload the worker")
        self._mla_weights_valid = False
        if not callable(invalidate_cache):
            raise ValueError(
                "MLA weight refresh requires a cache invalidation callback"
            )
        if getattr(self, "_mla_update_active", False):
            raise RuntimeError("Cannot refresh outside the active MLA update")
        self._refresh_derived_weights()
        invalidate_cache()
        self._mla_weights_valid = True

    def forward(self, *args, **kwargs):
        self._check_weights_valid()
        return super().forward(*args, **kwargs)

    def _check_weights_valid(self):
        if not self._mla_weights_valid:
            raise RuntimeError(
                "MLA weight refresh has not committed a valid cache generation"
            )

    def precompute_and_store_context_kv(self, *args, **kwargs):
        self._check_weights_valid()
        return super().precompute_and_store_context_kv(*args, **kwargs)

    def combine_hidden_states(self, *args, **kwargs):
        self._check_weights_valid()
        return super().combine_hidden_states(*args, **kwargs)

    def embed_input_ids(self, *args, **kwargs):
        self._check_weights_valid()
        return super().embed_input_ids(*args, **kwargs)

    def compute_logits(self, *args, **kwargs):
        self._check_weights_valid()
        return super().compute_logits(*args, **kwargs)

    def compute_confidence(self, *args, **kwargs):
        self._check_weights_valid()
        return super().compute_confidence(*args, **kwargs)

    def markov_embed(self, *args, **kwargs):
        self._check_weights_valid()
        return super().markov_embed(*args, **kwargs)

    def markov_bias(self, *args, **kwargs):
        self._check_weights_valid()
        return super().markov_bias(*args, **kwargs)
