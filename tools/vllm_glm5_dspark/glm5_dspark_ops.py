# SPDX-License-Identifier: Apache-2.0
"""Dimension-independent operations for the experimental dense MLA draft."""

import torch


def expand_kv(projected, rotary, nope_dim, value_dim):
    key, value = projected.split([nope_dim, value_dim], dim=-1)
    if rotary.ndim == 2:
        rotary = rotary.unsqueeze(1)
    return torch.cat((key, rotary.expand(-1, key.shape[1], -1)), -1).contiguous(), value


def rotate_query_key(query, rotary_key, positions, cache, nope_dim):
    """Apply adjacent-pair RoPE using vLLM's [cos-half, sin-half] table."""
    if positions is None or cache is None:
        raise ValueError("GLM DSpark requires rotary positions and a cosine/sine table")
    cos, sin = cache[positions].float().chunk(2, dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

    def rotate(value):
        even, odd = value.float()[..., 0::2], value.float()[..., 1::2]
        return (
            torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
            .flatten(-2)
            .to(value.dtype)
        )

    return torch.cat(
        (query[..., :nope_dim], rotate(query[..., nope_dim:])), -1
    ), rotate(rotary_key)


def normalize_config(config, target_config):
    """Validate the first static GPU implementation's explicit support range."""
    for name in (
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
    ):
        if type(getattr(config, name, None)) is not int or getattr(config, name) <= 0:
            raise ValueError(f"GLM DSpark requires positive {name}")
    if config.qk_rope_head_dim % 2:
        raise ValueError("GLM DSpark requires an even rotary dimension")
    if getattr(config, "rope_interleave", True) is not True:
        raise ValueError("GLM DSpark requires interleaved RoPE")
    if getattr(config, "markov_head_type", "vanilla") != "vanilla":
        raise ValueError("GLM DSpark supports the vanilla Markov head")
    if getattr(config, "markov_rank", 0) <= 0:
        raise ValueError("GLM DSpark requires a positive Markov rank")
    if getattr(config, "sliding_window", None) is not None:
        raise ValueError("GLM DSpark does not support sliding windows")
    ids = getattr(config, "target_layer_ids", None)
    count = getattr(config, "num_context_layers", len(ids) if ids else 0)
    if not ids or len(ids) != count:
        raise ValueError("GLM DSpark requires matching auxiliary layer IDs")
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(
            "GLM DSpark requires distinct non-negative auxiliary layer IDs"
        )
    width = getattr(config, "target_hidden_size", target_config.hidden_size)
    if (
        config.hidden_size != target_config.hidden_size
        or width != target_config.hidden_size
    ):
        raise ValueError(
            "GLM DSpark currently requires shared target embedding and LM-head width"
        )
    vocab = getattr(config, "draft_vocab_size", None) or config.vocab_size
    if vocab != config.vocab_size or config.vocab_size != target_config.vocab_size:
        raise ValueError("GLM DSpark currently requires the full target vocabulary")
    config.draft_vocab_size = vocab
    config.num_context_layers = count
    config.target_hidden_size = width
    config.hidden_act = "silu"
    parameters = getattr(config, "rope_parameters", None)
    config.rope_parameters = (
        dict(parameters)
        if parameters
        else {
            "rope_type": "default",
            "rope_theta": getattr(config, "rope_theta", 10000.0),
        }
    )
    # SpeCo defaults this flag to True, while K3 defaults it to False.
    config.confidence_head_with_markov = getattr(
        config, "confidence_head_with_markov", True
    )


def canonical_weights(weights):
    aliases = {
        "fc.weight": "context_proj.weight",
        "hidden_norm.weight": "context_norm.weight",
        "norm.weight": "final_norm.weight",
    }
    seen = set()
    for name, tensor in weights:
        prefixes = (
            "module.",
            "_orig_mod.",
            "model.draft_model.",
            "draft_model.",
            "model.",
        )
        while prefix := next((p for p in prefixes if name.startswith(p)), None):
            name = name[len(prefix) :]
        if name in ("d2t", "t2d"):
            raise ValueError("GLM DSpark vocabulary mapping is not implemented")
        name = aliases.get(name, name)
        if name in seen:
            raise ValueError(f"Duplicate GLM DSpark weight {name}")
        seen.add(name)
        yield name, tensor


def online_weight_shapes(config):
    """Full, unsharded source contract for the supported GLM architecture.

    Frozen target embeddings/LM heads are shared and must not be published.
    Fused engine tensors and derived context weights are populated by the loader.
    """
    hidden, rank = config.hidden_size, config.kv_lora_rank
    shapes = {
        "context_proj.weight": (
            hidden,
            config.target_hidden_size * config.num_context_layers,
        ),
        "context_norm.weight": (hidden,),
        "final_norm.weight": (hidden,),
        "markov_head.markov_w1.weight": (config.vocab_size, config.markov_rank),
        "markov_head.markov_w2.weight": (config.vocab_size, config.markov_rank),
    }
    for index in range(config.num_hidden_layers):
        prefix = f"layers.{index}."
        shapes.update(
            {
                prefix + "input_layernorm.weight": (hidden,),
                prefix + "post_attention_layernorm.weight": (hidden,),
                prefix + "mlp.gate_proj.weight": (config.intermediate_size, hidden),
                prefix + "mlp.up_proj.weight": (config.intermediate_size, hidden),
                prefix + "mlp.down_proj.weight": (hidden, config.intermediate_size),
                prefix + "self_attn.q_a_proj.weight": (config.q_lora_rank, hidden),
                prefix + "self_attn.q_a_layernorm.weight": (config.q_lora_rank,),
                prefix + "self_attn.q_b_proj.weight": (
                    config.num_attention_heads
                    * (config.qk_nope_head_dim + config.qk_rope_head_dim),
                    config.q_lora_rank,
                ),
                prefix + "self_attn.kv_a_proj_with_mqa.weight": (
                    rank + config.qk_rope_head_dim,
                    hidden,
                ),
                prefix + "self_attn.kv_a_layernorm.weight": (rank,),
                prefix + "self_attn.kv_b_proj.weight": (
                    config.num_attention_heads
                    * (config.qk_nope_head_dim + config.v_head_dim),
                    rank,
                ),
                prefix + "self_attn.o_proj.weight": (
                    hidden,
                    config.num_attention_heads * config.v_head_dim,
                ),
            }
        )
    if getattr(config, "enable_confidence_head", False):
        width = hidden + (
            config.markov_rank
            if getattr(config, "confidence_head_with_markov", True)
            else 0
        )
        shapes["confidence_head.proj.weight"] = (1, width)
        shapes["confidence_head.proj.bias"] = (1,)
    return shapes


def confirm_loaded_weights(requested, loaded):
    """Check both halves of fused weights and duplicated context KV loading."""
    if loaded is None or isinstance(loaded, (str, bytes)):
        raise RuntimeError("MLA loader must return loaded parameter names")
    loaded = set(loaded)
    for name in requested:
        target = name
        for source, fused in (
            (".gate_proj.", ".gate_up_proj."),
            (".up_proj.", ".gate_up_proj."),
            (".q_a_proj.", ".fused_qkv_a_proj."),
            (".kv_a_proj_with_mqa.", ".fused_qkv_a_proj."),
        ):
            target = target.replace(source, fused)
        required = {"model." + target}
        if ".self_attn.kv_a_proj_with_mqa." in name:
            required.add("model.context_kv_proj.weight")
        if not required.issubset(loaded):
            raise RuntimeError(
                f"MLA loader did not apply {name}: missing {required - loaded}"
            )
    return set(requested)
