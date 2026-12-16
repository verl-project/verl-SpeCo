# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Run adapter arithmetic on CPU with doubles only for vLLM engine interfaces."""

import ast
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "tools" / "vllm_glm5_dspark"
OPS = runpy.run_path(str(ROOT / "glm5_dspark_ops.py"))


def _attention(q, k, v):
    scores = torch.einsum("qhd,khd->hqk", q, k) * q.shape[-1] ** -0.5
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v), scores.logsumexp(-1)


def _merge(
    *, output, prefix_output, prefix_lse, suffix_output, suffix_lse, output_lse=None
):
    lse = torch.logaddexp(prefix_lse, suffix_lse)
    p = (prefix_lse - lse).exp().T.unsqueeze(-1)
    s = (suffix_lse - lse).exp().T.unsqueeze(-1)
    output.copy_(p * prefix_output + s * suffix_output)
    if output_lse is not None:
        output_lse.copy_(lse)


def _adapter_class():
    # Compile the actual adapter method bodies. Engine libraries are unavailable
    # on this host, so API doubles supply cache writes and prefill attention.
    tree = ast.parse((ROOT / "glm5_dspark.py").read_text(encoding="utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Glm5DSparkAttention"
    )
    namespace = dict(
        OPS, torch=torch, K3DSparkAttention=torch.nn.Module, merge_attn_states=_merge
    )

    def initialize(chunked, partial, lse, num_tokens):
        return partial.new_zeros(num_tokens, *partial.shape[1:]), lse.new_full(
            (lse.shape[0], num_tokens), -torch.inf
        )

    def accumulate(chunk, partial, lse, output, output_lse):
        if chunk.is_continuation:
            _merge(
                output=output,
                output_lse=output_lse,
                prefix_output=output.clone(),
                prefix_lse=output_lse.clone(),
                suffix_output=partial,
                suffix_lse=lse,
            )
        else:
            output[chunk.token_slice].copy_(partial)
            output_lse[:, chunk.token_slice].copy_(lse)

    namespace.update(
        init_mla_context_partial=initialize, accumulate_mla_context_chunk=accumulate
    )
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), "glm5_dspark.py", "exec"),
        namespace,
    )
    return namespace["Glm5DSparkAttention"]


@pytest.mark.parametrize("nope,value,rotary", [(4, 4, 4), (192, 256, 64)])
@pytest.mark.parametrize("context", [False, True])
def test_adapter_prefill_and_chunked_context_match_full_attention(
    nope, value, rotary, context
):
    torch.manual_seed(33)
    heads, rank, count = 2, 8, 3
    adapter = _adapter_class()()
    adapter.num_local_heads, adapter.qk_nope_head_dim = heads, nope
    adapter.v_head_dim, adapter.kv_lora_rank = value, rank
    adapter.kv_cache_dtype, adapter._k_scale = "auto", torch.tensor(1.0)

    class Projection(torch.nn.Linear):
        def forward(self, hidden):
            return super().forward(hidden), None

    adapter.kv_b_proj = Projection(rank, heads * (nope + value), bias=False)
    latent = torch.randn(count, rank)
    q = torch.randn(count, heads, nope + rotary)
    k_rot = torch.randn(count, 1, rotary)
    positions = torch.arange(20, 20 + count)
    angles = (
        torch.arange(32)[:, None]
        * (1.0 / 10000 ** (torch.arange(0, rotary, 2).float() / rotary))[None]
    )
    cache = torch.cat((angles.cos(), angles.sin()), -1)
    q_expected, rotated = OPS["rotate_query_key"](q, k_rot, positions, cache, nope)
    suffix_k, suffix_v = OPS["expand_kv"](
        adapter.kv_b_proj(latent)[0].view(count, heads, -1), rotated, nope, value
    )
    # Independently verify rotary against complex multiplication.
    pairs = torch.view_as_complex(k_rot.float().reshape(count, 1, -1, 2))
    expected_rotation = torch.view_as_real(
        pairs
        * torch.polar(torch.ones_like(angles[positions, None]), angles[positions, None])
    ).flatten(-2)
    torch.testing.assert_close(rotated, expected_rotation)
    chunks = []
    workspace = torch.empty(5, rank + rotary)
    context_k, context_v = [], []
    if context:
        for i, length in enumerate((2, 3)):
            payload = torch.randn(length, rank + rotary)
            chunks.append(
                SimpleNamespace(
                    num_context_tokens=length,
                    token_slice=slice(0, count),
                    is_continuation=bool(i),
                    payload=payload,
                )
            )
            k, v = OPS["expand_kv"](
                adapter.kv_b_proj(payload[:, :rank])[0].view(length, heads, -1),
                payload[:, rank:],
                nope,
                value,
            )
            context_k.append(k)
            context_v.append(v)
    backend = SimpleNamespace(
        run_prefill_new_tokens=lambda *, q, k, v, return_softmax_lse, out: _attention(
            q, k, v
        )
        if return_softmax_lse
        else _attention(q, k, v)[0],
        run_prefill_context_chunk=lambda *, chunk, q, k, v, out: _attention(q, k, v),
    )
    metadata = SimpleNamespace(
        prefill=SimpleNamespace(
            q_data_type=q.dtype,
            prefill_backend=backend,
            chunked_context=SimpleNamespace(chunks=chunks, workspace=workspace)
            if context
            else None,
        )
    )
    written = {}

    def write(c, k, kv_cache, slots, dtype, scale):
        written["payload"] = torch.cat((c, k.squeeze(1)), -1)
        written["slots"] = slots

    adapter.impl = SimpleNamespace(do_kv_cache_update=write)
    adapter.kv_cache = torch.empty(0)
    adapter._attn_read_kv_cache = lambda: adapter.kv_cache
    adapter._gather_context_latent = lambda chunk, *_: workspace[
        : chunk.num_context_tokens
    ].copy_(chunk.payload)
    out = torch.empty(count, heads * value)
    slots = torch.tensor([8, -1, 13])
    adapter._forward_prefill_fused(
        q, latent, k_rot, positions, cache, slots, metadata, out
    )
    expected, _ = _attention(
        q_expected, torch.cat((*context_k, suffix_k)), torch.cat((*context_v, suffix_v))
    )
    torch.testing.assert_close(out, expected.flatten(-2), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        written["payload"], torch.cat((latent, rotated.squeeze(1)), -1)
    )
    assert written["slots"] is slots


def test_gpu_config_and_weight_contract():
    from mla_test_utils import make_mla_training_model

    draft = make_mla_training_model("glm_rope").draft_model
    config = draft.config
    OPS["normalize_config"](config, SimpleNamespace(hidden_size=8, vocab_size=16))
    assert config.draft_vocab_size == 16 and config.num_context_layers == 1
    assert config.confidence_head_with_markov is True
    assert config.rope_parameters["rope_type"] == "default"
    renamed = dict(OPS["canonical_weights"](draft.state_dict().items()))
    assert "context_proj.weight" in renamed and "final_norm.weight" in renamed
    with pytest.raises(ValueError, match="Duplicate"):
        list(
            OPS["canonical_weights"](
                [(name, torch.ones(1)) for name in ("fc.weight", "context_proj.weight")]
            )
        )
    with pytest.raises(ValueError, match="vocabulary mapping"):
        list(OPS["canonical_weights"]([("d2t", torch.ones(1))]))
    config.draft_vocab_size = 8
    with pytest.raises(ValueError, match="full target vocabulary"):
        OPS["normalize_config"](config, SimpleNamespace(hidden_size=8, vocab_size=16))


def test_gpu_binding_requires_installed_adapter(monkeypatch):
    from verl_speco import draft_attention_runtime as runtime
    from verl_speco.integration import vllm_runtime

    def absent(module):
        raise ImportError(module)

    monkeypatch.setattr(runtime, "import_module", absent)
    with pytest.raises(
        runtime.UnsupportedDraftRuntime, match="experimental GLM GPU adapter"
    ):
        runtime.runtime_binding("dspark", "mla", "vllm")
    monkeypatch.setattr(
        runtime,
        "import_module",
        lambda module: SimpleNamespace(Glm5DSparkForCausalLM=object),
    )
    binding = runtime.runtime_binding("dspark", "mla", "vllm")
    assert binding == runtime.MLA_DSPARK_GPU
    assert not binding.online_update
    from mla_test_utils import make_mla_training_model

    config = make_mla_training_model().draft_model.config.to_dict()
    config.update(model_type=binding.model_type, architectures=[binding.architecture])
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: False)
    vllm_runtime._validate_vllm_dflash_drafter_config("unused", "DSPARK", config)
