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

"""Kernel selection regressions shared by DSpark and DFlash training."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
flex = pytest.importorskip("verl_speco.models.dflash.flex_attention")


@pytest.mark.parametrize("compiling", [False, True])
@pytest.mark.parametrize("grad_input", [0, 1, 2])
def test_short_cuda_training_avoids_decode(monkeypatch, compiling, grad_input):
    inputs = [
        SimpleNamespace(
            device=SimpleNamespace(type="cuda"), requires_grad=i == grad_input
        )
        for i in range(3)
    ]

    def strict_attention(*args, **kwargs):
        if not kwargs.get("kernel_options", {}).get("FORCE_USE_FLEX_ATTENTION"):
            raise RuntimeError("flex_decoding: No choices exist for backend")
        assert kwargs["enable_gqa"] is True
        return "training output"

    monkeypatch.setattr(flex, "is_torchdynamo_compiling", lambda: compiling)
    monkeypatch.setattr(flex, "flex_attention", strict_attention)
    monkeypatch.setattr(flex, "WrappedFlexAttention", lambda: lambda: strict_attention)
    assert (
        flex.compile_friendly_flex_attention(*inputs, enable_gqa=True)
        == "training output"
    )


@pytest.mark.parametrize(
    "device,requires_grad,grad_enabled",
    [
        ("cuda", False, True),
        ("cuda", True, False),
        ("npu", True, True),
        ("cpu", True, True),
    ],
)
def test_inference_and_non_cuda_keep_existing_options(
    monkeypatch,
    device,
    requires_grad,
    grad_enabled,
):
    query = SimpleNamespace(
        device=SimpleNamespace(type=device), requires_grad=requires_grad
    )
    calls = []
    monkeypatch.setattr(flex, "is_torchdynamo_compiling", lambda: True)
    monkeypatch.setattr(
        flex, "flex_attention", lambda *args, **kwargs: calls.append(kwargs)
    )
    with torch.set_grad_enabled(grad_enabled):
        flex.compile_friendly_flex_attention(query, query, query, enable_gqa=True)
    assert calls == [{"enable_gqa": True}]


@pytest.mark.parametrize(
    "options",
    [
        {"BLOCK_M": 32},
        {"BACKEND": "TRITON"},
        {"FORCE_USE_FLEX_ATTENTION": False},
    ],
)
def test_kernel_options_are_copied_and_overrides_preserved(monkeypatch, options):
    query = SimpleNamespace(device=SimpleNamespace(type="cuda"), requires_grad=True)
    calls = []
    original = dict(options)
    monkeypatch.setattr(flex, "is_torchdynamo_compiling", lambda: True)
    monkeypatch.setattr(
        flex, "flex_attention", lambda *args, **kwargs: calls.append(kwargs)
    )
    flex.compile_friendly_flex_attention(query, query, query, kernel_options=options)
    expected = dict(original)
    if "BACKEND" not in expected:
        expected.setdefault("FORCE_USE_FLEX_ATTENTION", True)
    assert calls == [{"kernel_options": expected}]
    assert options == original


def test_dflash_owns_one_model_level_rotary_cache():
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    model = DFlashDraftModel(config)
    assert hasattr(model, "rotary_emb")
    assert all(not hasattr(layer.self_attn, "rotary_emb") for layer in model.layers)
    buffers = [
        value
        for _, value in model.rotary_emb.named_buffers()
        if value.is_floating_point()
    ]
    assert len(buffers) == 3
    assert len({value.untyped_storage().data_ptr() for value in buffers}) == 3


def test_dflash_shared_rotary_state_dict_has_no_cache_entries():
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    model = DFlashDraftModel(config)
    state = model.state_dict()
    assert not any("rotary_emb" in name for name in state)
    clone = DFlashDraftModel(config)
    result = clone.load_state_dict(state, strict=False)
    assert result.unexpected_keys == []
    cloned_buffers = [
        value
        for _, value in clone.rotary_emb.named_buffers()
        if value.is_floating_point()
    ]
    original_buffers = [
        value
        for _, value in model.rotary_emb.named_buffers()
        if value.is_floating_point()
    ]
    for actual, expected in zip(cloned_buffers, original_buffers, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dflash_shared_rotary_refuses_mismatched_runtime_config():
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
        rope_theta=10000.0,
    )
    model = DFlashDraftModel(config)
    model.config.rope_theta = 500000.0
    with pytest.raises(ValueError, match="model-level RoPE cache does not match"):
        model._validate_shared_rotary()


@pytest.mark.parametrize(
    ("setting", "value"),
    [("head_dim", 8), ("rope_max_position_embeddings", 128), ("rope_theta", 5000.0)],
)
def test_dflash_shared_rotary_refuses_mismatched_layer_settings(setting, value):
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    model = DFlashDraftModel(config)
    setattr(model.layers[1].self_attn, setting, value)
    with pytest.raises(ValueError, match="cannot be shared with layer 1"):
        model._validate_shared_rotary()


def test_dflash_shared_rotary_refuses_distinct_per_layer_cache():
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    model = DFlashDraftModel(config)
    model.layers[1].self_attn.rotary_emb = DFlashRotaryEmbedding(
        4,
        max_position_embeddings=128,
        base=10000.0,
    )
    with pytest.raises(ValueError, match="different per-layer RoPE cache"):
        model._validate_shared_rotary()


def test_dflash_shared_rotary_validation_skips_non_dflash_layers():
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    model = DFlashDraftModel(config)
    model.layers = torch.nn.ModuleList(
        torch.nn.Identity() for _ in range(config.num_hidden_layers)
    )
    model._validate_shared_rotary()


def test_dflash_shared_attention_requires_shared_rotary():
    from verl_speco.models.dflash import DFlashConfig
    from verl_speco.models.dflash.modeling_dflash import DFlashAttention

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    attention = DFlashAttention(config, use_shared_rotary=True)
    draft_hidden = torch.zeros(1, 2, 8)
    context_hidden = torch.zeros(1, 3, 8)
    draft_positions = torch.zeros(1, 2, dtype=torch.long)
    context_positions = torch.zeros(1, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="pass shared_rotary"):
        attention(draft_hidden, context_hidden, draft_positions, context_positions)


def test_dflash_restore_shared_rotary_rebuilds_nonpersistent_cache():
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    model = DFlashDraftModel(config)
    expected_cos = model.rotary_emb.cos_cached.clone()
    expected_sin = model.rotary_emb.sin_cached.clone()
    model.rotary_emb.cos_cached.zero_()
    model.rotary_emb.sin_cached.zero_()
    model._init_weights(model.rotary_emb)
    torch.testing.assert_close(
        model.rotary_emb.cos_cached, expected_cos, rtol=0, atol=0
    )
    torch.testing.assert_close(
        model.rotary_emb.sin_cached, expected_sin, rtol=0, atol=0
    )


@pytest.mark.parametrize("low_cpu_mem_usage", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dflash_from_pretrained_restores_shared_rotary_cache(
    tmp_path, low_cpu_mem_usage, dtype
):
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    model = DFlashDraftModel(config)
    model.save_pretrained(tmp_path)
    loaded = DFlashDraftModel.from_pretrained(
        tmp_path, low_cpu_mem_usage=low_cpu_mem_usage, torch_dtype=dtype
    )
    model.to(dtype=dtype)
    assert loaded.embed_tokens.weight.dtype == dtype
    for name in ("inv_freq", "cos_cached", "sin_cached"):
        torch.testing.assert_close(
            loaded.rotary_emb.get_buffer(name),
            model.rotary_emb.get_buffer(name),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dflash_loaded_forward_matches_fresh(tmp_path, dtype):
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=32,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=8,
    )
    model = DFlashDraftModel(config)
    model.save_pretrained(tmp_path)
    loaded = DFlashDraftModel.from_pretrained(
        tmp_path, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    fresh = DFlashDraftModel(config).to(dtype=dtype)
    fresh.load_state_dict(loaded.state_dict(), strict=False)

    draft_ids = torch.arange(4).unsqueeze(0)
    # First pass stays within the initial cache; second pass forces growth.
    for context_len in (5, 40):
        features = torch.randn(1, context_len, 32, dtype=dtype)
        context_ids = torch.arange(context_len).unsqueeze(0)
        draft_positions = draft_ids + context_len
        expected = fresh(draft_ids, features, draft_positions, context_ids)
        actual = loaded(draft_ids, features, draft_positions, context_ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shared_rotary_growth_keeps_exact_positions(dtype):
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    config = DFlashConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=8,
    )
    model = DFlashDraftModel(config).to(dtype=dtype)
    rotary = model.rotary_emb
    seq_len = 1024
    cos, sin = rotary(torch.zeros(1, 1, config.head_dim, dtype=dtype), seq_len=seq_len)
    assert rotary.max_seq_len_cached == seq_len

    positions = torch.tensor([255, 256, 257, 600, 1023])
    inv_freq = rotary._inv_freq_fp32()
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    torch.testing.assert_close(
        cos[0, 0, positions], emb.cos().to(dtype), rtol=0, atol=0
    )
    torch.testing.assert_close(
        sin[0, 0, positions], emb.sin().to(dtype), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_shared_rotary_growth_preserves_existing_positions(dtype):
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    dim = 16
    base = 10000.0
    rotary = DFlashRotaryEmbedding(dim, max_position_embeddings=8, base=base).to(dtype)
    cached = rotary.max_seq_len_cached
    before_cos, before_sin = rotary(torch.zeros(1, 1, dim, dtype=dtype), seq_len=cached)

    seq_len = 600
    grown_cos, grown_sin = rotary(torch.zeros(1, 1, dim, dtype=dtype), seq_len=seq_len)
    assert rotary.max_seq_len_cached == seq_len

    # Positions computed before growth must be bitwise identical afterwards, so a
    # short sample does not depend on whether a long sequence ran earlier.
    torch.testing.assert_close(
        grown_cos[0, 0, :cached], before_cos[0, 0, :cached], rtol=0, atol=0
    )
    torch.testing.assert_close(
        grown_sin[0, 0, :cached], before_sin[0, 0, :cached], rtol=0, atol=0
    )

    # Reference: a fresh FP32 cache long enough for ``seq_len``, cast to dtype.
    reference = DFlashRotaryEmbedding(dim, max_position_embeddings=seq_len, base=base)
    ref_cos, ref_sin = reference(
        torch.zeros(1, 1, dim, dtype=torch.float32), seq_len=seq_len
    )
    torch.testing.assert_close(grown_cos[0, 0], ref_cos[0, 0].to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(grown_sin[0, 0], ref_sin[0, 0].to(dtype), rtol=0, atol=0)


def test_shared_rotary_caches_tables_per_device(monkeypatch):
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    rotary = DFlashRotaryEmbedding(16, max_position_embeddings=8, base=10000.0)
    builds = []
    original = DFlashRotaryEmbedding._build_cos_sin_cache

    def counting_build(self, seq_len, dtype, device):
        builds.append((seq_len, dtype, torch.device(device)))
        return original(self, seq_len, dtype, device)

    monkeypatch.setattr(DFlashRotaryEmbedding, "_build_cos_sin_cache", counting_build)

    cpu_x = torch.zeros(1, 1, 16)
    cpu_cos, cpu_sin = rotary(cpu_x, seq_len=64)
    assert cpu_cos.device.type == "cpu"
    assert len(builds) == 1
    expected_cpu_cos = cpu_cos.clone()
    expected_cpu_sin = cpu_sin.clone()
    repeated_cos, repeated_sin = rotary(cpu_x, seq_len=64)
    assert len(builds) == 1
    torch.testing.assert_close(repeated_cos, expected_cpu_cos, rtol=0, atol=0)
    torch.testing.assert_close(repeated_sin, expected_cpu_sin, rtol=0, atol=0)

    meta_x = torch.zeros(1, 1, 16, device="meta")
    meta_cos, meta_sin = rotary(meta_x, seq_len=64)
    assert meta_cos.device.type == "meta"
    assert meta_sin.device.type == "meta"
    assert len(builds) == 2
    assert builds[-1][2].type == "meta"
    rotary(meta_x, seq_len=64)
    assert len(builds) == 2
    assert rotary.get_buffer("cos_cached").device.type == "cpu"
    assert rotary.get_buffer("inv_freq").device.type == "cpu"
    assert {device.type for device in rotary._device_cache} == {"cpu", "meta"}


def test_shared_rotary_slices_before_dtype_conversion():
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    dim = 64
    seq_len = 128
    rotary = DFlashRotaryEmbedding(dim, max_position_embeddings=8192, base=10000.0)
    query = torch.zeros(1, 1, dim, dtype=torch.bfloat16)
    cos, sin = rotary(query, seq_len=seq_len)
    assert cos.dtype == torch.bfloat16
    assert sin.dtype == torch.bfloat16
    assert cos.shape == (1, 1, seq_len, dim)
    assert sin.shape == (1, 1, seq_len, dim)
    expected_bytes = cos.numel() * cos.element_size()
    assert cos.untyped_storage().nbytes() <= expected_bytes
    assert sin.untyped_storage().nbytes() <= expected_bytes
    assert (
        cos.untyped_storage().nbytes()
        < rotary.get_buffer("cos_cached").untyped_storage().nbytes()
    )
    torch.testing.assert_close(
        cos,
        rotary.get_buffer("cos_cached")[:, :, :seq_len, ...].to(torch.bfloat16),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        sin,
        rotary.get_buffer("sin_cached")[:, :, :seq_len, ...].to(torch.bfloat16),
        rtol=0,
        atol=0,
    )


def test_shared_rotary_non_primary_cache_keeps_model_dtype(monkeypatch):
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    rotary = DFlashRotaryEmbedding(16, max_position_embeddings=8, base=10000.0)
    builds = []
    original = DFlashRotaryEmbedding._build_cos_sin_cache

    def counting_build(self, seq_len, dtype, device):
        builds.append((seq_len, dtype, torch.device(device)))
        return original(self, seq_len, dtype, device)

    monkeypatch.setattr(DFlashRotaryEmbedding, "_build_cos_sin_cache", counting_build)

    meta = torch.device("meta")
    bf16_cos, bf16_sin = rotary(
        torch.zeros(1, 1, 16, device=meta, dtype=torch.bfloat16), seq_len=32
    )
    assert bf16_cos.dtype == torch.bfloat16
    assert bf16_sin.dtype == torch.bfloat16
    assert builds == [(32, torch.float32, meta)]

    fp32_cos, fp32_sin = rotary(
        torch.zeros(1, 1, 16, device=meta, dtype=torch.float32), seq_len=32
    )
    assert fp32_cos.dtype == torch.float32
    assert fp32_sin.dtype == torch.float32
    assert len(builds) == 1
    cached_len, cached_dtype, _, _ = rotary._device_cache[meta]
    assert cached_len == 32
    assert cached_dtype == torch.float32


def test_shared_rotary_drops_device_caches_on_module_move():
    from verl_speco.models.dflash.modeling_dflash import DFlashRotaryEmbedding

    rotary = DFlashRotaryEmbedding(16, max_position_embeddings=8, base=10000.0)
    rotary(torch.zeros(1, 1, 16, device="meta"), seq_len=32)
    assert "meta" in {device.type for device in rotary._device_cache}
    rotary.to(dtype=torch.bfloat16)
    assert "meta" not in {device.type for device in rotary._device_cache}
    assert rotary.get_buffer("cos_cached").dtype == torch.bfloat16
    assert rotary.get_buffer("sin_cached").dtype == torch.bfloat16


def _assert_shared_rotary_matches_per_layer(device, model_dtype, context_dtype):
    from verl_speco.models.dflash import (
        DFlashConfig,
        DFlashDecoderLayer,
        DFlashDraftModel,
    )

    config = DFlashConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=32,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=8,
    )
    shared = DFlashDraftModel(config)
    per_layer = DFlashDraftModel(config)
    per_layer.layers = torch.nn.ModuleList(
        DFlashDecoderLayer(config) for _ in range(config.num_hidden_layers)
    )
    del per_layer.rotary_emb
    per_layer.load_state_dict(shared.state_dict(), strict=True)
    shared.to(device=device, dtype=model_dtype)
    per_layer.to(device=device, dtype=model_dtype)

    draft_ids = torch.arange(4, device=device)
    for context_len in (7, 31, 7):
        context_ids = torch.arange(context_len, device=device)
        draft_positions = (draft_ids + context_len).unsqueeze(0)
        features = torch.randn((1, context_len, 32), device=device, dtype=context_dtype)
        expected_context = features.clone().requires_grad_()
        actual_context = features.clone().requires_grad_()
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=model_dtype != context_dtype
        ):
            expected = per_layer(
                draft_ids.unsqueeze(0),
                expected_context,
                draft_positions,
                context_ids.unsqueeze(0),
            )
            actual = shared(
                draft_ids.unsqueeze(0),
                actual_context,
                draft_positions,
                context_ids.unsqueeze(0),
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.float().square().mean().backward()
        expected.float().square().mean().backward()
        torch.testing.assert_close(
            actual_context.grad, expected_context.grad, rtol=0, atol=0
        )
        for actual_param, expected_param in zip(
            shared.parameters(), per_layer.parameters(), strict=True
        ):
            torch.testing.assert_close(
                actual_param.grad, expected_param.grad, rtol=0, atol=0
            )
        expected_rotary = per_layer.layers[0].self_attn.rotary_emb
        assert (
            shared.rotary_emb.max_seq_len_cached == expected_rotary.max_seq_len_cached
        )
        assert shared.rotary_emb.cos_cached.dtype == expected_rotary.cos_cached.dtype
        shared.zero_grad(set_to_none=True)
        per_layer.zero_grad(set_to_none=True)


@pytest.mark.parametrize(
    ("model_dtype", "context_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
def test_shared_rotary_preserves_query_dtype_and_cache_growth(
    model_dtype, context_dtype
):
    _assert_shared_rotary_matches_per_layer(
        torch.device("cpu"), model_dtype, context_dtype
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Triton")
def test_logged_short_gqa_shape_forward_and_backward():
    from torch.nn.attention.flex_attention import create_block_mask
    from torch.nn.functional import scaled_dot_product_attention

    torch.manual_seed(0)
    q = torch.randn(
        1, 32, 56, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    k = torch.randn(
        1, 8, 568, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    v = torch.randn_like(k, requires_grad=True)

    def mask_mod(b, h, q_idx, kv_idx):
        return kv_idx <= 512 + (q_idx // 7) * 7

    block_mask = create_block_mask(
        mask_mod, B=1, H=None, Q_LEN=56, KV_LEN=568, device="cuda"
    )
    output = flex.compile_friendly_flex_attention(
        q, k, v, block_mask=block_mask, enable_gqa=True
    )
    dense_mask = torch.arange(568, device="cuda")[None, :] <= (
        512 + (torch.arange(56, device="cuda")[:, None] // 7) * 7
    )
    reference = scaled_dot_product_attention(
        q,
        k.repeat_interleave(4, dim=1),
        v.repeat_interleave(4, dim=1),
        attn_mask=dense_mask,
    )
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)
    gradients = torch.autograd.grad(output.float().square().mean(), (q, k, v))
    assert all(torch.isfinite(grad).all() for grad in gradients)
