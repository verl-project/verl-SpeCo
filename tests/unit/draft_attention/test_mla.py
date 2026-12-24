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
"""GLM-5 style MLA draft backbone used by DSpark training."""

from __future__ import annotations

import pytest
import math

torch = pytest.importorskip("torch")

from verl_speco.models.dflash.draft_attention.mla import DFlashMLAAttention  # noqa: E402
from verl_speco.models.dflash import DFlashDecoderLayer  # noqa: E402
from verl_speco.models.dflash.rope import (  # noqa: E402
    _apply_rotary_interleaved,
    _apply_rotary_neox,
    _yarn_apply_mscale,
    _yarn_get_mscale,
)
from verl_speco.models.dspark.configuration_dspark import DSparkConfig  # noqa: E402
from verl_speco.models.dspark.modeling_dspark import DSparkDraftModel  # noqa: E402

_MLA_DIMS = dict(
    q_lora_rank=8,
    kv_lora_rank=8,
    qk_nope_head_dim=4,
    qk_rope_head_dim=4,
    v_head_dim=4,
)


def _mla_config(**overrides) -> DSparkConfig:
    kwargs = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_target_layers=2,
        num_context_layers=2,
        target_hidden_size=16,
        target_num_hidden_layers=2,
        vocab_size=32,
        max_position_embeddings=32,
        block_size=2,
        num_anchors=4,
        markov_rank=0,
        draft_attn="mla",
        **_MLA_DIMS,
    )
    kwargs.update(overrides)
    return DSparkConfig(**kwargs)


def _tiny_attention(**overrides) -> DFlashMLAAttention:
    torch.manual_seed(0)
    return DFlashMLAAttention(_mla_config(**overrides)).float().eval()


def test_mla_config_normalizes_topology_and_architecture() -> None:
    config = _mla_config()

    assert config.draft_attn == "mla"
    assert config.head_dim == config.qk_rope_head_dim
    assert config.num_key_value_heads == config.num_attention_heads
    assert config.architectures == ["Glm5DSparkForCausalLM"]


def test_gqa_config_keeps_qwen3_dspark_architecture() -> None:
    config = _mla_config(
        draft_attn="gqa",
        q_lora_rank=None,
        kv_lora_rank=None,
        qk_nope_head_dim=None,
        qk_rope_head_dim=None,
        v_head_dim=None,
    )

    assert config.architectures == ["Qwen3DSparkModel"]


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"kv_lora_rank": None}, "kv_lora_rank"),
        ({"qk_rope_head_dim": None}, "qk_rope_head_dim"),
        ({"qk_rope_head_dim": 3}, "even"),
        ({"v_head_dim": 0}, "v_head_dim"),
        ({"use_sliding_window": True, "sliding_window": 8}, "sliding-window"),
    ],
)
def test_mla_config_rejects_invalid_topology(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        _mla_config(**overrides)


def test_mla_config_round_trips_through_dict() -> None:
    config = _mla_config()

    exported = config.to_dict()
    assert exported["architectures"] == ["Glm5DSparkForCausalLM"]
    assert exported["draft_attn"] == "mla"

    reloaded = DSparkConfig.from_dspark_dict(exported)
    assert reloaded.draft_attn == "mla"
    assert reloaded.architectures == ["Glm5DSparkForCausalLM"]
    assert reloaded.kv_lora_rank == config.kv_lora_rank


def test_from_dspark_dict_detects_glm5_snapshots() -> None:
    reloaded = DSparkConfig.from_dspark_dict(
        {
            "model_type": "glm5_dspark",
            "architectures": ["DSparkDraftModel"],
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            **_MLA_DIMS,
        }
    )

    assert reloaded.draft_attn == "mla"
    assert reloaded.architectures == ["Glm5DSparkForCausalLM"]


def test_dspark_model_dispatches_to_mla_decoder_layers() -> None:
    model = DSparkDraftModel(_mla_config())
    layer = model.layers[0]

    assert isinstance(layer, DFlashDecoderLayer)
    attention = layer.self_attn
    assert isinstance(attention, DFlashMLAAttention)
    assert attention.q_a_proj.out_features == _MLA_DIMS["q_lora_rank"]
    assert attention.kv_a_proj_with_mqa.out_features == (
        _MLA_DIMS["kv_lora_rank"] + _MLA_DIMS["qk_rope_head_dim"]
    )
    assert attention.kv_b_proj.in_features == _MLA_DIMS["kv_lora_rank"]
    assert attention.o_proj.in_features == 2 * _MLA_DIMS["v_head_dim"]


def test_interleaved_rotary_pairs_adjacent_channels() -> None:
    cos_half = torch.randn(1, 1, 5, 2)
    sin_half = torch.randn(1, 1, 5, 2)
    cos = torch.cat([cos_half, cos_half], dim=-1)
    sin = torch.cat([sin_half, sin_half], dim=-1)
    x = torch.randn(1, 2, 5, 4)

    output = _apply_rotary_interleaved(x, cos, sin)

    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    expected = torch.stack(
        [x_even * cos_half - x_odd * sin_half, x_odd * cos_half + x_even * sin_half],
        dim=-1,
    ).flatten(-2)
    torch.testing.assert_close(output, expected)
    assert not torch.allclose(output, _apply_rotary_neox(x, cos, sin))


def test_yarn_mscale_scales_attention_by_squared_factor() -> None:
    rope_parameters = {"rope_type": "yarn", "factor": 2.0, "mscale_all_dim": 1.0}

    expected = 0.5 * _yarn_get_mscale(2.0, 1.0) ** 2
    assert _yarn_apply_mscale(rope_parameters, 0.5) == pytest.approx(expected)
    assert _yarn_apply_mscale(None, 0.5) == 0.5
    assert _yarn_apply_mscale({"rope_type": "default"}, 0.5) == 0.5


def test_mla_forward_matches_explicit_masked_softmax(monkeypatch) -> None:
    attention = _tiny_attention()
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    captured: dict[str, torch.Tensor | float] = {}

    def capture_sdpa(query, key, value, **kwargs):
        captured.update(q=query, k=key, v=value, scale=kwargs["scale"])
        return original_sdpa(query, key, value, **kwargs)

    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", capture_sdpa
    )
    # Compare the attention output directly; the projection is tested by shape.
    attention.o_proj = torch.nn.Identity()

    draft_hidden = torch.randn(1, 3, 16)
    context_hidden = torch.randn(1, 2, 16)
    draft_position_ids = torch.tensor([[2, 3, 4]])
    context_position_ids = torch.tensor([[0, 1]])
    allowed = torch.tensor(
        [
            [
                [
                    [True, True, False, False, False],
                    [True, True, True, False, False],
                    [True, False, False, True, False],
                ]
            ]
        ]
    )

    output = attention(
        draft_hidden,
        context_hidden,
        draft_position_ids,
        context_position_ids,
        dense_attention_mask=allowed,
    )

    query = captured["q"]
    key = captured["k"]
    value = captured["v"]
    assert key.shape[-1] == attention.qk_head_dim
    # v is zero-padded from v_head_dim to qk_head_dim before attention.
    assert value.shape[-1] == attention.qk_head_dim

    scores = query @ key.transpose(-1, -2) * captured["scale"]
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    reference = scores.softmax(dim=-1) @ value
    reference = reference[..., : attention.v_head_dim]
    reference = reference.transpose(1, 2).reshape(1, 3, -1)

    assert output.shape == (1, 3, 2 * _MLA_DIMS["v_head_dim"])
    torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-5)


def test_mla_attention_dispatches_to_flex_without_gqa(monkeypatch) -> None:
    attention = _tiny_attention()
    calls: dict[str, object] = {}

    def fake_flex(query, key, value, **kwargs):
        calls.update(kwargs)
        return torch.zeros_like(query)

    monkeypatch.setattr(
        "verl_speco.models.dflash.draft_attention.mla.compile_friendly_flex_attention",
        fake_flex,
    )

    output = attention(
        torch.randn(1, 2, 16),
        torch.randn(1, 2, 16),
        torch.tensor([[2, 3]]),
        torch.tensor([[0, 1]]),
        block_mask=object(),
    )

    assert calls["enable_gqa"] is False
    assert calls["scale"] == pytest.approx(attention.scaling)
    assert output.shape == (1, 2, 16)


def test_mla_attention_rejects_oversized_value_heads() -> None:
    with pytest.raises(ValueError, match="v_head_dim"):
        _tiny_attention(v_head_dim=16)


def test_mla_attention_rejects_two_masks() -> None:
    attention = _tiny_attention()
    with pytest.raises(ValueError, match="both block_mask and dense_attention_mask"):
        attention(
            torch.randn(1, 2, 16),
            torch.randn(1, 2, 16),
            torch.tensor([[2, 3]]),
            torch.tensor([[0, 1]]),
            block_mask=object(),
            dense_attention_mask=torch.ones(1, 1, 2, 4, dtype=torch.bool),
        )


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("q_rank", [8, None])
@pytest.mark.parametrize("yarn", [False, True])
def test_mla_reference_outputs_and_gradients(interleaved, q_rank, yarn):
    """Reconstruct the unpadded attention and rotations without calling SDPA."""
    rope = (
        dict(
            rope_type="yarn",
            factor=4.0,
            original_max_position_embeddings=16,
            attention_factor=1.25,
            mscale_all_dim=1.0,
        )
        if yarn
        else None
    )
    attn = _tiny_attention(
        q_lora_rank=q_rank, rope_interleave=interleaved, rope_parameters=rope
    )
    draft = torch.randn(2, 2, 16, requires_grad=True)
    context = torch.randn(2, 3, 16, requires_grad=True)
    positions = torch.tensor([[1, 3, 5, 7, 8], [2, 6, 8, 10, 11]])
    mask = torch.tensor([True, False, True, True, True])[None, None, None, :]
    actual = attn(
        draft, context, positions[:, 3:], positions[:, :3], dense_attention_mask=mask
    )

    def rotate(x, pos):
        # x is [batch, sequence, heads, 4]. Pair adjacent or split-half channels.
        # For dim=4, base=10000, original context=16 and beta=32/1,
        # YaRN's ramp is [0,1]. Only the second frequency is interpolated.
        phase = pos.float()[..., None, None] * torch.tensor(
            [1.0, 0.0025 if yarn else 0.01]
        )
        if not interleaved:
            x = x[..., [0, 2, 1, 3]]
        pairs = torch.view_as_complex(x.contiguous().reshape(*x.shape[:-1], 2, 2))
        rotated = torch.view_as_real(
            pairs * torch.polar(torch.ones_like(phase), phase)
        ).flatten(-2)
        rotated = rotated * (1.25 if yarn else 1.0)
        return rotated if interleaved else rotated[..., [0, 2, 1, 3]]

    q = (
        attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(draft)))
        if q_rank
        else attn.q_proj(draft)
    )
    q_plain, q_rot = q.reshape(2, 2, 2, 8).chunk(2, -1)
    latent, k_rot = attn.kv_a_proj_with_mqa(torch.cat([context, draft], 1)).split(
        [8, 4], -1
    )
    key, value = (
        attn.kv_b_proj(attn.kv_a_layernorm(latent)).reshape(2, 5, 2, 8).chunk(2, -1)
    )
    scores = torch.einsum("bqhd,bkhd->bhqk", q_plain, key)
    scores = scores + torch.einsum(
        "bqhd,bkd->bhqk",
        rotate(q_rot, positions[:, 3:]),
        rotate(k_rot.unsqueeze(2), positions).squeeze(2),
    )
    scale = (1 + 0.1 * math.log(4.0)) ** 2 if yarn else 1.0
    weights = (scores * scale / 8**0.5).masked_fill(~mask, -torch.inf).softmax(-1)
    expected = attn.o_proj(torch.einsum("bhqk,bkhd->bqhd", weights, value).flatten(2))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    inputs = (draft, context, *attn.parameters())
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        rtol=1e-4,
        atol=1e-5,
    )


def test_yarn_real_rotary_and_config_reload(tmp_path):
    config = _mla_config(
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 50000.0,
            "factor": 2.0,
            "original_max_position_embeddings": 16,
            "mscale_all_dim": 1.0,
            "mscale": 1.0,
            "attention_factor": 1.25,
        }
    )
    config.save_pretrained(tmp_path)
    loaded = DSparkConfig.from_dspark_pretrained(tmp_path)
    attention = DSparkDraftModel(loaded).layers[0].self_attn
    assert attention.config.rope_parameters["rope_theta"] == 50000.0
    assert attention.rotary_emb.attention_scaling == pytest.approx(1.25)
    assert attention.scaling == pytest.approx(_yarn_get_mscale(2.0) ** 2 / 8**0.5)
    assert torch.isfinite(attention.rotary_emb.inv_freq).all()
    assert not any("rotary_emb" in key for key in attention.state_dict())


def test_zero_rope_target_to_dspark_training():
    from verl_speco.models.dflash.draft_attention import (
        inspect_target_attention,
        select_draft_attention,
    )

    profile = inspect_target_attention(
        dict(
            layer_types=["linear_attention", "deepseek_sparse_attention"],
            q_lora_rank=2048,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=0,
            v_head_dim=256,
        )
    )
    spec = select_draft_attention(profile, mode="target", draft_model="dspark")
    model = DSparkDraftModel(_mla_config(**spec.config_kwargs))
    assert model.layers[0].self_attn.qk_head_dim == 256
    output = model(
        torch.tensor([[1, 2]]),
        torch.randn(1, 2, 16),
        torch.tensor([[2, 3]]),
        torch.tensor([[0, 1]]),
    )
    output.sum().backward()
    assert torch.isfinite(output).all()
    for param in model.layers[0].self_attn.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


@torch.no_grad()
def test_flex_and_dense_mla_agree(monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    monkeypatch.setattr(
        "verl_speco.models.dflash.draft_attention.mla.compile_friendly_flex_attention",
        flex_attention,
    )
    attention = _tiny_attention()
    inputs = (
        torch.randn(1, 2, 16),
        torch.randn(1, 2, 16),
        torch.tensor([[2, 3]]),
        torch.tensor([[0, 1]]),
    )
    mask = create_block_mask(lambda b, h, q, kv: kv != 1, 1, 1, 2, 4, device="cpu")
    dense = torch.tensor([True, False, True, True])[None, None, None, :]
    torch.testing.assert_close(
        attention(*inputs, block_mask=mask),
        attention(*inputs, dense_attention_mask=dense),
    )


def test_mla_not_available_to_other_drafters():
    from verl_speco.models.dflash2 import DFlash2Config
    from verl_speco.models.domino import DominoConfig

    for cls in (DFlash2Config, DominoConfig):
        with pytest.raises(ValueError, match="unavailable"):
            cls(draft_attn="mla", **_MLA_DIMS)


@pytest.mark.parametrize("preset", ["default", "glm5"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_preset_flex_matches_dense(monkeypatch, preset, device, dtype):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    from verl_speco.models.dflash.draft_attention.selection import MLA_PRESETS

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for compiled FlexAttention backward")
    # PyTorch explicitly disallows FlexAttention backward on CPU. Compare real
    # CPU forward; the CUDA case runs the generated forward/backward kernels.
    if device == "cpu":
        monkeypatch.setattr(
            "verl_speco.models.dflash.draft_attention.mla.compile_friendly_flex_attention",
            flex_attention,
        )
    config = {**MLA_PRESETS[preset], "q_lora_rank": 6, "kv_lora_rank": 4}
    attention = _tiny_attention(**config).to(device=device, dtype=dtype)
    hidden = torch.randn(1, 2, 16, device=device, dtype=dtype, requires_grad=True)
    context = torch.randn(1, 3, 16, device=device, dtype=dtype, requires_grad=True)
    positions = (
        torch.tensor([[93, 94]], device=device),
        torch.tensor([[80, 84, 90]], device=device),
    )
    mask = create_block_mask(lambda b, h, q, kv: kv != 1, 1, 1, 2, 5, device=device)
    dense_mask = torch.tensor([True, False, True, True, True], device=device)[
        None, None, None, :
    ]
    with torch.set_grad_enabled(device == "cuda"):
        actual = attention(hidden, context, *positions, block_mask=mask)
        expected = attention(
            hidden, context, *positions, dense_attention_mask=dense_mask
        )
    atol, rtol = (3e-3, 3e-2) if dtype == torch.bfloat16 else (1e-5, 1e-4)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    if device == "cuda":
        inputs = (hidden, context, *attention.parameters())
        gradient = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, gradient),
            torch.autograd.grad(expected, inputs, gradient),
            atol=atol,
            rtol=rtol,
        )


def test_nested_legacy_mla_checkpoint_restores_weights():
    original = DSparkDraftModel(_mla_config())
    fields = original.config.to_dict()
    fields.pop("draft_attn")
    fields["architectures"] = ["DSparkDraftModel"]
    fields["transformer_layer_config"] = {name: fields.pop(name) for name in _MLA_DIMS}
    config = DSparkConfig.from_dspark_dict(fields)
    assert config.to_dict()["architectures"] == ["Glm5DSparkForCausalLM"]
    restored = DSparkDraftModel(config)
    restored.load_state_dict(original.state_dict(), strict=True)
    assert isinstance(restored.layers[0].self_attn, DFlashMLAAttention)


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("q_rank", [8, None])
@pytest.mark.parametrize("yarn", [False, True])
def test_transformers_mla_outputs_and_gradients(interleaved, q_rank, yarn):
    """Compare the adapter to unmodified HF MLA with a full-sequence mask."""
    from copy import deepcopy
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Attention

    rope = (
        dict(
            rope_type="yarn",
            factor=4.0,
            original_max_position_embeddings=16,
            mscale_all_dim=1.0,
        )
        if yarn
        else None
    )
    adapter = _tiny_attention(
        q_lora_rank=q_rank,
        rope_interleave=interleaved,
        rope_parameters=rope,
        rms_norm_eps=1e-5,
    )
    assert isinstance(adapter, DeepseekV3Attention)
    config = deepcopy(adapter.config)
    config._attn_implementation = "sdpa"
    reference = DeepseekV3Attention(config, layer_idx=0).float().eval()
    reference.is_causal = False
    for name in ("q_a_layernorm", "kv_a_layernorm"):
        if hasattr(reference, name):
            getattr(reference, name).variance_epsilon = config.rms_norm_eps
    reference.load_state_dict(adapter.state_dict(), strict=True)
    draft = torch.randn(2, 2, 16, requires_grad=True)
    context = torch.randn(2, 3, 16, requires_grad=True)
    positions = torch.tensor([[1, 3, 5, 7, 8], [2, 6, 8, 10, 11]])
    mask = torch.ones(2, 1, 5, 5, dtype=torch.bool)
    mask[:, :, 3:, 1] = False
    actual = adapter(
        draft,
        context,
        positions[:, 3:],
        positions[:, :3],
        dense_attention_mask=mask[:, :, 3:],
    )
    hidden = torch.cat((context, draft), dim=1)
    expected = reference(hidden, adapter.rotary_emb(hidden, positions), mask)[0][:, 3:]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(
        actual, (draft, context, *adapter.parameters()), grad
    )
    expected_grads = torch.autograd.grad(
        expected, (draft, context, *reference.parameters()), grad
    )
    torch.testing.assert_close(actual_grads, expected_grads, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("loss_mode", ["full_vocab", "restricted_ce", "sampled_ce"])
def test_dflash_bfloat16_loss_without_autocast(loss_mode):
    """Explicit BF16 CE must fit the FP32 per-token diagnostic buffer."""
    from tests.unit.mla_test_utils import make_mla_training_model, mla_training_inputs

    model = make_mla_training_model(algorithm="dflash").to(dtype=torch.bfloat16)
    model.loss_mode = loss_mode
    batch = mla_training_inputs()
    batch["hidden_states_list"] = [x.bfloat16() for x in batch["hidden_states_list"]]
    batch["target_last_hidden_states"] = batch["target_last_hidden_states"].bfloat16()
    batch["lm_head_weight"] = batch["lm_head_weight"].bfloat16()
    loss = model(**batch)[0]
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
