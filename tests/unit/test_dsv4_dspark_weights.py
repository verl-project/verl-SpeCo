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
"""CPU tests for DSV4 DSpark released-weight mapping and dequantization."""

from __future__ import annotations

import importlib
import json

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

dsv4_weights = pytest.importorskip("verl_speco.models.dsv4_dspark.weights")

map_released_key = dsv4_weights.map_released_key
_unpack_fp4 = dsv4_weights._unpack_fp4
_expand_scale = dsv4_weights._expand_scale
_dequant_weight = dsv4_weights._dequant_weight
_dequant_fp8 = dsv4_weights._dequant_fp8
load_released_draft = dsv4_weights.load_released_draft


def _require_optional_modules(*module_names: str) -> None:
    """Skip only when an optional external dependency cannot be imported.

    This deliberately does not wrap the project's own modeling/backend import:
    an import bug in our modules must fail the test rather than silently skip
    the entire model test group. Handles ``ImportError`` explicitly so behavior
    is independent of pytest's version-dependent ``importorskip`` default.
    """

    for module_name in module_names:
        try:
            importlib.import_module(module_name)
        except (ImportError, OSError, RuntimeError) as exc:
            pytest.skip(f"optional stack {module_name!r} is unavailable: {exc}")


def _require_dsv4_model_stack() -> None:
    """Skip model-building tests when optional external dependencies are broken.

    The package lazy-imports the modeling (see ``dsv4_dspark/__init__``), so the
    pure mapping/dequantization tests run everywhere; external stack availability
    is checked first, then modeling imports are allowed to fail loudly so real
    project import bugs are not hidden as skips.
    """

    _require_optional_modules("transformers", "verl.utils.device")
    importlib.import_module("verl_speco.models.dsv4_dspark.modeling_dsv4_dspark")


def _require_backend_stack() -> None:
    _require_dsv4_model_stack()
    importlib.import_module("verl_speco.backends.dsv4_dspark_trainer_backend")


def test_map_released_key_covers_every_namespace():
    assert map_released_key("embed.weight") == "embed_tokens.weight"
    assert map_released_key("head.weight") == "lm_head.weight"
    assert map_released_key("mtp.0.main_proj.weight") == "fc.weight"
    assert map_released_key("mtp.0.main_norm.weight") == "hidden_norm.weight"
    assert map_released_key("mtp.1.norm.weight") == "norm.weight"
    assert map_released_key("mtp.0.markov_head.markov_w1.weight") == (
        "markov_head.markov_w1.weight"
    )
    assert map_released_key("mtp.0.confidence_head.proj.weight") == (
        "confidence_head.proj.weight"
    )
    assert map_released_key("mtp.0.hc_head_fn") == "hc_head.hc_fn"
    assert map_released_key("mtp.0.hc_attn_fn") == "layers.0.attn_hc.fn"
    assert map_released_key("mtp.1.ffn.gate.weight") == "layers.1.ffn.router.weight"
    assert map_released_key("mtp.2.ffn.experts.3.w2.weight") == (
        "layers.2.ffn.experts.w2_idx_3"
    )
    # Non-draft keys are skipped.
    assert map_released_key("layers.0.foo.weight") is None
    assert map_released_key("mtp.0.ffn.experts.0.w1.scale") is None


def test_expand_scale_standard_block():
    scale = torch.tensor([[2.0]], dtype=torch.float32)
    expanded = _expand_scale(scale, (2, 2), block=(2, 2))
    assert torch.equal(expanded, torch.full((2, 2), 2.0))


def test_unpack_fp4_nibble_order():
    # Byte 0x21 -> low nibble 1 (0.5), high nibble 2 (1.0).
    out = _unpack_fp4(torch.tensor([[0x21]], dtype=torch.int8))
    assert out.shape == (1, 2)
    torch.testing.assert_close(out, torch.tensor([[0.5, 1.0]]))


def test_dequant_weight_int8_scale_offset():
    weight = torch.tensor([[2, -4]], dtype=torch.int8)
    scale = torch.tensor([[0.5, 0.25]], dtype=torch.float32)
    offset = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    out = _dequant_weight(weight, scale, offset, target_dtype=torch.float32)
    torch.testing.assert_close(out, torch.tensor([[1.0, 0.0]]))


def test_dequant_fp8_block_scale():
    weight = torch.tensor([[2.0, 3.0]], dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    out = _dequant_fp8(weight, scale, target_dtype=torch.float32, block=(1, 1))
    torch.testing.assert_close(out, torch.tensor([[2.0, 1.5]]))


def _tiny_dsv4_model():
    _require_dsv4_model_stack()
    from verl_speco.models.dsv4_dspark import DSV4DSparkConfig, DSV4DSparkDraftModel

    config = DSV4DSparkConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        target_hidden_size=64,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[5, 6],
        mask_token_id=127,
        block_size=4,
        num_anchors=2,
        markov_rank=8,
        dsv4_num_heads=4,
        dsv4_head_dim=16,
        dsv4_rope_head_dim=8,
        dsv4_q_lora_rank=16,
        dsv4_o_lora_rank=16,
        dsv4_o_groups=2,
        dsv4_n_routed_experts=4,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=32,
        dsv4_hc_mult=2,
    )
    return DSV4DSparkDraftModel(config)


def test_load_released_draft_bf16(tmp_path):
    model = _tiny_dsv4_model()
    released = {
        "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
        "mtp.0.ffn.gate.weight": model.layers[0].ffn.router.weight.detach().clone(),
        "mtp.0.ffn.experts.0.w1.weight": model.layers[0]
        .ffn.experts.w1.detach()[0]
        .clone(),
    }
    # Perturb so a successful load is observable.
    for value in released.values():
        value.add_(1.0)
    safetensors_torch.save_file(released, str(tmp_path / "model-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {key: "model-00001.safetensors" for key in released}}
        ),
        encoding="utf-8",
    )

    loaded = load_released_draft(
        model,
        str(tmp_path),
        n_draft_layers=2,
        verbose=False,
        target_dtype=torch.float32,
    )

    assert loaded
    torch.testing.assert_close(model.fc.weight, released["mtp.0.main_proj.weight"])
    assert torch.equal(
        model.layers[0].ffn.experts.w1[0], released["mtp.0.ffn.experts.0.w1.weight"]
    )


def _write_index(tmp_path, tensors, filename="model-00001.safetensors"):
    safetensors_torch.save_file(tensors, str(tmp_path / filename))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: filename for key in tensors}}),
        encoding="utf-8",
    )


def test_load_released_draft_rejects_shape_mismatch(tmp_path):
    model = _tiny_dsv4_model()
    _write_index(
        tmp_path,
        {"mtp.0.main_proj.weight": torch.zeros(4, 4, dtype=torch.float32)},
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_load_released_draft_rejects_unknown_model_key(tmp_path):
    model = _tiny_dsv4_model()
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            # maps to layers.0.ffn.shared_experts.w4.* which the model lacks.
            "mtp.0.ffn.shared_experts.w4.weight": torch.zeros(4, 64),
        },
    )
    with pytest.raises(ValueError, match="no matching model parameter"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_load_released_draft_rejects_expert_overflow(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            "mtp.0.ffn.experts.99.w1.weight": torch.zeros(expert_shape),
        },
    )
    with pytest.raises(ValueError, match="out of range"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_load_released_draft_rejects_index_without_mtp(tmp_path):
    model = _tiny_dsv4_model()
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layers.0.attn.wq_a.weight": "a.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no mtp"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_load_released_draft_requires_essential_key(tmp_path):
    model = _tiny_dsv4_model()
    _write_index(
        tmp_path,
        {"mtp.0.ffn.gate.weight": model.layers[0].ffn.router.weight.detach().clone()},
    )
    with pytest.raises(ValueError, match="required key"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_load_released_draft_routes_experts_to_owner_rank(tmp_path, monkeypatch):
    _require_dsv4_model_stack()
    from verl_speco.models.dsv4_dspark.backbone import moe_ep

    # Isolate and restore the process-global EP context so skipping this test
    # or running it in a different order cannot affect later model tests.
    monkeypatch.setattr(moe_ep, "_EP", None)
    # 4 global experts over 2 ranks -> rank 1 builds 2 local experts at slots 0,1.
    moe_ep.configure(group=None, rank=1, size=2, experts_per_rank=2)
    model = _tiny_dsv4_model()
    assert model.layers[0].ffn.experts.w1.shape[0] == 2
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])

    tensors = {"mtp.0.main_proj.weight": model.fc.weight.detach().clone()}
    for expert_idx in range(4):
        tensors[f"mtp.0.ffn.experts.{expert_idx}.w1.weight"] = torch.full(
            expert_shape, float(expert_idx)
        )
    _write_index(tmp_path, tensors)

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    # Rank 1 owns global experts 2 and 3; they land in local slots 0 and 1.
    torch.testing.assert_close(
        model.layers[0].ffn.experts.w1[0], torch.full(expert_shape, 2.0)
    )
    torch.testing.assert_close(
        model.layers[0].ffn.experts.w1[1], torch.full(expert_shape, 3.0)
    )


def test_dsv4_load_draft_state_dict_selects_mtp_index(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    safetensors_torch.save_file(
        {"mtp.0.ffn.gate.weight": torch.zeros(4, 64)},
        str(tmp_path / "draft.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.ffn.gate.weight": "draft.safetensors"}}),
        encoding="utf-8",
    )
    safetensors_torch.save_file(
        {"layers.0.attn.wq_a.weight": torch.zeros(1, 1)},
        str(tmp_path / "main.safetensors"),
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layers.0.attn.wq_a.weight": "main.safetensors"}}),
        encoding="utf-8",
    )

    state = backend._load_draft_state_dict(str(tmp_path))

    assert set(state) == {"mtp.0.ffn.gate.weight"}


def test_load_released_draft_rejects_mismatched_ep_context(tmp_path):
    model = _tiny_dsv4_model()  # holds all 4 experts
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            "mtp.0.ffn.experts.0.w1.weight": torch.zeros_like(
                model.layers[0].ffn.experts.w1[0]
            ),
        },
    )
    with pytest.raises(ValueError, match="expert-parallel context"):
        load_released_draft(
            model,
            str(tmp_path),
            n_draft_layers=2,
            target_dtype=torch.float32,
            ep_rank=0,
            experts_per_rank=2,
        )


def test_dsv4_load_draft_state_dict_merges_split_mtp_indices(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    safetensors_torch.save_file(
        {"mtp.0.ffn.gate.weight": torch.zeros(4, 64)},
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {"mtp.1.ffn.gate.weight": torch.zeros(4, 64)},
        str(tmp_path / "b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.ffn.gate.weight": "a.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.1.ffn.gate.weight": "b.safetensors"}}),
        encoding="utf-8",
    )

    state = backend._load_draft_state_dict(str(tmp_path))

    assert set(state) == {"mtp.0.ffn.gate.weight", "mtp.1.ffn.gate.weight"}


def test_dsv4_confidence_bias_key_mapping_both_directions():
    from verl_speco.tools.convert_checkpoint import _map_key

    assert (
        map_released_key("mtp.2.confidence_head.proj.weight")
        == "confidence_head.proj.weight"
    )
    assert (
        map_released_key("mtp.2.confidence_head.proj.bias")
        == "confidence_head.proj.bias"
    )
    assert _map_key("confidence_head.proj.weight", 3) == [
        "mtp.2.confidence_head.proj.weight"
    ]
    assert _map_key("confidence_head.proj.bias", 3) == [
        "mtp.2.confidence_head.proj.bias"
    ]


@pytest.mark.parametrize(
    "model_key",
    [
        "embed_tokens.weight",
        "lm_head.weight",
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
        "confidence_head.proj.bias",
        "hc_head.hc_fn",
        "hc_head.hc_base",
        "hc_head.hc_scale",
        "layers.0.attn_hc.fn",
        "layers.0.ffn_hc.scale",
        "layers.0.ffn.router.weight",
        "layers.0.ffn.router.bias",
        "layers.1.attn.wq_a.weight",
        "layers.1.attn.attn_sink",
        "layers.1.attn_norm.weight",
        "layers.1.ffn_norm.weight",
        "layers.0.ffn.shared_experts.w1.weight",
    ],
)
def test_dsv4_key_mapping_roundtrip(model_key):
    from verl_speco.tools.convert_checkpoint import _map_key

    released = _map_key(model_key, 3)
    assert released is not None and len(released) == 1, model_key
    assert map_released_key(released[0]) == model_key


def test_dsv4_expert_key_mapping_roundtrip():
    from verl_speco.tools.convert_checkpoint import _map_key

    released = _map_key("layers.0.ffn.experts.w1", 3)
    assert released == ["mtp.0.ffn.experts.{e}.w1.weight"]
    assert map_released_key(released[0].format(e=7)) == "layers.0.ffn.experts.w1_idx_7"


def test_load_released_draft_loads_mhc_scale_params(tmp_path):
    model = _tiny_dsv4_model()
    attn_scale = model.layers[0].attn_hc.scale.detach().clone().add_(1.0)
    head_scale = model.hc_head.hc_scale.detach().clone().add_(1.0)
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            "mtp.0.hc_attn_scale": attn_scale,
            "mtp.0.hc_head_scale": head_scale,
        },
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    torch.testing.assert_close(model.layers[0].attn_hc.scale, attn_scale)
    torch.testing.assert_close(model.hc_head.hc_scale, head_scale)


def test_dsv4_key_mapping_roundtrip_exhaustive():
    _require_dsv4_model_stack()
    from verl_speco.models.dsv4_dspark import DSV4DSparkConfig, DSV4DSparkDraftModel
    from verl_speco.tools.convert_checkpoint import _map_key

    # Include the optional confidence head so its keys are covered too.
    config = DSV4DSparkConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        target_hidden_size=64,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[5, 6],
        mask_token_id=127,
        block_size=4,
        num_anchors=2,
        markov_rank=8,
        enable_confidence_head=True,
        dsv4_num_heads=4,
        dsv4_head_dim=16,
        dsv4_rope_head_dim=8,
        dsv4_q_lora_rank=16,
        dsv4_o_lora_rank=16,
        dsv4_o_groups=2,
        dsv4_n_routed_experts=4,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=32,
        dsv4_hc_mult=2,
    )
    model = DSV4DSparkDraftModel(config)

    unmapped = []
    for key in model.state_dict():
        if key.startswith("layers.") and ".ffn.experts.w" in key:
            released = _map_key(key, 3)
            assert released is not None and "{e}" in released[0], key
            assert map_released_key(released[0].format(e=0)) == f"{key}_idx_0"
            continue
        released = _map_key(key, 3)
        if released is None:
            unmapped.append(key)
            continue
        assert len(released) == 1, (key, released)
        assert map_released_key(released[0]) == key, (key, released[0])
    assert not unmapped, f"unmapped model keys: {unmapped}"


def test_convert_checkpoint_end_to_end():
    from verl_speco.tools.convert_checkpoint import convert

    model = _tiny_dsv4_model()  # 2 draft layers, 4 experts
    out, skipped, n_unstacked = convert(model.state_dict(), 2)

    # Context projection / final norm / expert unstacking / confidence head.
    assert "mtp.0.main_proj.weight" in out
    assert "mtp.1.norm.weight" in out
    assert "mtp.0.ffn.experts.0.w1.weight" in out
    assert "mtp.0.ffn.experts.3.w1.weight" in out
    assert n_unstacked == 6  # per layer: w1, w3, w2
    # Every emitted key maps back to a model parameter name (round-trip).
    for key in out:
        assert key.startswith("mtp.") or key in ("embed.weight", "head.weight"), key
        mapped = map_released_key(key)
        assert mapped is not None, key
    # Only the (unused) lm_head is expected to be skipped, if present at all.
    assert all("freqs_cis" not in key for key in skipped)


def _tiny_dsv4_model_with_confidence():
    _require_dsv4_model_stack()
    from verl_speco.models.dsv4_dspark import DSV4DSparkConfig, DSV4DSparkDraftModel

    config = DSV4DSparkConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        target_hidden_size=64,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[5, 6],
        mask_token_id=127,
        block_size=4,
        num_anchors=2,
        markov_rank=8,
        enable_confidence_head=True,
        dsv4_num_heads=4,
        dsv4_head_dim=16,
        dsv4_rope_head_dim=8,
        dsv4_q_lora_rank=16,
        dsv4_o_lora_rank=16,
        dsv4_o_groups=2,
        dsv4_n_routed_experts=4,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=32,
        dsv4_hc_mult=2,
    )
    return DSV4DSparkDraftModel(config)


def test_load_released_draft_zeroes_bias_for_biasless_confidence_head(tmp_path):
    model = _tiny_dsv4_model_with_confidence()
    # nn.Linear initialises the bias to a non-zero value.
    assert torch.count_nonzero(model.confidence_head.proj.bias).item() > 0
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            # Bias-less released head: weight only.
            "mtp.0.confidence_head.proj.weight": model.confidence_head.proj.weight.detach().clone(),
        },
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    assert torch.count_nonzero(model.confidence_head.proj.bias).item() == 0


def test_dsv4_load_draft_state_dict_filters_shards_in_single_combined_index(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    safetensors_torch.save_file(
        {"mtp.0.ffn.gate.weight": torch.zeros(4, 64)},
        str(tmp_path / "draft.safetensors"),
    )
    safetensors_torch.save_file(
        {"layers.0.attn.wq_a.weight": torch.zeros(8, 8)},
        str(tmp_path / "target.safetensors"),
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.0.ffn.gate.weight": "draft.safetensors",
                    "layers.0.attn.wq_a.weight": "target.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    state = backend._load_draft_state_dict(str(tmp_path))

    assert set(state) == {"mtp.0.ffn.gate.weight"}


def test_dsv4_load_draft_state_metadata_reads_only_drafter_keys(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
        _TensorMeta,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    safetensors_torch.save_file(
        {"mtp.0.ffn.gate.weight": torch.zeros(4, 64)},
        str(tmp_path / "draft.safetensors"),
    )
    safetensors_torch.save_file(
        {"layers.0.attn.wq_a.weight": torch.zeros(8, 8)},
        str(tmp_path / "target.safetensors"),
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.0.ffn.gate.weight": "draft.safetensors",
                    "layers.0.attn.wq_a.weight": "target.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    meta = backend._load_draft_state_metadata(str(tmp_path))

    assert set(meta) == {"mtp.0.ffn.gate.weight"}
    entry = meta["mtp.0.ffn.gate.weight"]
    assert isinstance(entry, _TensorMeta)
    assert entry.shape == (4, 64) and entry.size(1) == 64 and entry.ndim == 2
    assert entry.dtype == torch.float32


def test_dsv4_load_draft_state_metadata_tolerates_missing_shard(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    safetensors_torch.save_file(
        {"mtp.0.ffn.gate.weight": torch.zeros(4, 64)},
        str(tmp_path / "present.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.0.ffn.gate.weight": "present.safetensors",
                    "mtp.0.ffn.gate2.weight": "missing.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    meta = backend._load_draft_state_metadata(str(tmp_path))

    assert "mtp.0.ffn.gate.weight" in meta


def test_load_released_draft_dequant_fp8_with_weight_scale_key(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            "mtp.0.ffn.experts.0.w1.weight": torch.ones(
                expert_shape, dtype=torch.float8_e4m3fn
            ),
            # FP8 scale spelled ``weight_scale`` (not ``.scale``).
            "mtp.0.ffn.experts.0.w1.weight_scale": torch.full(
                (expert_shape[0], 1), 2.0, dtype=torch.float32
            ),
        },
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    # 1.0 (fp8) * 2.0 (scale) == 2.0 everywhere.
    torch.testing.assert_close(
        model.layers[0].ffn.experts.w1[0], torch.full(expert_shape, 2.0)
    )


def test_load_released_draft_rejects_fp8_without_scale(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            "mtp.0.ffn.experts.0.w1.weight": torch.zeros(
                expert_shape, dtype=torch.float8_e4m3fn
            ),
        },
    )

    with pytest.raises(ValueError, match="no companion scale"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_target_head_recognizes_deepseek_keys_across_multiple_index(tmp_path):
    from verl_speco.models.target.target_head import TargetHead

    safetensors_torch.save_file(
        {"head.weight": torch.zeros(8, 4)}, str(tmp_path / "a.safetensors")
    )
    safetensors_torch.save_file(
        {"embed.weight": torch.ones(8, 4)}, str(tmp_path / "b.safetensors")
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"head.weight": "a.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": "b.safetensors"}}),
        encoding="utf-8",
    )

    head = TargetHead.from_pretrained(str(tmp_path))

    torch.testing.assert_close(head.fc.weight, torch.zeros(8, 4))


def test_target_head_falls_back_to_embed_weight(tmp_path):
    from verl_speco.models.target.target_head import TargetHead

    safetensors_torch.save_file(
        {"embed.weight": torch.ones(8, 4)}, str(tmp_path / "a.safetensors")
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": "a.safetensors"}}),
        encoding="utf-8",
    )

    head = TargetHead.from_pretrained(str(tmp_path))

    torch.testing.assert_close(head.fc.weight, torch.ones(8, 4))


def test_convert_checkpoint_merges_ep_expert_slices(tmp_path):
    from verl_speco.tools.convert_checkpoint import (
        _load_state_dict,
        _merge_ep_expert_slices,
    )

    # Leader-only export: the stacked expert weight holds just the leader slice.
    leader_slice = torch.zeros(2, 3, 2)
    leader_slice[0] = 0.0
    leader_slice[1] = 1.0
    safetensors_torch.save_file(
        {
            # The router weight pins n_routed_experts = 4 (2 ranks x 2 local).
            "layers.0.ffn.router.weight": torch.zeros(4, 2),
            "layers.0.ffn.experts.w1": leader_slice,
        },
        str(tmp_path / "model.safetensors"),
    )
    ep_dir = tmp_path / "ep_experts"
    ep_dir.mkdir()
    for rank in range(2):
        sl = torch.zeros(2, 3, 2)
        sl[0] = 10.0 * rank
        sl[1] = 10.0 * rank + 1.0
        torch.save({"layers.0.ffn.experts.w1": sl}, ep_dir / f"rank_{rank}.pt")

    sd = _load_state_dict(tmp_path)
    assert sd["layers.0.ffn.experts.w1"].shape == (2, 3, 2)  # leader slice only

    merged = _merge_ep_expert_slices(sd, ep_dir)
    assert merged["layers.0.ffn.experts.w1"].shape == (4, 3, 2)
    # Rank r owns experts [r*local, (r+1)*local): rank0 rows 0-1, rank1 rows 2-3.
    torch.testing.assert_close(merged["layers.0.ffn.experts.w1"][0], torch.zeros(3, 2))
    torch.testing.assert_close(merged["layers.0.ffn.experts.w1"][1], torch.ones(3, 2))
    torch.testing.assert_close(
        merged["layers.0.ffn.experts.w1"][2], torch.full((3, 2), 10.0)
    )
    torch.testing.assert_close(
        merged["layers.0.ffn.experts.w1"][3], torch.full((3, 2), 11.0)
    )

    from verl_speco.tools.convert_checkpoint import convert

    out, _skipped, n_unstacked = convert(merged, 1)
    assert n_unstacked == 1
    for e in range(4):
        assert f"mtp.0.ffn.experts.{e}.w1.weight" in out


def test_convert_checkpoint_merge_rejects_wrong_expert_count(tmp_path):
    from verl_speco.tools.convert_checkpoint import (
        _load_state_dict,
        _merge_ep_expert_slices,
    )

    safetensors_torch.save_file(
        {
            # Router says 4 experts...
            "layers.0.ffn.router.weight": torch.zeros(4, 2),
            "layers.0.ffn.experts.w1": torch.zeros(2, 3, 2),
        },
        str(tmp_path / "model.safetensors"),
    )
    ep_dir = tmp_path / "ep_experts"
    ep_dir.mkdir()
    # ...but only one 2-expert slice is present -> merged rows 2 != 4.
    torch.save({"layers.0.ffn.experts.w1": torch.zeros(2, 3, 2)}, ep_dir / "rank_0.pt")
    sd = _load_state_dict(tmp_path)

    with pytest.raises(SystemExit, match="n_routed_experts"):
        _merge_ep_expert_slices(sd, ep_dir)


def test_convert_checkpoint_merge_validates_against_config_rows(tmp_path, capsys):
    from verl_speco.tools.convert_checkpoint import (
        _load_state_dict,
        _merge_ep_expert_slices,
    )

    # No router weight in the export (e.g. a prefixed export): the config's
    # dsv4_n_routed_experts is the fallback validation source.
    safetensors_torch.save_file(
        {"layers.0.ffn.experts.w1": torch.zeros(2, 3, 2)},
        str(tmp_path / "model.safetensors"),
    )
    ep_dir = tmp_path / "ep_experts"
    ep_dir.mkdir()
    torch.save({"layers.0.ffn.experts.w1": torch.zeros(2, 3, 2)}, ep_dir / "rank_0.pt")
    sd = _load_state_dict(tmp_path)

    merged = _merge_ep_expert_slices(sd, ep_dir, expected_expert_rows=2)
    assert merged["layers.0.ffn.experts.w1"].shape == (2, 3, 2)

    with pytest.raises(SystemExit, match="dsv4_n_routed_experts 4"):
        _merge_ep_expert_slices(sd, ep_dir, expected_expert_rows=4)

    # Neither source available -> loud warning instead of a silent pass.
    _merge_ep_expert_slices(sd, ep_dir)
    assert "could not validate the merged EP expert count" in capsys.readouterr().out


def test_convert_checkpoint_inspect_ignores_malformed_config(
    tmp_path, capsys, monkeypatch
):
    # --inspect is a dry run and must not parse config.json.
    import sys

    from verl_speco.tools import convert_checkpoint

    safetensors_torch.save_file(
        {
            "layers.0.ffn.router.weight": torch.zeros(4, 2),
            "layers.0.ffn.experts.w1": torch.zeros(2, 3, 2),
        },
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["convert_checkpoint", "--in", str(tmp_path), "--inspect"],
    )

    convert_checkpoint.main()

    assert "Sample mtp.* keys" in capsys.readouterr().out


def test_guard_skips_when_optional_dependency_missing(monkeypatch):
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name == "transformers":
            raise ModuleNotFoundError("No module named 'transformers'")
        return real_import(name, package) if package is not None else real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(pytest.skip.Exception):
        _require_dsv4_model_stack()


def test_guard_does_not_hide_modeling_import_error(monkeypatch):
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name in ("transformers", "verl.utils.device"):
            return object()
        if name == "verl_speco.models.dsv4_dspark.modeling_dsv4_dspark":
            raise ImportError("modeling import regression")
        return real_import(name, package) if package is not None else real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match="modeling import regression"):
        _require_dsv4_model_stack()


def test_guard_does_not_hide_backend_import_error(monkeypatch):
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name in ("transformers", "verl.utils.device"):
            return object()
        if name == "verl_speco.models.dsv4_dspark.modeling_dsv4_dspark":
            return object()
        if name == "verl_speco.backends.dsv4_dspark_trainer_backend":
            raise ImportError("backend import regression")
        return real_import(name, package) if package is not None else real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ImportError, match="backend import regression"):
        _require_backend_stack()


def test_guard_skips_when_optional_stack_raises_oserror(monkeypatch):
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name == "verl.utils.device":
            raise OSError("libtorch_npu.so: cannot open shared object file")
        return real_import(name, package) if package is not None else real_import(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(pytest.skip.Exception):
        _require_dsv4_model_stack()


def _make_dsv4_backend_for_build(
    *,
    spec_dir,
    target_dir,
    target_hf_cfg,
    random_init: bool = False,
    skip_loading: bool = False,
    sync_target_embeddings: bool = False,
    resume_trainer_state: bool = True,
):
    _require_backend_stack()
    from omegaconf import OmegaConf

    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    cfg = OmegaConf.create(
        {
            "model": {"path": str(target_dir)},
            "rollout": {
                "drafter": {
                    "model_path": str(spec_dir),
                    "training": {
                        "sync_target_embeddings": sync_target_embeddings,
                        "resume_trainer_state_from_checkpoint": resume_trainer_state,
                        "dsv4_dspark_random_init": random_init,
                        "dsv4_dspark_weight_dtype": "float32",
                        "dsv4_dspark_num_hidden_layers": 2,
                        "dsv4_dspark_block_size": 4,
                        "dsv4_dspark_num_anchors": 2,
                        "dsv4_dspark_backbone_n_routed_experts": 4,
                        "dsv4_dspark_backbone_n_activated_experts": 2,
                        "dsv4_dspark_backbone_moe_inter_dim": 32,
                        "dsv4_dspark_backbone_hc_mult": 2,
                        "dsv4_dspark_num_target_layers": 2,
                        "dsv4_dspark_target_layer_ids": [5, 6],
                        "dsv4_dspark_mask_token_id": 127,
                    },
                }
            },
        }
    )
    backend = DSV4DSparkTrainerBackend(cfg, target_hf_cfg)
    if skip_loading:
        backend._skip_weight_loading = True
    return backend


def test_dsv4_build_model_skip_loading_parity_and_mtp_missing_embed(
    tmp_path, monkeypatch
):
    """Verify rank-0 vs skip_loading parity across released mtp.* and SpeCo checkpoints."""
    _require_backend_stack()
    from types import SimpleNamespace

    from verl_speco.models.dsv4_dspark import DSV4DSparkDraftModel

    template = _tiny_dsv4_model()
    cfg_dict = template.config.to_dict()
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    target_hf_cfg = SimpleNamespace(
        hidden_size=64,
        vocab_size=128,
        num_hidden_layers=8,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=128,
    )

    load_embed_calls: list[str] = []

    def fake_load_embedding(self, path):
        load_embed_calls.append(str(path))
        with torch.no_grad():
            self.embed_tokens.weight.fill_(7.0)

    monkeypatch.setattr(DSV4DSparkDraftModel, "load_embedding", fake_load_embedding)

    def build(
        spec_dir,
        *,
        skip_loading=False,
        random_init=False,
        sync_target_embeddings=False,
        resume_trainer_state=True,
    ):
        backend = _make_dsv4_backend_for_build(
            spec_dir=spec_dir,
            target_dir=target_dir,
            target_hf_cfg=target_hf_cfg,
            skip_loading=skip_loading,
            random_init=random_init,
            sync_target_embeddings=sync_target_embeddings,
            resume_trainer_state=resume_trainer_state,
        )
        backend._get_target_hf_config = lambda: target_hf_cfg
        backend._build_target_lm_head = lambda _p, _c: SimpleNamespace(
            weight=torch.zeros(128, 64)
        )
        model, _ = backend.build_model()
        return backend, model

    # 1) Released mtp.* checkpoint WITHOUT embed.weight: re-seed from target on rank 0
    #    and mirror preserve=False on skip_loading ranks.
    mtp_no_embed = tmp_path / "mtp_no_embed"
    mtp_no_embed.mkdir()
    (mtp_no_embed / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    _write_index(
        mtp_no_embed,
        {"mtp.0.main_proj.weight": template.fc.weight.detach().clone() + 1.0},
    )
    load_embed_calls.clear()
    b0, m0 = build(mtp_no_embed, skip_loading=False)
    assert b0._embedding_loaded_from_checkpoint_preserved is False
    assert load_embed_calls == [str(target_dir)]
    torch.testing.assert_close(
        m0.draft_model.embed_tokens.weight, torch.full((128, 64), 7.0)
    )
    b1, _ = build(mtp_no_embed, skip_loading=True)
    assert b1._embedding_loaded_from_checkpoint_preserved is False

    # 2) Released mtp.* checkpoint WITH embed.weight: preserve on rank 0 & skip_loading ranks;
    #    random_init=True overrides preservation back to False.
    mtp_with_embed = tmp_path / "mtp_with_embed"
    mtp_with_embed.mkdir()
    (mtp_with_embed / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    ckpt_embed = torch.full((128, 64), 3.25)
    _write_index(
        mtp_with_embed,
        {
            "mtp.0.main_proj.weight": template.fc.weight.detach().clone() + 1.0,
            "embed.weight": ckpt_embed,
        },
    )
    load_embed_calls.clear()
    b0_e, m0_e = build(mtp_with_embed, skip_loading=False)
    assert b0_e._embedding_loaded_from_checkpoint_preserved is True
    assert load_embed_calls == []
    torch.testing.assert_close(m0_e.draft_model.embed_tokens.weight, ckpt_embed)
    assert (
        build(mtp_with_embed, skip_loading=True)[
            0
        ]._embedding_loaded_from_checkpoint_preserved
        is True
    )
    assert (
        build(mtp_with_embed, skip_loading=True, random_init=True)[
            0
        ]._embedding_loaded_from_checkpoint_preserved
        is False
    )

    # 3) Sharded SpeCo non-mtp.* synced checkpoint with metadata.json + separate embed/backbone shards:
    speco_ckpt = tmp_path / "speco_non_mtp"
    speco_ckpt.mkdir()
    (speco_ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    (speco_ckpt / "metadata.json").write_text(
        json.dumps(
            {
                "step": 5,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {
                    "has_ever_applied_target_embedding": True,
                    "applied_target_embedding_weight_step": 5,
                },
            }
        ),
        encoding="utf-8",
    )
    state_all = {k: v.detach().clone() for k, v in template.state_dict().items()}
    state_all["embed_tokens.weight"] = torch.full((128, 64), 4.5)
    state_all["fc.weight"] = template.fc.weight.detach().clone() + 2.0
    embed_shard = {
        "draft_model.embed_tokens.weight": state_all.pop("embed_tokens.weight")
    }
    safetensors_torch.save_file(
        embed_shard, str(speco_ckpt / "shard-embed.safetensors")
    )
    safetensors_torch.save_file(
        state_all, str(speco_ckpt / "shard-backbone.safetensors")
    )
    weight_map = {k: "shard-embed.safetensors" for k in embed_shard}
    weight_map.update({k: "shard-backbone.safetensors" for k in state_all})
    (speco_ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    load_embed_calls.clear()
    b0_s, m0_s = build(
        speco_ckpt,
        skip_loading=False,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    assert b0_s._embedding_loaded_from_checkpoint_preserved is True
    assert load_embed_calls == []
    torch.testing.assert_close(
        m0_s.draft_model.embed_tokens.weight, torch.full((128, 64), 4.5)
    )
    torch.testing.assert_close(
        m0_s.draft_model.fc.weight, template.fc.weight.detach() + 2.0
    )
    assert (
        build(
            speco_ckpt,
            skip_loading=True,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        )[0]._embedding_loaded_from_checkpoint_preserved
        is True
    )
    assert (
        build(
            speco_ckpt,
            skip_loading=True,
            random_init=True,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        )[0]._embedding_loaded_from_checkpoint_preserved
        is False
    )
    # Disabling sync or trainer-state resume re-seeds from target on both rank 0 and skip_loading
    for sync_flag, resume_flag in ((False, True), (True, False)):
        load_embed_calls.clear()
        b0_off, m0_off = build(
            speco_ckpt,
            skip_loading=False,
            sync_target_embeddings=sync_flag,
            resume_trainer_state=resume_flag,
        )
        assert b0_off._embedding_loaded_from_checkpoint_preserved is False
        assert load_embed_calls == [str(target_dir)]
        torch.testing.assert_close(
            m0_off.draft_model.embed_tokens.weight, torch.full((128, 64), 7.0)
        )
        assert (
            build(
                speco_ckpt,
                skip_loading=True,
                sync_target_embeddings=sync_flag,
                resume_trainer_state=resume_flag,
            )[0]._embedding_loaded_from_checkpoint_preserved
            is False
        )

    # 4) P1-06: Sharded PyTorch .bin checkpoint (safe_serialization=False) and single
    #    pytorch_model.bin reload without triggering SafetensorError on rank 0 or skip_loading.
    sharded_bin_ckpt = tmp_path / "speco_sharded_bin"
    sharded_bin_ckpt.mkdir()
    (sharded_bin_ckpt / "config.json").write_text(
        json.dumps(cfg_dict), encoding="utf-8"
    )
    (sharded_bin_ckpt / "metadata.json").write_text(
        json.dumps(
            {
                "step": 6,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {
                    "has_ever_applied_target_embedding": True,
                    "applied_target_embedding_weight_step": 6,
                },
            }
        ),
        encoding="utf-8",
    )
    bin_state_all = {k: v.detach().clone() for k, v in template.state_dict().items()}
    bin_state_all["embed_tokens.weight"] = torch.full((128, 64), 5.25)
    bin_state_all["fc.weight"] = template.fc.weight.detach().clone() + 3.0
    bin_embed_shard = {
        "draft_model.embed_tokens.weight": bin_state_all.pop("embed_tokens.weight")
    }
    torch.save(bin_embed_shard, sharded_bin_ckpt / "pytorch_model-00001-of-00002.bin")
    torch.save(bin_state_all, sharded_bin_ckpt / "pytorch_model-00002-of-00002.bin")
    bin_weight_map = {k: "pytorch_model-00001-of-00002.bin" for k in bin_embed_shard}
    bin_weight_map.update(
        {k: "pytorch_model-00002-of-00002.bin" for k in bin_state_all}
    )
    (sharded_bin_ckpt / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": bin_weight_map}), encoding="utf-8"
    )
    load_embed_calls.clear()
    b0_bin, m0_bin = build(
        sharded_bin_ckpt,
        skip_loading=False,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    assert b0_bin._embedding_loaded_from_checkpoint_preserved is True
    assert load_embed_calls == []
    torch.testing.assert_close(
        m0_bin.draft_model.embed_tokens.weight, torch.full((128, 64), 5.25)
    )
    torch.testing.assert_close(
        m0_bin.draft_model.fc.weight, template.fc.weight.detach() + 3.0
    )
    assert (
        build(
            sharded_bin_ckpt,
            skip_loading=True,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        )[0]._embedding_loaded_from_checkpoint_preserved
        is True
    )

    single_bin_ckpt = tmp_path / "speco_single_bin"
    single_bin_ckpt.mkdir()
    (single_bin_ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    (single_bin_ckpt / "metadata.json").write_text(
        json.dumps(
            {
                "step": 7,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {
                    "has_ever_applied_target_embedding": True,
                    "applied_target_embedding_weight_step": 7,
                },
            }
        ),
        encoding="utf-8",
    )
    single_bin_state = {k: v.detach().clone() for k, v in template.state_dict().items()}
    single_bin_state["embed_tokens.weight"] = torch.full((128, 64), 6.5)
    torch.save(single_bin_state, single_bin_ckpt / "pytorch_model.bin")
    b0_single, m0_single = build(
        single_bin_ckpt,
        skip_loading=False,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    assert b0_single._embedding_loaded_from_checkpoint_preserved is True
    torch.testing.assert_close(
        m0_single.draft_model.embed_tokens.weight, torch.full((128, 64), 6.5)
    )
    assert (
        build(
            single_bin_ckpt,
            skip_loading=True,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        )[0]._embedding_loaded_from_checkpoint_preserved
        is True
    )
