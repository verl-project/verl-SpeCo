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
_load_released_draft_strict = dsv4_weights.load_released_draft


def load_released_draft(*args, **kwargs):
    # Most mapping/dequantization tests intentionally build minimal packages;
    # mock the model state view so the completeness gate stays enabled in the
    # public API while those focused tests exercise mapping/dequant only.
    model = args[0] if args else kwargs["model"]
    had_instance_state_dict = "state_dict" in model.__dict__
    old_state_dict = model.__dict__.get("state_dict")
    model.state_dict = lambda: {}
    try:
        return _load_released_draft_strict(*args, **kwargs)
    finally:
        if had_instance_state_dict:
            model.state_dict = old_state_dict
        else:
            del model.state_dict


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
    assert map_released_key("embed_tokens.weight") == "embed_tokens.weight"
    assert map_released_key("head.weight") == "lm_head.weight"
    assert map_released_key("mtp.0.main_proj.weight") == "fc.weight"
    assert map_released_key("mtp.0.main_norm.weight") == "hidden_norm.weight"
    assert map_released_key("mtp.2.norm.weight") == "norm.weight"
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
    # Non-draft keys are skipped, including nested embedding decoys.
    assert map_released_key("layers.0.foo.weight") is None
    assert map_released_key("mtp.0.ffn.experts.0.w1.scale") is None
    assert map_released_key("mtp.0.embed.weight") is None
    assert map_released_key("mtp.0.embed_tokens.weight") is None


def test_map_released_key_accepts_single_instance_from_any_stage():
    """Single-instance keys map from any ``mtp.{i}`` stage, mirroring vLLM's
    permissive ``_remap_dspark_name`` (its comment documents the expected
    layout: main at stage 0, head-stack at the last stage); the loader resolves
    multi-stage duplicates deterministically instead of failing the load."""
    assert map_released_key("mtp.0.main_proj.weight") == "fc.weight"
    assert map_released_key("mtp.2.main_proj.weight") == "fc.weight"
    assert map_released_key("mtp.1.main_norm.weight") == "hidden_norm.weight"
    assert map_released_key("mtp.0.norm.weight") == "norm.weight"
    assert map_released_key("mtp.1.norm.weight") == "norm.weight"
    assert map_released_key("mtp.2.norm.weight") == "norm.weight"


def test_load_released_draft_resolves_duplicate_single_instances(tmp_path, caplog):
    """A package carrying several copies of a single-instance param must load
    deterministically (canonical exporting stage first) instead of depending
    on shard iteration order, with the dropped copies logged."""
    import logging as _logging

    model = _tiny_dsv4_model()  # 2 draft layers -> norm canonical stage = 1
    fc_stage0 = model.fc.weight.detach().clone()
    fc_stage1 = model.fc.weight.detach().clone().add_(1.0)
    norm_stage0 = model.norm.weight.detach().clone()
    norm_stage1 = model.norm.weight.detach().clone().add_(1.0)
    tensors = {
        "embed.weight": model.embed_tokens.weight.detach().clone(),
        "mtp.0.main_proj.weight": fc_stage0,
        "mtp.1.main_proj.weight": fc_stage1,
        "mtp.0.norm.weight": norm_stage0,
        "mtp.1.norm.weight": norm_stage1,
        "mtp.0.ffn.gate.weight": model.layers[0].ffn.router.weight.detach().clone(),
    }
    _write_index(tmp_path, tensors)

    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.models.dsv4_dspark.weights"
    ):
        result = load_released_draft(
            model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
        )

    # Canonical stage wins deterministically: main <- stage 0, norm <- last (1).
    torch.testing.assert_close(model.fc.weight, fc_stage0)
    torch.testing.assert_close(model.norm.weight, norm_stage1)
    assert result.loaded["fc.weight"] == "mtp.0.main_proj.weight"
    assert result.loaded["norm.weight"] == "mtp.1.norm.weight"
    dropped = " ".join(record.getMessage() for record in caplog.records)
    assert "mtp.1.main_proj.weight" in dropped
    assert "mtp.0.norm.weight" in dropped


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
        "embed.weight": model.embed_tokens.weight.detach().clone(),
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

    tensors = {
        "embed.weight": model.embed_tokens.weight.detach().clone(),
        "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
    }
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
            "embed.weight": model.embed_tokens.weight.detach().clone(),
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
            "embed.weight": model.embed_tokens.weight.detach().clone(),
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
        mapped = map_released_key(key, 2)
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
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            # Bias-less released head: weight only.
            "mtp.0.confidence_head.proj.weight": model.confidence_head.proj.weight.detach().clone(),
        },
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    assert torch.count_nonzero(model.confidence_head.proj.bias).item() == 0


@pytest.mark.parametrize("final_has_bias", [False, True])
def test_load_released_draft_confidence_head_uses_one_stage(tmp_path, final_has_bias):
    model = _tiny_dsv4_model_with_confidence()
    w0 = torch.full_like(model.confidence_head.proj.weight.detach(), 3.0)
    w1 = torch.full_like(model.confidence_head.proj.weight.detach(), 4.0)
    b0 = torch.full_like(model.confidence_head.proj.bias.detach(), 9.0)
    b1 = torch.full_like(model.confidence_head.proj.bias.detach(), 5.0)
    tensors = {
        "embed.weight": model.embed_tokens.weight.detach().clone(),
        "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
        "mtp.0.confidence_head.proj.weight": w0,
        "mtp.0.confidence_head.proj.bias": b0,
        "mtp.1.confidence_head.proj.weight": w1,
    }
    if final_has_bias:
        tensors["mtp.1.confidence_head.proj.bias"] = b1
    _write_index(tmp_path, tensors)

    result = load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    torch.testing.assert_close(
        model.confidence_head.proj.weight,
        w1.to(model.confidence_head.proj.weight.dtype),
    )
    assert (
        result.loaded["confidence_head.proj.weight"]
        == "mtp.1.confidence_head.proj.weight"
    )
    if final_has_bias:
        torch.testing.assert_close(
            model.confidence_head.proj.bias,
            b1.to(model.confidence_head.proj.bias.dtype),
        )
        assert (
            result.loaded["confidence_head.proj.bias"]
            == "mtp.1.confidence_head.proj.bias"
        )
    else:
        assert torch.count_nonzero(model.confidence_head.proj.bias).item() == 0
        assert "confidence_head.proj.bias" not in result.loaded
    assert result.missing == []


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


def test_dsv4_load_draft_state_dict_ignores_non_drafter_keys_in_shared_shard(
    tmp_path,
):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    safetensors_torch.save_file(
        {
            "mtp.0.ffn.gate.weight": torch.zeros(4, 64),
            "layers.0.attn.wq_a.weight": torch.zeros(8, 8),
        },
        str(tmp_path / "combined.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.0.ffn.gate.weight": "combined.safetensors",
                    "layers.0.attn.wq_a.weight": "combined.safetensors",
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


def test_dsv4_load_draft_state_metadata_rejects_missing_shard(tmp_path):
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

    with pytest.raises(FileNotFoundError, match="missing shard"):
        backend._load_draft_state_metadata(str(tmp_path))


def test_load_released_draft_dequant_fp8_with_weight_scale_key(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    _write_index(
        tmp_path,
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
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


def test_load_released_draft_requires_embedding(tmp_path):
    # The released-load path never calls load_embedding, so a package without
    # a top-level embedding alias must fail loudly instead of silently training
    # (and exporting) a random embedding.
    model = _tiny_dsv4_model()
    _write_index(
        tmp_path,
        {
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            "mtp.0.ffn.gate.weight": model.layers[0].ffn.router.weight.detach().clone(),
        },
    )
    with pytest.raises(ValueError, match="embed_tokens.weight"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_load_released_draft_accepts_top_level_embed_tokens_alias(tmp_path):
    model = _tiny_dsv4_model()
    embed = model.embed_tokens.weight.detach().clone().add_(1.0)
    _write_index(
        tmp_path,
        {
            "embed_tokens.weight": embed,
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
        },
    )

    result = load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    assert result.loaded["embed_tokens.weight"] == "embed_tokens.weight"
    torch.testing.assert_close(
        model.embed_tokens.weight,
        embed.to(model.embed_tokens.weight.dtype),
    )
    assert result.missing == []


def test_load_released_draft_rejects_both_top_level_embedding_aliases(tmp_path):
    model = _tiny_dsv4_model()
    embed = model.embed_tokens.weight.detach().clone()
    _write_index(
        tmp_path,
        {
            "embed.weight": embed,
            "embed_tokens.weight": embed.clone().add_(1.0),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
        },
    )

    with pytest.raises(ValueError, match="both top-level"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


@pytest.mark.parametrize("embed_key", ["embed.weight", "embed_tokens.weight"])
def test_load_released_draft_merges_disjoint_indexes(tmp_path, embed_key):
    model = _tiny_dsv4_model()
    fc = model.fc.weight.detach().clone().add_(1.0)
    embed = model.embed_tokens.weight.detach().clone().add_(2.0)
    safetensors_torch.save_file(
        {"mtp.0.main_proj.weight": fc}, str(tmp_path / "a.safetensors")
    )
    safetensors_torch.save_file({embed_key: embed}, str(tmp_path / "b.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.main_proj.weight": "a.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {embed_key: "b.safetensors"}}),
        encoding="utf-8",
    )

    result = load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    assert result.loaded["fc.weight"] == "mtp.0.main_proj.weight"
    assert result.loaded["embed_tokens.weight"] == embed_key
    torch.testing.assert_close(model.fc.weight, fc.to(model.fc.weight.dtype))
    torch.testing.assert_close(
        model.embed_tokens.weight,
        embed.to(model.embed_tokens.weight.dtype),
    )
    assert result.missing == []


def test_load_released_draft_rejects_conflicting_indexes(tmp_path):
    model = _tiny_dsv4_model()
    safetensors_torch.save_file(
        {"mtp.0.main_proj.weight": model.fc.weight.detach().clone()},
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {"mtp.0.main_proj.weight": model.fc.weight.detach().clone()},
        str(tmp_path / "b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.main_proj.weight": "a.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.main_proj.weight": "./b.safetensors"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="conflicting index"):
        load_released_draft(model, str(tmp_path), n_draft_layers=2)


def test_load_released_draft_ignores_duplicate_key_in_unassigned_shard(tmp_path):
    model = _tiny_dsv4_model()
    assigned_fc = torch.full_like(model.fc.weight.detach(), 2.0)
    decoy_fc = torch.full_like(model.fc.weight.detach(), 9.0)
    safetensors_torch.save_file(
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": assigned_fc,
        },
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {
            "mtp.0.ffn.gate.weight": model.layers[0].ffn.router.weight.detach().clone(),
            "mtp.0.main_proj.weight": decoy_fc,
        },
        str(tmp_path / "b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    "mtp.0.ffn.gate.weight": "b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    result = load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    assert result.loaded["fc.weight"] == "mtp.0.main_proj.weight"
    torch.testing.assert_close(model.fc.weight, assigned_fc.to(model.fc.weight.dtype))


def test_load_draft_state_dict_rejects_conflicting_indexes(tmp_path):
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
        {"mtp.0.ffn.gate.weight": torch.zeros(4, 64)},
        str(tmp_path / "b.safetensors"),
    )
    for shard in ("a.safetensors", "b.safetensors"):
        (tmp_path / f"{shard}.index.json").write_text(
            json.dumps({"weight_map": {"mtp.0.ffn.gate.weight": shard}}),
            encoding="utf-8",
        )

    # Two indexes disagree about where the drafter tensor lives: the metadata
    # scan and the loader could read different shard sets -> fail closed.
    with pytest.raises(ValueError, match="conflicting index"):
        backend._load_draft_state_dict(str(tmp_path))


def test_load_draft_state_dict_accepts_equivalent_index_shard_spellings(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    safetensors_torch.save_file(
        {"mtp.0.ffn.gate.weight": tensor}, str(tmp_path / "a.safetensors")
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.ffn.gate.weight": "a.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.0.ffn.gate.weight": "./a.safetensors"}}),
        encoding="utf-8",
    )

    state = backend._load_draft_state_dict(str(tmp_path))
    torch.testing.assert_close(state["mtp.0.ffn.gate.weight"], tensor)


def test_backend_scan_and_metadata_accept_top_level_embed_tokens_alias(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    embed = torch.ones(8, 4)
    _write_index(
        tmp_path,
        {"mtp.0.ffn.gate.weight": tensor, "embed_tokens.weight": embed},
    )

    scanned = backend._scan_drafter_index_shards(str(tmp_path))
    assert scanned is not None
    assert "embed_tokens.weight" in scanned[0]

    metadata = backend._load_draft_state_metadata(str(tmp_path))
    assert set(metadata) == {"mtp.0.ffn.gate.weight", "embed_tokens.weight"}
    assert metadata["embed_tokens.weight"].shape == (8, 4)

    state = backend._load_draft_state_dict(str(tmp_path))
    assert set(state) == {"mtp.0.ffn.gate.weight", "embed_tokens.weight"}
    torch.testing.assert_close(state["embed_tokens.weight"], embed)


def test_backend_scan_rejects_both_top_level_embedding_aliases(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    _write_index(
        tmp_path,
        {
            "mtp.0.ffn.gate.weight": torch.zeros(4, 64),
            "embed.weight": torch.zeros(8, 4),
            "embed_tokens.weight": torch.ones(8, 4),
        },
    )

    with pytest.raises(ValueError, match="both top-level"):
        backend._scan_drafter_index_shards(str(tmp_path))


def test_backend_index_filters_shadowed_duplicate_keys(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    assigned = torch.full((2, 4), 2.0)
    decoy = torch.full((9, 7), 9.0)
    safetensors_torch.save_file(
        {"embed.weight": torch.zeros(8, 4), "mtp.0.main_proj.weight": assigned},
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {"mtp.0.ffn.gate.weight": torch.zeros(4, 6), "mtp.0.main_proj.weight": decoy},
        str(tmp_path / "b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    "mtp.0.ffn.gate.weight": "b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    metadata = backend._load_draft_state_metadata(str(tmp_path))
    assert metadata["mtp.0.main_proj.weight"].shape == (2, 4)

    state = backend._load_draft_state_dict(str(tmp_path))
    assert state["mtp.0.main_proj.weight"].shape == (2, 4)
    torch.testing.assert_close(state["mtp.0.main_proj.weight"], assigned)


def test_load_released_draft_reads_fp8_scale_from_index_assigned_shard(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    weight_key = "mtp.0.ffn.experts.0.w1.weight"
    scale_key = "mtp.0.ffn.experts.0.w1.scale"
    stale_scale = torch.full((expert_shape[0], 1), 9.0, dtype=torch.float32)
    authoritative_scale = torch.full((expert_shape[0], 1), 2.0, dtype=torch.float32)
    safetensors_torch.save_file(
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            weight_key: torch.ones(expert_shape, dtype=torch.float8_e4m3fn),
            # Stale copy in the weight shard; the index assigns this key to b.
            scale_key: stale_scale,
        },
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {scale_key: authoritative_scale}, str(tmp_path / "b.safetensors")
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    weight_key: "a.safetensors",
                    scale_key: "b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    # The index-authoritative scale (2.0) must win over a stale local copy (9.0).
    torch.testing.assert_close(
        model.layers[0].ffn.experts.w1[0], torch.full(expert_shape, 2.0)
    )


def test_load_released_draft_reads_w8a8_scale_offset_from_assigned_shards(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    weight_key = "mtp.0.ffn.experts.0.w1.weight"
    scale_key = weight_key + "_scale"
    offset_key = weight_key + "_offset"
    safetensors_torch.save_file(
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            weight_key: torch.full(expert_shape, 2, dtype=torch.int8),
            # Stale indexed scale/offset copies; authoritative tensors live in b/c.
            scale_key: torch.full(expert_shape, 99.0, dtype=torch.float32),
            offset_key: torch.full(expert_shape, 7.0, dtype=torch.float32),
            # Unindexed stale FP4-style scale must not hijack format detection.
            weight_key.replace(".weight", ".scale"): torch.full(
                (expert_shape[0], 1), 11.0, dtype=torch.float32
            ),
        },
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {scale_key: torch.full(expert_shape, 0.5, dtype=torch.float32)},
        str(tmp_path / "b.safetensors"),
    )
    safetensors_torch.save_file(
        {offset_key: torch.full(expert_shape, 1.0, dtype=torch.float32)},
        str(tmp_path / "c.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    weight_key: "a.safetensors",
                    scale_key: "b.safetensors",
                    offset_key: "c.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    # 2 (int8) * 0.5 (authoritative scale) + 1.0 (authoritative offset) == 2.0.
    torch.testing.assert_close(
        model.layers[0].ffn.experts.w1[0], torch.full(expert_shape, 2.0)
    )


def test_dsv4_load_draft_state_dict_falls_back_for_non_mtp_embed_alias(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    embed = torch.ones(8, 4)
    fc = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    hidden_norm = torch.arange(6, dtype=torch.float32)
    safetensors_torch.save_file(
        {"embed_tokens.weight": embed}, str(tmp_path / "embed.safetensors")
    )
    safetensors_torch.save_file(
        {"fc.weight": fc, "hidden_norm.weight": hidden_norm},
        str(tmp_path / "draft.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed_tokens.weight": "embed.safetensors",
                    "fc.weight": "draft.safetensors",
                    "hidden_norm.weight": "draft.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    state = backend._load_draft_state_dict(str(tmp_path))

    assert set(state) == {"embed_tokens.weight", "fc.weight", "hidden_norm.weight"}
    torch.testing.assert_close(state["embed_tokens.weight"], embed)
    torch.testing.assert_close(state["fc.weight"], fc)


def test_dsv4_load_draft_state_dict_merges_non_mtp_indexes(tmp_path):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    embed = torch.ones(8, 4)
    fc = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    hidden_norm = torch.arange(6, dtype=torch.float32)
    safetensors_torch.save_file(
        {"embed_tokens.weight": embed}, str(tmp_path / "embed.safetensors")
    )
    safetensors_torch.save_file(
        {"fc.weight": fc, "hidden_norm.weight": hidden_norm},
        str(tmp_path / "draft.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed_tokens.weight": "embed.safetensors"}}),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "fc.weight": "draft.safetensors",
                    "hidden_norm.weight": "draft.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    state = backend._load_draft_state_dict(str(tmp_path))

    assert set(state) == {"embed_tokens.weight", "fc.weight", "hidden_norm.weight"}
    torch.testing.assert_close(state["embed_tokens.weight"], embed)
    torch.testing.assert_close(state["fc.weight"], fc)


def test_dsv4_load_draft_state_dict_non_mtp_index_filters_unassigned_shard(
    tmp_path,
):
    _require_backend_stack()
    from verl_speco.backends.dsv4_dspark_trainer_backend import (
        DSV4DSparkTrainerBackend,
    )

    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    embed = torch.ones(8, 4)
    fc = torch.full((4, 6), 2.0)
    stale_fc = torch.full((4, 6), 9.0)
    hidden_norm = torch.arange(6, dtype=torch.float32)
    safetensors_torch.save_file(
        {"embed_tokens.weight": embed, "fc.weight": fc},
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {"hidden_norm.weight": hidden_norm, "fc.weight": stale_fc},
        str(tmp_path / "b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed_tokens.weight": "a.safetensors",
                    "fc.weight": "a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"hidden_norm.weight": "b.safetensors"}}),
        encoding="utf-8",
    )

    state = backend._load_draft_state_dict(str(tmp_path))

    assert set(state) == {"embed_tokens.weight", "fc.weight", "hidden_norm.weight"}
    torch.testing.assert_close(state["fc.weight"], fc)


def test_load_released_draft_ignores_unindexed_fp8_scale_candidate(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    weight_key = "mtp.0.ffn.experts.0.w1.weight"
    unindexed_scale_key = weight_key.replace(".weight", ".scale")
    indexed_scale_key = weight_key + "_scale"
    safetensors_torch.save_file(
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            weight_key: torch.ones(expert_shape, dtype=torch.float8_e4m3fn),
            # Not present in the index: must not shadow the indexed scale key.
            unindexed_scale_key: torch.full(
                (expert_shape[0], 1), 9.0, dtype=torch.float32
            ),
        },
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {indexed_scale_key: torch.full((expert_shape[0], 1), 4.0, dtype=torch.float32)},
        str(tmp_path / "b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    weight_key: "a.safetensors",
                    indexed_scale_key: "b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    torch.testing.assert_close(
        model.layers[0].ffn.experts.w1[0], torch.full(expert_shape, 4.0)
    )


def test_load_released_draft_rejects_missing_indexed_scale_shard(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    weight_key = "mtp.0.ffn.experts.0.w1.weight"
    scale_key = weight_key + "_scale"
    safetensors_torch.save_file(
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            weight_key: torch.zeros(expert_shape, dtype=torch.int8),
        },
        str(tmp_path / "a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    weight_key: "a.safetensors",
                    scale_key: "missing.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="missing shard") as exc_info:
        load_released_draft(
            model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
        )
    message = str(exc_info.value)
    assert scale_key in message
    assert "missing.safetensors" in message


def test_load_released_draft_rejects_missing_indexed_offset_key(tmp_path):
    model = _tiny_dsv4_model()
    expert_shape = tuple(model.layers[0].ffn.experts.w1.shape[1:])
    weight_key = "mtp.0.ffn.experts.0.w1.weight"
    scale_key = weight_key + "_scale"
    offset_key = weight_key + "_offset"
    safetensors_torch.save_file(
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            weight_key: torch.zeros(expert_shape, dtype=torch.int8),
            scale_key: torch.full(expert_shape, 0.5, dtype=torch.float32),
        },
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {"unrelated": torch.zeros(1)}, str(tmp_path / "b.safetensors")
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    weight_key: "a.safetensors",
                    scale_key: "a.safetensors",
                    offset_key: "b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="lacks that tensor") as exc_info:
        load_released_draft(
            model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
        )
    message = str(exc_info.value)
    assert offset_key in message
    assert "b.safetensors" in message


def test_load_released_draft_rejects_missing_indexed_weight_shard(tmp_path):
    model = _tiny_dsv4_model()
    safetensors_torch.save_file(
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
        },
        str(tmp_path / "a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    "mtp.0.ffn.gate.weight": "missing.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="missing shard") as exc_info:
        load_released_draft(
            model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
        )
    assert "missing.safetensors" in str(exc_info.value)


def test_load_released_draft_top_level_fp8_scale_uses_index_authority(tmp_path):
    model = _tiny_dsv4_model()
    embed_shape = tuple(model.embed_tokens.weight.shape)
    scale_shape = (embed_shape[0], 1)
    safetensors_torch.save_file(
        {
            "embed.weight": torch.ones(embed_shape, dtype=torch.float8_e4m3fn),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
            # Unindexed stale spelling must not shadow the indexed scale.
            "embed.scale": torch.full(scale_shape, 9.0, dtype=torch.float32),
        },
        str(tmp_path / "a.safetensors"),
    )
    safetensors_torch.save_file(
        {"embed.weight_scale": torch.full(scale_shape, 4.0, dtype=torch.float32)},
        str(tmp_path / "b.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                    "embed.weight_scale": "b.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    load_released_draft(
        model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )

    torch.testing.assert_close(model.embed_tokens.weight, torch.full(embed_shape, 4.0))


def test_load_released_draft_rejects_incomplete_model_coverage(tmp_path):
    model = _tiny_dsv4_model()
    _write_index(
        tmp_path,
        {
            "embed.weight": model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": model.fc.weight.detach().clone(),
        },
    )

    with pytest.raises(ValueError, match="checkpoint is incomplete"):
        _load_released_draft_strict(
            model, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
        )


def test_load_released_draft_rejects_missing_confidence_head_by_default(tmp_path):
    from verl_speco.tools.convert_checkpoint import convert

    model = _tiny_dsv4_model_with_confidence()
    released, _skipped, _n_unstacked = convert(model.state_dict(), 2)
    released = {
        key: tensor for key, tensor in released.items() if "confidence_head" not in key
    }
    _write_index(tmp_path, released)
    initial_bias = model.confidence_head.proj.bias.detach().clone()

    with pytest.raises(ValueError, match="declares a confidence head"):
        _load_released_draft_strict(
            model,
            str(tmp_path),
            n_draft_layers=2,
            target_dtype=torch.float32,
        )

    result = _load_released_draft_strict(
        model,
        str(tmp_path),
        n_draft_layers=2,
        target_dtype=torch.float32,
        allow_missing_confidence_head=True,
    )
    assert result.loaded["fc.weight"] == "mtp.0.main_proj.weight"
    torch.testing.assert_close(model.confidence_head.proj.bias, initial_bias)
    assert torch.count_nonzero(model.confidence_head.proj.bias).item() > 0


def test_scan_released_index_shards_rejects_corrupted_index(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        "{not valid json", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="unreadable index"):
        dsv4_weights.scan_released_index_shards(str(tmp_path))


def test_load_released_draft_strict_completeness_with_ep_rank(tmp_path, monkeypatch):
    _require_dsv4_model_stack()
    from verl_speco.models.dsv4_dspark.backbone import moe_ep
    from verl_speco.tools.convert_checkpoint import convert

    monkeypatch.setattr(moe_ep, "_EP", None)
    full_model = _tiny_dsv4_model()
    released, _skipped, _n_unstacked = convert(full_model.state_dict(), 2)
    _write_index(tmp_path, released)
    moe_ep.configure(group=None, rank=1, size=2, experts_per_rank=2)
    model = _tiny_dsv4_model()
    assert model.layers[0].ffn.experts.w1.shape[0] == 2

    _load_released_draft_strict(
        model,
        str(tmp_path),
        n_draft_layers=2,
        target_dtype=torch.float32,
        ep_rank=1,
        experts_per_rank=2,
    )

    torch.testing.assert_close(
        model.layers[0].ffn.experts.w1[0],
        full_model.layers[0].ffn.experts.w1.detach()[2].to(torch.float32),
    )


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
    from verl_speco.tools.convert_checkpoint import convert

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

    full_released, _skipped, _n_unstacked = convert(template.state_dict(), 2)

    # 1) Released mtp.* checkpoint WITHOUT a top-level embedding alias:
    #    rank 0 fails closed (essential key guard), and skip_loading mirrors preserve=False.
    mtp_no_embed = tmp_path / "mtp_no_embed"
    mtp_no_embed.mkdir()
    (mtp_no_embed / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    released_no_embed = {
        k: v.detach().clone()
        for k, v in full_released.items()
        if k not in ("embed.weight", "embed_tokens.weight")
    }
    _write_index(mtp_no_embed, released_no_embed)
    load_embed_calls.clear()
    with pytest.raises(ValueError, match="embed_tokens.weight"):
        build(mtp_no_embed, skip_loading=False)
    b1, _ = build(mtp_no_embed, skip_loading=True)
    assert b1._embedding_loaded_from_checkpoint_preserved is False

    # 2) Released mtp.* checkpoint WITH top-level embed.weight or embed_tokens.weight alias:
    #    preserve on rank 0 & skip_loading ranks; random_init=True overrides back to False.
    for alias_idx, embed_key in enumerate(("embed.weight", "embed_tokens.weight")):
        mtp_with_embed = tmp_path / f"mtp_with_{alias_idx}"
        mtp_with_embed.mkdir()
        (mtp_with_embed / "config.json").write_text(
            json.dumps(cfg_dict), encoding="utf-8"
        )
        ckpt_embed = torch.full((128, 64), 3.25 + alias_idx)
        released_with_embed = {
            k: v.detach().clone()
            for k, v in full_released.items()
            if k not in ("embed.weight", "embed_tokens.weight")
        }
        released_with_embed[embed_key] = ckpt_embed
        _write_index(mtp_with_embed, released_with_embed)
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
    b1_single, m1_single = build(
        single_bin_ckpt,
        skip_loading=True,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    assert b1_single._embedding_loaded_from_checkpoint_preserved is True
    assert {k: tuple(v.shape) for k, v in m0_single.named_parameters()} == {
        k: tuple(v.shape) for k, v in m1_single.named_parameters()
    }

    # 5) Omitted confidence-head config on non-mtp .bin checkpoint: rank 0 and
    #    skip_loading ranks must infer identical topology (parameter names & shapes).
    from verl_speco.models.dsv4_dspark import DSV4DSparkConfig

    conf_cfg = DSV4DSparkConfig(**{**cfg_dict, "enable_confidence_head": True})
    conf_template = DSV4DSparkDraftModel(conf_cfg)
    conf_cfg_omitted = dict(cfg_dict)
    conf_cfg_omitted.pop("enable_confidence_head", None)
    conf_cfg_omitted.pop("dspark_enable_confidence_head", None)
    conf_bin_ckpt = tmp_path / "speco_bin_omitted_conf"
    conf_bin_ckpt.mkdir()
    (conf_bin_ckpt / "config.json").write_text(
        json.dumps(conf_cfg_omitted), encoding="utf-8"
    )
    conf_state = {k: v.detach().clone() for k, v in conf_template.state_dict().items()}
    torch.save(conf_state, conf_bin_ckpt / "pytorch_model.bin")
    b0_conf, m0_conf = build(conf_bin_ckpt, skip_loading=False)
    b1_conf, m1_conf = build(conf_bin_ckpt, skip_loading=True)
    assert m0_conf.draft_model.confidence_head is not None
    assert m1_conf.draft_model.confidence_head is not None
    assert {k: tuple(v.shape) for k, v in m0_conf.named_parameters()} == {
        k: tuple(v.shape) for k, v in m1_conf.named_parameters()
    }
    assert (
        b0_conf._embedding_loaded_from_checkpoint_preserved
        is b1_conf._embedding_loaded_from_checkpoint_preserved
    )
