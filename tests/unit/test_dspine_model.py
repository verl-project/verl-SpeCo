# Copyright 2026 The verl-SpeCo contributors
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
"""Regression tests for DSpine's block boundaries, exact writes and gradients."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel


def make_tiny_draft(*, heads=3, head_dim=4):
    torch.manual_seed(305)
    config = DSpineConfig(
        hidden_size=heads * head_dim,
        num_hidden_layers=2,
        num_target_layers=5,
        num_attention_heads=heads,
        num_key_value_heads=1,
        head_dim=head_dim,
        intermediate_size=20,
        vocab_size=24,
        max_position_embeddings=32,
        block_size=4,
        dflash_config={
            "draft_block_causal": True,
            "selected_prefix_feature_writes": True,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_terminal": False,
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_code_bridge": {"code_size": 6, "rank": 4, "eps": 1e-6},
            "selected_prefix_last_write_refine": {
                "kind": "exact_sender",
                "head_topk": 4,
            },
            "target_layer_ids": [1, 3],
            "mask_token_id": 23,
        },
    )
    model = DSpineDraftModel(config)
    with torch.no_grad():
        # A trained checkpoint has a unit-vector token codebook and nonzero writes.
        b = model.selected_prefix_bridge
        b.codebook.copy_(
            torch.nn.functional.normalize(torch.randn_like(b.codebook), dim=-1)
        )
        b.feature_write_weights.normal_(std=0.2)
    model.freeze_embedding()
    return model


@pytest.fixture
def model():
    return make_tiny_draft()


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64]
)
def test_feature_token_dtype_matches_draft_forward(model, dtype):
    from verl_speco.trainer.feature_store import DraftFeatureSample

    sample = DraftFeatureSample(
        input_ids=torch.tensor([2, 3, 4, 5], dtype=dtype),
        loss_mask=torch.ones(4),
        hidden_states=torch.randn(4, 24),
        last_hidden_states=torch.randn(4, 12),
        algorithm="DSPINE",
    )
    if dtype not in (torch.int32, torch.int64):
        with pytest.raises(ValueError, match="int32 or int64"):
            sample.validate()
        return
    sample.validate()
    train = _training_wrapper(model)
    ids = sample.input_ids[None]
    batch = (
        ids, ids, sample.loss_mask[None], torch.ones_like(ids),
        sample.hidden_states[None], sample.last_hidden_states[None],
        torch.randn(24, 12), 0,
    )
    with torch.no_grad():
        stats = train(*batch, ce_only=True)
    assert torch.isfinite(stats).all()
    loss = train(*batch)["total_local_ploss"]
    assert torch.isfinite(loss)
    loss.backward()


def test_forward_is_causal_and_blocks_are_independent(model):
    ids = torch.tensor([[2, 23, 23, 23, 8, 23, 23, 23]])
    positions = torch.tensor([[1, 2, 3, 4, 4, 5, 6, 7]])
    ctx_pos = torch.arange(5)[None]
    ctx = torch.randn(1, 5, 12)
    original = model(ids, ctx, positions, ctx_pos)
    # Change the final slot in block one and the entire anchor of block two.
    changed_ids = ids.clone()
    changed_ids[0, [3, 4]] = torch.tensor([7, 14])
    changed = model(changed_ids, ctx, positions, ctx_pos)
    torch.testing.assert_close(original[:, :3], changed[:, :3], rtol=0, atol=0)
    # Context tokens at or after the first anchor must be invisible to block one.
    ctx[:, 1:] += 2
    changed = model(ids, ctx, positions, ctx_pos)
    torch.testing.assert_close(original[:, :4], changed[:, :4], rtol=0, atol=0)
    assert not torch.allclose(original[:, 4:], changed[:, 4:])


def test_fallback_mask_excludes_padded_context(model):
    ids = torch.tensor([[2, 23, 23, 23]])
    positions = torch.tensor([[3, 4, 5, 6]])
    ctx_pos = torch.arange(4)[None]
    ctx = torch.randn(1, 4, 12)
    valid = torch.tensor([[False, True, True, True]])
    # Key 0 is padding, key 3 is at the anchor, and draft keys are causal.
    prefix = torch.tensor([False, True, True, False]).expand(4, -1)
    dense = torch.cat((prefix, torch.ones(4, 4, dtype=torch.bool).tril()), dim=1)
    expected = model(
        ids, ctx, positions, ctx_pos, dense_attention_mask=dense[None, None]
    )
    ctx[:, 0] += 100
    actual = model(ids, ctx, positions, ctx_pos, context_valid=valid)
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="context_valid"):
        model(ids, ctx, positions, ctx_pos, context_valid=valid[:, :-1])


def test_exact_sender_reconstructs_teacher_forced_last_write_and_backpropagates(model):
    ids = torch.tensor([[5, 23, 23, 23, 11, 23, 23, 23]])
    labels = torch.tensor([[[5, 3, 0, 8], [11, 7, 8, 4]]])
    predecessors = torch.cat([labels[..., :1], labels[..., :-1]], dim=-1)
    mask = torch.ones((1, 2), dtype=torch.bool)
    positions = torch.tensor([[0, 1, 2, 3, 2, 3, 4, 5]])
    ctx_pos = torch.arange(3)[None]
    ctx = model.extract_context_feature([torch.randn(1, 3, 12) for _ in range(2)])
    output = model(
        ids,
        ctx,
        positions,
        ctx_pos,
        block_token_ids=labels,
        replace_masks={2: mask},
        return_dspine_output=True,
        refine_predecessor_ids=predecessors.flatten(1),
    )
    assert output.layer_features.shape == (2, 1, 8, 6)
    exact = output.refined_hidden.view(1, 2, 4, 12)[..., 1:, :]
    hidden = output.hidden_states.view(1, 2, 4, 12)
    torch.testing.assert_close(exact, hidden[..., 1:, :])
    anchors = model.norm(output.pre_injection[:, ::4])
    torch.testing.assert_close(hidden[:, :, 0], anchors)
    teacher = torch.randn_like(output.hidden_states)
    loss = (output.refined_hidden * teacher).sum() + output.layer_features.sum()
    loss.backward()
    bridge = model.selected_prefix_bridge
    for p in [
        model.fc.weight,
        model.layers[0].self_attn.q_proj.weight,
        bridge.read_weight,
        bridge.early_read_weights,
        bridge.feature_write_weights,
        bridge.gate.weight,
        bridge.gate.bias,
        bridge.prev.weight,
        bridge.predecessor_gate.weight,
    ]:
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert model.embed_tokens.weight.grad is None and bridge.codebook.grad is None


def test_qwen3_serving_config_round_trip(model, tmp_path):
    model.save_pretrained(tmp_path)
    loaded = DSpineConfig.from_pretrained(tmp_path)
    assert loaded.architectures == ["DSpineDraftModel"]
    assert loaded.model_type == "qwen3"
    assert loaded.dflash_config == model.config.dflash_config
    assert loaded.target_hidden_size == 12 and loaded.target_layer_ids == [1, 3]


def test_serving_export_keeps_resume_weights_and_int64_markers(model, tmp_path):
    import json

    from safetensors.torch import load_file

    from verl_speco.models.dspine.checkpoint import (
        dspine_runtime_state,
        export_dspine_checkpoint,
        load_dspine_checkpoint,
    )

    source = tmp_path / "draft_step_4"
    output = tmp_path / "serving"
    state = dspine_runtime_state(model.state_dict())
    model.save_pretrained(source, state_dict=dict(state), max_shard_size="1KB")
    metadata = source / "metadata.json"
    metadata.write_text('{"complete": false}')
    with pytest.raises(ValueError, match="Incomplete training checkpoint"):
        export_dspine_checkpoint(source, output)
    assert not output.exists()
    metadata.write_text('{"complete": true, "step": 4}')
    export_dspine_checkpoint(source, output)
    assert {path.name for path in output.iterdir()} == {
        "config.json",
        "model.safetensors",
    }
    config = json.loads((output / "config.json").read_text())
    assert config["torch_dtype"] == "bfloat16"
    assert config["code_bridge_second_pass"] == {
        "mode": "serial_table",
        "first_exact": 1,
        "head_topk": 4,
    }
    source_config = json.loads((source / "config.json").read_text())
    assert "code_bridge_second_pass" not in source_config
    saved = load_file(output / "model.safetensors")
    assert saved.keys() == state.keys()
    for name, value in state.items():
        reference = value.bfloat16() if value.is_floating_point() else value
        torch.testing.assert_close(saved[name], reference, atol=0, rtol=0)
    resumed = type(model)(model.config)
    load_dspine_checkpoint(resumed, source)
    torch.testing.assert_close(resumed.fc.weight, model.fc.weight, atol=0, rtol=0)
    with pytest.raises(FileExistsError):
        export_dspine_checkpoint(source, output)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        (
            "code_bridge_second_pass",
            {"mode": "serial_table", "first_exact": 1, "head_topk": 4, "extra": True},
            None,
        ),
        (
            "code_bridge_second_pass",
            {"mode": "serial_table", "first_exact": 0, "head_topk": 4},
            "Conflicting DSpine code_bridge_second_pass",
        ),
        ("code_bridge_second_pass", None, "Conflicting DSpine code_bridge_second_pass"),
        ("is_causal", False, "is_causal"),
        ("selected_prefix_feature_layers", [2], None),
    ],
)
def test_export_preserves_declared_runtime_semantics(
    model, tmp_path, field, value, error
):
    import json

    from verl_speco.models.dspine.checkpoint import (
        dspine_runtime_state,
        export_dspine_checkpoint,
    )

    source, output = tmp_path / "input", tmp_path / "output"
    model.save_pretrained(source, state_dict=dspine_runtime_state(model.state_dict()))
    path = source / "config.json"
    cfg = json.loads(path.read_text())
    cfg["architectures"] = ["DFlashDraftModel"]  # Older Tencent release.
    if field == "selected_prefix_feature_layers":
        cfg["dflash_config"][field] = value
    else:
        cfg[field] = value
    path.write_text(json.dumps(cfg))
    if error:
        with pytest.raises(ValueError, match=error):
            export_dspine_checkpoint(source, output)
        assert not output.exists()
    else:
        export_dspine_checkpoint(source, output)
        exported = json.loads((output / "config.json").read_text())
        assert exported["architectures"] == ["DSpineDraftModel"]
        assert exported.get("code_bridge_second_pass") == cfg.get(
            "code_bridge_second_pass"
        )
    assert json.loads(path.read_text()) == cfg


def test_mixed_batch_normalizer_matches_separate_rank_batches(model):
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainingModel

    config = _training_spec(model)
    config["selected_prefix_feature_teacher_layers"] = []
    config["selected_prefix_feature_gt_training"] = False
    trainer = DSpineTrainingModel(model, {"dflash_num_anchors": 8}).eval()
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    mask = torch.tensor([[1, 1, 1], [0, 1, 0]])
    hidden = torch.randn(2, 3, 24)
    last = torch.randn(2, 3, 12)
    head = torch.randn(24, 12)

    def loss(rows, **kwargs):
        with torch.no_grad():
            return trainer(
                ids[rows],
                ids[rows],
                mask[rows],
                torch.ones_like(ids[rows]),
                hidden[rows],
                last[rows],
                head,
                0,
                **kwargs,
            )

    both = loss(slice(None))
    window = torch.stack(
        [both["diagnostics"][key] for key in ("ce_loss_sum", "ce_weighted_token_count")]
    )
    first, empty = (
        loss(row, window_ce_stats=window) for row in (slice(0, 1), slice(1, 2))
    )
    for key in ("total_local_ploss", "local_num_tokens"):
        torch.testing.assert_close(both[key], first[key] + empty[key])
    assert both["local_num_tokens"] == 2 and empty["local_num_tokens"] == 1
    assert (
        loss(slice(1, 2), window_ce_stats=window, padding_rank=True)["local_num_tokens"]
        == 0
    )
    assert loss(slice(1, 2))["local_num_tokens"] == 0  # Globally empty window.


def test_trained_checkpoint_roundtrip_and_sharded_import(model, tmp_path):
    from verl_speco.models.dspine.checkpoint import (
        dspine_runtime_state,
        load_dspine_checkpoint,
    )

    bridge = model.selected_prefix_bridge
    before = bridge.feature_write_weights.detach().clone()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-3
    )
    hidden = torch.randn(1, 3, model.config.hidden_size)
    exact_sender = torch.tensor([[1, 8, 3]])
    # Differentiate through the actual final independent write, then check the
    # updated parameter survives sharding, strict import and runtime export.
    y = model.refine(hidden, exact_sender)
    torch.nn.functional.mse_loss(y, torch.randn_like(y)).backward()
    optimizer.step()
    assert not torch.equal(before, bridge.feature_write_weights)
    source_dir = tmp_path / "trained"
    source = dspine_runtime_state(model.state_dict())
    model.save_pretrained(source_dir, state_dict=dict(source), max_shard_size="1KB")
    assert (source_dir / "model.safetensors.index.json").exists()
    restored = type(model)(model.config)
    embedding = restored.embed_tokens.weight.detach().clone()
    load_dspine_checkpoint(restored, source_dir)
    torch.testing.assert_close(restored.embed_tokens.weight, embedding, rtol=0, atol=0)
    torch.testing.assert_close(
        restored.refine(hidden, exact_sender),
        model.refine(hidden, exact_sender),
        rtol=0,
        atol=0,
    )
    for key, tensor in dspine_runtime_state(restored.state_dict()).items():
        torch.testing.assert_close(tensor, source[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("corruption", "error"),
    [
        ("missing_bridge", "missing="),
        ("bad_shape", "shape mismatch"),
        ("extra_key", "unexpected="),
        ("bad_version", "scalar int64"),
        ("nonzero_terminal", "terminal-disabled"),
        ("wrong_arch", "DSpineDraftModel checkpoint"),
    ],
)
def test_strict_dspine_checkpoint_rejects_corruption_before_copy(
    model, tmp_path, corruption, error
):
    import json

    from safetensors.torch import save_file

    from verl_speco.models.dspine.checkpoint import (
        dspine_runtime_state,
        load_dspine_checkpoint,
    )

    model.config.save_pretrained(tmp_path)
    state = dspine_runtime_state(model.state_dict())
    if corruption == "missing_bridge":
        del state["selected_prefix_bridge.gate.bias"]
    elif corruption == "bad_shape":
        state["fc.weight"] = state["fc.weight"][:1].clone()
    elif corruption == "extra_key":
        state["lm_head.weight"] = torch.ones(2, 3)
    elif corruption == "bad_version":
        state["last_write_refine_version"] = torch.tensor(1.0)
    elif corruption == "nonzero_terminal":
        state["selected_prefix_bridge.out.weight"] = torch.ones_like(
            state["selected_prefix_bridge.out.weight"]
        )
    elif corruption == "wrong_arch":
        config_path = tmp_path / "config.json"
        config = json.loads(config_path.read_text())
        config["architectures"] = ["DFlashDraftModel"]
        config["dflash_config"].pop("selected_prefix_code_bridge")
        config_path.write_text(json.dumps(config))
    before = model.norm.weight.detach().clone()
    state["norm.weight"] = before + 10
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=error):
        load_dspine_checkpoint(model, tmp_path)
    assert torch.equal(model.norm.weight, before)


def test_dflash_config_refuses_dspine_checkpoint(model, tmp_path):
    from verl_speco.models.dflash import DFlashConfig

    model.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="speculative_algorithm=DSPINE"):
        DFlashConfig.from_dflash_pretrained(tmp_path)


def test_original_qwen3_dspine_architecture_loads_and_exports(model, tmp_path):
    import json

    from safetensors.torch import save_file

    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.dflash import DFlashConfig
    from verl_speco.models.dspine.scratch import create_scratch_init
    from verl_speco.models.dspine.checkpoint import (
        dspine_runtime_state,
        load_dspine_checkpoint,
    )

    released = tmp_path / "released"
    model.config.save_pretrained(released)
    config_file = released / "config.json"
    raw = json.loads(config_file.read_bytes())
    raw["architectures"] = ["DFlashDraftModel"]  # Original Tencent b16 release.
    config_file.write_text(json.dumps(raw))
    assert isinstance(AutoDraftModelConfig.from_file(config_file), DSpineConfig)
    with pytest.raises(ValueError, match="speculative_algorithm=DSPINE"):
        DFlashConfig.from_dflash_pretrained(released)
    state = dspine_runtime_state(model.state_dict())
    save_file(state, released / "model.safetensors")
    load_dspine_checkpoint(model, released)

    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 12,
                "vocab_size": 24,
                "num_hidden_layers": 5,
            }
        )
    )
    save_file({"lm_head.weight": torch.randn(24, 12)}, target / "model.safetensors")
    output = tmp_path / "scratch"
    for _ in range(2):
        initialized = create_scratch_init(
            target=target, draft_config=config_file, output=output
        )
        assert initialized == output
    runtime_config = json.loads((output / "config.json").read_bytes())
    assert runtime_config["architectures"] == ["DSpineDraftModel"]
    load_dspine_checkpoint(model, output)

    raw["dflash_config"] = {"mask_token_id": 23, "target_layer_ids": [1, 3]}
    config_file.write_text(json.dumps(raw))
    assert type(AutoDraftModelConfig.from_file(config_file)) is DFlashConfig


def test_interrupted_checkpoint_selection_and_export(model, tmp_path):
    import json
    from verl_speco.models.dspine.checkpoint import (
        check_resume_source,
        dspine_runtime_state,
        export_dspine_checkpoint,
    )

    complete = tmp_path / "draft_step_2"
    partial = tmp_path / "draft_step_10"
    state = dspine_runtime_state(model.state_dict())
    model.save_pretrained(complete, state_dict=dict(state))
    (complete / "metadata.json").write_text('{"step":2,"complete":true}')
    alias = tmp_path / "aliases/draft_step_99"
    alias.parent.mkdir()
    alias.symlink_to(complete, target_is_directory=True)
    with pytest.raises(ValueError, match="Incomplete"):
        export_dspine_checkpoint(alias, tmp_path / "from-alias")
    partial.mkdir()
    check_resume_source(tmp_path, complete)
    model.save_pretrained(partial, state_dict=dict(state), max_shard_size="1KB")
    output = tmp_path / "export"
    for metadata in (
        None,
        {"step": 2, "complete": True},
        {"step": 10},
        {"step": 10, "complete": False},
    ):
        if metadata is not None:
            (partial / "metadata.json").write_text(json.dumps(metadata))
        check_resume_source(tmp_path, complete)
        with pytest.raises(ValueError, match="Incomplete"):
            export_dspine_checkpoint(partial, output)
        assert not output.exists()
    (partial / "metadata.json").write_text('{"step":10,"complete":true}')
    with pytest.raises(ValueError, match="draft_step_10"):
        check_resume_source(tmp_path, complete)
    check_resume_source(tmp_path, partial)
    index = next(partial.glob("*.index.json"))
    original = index.read_bytes()
    index.write_text("[]")
    check_resume_source(tmp_path, complete)
    index.write_bytes(original)
    shard = next(partial.glob("*.safetensors"))
    shard.write_bytes(shard.read_bytes()[:-1])
    check_resume_source(tmp_path, complete)
    shard.unlink()
    check_resume_source(tmp_path, complete)
    with pytest.raises(ValueError, match="shard"):
        export_dspine_checkpoint(partial, output)


@pytest.mark.parametrize("bad_value", [float("nan"), torch.finfo(torch.float32).max])
def test_bf16_export_rejects_nonfinite_result(model, tmp_path, bad_value):
    from verl_speco.models.dspine.checkpoint import (
        dspine_runtime_state,
        export_dspine_checkpoint,
    )

    with torch.no_grad():
        model.fc.weight[0, 0] = bad_value
    model.save_pretrained(tmp_path, state_dict=dspine_runtime_state(model.state_dict()))
    with pytest.raises(ValueError, match="Nonfinite BF16 serving weight: fc.weight"):
        export_dspine_checkpoint(tmp_path, tmp_path / "serving")
    assert not (tmp_path / "serving").exists()


def test_scratch_transfer_space_matches_centered_svd(monkeypatch):
    from verl_speco.models.dspine import scratch

    monkeypatch.setattr(scratch, "_CHUNK", 37)
    head = torch.ones(577, 7) + 1e-5 * torch.randn(
        577, 7, generator=torch.Generator().manual_seed(601)
    ) * torch.arange(1, 8)
    readout, codes, _ = scratch._transfer_space(head, 4)
    rows = torch.nn.functional.normalize(head.double(), dim=-1)
    centered = rows - rows.mean(0)
    _, values, axes = torch.linalg.svd(centered, full_matrices=False)
    axes = axes[:4]
    axes *= axes.gather(1, axes.abs().argmax(dim=1, keepdim=True)).sign()
    torch.testing.assert_close(readout, axes.bfloat16())
    expected = torch.nn.functional.normalize((centered @ axes.T) / values[:4], dim=-1)
    torch.testing.assert_close(codes.float(), expected.float(), atol=0.004, rtol=0.01)


def test_dspine_rejects_ignored_loss_overrides():
    from pathlib import Path
    from omegaconf import OmegaConf
    from verl_speco.backends.dspine_trainer_backend import _validate_loss_config

    defaults = OmegaConf.load(
        Path(__file__).parents[2] / "verl_speco/config/speco_base.yaml"
    )
    _validate_loss_config(defaults.actor_rollout_ref.rollout.drafter.training)
    _validate_loss_config({"vocab_mapping_path": ""})
    for options in (
        {"ce_target_source": "target_argmax"},
        {"vocab_mapping_path": "vocab.json"},
        {"dflash_sampled_ce_negatives": 16},
        {"ttt_length": 2},
        {"dflash_sliding_window": 512},
        {"dflash_per_position_loss_weight": "vat"},
        {"dflash_per_position_loss_weight": "dpace"},
        {"dflash_front_position_weight": 3.0},
        {"dflash_front_position_count": 2},
        {"vat": {"kd_weight": 0.5}},
    ):
        with pytest.raises(ValueError, match=next(iter(options))):
            _validate_loss_config(options)


def _training_spec(draft):
    spec = draft.config.dflash_config
    spec["selected_prefix_feature_teacher_schedule"] = {
        "kind": "block_bernoulli",
        "hold_fraction": 0.2,
        "zero_fraction": 0.8,
        "peak_probability": 0.5,
    }
    spec["selected_prefix_feature_teacher_layers"] = [1, 2]
    spec["selected_prefix_feature_gt_training"] = True
    spec["selected_prefix_last_write_refine"]["weight"] = 1.0
    return spec


def _training_wrapper(draft, **overrides):
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainingModel

    _training_spec(draft)
    return DSpineTrainingModel(
        draft, {"dflash_num_anchors": 3, "dspine_projection_chunk_size": 3, **overrides}
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("use_sliding_window", True),
        ("layer_types", ["full_attention", "sliding_attention"]),
        ("is_causal", False),
    ],
)
def test_dspine_rejects_unsupported_attention_config(model, field, value):
    config = model.config.to_dict()
    config.update(is_causal=True, sliding_window=4096, layer_types=["full_attention"] * 2)
    DSpineConfig.from_dict(config)
    config[field] = value
    with pytest.raises(ValueError, match=field):
        DSpineConfig.from_dict(config)


def _sliding_draft(model, window=6):
    config = model.config.to_dict()
    config.update(
        use_sliding_window=True,
        sliding_window=window,
        is_causal=True,
        layer_types=["sliding_attention"] * config["num_hidden_layers"],
    )
    draft = DSpineDraftModel(DSpineConfig.from_dict(config))
    draft.load_state_dict(model.state_dict())
    draft.freeze_embedding()
    return draft


def test_dspine_sliding_checkpoint(model, tmp_path):
    config = model.config.to_dict()
    config["dflash_config"]["selected_prefix_feature_layers"] = [1, 2, 3, 4, 5]
    config.update(
        block_size=16,
        num_hidden_layers=5,
        is_causal=True,
        layer_types=["sliding_attention"] * 5,
        use_sliding_window=True,
        sliding_window=8192,
    )
    DSpineConfig.from_dict(config).save_pretrained(tmp_path)
    restored = DSpineConfig.from_pretrained(tmp_path)
    assert restored.sliding_window == 8192 and restored.use_sliding_window
    assert restored.layer_types == ["sliding_attention"] * 5


@pytest.mark.parametrize("window", [None, 0, -1, True, 1.5, "8192"])
def test_dspine_invalid_sliding_window(model, window):
    with pytest.raises(ValueError, match="sliding_window"):
        _sliding_draft(model, window)


def test_dspine_sliding_direct_forward(model):
    draft = _sliding_draft(model)
    # Absolute positions are offset, and one context key is padding.
    positions = torch.tensor([[10, 11, 12, 13, 12, 13, 14, 15]])
    keys = torch.arange(2, 13)[None]
    valid = keys != 8
    context = torch.randn(1, 11, 12, requires_grad=True)
    ids = torch.tensor([[2, 23, 23, 23, 8, 23, 23, 23]])
    expected = torch.zeros(1, 1, 8, 19, dtype=torch.bool)
    for row, pos in enumerate(positions[0].tolist()):
        start = row // 4 * 4
        for key in range(pos - 5, positions[0, start].item()):
            expected[0, 0, row, key - 2] = key != 8
        expected[0, 0, row, 11 + start : 12 + row] = True
    actual = draft(ids, context, positions, keys, context_valid=valid)
    reference = draft(ids, context, positions, keys, dense_attention_mask=expected)
    torch.testing.assert_close(actual, reference)
    coeff = torch.randn_like(actual)
    grad = torch.autograd.grad((actual * coeff).sum(), context)[0]
    ref_grad = torch.autograd.grad((reference * coeff).sum(), context)[0]
    torch.testing.assert_close(grad, ref_grad)
    assert not grad[:, :3].count_nonzero() and grad[:, 3].count_nonzero()


@pytest.mark.parametrize("chunk", [0, 1])
def test_dspine_sliding_training(model, chunk):
    draft = _sliding_draft(model)
    wrapper = _training_wrapper(draft, dspine_anchor_chunk=chunk)
    ids = torch.arange(12)[None]
    labels = (ids >= 8).float()
    attention = torch.ones_like(ids)
    hidden = torch.randn(1, 12, 24)
    teacher = torch.randn(1, 12, 12)
    head = torch.randn(24, 12)

    def step(context):
        wrapper.zero_grad(set_to_none=True)
        result = wrapper(
            ids, ids, labels, attention, context, teacher, head, 2, sample_seed=42
        )
        loss = result["total_local_ploss"]
        loss.backward()
        return loss.detach(), {
            name: p.grad.clone()
            for name, p in wrapper.named_parameters() if p.grad is not None
        }

    # First anchor 8, window 6. Key 2 is invisible even to the first slot.
    changed = hidden.clone()
    changed[:, 2] = -hidden[:, 2]
    loss, grads = step(hidden)
    assert loss > 0 and any(g.count_nonzero() for g in grads.values())
    torch.testing.assert_close(step(changed), (loss, grads))
    changed[:, 7] = -hidden[:, 7]
    _, other = step(changed)
    assert any(not torch.allclose(grads[k], other[k]) for k in grads)


def test_dspine_ignores_disabled_window_size(model, tmp_path):
    model.config.use_sliding_window = False
    model.config.sliding_window = 4096
    model.config.save_pretrained(tmp_path)
    config = DSpineConfig.from_pretrained(tmp_path)
    assert config.use_sliding_window is False and config.sliding_window is None


@pytest.mark.parametrize("field", ["target_hidden_size", "target_num_hidden_layers"])
def test_dspine_rejects_conflicting_target_dimensions(model, tmp_path, field):
    setattr(model.config, field, 13)
    model.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match=field):
        DSpineConfig.from_pretrained(tmp_path)


@pytest.mark.parametrize("value", [None, True, 4.0, 3, 128])
def test_dspine_rejects_missing_or_invalid_topk(model, tmp_path, value):
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainingModel

    refine = _training_spec(model)["selected_prefix_last_write_refine"]
    if value is None:
        del refine["head_topk"]
    else:
        refine["head_topk"] = value
    model.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="head_topk"):
        DSpineConfig.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match="head_topk"):
        DSpineTrainingModel(model, {"dspine_schedule_steps": 100})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selected_prefix_feature_teacher_layers", None),
        ("selected_prefix_feature_teacher_layers", [True]),
        ("selected_prefix_feature_gt_training", None),
        ("selected_prefix_feature_gt_training", "false"),
    ],
)
def test_dspine_rejects_missing_or_invalid_teacher_fields(model, field, value):
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainingModel

    spec = _training_spec(model)
    if value is None:
        del spec[field]
    else:
        spec[field] = value
    with pytest.raises(ValueError, match=field):
        DSpineTrainingModel(model, {"dspine_schedule_steps": 100})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hold_fraction", -0.1),
        ("zero_fraction", 0.2),
        ("zero_fraction", float("inf")),
        ("peak_probability", 1.1),
        ("peak_probability", float("nan")),
        ("peak_probability", None),
    ],
)
def test_dspine_validates_schedule_with_teacher_codes_disabled(model, field, value):
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainingModel

    spec = _training_spec(model)
    spec["selected_prefix_feature_gt_training"] = False
    spec["selected_prefix_feature_teacher_schedule"][field] = value
    with pytest.raises(ValueError, match="schedule"):
        DSpineTrainingModel(model, {})


@pytest.mark.parametrize("weight", [None, -1, float("nan"), float("inf"), -float("inf")])
def test_dspine_validates_refinement_weight_at_training_init(model, weight):
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainingModel

    refine = _training_spec(model)["selected_prefix_last_write_refine"]
    if weight is None:
        del refine["weight"]
    else:
        refine["weight"] = weight
    with pytest.raises(ValueError, match="selected_prefix_last_write_refine.weight"):
        DSpineTrainingModel(model, {})
    refine["weight"] = 0.0
    assert DSpineTrainingModel(model, {}).refinement_weight == 0.0


@pytest.mark.parametrize(
    ("field", "shape"),
    [
        ("input_ids", (2, 3, 1)),
        ("attention_mask", (2, 2)),
        ("attention_mask", (1, 3)),
        ("label_ids", (1, 3)),
        ("label_ids", (2, 2)),
        ("label_ids", (2, 5)),
        ("label_mask", (2, 3)),
    ],
)
def test_training_rejects_misaligned_token_rows(model, field, shape):
    wrapper = _training_wrapper(model)
    batch = dict(
        input_ids=torch.ones(2, 3, dtype=torch.long),
        attention_mask=torch.ones(2, 3),
        label_ids=torch.ones(2, 4, dtype=torch.long),
        label_mask=torch.ones(2, 4),
        hidden_states=torch.randn(2, 3, 24),
        target_last_hidden_states=torch.randn(2, 3, 12),
        lm_head_weight=torch.randn(24, 12),
        optimizer_step=0,
    )
    batch[field] = batch[field].new_ones(shape)
    with pytest.raises(ValueError, match=field):
        wrapper(**batch)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA FlexAttention"
            ),
        ),
    ],
)
@pytest.mark.parametrize("ce_only", [True, False], ids=["hidden", "full_loss"])
def test_chunked_gqa_matches_dense_forward_and_backward(device, ce_only):
    import copy

    master = make_tiny_draft(heads=2, head_dim=32)
    ids = torch.arange(12).reshape(2, 6)
    # All eligible pairs are selected. Row 0 has three anchors and row 1
    # has one, so two excluded blocks must attend only to their own slots.
    mask = torch.tensor([[0, 1, 1, 1, 1, 0], [0, 1, 1, 0, 0, 0]])
    hidden = torch.randn(2, 6, 128)
    head = torch.randn(24, 64) / 8
    grad = torch.randn(2, 12, 64)

    def run(target, chunk):
        draft = copy.deepcopy(master)
        wrapper = _training_wrapper(draft, dspine_anchor_chunk=chunk).to(target)
        wrapper.train(not ce_only)
        # CPU and CUDA have different RNG streams. Use every eligible anchor
        # and force teacher writes only at layer 1, leaving layer 2 to refine.
        wrapper.schedule["peak_probability"] = 1.0
        wrapper.teacher_layers = [1]
        wrapper.zero_grad(set_to_none=True)
        outputs = []
        replacements = []

        def capture(module, args, kwargs, output):
            assert (kwargs["block_mask"] is not None) == (target == "cuda")
            if ce_only:
                outputs.append(output)
            else:
                replacements.append(kwargs["replace_masks"][1].cpu())
                output.refined_hidden.retain_grad()
                outputs.append(output.refined_hidden)

        # Capture every slot before the CE reduction drops excluded rows.
        with draft.register_forward_hook(capture, with_kwargs=True):
            result = wrapper(
                ids.to(target),
                ids.to(target),
                mask.to(target),
                mask.to(target),
                hidden.to(target),
                hidden[..., :64].to(target),
                head.to(target),
                0,
                ce_only=ce_only,
            )
        assert len(outputs) == (2 if chunk else 1)
        out = torch.cat(outputs, dim=1)
        if ce_only:
            out.backward(grad.to(target))
            values = out.detach().cpu()
        else:
            assert torch.cat(replacements, dim=1).tolist() == [
                [True, True, True],
                [True, False, False],
            ]
            loss = result["total_local_ploss"]
            terms = torch.stack(
                [
                    result["diagnostics"][f"{term}_contribution"]
                    for term in ("base", "alignment", "refinement")
                ]
            )
            assert (terms > 0).all()
            loss.backward()
            refined_grad = torch.cat([x.grad for x in outputs], dim=1)
            assert refined_grad.abs().sum() > 0
            values = (
                loss.detach().cpu(),
                terms.cpu(),
                out.detach().cpu(),
                refined_grad.cpu(),
            )
        return values, {
            name: p.grad.detach().cpu().clone()
            for name, p in draft.named_parameters()
            if p.requires_grad
        }

    reference, ref_grads = run("cpu", 0)
    actual, grads = run(device, 2)
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grads, ref_grads, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "key",
    [
        "dflash_block_size",
        "dflash_num_anchors",
        "dspine_projection_chunk_size",
        "dspine_schedule_steps",
        "lr_decay_steps",
        "lr_warmup_steps",
    ],
)
@pytest.mark.parametrize("value", [True, 1.5])
def test_dspine_training_requires_integers(model, key, value):
    with pytest.raises(ValueError, match=key):
        _training_wrapper(model, **{key: value})


def test_teacher_schedule_is_independent_of_lr_decay(model):
    for decay in (100, 5000):
        wrapper = _training_wrapper(
            model, max_steps=200, lr_decay_steps=decay, dspine_schedule_steps=None
        )
        assert wrapper.schedule_steps == 200
    explicit = _training_wrapper(model, max_steps=0, dspine_schedule_steps=75)
    assert explicit.schedule_steps == 75
    for invalid in (0, True, 1.5):
        with pytest.raises(ValueError, match="dspine_schedule_steps"):
            _training_wrapper(model, max_steps=invalid)


def test_anchor_chunk_config(model, monkeypatch):
    # The legacy environment variable must not affect training config.
    monkeypatch.setenv("DSPINE_ANCHOR_CHUNK", "8")
    wrapper = _training_wrapper(model, dflash_num_anchors=512)
    assert wrapper._effective_chunk("cpu") == 0
    assert wrapper._effective_chunk("npu") == 32
    assert _training_wrapper(model)._effective_chunk("npu") == 0
    assert _training_wrapper(model, dspine_anchor_chunk=0)._effective_chunk("npu") == 0
    assert _training_wrapper(model, dspine_anchor_chunk=2).anchor_chunk == 2
    for invalid in (-1, 0.5, True):
        with pytest.raises(ValueError, match="dspine_anchor_chunk"):
            _training_wrapper(model, dspine_anchor_chunk=invalid)


def test_dspine_dense_mask_warning_uses_actual_group_size(model, caplog):
    wrapper = _training_wrapper(model, dflash_num_anchors=512, dspine_anchor_chunk=0)
    wrapper.block_size = 16
    wrapper._check_dense_mask(1, 3072, 2)
    assert not caplog.records
    wrapper._check_dense_mask(1, 3072, 512)
    wrapper._check_dense_mask(1, 3072, 512)
    assert caplog.text.count("88.0 MiB") == 1
    assert "dspine_anchor_chunk" in caplog.text
    caplog.clear()
    wrapper = _training_wrapper(model, dflash_num_anchors=512, dspine_anchor_chunk=32)
    wrapper.block_size = 16
    wrapper._check_dense_mask(1, 3072, 512)
    assert not caplog.records


def _ragged_inputs(rank=0, micro=0, *, rows=2, empty_first=True):
    length = 6
    rng = torch.Generator().manual_seed(880 + 10 * rank + micro)
    ids = torch.arange(1, rows * length + 1).view(rows, length)
    attention = torch.ones_like(ids)
    if rows > 1:
        attention[1, -2:] = 0
    mask = attention.clone()
    if empty_first and rank == 1 and micro == 0:
        mask.zero_()  # A real but entirely unscored rank in this microbatch.
    return dict(
        input_ids=ids,
        loss_mask=mask,
        attention_mask=attention,
        hidden_states=torch.randn(rows, length, 24, generator=rng),
        target_last_hidden_states=torch.randn(rows, length, 12, generator=rng),
    )


def test_ragged_teacher_lookup_and_chunked_gradients(model, monkeypatch, caplog):
    import verl_speco.backends.dspine_trainer_backend as backend

    caplog.set_level("INFO", logger=backend.__name__)
    batch = _ragged_inputs()
    ids, hidden = batch["input_ids"], batch["target_last_hidden_states"]
    checked_rows = set()
    objective = backend.dspine_loss

    def check_teacher(*args, **kwargs):
        for teacher, token in zip(args[4], args[5], strict=True):
            row, slot = (ids == token).nonzero()[0]
            assert slot > 0
            torch.testing.assert_close(teacher, hidden[row, slot - 1])
            checked_rows.add(row.item())
        return objective(*args, **kwargs)

    monkeypatch.setattr(backend, "dspine_loss", check_teacher)
    head = torch.randn(24, 12)
    results = []
    for chunk in (0, 1):
        wrapper = _training_wrapper(model, dspine_anchor_chunk=chunk)
        wrapper.zero_grad(set_to_none=True)
        out = wrapper(
            ids,
            ids,
            batch["loss_mask"],
            batch["attention_mask"],
            batch["hidden_states"],
            hidden,
            head,
            2,
            sample_seed=783,
        )
        loss = out["total_local_ploss"]
        loss.backward()
        results.append(
            (
                loss.detach(),
                {
                    k: p.grad.clone()
                    for k, p in wrapper.named_parameters()
                    if p.requires_grad
                },
            )
        )
    assert checked_rows == {0, 1}
    assert caplog.text.count("DSPINE_ANCHOR_CONFIG") == 1
    assert caplog.text.count("DSPINE_ANCHOR_CHUNK_ACTIVE") == 1
    torch.testing.assert_close(results[0], results[1], atol=2e-5, rtol=2e-4)


def test_file_features_bind_algorithm_and_capture_target(model, tmp_path):
    from types import SimpleNamespace
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainerBackend

    backend = DSpineTrainerBackend(
        SimpleNamespace(model=SimpleNamespace(path=str(tmp_path))), None
    )
    backend.target_fingerprint = "stored-hash"
    backend.allow_legacy_features = True
    metadata = dict(
        algorithm="DSPINE",
        target_model_path=str(tmp_path),
        target_config_sha256="stored-hash",
        hidden_states_layout="dflash_aux_plus_last",
        last_hidden_state_norm="target_final_norm",
        target_layer_ids=model.config.target_layer_ids,
        input_ids=torch.ones(3, dtype=torch.long),
        hidden_states=torch.randn(3, model.config.hidden_size * 3),
    )
    for changes, error in [
        ({"algorithm": "DFLASH"}, "algorithm"),
        ({"target_model_path": str(tmp_path / "another")}, "feature target"),
        ({"target_config_sha256": "other"}, "fingerprints"),
        ({"input_ids": torch.ones(3)}, "integer dtype"),
        ({"hidden_states": [torch.ones(3, 12, dtype=torch.int32)]}, "floating point"),
    ]:
        with pytest.raises(ValueError, match=error):
            backend.preprocess_individual_items(
                [{**metadata, **changes}], torch.device("cpu"), model.config
            )


def test_dspine_portable_target_requires_matching_content(tmp_path, caplog):
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from verl_speco.backends.dspine_trainer_backend import DSpineTrainerBackend
    from verl_speco.trainer.target_feature_replay import (
        dspine_target_content_sha256,
        dspine_target_fingerprint,
    )

    source, target = tmp_path / "capture", tmp_path / "train"
    for root in (source, target):
        root.mkdir()
        (root / "config.json").write_text("{}", encoding="utf-8")
        save_file({"w": torch.ones(2)}, root / "model.safetensors")
    config = SimpleNamespace(
        model=SimpleNamespace(path=str(target)),
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={})),
    )
    backend = DSpineTrainerBackend(config, None)
    backend.target_fingerprint = dspine_target_fingerprint(target)
    model = SimpleNamespace(
        hidden_size=4, num_context_layers=2, target_layer_ids=[1, 3]
    )
    item = dict(
        algorithm="DSPINE",
        target_model_path=str(source),
        target_config_sha256=dspine_target_fingerprint(source),
        hidden_states_layout="dflash_aux_plus_last",
        last_hidden_state_norm="target_final_norm",
        target_layer_ids=[1, 3],
        input_ids=torch.ones(3, dtype=torch.long),
        hidden_states=torch.randn(3, 12),
    )

    def check(**changes):
        return backend.preprocess_individual_items(
            [{**item, **changes}], torch.device("cpu"), model
        )

    digest = dspine_target_content_sha256(source)
    backend.target_model_cache_sha256 = dspine_target_content_sha256(target)
    check(target_model_cache_sha256=digest)
    with pytest.raises(ValueError, match="dspine_allow_legacy_features"):
        check(target_model_path=str(target))
    backend.allow_legacy_features = True
    check(target_model_path=str(target))
    check(target_model_path=str(target))
    assert caplog.text.count("original target weights cannot be verified") == 1
    with pytest.raises(ValueError, match="feature target"):
        check()
    with pytest.raises(ValueError, match="lack a target config"):
        check(target_model_path=str(target), target_config_sha256=None)

    # The directory, tensor names/shapes, config and file sizes stay identical.
    save_file({"w": torch.zeros(2)}, target / "model.safetensors")
    backend.target_model_cache_sha256 = dspine_target_content_sha256(target)
    for location in (source, target):
        with pytest.raises(ValueError, match="contents differ"):
            check(target_model_path=str(location), target_model_cache_sha256=digest)


@pytest.mark.parametrize(
    "gamma", [float("nan"), float("inf"), -float("inf"), 0.0, -1.0]
)
def test_dspine_rejects_invalid_decay(model, gamma):
    with pytest.raises(ValueError, match="decay"):
        _training_wrapper(model, dflash_loss_decay_gamma=gamma)


def test_dspine_valid_decay_and_small_chunks_at_high_batch(model, caplog):
    wrapper = _training_wrapper(
        model, dflash_loss_decay_gamma=1.25, dspine_anchor_chunk=4
    )
    assert wrapper.gamma == 1.25
    wrapper.block_size = 16
    wrapper._check_dense_mask(16, 3072, 512)
    assert "batch_size_per_gpu" in caplog.text


def test_dspine_context_uses_detached_tensor_and_preserves_projection_gradients(
    model, monkeypatch
):
    extract = model.extract_context_feature
    batch = _ragged_inputs()
    hidden = batch["hidden_states"].requires_grad_()
    projected = []

    def project(source):
        assert torch.is_tensor(source) and not source.requires_grad
        assert source.data_ptr() == hidden.data_ptr()
        feature = extract(source)
        feature.retain_grad()
        projected.append(feature)
        return feature

    monkeypatch.setattr(model, "extract_context_feature", project)
    result = _training_wrapper(model)(
        batch["input_ids"],
        batch["input_ids"],
        batch["loss_mask"],
        batch["attention_mask"],
        hidden,
        batch["target_last_hidden_states"],
        torch.randn(24, 12),
        2,
        sample_seed=783,
    )
    result["total_local_ploss"].backward()
    assert len(projected) == 1 and hidden.grad is None
    reference = extract(list(hidden.detach().split(12, dim=-1)))
    torch.testing.assert_close(projected[0], reference)
    assert projected[0].grad is not None
    (expected,) = torch.autograd.grad(reference, model.fc.weight, projected[0].grad)
    torch.testing.assert_close(model.fc.weight.grad, expected)


def test_dspine_parallel_strategy_rejects_sharded_multirank_before_training():
    from types import SimpleNamespace

    pytest.importorskip("verl")
    from verl_speco.trainer.draft_training_loop import _validate_dspine_parallelism

    training = {"strategy": "ddp"}
    config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training=training))
    )
    _validate_dspine_parallelism(config, 2)
    for strategy in ("fsdp", "fsdp2"):
        training["strategy"] = strategy
        _validate_dspine_parallelism(config, 1)
        with pytest.raises(ValueError, match="strategy=ddp"):
            _validate_dspine_parallelism(config, 2)
