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
"""Synchronous DSpine capture, actor supervision and full draft publication."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_dspine_model import _ragged_inputs, _training_wrapper, make_tiny_draft  # noqa: E402

from verl_speco.backends.dspine_trainer_backend import DSpineTrainerBackend  # noqa: E402
from verl_speco.models.dspine.checkpoint import dspine_runtime_state  # noqa: E402


def test_standalone_rejects_online_dspine_before_distributed_init():
    from omegaconf import OmegaConf

    from verl_speco.trainer.draft_training_loop import run_standalone_draft_training

    drafter = {"speculative_algorithm": "DSPINE", "training": {"mode": "online"}}
    cfg = OmegaConf.create({"actor_rollout_ref": {"rollout": {"drafter": drafter}}})
    with pytest.raises(ValueError, match="DSpine standalone training requires"):
        run_standalone_draft_training(cfg)


def _backend(mode="online"):
    config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(training={"mode": mode, "publish_dtype": "bf16"})
        )
    )
    backend = DSpineTrainerBackend(config, None)
    backend.mask_token_id = 23
    backend.target_lm_head = SimpleNamespace(
        fc=torch.nn.Linear(12, 24, bias=False).requires_grad_(False)
    )
    return backend


@pytest.mark.parametrize(("mode", "foreach"), [("online", False), ("offline", None)])
def test_snapshot_and_adamw_policy_before_model_build(mode, foreach):
    from omegaconf import OmegaConf

    backend = _backend(mode)
    assert backend.requires_actor_snapshot is (mode == "online")
    training = OmegaConf.create({"lr": 1e-4})
    OmegaConf.set_readonly(training, True)
    optimizer = backend.setup_optimizer(torch.nn.Linear(2, 2), training)
    assert optimizer.param_groups[0]["foreach"] is foreach


def test_fsdp2_finds_decoder_layers_on_training_wrapper():
    draft = make_tiny_draft()
    wrapper = _training_wrapper(draft, mode="online", dflash_num_anchors=2)
    assert wrapper.config is draft.config
    names = wrapper._no_split_modules
    assert names
    selected = [m for m in wrapper.modules() if type(m).__name__ in names]
    assert selected == list(draft.layers)


def test_live_capture_validates_all_samples():
    backend = _backend()
    config = make_tiny_draft().config
    item = {
        "global_step": 3,
        "hidden_states_layout": "dflash_aux_plus_last",
        "last_hidden_state_norm": "target_final_norm",
        "target_layer_ids": config.target_layer_ids,
        "input_ids": torch.arange(6),
        "hidden_states": torch.randn(5, 36),
    }
    result = backend.preprocess_individual_items([item], "cpu", config)
    assert result["target_last_h_states"][0].shape == (5, 12)
    for changes, error in (
        ({"global_step": None}, "global_step"),
        ({"global_step": -1}, "global_step"),
        ({"input_ids": torch.arange(6).float()}, "integer dtype"),
        ({"input_ids": torch.tensor([0, 1, 2, 3, 4, 24])}, "vocabulary"),
        ({"input_ids": torch.tensor([-1, 1, 2, 3, 4, 5])}, "vocabulary"),
        ({"hidden_states": torch.ones(5, 36, dtype=torch.int64)}, "floating point"),
        ({"target_layer_ids": [3, 1]}, "layer IDs"),
        ({"last_hidden_state_norm": None}, "normalized"),
        ({"hidden_states_layout": "dflash_aux"}, "dflash_aux_plus_last"),
    ):
        with pytest.raises(ValueError, match=error):
            backend.preprocess_individual_items(
                [item, {**item, **changes}], "cpu", config
            )
    backend.mask_token_id = config.vocab_size
    with pytest.raises(ValueError, match="mask token ID"):
        backend.preprocess_individual_items([item], "cpu", config)
    with pytest.raises(ValueError, match="verified target identity"):
        _backend("offline").preprocess_individual_items(
            [{**item, "algorithm": "DSPINE"}], "cpu", config
        )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_online_actor_rows_match_fully_refreshed_embedding(dtype):
    wrapper = _training_wrapper(make_tiny_draft(), mode="online", dflash_num_anchors=2)
    reference = deepcopy(wrapper)
    backend = _backend()
    batch = dict(_ragged_inputs(), optimizer_step=3)
    batch["input_ids"] = batch["input_ids"].to(dtype)
    with pytest.raises(RuntimeError, match="actor embedding"):
        backend.compute_loss(wrapper, batch, 0)
    with torch.no_grad():
        reference.draft_model.embed_tokens.weight.normal_()
    backend.actor_input_embedding = reference.draft_model.embed_tokens.weight.detach()
    actual = backend.compute_loss(wrapper, batch, 0, sample_seed=71)
    offline = _backend("offline")
    offline.target_lm_head = backend.target_lm_head
    expected = offline.compute_loss(reference, batch, 0, sample_seed=71)
    torch.testing.assert_close(
        actual["total_local_ploss"], expected["total_local_ploss"]
    )
    actual["total_local_ploss"].backward()
    expected["total_local_ploss"].backward()
    for p, q in zip(wrapper.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


@pytest.mark.parametrize("rank, sample_count", [(0, 2), (1, 2), (1, 0)])
def test_online_one_decoder_pass_even_without_scored_pairs(rank, sample_count):
    wrapper = _training_wrapper(make_tiny_draft(), mode="online", dflash_num_anchors=2)
    backend = _backend()
    backend.actor_input_embedding = torch.randn(24, 12)
    batch = dict(
        _ragged_inputs(rank), optimizer_step=3, _speco_sample_count=sample_count
    )
    calls = []
    for layer in wrapper.draft_model.layers:
        layer.register_forward_hook(lambda layer, *_: calls.append(layer))

    def reduce_statistics(stats):
        # The other rank contributed a nonempty CE window.
        return stats + stats.new_tensor([3.0, 1.0]), 2

    options = backend.window_loss_options(batch, 1, reduce_statistics)
    result = backend.compute_loss(wrapper, batch, 0, **options)
    loss = result["total_local_ploss"]
    loss.backward()
    assert calls == list(wrapper.draft_model.layers)
    assert result["local_num_tokens"] == sample_count
    assert (loss.item() > 0) == (rank == 0)
    for param in wrapper.parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all()
            if rank == 1:
                assert not torch.count_nonzero(param.grad)


@pytest.fixture
def trainer(monkeypatch):
    pytest.importorskip("verl")
    from standalone_test_utils import make_cpu_trainer
    from verl_speco.trainer import base_trainer

    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    draft = make_tiny_draft()
    draft.dspine_runtime_shapes = {
        k: t.shape for k, t in dspine_runtime_state(draft.state_dict()).items()
    }
    wrapper = _training_wrapper(draft, mode="online", dflash_num_anchors=2)
    trainer = make_cpu_trainer(wrapper, lr=1e-2, distributed=False)
    trainer.backend = _backend()
    trainer.training_device_mesh = None
    trainer.config = trainer.backend.config
    return trainer


def test_sync_then_train_and_publish_complete_state(trainer):
    head = torch.randn(24, 12)
    embedding = torch.randn_like(head)
    assert trainer.get_target_lm_head_row_indices() is None
    for args in (
        {},
        {"input_embedding": embedding[:2]},
        {"input_embedding": embedding, "row_indices": torch.arange(24)},
    ):
        with pytest.raises(ValueError, match="matching full"):
            trainer.sync_target_lm_head_weight(head, global_step=3, **args)

    trainer.sync_target_lm_head_weight(
        head, global_step=3, input_embedding=embedding, defer_device_apply=True
    )
    assert trainer.backend.actor_input_embedding is None
    assert trainer._apply_pending_target_lm_head_weight()
    torch.testing.assert_close(trainer.backend.actor_input_embedding, embedding)
    torch.testing.assert_close(trainer.backend.target_lm_head.fc.weight, head)
    for invalid_head, invalid_embedding in (
        (head[:8], embedding[:8]),
        (head.long(), embedding),
        (head, embedding.long()),
    ):
        with pytest.raises(ValueError, match="matching full"):
            trainer.sync_target_lm_head_weight(
                invalid_head, global_step=4, input_embedding=invalid_embedding
            )
        torch.testing.assert_close(trainer.backend.actor_input_embedding, embedding)

    batch = dict(
        _ragged_inputs(), _speco_sample_count=2, _speco_dspine_capture_steps=(3, 2)
    )
    with pytest.raises(RuntimeError, match="snapshot mismatch"):
        asyncio.run(trainer._training_step_on_batch(batch, 3))

    batch["_speco_dspine_capture_steps"] = (3, 3)
    before = trainer.get_model_state_dict()
    for _ in range(20):
        assert asyncio.run(trainer._training_step_on_batch(batch, 3))
    # One trigger can reuse its snapshot but the next trigger cannot.
    with pytest.raises(RuntimeError, match="snapshot mismatch"):
        asyncio.run(trainer._training_step_on_batch(batch, 4))
    assert trainer.optimizer_steps_total == 20
    after = trainer.get_model_state_dict()
    assert set(after) == set(trainer.model.draft_model.dspine_runtime_shapes)
    assert after["draft_block_causal_version"].dtype == torch.long
    assert after["fc.weight"].dtype == torch.bfloat16
    assert "embed_tokens.weight" not in after
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert any(k.startswith("selected_prefix_bridge.") for k in changed)
    assert any(k.startswith("layers.") for k in changed)

    trainer.config.rollout.drafter.training["publish_param_name_patterns"] = [
        "selected_prefix_bridge.*"
    ]
    with pytest.raises(ValueError, match="complete checkpoint"):
        trainer.get_model_state_dict()


def test_online_loss_is_per_sequence_across_updates(trainer):
    # Restore the real diagnostics collector stubbed out by make_cpu_trainer.
    del trainer._record_dflash_training_metrics
    trainer.training_process_group = trainer.data_parallel_process_group = None
    trainer._applied_target_lm_head_weight_step = 5
    trainer.backend.actor_input_embedding = torch.randn(24, 12)
    trainer.reset_training_metrics()

    total = 0.0
    for rows in (1, 2):
        batch = dict(
            _ragged_inputs(rows=rows),
            _speco_sample_count=rows,
            _speco_dspine_capture_steps=(5,) * rows,
        )
        assert asyncio.run(trainer._training_step_on_batch(batch, 5))
        total += trainer._current_accumulation_ploss_sum

    metrics = trainer.get_training_metrics()
    assert metrics["dspine/loss"] == pytest.approx(total / 3)
    assert sum(
        metrics[f"dspine/{term}_loss"] for term in ("base", "alignment", "refinement")
    ) == pytest.approx(total / 3, rel=2e-5)
    trainer.reset_training_metrics()
    assert "dspine/loss" not in trainer.get_training_metrics()


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_corrupt_target_row_masks_following_label_including_tail(trainer, mode):
    trainer.backend = _backend(mode)
    batch = _ragged_inputs(rows=1)
    batch["label_mask"] = torch.ones(1, 7)
    batch["target_last_hidden_states"][0, [2, 5], 0] = torch.nan
    trainer._sanitize_training_batch(batch)
    assert batch["label_mask"].tolist() == [[1, 1, 1, 0, 1, 1, 0]]
    assert batch["attention_mask"].all()


def test_online_full_draft_and_single_decoder_pass_required():
    draft = make_tiny_draft()
    _training_wrapper(
        draft, mode="online", dspine_bridge_only=False, dflash_num_anchors=2
    )
    with pytest.raises(ValueError, match="dspine_bridge_only"):
        _training_wrapper(draft, mode="online", dspine_bridge_only=True)
    with pytest.raises(ValueError, match="dspine_anchor_chunk"):
        _training_wrapper(
            draft, mode="online", dflash_num_anchors=2, dspine_anchor_chunk=1
        )
    with pytest.raises(ValueError, match="dspine_anchor_chunk"):
        _training_wrapper(
            draft, mode="online", dflash_num_anchors=64, dspine_anchor_chunk=32
        )


def test_online_auto_chunk_keeps_64_anchors_in_one_forward():
    wrapper = _training_wrapper(make_tiny_draft(), mode="online", dflash_num_anchors=64)
    assert wrapper._effective_chunk("npu") == 0
    backend = _backend()
    backend.actor_input_embedding = torch.randn(24, 12)
    # All 64 adjacent token pairs are eligible on the first row.
    ids = torch.randint(0, 23, (4, 65))
    mask = torch.ones_like(ids)
    mask[1:, 10:] = 0
    batch = dict(
        input_ids=ids,
        loss_mask=mask,
        attention_mask=mask,
        hidden_states=torch.randn(4, 65, 24),
        target_last_hidden_states=torch.randn(4, 65, 12),
        optimizer_step=3,
    )
    query_shapes = []
    wrapper.draft_model.register_forward_pre_hook(
        lambda _model, args: query_shapes.append(args[0].shape)
    )
    loss = backend.compute_loss(wrapper, batch, 0)["total_local_ploss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert query_shapes == [(4, 64 * wrapper.block_size)]


def test_old_logprob_collection_preserves_layer_order_and_trailing_label(trainer):
    trainer.model_config = trainer.model.draft_model.config
    trainer.copy_stream = None
    trainer.rank = trainer.pad_token_id = trainer.buffer_version = 0
    trainer.current_rl_step = 3
    trainer.batch_size = 1
    trainer.use_data_buffer = trainer.use_ulysses_sp = False
    trainer.collected_data = []
    trainer.config.rollout.drafter.rollout = {}
    source = {
        "global_step": 3,
        "hidden_states_layout": "dflash_aux_plus_last",
        "last_hidden_state_norm": "target_final_norm",
        "target_layer_ids": trainer.model_config.target_layer_ids,
        "input_ids": torch.arange(6).unsqueeze(0),
    }
    hidden = torch.randn(1, 5, 36, dtype=torch.bfloat16)
    assert trainer.collect_online_data(source, hidden)
    batch = trainer._prepare_training_batch(selected_items=trainer.collected_data)
    assert batch["_speco_dspine_capture_steps"] == (3,)
    assert batch["label_ids"].tolist() == [[0, 1, 2, 3, 4, 5]]
    torch.testing.assert_close(batch["target_last_hidden_states"], hidden[:, :, -12:])
