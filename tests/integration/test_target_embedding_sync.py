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
"""Unit, publish, FSDP1, and 2-rank Gloo DTensor tests for target embedding sync."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from verl_speco.integration import rollout_publish
from verl_speco.specopd_config import validate_specopd_config
from verl_speco.trainer import target_embedding_sync as sync_mod


class _DummyActor(torch.nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8, *, tied: bool = False):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight


class _DummyDrafterWrapper(torch.nn.Module):
    def __init__(
        self,
        vocab: int = 16,
        hidden: int = 8,
        dtype: torch.dtype = torch.bfloat16,
        *,
        include_trainable_proj: bool = True,
    ):
        super().__init__()
        self.draft_model = torch.nn.Module()
        self.draft_model.embed_tokens = torch.nn.Embedding(vocab, hidden).to(dtype)
        self.draft_model.embed_tokens.weight.requires_grad_(False)
        if include_trainable_proj:
            self.draft_model.proj = torch.nn.Linear(
                hidden, hidden, bias=False
            ).to(dtype)


def _make_worker(
    module,
    *,
    rank: int = 0,
    strategy: str = "fsdp2",
    lora_rank: int = 0,
    lora_adapter_path: str | None = None,
    engine_fn=None,
):
    engine = SimpleNamespace(module=module)
    if engine_fn is not None:
        engine.get_per_tensor_param = engine_fn
    return SimpleNamespace(
        _is_actor=True,
        rank=rank,
        config={
            "actor": {"strategy": strategy},
            "model": {
                "lora_rank": lora_rank,
                "lora_adapter_path": lora_adapter_path,
            },
        },
        actor=SimpleNamespace(engine=engine),
    )


def _bind_driver_sync_methods(driver):
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    for name in (
        "_speco_target_embedding_sync_config",
        "_speco_target_embedding_sync_enabled",
        "_speco_collect_target_embedding_row_indices",
        "_speco_protected_target_embedding_versions",
        "_speco_dispatch_target_embedding_payload",
        "_speco_reap_deferred_embedding_syncs",
        "_speco_start_target_embedding_weight_sync",
        "_speco_poll_target_embedding_prefetch",
        "_speco_finish_target_embedding_weight_sync",
        "_speco_wait_target_embedding_prefetch",
        "_speco_sync_target_embeddings_weight",
    ):
        setattr(driver, name, getattr(SpecoRayPPOTrainer, name).__get__(driver))
    return driver


def test_config_parsing_planning_and_lora_fail_fast():
    default_cfg = sync_mod.parse_target_embedding_sync_config({})
    assert default_cfg.enabled is False
    assert default_cfg.interval == 1
    assert default_cfg.row_restricted is False
    assert default_cfg.should_sync(1) is False

    cfg = sync_mod.parse_target_embedding_sync_config(
        {
            "sync_target_embeddings": True,
            "sync_target_embeddings_interval": 2,
            "sync_target_embeddings_row_restricted": True,
        }
    )
    assert cfg.row_restricted is True
    assert cfg.should_sync(0) is False
    assert cfg.should_sync(1) is False
    assert cfg.should_sync(2) is True
    assert cfg.should_sync(3) is False
    assert cfg.should_sync(4) is True
    assert cfg.should_sync(None) is True

    with pytest.raises(ValueError, match="sync_target_embeddings must be bool"):
        sync_mod.parse_target_embedding_sync_config({"sync_target_embeddings": "yes"})
    with pytest.raises(
        ValueError, match="sync_target_embeddings_row_restricted must be bool"
    ):
        sync_mod.parse_target_embedding_sync_config(
            {"sync_target_embeddings_row_restricted": 1}
        )
    for bad_interval in (0, -2, True, "2"):
        with pytest.raises(ValueError, match="sync_target_embeddings_interval"):
            sync_mod.parse_target_embedding_sync_config(
                {
                    "sync_target_embeddings": True,
                    "sync_target_embeddings_interval": bad_interval,
                }
            )

    # Pure planning helper covers disabled, not_launched, first_sync, interval, and dedup gating.
    assert sync_mod.plan_embedding_sync(default_cfg, global_step=1).metrics == {}
    first = sync_mod.plan_embedding_sync(cfg, global_step=1, last_synced_step=None)
    assert first.should_run is True
    assert first.reason == "first_sync"
    not_launched = sync_mod.plan_embedding_sync(cfg, global_step=2, launch=False)
    assert not_launched.should_run is False
    assert not_launched.metrics["drafter/embed_skipped"] == 1
    assert not_launched.metrics["timing_s/drafter_sync_target_embeddings"] == 0.0

    interval_skip = sync_mod.plan_embedding_sync(
        cfg, global_step=3, last_synced_step=2
    )
    assert interval_skip.should_run is False
    assert interval_skip.reason == "interval_gated"

    dup = sync_mod.plan_embedding_sync(cfg, global_step=2, last_synced_step=2)
    assert dup.should_run is False
    assert dup.reason == "duplicate_step"
    assert dup.metrics["drafter/embed_sync_skipped_duplicate"] == 1
    assert dup.metrics["timing_s/drafter_sync_target_embeddings"] == 0.0

    # LoRA compatibility fail-fast (only when enabled).
    lora_rank_cfg = {
        "actor_rollout_ref": {
            "model": {"lora_rank": 16},
            "rollout": {"drafter": {"training": {"sync_target_embeddings": True}}},
        }
    }
    with pytest.raises(ValueError, match="incompatible with LoRA actors"):
        sync_mod.validate_target_embedding_sync_actor_compatibility(lora_rank_cfg)

    lora_path_cfg = {
        "actor_rollout_ref": {
            "model": {"lora_rank": 0, "lora_adapter_path": "/adapters/lora"},
            "rollout": {"drafter": {"training": {"sync_target_embeddings": True}}},
        }
    }
    with pytest.raises(ValueError, match="incompatible with LoRA actors"):
        sync_mod.validate_target_embedding_sync_actor_compatibility(lora_path_cfg)

    disabled_lora_cfg = {
        "actor_rollout_ref": {
            "model": {"lora_rank": 16},
            "rollout": {"drafter": {"training": {"sync_target_embeddings": False}}},
        }
    }
    sync_mod.validate_target_embedding_sync_actor_compatibility(disabled_lora_cfg)


@pytest.mark.parametrize("driver", [True, False])
def test_embedding_sync_rejects_dspark_history_replay(driver):
    training = {
        "sync_target_embeddings": True,
        "use_data_buffer": True,
        "collect_hidden_states_from_old_logprob": True,
        "sample_last_n_steps": 2,
    }
    drafter = {"speculative_algorithm": "DSPARK", "training": training}
    worker = {"rollout": {"drafter": drafter}}
    config = {"actor_rollout_ref": worker} if driver else worker

    with pytest.raises(ValueError, match="DSpark history replay"):
        sync_mod.validate_target_embedding_sync_actor_compatibility(config)

    training["sync_target_embeddings"] = False
    sync_mod.validate_target_embedding_sync_actor_compatibility(config)
    training.update(sync_target_embeddings=True, sample_last_n_steps=0)
    sync_mod.validate_target_embedding_sync_actor_compatibility(config)


def test_specopd_rejects_sync_target_embeddings():
    cfg = {
        "actor_rollout_ref": {
            "actor": {"ulysses_sequence_parallel_size": 1},
            "model": {"lora_rank": 0},
            "rollout": {
                "temperature": 1.0,
                "drafter": {
                    "enable": True,
                    "enable_drafter_training": True,
                    "speculative_algorithm": "DSPARK",
                    "training": {
                        "mode": "online",
                        "use_logits": False,
                        "sync_target_embeddings": True,
                        "specopd": {"enable": True},
                    },
                },
            },
        },
        "algorithm": {"adv_estimator": "grpo"},
    }
    with pytest.raises(
        ValueError,
        match=(
            "SpecOPD requires "
            "actor_rollout_ref.rollout.drafter.training.sync_target_embeddings "
            "to be disabled"
        ),
    ):
        validate_specopd_config(cfg)


def test_disabled_default_is_zero_overhead_without_reparsing():
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Must not reparse config or call RPC when disabled")

    driver = _bind_driver_sync_methods(
        SimpleNamespace(
            global_steps=1,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=False
            ),
            _speco_drafter_training_config=forbidden,
            _speco_actor_rollout_method=forbidden,
            speco_sync_target_embeddings_weight=forbidden,
            _speco_rollout_idle_worker_enabled=lambda: False,
        )
    )
    assert driver._speco_target_embedding_sync_enabled() is False
    assert driver._speco_sync_target_embeddings_weight() == {}


def test_driver_sync_dedup_async_prefetch_and_row_restricted():
    actor = _DummyActor(vocab=12, hidden=6, tied=False)
    with torch.no_grad():
        actor.model.embed_tokens.weight.fill_(1.5)
        actor.lm_head.weight.fill_(-9.0)
    actor.model.embed_tokens.weight.requires_grad_(True)
    actor.model.embed_tokens.weight.grad = torch.full((12, 6), 0.25)
    grad_before = actor.model.embed_tokens.weight.grad.clone()

    drafter = _DummyDrafterWrapper(vocab=12, hidden=6, dtype=torch.bfloat16)
    with torch.no_grad():
        drafter.draft_model.embed_tokens.weight.fill_(0.5)

    worker = _make_worker(actor, strategy="fsdp2")
    rpc_calls: list[str] = []

    def get_emb(row_indices=None):
        rpc_calls.append("get")
        return [rollout_publish.export_actor_embedding_weight(worker, row_indices)]

    def get_emb_async(row_indices=None):
        rpc_calls.append("get_async")
        return [rollout_publish.export_actor_embedding_weight(worker, row_indices)]

    def apply_emb(payload, global_step=None):
        rpc_calls.append("apply")
        res = sync_mod.apply_target_embedding_weight(
            drafter,
            payload["weight"],
            global_step=global_step,
            row_indices=payload.get("row_indices"),
            source_vocab_size=payload.get("source_vocab_size"),
        )
        res["worker_id"] = "0"
        return [res]

    driver = _bind_driver_sync_methods(
        SimpleNamespace(
            global_steps=1,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=2
            ),
            _pending_target_embedding_sync=None,
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(
                get_actor_embedding_weight=get_emb,
                get_actor_embedding_weight_async=get_emb_async,
            ),
            _speco_actor_rollout_method=lambda name: (
                get_emb_async if name == "get_actor_embedding_weight_async" else get_emb
            ),
            _ray_get_if_needed=lambda v: v,
            _speco_ray_refs_ready=lambda _refs: True,
            _first_non_null=lambda vals: vals[0] if vals else None,
            _speco_rollout_idle_worker_enabled=lambda: False,
            speco_sync_target_embeddings_weight=apply_emb,
        )
    )

    # Step 2 syncs full table (bf16 cast, untied embed_tokens != lm_head).
    driver.global_steps = 2
    metrics = driver._speco_sync_target_embeddings_weight()
    assert rpc_calls == ["get", "apply"]
    assert metrics["drafter/embed_staged"] == 1
    assert metrics["drafter/embed_applied"] == 1
    assert metrics["drafter/embed_synced"] == 1
    assert metrics["drafter/embed_sync_n_acked"] == 1
    assert metrics["drafter/embed_sync_n_expected"] == 1
    assert metrics["drafter/embed_sync_n_failed"] == 0
    assert "timing_s/drafter_sync_target_embeddings_row_indices" not in metrics
    expected_l2 = (12 * 6) ** 0.5
    assert metrics["drafter/embed_sync_l2_diff"] == pytest.approx(expected_l2, rel=1e-4)
    assert metrics["drafter/embed_sync_max_abs_diff"] == pytest.approx(1.0, rel=1e-4)
    assert drafter.draft_model.embed_tokens.weight.dtype == torch.bfloat16
    assert drafter.draft_model.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(
        drafter.draft_model.embed_tokens.weight,
        torch.full((12, 6), 1.5, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )
    assert actor.model.embed_tokens.weight.requires_grad is True
    assert torch.equal(actor.model.embed_tokens.weight.grad, grad_before)

    # Duplicate call on same global_step (e.g. separate_async local_step > 0) skips.
    dup = driver._speco_sync_target_embeddings_weight()
    assert dup["drafter/embed_sync_skipped_duplicate"] == 1
    assert dup["drafter/embed_skipped"] == 1
    assert rpc_calls == ["get", "apply"]

    # Step 3 skipped by interval=2 (after step 2 synced) with uniform timing metric.
    driver.global_steps = 3
    step3 = driver._speco_sync_target_embeddings_weight()
    assert step3["drafter/embed_skipped"] == 1
    assert step3["drafter/embed_synced"] == 0
    assert step3["timing_s/drafter_sync_target_embeddings"] == 0.0
    assert rpc_calls == ["get", "apply"]

    # Async prefetch path on step 4 uses get_actor_embedding_weight_async and polls.
    with torch.no_grad():
        actor.model.embed_tokens.weight.fill_(2.5)
    driver.global_steps = 4
    submit_metrics, pending = driver._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert pending is not None and pending["stage"] == "fetch"
    assert submit_metrics["drafter/embed_staged"] == 0
    assert rpc_calls[-1] == "get_async"
    driver._pending_target_embedding_sync = pending
    poll_metrics = driver._speco_poll_target_embedding_prefetch(block_fetch=True)
    assert poll_metrics["drafter/embed_applied"] == 1
    assert driver._pending_target_embedding_sync is None
    assert driver._speco_last_embedding_sync_step == 4
    torch.testing.assert_close(
        drafter.draft_model.embed_tokens.weight,
        torch.full((12, 6), 2.5, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )

    # Row-restricted mode updates only active batch rows and preserves untouched rows.
    with torch.no_grad():
        actor.model.embed_tokens.weight.fill_(4.0)
    driver._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1, row_restricted=True
    )
    driver.speco_get_drafter_target_embedding_row_indices = lambda: [
        {"row_indices": torch.tensor([1, 5, 9], dtype=torch.long)}
    ]
    driver.global_steps = 5
    sparse_metrics = driver._speco_sync_target_embeddings_weight()
    assert sparse_metrics["drafter/embed_applied"] == 1
    assert sparse_metrics["drafter/embed_sync_row_restricted"] == 1.0
    assert sparse_metrics["drafter/embed_sync_publish_stale_rows"] == 9
    assert sparse_metrics["timing_s/drafter_sync_target_embeddings_row_indices"] >= 0.0
    torch.testing.assert_close(
        drafter.draft_model.embed_tokens.weight[[1, 5, 9]],
        torch.full((3, 6), 4.0, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        drafter.draft_model.embed_tokens.weight[[0, 2, 3]],
        torch.full((3, 6), 2.5, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )


def test_vocab_padding_resize_t2d_and_fail_fast_guards():
    tied_actor = _DummyActor(vocab=10, hidden=4, tied=True)
    payload = rollout_publish.export_actor_embedding_weight(_make_worker(tied_actor))
    assert payload is not None and payload["name"] == "model.embed_tokens.weight"
    torch.testing.assert_close(
        payload["weight"], tied_actor.model.embed_tokens.weight.detach(), rtol=0, atol=0
    )

    # 1) Padded drafter vocab (source=10 < target=14): preserve padding rows.
    padded_drafter = _DummyDrafterWrapper(vocab=14, hidden=4, dtype=torch.float32)
    with torch.no_grad():
        padded_drafter.draft_model.embed_tokens.weight.fill_(-7.0)
    pad_res = sync_mod.apply_target_embedding_weight(
        padded_drafter, payload["weight"], chunk_bytes=32
    )
    assert pad_res["applied"] is True
    assert pad_res["padded_rows"] == 4
    torch.testing.assert_close(
        padded_drafter.draft_model.embed_tokens.weight[:10],
        payload["weight"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        padded_drafter.draft_model.embed_tokens.weight[10:],
        torch.full((4, 4), -7.0),
        rtol=0,
        atol=0,
    )

    # 2) Actor vocab expanded (source=10 > target=6): unsharded resize in-place.
    smaller_drafter = _DummyDrafterWrapper(vocab=6, hidden=4, dtype=torch.float32)
    resize_res = sync_mod.apply_target_embedding_weight(
        smaller_drafter, payload["weight"]
    )
    assert resize_res["applied"] is True
    assert resize_res["resized_from_rows"] == 6
    assert tuple(smaller_drafter.draft_model.embed_tokens.weight.shape) == (10, 4)
    assert smaller_drafter.draft_model.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(
        smaller_drafter.draft_model.embed_tokens.weight,
        payload["weight"],
        rtol=0,
        atol=0,
    )

    # 3) Reduced draft vocab uses d2t offsets (target_id = draft_id + d2t[draft_id])
    #    preserving draft-id permutation order; t2d-only without d2t fails fast.
    perm_target_ids = torch.tensor([5, 1, 3], dtype=torch.long)
    d2t_offsets = perm_target_ids - torch.arange(3, dtype=torch.long)
    mask = torch.zeros(10, dtype=torch.bool)
    mask[perm_target_ids] = True

    t2d_only_drafter = _DummyDrafterWrapper(vocab=3, hidden=4, dtype=torch.float32)
    t2d_only_drafter.draft_model.t2d = mask
    with pytest.raises(ValueError, match="without d2t"):
        sync_mod.apply_target_embedding_weight(t2d_only_drafter, payload["weight"])

    d2t_drafter = _DummyDrafterWrapper(vocab=3, hidden=4, dtype=torch.float32)
    d2t_drafter.draft_model.d2t = d2t_offsets
    d2t_drafter.draft_model.t2d = mask
    d2t_res = sync_mod.apply_target_embedding_weight(d2t_drafter, payload["weight"])
    assert d2t_res["applied"] is True
    assert tuple(d2t_drafter.draft_model.embed_tokens.weight.shape) == (3, 4)
    torch.testing.assert_close(
        d2t_drafter.draft_model.embed_tokens.weight,
        payload["weight"][perm_target_ids],
        rtol=0,
        atol=0,
    )

    # 4) Hidden dim mismatch fails fast.
    with pytest.raises(ValueError, match="shape mismatch"):
        sync_mod.apply_target_embedding_weight(
            _DummyDrafterWrapper(vocab=10, hidden=8, dtype=torch.float32),
            payload["weight"],
        )

    # 5) Trainable draft embeddings fail fast.
    with pytest.raises(ValueError, match="trains_draft_embeddings"):
        sync_mod.apply_target_embedding_weight(
            smaller_drafter, torch.zeros(10, 4), trains_draft_embeddings=True
        )

    # 6) Missing embed_tokens fails fast.
    no_embed_module = torch.nn.Module()
    no_embed_module.lm_head = torch.nn.Linear(4, 8, bias=False)
    with pytest.raises(ValueError, match="embed_tokens"):
        rollout_publish.export_actor_embedding_weight(_make_worker(no_embed_module))
    with pytest.raises(ValueError, match="embed_tokens"):
        sync_mod.apply_target_embedding_weight(no_embed_module, torch.zeros(8, 4))

    # 7) Megatron without engine.get_per_tensor_param fails fast.
    megatron_worker = _make_worker(tied_actor, strategy="megatron")
    with pytest.raises(NotImplementedError, match="Megatron"):
        rollout_publish.export_actor_embedding_weight(megatron_worker)

    # 8) Realistic LoRA worker (adapter-only stream) fails fast cleanly.
    lora_worker = _make_worker(
        tied_actor,
        lora_rank=8,
        engine_fn=lambda **_kw: (
            iter(
                [
                    (
                        "base_model.model.layers.0.q_proj.lora_A.weight",
                        torch.ones(8, 4),
                    ),
                    (
                        "base_model.model.layers.0.q_proj.lora_B.weight",
                        torch.ones(4, 8),
                    ),
                ]
            ),
            None,
        ),
    )
    with pytest.raises(ValueError, match="incompatible with LoRA actors"):
        rollout_publish.export_actor_embedding_weight(lora_worker)

    # 9) Shared canonical embedding key constant (no drift with eagle/base.py).
    try:
        from verl_speco.models.eagle import base as eagle_base

        assert (
            eagle_base._EMBEDDING_KEY_CANDIDATES
            is sync_mod.CANONICAL_EMBEDDING_PARAM_NAMES
        )
    except ImportError:
        pass


def test_publish_includes_synced_embedding_and_updates_serving_engine():
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    drafter = _DummyDrafterWrapper(vocab=10, hidden=4, dtype=torch.bfloat16)
    with torch.no_grad():
        drafter.draft_model.embed_tokens.weight.fill_(0.25)

    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.model = drafter
    trainer.training_device_mesh = None
    trainer._bubble_time_enabled = False
    trainer._is_ddp_wrapped = lambda: False
    trainer._frozen_param_names = {"model.embed_tokens.weight"}
    trainer.backend = SimpleNamespace(
        model_type="dflash",
        trains_draft_lm_head=False,
        trains_draft_embeddings=False,
    )

    # Disabled: embed_tokens.weight is skipped as frozen.
    trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=False
    )
    assert trainer._is_frozen_publish_param("draft_model.embed_tokens.weight") is True
    assert trainer._is_frozen_publish_param("model.embed_tokens.weight") is True
    disabled_payload = trainer._get_trainable_state_dict()
    assert "draft_model.embed_tokens.weight" not in disabled_payload
    assert "draft_model.proj.weight" in disabled_payload

    # Enabled: sync updates frozen drafter embedding for training & offline
    # checkpointing, while hot-publish EXCLUDES Actor-owned embed_tokens to
    # prevent rolling back post-update rollout target embeddings.
    trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True
    )
    synced_src = torch.arange(40, dtype=torch.float32).reshape(10, 4) / 8.0
    sync_mod.apply_target_embedding_weight(drafter, synced_src, global_step=3)
    assert drafter.draft_model.embed_tokens.weight.requires_grad is False
    assert trainer._is_frozen_publish_param("draft_model.embed_tokens.weight") is True
    assert trainer._is_frozen_publish_param("model.embed_tokens.weight") is True

    publish_payload = trainer._get_trainable_state_dict()
    assert "draft_model.embed_tokens.weight" not in publish_payload
    assert "draft_model.proj.weight" in publish_payload

    # Offline full checkpoint state dict still persists the synced embedding.
    full_state = trainer._get_full_model_state_dict()
    assert "draft_model.embed_tokens.weight" in full_state
    torch.testing.assert_close(
        full_state["draft_model.embed_tokens.weight"],
        drafter.draft_model.embed_tokens.weight,
        rtol=0,
        atol=0,
    )

    # Trainable-embedding drafter (P-EAGLE) owns and hot-publishes embed_tokens.
    trainer.backend = SimpleNamespace(
        model_type="peagle",
        trains_draft_lm_head=False,
        trains_draft_embeddings=True,
    )
    trainer._frozen_param_names = set()
    trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=False
    )
    assert trainer._is_frozen_publish_param("draft_model.embed_tokens.weight") is False
    assert "draft_model.embed_tokens.weight" in trainer._get_trainable_state_dict()


def test_worker_rpc_aggregation_partial_failure_deferred_and_versioned_snapshots():
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer
    from verl_speco.workers.speco_worker import SpecoWorker

    def _make_trainer_stub(*, bubble: bool = True, interval: int = 1):
        stub = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
        stub.rank = 0
        stub.model = None
        stub._bubble_time_enabled = bubble
        stub.backend = SimpleNamespace(trains_draft_embeddings=False)
        stub._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
            enabled=True, interval=interval
        )
        stub._pending_target_embedding_weight = None
        stub._pending_target_embedding_weight_step = None
        stub._pending_target_embedding_row_indices = None
        stub._pending_target_embedding_source_vocab_size = None
        stub._target_embedding_weight_step = None
        stub._selected_target_embedding_weight_step = None
        stub._selected_target_embedding_required_version = None
        stub._applied_target_embedding_weight_step = None
        stub._target_embedding_snapshots = {}
        stub._target_embedding_snapshot_limit = 2
        stub._target_embedding_snapshot_host_bytes = 0
        stub._protected_target_embedding_versions = set()
        stub._protected_target_lm_head_versions = set()
        stub._target_lm_head_snapshots = {}
        stub._applied_target_lm_head_weight_step = None
        stub._target_lm_head_weight_step = None
        stub._target_lm_head_module = lambda: None
        stub._dropped_target_embedding_snapshots = 0
        stub._embed_sync_stale_versions = 0
        stub._last_target_embedding_sync_metrics = {}
        stub._target_embedding_seed_fallback_version = None
        stub._last_target_version_miss_reason = None
        stub._activation_participating_worker_ids = None
        return stub

    # 1) Worker RPC ONE_TO_ALL aggregation (owning + non-owning + partial failure).
    t0 = _make_trainer_stub(bubble=True)
    t1 = _make_trainer_stub(bubble=True)
    w0 = SimpleNamespace(
        rank=0,
        replica_rank=0,
        enable_drafter=True,
        in_drafter_train_group=True,
        is_drafter_group_leader=True,
        trainer=t0,
    )
    w1 = SimpleNamespace(
        rank=1,
        replica_rank=0,
        enable_drafter=True,
        in_drafter_train_group=True,
        is_drafter_group_leader=False,
        trainer=t1,
    )
    w_non_owner = SimpleNamespace(
        rank=2,
        replica_rank=1,
        enable_drafter=True,
        in_drafter_train_group=False,
        is_drafter_group_leader=False,
        trainer=None,
    )
    payload_v2 = {
        "name": "model.embed_tokens.weight",
        "weight": torch.full((8, 4), 2.0),
        "defer_device_apply": True,
    }
    acks = [
        SpecoWorker.sync_target_embeddings_weight(w, payload_v2, global_step=2)
        for w in (w0, w1, w_non_owner)
    ]
    agg = sync_mod.aggregate_embedding_sync_metrics(acks, elapsed_sec=0.05)
    assert agg["drafter/embed_staged"] == 1
    assert agg["drafter/embed_applied"] == 0
    assert agg["drafter/embed_synced"] == 0  # deferred: staged, not yet applied
    assert agg["drafter/embed_sync_n_acked"] == 2
    assert agg["drafter/embed_sync_n_expected"] == 2
    assert agg["drafter/embed_sync_n_failed"] == 0

    # Partial failure: rank 1 receives missing payload -> must NOT report staged=1.
    partial_acks = [
        SpecoWorker.sync_target_embeddings_weight(w0, payload_v2, global_step=2),
        SpecoWorker.sync_target_embeddings_weight(w1, None, global_step=2),
    ]
    partial_agg = sync_mod.aggregate_embedding_sync_metrics(
        partial_acks, elapsed_sec=0.02
    )
    assert partial_agg["drafter/embed_staged"] == 0
    assert partial_agg["drafter/embed_applied"] == 0
    assert partial_agg["drafter/embed_sync_n_acked"] == 1
    assert partial_agg["drafter/embed_sync_n_expected"] == 2
    assert partial_agg["drafter/embed_sync_n_failed"] == 1

    # 2) Bubble versioned snapshots + select_target_lm_head_version alignment.
    t0.sync_target_embeddings_weight(
        torch.full((8, 4), 3.0), global_step=3, defer_device_apply=True
    )
    assert t0._dropped_target_embedding_snapshots == 1
    assert set(t0._target_embedding_snapshots) == {2, 3}
    for ver in (2, 3):
        t0._target_lm_head_snapshots[ver] = {
            "weight": torch.zeros(8, 4),
            "row_indices": None,
            "source_vocab_size": 8,
            "chunked_apply": False,
        }

    t0.model = _DummyDrafterWrapper(vocab=8, hidden=4, dtype=torch.bfloat16)
    with torch.no_grad():
        t0.model.draft_model.embed_tokens.weight.zero_()

    assert t0.select_target_lm_head_version(2) is True
    applied_v2 = t0._apply_pending_target_embedding_weight(record_for_training_rpc=True)
    assert applied_v2 is not None and applied_v2["applied"] is True
    assert t0._applied_target_embedding_weight_step == 2
    emb_metrics = t0._last_target_embedding_sync_metrics
    assert emb_metrics["drafter/embed_applied"] == 1
    assert emb_metrics["drafter/embed_sync_required_version"] == 2
    assert emb_metrics["drafter/embed_sync_applied_version"] == 2
    assert emb_metrics["drafter/embed_snapshot_host_bytes"] > 0
    torch.testing.assert_close(
        t0.model.draft_model.embed_tokens.weight,
        torch.full((8, 4), 2.0, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )

    # Selecting already-applied version 2 skips redundant copy.
    assert t0.select_target_lm_head_version(2) is True
    assert t0._pending_target_embedding_weight is None

    # Selecting version 3 switches embedding to version 3 snapshot.
    assert t0.select_target_lm_head_version(3) is True
    applied_v3 = t0._apply_pending_target_embedding_weight(record_for_training_rpc=True)
    assert applied_v3 is not None and t0._applied_target_embedding_weight_step == 3
    torch.testing.assert_close(
        t0.model.draft_model.embed_tokens.weight,
        torch.full((8, 4), 3.0, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )

    # Missing version increments stale counter.
    assert t0.select_target_embedding_version(99) is False
    assert t0._embed_sync_stale_versions == 1

    # Non-deferred apply leaves _last_target_embedding_sync_metrics empty.
    t_sync = _make_trainer_stub(bubble=False)
    t_sync.model = _DummyDrafterWrapper(vocab=8, hidden=4, dtype=torch.bfloat16)
    res_sync = t_sync.sync_target_embeddings_weight(
        torch.full((8, 4), 5.0), global_step=4, defer_device_apply=False
    )
    assert res_sync["applied"] is True
    assert t_sync._last_target_embedding_sync_metrics == {}

    # Bubble activate_training_model maps apply_active_embeddings -> embeddings_apply.
    import asyncio

    t_act = _make_trainer_stub(bubble=True)
    t_act._training_active = True
    t_act.model = _DummyDrafterWrapper(vocab=8, hidden=4, dtype=torch.bfloat16)
    t_act._apply_pending_target_lm_head_weight = lambda: False
    t_act.sync_target_embeddings_weight(
        torch.full((8, 4), 6.0), global_step=6, defer_device_apply=True
    )
    assert asyncio.run(t_act.activate_training_model()) is True
    assert "embeddings_apply" in t_act._last_activation_stage_timings
    assert t_act._applied_target_embedding_weight_step == 6
    assert t_act._last_target_embedding_sync_metrics["drafter/embed_applied"] == 1
    assert (
        t_act._last_target_embedding_sync_metrics["drafter/embed_sync_required_version"]
        == 6
    )


def _distributed_dtensor_and_publish_worker(rank: int, rendezvous: str):
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer
    from verl_speco.trainer.publish_state import export_fsdp2_publish_state

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (2,))
        actor_full = torch.arange(64, dtype=torch.float32).reshape(16, 4) / 10.0
        actor = torch.nn.Module()
        actor.model = torch.nn.Module()
        actor.model.embed_tokens = torch.nn.Module()
        sharded_actor_param = torch.nn.Parameter(
            distribute_tensor(actor_full, mesh, [Shard(0)]), requires_grad=True
        )
        sharded_actor_param.grad = distribute_tensor(
            torch.ones_like(actor_full) * 0.5, mesh, [Shard(0)]
        )
        actor.model.embed_tokens.weight = sharded_actor_param

        worker = _make_worker(actor, rank=rank, strategy="fsdp2")
        payload = rollout_publish.export_actor_embedding_weight(worker)
        if rank == 0:
            assert payload is not None
            assert payload["export_strategy"] == "direct_dtensor"
            torch.testing.assert_close(payload["weight"], actor_full, rtol=0, atol=0)
            shared_weight = payload["weight"]
        else:
            assert payload is None
            shared_weight = torch.empty_like(actor_full)
        dist.broadcast(shared_weight, src=0)
        assert sharded_actor_param.requires_grad is True
        torch.testing.assert_close(
            sharded_actor_param.grad.full_tensor(),
            torch.ones_like(actor_full) * 0.5,
            rtol=0,
            atol=0,
        )

        # Full apply across Shard(0), Shard(1), Replicate() with small chunk_bytes.
        for placement in (Shard(0), Shard(1), Replicate()):
            drafter = torch.nn.Module()
            drafter.draft_model = torch.nn.Module()
            drafter.draft_model.embed_tokens = torch.nn.Module()
            drafter.draft_model.embed_tokens.weight = torch.nn.Parameter(
                distribute_tensor(torch.zeros_like(actor_full), mesh, [placement]),
                requires_grad=False,
            )
            drafter.draft_model.proj = torch.nn.Module()
            drafter.draft_model.proj.weight = torch.nn.Parameter(
                distribute_tensor(torch.ones(4, 4), mesh, [Replicate()]),
                requires_grad=True,
            )
            res = sync_mod.apply_target_embedding_weight(
                drafter, shared_weight, global_step=3, chunk_bytes=32
            )
            assert res["applied"] is True
            assert res["l2_diff"] == pytest.approx(
                float(torch.linalg.vector_norm(actor_full).item()), rel=1e-5
            )
            assert drafter.draft_model.embed_tokens.weight.requires_grad is False
            gathered = drafter.draft_model.embed_tokens.weight.full_tensor()
            torch.testing.assert_close(gathered, actor_full, rtol=0, atol=0)

            # Verify export_fsdp2_publish_state excludes frozen Actor-owned
            # embed_tokens even when sync_target_embeddings=True, while P-EAGLE
            # (trains_draft_embeddings=True) includes it.
            if placement == Shard(0):
                trainer_stub = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
                trainer_stub._frozen_param_names = {"model.embed_tokens.weight"}
                trainer_stub.backend = SimpleNamespace(
                    model_type="dflash", trains_draft_embeddings=False
                )
                trainer_stub._target_embedding_sync_config = (
                    sync_mod.TargetEmbeddingSyncConfig(enabled=False)
                )
                pub_disabled = export_fsdp2_publish_state(
                    drafter,
                    is_frozen=trainer_stub._is_frozen_publish_param,
                    trains_lm_head=False,
                    patterns=None,
                    dtype=None,
                )
                trainer_stub._target_embedding_sync_config = (
                    sync_mod.TargetEmbeddingSyncConfig(enabled=True)
                )
                pub_enabled = export_fsdp2_publish_state(
                    drafter,
                    is_frozen=trainer_stub._is_frozen_publish_param,
                    trains_lm_head=False,
                    patterns=None,
                    dtype=None,
                )
                trainer_stub.backend = SimpleNamespace(
                    model_type="peagle", trains_draft_embeddings=True
                )
                trainer_stub._frozen_param_names = set()
                pub_peagle = export_fsdp2_publish_state(
                    drafter,
                    is_frozen=trainer_stub._is_frozen_publish_param,
                    trains_lm_head=False,
                    patterns=None,
                    dtype=None,
                )
                if rank == 0:
                    assert pub_disabled is not None
                    assert "draft_model.embed_tokens.weight" not in pub_disabled
                    assert pub_enabled is not None
                    assert "draft_model.embed_tokens.weight" not in pub_enabled
                    assert pub_peagle is not None
                    assert "draft_model.embed_tokens.weight" in pub_peagle
                    torch.testing.assert_close(
                        pub_peagle["draft_model.embed_tokens.weight"],
                        actor_full,
                        rtol=0,
                        atol=0,
                    )

        # Row-restricted + padded vocab on Shard(0) DTensor.
        padded_drafter = torch.nn.Module()
        padded_drafter.draft_model = torch.nn.Module()
        padded_drafter.draft_model.embed_tokens = torch.nn.Module()
        init_padded = torch.full((20, 4), -2.0)
        padded_drafter.draft_model.embed_tokens.weight = torch.nn.Parameter(
            distribute_tensor(init_padded, mesh, [Shard(0)]), requires_grad=False
        )
        sel_rows = torch.tensor([1, 7, 10, 15], dtype=torch.long)
        res_sparse = sync_mod.apply_target_embedding_weight(
            padded_drafter,
            shared_weight[sel_rows],
            row_indices=sel_rows,
            source_vocab_size=16,
            chunk_bytes=32,
        )
        assert res_sparse["applied"] is True
        assert res_sparse["padded_rows"] == 4
        gathered_sparse = padded_drafter.draft_model.embed_tokens.weight.full_tensor()
        torch.testing.assert_close(
            gathered_sparse[sel_rows], actor_full[sel_rows], rtol=0, atol=0
        )
        torch.testing.assert_close(
            gathered_sparse[16:], torch.full((4, 4), -2.0), rtol=0, atol=0
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_dtensor_and_publish_export(tmp_path: Path):
    rendezvous = (tmp_path / "gloo_emb_sync").as_uri()
    mp.spawn(
        _distributed_dtensor_and_publish_worker,
        args=(rendezvous,),
        nprocs=2,
        join=True,
    )


def _available_accelerator_backend() -> tuple[str, str] | None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    if (
        hasattr(torch, "npu")
        and torch.npu.is_available()
        and torch.npu.device_count() >= 2
    ):
        return "npu", "hccl"
    if (
        hasattr(torch._C, "_cuda_setDevice")
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
    ):
        return "cuda", "nccl"
    return None


def _distributed_fsdp1_worker(
    rank: int,
    rendezvous: str,
    device_type: str,
    backend: str,
    use_orig_params: bool,
    nested_embed_fsdp: bool,
):
    if device_type == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
        device = torch.device(f"npu:{rank}")
    else:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        backend,
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=60),
    )
    try:
        torch.manual_seed(42)
        src_vals = torch.arange(64, dtype=torch.float32).reshape(16, 4) / 10.0

        actor = _DummyActor(vocab=16, hidden=4, tied=False).to(device)
        with torch.no_grad():
            actor.model.embed_tokens.weight.copy_(src_vals.to(device))
        fsdp_actor = FSDP(actor, device_id=device, use_orig_params=use_orig_params)

        worker = _make_worker(fsdp_actor, rank=rank, strategy="fsdp")
        payload = rollout_publish.export_actor_embedding_weight(worker)
        if rank == 0:
            assert payload is not None
            assert payload["export_strategy"] == "direct_fsdp1"
            torch.testing.assert_close(payload["weight"], src_vals, rtol=0, atol=0)
            shared = payload["weight"].to(device)
        else:
            assert payload is None
            shared = torch.empty_like(src_vals, device=device)
        dist.broadcast(shared, src=0)
        shared_cpu = shared.detach().cpu()

        drafter = _DummyDrafterWrapper(
            vocab=16,
            hidden=4,
            dtype=torch.float32,
            # FSDP1 with use_orig_params=False requires uniform requires_grad
            # within a single flat param unless embed_tokens has its own FSDP unit.
            include_trainable_proj=bool(use_orig_params or nested_embed_fsdp),
        ).to(device)
        with torch.no_grad():
            drafter.draft_model.embed_tokens.weight.zero_()
            if hasattr(drafter.draft_model, "proj"):
                drafter.draft_model.proj.weight.fill_(0.5)
        if nested_embed_fsdp:
            drafter.draft_model.embed_tokens = FSDP(
                drafter.draft_model.embed_tokens,
                device_id=device,
                use_orig_params=use_orig_params,
            )
        fsdp_drafter = FSDP(drafter, device_id=device, use_orig_params=use_orig_params)

        # First sync BEFORE root lazy-init must not corrupt child _is_root state.
        res = sync_mod.apply_target_embedding_weight(
            fsdp_drafter, shared_cpu, global_step=7, chunk_bytes=32
        )
        assert res["applied"] is True
        assert res["l2_diff"] == pytest.approx(
            float(torch.linalg.vector_norm(src_vals).item()), rel=1e-5
        )
        # Verify subsequent root summon_full_params works cleanly and values match.
        with FSDP.summon_full_params(fsdp_drafter, writeback=False, recurse=True):
            _, emb_weight = sync_mod.resolve_embedding_parameter(fsdp_drafter)
            torch.testing.assert_close(
                emb_weight.detach().cpu(), src_vals, rtol=0, atol=0
            )
            assert emb_weight.grad is None
            if use_orig_params:
                assert emb_weight.requires_grad is False

        # After root lazy-init, sync again (scoped child summon when nested).
        src_vals_v2 = src_vals + 1.0
        res2 = sync_mod.apply_target_embedding_weight(
            fsdp_drafter, src_vals_v2, global_step=8, chunk_bytes=32
        )
        assert res2["applied"] is True
        assert res2["l2_diff"] == pytest.approx(float((16 * 4) ** 0.5), rel=1e-5)
        with FSDP.summon_full_params(fsdp_drafter, writeback=False, recurse=True):
            _, emb_weight2 = sync_mod.resolve_embedding_parameter(fsdp_drafter)
            torch.testing.assert_close(
                emb_weight2.detach().cpu(), src_vals_v2, rtol=0, atol=0
            )
            assert emb_weight2.grad is None
            if use_orig_params:
                assert emb_weight2.requires_grad is False
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("use_orig_params", [True, False])
@pytest.mark.parametrize("nested_embed_fsdp", [False, True])
def test_two_rank_fsdp1_embedding_sync(
    tmp_path: Path, use_orig_params: bool, nested_embed_fsdp: bool
):
    accel = _available_accelerator_backend()
    if accel is None:
        pytest.skip("FSDP1 distributed test requires >=2 CUDA or NPU devices")
    device_type, backend = accel
    rendezvous = (
        tmp_path / f"fsdp1_{device_type}_{use_orig_params}_{nested_embed_fsdp}"
    ).as_uri()
    mp.spawn(
        _distributed_fsdp1_worker,
        args=(rendezvous, device_type, backend, use_orig_params, nested_embed_fsdp),
        nprocs=2,
        join=True,
    )


def test_fsdp1_scoped_summon_and_non_leaf_view_contract(monkeypatch):
    """Verify FSDP1 selects innermost wrapper and handles non-leaf views on CPU."""
    from contextlib import contextmanager

    summon_calls: list[tuple[object, bool, bool]] = []

    class _FakeFSDP(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self._fsdp_wrapped_module = inner

    @contextmanager
    def fake_summon(mod, *, writeback=False, recurse=True):
        summon_calls.append((mod, writeback, recurse))
        yield

    monkeypatch.setattr(sync_mod, "is_fsdp1_module", lambda m: isinstance(m, _FakeFSDP))
    monkeypatch.setattr(FSDP, "summon_full_params", staticmethod(fake_summon))

    # Case 1: Dedicated nested FSDP1 wrapper around embed_tokens avoids recurse=True.
    inner_drafter = _DummyDrafterWrapper(vocab=8, hidden=4, dtype=torch.float32)
    with torch.no_grad():
        inner_drafter.draft_model.embed_tokens.weight.zero_()
    nested_embed = _FakeFSDP(inner_drafter.draft_model.embed_tokens)
    inner_drafter.draft_model.embed_tokens = nested_embed
    root_fsdp = _FakeFSDP(inner_drafter)

    monkeypatch.setattr(
        sync_mod,
        "_find_embedding_fsdp1_wrapper",
        lambda m: (nested_embed, False) if m is root_fsdp else (m, True),
    )
    src = torch.full((8, 4), 2.5)
    res = sync_mod.apply_target_embedding_weight(root_fsdp, src, global_step=1)
    assert res["applied"] is True
    assert summon_calls == [(nested_embed, True, False)]
    torch.testing.assert_close(
        nested_embed._fsdp_wrapped_module.weight, src, rtol=0, atol=0
    )

    # Case 2: Non-leaf flat-param view (as exposed by FSDP1 use_orig_params=False)
    # copies cleanly without raising on requires_grad_(False).
    flat_backing = torch.zeros(32, dtype=torch.float32, requires_grad=True)
    view_weight = flat_backing.view(8, 4)
    assert view_weight.is_leaf is False
    view_mod = SimpleNamespace(
        named_parameters=lambda **_kw: [("embed_tokens.weight", view_weight)]
    )
    res_view = sync_mod._apply_resolved_embedding(
        view_mod, src, global_step=2, allow_resize=False
    )
    assert res_view["applied"] is True
    torch.testing.assert_close(view_weight.detach(), src, rtol=0, atol=0)
