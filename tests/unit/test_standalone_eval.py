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
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import shutil
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from standalone_test_utils import collect_gloo_workers, gloo_process_group

torch = pytest.importorskip("torch")

from verl_speco.trainer import draft_training_loop as loop
from verl_speco.trainer.base_trainer import DrafterBaseTrainer
from verl_speco.trainer.checkpoint import (
    DrafterCheckpointMetadataError,
    StandaloneCheckpointDirectoryLease,
    get_drafter_checkpoint_metadata,
    get_drafter_checkpoint_step,
    is_pretrained_drafter_checkpoint,
    retire_standalone_checkpoints,
    standalone_optimizer_storage_writer,
    verify_standalone_checkpoint_integrity,
    write_standalone_integrity_manifest,
)
from verl_speco.trainer.draft_dataset import (
    DraftFeatureDataLoader,
    DraftFeatureDataLoaderConfig,
)
from verl_speco.trainer.feature_store import (
    DraftFeatureSample,
    TorchShardFeatureStore,
    VllmSafetensorsFeatureStore,
)
from verl_speco.trainer.standalone_eval import (
    BestCheckpointTracker,
    _safe_is_complete_best_checkpoint,
    _store_has_at_least_samples,
    all_ranks_agree,
    build_validation_store_and_loader,
    compute_eval_config_fingerprint,
    evaluate_standalone_drafter,
    format_standalone_eval_log,
    isolated_eval_context,
    load_best_checkpoint_eval_state,
    parse_standalone_eval_config,
    recover_best_checkpoint_directory,
    restore_best_tracker_on_resume,
    restore_best_tracker_on_resume_across_ranks,
    run_standalone_eval_step,
    save_best_standalone_checkpoint_across_ranks,
    sync_best_tracker_across_ranks,
    validate_standalone_eval_config_across_ranks,
)
from verl_speco.trainer.standalone_resume import (
    load_standalone_resume,
    save_standalone_resume,
)
from verl_speco.trainer.standalone_tracking import (
    _select_standalone_tracking_metrics,
)


def _write_feature_store(path: Path, count: int, *, value_scale: float = 1.0) -> Path:
    store = TorchShardFeatureStore(path, read_only=False)
    samples = [
        DraftFeatureSample(
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            loss_mask=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            hidden_states=torch.full((4, 4), float(idx + 1) * value_scale),
        )
        for idx in range(count)
    ]
    if samples:
        store.write_many(samples)
    store.close()
    return path


def _assert_numpy_rng_state_equal(left, right) -> None:
    assert left[0] == right[0]
    assert np.array_equal(left[1], right[1])
    assert left[2] == right[2]
    assert left[3] == right[3]
    assert left[4] == right[4]


class _TinyPretrainedModel(torch.nn.Module):
    def __init__(self, hidden: int = 4, vocab: int = 8):
        super().__init__()
        self.proj = torch.nn.Linear(hidden, vocab)
        self.frozen_norm = torch.nn.LayerNorm(hidden)
        self.frozen_norm.eval()

    def save_pretrained(self, path: str, *, state_dict=None, **kwargs):
        del kwargs
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(
            json.dumps({"model_type": "tiny"}), encoding="utf-8"
        )
        torch.save(
            state_dict if state_dict is not None else self.state_dict(),
            out / "pytorch_model.bin",
        )


class _StochasticBackend:
    """Draws RNG during forward (mirroring DSpark/DFlash anchor sampling) and emits diagnostics."""

    model_type = "dspark"

    def __init__(self, *, eval_losses: list[float] | None = None):
        self.eval_losses = list(eval_losses) if eval_losses is not None else None
        self.eval_calls = 0

    def compute_loss(self, model, batch, pad_size):
        del pad_size
        x = batch["hidden_states"].float()
        targets = batch["input_ids"].long()
        mask = batch["loss_mask"].float()
        # Stochastic draw in forward to verify strict RNG isolation between eval and train.
        noise = (
            torch.rand_like(x) * 0.05
            + float(random.random()) * 1e-3
            + float(np.random.rand()) * 1e-3
        )
        logits = model.proj(model.frozen_norm(x + noise))
        per_tok = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
        ).reshape_as(mask)
        num_tokens = mask.sum().clamp(min=0.0)
        if not model.training and self.eval_losses is not None:
            idx = min(self.eval_calls, len(self.eval_losses) - 1)
            self.eval_calls += 1
            loss_val = (
                torch.tensor(self.eval_losses[idx], device=x.device, dtype=torch.float32)
                * num_tokens
            )
        else:
            loss_val = (per_tok * mask).sum()
        preds_top1 = logits.argmax(dim=-1)
        preds_top5 = logits.topk(k=min(5, logits.size(-1)), dim=-1).indices
        top1_correct = ((preds_top1 == targets) * mask).sum()
        top5_correct = (preds_top5.eq(targets.unsqueeze(-1)).any(dim=-1) * mask).sum()
        return {
            "total_local_vloss": torch.zeros((), device=x.device),
            "total_local_ploss": loss_val,
            "local_num_tokens": num_tokens,
            "v_weight": 0.0,
            "p_weight": 1.0,
            "diagnostics": {
                "correct_count": top1_correct.detach(),
                "eval_token_count": num_tokens.detach(),
                "top1_correct_count": top1_correct.detach(),
                "top5_correct_count": top5_correct.detach(),
                "quality_token_count": num_tokens.detach(),
                "accepted_length_sum": (top1_correct * 0.5).detach(),
                "scored_block_count": torch.tensor(1.0, device=x.device),
            },
        }


def test_parse_eval_config_defaults_and_fail_fast(tmp_path, monkeypatch):
    yaml_cfg = OmegaConf.load(
        Path(__file__).resolve().parents[2] / "verl_speco/config/draft_trainer.yaml"
    )
    training = yaml_cfg.actor_rollout_ref.rollout.drafter.training
    assert training.eval_interval_steps == 0
    assert training.eval_on_final_step is True
    assert training.best_metric_name == "val/loss"
    assert training.best_metric_mode == "min"
    # eval_interval_steps == 0 disables all validation including eval_on_final_step.
    assert parse_standalone_eval_config(training) is None

    val_dir = _write_feature_store(tmp_path / "val_store", 2)
    train_dir = _write_feature_store(tmp_path / "train_store", 4)
    missing_dir = tmp_path / "does_not_exist"

    with pytest.raises(ValueError, match="non-negative integer"):
        parse_standalone_eval_config({"eval_interval_steps": -1})
    with pytest.raises(ValueError, match="non-negative integer"):
        parse_standalone_eval_config({"eval_interval_steps": True})
    with pytest.raises(ValueError, match="val_feature_store.path"):
        parse_standalone_eval_config({"eval_interval_steps": 5})
    with pytest.raises(ValueError, match="does not exist"):
        parse_standalone_eval_config(
            {
                "eval_interval_steps": 2,
                "val_feature_store": {"path": str(missing_dir)},
            }
        )
    assert not missing_dir.exists()

    # Read-only TorchShardFeatureStore must also refuse nonexistent paths without mkdir.
    with pytest.raises(FileNotFoundError, match="does not exist"):
        TorchShardFeatureStore(missing_dir, read_only=True)
    assert not missing_dir.exists()

    # Train/val path collision (including symlink/relative form) must fail fast.
    alias_dir = tmp_path / "train_alias"
    alias_dir.symlink_to(train_dir)
    with pytest.raises(ValueError, match="must differ from training"):
        parse_standalone_eval_config(
            {
                "eval_interval_steps": 2,
                "feature_store": {"type": "torch_shard", "path": str(train_dir)},
                "val_feature_store": {"path": str(alias_dir)},
            }
        )

    with pytest.raises(ValueError, match="val_feature_store.type"):
        parse_standalone_eval_config(
            {
                "eval_interval_steps": 2,
                "val_feature_store": {"type": "ray_reference", "path": str(val_dir)},
            }
        )
    with pytest.raises(ValueError, match="best_metric_mode"):
        parse_standalone_eval_config(
            {
                "eval_interval_steps": 2,
                "best_metric_mode": "invalid",
                "val_feature_store": {"path": str(val_dir)},
            }
        )

    parsed = parse_standalone_eval_config(
        {
            "eval_interval_steps": 4,
            "feature_store": {"type": "ray_reference"},
            "val_feature_store": {"path": str(val_dir)},
        }
    )
    assert parsed is not None
    assert parsed.val_feature_store["type"] == "torch_shard"
    assert parsed.interval_steps == 4

    # Empty validation store must fail fast in build_validation_store_and_loader.
    empty_dir = _write_feature_store(tmp_path / "empty_val", 0)
    empty_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {"type": "torch_shard", "path": str(empty_dir)},
        }
    )
    assert empty_cfg is not None
    with pytest.raises(ValueError, match="empty or has fewer than"):
        build_validation_store_and_loader(
            empty_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
        )

    # Loader construction error must close the already-opened store handle.
    closed = []
    orig_close = TorchShardFeatureStore.close

    def _track_close(self):
        closed.append(self.path)
        return orig_close(self)

    monkeypatch.setattr(TorchShardFeatureStore, "close", _track_close)
    bad_loader_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "torch_shard",
                "path": str(val_dir),
                "on_error": "invalid_policy",
            },
        }
    )
    assert bad_loader_cfg is not None
    with pytest.raises(ValueError, match="on_error"):
        build_validation_store_and_loader(
            bad_loader_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
        )
    assert closed == [val_dir]


def test_store_has_at_least_samples_is_bounded_and_streaming(tmp_path):
    # Custom generator store: fail if caller materializes beyond min_samples.
    yielded = []

    class _StreamingStore:
        def iter_keys(self, *, shuffle: bool = False, seed: int = 0):
            del shuffle, seed
            for idx in range(10_000):
                if idx >= 4:
                    raise AssertionError("should stop consuming after world_size keys")
                yielded.append(idx)
                yield f"shard_0.pt:{idx}"

    assert _store_has_at_least_samples(_StreamingStore(), min_samples=3) is True
    assert yielded == [0, 1, 2]

    # Manifest-backed store streams manifest lines without opening shards.
    val_dir = _write_feature_store(tmp_path / "val_stream", 3)
    store = TorchShardFeatureStore(val_dir, read_only=True)
    try:
        assert _store_has_at_least_samples(store, min_samples=3) is True
        assert _store_has_at_least_samples(store, min_samples=4) is False
    finally:
        store.close()


def test_isolated_eval_context_restores_mode_and_rng_on_normal_and_error(monkeypatch):
    model = _TinyPretrainedModel()
    model.train()
    model.frozen_norm.eval()
    device = torch.device("cpu")

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    # Prime NumPy's Box-Muller Gaussian cache so has_gauss == 1 and cached_gaussian != 0.
    _ = np.random.standard_normal()
    ref_py = random.getstate()
    ref_np = np.random.get_state()
    ref_torch = torch.get_rng_state().clone()
    assert ref_np[3] == 1

    # Mock a 2-device accelerator backend to verify get_rng_state_all / set_rng_state_all.
    fake_states = [
        torch.tensor([11, 12], dtype=torch.uint8),
        torch.tensor([21, 22], dtype=torch.uint8),
    ]

    class _FakeAccelerator:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 2

        @staticmethod
        def get_rng_state_all():
            return [s.clone() for s in fake_states]

        @staticmethod
        def set_rng_state_all(states):
            fake_states[:] = [s.clone() for s in states]

        @staticmethod
        def manual_seed(seed):
            fake_states[0] = torch.tensor([seed % 251, 99], dtype=torch.uint8)
            fake_states[1] = torch.tensor([(seed + 1) % 251, 88], dtype=torch.uint8)

    import verl_speco.trainer.standalone_eval as eval_mod

    monkeypatch.setattr(eval_mod, "_device_rng_module", lambda _dev: _FakeAccelerator)

    with isolated_eval_context(model, device, eval_seed=999):
        assert (
            not model.training
            and not model.proj.training
            and not model.frozen_norm.training
        )
        assert not torch.is_grad_enabled()
        _ = (
            random.random(),
            np.random.standard_normal(),
            np.random.rand(),
            torch.rand(4),
        )
        # Mutate both fake device states inside eval.
        fake_states[1] = torch.tensor([77, 66], dtype=torch.uint8)

    assert model.training and model.proj.training and not model.frozen_norm.training
    assert random.getstate() == ref_py
    _assert_numpy_rng_state_equal(np.random.get_state(), ref_np)
    assert torch.equal(torch.get_rng_state(), ref_torch)
    assert torch.equal(fake_states[0], torch.tensor([11, 12], dtype=torch.uint8))
    assert torch.equal(fake_states[1], torch.tensor([21, 22], dtype=torch.uint8))

    with (
        pytest.raises(RuntimeError, match="eval boom"),
        isolated_eval_context(model, device, eval_seed=777),
    ):
            assert not model.training
            _ = (random.random(), np.random.standard_normal(), torch.rand(4))
            fake_states[0] = torch.tensor([1, 2], dtype=torch.uint8)
            fake_states[1] = torch.tensor([3, 4], dtype=torch.uint8)
            raise RuntimeError("eval boom")

    assert model.training and model.proj.training and not model.frozen_norm.training
    assert random.getstate() == ref_py
    _assert_numpy_rng_state_equal(np.random.get_state(), ref_np)
    assert torch.equal(torch.get_rng_state(), ref_torch)
    assert torch.equal(fake_states[0], torch.tensor([11, 12], dtype=torch.uint8))
    assert torch.equal(fake_states[1], torch.tensor([21, 22], dtype=torch.uint8))


def test_empty_val_store_and_nonfinite_loss_guards(tmp_path):
    empty_dir = _write_feature_store(tmp_path / "empty_val", 0)
    store = TorchShardFeatureStore(empty_dir, read_only=True)
    try:
        model = _TinyPretrainedModel()
        trainer = SimpleNamespace(
            model=model,
            backend=_StochasticBackend(),
            runtime_device=torch.device("cpu"),
        )
        loader = DraftFeatureDataLoader(
            store,
            DraftFeatureDataLoaderConfig(batch_size=2, shuffle=False, repeat=False),
        )
        with pytest.raises(RuntimeError, match="no usable samples"):
            evaluate_standalone_drafter(
                trainer, loader, step=2, device=torch.device("cpu")
            )
    finally:
        store.close()

    # Partial non-finite batch must mark val/loss=NaN, val/valid=0, and block best
    # updates for BOTH val/loss AND finite metrics like val/top1_acc.
    class _PartialNonFiniteBackend:
        def __init__(self):
            self.calls = 0

        def compute_loss(self, model, batch, pad_size):
            del model, batch, pad_size
            self.calls += 1
            if self.calls == 1:
                return {
                    "total_local_vloss": torch.tensor(0.0),
                    "total_local_ploss": torch.tensor(1.5),
                    "local_num_tokens": torch.tensor(3.0),
                    "v_weight": 0.0,
                    "p_weight": 1.0,
                    "diagnostics": {
                        "top1_correct_count": torch.tensor(3.0),
                        "top5_correct_count": torch.tensor(3.0),
                        "quality_token_count": torch.tensor(3.0),
                    },
                }
            return {
                "total_local_vloss": torch.tensor(0.0),
                "total_local_ploss": torch.tensor(float("nan")),
                "local_num_tokens": torch.tensor(3.0),
                "v_weight": 0.0,
                "p_weight": 1.0,
            }

    ckpt_root = tmp_path / "nonfinite_ckpts"
    model = _TinyPretrainedModel()
    nf_trainer = SimpleNamespace(
        checkpoint_dir=str(ckpt_root),
        model=model,
        backend=_PartialNonFiniteBackend(),
        training_device_mesh=None,
        _is_checkpoint_leader=lambda: True,
        _get_pretrained_export_model=lambda: (model, ()),
        _get_pretrained_export_state_dict=lambda: model.state_dict(),
    )
    two_batches = [
        {"input_ids": torch.zeros(1, 3, dtype=torch.long)},
        {"input_ids": torch.zeros(1, 3, dtype=torch.long)},
    ]
    eval_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 1,
            "best_metric_name": "val/top1_acc",
            "best_metric_mode": "max",
            "val_feature_store": {"path": str(empty_dir)},
        }
    )
    assert eval_cfg is not None
    acc_tracker = BestCheckpointTracker("val/top1_acc", "max")
    logged: list[dict[str, float]] = []
    val_metrics, best_save = run_standalone_eval_step(
        nf_trainer,
        two_batches,
        eval_cfg,
        acc_tracker,
        step=2,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        log_metrics_fn=lambda m, _s: logged.append(m),
        before_best_save=lambda: None,
        rewrite_runtime_config=lambda _t, _d: None,
        wait_previous=lambda _t: None,
    )
    assert val_metrics is not None
    assert math.isnan(val_metrics["val/loss"])
    assert val_metrics["val/nonfinite_batches"] == pytest.approx(1.0)
    assert val_metrics["val/valid"] == pytest.approx(0.0)
    assert val_metrics["val/top1_acc"] == pytest.approx(1.0)
    assert val_metrics["val/top5_acc"] == pytest.approx(1.0)
    assert "val/topk_acc" not in val_metrics
    assert best_save is None
    assert acc_tracker.best_value is None
    assert not (ckpt_root / "best").exists()
    assert logged and "val/loss" not in logged[0] and logged[0]["val/valid"] == 0.0

    nf_log = format_standalone_eval_log(
        2, val_metrics, acc_tracker, is_best=False
    )
    assert "valid=0" in nf_log
    assert "nonfinite=1" in nf_log
    ok_log = format_standalone_eval_log(
        4,
        {
            "val/loss": 0.25,
            "val/tokens": 12.0,
            "val/valid": 1.0,
            "val/nonfinite_batches": 0.0,
            "val/elapsed_sec": 0.5,
        },
        acc_tracker,
        is_best=True,
    )
    assert "valid=1" in ok_log
    assert "nonfinite=0" in ok_log
    assert "new_best=true" in ok_log

    tracker = BestCheckpointTracker("val/loss", "min")
    assert tracker.update({"val/loss": 0.5}, step=2) is True
    assert tracker.update({"val/loss": float("nan")}, step=4) is False
    assert tracker.update({"val/loss": float("inf")}, step=6) is False
    assert tracker.update({"val/loss": float("-inf")}, step=8) is False
    assert tracker.update({"val/loss": 0.5}, step=10) is False  # tie does not overwrite
    assert tracker.update({"val/loss": 0.1, "val/valid": 0.0}, step=12) is False
    assert tracker.best_value == pytest.approx(0.5) and tracker.best_step == 2
    assert _select_standalone_tracking_metrics(
        {"dspark/loss": 0.4, "val/loss": float("nan"), "val/top1_acc": 0.7}
    ) == {
        "dspark/loss": 0.4,
        "val/top1_acc": 0.7,
    }


def test_best_checkpoint_replace_rollback_recovery_writer_validation_and_retention(
    tmp_path, monkeypatch
):
    ckpt_root = tmp_path / "ckpts"
    model = _TinyPretrainedModel()
    torch.nn.init.constant_(model.proj.weight, 1.0)
    trainer = SimpleNamespace(
        checkpoint_dir=str(ckpt_root),
        model=model,
        training_device_mesh=None,
        _is_checkpoint_leader=lambda: True,
        _get_pretrained_export_model=lambda: (model, ()),
        _get_pretrained_export_state_dict=lambda: {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        },
        _infer_pretrained_save_kwargs=lambda: {"safe_serialization": False},
    )
    tracker = BestCheckpointTracker(
        "val/loss", "min", config_fingerprint="fp-initial-123"
    )
    assert tracker.update({"val/loss": 1.2}, step=2)
    res1 = save_best_standalone_checkpoint_across_ranks(
        trainer,
        2,
        device=torch.device("cpu"),
        tracker=tracker,
        val_metrics={"val/loss": 1.2, "val/top1_acc": 0.4},
    )
    best_dir = Path(res1["path"])
    assert res1["saved"] is True
    assert best_dir == ckpt_root / "best"
    assert is_pretrained_drafter_checkpoint(best_dir)
    assert get_drafter_checkpoint_step(best_dir) == 2
    meta = get_drafter_checkpoint_metadata(best_dir)
    assert meta["best_metric_value"] == pytest.approx(1.2)
    assert meta["eval_config_fingerprint"] == "fp-initial-123"

    # Zero writers must fail fast rather than silently returning saved=True.
    no_writer_trainer = SimpleNamespace(
        checkpoint_dir=str(ckpt_root),
        model=model,
        training_device_mesh=None,
        _is_checkpoint_leader=lambda: False,
        _get_pretrained_export_model=lambda: (model, ()),
        _get_pretrained_export_state_dict=lambda: model.state_dict(),
    )
    with pytest.raises(RuntimeError, match="exactly one checkpoint writer"):
        save_best_standalone_checkpoint_across_ranks(
            no_writer_trainer,
            3,
            device=torch.device("cpu"),
            tracker=tracker,
            val_metrics={"val/loss": 1.1},
        )

    # Failure mid-write (save_pretrained) preserves existing best/ intact.
    torch.nn.init.constant_(model.proj.weight, 2.0)
    orig_save = model.save_pretrained
    monkeypatch.setattr(
        model,
        "save_pretrained",
        lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(RuntimeError, match="Best standalone checkpoint save failed"):
        save_best_standalone_checkpoint_across_ranks(
            trainer,
            4,
            device=torch.device("cpu"),
            tracker=tracker,
            val_metrics={"val/loss": 0.8},
        )
    loaded = torch.load(
        best_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert torch.all(loaded["proj.weight"] == 1.0)
    assert not list(ckpt_root.glob(".best.tmp.*"))

    # True second os.replace failure inside _atomic_replace_directory must roll back
    # backup -> best/ and clean staging dir.
    monkeypatch.setattr(model, "save_pretrained", orig_save)
    orig_replace = os.replace
    swap_calls = {"to_best": 0}

    def _fail_second_replace(src, dst):
        if Path(dst) == best_dir and ".best.tmp." in Path(src).name:
            swap_calls["to_best"] += 1
            raise OSError("simulated rename failure on staging -> best")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_replace)
    with pytest.raises(RuntimeError, match="Best standalone checkpoint save failed"):
        save_best_standalone_checkpoint_across_ranks(
            trainer,
            4,
            device=torch.device("cpu"),
            tracker=tracker,
            val_metrics={"val/loss": 0.8},
        )
    monkeypatch.setattr(os, "replace", orig_replace)
    assert swap_calls["to_best"] == 1
    assert best_dir.is_dir() and is_pretrained_drafter_checkpoint(best_dir)
    assert get_drafter_checkpoint_step(best_dir) == 2
    loaded = torch.load(
        best_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert torch.all(loaded["proj.weight"] == 1.0)
    assert not list(ckpt_root.glob(".best.prev.*"))
    assert not list(ckpt_root.glob(".best.tmp.*"))

    # Succeed on step 4 -> replaces cleanly.
    assert tracker.update({"val/loss": 0.8}, step=4)
    res2 = save_best_standalone_checkpoint_across_ranks(
        trainer,
        4,
        device=torch.device("cpu"),
        tracker=tracker,
        val_metrics={"val/loss": 0.8},
    )
    assert res2["saved"] is True
    loaded = torch.load(
        best_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert torch.all(loaded["proj.weight"] == 2.0)
    assert get_drafter_checkpoint_step(best_dir) == 4

    # Startup crash recovery window A: best/ missing, valid .best.prev.* + .best.tmp.*
    prev_dir = ckpt_root / ".best.prev.crashA"
    tmp_leftover = ckpt_root / ".best.tmp.crashA"
    tmp_leftover.mkdir()
    (tmp_leftover / "partial.bin").write_bytes(b"partial")
    os.replace(best_dir, prev_dir)
    assert not best_dir.exists()
    rec_a = recover_best_checkpoint_directory(ckpt_root)
    assert rec_a["restored_from"] == str(prev_dir)
    assert rec_a["cleaned_tmp"] == [str(tmp_leftover)]
    assert best_dir.is_dir() and get_drafter_checkpoint_step(best_dir) == 4
    assert not list(ckpt_root.glob(".best.prev.*"))
    assert not list(ckpt_root.glob(".best.tmp.*"))

    # Startup crash recovery window B: best/ valid + stale .best.prev.* + .best.tmp.*
    stale_prev = ckpt_root / ".best.prev.crashB"
    stale_tmp = ckpt_root / ".best.tmp.crashB"
    stale_prev.mkdir()
    stale_tmp.mkdir()
    rec_b = recover_best_checkpoint_directory(ckpt_root)
    assert rec_b["restored_from"] is None
    assert rec_b["cleaned_prev"] == [str(stale_prev)]
    assert rec_b["cleaned_tmp"] == [str(stale_tmp)]
    assert best_dir.is_dir() and get_drafter_checkpoint_step(best_dir) == 4

    # Retention pruning old draft_step_* checkpoints preserves best/.
    import torch.distributed.checkpoint as dcp

    run_id = "a" * 32
    for step in (1, 2, 3):
        step_dir = ckpt_root / f"draft_step_{step}"
        opt_dir = step_dir / "optimizer"
        opt_dir.mkdir(parents=True)
        (step_dir / "config.json").write_text("{}", encoding="utf-8")
        (step_dir / "pytorch_model.bin").write_bytes(b"w")
        dcp.save(
            {"s": torch.tensor([step])},
            storage_writer=standalone_optimizer_storage_writer(opt_dir),
            no_dist=True,
        )
        (opt_dir / "trainer_state.pt").write_bytes(b"t")
        step_meta = {
            "step": step,
            "complete": False,
            "optimizer": {
                "format": "torch_distributed_checkpoint",
                "path": "optimizer",
                "trainer_state_file": "trainer_state.pt",
            },
        }
        (step_dir / "metadata.json").write_text(json.dumps(step_meta), encoding="utf-8")
        write_standalone_integrity_manifest(step_dir, run_id=run_id)
        step_meta["complete"] = True
        (step_dir / "metadata.json").write_text(json.dumps(step_meta), encoding="utf-8")

    retired = retire_standalone_checkpoints(
        ckpt_root,
        current_step=3,
        keep_last=2,
        protected_paths=(str(best_dir),),
        delete=True,
    )
    assert retired == [str(ckpt_root / "draft_step_1")]
    assert not (ckpt_root / "draft_step_1").exists()
    assert best_dir.is_dir() and is_pretrained_drafter_checkpoint(best_dir)


def _run_loop_with_fake_trainer(
    monkeypatch,
    *,
    train_dir: Path,
    val_dir: Path | None,
    ckpt_dir: Path,
    eval_interval: int,
    max_steps: int,
    save_interval: int = 0,
    eval_on_final_step: bool = False,
    eval_max_batches: int = 0,
    save_best_checkpoint: bool = True,
    train_repeat: bool = True,
    resume_path: Path | None = None,
    eval_losses: list[float] | None = None,
    initial_step: int = 0,
    seed: int = 7,
    fail_on_step: int | None = None,
    fail_val_close: bool = False,
    finalization_event: object = None,
    seal_checkpoints: bool = False,
    val_store_extra: dict[str, object] | None = None,
):
    model = _TinyPretrainedModel()
    torch.manual_seed(seed)
    torch.nn.init.normal_(model.proj.weight, std=0.1)
    torch.nn.init.zeros_(model.proj.bias)
    if resume_path is not None and (resume_path / "pytorch_model.bin").is_file():
        model.load_state_dict(
            torch.load(
                resume_path / "pytorch_model.bin",
                map_location="cpu",
                weights_only=True,
            )
        )
    # Explicit foreach=False ensures CPU-only portability even with torch_npu installed.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
    backend = _StochasticBackend(eval_losses=eval_losses)
    train_losses: list[float] = []

    class _LoopTrainer:
        _atomic_json_dump = staticmethod(DrafterBaseTrainer._atomic_json_dump)

        def __init__(self, **kwargs):
            self.config = kwargs["config"]
            self.backend = kwargs["backend"]
            self.model = model
            self.optimizer = optimizer
            self.runtime_device = torch.device("cpu")
            self.checkpoint_dir = str(ckpt_dir)
            self.optimizer_steps_total = initial_step
            self.training_steps = initial_step
            self.batch_size = 2
            self.training_device_mesh = None
            self._pending_full_checkpoint_future = None
            self._ulysses_group_context = lambda: __import__("contextlib").nullcontext()
            self._metrics: dict[str, float] = {}

        async def activate_training_model(self):
            return True

        def prepare_training_batch_from_samples(self, samples, *, step=None):
            del step
            return {
                "input_ids": torch.stack([s.input_ids for s in samples]),
                "loss_mask": torch.stack([s.loss_mask for s in samples]),
                "hidden_states": torch.stack([s.hidden_states for s in samples]),
            }

        def reset_training_metrics(self):
            self._metrics = {}

        async def training_step_from_batch(self, batch, step):
            del step
            if fail_on_step is not None and self.optimizer_steps_total + 1 == fail_on_step:
                raise RuntimeError("injected training failure")
            self.model.train()
            self.model.frozen_norm.eval()
            self.optimizer.zero_grad(set_to_none=True)
            out = self.backend.compute_loss(self.model, batch, 0)
            loss = out["total_local_ploss"] / out["local_num_tokens"].clamp(min=1.0)
            loss.backward()
            self.optimizer.step()
            self.optimizer_steps_total += 1
            self.training_steps += 1
            train_losses.append(float(loss.detach().item()))
            self._metrics = {"dspark/loss": float(loss.detach().item())}
            return True

        def get_training_metrics(self):
            return dict(self._metrics)

        def _is_checkpoint_leader(self):
            return True

        def _get_pretrained_export_model(self):
            return self.model, ()

        def _get_pretrained_export_state_dict(self):
            return {
                k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
            }

        def _infer_pretrained_save_kwargs(self):
            return {"safe_serialization": False}

        def save_checkpoint(
            self, step: int, wait: bool = True, *, defer_completion: bool = False
        ):
            path = ckpt_dir / f"draft_step_{int(step)}"
            self.model.save_pretrained(
                str(path), state_dict=self._get_pretrained_export_state_dict()
            )
            meta: dict[str, object] = {
                "step": int(step),
                "complete": not defer_completion,
            }
            if seal_checkpoints:
                import torch.distributed.checkpoint as dcp

                opt_dir = path / "optimizer"
                opt_dir.mkdir(parents=True, exist_ok=True)
                dcp.save(
                    {"s": torch.tensor([int(step)])},
                    storage_writer=standalone_optimizer_storage_writer(opt_dir),
                    no_dist=True,
                )
                (opt_dir / "trainer_state.pt").write_bytes(b"t")
                meta["optimizer"] = {
                    "format": "torch_distributed_checkpoint",
                    "path": "optimizer",
                    "trainer_state_file": "trainer_state.pt",
                }
            (path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            if finalization_event is not None:
                self._standalone_finalization_event = finalization_event
            if not wait:
                fut: Future[None] = Future()
                fut.set_result(None)
                self._pending_full_checkpoint_future = fut
                return {"saved": True, "path": str(path), "reason": "scheduled"}
            return {"saved": True, "path": str(path), "reason": "saved"}

        async def cleanup_training(self, clear_data: bool = True):
            del clear_data

    cfg = OmegaConf.create(
        {
            "speco": {
                "draft_training": {"nnodes": 1, "nproc_per_node": 1, "scheduler": {}}
            },
            "trainer": {"logger": ["console"]},
            "actor_rollout_ref": {
                "model": {"path": None},
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DSPARK",
                        "model_path": (
                            str(resume_path) if resume_path is not None else None
                        ),
                        "checkpoint_path": str(ckpt_dir),
                        "training": {
                            "mode": "offline",
                            "max_steps": max_steps,
                            "save_interval_steps": save_interval,
                            "save_final_checkpoint": True,
                            "checkpoint_retention_keep_last": 2 if seal_checkpoints else 0,
                            "eval_interval_steps": eval_interval,
                            "eval_on_final_step": eval_on_final_step,
                            "eval_max_batches": eval_max_batches,
                            "save_best_checkpoint": save_best_checkpoint,
                            "best_metric_name": "val/loss",
                            "best_metric_mode": "min",
                            "batch_size_per_gpu": 2,
                            "seed": seed,
                            "feature_store": {
                                "type": "torch_shard",
                                "path": str(train_dir),
                                "shuffle": False,
                                "repeat": train_repeat,
                            },
                            **(
                                {
                                    "val_feature_store": {
                                        "type": "torch_shard",
                                        "path": str(val_dir),
                                        **(val_store_extra or {}),
                                    }
                                }
                                if val_dir is not None
                                else {}
                            ),
                        },
                    }
                },
            },
        }
    )

    if fail_val_close:
        orig_build = loop.build_validation_store_and_loader

        def _wrap_build(*args, **kwargs):
            store, loader = orig_build(*args, **kwargs)
            store.close = lambda: (_ for _ in ()).throw(OSError("val close failed"))
            return store, loader

        monkeypatch.setattr(loop, "build_validation_store_and_loader", _wrap_build)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    monkeypatch.setattr(loop, "_init_distributed", lambda: (0, 0, 1))
    monkeypatch.setattr(loop, "_configure_device", lambda _: None)
    monkeypatch.setattr(loop, "_build_training_device_mesh", lambda *a: None)
    monkeypatch.setattr(loop, "_build_backend", lambda _: backend)
    monkeypatch.setattr(loop, "DrafterBaseTrainer", _LoopTrainer)
    monkeypatch.setattr(loop, "_rewrite_standalone_block_runtime_config", lambda *a: None)
    summary = asyncio.run(loop._run_standalone_draft_training_async(cfg))
    return summary, model, train_losses, backend


def test_periodic_eval_rng_isolation_parity_and_disabled_noop(tmp_path, monkeypatch):
    train_dir = _write_feature_store(tmp_path / "train", 8)
    val_dir = _write_feature_store(tmp_path / "val", 4, value_scale=0.5)

    # Disabled default: strict no-op even with eval_on_final_step=True.
    summary_no_eval, model_no_eval, losses_no_eval, backend_no_eval = (
        _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=None,
            ckpt_dir=tmp_path / "ckpt_no_eval",
            eval_interval=0,
            eval_on_final_step=True,
            max_steps=4,
        )
    )
    assert "last_eval" not in summary_no_eval
    assert backend_no_eval.eval_calls == 0

    # Enabled periodic eval every 2 steps: bit-identical train losses and final weights.
    summary_eval, model_eval, losses_eval, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=tmp_path / "ckpt_eval",
        eval_interval=2,
        max_steps=4,
    )
    assert losses_eval == losses_no_eval
    for k in model_no_eval.state_dict():
        assert torch.equal(model_eval.state_dict()[k], model_no_eval.state_dict()[k])
    assert summary_eval["last_eval"]["val/tokens"] == pytest.approx(12.0)
    assert summary_eval["last_eval"]["val/valid"] == pytest.approx(1.0)
    assert "val/top1_acc" in summary_eval["last_eval"]
    assert "val/top5_acc" in summary_eval["last_eval"]
    assert "val/topk_acc" not in summary_eval["last_eval"]
    assert is_pretrained_drafter_checkpoint(tmp_path / "ckpt_eval" / "best")

    # Verify mode="max" and eval_max_batches cap.
    max_tracker = BestCheckpointTracker("val/top1_acc", "max")
    assert max_tracker.update({"val/top1_acc": 0.4}, step=2) is True
    assert max_tracker.update({"val/top1_acc": 0.4}, step=4) is False
    assert max_tracker.update({"val/top1_acc": 0.3}, step=6) is False
    assert max_tracker.update({"val/top1_acc": 0.7}, step=8) is True
    assert max_tracker.best_step == 8 and max_tracker.best_value == pytest.approx(0.7)

    eval_store = TorchShardFeatureStore(val_dir, read_only=True)
    try:
        capped_loader = DraftFeatureDataLoader(
            eval_store,
            DraftFeatureDataLoaderConfig(batch_size=2, shuffle=False, repeat=False),
        )
        capped_trainer = SimpleNamespace(
            model=model_eval,
            backend=_StochasticBackend(),
            runtime_device=torch.device("cpu"),
            batch_size=2,
            prepare_training_batch_from_samples=lambda samples, step=None: {
                "input_ids": torch.stack([s.input_ids for s in samples]),
                "loss_mask": torch.stack([s.loss_mask for s in samples]),
                "hidden_states": torch.stack([s.hidden_states for s in samples]),
            },
        )
        capped = evaluate_standalone_drafter(
            capped_trainer,
            capped_loader,
            step=3,
            device=torch.device("cpu"),
            max_batches=1,
        )
        assert capped["val/batches"] == pytest.approx(1.0)
        assert capped["val/tokens"] == pytest.approx(6.0)
    finally:
        eval_store.close()

    # Failure inside val_store.close() must NOT mask the original training exception.
    with pytest.raises(RuntimeError, match="injected training failure"):
        _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=val_dir,
            ckpt_dir=tmp_path / "ckpt_close_err",
            eval_interval=2,
            max_steps=4,
            fail_on_step=2,
            fail_val_close=True,
        )

    # Failure inside val_store.close() on a normal exit must still wait for
    # checkpoint finalization before surfacing the close error.
    import threading

    wait_called = {"waited": False}

    class _TrackedFinalizationEvent:
        def __init__(self):
            self._ev = threading.Event()

        def is_set(self):
            return self._ev.is_set()

        def wait(self, timeout=None):
            del timeout
            wait_called["waited"] = True
            self._ev.set()
            return True

    tracked_event = _TrackedFinalizationEvent()
    with pytest.raises(OSError, match="val close failed"):
        _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=val_dir,
            ckpt_dir=tmp_path / "ckpt_close_normal_err",
            eval_interval=2,
            max_steps=2,
            fail_val_close=True,
            finalization_event=tracked_event,
        )
    assert wait_called["waited"] is True
    assert tracked_event.is_set() is True


def test_final_step_eval_persists_before_save_interval_and_survives_resume(
    tmp_path, monkeypatch
):
    """P1-1 + P2-4 regression: save_interval divides max_steps, eval_interval does not."""
    train_dir = _write_feature_store(tmp_path / "train", 16)
    val_dir = _write_feature_store(tmp_path / "val", 2, value_scale=0.5)
    ckpt_dir = tmp_path / "ckpts"

    # Run 1: eval_interval=3, save_interval=4, max_steps=4, eval_on_final_step=True,
    # with integrity sealing enabled so standalone_integrity.json hashes standalone_resume.json.
    # Step 3 val/loss=0.40, step 4 final eval val/loss=0.10 MUST run BEFORE draft_step_4 save.
    summary1, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=3,
        save_interval=4,
        max_steps=4,
        eval_on_final_step=True,
        eval_losses=[0.40, 0.10],
        seal_checkpoints=True,
    )
    assert summary1["best_eval"]["best_step"] == 4
    assert summary1["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 4
    verify_standalone_checkpoint_integrity(ckpt_dir / "draft_step_4")
    _, resume_meta = load_standalone_resume(ckpt_dir / "draft_step_4", input_path=train_dir)
    assert resume_meta is not None
    assert resume_meta["eval_state"]["best_step"] == 4
    assert resume_meta["eval_state"]["best_value"] == pytest.approx(0.10)
    assert resume_meta["eval_state"]["config_fingerprint"]

    # Early dataset exhaustion (train_repeat=False, 8 samples = 4 batches, max_steps=10):
    # post-loop final eval runs after draft_step_4 is sealed, MUST NOT break sealed SHA-256
    # inventory, updates best/ to step 4, and resume reconciles with best/metadata.json.
    finite_train = _write_feature_store(tmp_path / "finite_train", 8)
    early_ckpt_dir = tmp_path / "early_ckpts"
    early_summary, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=finite_train,
        val_dir=val_dir,
        ckpt_dir=early_ckpt_dir,
        eval_interval=3,
        save_interval=4,
        max_steps=10,
        train_repeat=False,
        eval_on_final_step=True,
        eval_losses=[0.40, 0.10],
        seal_checkpoints=True,
    )
    assert early_summary["best_eval"]["best_step"] == 4
    assert get_drafter_checkpoint_step(early_ckpt_dir / "best") == 4
    verify_standalone_checkpoint_integrity(early_ckpt_dir / "draft_step_4")
    _, early_sidecar = load_standalone_resume(
        early_ckpt_dir / "draft_step_4", input_path=finite_train
    )
    assert early_sidecar is not None
    # Sealed sidecar stayed at step 3 (not rewritten), while best/metadata.json holds step 4.
    assert early_sidecar["eval_state"]["best_step"] == 3
    early_resume, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=finite_train,
        val_dir=val_dir,
        ckpt_dir=early_ckpt_dir,
        eval_interval=3,
        save_interval=4,
        max_steps=6,
        train_repeat=False,
        eval_on_final_step=True,
        resume_path=early_ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.30],
    )
    assert early_resume["best_eval"]["best_step"] == 4
    assert early_resume["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(early_ckpt_dir / "best") == 4

    # Run 2: resume from draft_step_4. Step 6 val/loss=0.30 is worse than 0.10 -> MUST NOT overwrite best/.
    summary2, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=3,
        save_interval=4,
        max_steps=6,
        eval_on_final_step=True,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.30],
    )
    assert summary2["best_eval"]["best_step"] == 4
    assert summary2["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 4

    # P2-4 Scenario A: sidecar has stale eval_state (step=3, val=0.40) while best/metadata.json
    # has newer step=4 (0.10) -> resume reconciles and preserves step=4 best/.
    resume_json_path = ckpt_dir / "draft_step_4" / "standalone_resume.json"
    stale_payload = json.loads(resume_json_path.read_text(encoding="utf-8"))
    stale_payload["eval_state"]["best_step"] = 3
    stale_payload["eval_state"]["best_value"] = 0.40
    resume_json_path.write_text(json.dumps(stale_payload), encoding="utf-8")

    summary3, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=3,
        save_interval=4,
        max_steps=6,
        eval_on_final_step=True,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.30],
    )
    assert summary3["best_eval"]["best_step"] == 4
    assert summary3["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 4

    # P2-4 Scenario B: legacy checkpoint with NO eval_state in sidecar -> initializes from best/metadata.json.
    legacy_payload = json.loads(resume_json_path.read_text(encoding="utf-8"))
    legacy_payload.pop("eval_state", None)
    resume_json_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    summary4, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=3,
        save_interval=4,
        max_steps=6,
        eval_on_final_step=True,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.30],
    )
    assert summary4["best_eval"]["best_step"] == 4
    assert summary4["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 4


def test_eval_state_config_fingerprint_mismatch_and_resume_round_trip(
    tmp_path, monkeypatch
):
    train_dir = _write_feature_store(tmp_path / "train", 16)
    val_dir = _write_feature_store(tmp_path / "val", 4, value_scale=0.5)
    ckpt_dir = tmp_path / "ckpts"

    # Run 1: full validation pass (eval_max_batches=0), best val/loss=0.10 at step 2.
    summary1, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=2,
        max_steps=2,
        eval_max_batches=0,
        eval_losses=[0.10],
    )
    fp1 = summary1["best_eval"]["config_fingerprint"]
    assert summary1["best_eval"]["best_step"] == 2
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 2

    # Run 2: resume from draft_step_2 with eval_max_batches=1 (different eval slice!).
    # Fingerprint mismatch ignores old 0.10 so step 4 (0.35) becomes the new baseline.
    summary2, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=2,
        max_steps=4,
        eval_max_batches=1,
        resume_path=ckpt_dir / "draft_step_2",
        initial_step=2,
        eval_losses=[0.35],
    )
    fp2 = summary2["best_eval"]["config_fingerprint"]
    assert fp2 != fp1
    assert summary2["best_eval"]["best_step"] == 4
    assert summary2["best_eval"]["best_value"] == pytest.approx(0.35)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 4

    # Appending to val_dir at the SAME path must also change the content fingerprint.
    val_cfg = parse_standalone_eval_config(
        {"eval_interval_steps": 2, "val_feature_store": {"path": str(val_dir)}}
    )
    assert val_cfg is not None
    fp_before = compute_eval_config_fingerprint(val_cfg, {"batch_size_per_gpu": 2})
    writer = TorchShardFeatureStore(val_dir, read_only=False)
    writer.write_many(
        [
            DraftFeatureSample(
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                loss_mask=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
                hidden_states=torch.full((4, 4), 9.0),
            )
        ]
    )
    writer.close()
    fp_after = compute_eval_config_fingerprint(val_cfg, {"batch_size_per_gpu": 2})
    assert fp_after != fp_before

    # standalone_resume eval_state round-trip with config_fingerprint.
    source = tmp_path / "train.jsonl"
    source.write_text('{"prompt":"q","response":"a"}\n', encoding="utf-8")
    ckpt = tmp_path / "draft_step_2_rt"
    state = {
        "metric_name": "val/top1_acc",
        "mode": "max",
        "best_value": 0.75,
        "best_step": 2,
        "config_fingerprint": fp_after,
    }
    save_standalone_resume(
        ckpt, [0, 1], optimizer_step=2, input_path=source, eval_state=state
    )
    _, meta = load_standalone_resume(ckpt, input_path=source)
    assert meta is not None and meta["eval_state"] == state

    with pytest.raises(ValueError, match="best_value"):
        save_standalone_resume(
            ckpt,
            [0, 1],
            optimizer_step=2,
            input_path=source,
            eval_state={**state, "best_value": float("nan")},
        )
    with pytest.raises(ValueError, match="config_fingerprint"):
        save_standalone_resume(
            ckpt,
            [0, 1],
            optimizer_step=2,
            input_path=source,
            eval_state={**state, "config_fingerprint": ""},
        )


def _gloo_real_store_eval_and_sync_worker(rank, port, val_dir_str, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        # Real TorchShardFeatureStore with 5 samples across 2 ranks -> truncated to
        # 2 samples/rank = 4 total; sample weights differ across ranks to verify exact
        # token-weighted all-reduce on real DraftFeatureDataLoader batches.
        eval_cfg = parse_standalone_eval_config(
            {
                "eval_interval_steps": 2,
                "eval_batch_size_per_gpu": 2,
                "val_feature_store": {"type": "torch_shard", "path": val_dir_str},
            }
        )
        assert eval_cfg is not None
        store, loader = build_validation_store_and_loader(
            eval_cfg, {"batch_size_per_gpu": 2}, rank=rank, world_size=2
        )
        try:

            class _RankBackend:
                def compute_loss(self, model, batch, pad_size):
                    del model, pad_size
                    mask = batch["loss_mask"].float()
                    tokens = mask.sum()
                    # Rank 0 sees 2 samples with 2 supervised tokens each (4 tokens, loss=8.0, top1=2, top5=4);
                    # Rank 1 sees 2 samples with 3 supervised tokens each (6 tokens, loss=12.0? -> make 17.0 so
                    # global loss = (8 + 17) / (4 + 6) = 2.50, global top1 = (2 + 6)/10 = 0.80, top5 = 10/10 = 1.0).
                    if rank == 0:
                        ploss = torch.tensor(8.0)
                        top1 = torch.tensor(2.0)
                    else:
                        ploss = torch.tensor(17.0)
                        top1 = torch.tensor(6.0)
                    return {
                        "total_local_vloss": torch.tensor(0.0),
                        "total_local_ploss": ploss,
                        "local_num_tokens": tokens,
                        "v_weight": 0.0,
                        "p_weight": 1.0,
                        "diagnostics": {
                            "top1_correct_count": top1,
                            "top5_correct_count": tokens,
                            "quality_token_count": tokens,
                        },
                    }

            trainer = SimpleNamespace(
                model=torch.nn.Linear(4, 4),
                backend=_RankBackend(),
                batch_size=2,
                prepare_training_batch_from_samples=lambda samples, step=None: {
                    "input_ids": torch.stack([s.input_ids for s in samples]),
                    "loss_mask": torch.stack([s.loss_mask for s in samples]),
                    "hidden_states": torch.stack([s.hidden_states for s in samples]),
                },
            )
            metrics = evaluate_standalone_drafter(
                trainer,
                loader,
                step=4,
                device=torch.device("cpu"),
                rank=rank,
                world_size=2,
            )

            # Verify sync_best_tracker_across_ranks broadcasts both populated and None states.
            fp = compute_eval_config_fingerprint(
                eval_cfg, {"batch_size_per_gpu": 2}, val_store=store
            )
            tracker = BestCheckpointTracker("val/loss", "min", config_fingerprint=fp)
            if rank == 0:
                tracker.update({"val/loss": 0.42}, step=4)
            sync_best_tracker_across_ranks(tracker, rank=rank, world_size=2)
            synced_populated = (tracker.best_step, tracker.best_value)

            # Also verify broadcasting None clears stale state on rank 1.
            if rank == 0:
                tracker.best_value = None
                tracker.best_step = None
            sync_best_tracker_across_ranks(tracker, rank=rank, world_size=2)
            synced_cleared = (tracker.best_step, tracker.best_value)

            results.put((rank, metrics, synced_populated, synced_cleared))
        finally:
            store.close()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
def test_distributed_real_store_eval_truncation_and_tracker_sync(tmp_path):
    # 5 samples total: rank 0 gets [0, 1] (2 supervised tokens each = 4),
    # rank 1 gets [2, 3] (3 supervised tokens each = 6); sample 4 is truncated cleanly.
    val_dir = tmp_path / "real_val_store"
    store = TorchShardFeatureStore(val_dir, read_only=False)
    samples = [
        DraftFeatureSample(
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            loss_mask=torch.tensor(
                [0.0, 0.0, 1.0, 1.0] if idx < 2 else [0.0, 1.0, 1.0, 1.0],
                dtype=torch.float32,
            ),
            hidden_states=torch.full((4, 4), float(idx + 1)),
        )
        for idx in range(5)
    ]
    store.write_many(samples)
    store.close()

    rows = collect_gloo_workers(
        _gloo_real_store_eval_and_sync_worker,
        lambda r, p, q: (r, p, str(val_dir), q),
        timeout=45,
    )
    for _, metrics, populated, cleared in rows:
        assert metrics["val/loss"] == pytest.approx(2.50)
        assert metrics["val/top1_acc"] == pytest.approx(0.80)
        assert metrics["val/top5_acc"] == pytest.approx(1.0)
        assert "val/topk_acc" not in metrics
        assert metrics["val/tokens"] == pytest.approx(10.0)
        assert metrics["val/batches"] == pytest.approx(2.0)
        assert metrics["val/valid"] == pytest.approx(1.0)
        assert populated[0] == 4 and populated[1] == pytest.approx(0.42)
        assert cleared == (None, None)


def _gloo_single_rank_fault_worker(rank, port, phase, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        model = _TinyPretrainedModel()
        model.train()
        model.frozen_norm.eval()

        class _FaultBackend:
            def compute_loss(self, model, batch, pad_size):
                del model, batch, pad_size
                if phase == "compute_loss" and rank == 1:
                    raise RuntimeError("rank1 compute_loss boom")
                return {
                    "total_local_vloss": torch.tensor(0.0),
                    "total_local_ploss": torch.tensor(1.0),
                    "local_num_tokens": torch.tensor(2.0),
                    "v_weight": 0.0,
                    "p_weight": 1.0,
                }

        def _prep(samples, step=None):
            del samples, step
            if phase == "prepare" and rank == 1:
                raise ValueError("rank1 prepare boom")
            return {"input_ids": torch.zeros(1, 2, dtype=torch.long)}

        trainer = SimpleNamespace(
            model=model,
            backend=_FaultBackend(),
            prepare_training_batch_from_samples=_prep,
        )

        class _Rank0FetchFaultIterable:
            def __iter__(self):
                if phase == "fetch" and rank == 0:
                    raise_once = True

                    def _gen():
                        if raise_once:
                            raise OSError("rank0 fetch boom")
                        yield [SimpleNamespace()]

                    return _gen()
                return iter([[SimpleNamespace()], [SimpleNamespace()]])

        raw_items = (
            _Rank0FetchFaultIterable()
            if phase == "fetch"
            else [[SimpleNamespace()], [SimpleNamespace()]]
        )
        err_msg = None
        cause_msg = None
        try:
            evaluate_standalone_drafter(
                trainer,
                raw_items,
                step=4,
                device=torch.device("cpu"),
                rank=rank,
                world_size=2,
            )
        except RuntimeError as exc:
            err_msg = str(exc)
            cause_msg = str(exc.__cause__) if exc.__cause__ is not None else None
        # Verify both ranks exited cleanly without hang and restored model modes.
        torch.distributed.barrier()
        results.put(
            (rank, err_msg, cause_msg, model.training, model.frozen_norm.training)
        )


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
@pytest.mark.parametrize("phase", ["compute_loss", "prepare", "fetch"])
def test_distributed_eval_single_rank_exception_does_not_hang(phase):
    rows = collect_gloo_workers(
        _gloo_single_rank_fault_worker,
        lambda r, p, q: (r, p, phase, q),
        timeout=45,
    )
    failing_rank = 0 if phase == "fetch" else 1
    for rank, err_msg, cause_msg, model_training, frozen_training in rows:
        assert err_msg is not None
        assert model_training is True
        assert frozen_training is False
        if rank == failing_rank:
            assert (
                cause_msg is not None
                and f"rank{failing_rank} {phase} boom" in cause_msg
            )


def _gloo_ep_best_checkpoint_worker(rank, port, ckpt_dir_str, inject_failure, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        model = _TinyPretrainedModel()
        torch.nn.init.constant_(model.proj.weight, 3.0 if inject_failure else 1.0)
        trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
        trainer.checkpoint_dir = ckpt_dir_str
        trainer.runtime_device = torch.device("cpu")
        trainer.model = model
        trainer.training_device_mesh = None
        trainer._pending_full_checkpoint_future = None
        trainer._is_checkpoint_leader = lambda: rank == 0
        trainer._is_ep_active = lambda: True
        trainer._checkpoint_process_group = lambda: torch.distributed.group.WORLD
        trainer._get_pretrained_export_model = lambda: (model, ())
        trainer._get_pretrained_export_state_dict = lambda: (
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if rank == 0
            else {}
        )
        trainer._infer_pretrained_save_kwargs = lambda: {"safe_serialization": False}
        trainer._copy_drafter_auxiliary_files = lambda _dir: None

        def _dump_slice(checkpoint_path):
            if inject_failure and rank == 1:
                raise OSError("injected EP rank1 slice write failure")
            out_dir = Path(checkpoint_path) / "ep_experts"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"rank_{rank}.pt"
            torch.save({"expert_rank": torch.tensor([rank])}, out_path)
            return str(out_path)

        trainer._dump_local_expert_slices = _dump_slice

        tracker = BestCheckpointTracker("val/loss", "min", config_fingerprint="ep-fp")
        tracker.update({"val/loss": 0.25 if inject_failure else 0.50}, step=4 if inject_failure else 2)

        error = None
        save_res = None
        try:
            save_res = save_best_standalone_checkpoint_across_ranks(
                trainer,
                4 if inject_failure else 2,
                device=torch.device("cpu"),
                tracker=tracker,
                val_metrics={"val/loss": 0.25 if inject_failure else 0.50},
            )
        except RuntimeError as exc:
            error = str(exc)
        torch.distributed.barrier()
        results.put((rank, save_res, error))


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
def test_distributed_ep_best_checkpoint_completeness_and_failure_sync(tmp_path):
    ckpt_dir = tmp_path / "ep_ckpts"
    # Success path: both ranks write ep_experts/rank_{0,1}.pt into shared staging dir.
    ok_rows = collect_gloo_workers(
        _gloo_ep_best_checkpoint_worker,
        lambda r, p, q: (r, p, str(ckpt_dir), False, q),
        timeout=45,
    )
    for _, save_res, error in ok_rows:
        assert error is None
        assert save_res is not None and save_res["saved"] is True

    best_dir = ckpt_dir / "best"
    assert (best_dir / "ep_experts" / "rank_0.pt").is_file()
    assert (best_dir / "ep_experts" / "rank_1.pt").is_file()
    meta = get_drafter_checkpoint_metadata(best_dir)
    assert meta["ep_experts"] == {"path": "ep_experts", "world_size": 2}
    assert is_pretrained_drafter_checkpoint(best_dir)

    # Failure path: rank 1 fails EP slice dump -> BOTH ranks raise cleanly without hang,
    # step 2 best/ remains intact, and no staging dir leaks.
    fail_rows = collect_gloo_workers(
        _gloo_ep_best_checkpoint_worker,
        lambda r, p, q: (r, p, str(ckpt_dir), True, q),
        timeout=45,
    )
    for _, save_res, error in fail_rows:
        assert save_res is None
        assert error is not None and "failed" in error
    assert get_drafter_checkpoint_step(best_dir) == 2
    assert is_pretrained_drafter_checkpoint(best_dir)
    assert not list(ckpt_dir.glob(".best.tmp.*"))

    # Deleting rank_1's EP slice must cause is_pretrained_drafter_checkpoint to return False.
    (best_dir / "ep_experts" / "rank_1.pt").unlink()
    assert not is_pretrained_drafter_checkpoint(best_dir)


def _gloo_config_and_multi_writer_worker(rank, port, val_dir_str, ckpt_dir_str, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        # 1) Mismatched save_best_checkpoint across ranks must fail fast on all ranks.
        training_cfg = {
            "eval_interval_steps": 2,
            "save_best_checkpoint": (rank == 0),
            "val_feature_store": {"type": "torch_shard", "path": val_dir_str},
            "batch_size_per_gpu": 2,
        }
        eval_cfg = parse_standalone_eval_config(training_cfg)
        cfg_err = None
        try:
            validate_standalone_eval_config_across_ranks(
                eval_cfg, training_cfg, rank=rank, device=torch.device("cpu")
            )
        except ValueError as exc:
            cfg_err = str(exc)

        # 2) Multiple checkpoint writers (e.g. replica-local leaders) must fail fast
        #    before creating or replacing best/.
        model = _TinyPretrainedModel()
        multi_writer_trainer = SimpleNamespace(
            checkpoint_dir=ckpt_dir_str,
            model=model,
            training_device_mesh=None,
            _is_checkpoint_leader=lambda: True,  # BOTH ranks claim leader!
            _get_pretrained_export_model=lambda: (model, ()),
            _get_pretrained_export_state_dict=lambda: model.state_dict(),
        )
        tracker = BestCheckpointTracker("val/loss", "min")
        tracker.update({"val/loss": 0.5}, step=2)
        writer_err = None
        try:
            save_best_standalone_checkpoint_across_ranks(
                multi_writer_trainer,
                2,
                device=torch.device("cpu"),
                tracker=tracker,
                val_metrics={"val/loss": 0.5},
            )
        except RuntimeError as exc:
            writer_err = str(exc)

        torch.distributed.barrier()
        results.put((rank, cfg_err, writer_err))


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
def test_distributed_eval_config_mismatch_and_multi_writer_fail_fast(tmp_path):
    val_dir = _write_feature_store(tmp_path / "val", 4)
    ckpt_dir = tmp_path / "ckpts"
    rows = collect_gloo_workers(
        _gloo_config_and_multi_writer_worker,
        lambda r, p, q: (r, p, str(val_dir), str(ckpt_dir), q),
        timeout=45,
    )
    for _, cfg_err, writer_err in rows:
        assert cfg_err is not None and "must agree across all ranks" in cfg_err
        assert writer_err is not None and "exactly one checkpoint writer" in writer_err
    assert not (ckpt_dir / "best").exists()


def _write_fake_best_dir(
    path: Path,
    *,
    step: int,
    weight_value: float,
    metric_value: float = 0.5,
    fingerprint: str = "fp-test",
    ep_world_size: int | None = None,
    ep_ranks_present: tuple[int, ...] | None = None,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "tiny"}), encoding="utf-8"
    )
    torch.save(
        {"proj.weight": torch.full((8, 4), float(weight_value))},
        path / "pytorch_model.bin",
    )
    meta: dict[str, object] = {
        "step": int(step),
        "format": "pretrained_drafter_checkpoint",
        "complete": True,
        "best_metric_name": "val/loss",
        "best_metric_mode": "min",
        "best_metric_value": float(metric_value),
        "eval_config_fingerprint": fingerprint,
    }
    if ep_world_size is not None:
        meta["ep_experts"] = {
            "path": "ep_experts",
            "world_size": int(ep_world_size),
        }
        ep_dir = path / "ep_experts"
        ep_dir.mkdir(parents=True, exist_ok=True)
        ranks = (
            range(ep_world_size)
            if ep_ranks_present is None
            else ep_ranks_present
        )
        for r in ranks:
            torch.save({"expert_rank": torch.tensor([r])}, ep_dir / f"rank_{r}.pt")
    (path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_recovery_promotes_complete_staging_checks_ep_corrupt_metadata_and_lease(
    tmp_path,
):
    # Case 1: best/ missing, .best.prev.* is step 2, .best.tmp.* is valid complete
    # step 4 -> recovery promotes step 4 to best/ and cleans step 2 prev.
    ckpt_a = tmp_path / "case_complete_tmp"
    prev_step2 = _write_fake_best_dir(
        ckpt_a / ".best.prev.step2", step=2, weight_value=2.0, metric_value=0.5
    )
    tmp_step4 = _write_fake_best_dir(
        ckpt_a / ".best.tmp.step4", step=4, weight_value=4.0, metric_value=0.2
    )
    rec_a = recover_best_checkpoint_directory(ckpt_a)
    assert rec_a["skipped"] is False
    assert rec_a["restored_from"] == str(tmp_step4)
    assert rec_a["cleaned_prev"] == [str(prev_step2)]
    assert rec_a["cleaned_tmp"] == []
    best_a = ckpt_a / "best"
    assert best_a.is_dir() and get_drafter_checkpoint_step(best_a) == 4
    loaded_a = torch.load(
        best_a / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert torch.all(loaded_a["proj.weight"] == 4.0)
    assert not list(ckpt_a.glob(".best.tmp.*"))
    assert not list(ckpt_a.glob(".best.prev.*"))

    # Case 2: incomplete EP staging (.best.tmp.* missing rank_1.pt) must be deleted
    # while valid step 2 .best.prev.* is restored.
    ckpt_b = tmp_path / "case_incomplete_ep_tmp"
    prev_b = _write_fake_best_dir(
        ckpt_b / ".best.prev.step2",
        step=2,
        weight_value=2.0,
        ep_world_size=2,
        ep_ranks_present=(0, 1),
    )
    tmp_b = _write_fake_best_dir(
        ckpt_b / ".best.tmp.step4_bad_ep",
        step=4,
        weight_value=4.0,
        ep_world_size=2,
        ep_ranks_present=(0,),
    )
    rec_b = recover_best_checkpoint_directory(ckpt_b)
    assert rec_b["restored_from"] == str(prev_b)
    assert rec_b["cleaned_tmp"] == [str(tmp_b)]
    assert get_drafter_checkpoint_step(ckpt_b / "best") == 2

    # Case 3: complete EP staging (.best.tmp.* has both rank_0.pt & rank_1.pt)
    # is promoted over older step 2 .best.prev.*.
    ckpt_c = tmp_path / "case_complete_ep_tmp"
    _write_fake_best_dir(
        ckpt_c / ".best.prev.step2",
        step=2,
        weight_value=2.0,
        ep_world_size=2,
        ep_ranks_present=(0, 1),
    )
    tmp_c = _write_fake_best_dir(
        ckpt_c / ".best.tmp.step4_ok_ep",
        step=4,
        weight_value=4.0,
        ep_world_size=2,
        ep_ranks_present=(0, 1),
    )
    rec_c = recover_best_checkpoint_directory(ckpt_c)
    assert rec_c["restored_from"] == str(tmp_c)
    assert get_drafter_checkpoint_step(ckpt_c / "best") == 4
    assert is_pretrained_drafter_checkpoint(ckpt_c / "best")

    # Case 4: corrupted best/metadata.json does NOT crash load/recovery helpers,
    # while is_pretrained_drafter_checkpoint preserves fail-closed semantics.
    ckpt_d = tmp_path / "case_corrupt_best_meta"
    corrupt_best = _write_fake_best_dir(
        ckpt_d / "best", step=4, weight_value=4.0, metric_value=0.1
    )
    (corrupt_best / "metadata.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(DrafterCheckpointMetadataError):
        is_pretrained_drafter_checkpoint(corrupt_best)
    assert load_best_checkpoint_eval_state(corrupt_best) is None

    prev_d = _write_fake_best_dir(
        ckpt_d / ".best.prev.step2", step=2, weight_value=2.0, metric_value=0.5
    )
    rec_d = recover_best_checkpoint_directory(ckpt_d)
    assert rec_d["restored_from"] == str(prev_d)
    assert get_drafter_checkpoint_step(ckpt_d / "best") == 2

    # Corrupted best/metadata.json with no backup still returns cleanly.
    (ckpt_d / "best" / "metadata.json").write_text("{corrupt json", encoding="utf-8")
    rec_d2 = recover_best_checkpoint_directory(ckpt_d)
    assert rec_d2["restored_from"] is None

    # Case 5: directory lease / ownership checks skip destructive recovery when
    # ownership is not held by the caller.
    ckpt_e = tmp_path / "case_lease"
    tmp_e = _write_fake_best_dir(
        ckpt_e / ".best.tmp.step4", step=4, weight_value=4.0
    )
    prev_e = _write_fake_best_dir(
        ckpt_e / ".best.prev.step2", step=2, weight_value=2.0
    )
    owner_lease = StandaloneCheckpointDirectoryLease(ckpt_e, "a" * 32)
    owner_lease.acquire()

    # Foreign run with no lease sees .standalone-checkpoint-owner and skips!
    rec_foreign = recover_best_checkpoint_directory(ckpt_e)
    assert rec_foreign["skipped"] is True
    assert rec_foreign["skip_reason"] == "foreign_owner_marker"
    assert tmp_e.is_dir() and prev_e.is_dir() and not (ckpt_e / "best").exists()

    # Mismatched token lease skips!
    wrong_token = StandaloneCheckpointDirectoryLease(ckpt_e, "b" * 32)
    rec_wrong_tok = recover_best_checkpoint_directory(
        ckpt_e, directory_lease=wrong_token
    )
    assert rec_wrong_tok["skipped"] is True
    assert rec_wrong_tok["skip_reason"] == "lease_verification_failed"
    assert tmp_e.is_dir() and prev_e.is_dir()

    # Lease pointing at a different directory skips!
    other_dir = tmp_path / "other_ckpt_dir"
    other_lease = StandaloneCheckpointDirectoryLease(other_dir, "c" * 32)
    other_lease.acquire()
    rec_wrong_dir = recover_best_checkpoint_directory(
        ckpt_e, directory_lease=other_lease
    )
    assert rec_wrong_dir["skipped"] is True
    assert rec_wrong_dir["skip_reason"] == "lease_directory_mismatch"
    assert tmp_e.is_dir() and prev_e.is_dir()
    other_lease.release()

    # Valid owner lease executes recovery cleanly!
    rec_owned = recover_best_checkpoint_directory(
        ckpt_e, directory_lease=owner_lease, require_lease=True
    )
    assert rec_owned["skipped"] is False
    assert rec_owned["restored_from"] == str(tmp_e)
    assert get_drafter_checkpoint_step(ckpt_e / "best") == 4
    owner_lease.release()

    # require_lease=True with no lease and no marker skips!
    ckpt_f = tmp_path / "case_require_lease"
    tmp_f = _write_fake_best_dir(
        ckpt_f / ".best.tmp.step4", step=4, weight_value=4.0
    )
    rec_req = recover_best_checkpoint_directory(ckpt_f, require_lease=True)
    assert rec_req["skipped"] is True
    assert rec_req["skip_reason"] == "lease_required"
    assert tmp_f.is_dir() and not (ckpt_f / "best").exists()


def test_artifact_first_resume_policy_and_corrupt_best_metadata_loop(
    tmp_path, monkeypatch, caplog
):
    train_dir = _write_feature_store(tmp_path / "train", 16)
    val_dir = _write_feature_store(tmp_path / "val", 2, value_scale=0.5)
    ckpt_dir = tmp_path / "ckpts"

    # Initial run: step 2 best/ = 0.50, step 4 saves draft_step_4 with eval_state.
    summary1, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=4,
        max_steps=4,
        eval_losses=[0.50, 0.60],
    )
    assert summary1["best_eval"]["best_step"] == 2
    assert summary1["best_eval"]["best_value"] == pytest.approx(0.50)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 2

    # Case (a): disk best/ is step 2 (0.50), sidecar claims better step 4 (0.10).
    # Artifact-first policy anchors tracker to disk 0.50@2 so next eval 0.30@6
    # DOES update best/ to step 6!
    resume_json = ckpt_dir / "draft_step_4" / "standalone_resume.json"
    payload = json.loads(resume_json.read_text(encoding="utf-8"))
    payload["eval_state"]["best_step"] = 4
    payload["eval_state"]["best_value"] = 0.10
    resume_json.write_text(json.dumps(payload), encoding="utf-8")

    with caplog.at_level("WARNING", logger="verl_speco.trainer.standalone_eval"):
        summary_a, _, _, _ = _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=val_dir,
            ckpt_dir=ckpt_dir,
            eval_interval=2,
            save_interval=0,
            max_steps=6,
            resume_path=ckpt_dir / "draft_step_4",
            initial_step=4,
            eval_losses=[0.30],
        )
    assert any(
        "best_artifact_present=True" in rec.message for rec in caplog.records
    )
    assert summary_a["best_eval"]["best_step"] == 6
    assert summary_a["best_eval"]["best_value"] == pytest.approx(0.30)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 6

    # Case (b): best/ is deleted while sidecar claims 0.10@4.
    # Artifact-first resets tracker to empty so next eval 0.30@6 recreates best/!
    shutil.rmtree(ckpt_dir / "best")
    assert not (ckpt_dir / "best").exists()
    caplog.clear()
    with caplog.at_level("WARNING", logger="verl_speco.trainer.standalone_eval"):
        summary_b, _, _, _ = _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=val_dir,
            ckpt_dir=ckpt_dir,
            eval_interval=2,
            save_interval=0,
            max_steps=6,
            resume_path=ckpt_dir / "draft_step_4",
            initial_step=4,
            eval_losses=[0.30],
        )
    assert any(
        "best_artifact_present=False" in rec.message for rec in caplog.records
    )
    assert summary_b["best_eval"]["best_step"] == 6
    assert summary_b["best_eval"]["best_value"] == pytest.approx(0.30)
    assert (ckpt_dir / "best").is_dir()
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 6

    # Case (c): best/metadata.json is corrupted JSON -> resume succeeds without
    # crashing, resets tracker, and recreates valid best/ on next eval!
    (ckpt_dir / "best" / "metadata.json").write_text("{broken", encoding="utf-8")
    summary_c, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=0,
        max_steps=6,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.30],
    )
    assert summary_c["best_eval"]["best_step"] == 6
    assert summary_c["best_eval"]["best_value"] == pytest.approx(0.30)
    assert is_pretrained_drafter_checkpoint(ckpt_dir / "best")

    # Case (d): save_best_checkpoint=False restores sidecar (0.10@4) when best/ is
    # missing and logs best_artifact_present=False (save_best_checkpoint=False).
    shutil.rmtree(ckpt_dir / "best")
    caplog.clear()
    with caplog.at_level("INFO", logger="verl_speco.trainer.standalone_eval"):
        summary_d, _, _, _ = _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=val_dir,
            ckpt_dir=ckpt_dir,
            eval_interval=2,
            save_interval=0,
            max_steps=6,
            save_best_checkpoint=False,
            resume_path=ckpt_dir / "draft_step_4",
            initial_step=4,
            eval_losses=[0.30],
        )
    assert any(
        "best_artifact_present=False (save_best_checkpoint=False)" in rec.message
        for rec in caplog.records
    )
    assert summary_d["best_eval"]["best_step"] == 4
    assert summary_d["best_eval"]["best_value"] == pytest.approx(0.10)
    assert not (ckpt_dir / "best").exists()

    # Direct unit test of restore_best_tracker_on_resume return contract.
    tracker = BestCheckpointTracker(
        "val/loss", "min", config_fingerprint="fp-direct"
    )
    res = restore_best_tracker_on_resume(
        tracker,
        sidecar_state={
            "metric_name": "val/loss",
            "mode": "min",
            "best_value": 0.1,
            "best_step": 4,
            "config_fingerprint": "fp-direct",
        },
        best_ckpt_dir=tmp_path / "nonexistent_best",
        save_best_checkpoint=True,
    )
    assert res == {"source": None, "best_artifact_present": False}
    assert tracker.best_value is None and tracker.best_step is None


def test_val_store_o1_fingerprint_and_startup_shard_and_filter_fail_fast(
    tmp_path, monkeypatch
):
    # Item #4 + #5: vllm_safetensors store with 200 manifest entries where ONLY
    # the first 2 .safetensors files exist on disk.
    st_dir = tmp_path / "vllm_st_val"
    st_dir.mkdir()
    (st_dir / "metadata.json").write_text(
        json.dumps({"format": "vllm_safetensors", "schema_version": 1}),
        encoding="utf-8",
    )
    manifest_lines = [
        json.dumps(
            {
                "path": f"hs_{idx:06d}.safetensors",
                "num_samples": 1,
                "num_tokens": 4,
                "sample": {"schema_version": 1, "algorithm": "EAGLE3", "metadata": {}},
            }
        )
        for idx in range(200)
    ]
    (st_dir / "manifest.jsonl").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8"
    )
    for idx in range(2):
        (st_dir / f"hs_{idx:06d}.safetensors").write_bytes(b"fake-safetensors")

    st_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {"type": "vllm_safetensors", "path": str(st_dir)},
        }
    )
    assert st_cfg is not None

    # Fingerprint must NOT stat any .safetensors shard files (O(1) manifest/meta).
    stat_targets: list[str] = []
    orig_os_stat = os.stat

    def _spy_os_stat(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)):
            stat_targets.append(os.fspath(path))
        return orig_os_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", _spy_os_stat)
    try:
        fp1 = compute_eval_config_fingerprint(st_cfg, {"batch_size_per_gpu": 2})
    finally:
        monkeypatch.setattr(os, "stat", orig_os_stat)
    assert not any(target.endswith(".safetensors") for target in stat_targets)

    # Bounded startup check succeeds for world_size=2 without touching shards 2..199.
    store, _ = build_validation_store_and_loader(
        st_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=2
    )
    store.close()

    # Missing initial shard (shard 2 needed when world_size=3) fails fast at startup!
    with pytest.raises(FileNotFoundError, match="hs_000002.safetensors"):
        build_validation_store_and_loader(
            st_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=3
        )

    # Zero-byte initial shard fails fast at startup!
    (st_dir / "hs_000001.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="empty \\(0 bytes\\)"):
        build_validation_store_and_loader(
            st_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=2
        )

    # Appending to manifest.jsonl changes the O(1) structural fingerprint.
    with (st_dir / "manifest.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "path": "hs_000200.safetensors",
                    "num_samples": 1,
                    "num_tokens": 4,
                    "sample": {"schema_version": 1, "algorithm": "EAGLE3"},
                }
            )
            + "\n"
        )
    fp2 = compute_eval_config_fingerprint(st_cfg, {"batch_size_per_gpu": 2})
    assert fp2 != fp1

    # torch_shard checks ALL referenced shards at startup (missing or 0-byte).
    ts_dir = tmp_path / "torch_shard_2shards"
    ts_writer = TorchShardFeatureStore(
        ts_dir, max_samples_per_shard=2, read_only=False
    )
    sample = DraftFeatureSample(
        input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        loss_mask=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
        hidden_states=torch.ones((4, 4)),
        metadata={"global_step": 1},
    )
    ts_writer.write_many([sample, sample, sample, sample])
    ts_writer.close()
    ts_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {"type": "torch_shard", "path": str(ts_dir)},
        }
    )
    assert ts_cfg is not None
    # Truncate second shard to 0 bytes -> fail fast.
    shard1 = ts_dir / "shard_000001.pt"
    saved_bytes = shard1.read_bytes()
    shard1.write_bytes(b"")
    with pytest.raises(ValueError, match="empty \\(0 bytes\\)"):
        build_validation_store_and_loader(
            ts_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
        )
    # Delete second shard -> fail fast.
    shard1.unlink()
    with pytest.raises(FileNotFoundError, match="shard_000001.pt"):
        build_validation_store_and_loader(
            ts_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
        )
    shard1.write_bytes(saved_bytes)

    # Empty-after-filter (min_supervised_tokens > sample's 3 supervised tokens)
    # passes startup manifest/shard check and fails fast on first eval!
    filt_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "torch_shard",
                "path": str(ts_dir),
                "min_supervised_tokens": 10,
            },
        }
    )
    assert filt_cfg is not None
    f_store, f_loader = build_validation_store_and_loader(
        filt_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
    )
    try:
        trainer = SimpleNamespace(
            model=_TinyPretrainedModel(),
            backend=_StochasticBackend(),
            runtime_device=torch.device("cpu"),
        )
        with pytest.raises(RuntimeError, match="no usable samples"):
            evaluate_standalone_drafter(
                trainer, f_loader, step=2, device=torch.device("cpu")
            )
    finally:
        f_store.close()

    # Empty-after-filter via step window (min_sample_step=100 on samples with
    # global_step=1) skips cleanly with a warning instead of aborting training.
    win_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "torch_shard",
                "path": str(ts_dir),
                "min_sample_step": 100,
            },
        }
    )
    assert win_cfg is not None
    w_store, w_loader = build_validation_store_and_loader(
        win_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
    )
    try:
        trainer = SimpleNamespace(
            model=_TinyPretrainedModel(),
            backend=_StochasticBackend(),
            runtime_device=torch.device("cpu"),
        )
        empty_window_metrics = evaluate_standalone_drafter(
            trainer, w_loader, step=2, device=torch.device("cpu")
        )
        assert empty_window_metrics == {}
    finally:
        w_store.close()

    # Step window combined with a non-step-window filter that drops ALL samples
    # before the window (kept_delta == 0) still fails fast with RuntimeError.
    bad_win_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "torch_shard",
                "path": str(ts_dir),
                "min_sample_step": 100,
                "min_supervised_tokens": 10,
            },
        }
    )
    assert bad_win_cfg is not None
    bw_store, bw_loader = build_validation_store_and_loader(
        bad_win_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
    )
    try:
        trainer = SimpleNamespace(
            model=_TinyPretrainedModel(),
            backend=_StochasticBackend(),
            runtime_device=torch.device("cpu"),
        )
        with pytest.raises(RuntimeError, match="0 usable validation tokens"):
            evaluate_standalone_drafter(
                trainer, bw_loader, step=2, device=torch.device("cpu")
            )
    finally:
        bw_store.close()


def _gloo_merged_collectives_and_empty_filter_worker(
    rank, port, val_dir_str, results
):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        import torch.distributed as dist

        class _SimpleBackend:
            def compute_loss(self, model, batch, pad_size):
                del model, batch, pad_size
                return {
                    "total_local_vloss": torch.tensor(0.0),
                    "total_local_ploss": torch.tensor(2.0),
                    "local_num_tokens": torch.tensor(4.0),
                    "v_weight": 0.0,
                    "p_weight": 1.0,
                }

        trainer = SimpleNamespace(
            model=_TinyPretrainedModel(),
            backend=_SimpleBackend(),
            prepare_training_batch_from_samples=lambda samples, step=None: {
                "input_ids": torch.zeros(len(samples), 4, dtype=torch.long)
            },
        )

        # 1) Exact collective count for 2 batches/rank: 1 (iter) + 2*2 (batches)
        #    + 1 (exhaustion) + 2 (stats + elapsed) = 8 all_reduce calls
        #    (proving fetch+prepare merged into 1 collective => 2/batch, not 3/batch).
        orig_all_reduce = dist.all_reduce
        call_count = {"n": 0}

        def _counting_all_reduce(*args, **kwargs):
            call_count["n"] += 1
            return orig_all_reduce(*args, **kwargs)

        dist.all_reduce = _counting_all_reduce
        try:
            two_batches = [[SimpleNamespace()], [SimpleNamespace()]]
            metrics_eq = evaluate_standalone_drafter(
                trainer,
                two_batches,
                step=2,
                device=torch.device("cpu"),
                rank=rank,
                world_size=2,
            )
            eq_collectives = call_count["n"]

            # 2) Asymmetric StopIteration: rank 0 has 1 batch, rank 1 has 2 batches.
            #    Single merged pre-compute all_reduce exits both ranks in lockstep!
            call_count["n"] = 0
            asym_batches = (
                [[SimpleNamespace()]]
                if rank == 0
                else [[SimpleNamespace()], [SimpleNamespace()]]
            )
            metrics_asym = evaluate_standalone_drafter(
                trainer,
                asym_batches,
                step=4,
                device=torch.device("cpu"),
                rank=rank,
                world_size=2,
            )
            asym_collectives = call_count["n"]
        finally:
            dist.all_reduce = orig_all_reduce

        # 3) Distributed empty-after-filter fails fast on BOTH ranks cleanly.
        filt_cfg = parse_standalone_eval_config(
            {
                "eval_interval_steps": 2,
                "val_feature_store": {
                    "type": "torch_shard",
                    "path": val_dir_str,
                    "min_supervised_tokens": 10,
                },
            }
        )
        assert filt_cfg is not None
        store, loader = build_validation_store_and_loader(
            filt_cfg, {"batch_size_per_gpu": 2}, rank=rank, world_size=2
        )
        filter_err = None
        try:
            evaluate_standalone_drafter(
                trainer,
                loader,
                step=6,
                device=torch.device("cpu"),
                rank=rank,
                world_size=2,
            )
        except RuntimeError as exc:
            filter_err = str(exc)
        finally:
            store.close()

        dist.barrier()
        results.put(
            (
                rank,
                metrics_eq,
                eq_collectives,
                metrics_asym,
                asym_collectives,
                filter_err,
            )
        )


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
def test_distributed_eval_merged_collectives_asymmetric_exhaustion_and_empty_filter(
    tmp_path,
):
    val_dir = _write_feature_store(tmp_path / "val_filter", 4)
    rows = collect_gloo_workers(
        _gloo_merged_collectives_and_empty_filter_worker,
        lambda r, p, q: (r, p, str(val_dir), q),
        timeout=45,
    )
    for (
        _,
        metrics_eq,
        eq_collectives,
        metrics_asym,
        asym_collectives,
        filter_err,
    ) in rows:
        assert metrics_eq["val/batches"] == pytest.approx(4.0)
        assert eq_collectives == 8
        assert metrics_asym["val/batches"] == pytest.approx(2.0)
        assert asym_collectives == 6
        assert filter_err is not None and "no usable samples" in filter_err


def _write_ordinary_step_checkpoint(path: Path, *, step: int, weight_value: float) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "tiny"}), encoding="utf-8"
    )
    torch.save(
        {"proj.weight": torch.full((8, 4), float(weight_value))},
        path / "pytorch_model.bin",
    )
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "step": int(step),
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_recovery_published_best_first_rejects_ordinary_ckpt_and_ep_symlinks(tmp_path):
    # (a) Valid published best/ + newer complete .best.tmp.* keeps published best/
    # and deletes the complete staging dir as stale (conservative policy).
    ckpt_a = tmp_path / "case_published_best_first"
    _write_fake_best_dir(
        ckpt_a / "best", step=2, weight_value=2.0, metric_value=0.50
    )
    newer_tmp = _write_fake_best_dir(
        ckpt_a / ".best.tmp.step6", step=6, weight_value=6.0, metric_value=0.10
    )
    rec_a = recover_best_checkpoint_directory(ckpt_a)
    assert rec_a["skipped"] is False
    assert rec_a["restored_from"] is None
    assert rec_a["cleaned_tmp"] == [str(newer_tmp)]
    assert get_drafter_checkpoint_step(ckpt_a / "best") == 2
    loaded_a = torch.load(
        ckpt_a / "best" / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert torch.all(loaded_a["proj.weight"] == 2.0)
    assert not list(ckpt_a.glob(".best.tmp.*"))

    # (d) Ordinary draft_step_* checkpoints lacking best_metric_* metadata placed in
    # .best.prev.* / .best.tmp.* are rejected by recovery in favor of genuine best/.
    ckpt_d1 = tmp_path / "case_ordinary_rejected_with_real_prev"
    real_prev = _write_fake_best_dir(
        ckpt_d1 / ".best.prev.real2", step=2, weight_value=2.0, metric_value=0.50
    )
    ord_tmp = _write_ordinary_step_checkpoint(
        ckpt_d1 / ".best.tmp.ordinary8", step=8, weight_value=8.0
    )
    ord_prev = _write_ordinary_step_checkpoint(
        ckpt_d1 / ".best.prev.ordinary6", step=6, weight_value=6.0
    )
    assert not _safe_is_complete_best_checkpoint(ord_tmp)
    assert not _safe_is_complete_best_checkpoint(ord_prev)
    assert _safe_is_complete_best_checkpoint(real_prev)
    rec_d1 = recover_best_checkpoint_directory(ckpt_d1)
    assert rec_d1["restored_from"] == str(real_prev)
    assert rec_d1["cleaned_tmp"] == [str(ord_tmp)]
    assert rec_d1["cleaned_prev"] == [str(ord_prev)]
    assert get_drafter_checkpoint_step(ckpt_d1 / "best") == 2

    ckpt_d2 = tmp_path / "case_ordinary_only"
    ord_tmp2 = _write_ordinary_step_checkpoint(
        ckpt_d2 / ".best.tmp.ordinary8", step=8, weight_value=8.0
    )
    ord_prev2 = _write_ordinary_step_checkpoint(
        ckpt_d2 / ".best.prev.ordinary6", step=6, weight_value=6.0
    )
    rec_d2 = recover_best_checkpoint_directory(ckpt_d2)
    assert rec_d2["restored_from"] is None
    assert not (ckpt_d2 / "best").exists()
    assert rec_d2["cleaned_tmp"] == [str(ord_tmp2)]
    assert rec_d2["cleaned_prev"] == [str(ord_prev2)]

    # EP symlink escape boundary checks inside _verify_ep_slices_complete():
    # 1) symlinked ep_experts/ dir escaping candidate root -> rejected.
    outside_ep_dir = tmp_path / "outside_ep_dir"
    outside_ep_dir.mkdir()
    for r in (0, 1):
        torch.save({"expert_rank": torch.tensor([r])}, outside_ep_dir / f"rank_{r}.pt")
    ckpt_sym_dir = tmp_path / "case_ep_symlink_dir"
    sym_dir_cand = _write_fake_best_dir(
        ckpt_sym_dir / ".best.tmp.symdir",
        step=4,
        weight_value=4.0,
        ep_world_size=2,
        ep_ranks_present=(0, 1),
    )
    shutil.rmtree(sym_dir_cand / "ep_experts")
    os.symlink(outside_ep_dir, sym_dir_cand / "ep_experts")
    assert not _safe_is_complete_best_checkpoint(sym_dir_cand)
    rec_sym_dir = recover_best_checkpoint_directory(ckpt_sym_dir)
    assert rec_sym_dir["restored_from"] is None
    assert not (ckpt_sym_dir / "best").exists()
    assert rec_sym_dir["cleaned_tmp"] == [str(sym_dir_cand)]

    # 2) symlinked ep_experts/rank_1.pt file escaping candidate root -> rejected.
    outside_slice = tmp_path / "outside_rank_1.pt"
    torch.save({"expert_rank": torch.tensor([1])}, outside_slice)
    ckpt_sym_file = tmp_path / "case_ep_symlink_file"
    sym_file_cand = _write_fake_best_dir(
        ckpt_sym_file / ".best.tmp.symfile",
        step=4,
        weight_value=4.0,
        ep_world_size=2,
        ep_ranks_present=(0, 1),
    )
    (sym_file_cand / "ep_experts" / "rank_1.pt").unlink()
    os.symlink(outside_slice, sym_file_cand / "ep_experts" / "rank_1.pt")
    assert not _safe_is_complete_best_checkpoint(sym_file_cand)
    rec_sym_file = recover_best_checkpoint_directory(ckpt_sym_file)
    assert rec_sym_file["restored_from"] is None
    assert not (ckpt_sym_file / "best").exists()
    assert rec_sym_file["cleaned_tmp"] == [str(sym_file_cand)]


def test_fresh_run_with_model_path_ignores_old_best_and_save_best_false_preserves_disk_best(
    tmp_path, monkeypatch, caplog
):
    train_dir = _write_feature_store(tmp_path / "train", 16)
    val_dir = _write_feature_store(tmp_path / "val", 2, value_scale=0.5)
    ckpt_dir = tmp_path / "ckpts"

    # Initial run establishes best/ at step 2 (val/loss=0.10) and saves draft_step_4.
    summary1, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=4,
        max_steps=4,
        eval_losses=[0.10, 0.25],
    )
    assert summary1["best_eval"]["best_step"] == 2
    assert summary1["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 2

    # (b) Fresh run starting from a pretrained model_path (no standalone_resume.json,
    # initial_step=0) reusing checkpoint_dir MUST NOT inherit old best (0.10@step_2).
    pretrained_init = tmp_path / "pretrained_drafter_init"
    pretrained_init.mkdir()
    init_model = _TinyPretrainedModel()
    init_model.save_pretrained(
        str(pretrained_init), state_dict=init_model.state_dict()
    )
    assert not (pretrained_init / "standalone_resume.json").exists()

    summary_fresh, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=0,
        max_steps=2,
        resume_path=pretrained_init,
        initial_step=0,
        eval_losses=[0.80],
    )
    assert summary_fresh["best_eval"]["best_step"] == 2
    assert summary_fresh["best_eval"]["best_value"] == pytest.approx(0.80)
    best_meta_fresh = get_drafter_checkpoint_metadata(ckpt_dir / "best")
    assert best_meta_fresh["best_metric_value"] == pytest.approx(0.80)

    # (h) save_best_checkpoint=False + existing best/ on disk: restores sidecar
    # state (0.40@step_4) and leaves existing disk best/ completely untouched both
    # when new eval is worse (0.50) and when new eval improves (0.05).
    resume_json = ckpt_dir / "draft_step_4" / "standalone_resume.json"
    sidecar_payload = json.loads(resume_json.read_text(encoding="utf-8"))
    sidecar_payload["eval_state"]["best_step"] = 4
    sidecar_payload["eval_state"]["best_value"] = 0.40
    resume_json.write_text(json.dumps(sidecar_payload), encoding="utf-8")

    best_dir = ckpt_dir / "best"
    disk_meta_before = (best_dir / "metadata.json").read_text(encoding="utf-8")
    disk_weights_before = (best_dir / "pytorch_model.bin").read_bytes()

    caplog.clear()
    with caplog.at_level("INFO", logger="verl_speco.trainer.standalone_eval"):
        summary_worse, _, _, _ = _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=val_dir,
            ckpt_dir=ckpt_dir,
            eval_interval=2,
            save_interval=0,
            max_steps=6,
            save_best_checkpoint=False,
            resume_path=ckpt_dir / "draft_step_4",
            initial_step=4,
            eval_losses=[0.50],
        )
    assert any(
        "best_artifact_present=False (save_best_checkpoint=False)" in rec.message
        for rec in caplog.records
    )
    assert summary_worse["best_eval"]["best_step"] == 4
    assert summary_worse["best_eval"]["best_value"] == pytest.approx(0.40)
    assert (best_dir / "metadata.json").read_text(encoding="utf-8") == disk_meta_before
    assert (best_dir / "pytorch_model.bin").read_bytes() == disk_weights_before

    summary_better, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=0,
        max_steps=6,
        save_best_checkpoint=False,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.05],
    )
    assert summary_better["best_eval"]["best_step"] == 6
    assert summary_better["best_eval"]["best_value"] == pytest.approx(0.05)
    assert best_dir.is_dir()
    assert (best_dir / "metadata.json").read_text(encoding="utf-8") == disk_meta_before
    assert (best_dir / "pytorch_model.bin").read_bytes() == disk_weights_before


def _gloo_restore_best_tracker_error_sync_worker(rank, port, best_dir_str, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        # 1) Success path: rank 0 restores disk best/ and syncs to rank 1.
        ok_tracker = BestCheckpointTracker(
            "val/loss", "min", config_fingerprint="fp-sync"
        )
        ok_res = restore_best_tracker_on_resume_across_ranks(
            ok_tracker,
            sidecar_state=None,
            best_ckpt_dir=best_dir_str,
            save_best_checkpoint=True,
            rank=rank,
            world_size=2,
            device=torch.device("cpu"),
        )
        ok_state = (ok_tracker.best_step, ok_tracker.best_value)

        # 1b) all_ranks_agree helper covers all True, all False, and mixed disagreement.
        agree_results = (
            all_ranks_agree(True, torch.device("cpu")),
            all_ranks_agree(False, torch.device("cpu")),
            all_ranks_agree(rank == 0, torch.device("cpu")),
        )

        # 2) Failure path: rank 0 raises inside restore_best_tracker_on_resume
        #    (malformed sidecar_state -> ValueError) -> rank 1 exits cleanly via
        #    all_ranks_true without hanging on broadcast_object_list.
        fail_tracker = BestCheckpointTracker(
            "val/loss", "min", config_fingerprint="fp-sync"
        )
        bad_sidecar = (
            {
                "metric_name": "val/loss",
                "mode": "min",
                "best_value": "not-a-float",
                "best_step": 4,
            }
            if rank == 0
            else None
        )
        err_msg = None
        cause_type = None
        try:
            restore_best_tracker_on_resume_across_ranks(
                fail_tracker,
                sidecar_state=bad_sidecar,
                best_ckpt_dir=best_dir_str,
                save_best_checkpoint=True,
                rank=rank,
                world_size=2,
                device=torch.device("cpu"),
            )
        except RuntimeError as exc:
            err_msg = str(exc)
            cause_type = (
                type(exc.__cause__).__name__ if exc.__cause__ is not None else None
            )

        # 3) Asymmetric should_restore (e.g., rank 1 missing sidecar at step 0)
        #    fails fast cleanly across all ranks without hanging on broadcast.
        asym_err = None
        try:
            restore_best_tracker_on_resume_across_ranks(
                BestCheckpointTracker("val/loss", "min", config_fingerprint="fp-sync"),
                sidecar_state=None,
                best_ckpt_dir=best_dir_str,
                save_best_checkpoint=True,
                rank=rank,
                world_size=2,
                device=torch.device("cpu"),
                should_restore=(rank == 0),
            )
        except RuntimeError as exc:
            asym_err = str(exc)

        # 4) Symmetric should_restore=False cleanly skips without restoring.
        skip_tracker = BestCheckpointTracker(
            "val/loss", "min", config_fingerprint="fp-sync"
        )
        skip_res = restore_best_tracker_on_resume_across_ranks(
            skip_tracker,
            sidecar_state=None,
            best_ckpt_dir=best_dir_str,
            save_best_checkpoint=True,
            rank=rank,
            world_size=2,
            device=torch.device("cpu"),
            should_restore=False,
        )

        torch.distributed.barrier()
        results.put(
            (
                rank,
                ok_state,
                ok_res,
                agree_results,
                err_msg,
                cause_type,
                asym_err,
                skip_res,
                skip_tracker.best_step,
            )
        )


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
def test_distributed_restore_best_tracker_rank0_error_does_not_hang(tmp_path):
    assert all_ranks_agree(True, torch.device("cpu")) is True
    assert all_ranks_agree(False, torch.device("cpu")) is True
    best_dir = _write_fake_best_dir(
        tmp_path / "best",
        step=4,
        weight_value=1.0,
        metric_value=0.25,
        fingerprint="fp-sync",
    )
    rows = collect_gloo_workers(
        _gloo_restore_best_tracker_error_sync_worker,
        lambda r, p, q: (r, p, str(best_dir), q),
        timeout=45,
    )
    for (
        rank,
        ok_state,
        ok_res,
        agree_results,
        err_msg,
        cause_type,
        asym_err,
        skip_res,
        skip_best_step,
    ) in rows:
        assert ok_state[0] == 4
        assert ok_state[1] == pytest.approx(0.25)
        assert ok_res == {
            "source": "disk_best",
            "best_artifact_present": True,
            "skipped": False,
        }
        assert agree_results == (True, True, False)
        assert err_msg is not None and "rank 0" in err_msg
        if rank == 0:
            assert cause_type == "ValueError"
        assert asym_err is not None and "Ranks disagreed" in asym_err
        assert skip_res == {
            "source": None,
            "best_artifact_present": False,
            "skipped": True,
        }
        assert skip_best_step is None


def test_vllm_safetensors_bounded_prefix_startup_and_non_rank0_tail_eval_error(
    tmp_path, monkeypatch
):
    pytest.importorskip("safetensors")
    st_dir = tmp_path / "vllm_st_tail"
    writer = VllmSafetensorsFeatureStore(st_dir, read_only=False)
    samples = [
        DraftFeatureSample(
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            loss_mask=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            hidden_states=torch.full((4, 4), float(idx + 1)),
            metadata={"global_step": idx + 1},
        )
        for idx in range(6)
    ]
    writer.write_many(samples)
    writer.close()

    # Delete tail shards 4 & 5 inside rank 1's contiguous slice (keys[3:6]) while
    # keeping the world_size=2 startup prefix (shards 0 & 1) intact.
    (st_dir / "hs_000004.safetensors").unlink()
    (st_dir / "hs_000005.safetensors").unlink()

    st_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "vllm_safetensors",
                "path": str(st_dir),
                "on_error": "raise",
            },
        }
    )
    assert st_cfg is not None

    # Bounded startup check only stats the initial world_size=2 prefix on both
    # rank 0 and rank 1 (tail shards 2..5 are not stat'd at startup).
    statted_shards: list[str] = []
    orig_os_stat = os.stat

    def _spy_stat(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)):
            p_str = os.fspath(path)
            if p_str.endswith(".safetensors"):
                statted_shards.append(Path(p_str).name)
        return orig_os_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", _spy_stat)
    try:
        store0, _ = build_validation_store_and_loader(
            st_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=2
        )
        store1, loader1 = build_validation_store_and_loader(
            st_cfg, {"batch_size_per_gpu": 2}, rank=1, world_size=2
        )
    finally:
        monkeypatch.setattr(os, "stat", orig_os_stat)
    store0.close()
    assert set(statted_shards) == {"hs_000000.safetensors", "hs_000001.safetensors"}

    # Missing tail shard in rank 1's slice surfaces cleanly at eval time!
    try:
        trainer = SimpleNamespace(
            model=_TinyPretrainedModel(),
            backend=_StochasticBackend(),
            prepare_training_batch_from_samples=lambda batch_samples, step=None: {
                "input_ids": torch.stack([s.input_ids for s in batch_samples]),
                "loss_mask": torch.stack([s.loss_mask for s in batch_samples]),
                "hidden_states": torch.stack([s.hidden_states for s in batch_samples]),
            },
        )
        with pytest.raises(RuntimeError, match="batch fetch failed"):
            evaluate_standalone_drafter(
                trainer,
                loader1,
                step=2,
                device=torch.device("cpu"),
                rank=1,
                world_size=2,
            )
    finally:
        store1.close()


def test_step_window_empty_early_eval_skips_cleanly_while_unfiltered_empty_fails(
    tmp_path, monkeypatch, caplog
):
    train_dir = _write_feature_store(tmp_path / "train", 16)
    val_dir = tmp_path / "val_window"
    val_writer = TorchShardFeatureStore(val_dir, read_only=False)
    val_writer.write_many(
        [
            DraftFeatureSample(
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                loss_mask=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
                hidden_states=torch.ones((4, 4)),
                metadata={"global_step": 1},
            )
            for _ in range(4)
        ]
    )
    val_writer.close()
    ckpt_dir = tmp_path / "ckpts_step_window"

    # 1) run_standalone_eval_step skips cleanly on empty step window without
    #    mutating tracker, logging metrics, or writing best/.
    win_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "torch_shard",
                "path": str(val_dir),
                "min_sample_step": 100,
            },
        }
    )
    assert win_cfg is not None
    w_store, w_loader = build_validation_store_and_loader(
        win_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
    )
    try:
        tracker = BestCheckpointTracker("val/loss", "min")
        assert tracker.update({"val/loss": 0.50}, step=1)
        logged: list[tuple[dict[str, float], int]] = []
        before_saved = {"called": False}
        trainer = SimpleNamespace(
            checkpoint_dir=str(ckpt_dir),
            model=_TinyPretrainedModel(),
            backend=_StochasticBackend(),
        )
        caplog.clear()
        with caplog.at_level("WARNING", logger="verl_speco.trainer.standalone_eval"):
            val_metrics, best_save = run_standalone_eval_step(
                trainer,
                w_loader,
                win_cfg,
                tracker,
                step=2,
                device=torch.device("cpu"),
                rank=0,
                world_size=1,
                log_metrics_fn=lambda m, s: logged.append((m, s)),
                before_best_save=lambda: before_saved.__setitem__("called", True),
                rewrite_runtime_config=lambda _t, _d: None,
                wait_previous=lambda _t: None,
            )
        assert val_metrics is None and best_save is None
        assert tracker.best_step == 1 and tracker.best_value == pytest.approx(0.50)
        assert logged == []
        assert before_saved["called"] is False
        assert not (ckpt_dir / "best").exists()
        assert any("step-window filter" in rec.message for rec in caplog.records)
    finally:
        w_store.close()

    # 2) Full training loop with min_sample_step=100 finishes cleanly without
    #    aborting training or creating best/.
    summary, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=0,
        max_steps=4,
        val_store_extra={"min_sample_step": 100},
    )
    assert summary["optimizer_steps_total"] == 4
    assert summary["successful_steps"] == 4
    assert summary["last_eval"] is None
    assert summary["best_eval"] is None
    assert not (ckpt_dir / "best").exists()

    # 3) Unfiltered empty eval iterable (no step window) still fails fast!
    trainer = SimpleNamespace(
        model=_TinyPretrainedModel(),
        backend=_StochasticBackend(),
    )
    with pytest.raises(RuntimeError, match="0 usable validation tokens"):
        evaluate_standalone_drafter(
            trainer,
            [],
            step=2,
            device=torch.device("cpu"),
        )


def test_r4_step_window_corrupt_shard_fails_fast_and_canonical_mode_and_max_step(
    tmp_path,
):
    # 1) Step-window + 1 readable shard outside window + 1 corrupt shard + on_error=skip:
    #    must NOT silently skip — shard read error delta triggers fail-fast RuntimeError.
    val_dir = tmp_path / "val_corrupt_win"
    writer = TorchShardFeatureStore(
        val_dir,
        max_samples_per_shard=2,
        read_only=False,
        metadata={"target_model_name_or_path": "unit-target"},
    )
    samples = [
        DraftFeatureSample(
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            loss_mask=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
            hidden_states=torch.full((4, 4), 0.5),
            metadata={"global_step": step_idx},
        )
        for step_idx in (1, 2, 3, 4)
    ]
    writer.write_many(samples)
    writer.close()
    shard1 = val_dir / "shard_000001.pt"
    assert shard1.exists()
    # Corrupt second shard with non-empty garbage bytes so startup stat passes.
    shard1.write_bytes(b"corrupt-non-empty-payload-bytes")

    corrupt_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "torch_shard",
                "path": str(val_dir),
                "min_sample_step": 100,
                "on_error": "skip",
            },
        }
    )
    assert corrupt_cfg is not None
    c_store, c_loader = build_validation_store_and_loader(
        corrupt_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
    )
    try:
        trainer = SimpleNamespace(
            model=_TinyPretrainedModel(),
            backend=_StochasticBackend(),
            runtime_device=torch.device("cpu"),
        )
        with pytest.raises(RuntimeError, match="shard read errors"):
            evaluate_standalone_drafter(
                trainer,
                c_loader,
                step=2,
                device=torch.device("cpu"),
            )
    finally:
        c_store.close()

    # 2) _safe_is_complete_best_checkpoint requires canonical best_metric_mode ("min"/"max").
    bad_upper = _write_fake_best_dir(
        tmp_path / ".best.tmp.upper", step=3, weight_value=1.0, metric_value=0.3
    )
    meta_upper = json.loads((bad_upper / "metadata.json").read_text(encoding="utf-8"))
    meta_upper["best_metric_mode"] = "MIN"
    (bad_upper / "metadata.json").write_text(
        json.dumps(meta_upper), encoding="utf-8"
    )
    assert not _safe_is_complete_best_checkpoint(bad_upper)

    bad_missing = _write_fake_best_dir(
        tmp_path / ".best.tmp.nomode", step=3, weight_value=1.0, metric_value=0.3
    )
    meta_missing = json.loads(
        (bad_missing / "metadata.json").read_text(encoding="utf-8")
    )
    meta_missing.pop("best_metric_mode", None)
    (bad_missing / "metadata.json").write_text(
        json.dumps(meta_missing), encoding="utf-8"
    )
    assert not _safe_is_complete_best_checkpoint(bad_missing)

    # 3) restore_best_tracker_on_resume separates sidecar consistency from
    #    rollback disk best/ preservation:
    #    - Sidecar best_step > sidecar_max_step (including at step 0) is rejected.
    #    - Structurally complete historical disk best/ (step 12 > resumed step 4)
    #      is preserved by default unless max_disk_best_step is explicitly capped.
    future_best = _write_fake_best_dir(
        tmp_path / "best_future",
        step=12,
        weight_value=1.0,
        metric_value=0.1,
        fingerprint="fp-max",
    )
    bad_sidecar = {
        "metric_name": "val/loss",
        "mode": "min",
        "best_value": 0.2,
        "best_step": 8,
        "config_fingerprint": "fp-max",
    }
    tr_sidecar = BestCheckpointTracker("val/loss", "min", config_fingerprint="fp-max")
    res_bad_sc = restore_best_tracker_on_resume(
        tr_sidecar,
        sidecar_state=bad_sidecar,
        best_ckpt_dir=None,
        save_best_checkpoint=False,
        sidecar_max_step=4,
    )
    assert res_bad_sc == {"source": None, "best_artifact_present": False}
    assert tr_sidecar.best_step is None and tr_sidecar.best_value is None

    # Step-0 sidecar validation: best_step > 0 rejected, best_step == 0 accepted.
    res_step0_bad = restore_best_tracker_on_resume(
        tr_sidecar,
        sidecar_state=bad_sidecar,
        best_ckpt_dir=None,
        save_best_checkpoint=False,
        sidecar_max_step=0,
    )
    assert res_step0_bad == {"source": None, "best_artifact_present": False}
    assert tr_sidecar.best_step is None
    res_step0_ok = restore_best_tracker_on_resume(
        tr_sidecar,
        sidecar_state={**bad_sidecar, "best_step": 0},
        best_ckpt_dir=None,
        save_best_checkpoint=False,
        sidecar_max_step=0,
    )
    assert res_step0_ok == {"source": "sidecar", "best_artifact_present": False}
    assert tr_sidecar.best_step == 0 and tr_sidecar.best_value == pytest.approx(0.2)

    # Default rollback resume preserves complete historical disk best/ (step 12 > 4).
    tr = BestCheckpointTracker("val/loss", "min", config_fingerprint="fp-max")
    res_preserved = restore_best_tracker_on_resume(
        tr,
        sidecar_state=bad_sidecar,
        best_ckpt_dir=future_best,
        save_best_checkpoint=True,
        sidecar_max_step=4,
    )
    assert res_preserved == {"source": "disk_best", "best_artifact_present": True}
    assert tr.best_step == 12 and tr.best_value == pytest.approx(0.1)

    # Explicit max_disk_best_step=4 caps/resets historical disk best/ if requested.
    res_capped = restore_best_tracker_on_resume(
        tr,
        sidecar_state=None,
        best_ckpt_dir=future_best,
        save_best_checkpoint=True,
        sidecar_max_step=4,
        max_disk_best_step=4,
    )
    assert res_capped == {"source": None, "best_artifact_present": False}
    assert tr.best_step is None and tr.best_value is None

    res_ok = restore_best_tracker_on_resume(
        tr,
        sidecar_state=None,
        best_ckpt_dir=future_best,
        save_best_checkpoint=True,
        sidecar_max_step=12,
        max_disk_best_step=12,
    )
    assert res_ok == {"source": "disk_best", "best_artifact_present": True}
    assert tr.best_step == 12 and tr.best_value == pytest.approx(0.1)


def test_r5_rollback_preserves_disk_best_partial_read_warning_and_restore_summary(
    tmp_path, monkeypatch, caplog
):
    train_dir = _write_feature_store(tmp_path / "train", 16)
    val_dir = _write_feature_store(tmp_path / "val", 2, value_scale=0.5)
    ckpt_dir = tmp_path / "ckpts_rollback"

    # 1) Initial run reaches step 8: saves draft_step_4 (val/loss=0.30) and updates
    #    best/ at step 8 (val/loss=0.10). Fresh run records restore status="skipped".
    summary1, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=4,
        save_interval=4,
        max_steps=8,
        eval_losses=[0.30, 0.10],
    )
    assert summary1["best_eval_restore"] == {
        "source": None,
        "best_artifact_present": False,
        "skipped": True,
        "status": "skipped",
    }
    assert summary1["best_eval"]["best_step"] == 8
    assert summary1["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 8
    best_weights_step8 = (ckpt_dir / "best" / "pytorch_model.bin").read_bytes()

    # 2) Rollback resume from draft_step_4 (step 4 < disk best step 8) with a worse
    #    eval (0.45@step_6): preserves historical best/ (0.10@step_8) and records
    #    restore status="disk_best" in summary and logs.
    caplog.clear()
    with caplog.at_level("INFO", logger="verl_speco.trainer"):
        summary_rb, _, _, _ = _run_loop_with_fake_trainer(
            monkeypatch,
            train_dir=train_dir,
            val_dir=val_dir,
            ckpt_dir=ckpt_dir,
            eval_interval=2,
            save_interval=0,
            max_steps=6,
            resume_path=ckpt_dir / "draft_step_4",
            initial_step=4,
            eval_losses=[0.45],
        )
    assert summary_rb["best_eval_restore"] == {
        "source": "disk_best",
        "best_artifact_present": True,
        "skipped": False,
        "status": "disk_best",
    }
    assert summary_rb["best_eval"]["best_step"] == 8
    assert summary_rb["best_eval"]["best_value"] == pytest.approx(0.10)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 8
    assert (ckpt_dir / "best" / "pytorch_model.bin").read_bytes() == best_weights_step8
    assert any(
        "preserving historical disk best artifact" in rec.message
        for rec in caplog.records
    )
    assert any(
        "best eval resume status=disk_best" in rec.message for rec in caplog.records
    )

    # 3) Resume with save_best_checkpoint=False records status="sidecar"; resume with
    #    save_best_checkpoint=True after removing best/ records status="fresh".
    summary_sc, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=0,
        max_steps=6,
        save_best_checkpoint=False,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.50],
    )
    assert summary_sc["best_eval_restore"] == {
        "source": "sidecar",
        "best_artifact_present": False,
        "skipped": False,
        "status": "sidecar",
    }
    assert summary_sc["best_eval"]["best_step"] == 4
    assert summary_sc["best_eval"]["best_value"] == pytest.approx(0.30)

    shutil.rmtree(ckpt_dir / "best")
    summary_fresh, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=0,
        max_steps=6,
        save_best_checkpoint=True,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.50],
    )
    assert summary_fresh["best_eval_restore"] == {
        "source": None,
        "best_artifact_present": False,
        "skipped": False,
        "status": "fresh",
    }
    assert summary_fresh["best_eval"]["best_step"] == 6
    assert summary_fresh["best_eval"]["best_value"] == pytest.approx(0.50)

    # 4) Partial tail shard read errors under on_error=skip emit an explicit warning
    #    even when earlier shards produce usable validation batches.
    partial_val = tmp_path / "val_partial_corrupt"
    p_writer = TorchShardFeatureStore(
        partial_val,
        max_samples_per_shard=2,
        read_only=False,
        metadata={"target_model_name_or_path": "unit-target"},
    )
    p_writer.write_many(
        [
            DraftFeatureSample(
                input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                loss_mask=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
                hidden_states=torch.full((4, 4), 0.5),
            )
            for _ in range(4)
        ]
    )
    p_writer.close()
    (partial_val / "shard_000001.pt").write_bytes(b"corrupt-tail-shard-payload")

    p_cfg = parse_standalone_eval_config(
        {
            "eval_interval_steps": 2,
            "val_feature_store": {
                "type": "torch_shard",
                "path": str(partial_val),
                "on_error": "skip",
            },
        }
    )
    assert p_cfg is not None
    p_store, p_loader = build_validation_store_and_loader(
        p_cfg, {"batch_size_per_gpu": 2}, rank=0, world_size=1
    )
    try:
        trainer = SimpleNamespace(
            model=_TinyPretrainedModel(),
            backend=_StochasticBackend(eval_losses=[0.25]),
            runtime_device=torch.device("cpu"),
            prepare_training_batch_from_samples=lambda batch_samples, step=None: {
                "input_ids": torch.stack([s.input_ids for s in batch_samples]),
                "loss_mask": torch.stack([s.loss_mask for s in batch_samples]),
                "hidden_states": torch.stack([s.hidden_states for s in batch_samples]),
            },
        )
        caplog.clear()
        with caplog.at_level("WARNING", logger="verl_speco.trainer.standalone_eval"):
            metrics = evaluate_standalone_drafter(
                trainer,
                p_loader,
                step=2,
                device=torch.device("cpu"),
            )
        assert metrics["val/batches"] == pytest.approx(1.0)
        assert metrics["val/loss"] == pytest.approx(0.25)
        assert any(
            "skipped 2 shard read error(s)" in rec.message
            and "on_error=raise" in rec.message
            for rec in caplog.records
        )
    finally:
        p_store.close()
