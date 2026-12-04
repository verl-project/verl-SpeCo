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
from concurrent.futures import Future
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from standalone_test_utils import collect_gloo_workers, gloo_process_group

torch = pytest.importorskip("torch")

from verl_speco.trainer import draft_training_loop as loop  # noqa: E402
from verl_speco.trainer.base_trainer import DrafterBaseTrainer  # noqa: E402
from verl_speco.trainer.checkpoint import (  # noqa: E402
    get_drafter_checkpoint_metadata,
    get_drafter_checkpoint_step,
    is_pretrained_drafter_checkpoint,
    retire_standalone_checkpoints,
    standalone_optimizer_storage_writer,
    write_standalone_integrity_manifest,
)
from verl_speco.trainer.feature_store import (  # noqa: E402
    DraftFeatureSample,
    TorchShardFeatureStore,
)
from verl_speco.trainer.standalone_eval import (  # noqa: E402
    BestCheckpointTracker,
    evaluate_standalone_drafter,
    isolated_eval_context,
    parse_standalone_eval_config,
    save_best_standalone_checkpoint_across_ranks,
)
from verl_speco.trainer.standalone_resume import (  # noqa: E402
    load_standalone_resume,
    save_standalone_resume,
)
from verl_speco.trainer.standalone_tracking import (  # noqa: E402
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
        (out / "config.json").write_text(json.dumps({"model_type": "tiny"}), encoding="utf-8")
        torch.save(state_dict if state_dict is not None else self.state_dict(), out / "pytorch_model.bin")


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
        noise = torch.rand_like(x) * 0.05 + float(random.random()) * 1e-3 + float(np.random.rand()) * 1e-3
        logits = model.proj(model.frozen_norm(x + noise))
        per_tok = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
        ).reshape_as(mask)
        num_tokens = mask.sum().clamp(min=0.0)
        if not model.training and self.eval_losses is not None:
            idx = min(self.eval_calls, len(self.eval_losses) - 1)
            self.eval_calls += 1
            loss_val = torch.tensor(self.eval_losses[idx], device=x.device, dtype=torch.float32) * num_tokens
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


def test_parse_eval_config_defaults_and_fail_fast(tmp_path):
    yaml_cfg = OmegaConf.load(
        Path(__file__).resolve().parents[2] / "verl_speco/config/draft_trainer.yaml"
    )
    training = yaml_cfg.actor_rollout_ref.rollout.drafter.training
    assert training.eval_interval_steps == 0
    assert training.best_metric_name == "val/loss"
    assert training.best_metric_mode == "min"
    assert parse_standalone_eval_config(training) is None

    with pytest.raises(ValueError, match="non-negative integer"):
        parse_standalone_eval_config({"eval_interval_steps": -1})
    with pytest.raises(ValueError, match="non-negative integer"):
        parse_standalone_eval_config({"eval_interval_steps": True})
    with pytest.raises(ValueError, match="val_feature_store.path"):
        parse_standalone_eval_config({"eval_interval_steps": 5})
    with pytest.raises(ValueError, match="val_feature_store.type"):
        parse_standalone_eval_config({
            "eval_interval_steps": 2,
            "val_feature_store": {"type": "ray_reference", "path": str(tmp_path)},
        })
    with pytest.raises(ValueError, match="best_metric_mode"):
        parse_standalone_eval_config({
            "eval_interval_steps": 2,
            "best_metric_mode": "invalid",
            "val_feature_store": {"path": str(tmp_path)},
        })

    parsed = parse_standalone_eval_config({
        "eval_interval_steps": 4,
        "feature_store": {"type": "ray_reference"},
        "val_feature_store": {"path": str(tmp_path)},
    })
    assert parsed is not None
    assert parsed.val_feature_store["type"] == "torch_shard"
    assert parsed.interval_steps == 4


def test_isolated_eval_context_restores_mode_and_rng_on_normal_and_error():
    model = _TinyPretrainedModel()
    model.train()
    model.frozen_norm.eval()
    device = torch.device("cpu")

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    ref_py, ref_np, ref_torch = random.getstate(), np.random.get_state(), torch.get_rng_state()

    with isolated_eval_context(model, device, eval_seed=999):
        assert not model.training and not model.proj.training and not model.frozen_norm.training
        assert not torch.is_grad_enabled()
        _ = (random.random(), np.random.rand(), torch.rand(4))

    assert model.training and model.proj.training and not model.frozen_norm.training
    assert random.getstate() == ref_py
    assert np.array_equal(np.random.get_state()[1], ref_np[1])
    assert torch.equal(torch.get_rng_state(), ref_torch)

    with pytest.raises(RuntimeError, match="eval boom"):
        with isolated_eval_context(model, device, eval_seed=777):
            assert not model.training
            _ = (random.random(), np.random.rand(), torch.rand(4))
            raise RuntimeError("eval boom")

    assert model.training and model.proj.training and not model.frozen_norm.training
    assert random.getstate() == ref_py
    assert torch.equal(torch.get_rng_state(), ref_torch)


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
        from verl_speco.trainer.draft_dataset import (
            DraftFeatureDataLoader,
            DraftFeatureDataLoaderConfig,
        )

        loader = DraftFeatureDataLoader(
            store, DraftFeatureDataLoaderConfig(batch_size=2, shuffle=False, repeat=False)
        )
        assert evaluate_standalone_drafter(trainer, loader, step=2, device=torch.device("cpu")) == {}
    finally:
        store.close()

    tracker = BestCheckpointTracker("val/loss", "min")
    assert tracker.update({"val/loss": 0.5}, step=2) is True
    assert tracker.update({"val/loss": float("nan")}, step=4) is False
    assert tracker.update({"val/loss": float("inf")}, step=6) is False
    assert tracker.update({"val/loss": float("-inf")}, step=8) is False
    assert tracker.update({"val/loss": 0.5}, step=10) is False  # tie does not overwrite
    assert tracker.best_value == pytest.approx(0.5) and tracker.best_step == 2
    assert _select_standalone_tracking_metrics({"dspark/loss": 0.4, "val/loss": float("nan"), "val/top1_acc": 0.7}) == {
        "dspark/loss": 0.4,
        "val/top1_acc": 0.7,
    }


def test_best_checkpoint_atomic_replace_failure_rollback_and_retention_survival(tmp_path, monkeypatch):
    ckpt_root = tmp_path / "ckpts"
    model = _TinyPretrainedModel()
    torch.nn.init.constant_(model.proj.weight, 1.0)
    trainer = SimpleNamespace(
        checkpoint_dir=str(ckpt_root),
        model=model,
        training_device_mesh=None,
        _is_checkpoint_leader=lambda: True,
        _get_pretrained_export_model=lambda: (model, ()),
        _get_pretrained_export_state_dict=lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        _infer_pretrained_save_kwargs=lambda: {"safe_serialization": False},
    )
    tracker = BestCheckpointTracker("val/loss", "min")
    assert tracker.update({"val/loss": 1.2}, step=2)
    res1 = save_best_standalone_checkpoint_across_ranks(
        trainer, 2, device=torch.device("cpu"), tracker=tracker, val_metrics={"val/loss": 1.2, "val/top1_acc": 0.4}
    )
    best_dir = Path(res1["path"])
    assert best_dir == ckpt_root / "best"
    assert is_pretrained_drafter_checkpoint(best_dir)
    assert get_drafter_checkpoint_step(best_dir) == 2
    assert get_drafter_checkpoint_metadata(best_dir)["best_metric_value"] == pytest.approx(1.2)

    # Failure mid-write on a newer best must preserve the existing best/ intact.
    torch.nn.init.constant_(model.proj.weight, 2.0)
    orig_save = model.save_pretrained
    monkeypatch.setattr(model, "save_pretrained", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(RuntimeError, match="Best standalone checkpoint save failed"):
        save_best_standalone_checkpoint_across_ranks(
            trainer, 4, device=torch.device("cpu"), tracker=tracker, val_metrics={"val/loss": 0.8}
        )
    loaded = torch.load(best_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    assert torch.all(loaded["proj.weight"] == 1.0)
    assert not list(ckpt_root.glob(".best.tmp.*"))

    # Succeed on step 4 -> replaces atomically.
    monkeypatch.setattr(model, "save_pretrained", orig_save)
    assert tracker.update({"val/loss": 0.8}, step=4)
    save_best_standalone_checkpoint_across_ranks(
        trainer, 4, device=torch.device("cpu"), tracker=tracker, val_metrics={"val/loss": 0.8}
    )
    loaded = torch.load(best_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    assert torch.all(loaded["proj.weight"] == 2.0)
    assert get_drafter_checkpoint_step(best_dir) == 4

    # Retention pruning old draft_step_* checkpoints MUST NOT delete best/.
    import torch.distributed.checkpoint as dcp

    run_id = "a" * 32
    for step in (1, 2, 3):
        step_dir = ckpt_root / f"draft_step_{step}"
        opt_dir = step_dir / "optimizer"
        opt_dir.mkdir(parents=True)
        (step_dir / "config.json").write_text("{}", encoding="utf-8")
        (step_dir / "pytorch_model.bin").write_bytes(b"w")
        dcp.save({"s": torch.tensor([step])}, storage_writer=standalone_optimizer_storage_writer(opt_dir), no_dist=True)
        (opt_dir / "trainer_state.pt").write_bytes(b"t")
        meta = {
            "step": step,
            "complete": False,
            "optimizer": {"format": "torch_distributed_checkpoint", "path": "optimizer", "trainer_state_file": "trainer_state.pt"},
        }
        (step_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        write_standalone_integrity_manifest(step_dir, run_id=run_id)
        meta["complete"] = True
        (step_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    retired = retire_standalone_checkpoints(ckpt_root, current_step=3, keep_last=2, protected_paths=(str(best_dir),), delete=True)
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
    resume_path: Path | None = None,
    eval_losses: list[float] | None = None,
    initial_step: int = 0,
    seed: int = 7,
):
    model = _TinyPretrainedModel()
    torch.manual_seed(seed)
    torch.nn.init.normal_(model.proj.weight, std=0.1)
    torch.nn.init.zeros_(model.proj.bias)
    if resume_path is not None and (resume_path / "pytorch_model.bin").is_file():
        model.load_state_dict(torch.load(resume_path / "pytorch_model.bin", map_location="cpu", weights_only=True))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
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
            self._ulysses_group_context = lambda: (
                __import__("contextlib").nullcontext()
            )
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
            return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        def _infer_pretrained_save_kwargs(self):
            return {"safe_serialization": False}

        def save_checkpoint(self, step: int, wait: bool = True, *, defer_completion: bool = False):
            path = ckpt_dir / f"draft_step_{int(step)}"
            self.model.save_pretrained(str(path), state_dict=self._get_pretrained_export_state_dict())
            (path / "metadata.json").write_text(
                json.dumps({"step": int(step), "complete": not defer_completion}),
                encoding="utf-8",
            )
            if not wait:
                fut: Future[None] = Future()
                fut.set_result(None)
                self._pending_full_checkpoint_future = fut
                return {"saved": True, "path": str(path), "reason": "scheduled"}
            return {"saved": True, "path": str(path), "reason": "saved"}

        async def cleanup_training(self, clear_data: bool = True):
            del clear_data

    cfg = OmegaConf.create({
        "speco": {"draft_training": {"nnodes": 1, "nproc_per_node": 1, "scheduler": {}}},
        "trainer": {"logger": ["console"]},
        "actor_rollout_ref": {
            "model": {"path": None},
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "DSPARK",
                    "model_path": str(resume_path) if resume_path is not None else None,
                    "checkpoint_path": str(ckpt_dir),
                    "training": {
                        "mode": "offline",
                        "max_steps": max_steps,
                        "save_interval_steps": save_interval,
                        "save_final_checkpoint": True,
                        "eval_interval_steps": eval_interval,
                        "eval_on_final_step": False,
                        "save_best_checkpoint": True,
                        "best_metric_name": "val/loss",
                        "best_metric_mode": "min",
                        "batch_size_per_gpu": 2,
                        "seed": seed,
                        "feature_store": {"type": "torch_shard", "path": str(train_dir), "shuffle": False, "repeat": True},
                        **(
                            {"val_feature_store": {"type": "torch_shard", "path": str(val_dir)}}
                            if val_dir is not None
                            else {}
                        ),
                    },
                }
            },
        },
    })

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

    # Disabled default: strict no-op, never opens val store or emits eval keys.
    summary_no_eval, model_no_eval, losses_no_eval, backend_no_eval = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=None,
        ckpt_dir=tmp_path / "ckpt_no_eval",
        eval_interval=0,
        max_steps=4,
    )
    assert "last_eval" not in summary_no_eval
    assert backend_no_eval.eval_calls == 0

    # Enabled periodic eval every 2 steps: bit-identical train losses and final weights!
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
    assert "val/top1_acc" in summary_eval["last_eval"]
    assert "val/topk_acc" in summary_eval["last_eval"]
    assert is_pretrained_drafter_checkpoint(tmp_path / "ckpt_eval" / "best")

    # Also verify eval_on_final_step, eval_max_batches cap, and mode="max".
    max_tracker = BestCheckpointTracker("val/top1_acc", "max")
    assert max_tracker.update({"val/top1_acc": 0.4}, step=2) is True
    assert max_tracker.update({"val/top1_acc": 0.4}, step=4) is False
    assert max_tracker.update({"val/top1_acc": 0.3}, step=6) is False
    assert max_tracker.update({"val/top1_acc": 0.7}, step=8) is True
    assert max_tracker.best_step == 8 and max_tracker.best_value == pytest.approx(0.7)

    eval_store = TorchShardFeatureStore(val_dir, read_only=True)
    try:
        from verl_speco.trainer.draft_dataset import (
            DraftFeatureDataLoader,
            DraftFeatureDataLoaderConfig,
        )

        capped_loader = DraftFeatureDataLoader(
            eval_store, DraftFeatureDataLoaderConfig(batch_size=2, shuffle=False, repeat=False)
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
            capped_trainer, capped_loader, step=3, device=torch.device("cpu"), max_batches=1
        )
        assert capped["val/batches"] == pytest.approx(1.0)
        assert capped["val/tokens"] == pytest.approx(6.0)
    finally:
        eval_store.close()


def test_resume_preserves_best_metric_and_guards_best_checkpoint(tmp_path, monkeypatch):
    train_dir = _write_feature_store(tmp_path / "train", 16)
    val_dir = _write_feature_store(tmp_path / "val", 2, value_scale=0.5)
    ckpt_dir = tmp_path / "ckpts"

    # Run 1: step 2 has val/loss=0.40 (new best -> saved), step 4 has worse val/loss=0.90 (kept step 2).
    summary1, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=2,
        max_steps=4,
        eval_losses=[0.40, 0.90],
    )
    assert summary1["best_eval"] == {
        "metric_name": "val/loss",
        "mode": "min",
        "best_value": pytest.approx(0.40),
        "best_step": 2,
    }
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 2
    _, resume_meta = load_standalone_resume(ckpt_dir / "draft_step_4", input_path=train_dir)
    assert resume_meta is not None and resume_meta["eval_state"]["best_step"] == 2
    assert resume_meta["eval_state"]["best_value"] == pytest.approx(0.40)

    # Run 2: resume from step 4. Step 6 has val/loss=0.60 (worse than 0.40 -> MUST NOT overwrite best/);
    # step 8 has val/loss=0.15 (better than 0.40 -> MUST update best/ to step 8).
    summary2, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=2,
        max_steps=6,
        resume_path=ckpt_dir / "draft_step_4",
        initial_step=4,
        eval_losses=[0.60],
    )
    assert summary2["best_eval"]["best_step"] == 2
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 2

    summary3, _, _, _ = _run_loop_with_fake_trainer(
        monkeypatch,
        train_dir=train_dir,
        val_dir=val_dir,
        ckpt_dir=ckpt_dir,
        eval_interval=2,
        save_interval=2,
        max_steps=8,
        resume_path=ckpt_dir / "draft_step_6",
        initial_step=6,
        eval_losses=[0.15],
    )
    assert summary3["best_eval"]["best_step"] == 8
    assert summary3["best_eval"]["best_value"] == pytest.approx(0.15)
    assert get_drafter_checkpoint_step(ckpt_dir / "best") == 8


def test_standalone_resume_eval_state_round_trip(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text('{"prompt":"q","response":"a"}\n', encoding="utf-8")
    ckpt = tmp_path / "draft_step_2"
    state = {"metric_name": "val/top1_acc", "mode": "max", "best_value": 0.75, "best_step": 2}
    save_standalone_resume(ckpt, [0, 1], optimizer_step=2, input_path=source, eval_state=state)
    _, meta = load_standalone_resume(ckpt, input_path=source)
    assert meta is not None and meta["eval_state"] == state

    with pytest.raises(ValueError, match="best_value"):
        save_standalone_resume(
            ckpt, [0, 1], optimizer_step=2, input_path=source,
            eval_state={**state, "best_value": float("nan")},
        )


def _gloo_eval_worker(rank, port, results):
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=20):
        # Unequal token weights across ranks: rank 0 has 2 tokens (loss_sum=4.0, top1=1, top5=2),
        # rank 1 has 6 tokens (loss_sum=6.0, top1=5, top5=6) => exact global loss = 10/8 = 1.25.
        class _RankBackend:
            def compute_loss(self, model, batch, pad_size):
                del model, batch, pad_size
                if rank == 0:
                    return {
                        "total_local_vloss": torch.tensor(0.0),
                        "total_local_ploss": torch.tensor(4.0),
                        "local_num_tokens": torch.tensor(2.0),
                        "v_weight": 0.0,
                        "p_weight": 1.0,
                        "diagnostics": {
                            "top1_correct_count": torch.tensor(1.0),
                            "top5_correct_count": torch.tensor(2.0),
                            "quality_token_count": torch.tensor(2.0),
                        },
                    }
                return {
                    "total_local_vloss": torch.tensor(0.0),
                    "total_local_ploss": torch.tensor(6.0),
                    "local_num_tokens": torch.tensor(6.0),
                    "v_weight": 0.0,
                    "p_weight": 1.0,
                    "diagnostics": {
                        "top1_correct_count": torch.tensor(5.0),
                        "top5_correct_count": torch.tensor(6.0),
                        "quality_token_count": torch.tensor(6.0),
                    },
                }

        trainer = SimpleNamespace(model=torch.nn.Linear(2, 2), backend=_RankBackend())
        metrics = evaluate_standalone_drafter(
            trainer,
            [{"input_ids": torch.zeros(1, 2, dtype=torch.long)}],
            step=4,
            device=torch.device("cpu"),
            rank=rank,
            world_size=2,
        )
        results.put((rank, metrics))


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is unavailable")
def test_distributed_eval_token_weighted_all_reduce():
    rows = collect_gloo_workers(_gloo_eval_worker, lambda r, p, q: (r, p, q), timeout=30)
    for _, metrics in rows:
        assert metrics["val/loss"] == pytest.approx(1.25)
        assert metrics["val/top1_acc"] == pytest.approx(0.75)
        assert metrics["val/topk_acc"] == pytest.approx(1.0)
        assert metrics["val/tokens"] == pytest.approx(8.0)
        assert metrics["val/batches"] == pytest.approx(2.0)
