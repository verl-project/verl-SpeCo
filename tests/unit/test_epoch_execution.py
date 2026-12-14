# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""CPU orchestration with real files, packing, optimizer, LR and resume sidecars."""

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from test_standalone_batch_prepare import _contract, _sample

from verl_speco.data.prepare import prepare_data
from verl_speco.trainer.epoch_batch_loader import EpochBatchLoader
from verl_speco.trainer.epoch_executor import run_prepared_epoch_training
from verl_speco.trainer.standalone_resume import save_standalone_resume


@pytest.mark.parametrize("mode", ["online"])
def test_epoch_resume_matches_continuous_optimizer_and_lr(tmp_path, monkeypatch, mode):
    from verl_speco import checkpoint_tensor
    from verl_speco.producer import target_config

    revision = "target-checkpoint-v1-sha256-" + "a" * 64
    contract = replace(_contract(), target_model_revision=revision)
    marker = {"format": "standalone_raw_hidden", "schema_version": 1}
    rows = []
    for i, n in enumerate((5, 7, 3)):
        tag, _ = _sample(tmp_path, contract, length=n, index=i)
        rows.append(
            {
                **marker,
                "sample_id": str(i),
                "path": Path(tag["hidden_states_path"]).name,
                "sequence_length": n,
                "num_tokens": n - 1,
                "request": tag["request"],
                "feature_contract": tag["feature_contract"],
            }
        )
    (tmp_path / "metadata.json").write_text(json.dumps(marker))
    (tmp_path / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    prepared = tmp_path / "prepared"
    source = tmp_path
    if mode == "online":
        from safetensors.torch import save_file
        from test_prepare_data_tool import CharacterTokenizer
        from transformers import AutoTokenizer

        from verl_speco.producer import vllm_feature_client

        source = tmp_path / "responses.jsonl"
        source.write_text(
            "".join(
                json.dumps({"prompt": "A", "response": "B" * (n - 1)}) + "\n"
                for n in (5, 7, 3)
            )
        )
        tokenizer = CharacterTokenizer()
        prepare_data(source, prepared, mode="online", tokenizer=tokenizer)
        monkeypatch.setattr(
            AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer
        )

        def no_retokenize(*args, **kwargs):
            raise AssertionError("Training must consume prepared token requests")

        monkeypatch.setattr(CharacterTokenizer, "__call__", no_retokenize)
        counter = [0]

        class Pool:
            def __init__(self, *args, hidden_states_store, **kwargs):
                self.hidden_states_store = hidden_states_store

            async def start(self):
                pass

            async def prefill_reference(self, request):
                n = len(request.prompt_token_ids)
                path = tmp_path / f"online_{counter[0]}.safetensors"
                counter[0] += 1
                save_file(
                    {
                        "token_ids": torch.tensor(request.prompt_token_ids),
                        "hidden_states": torch.arange(n * 6).reshape(n, 3, 2).float(),
                    },
                    path,
                )
                return vllm_feature_client.VllmResponse(
                    str(path), "test", store=self.hidden_states_store
                )

            async def close(self):
                self.hidden_states_store.close()

        monkeypatch.setattr(vllm_feature_client, "VllmFeatureClientPool", Pool)
    else:
        prepare_data(tmp_path, prepared)
    monkeypatch.setattr(
        checkpoint_tensor, "resolve_checkpoint_path", lambda _: tmp_path
    )
    monkeypatch.setattr(checkpoint_tensor, "checkpoint_fingerprint", lambda _: revision)
    monkeypatch.setattr(target_config, "resolve_local_num_hidden_layers", lambda _: 4)
    monkeypatch.setitem(
        sys.modules,
        "verl_speco.standalone_tq_training_launcher",
        SimpleNamespace(_saved_hidden_tokenizer_fingerprint=lambda _: "tokens"),
    )
    original_prepare = EpochBatchLoader.prepare_batch

    def cpu_prepare(self, *args, **kwargs):
        kwargs["pin_memory"] = False
        return original_prepare(self, *args, **kwargs)

    monkeypatch.setattr(EpochBatchLoader, "prepare_batch", cpu_prepare)

    class Trainer:
        runtime_device = "cpu"
        model_config = SimpleNamespace(block_size=4)

        def __init__(self):
            self.drafter_train_config = {}
            self.weight = torch.nn.Parameter(torch.tensor(0.1))
            self.optimizer = torch.optim.SGD([self.weight], lr=0.01, momentum=0.9)
            self.optimizer_steps_total = 0
            self._standalone_training_plan = {}
            self.backend = SimpleNamespace(
                model_type="dspark", setup_scheduler=self.setup_scheduler
            )
            self.lr_scheduler = self.setup_scheduler(self.optimizer, {"step": 6})

        @staticmethod
        def setup_scheduler(optimizer, config):
            return torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: 1 - step / (config["step"] + 1)
            )

        def reset_training_metrics(self):
            pass

    async def train(trainer, batch, step, **kwargs):
        assert step == trainer.optimizer_steps_total
        trainer.optimizer.zero_grad()
        per_token = (
            trainer.weight * batch["hidden_states"].float().mean(-1)
            - batch["input_ids"]
        ).square()
        loss = (per_token * batch["loss_mask"]).sum() / batch["loss_mask"].sum()
        loss.backward()
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
        trainer.optimizer_steps_total += 1
        return True

    active = {"directory": tmp_path / "continuous", "interrupt": False}

    def save(trainer, step, **kwargs):
        path = active["directory"] / str(step)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "weight": trainer.weight.detach(),
                "optimizer": trainer.optimizer.state_dict(),
                "lr": trainer.lr_scheduler.state_dict(),
                "step": step,
            },
            path / "state.pt",
        )
        save_standalone_resume(
            path,
            [],
            optimizer_step=step,
            input_path=kwargs["input_path"],
            data_progress=kwargs["data_progress"],
            training_plan=trainer._standalone_training_plan,
        )
        if active["interrupt"] and step == 2:
            raise RuntimeError("simulated interruption after checkpoint commit")

    monkeypatch.setitem(
        sys.modules,
        "verl_speco.trainer.draft_training_loop",
        SimpleNamespace(
            _all_ranks_true=lambda value, device: value,
            _reference_training_step_across_ranks=train,
            _save_standalone_checkpoint_across_ranks=save,
            _standalone_resume_enabled=lambda cfg: True,
            _standalone_training_layer_ids=lambda *args: [0, 1],
            _standalone_rng_identity=lambda *args: {},
            _validate_resume_training_plan=lambda metadata, step, plan: (
                None
                if metadata["training_plan"] == plan
                else (_ for _ in ()).throw(ValueError("recipe changed"))
            ),
            _require_matching_rank_records=lambda *args: None,
            _seed_standalone_step=lambda seed, step, rank: torch.manual_seed(
                seed + step
            ),
        ),
    )
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": "target"},
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DSPARK",
                        "model_path": "fresh",
                        "training": {
                            "prepared_metadata": str(prepared),
                            "feature_store": {"path": str(source)},
                            "save_interval_steps": 1,
                            "save_final_checkpoint": True,
                        },
                    }
                },
            }
        }
    )
    from verl_speco.data.epoch_batching import EpochBatchConfig

    epochs = EpochBatchConfig(2, 8, seed=42)
    continuous = Trainer()
    result = asyncio.run(
        run_prepared_epoch_training(config, continuous, epochs, rank=0, world_size=1)
    )
    assert result["epochs_completed"] == 2
    active.update(directory=tmp_path / "interrupted", interrupt=True)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        asyncio.run(
            run_prepared_epoch_training(config, Trainer(), epochs, rank=0, world_size=1)
        )
    checkpoint = active["directory"] / "2"
    state = torch.load(checkpoint / "state.pt", weights_only=True)
    resumed = Trainer()
    resumed.weight.data.copy_(state["weight"])
    resumed.optimizer.load_state_dict(state["optimizer"])
    resumed.lr_scheduler.load_state_dict(state["lr"])
    resumed.optimizer_steps_total = state["step"]
    config.actor_rollout_ref.rollout.drafter.model_path = str(checkpoint)
    active["interrupt"] = False
    config.actor_rollout_ref.rollout.drafter.training.prepare_token_config = {
        "max_sequence_length": 1, "min_supervised_tokens": 999
    }
    result = asyncio.run(
        run_prepared_epoch_training(config, resumed, epochs, rank=0, world_size=1)
    )
    assert result["successful_steps"] == 4
    assert result["optimizer_steps_total"] == 6
    torch.testing.assert_close(resumed.weight, continuous.weight)
    assert resumed.lr_scheduler.state_dict() == continuous.lr_scheduler.state_dict()
    if mode == "online":
        assert not list(tmp_path.glob("online_*.safetensors"))
