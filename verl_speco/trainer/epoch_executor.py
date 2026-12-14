# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Execution effects for scheduler-owned epoch plans; no sample/stop policy here."""

import logging
import time
from pathlib import Path

from verl_speco.trainer.epoch_batch_loader import EpochBatchLoader
from verl_speco.trainer.reference_feature_store import ReferenceFeatureStore
from verl_speco.trainer.scheduler.epoch_scheduler import (
    StandaloneEpochScheduler,
    epoch_checkpoint_due,
)

logger = logging.getLogger(__name__)


class EpochTrainingExecutor:
    def __init__(
        self,
        trainer,
        loader,
        resolver,
        *,
        rank,
        save,
        trackers=(),
        prepare_options=None,
    ):
        self.trainer, self.loader, self.resolver = trainer, loader, resolver
        self.rank, self.save = rank, save
        self.trackers = trackers
        self.prepare_options = prepare_options or {}

    async def execute(self, plan):
        started = time.perf_counter()
        from verl_speco.trainer.draft_training_loop import (
            _all_ranks_true,
            _reference_training_step_across_ranks,
        )

        batch, error = None, None
        try:
            acquire = getattr(self.resolver, "acquire", None)
            if acquire is not None:
                samples = [
                    self.loader.dataset[i] for i in plan.batch.assignments[self.rank]
                ]
                await acquire(samples, plan.batch.epoch)
            batch = self.loader.prepare_batch(
                plan.batch, self.rank, self.resolver, **self.prepare_options
            )
        except Exception as exc:  # noqa: BLE001 - every rank must enter the preparation-status collective
            error = exc
        finally:
            release = getattr(self.resolver, "release", None)
            if release is not None:
                try:
                    await release()
                except Exception as exc:  # noqa: BLE001 - synchronize cleanup failures across ranks
                    error = error or exc
        if not _all_ranks_true(error is None, self.trainer.runtime_device):
            raise RuntimeError(
                "Epoch batch preparation failed on a training rank"
            ) from error
        self.trainer.reset_training_metrics()
        rng = getattr(self.trainer, "_standalone_training_plan", {})
        if rng.get("deterministic_step_rng", False):
            from verl_speco.trainer.draft_training_loop import _seed_standalone_step

            _seed_standalone_step(rng["seed"], plan.optimizer_step - 1, self.rank)
        ok = await _reference_training_step_across_ranks(
            self.trainer,
            batch,
            plan.optimizer_step - 1,
            device=self.trainer.runtime_device,
            max_device_bytes=0,
        )
        if not ok:
            raise RuntimeError(
                "Epoch training step failed; scheduler progress was not committed"
            )
        if plan.save_checkpoint:
            self.save(plan.optimizer_step)
        if self.rank == 0:
            from verl_speco.trainer.standalone_tracking import (
                _log_standalone_tracking_metrics,
            )

            metrics = getattr(self.trainer, "get_training_metrics", dict)()
            metrics.update(
                {
                    "trainer/epoch": plan.batch.epoch + 1,
                    "trainer/epoch_batch": plan.batch.batch_index + 1,
                    "trainer/epoch_batches": plan.epoch_batches,
                    "trainer/epoch_dropped_samples": plan.dropped_samples,
                    "batch/packed_tokens_max": max(plan.batch.packed_tokens),
                    "batch/packed_tokens_min": min(plan.batch.packed_tokens),
                    "batch/samples": sum(map(len, plan.batch.assignments)),
                    "perf/epoch_step_seconds": time.perf_counter() - started,
                }
            )
            _log_standalone_tracking_metrics(
                self.trackers, metrics, step=plan.optimizer_step
            )
            logger.info(
                "Epoch %s batch %s optimizer_step=%s",
                plan.batch.epoch + 1,
                plan.batch.batch_index + 1,
                plan.optimizer_step,
            )


async def run_prepared_epoch_training(
    config, trainer, epoch_config, *, rank, world_size, trackers=()
):
    from verl_speco.checkpoint_tensor import (
        checkpoint_fingerprint,
        resolve_checkpoint_path,
    )
    from verl_speco.data.prepared_dataset import PreparedDataset
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
    )
    from verl_speco.producer.hidden_states_store import (
        build_hidden_states_store,
    )
    from verl_speco.producer.target_config import resolve_local_num_hidden_layers
    from verl_speco.trainer.draft_training_loop import (
        _all_ranks_true,
        _require_matching_rank_records,
        _save_standalone_checkpoint_across_ranks,
        _standalone_resume_enabled,
        _standalone_rng_identity,
        _standalone_training_layer_ids,
        _validate_resume_training_plan,
    )
    from verl_speco.trainer.epoch_preparation import ensure_prepared
    from verl_speco.trainer.standalone_resume import load_standalone_resume

    training = config.actor_rollout_ref.rollout.drafter.training
    resources = []

    async def close_resources():
        for resource in reversed(resources):
            if isinstance(resource, ReferenceFeatureStore):
                resource.close_local()
            else:
                await resource.close()
        resources.clear()

    prepared, error = None, None
    try:
        prepared = ensure_prepared(config, rank=rank)
    except Exception as exc:  # noqa: BLE001 - coordinate initialization before model collectives
        error = exc
    if not _all_ranks_true(error is None, trainer.runtime_device):
        raise RuntimeError(
            "Epoch data preparation failed on a training rank"
        ) from error

    def prepare_execution():
        dataset = PreparedDataset(prepared)
        online = dataset.metadata.get("source_mode") == "online"
        if not online:
            raise ValueError(
                "Saved-hidden epoch training must use the shared Ray Producer/Consumer launcher"
            )
        algorithm = str(
            config.actor_rollout_ref.rollout.drafter.speculative_algorithm
        ).upper()
        layers = _standalone_training_layer_ids(trainer, trainer.backend.model_type)
        if layers is None:
            layers = getattr(trainer.model_config, "target_layer_ids", None)
        if not layers:
            raise ValueError("Epoch training requires configured target_layer_ids")
        target = str(config.actor_rollout_ref.model.path)
        replay = training.get("target_feature_replay") or {}
        tokenizer_path = str(training.get("prepare_tokenizer_path") or target)
        from transformers import AutoTokenizer

        from verl_speco.data.prepare import tokenizer_fingerprint

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=bool(training.get("prepare_trust_remote_code", False)),
        )
        token_identity = tokenizer_fingerprint(tokenizer)
        if token_identity != dataset.metadata["preprocessing"]["tokenizer_fingerprint"]:
            raise ValueError(
                "Prepared tokenizer/template differs from training tokenizer"
            )

        contract = {
            "algorithm": algorithm,
            "target_model_id": target,
            "target_model_revision": checkpoint_fingerprint(
                resolve_checkpoint_path(target)
            ),
            "tokenizer_fingerprint": token_identity,
            "target_layer_ids": list(layers),
            "vllm_aux_hidden_state_layer_ids": [int(i) + 1 for i in layers],
            "dtype": "torch.bfloat16",
            "hidden_states_layout": resolve_drafter_hidden_states_layout(
                algorithm, training
            ),
            "require_full_alignment": True,
            "use_logits": False,
            "target_num_hidden_layers": resolve_local_num_hidden_layers(
                resolve_checkpoint_path(target)
            ),
        }
        if not contract["target_num_hidden_layers"]:
            raise ValueError("Target config does not declare its decoder layer count")
        provider = None
        from verl_speco.producer.vllm_feature_client import (
            VllmEndpoint,
            VllmFeatureClientPool,
        )
        from verl_speco.trainer.epoch_providers import OnlineEpochReferences
        from verl_speco.trainer.reference_feature_store import _plain_dict
        from verl_speco.trainer.target_feature_replay import (
            _normalize_vllm_endpoints,
        )

        hidden_config = _plain_dict(replay.get("hidden_states_store") or {})
        if str(hidden_config.get("backend", "file")).strip().lower() == "native":
            raise ValueError(
                "Epoch online extraction supports file/Mooncake stores; native "
                "requires the legacy scheduler-owned source lease protocol"
            )
        feature_store = build_hidden_states_store(hidden_config)
        store = ReferenceFeatureStore(
            {"run_id": "standalone-epoch"}, hidden_states_store=feature_store
        )
        resources.append(store)
        endpoints = _normalize_vllm_endpoints(replay)
        concurrency = int(training.get("epoch_feature_concurrency", 8))
        if concurrency <= 0:
            raise ValueError("epoch_feature_concurrency must be positive")
        pool = VllmFeatureClientPool(
            [VllmEndpoint(str(url).rstrip("/"), concurrency) for url in endpoints],
            model=str(replay.get("vllm_model") or target),
            max_inflight_requests=concurrency,
            request_timeout=float(replay.get("request_timeout", 120)),
            hidden_states_store=feature_store,
        )
        provider = OnlineEpochReferences(
            pool, dataset, contract, store.run_id, concurrency=concurrency
        )
        resources.append(provider)
        resolver = provider
        store.connect()
        loader = EpochBatchLoader(
            dataset,
            epoch_config,
            store,
            num_replicas=world_size,
            block_size=int(getattr(trainer.model_config, "block_size", 16)),
        )
        scheduler = StandaloneEpochScheduler(
            loader.planner,
            save_interval=int(training.get("save_interval_steps", 0)),
            save_final=bool(training.get("save_final_checkpoint", True)),
            save_interval_epochs=int(training.get("save_interval_epochs", 0)),
        )
        trainer._standalone_training_plan.update(
            deterministic_step_rng=True,
            seed=epoch_config.seed,
            epoch_identity=scheduler.identity,
            epoch_feature_contract=contract,
            **_standalone_rng_identity(True, trainer.runtime_device),
        )
        optimizer_step = int(trainer.optimizer_steps_total)
        if _standalone_resume_enabled(training):
            _, metadata = load_standalone_resume(
                config.actor_rollout_ref.rollout.drafter.get("model_path"),
                input_path=str(Path(prepared) / "metadata.json"),
            )
            if metadata is not None:
                _validate_resume_training_plan(
                    metadata, optimizer_step, trainer._standalone_training_plan
                )
                state = (metadata.get("data_progress") or {}).get("epoch_plan")
                if state is None:
                    raise ValueError("Checkpoint has no epoch plan state")
                scheduler.restore(state, optimizer_step=optimizer_step)
            elif optimizer_step:
                raise ValueError("Restored optimizer has no epoch data progress")
        elif optimizer_step:
            raise ValueError("Weights-only epoch start requires a fresh optimizer")
        schedule_state = (
            trainer.lr_scheduler.state_dict()
            if optimizer_step and trainer.lr_scheduler is not None
            else None
        )
        schedule_config = dict(trainer.drafter_train_config)
        schedule_config["step"] = scheduler.total_steps
        trainer.lr_scheduler = trainer.backend.setup_scheduler(
            trainer.optimizer, schedule_config
        )
        if schedule_state is not None:
            trainer.lr_scheduler.load_state_dict(schedule_state)
            for group, lr in zip(
                trainer.optimizer.param_groups,
                trainer.lr_scheduler.get_last_lr(),
                strict=True,
            ):
                group["lr"] = lr
        return dataset, store, loader, scheduler, resolver, provider

    execution, error = None, None
    try:
        execution = prepare_execution()
    except Exception as exc:  # noqa: BLE001 - every rank must observe setup failures
        error = exc
    if not _all_ranks_true(error is None, trainer.runtime_device):
        await close_resources()
        raise RuntimeError("Epoch initialization failed on a training rank") from error
    _dataset, _store, loader, scheduler, resolver, _provider = execution

    def save(step):
        plan = scheduler.next_plan()
        state = scheduler.state_after(plan)
        epoch_save = bool(scheduler.save_interval_epochs) and epoch_checkpoint_due(
            1,
            {
                "epoch": plan.batch.epoch + 1,
                "epoch_batch": plan.batch.batch_index + 1,
                "epoch_batches": plan.epoch_batches,
            },
        )
        _save_standalone_checkpoint_across_ranks(
            trainer,
            step,
            device=trainer.runtime_device,
            wait=True,
            epoch=plan.batch.epoch + 1 if epoch_save else None,
            input_path=str(Path(prepared) / "metadata.json"),
            data_progress={
                "epoch": state["epoch"],
                "batch_index": state["batch_index"],
                "epoch_plan": state,
            },
        )

    try:
        _require_matching_rank_records(
            {"epoch_identity": scheduler.identity, "step": scheduler.optimizer_step},
            world_size,
            "Epoch plans differ across training ranks",
        )
        result = await scheduler.run(
            EpochTrainingExecutor(
                trainer,
                loader,
                resolver,
                rank=rank,
                save=save,
                trackers=trackers,
                prepare_options={
                    "streaming": bool(
                        training.get("reference_streaming_prepare", False)
                    )
                },
            )
        )
        return {
            **result,
            "rank": rank,
            "world_size": world_size,
            "prepared_metadata": prepared,
        }
    finally:
        await close_resources()
