# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Epoch publication and batch policy for the shared Ray reference pipeline."""

import hashlib
import json
import logging
from collections import Counter, defaultdict, deque
from dataclasses import asdict, replace
from pathlib import Path

from verl_speco.data.epoch_batching import (
    EpochBatchConfig,
    EpochBatchPlanner,
    epoch_context_limit,
)
from verl_speco.data.prepared_dataset import PreparedDataset, PreparedRequestReader
from verl_speco.trainer.scheduler.context_parallel import plan_cp_groups

logger = logging.getLogger(__name__)


class EpochReferencePipeline:
    def __init__(self, recipe, dataset=None):
        self.recipe = dict(recipe)
        cp = dict(recipe.get("context_parallel", {}))
        self.rank_groups = (
            plan_cp_groups(**cp)
            if cp
            else tuple((rank,) for rank in range(recipe["num_replicas"]))
        )
        self.dataset = (
            dataset
            if dataset is not None
            else PreparedDataset(recipe["prepared_metadata"])
        )
        config = EpochBatchConfig(**dict(recipe["batch_config"]))
        limit = epoch_context_limit(config)
        options = self.dataset.metadata["preprocessing"].get("token_config") or {}
        algorithm = str(
            recipe.get(
                "algorithm",
                self.dataset.metadata.get("feature_contract", {}).get("algorithm", ""),
            )
        ).upper()
        label_offset = 2 if algorithm == "EAGLE3" else 0
        minimum = max(
            1,
            int(options.get("min_supervised_tokens", 1)),
            int(options.get("min_response_feature_rows", 1)),
        )
        valid_indices = []
        read_request = PreparedRequestReader(recipe.get("saved_hidden_root"))
        for index, entry in enumerate(self.dataset.entries):
            if entry["context_length"] > limit + label_offset:
                request = read_request(self.dataset[index])
                mask = request["loss_mask"]
                if (
                    sum(
                        mask[position]
                        for position in request["feature_positions"][
                            label_offset : limit + label_offset
                        ]
                    )
                    < minimum
                ):
                    continue
            valid_indices.append(index)
        filtered = len(self.dataset) - len(valid_indices)
        if filtered:
            logger.warning(
                "Epoch budget filtered %s/%s samples with insufficient supervision after truncation (context limit=%s, minimum=%s)",
                filtered,
                len(self.dataset),
                limit,
                minimum,
            )
        self.planner = EpochBatchPlanner(
            self.dataset.lengths,
            config,
            num_replicas=int(recipe["num_replicas"]),
            dataset_fingerprint=self.dataset.fingerprint,
            valid_indices=valid_indices,
        )
        self.in_order = recipe.get("in_order", True)
        epoch_plans = tuple(
            self.planner.plan_epoch(epoch) for epoch in range(config.num_epochs)
        )
        self.batches = tuple(batch for plan in epoch_plans for batch in plan.batches)
        base_identity = hashlib.sha256(
            json.dumps(
                {
                    "planner": self.planner.version,
                    "dataset": self.planner.dataset_fingerprint,
                    "config": asdict(self.planner.config),
                    "replicas": self.planner.num_replicas,
                    "total_steps": len(self.batches),
                    "epoch_plan_fingerprints": [
                        plan.fingerprint for plan in epoch_plans
                    ],
                    **({"valid_indices": valid_indices} if filtered else {}),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.identity = hashlib.sha256(
            json.dumps(
                {
                    "base": base_identity,
                    "local_batch_policy": 2,
                    **({"context_parallel": cp, "cp_layout_version": 1} if cp else {}),
                    "in_order": self.in_order,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.epoch_batch_counts = Counter(batch.epoch for batch in self.batches)
        self.offsets = [0]
        for batch in self.batches:
            self.offsets.append(self.offsets[-1] + sum(map(len, batch.assignments)))
        # Local batch membership is fixed. Cross-rank pairing is made only at dispatch.
        self.local_batches, self.sequence_batch, self.sequence_index = {}, {}, {}
        for step, batch in enumerate(self.batches):
            sequence = self.offsets[step]
            for slot, indices in enumerate(batch.assignments):
                key = (
                    batch.epoch,
                    batch.batch_index * self.planner.num_replicas + slot,
                )
                values = tuple(range(sequence, sequence + len(indices)))
                self.local_batches[key] = values
                self.sequence_batch.update((value, key) for value in values)
                self.sequence_index.update(zip(values, indices, strict=True))
                sequence += len(indices)
        self.max_samples = sum(
            sorted(
                (len(values) for values in self.local_batches.values()), reverse=True
            )[: self.planner.num_replicas]
        )
        self.local_order = list(self.local_batches)
        self.epoch_local_order = defaultdict(list)
        for key in self.local_order:
            self.epoch_local_order[key[0]].append(key)
        counts = Counter()
        self.local_ordinal = {}
        for key in self.local_order:
            counts[key[0]] += 1
            self.local_ordinal[key] = counts[key[0]]
        self.arrival_order = {}
        self._arrival = 0
        self._ready_counts = Counter()
        self._ready_batches = defaultdict(deque)

    def packed_tokens(self, assignments):
        return tuple(
            sum(
                self.planner.costs[self.sequence_index[int(e.tag["sequence_no"])]]
                for e in group
            )
            for group in assignments
        )

    def note_ready(self, entries):
        for entry in entries:
            sequence = int(entry.tag["sequence_no"])
            if sequence not in self.sequence_batch:
                raise ValueError("Unknown epoch occurrence")
            if sequence not in self.arrival_order:
                self.arrival_order[sequence] = self._arrival
                self._arrival += 1
                if not self.in_order:
                    key = self.sequence_batch[sequence]
                    self._ready_counts[key] += 1
                    if self._ready_counts[key] == len(self.local_batches[key]):
                        self._ready_batches[key[0]].append(key)

    def select_ready(self, step, entries):
        if step >= len(self.batches):
            return []
        epoch, ordinal = self.batches[step].epoch, self.batches[step].batch_index
        available = {int(e.tag["sequence_no"]): e for e in entries}
        replicas = self.planner.num_replicas
        if self.in_order:
            candidates = self.epoch_local_order[epoch][
                ordinal * replicas : (ordinal + 1) * replicas
            ]
        else:
            from itertools import islice

            candidates = list(islice(self._ready_batches[epoch], replicas))
        ready = [
            key
            for key in candidates
            if all(seq in available for seq in self.local_batches[key])
        ]
        if len(ready) < replicas:
            return []
        return [
            available[seq]
            for key in ready[:replicas]
            for seq in self.local_batches[key]
        ]

    def progress(self, step):
        batch = self.batches[step]
        return {
            "epoch": batch.epoch + 1,
            "num_epochs": self.planner.config.num_epochs,
            "epoch_batch": batch.batch_index + 1,
            "epoch_batches": self.epoch_batch_counts[batch.epoch],
        }

    def assignments(self, step, entries):
        epoch = self.batches[step].epoch
        groups = []
        cursor = 0
        while cursor < len(entries):
            key = self.sequence_batch.get(int(entries[cursor].tag["sequence_no"]))
            if key is None or key[0] != epoch:
                raise ValueError("Ready occurrence differs from the current epoch")
            values = self.local_batches[key]
            group = list(entries[cursor : cursor + len(values)])
            sequences = [int(e.tag["sequence_no"]) for e in group]
            if sequences != list(values):
                raise ValueError("Epoch dispatch must preserve complete local batches")
            expected = [
                self.dataset.entries[self.sequence_index[seq]]["sample_id"]
                for seq in values
            ]
            if [e.tag["sample_id"] for e in group] != expected:
                raise ValueError("Ready samples differ from their local batch")
            groups.append(group)
            cursor += len(values)
        if len(groups) != self.planner.num_replicas or len(
            {g[0].key for g in groups}
        ) != len(groups):
            raise ValueError(
                "Epoch dispatch needs one distinct local batch per training rank"
            )
        if self.in_order:
            keys = [self.sequence_batch[int(g[0].tag["sequence_no"])] for g in groups]
            order = self.epoch_local_order[epoch]
            ordinal = self.batches[step].batch_index * self.planner.num_replicas
            if keys != order[ordinal : ordinal + self.planner.num_replicas]:
                raise ValueError("Ordered local batches were dispatched out of order")
        else:
            for group in groups:
                key = self.sequence_batch[int(group[0].tag["sequence_no"])]
                if (
                    not self._ready_batches[epoch]
                    or self._ready_batches[epoch][0] != key
                ):
                    raise ValueError("Ready local batches were dispatched out of order")
                self._ready_batches[epoch].popleft()
        # No rank affinity: rank r receives the r-th currently selected batch.
        return groups

    def epoch_step_start(self, epoch):
        return sum(self.epoch_batch_counts[e] for e in range(epoch))

    def validate_consumed(self, consumed, step):
        if (
            not 0 <= step <= len(self.batches)
            or not consumed <= self.sequence_batch.keys()
        ):
            raise ValueError("Invalid epoch resume progress")
        for epoch, count in self.epoch_batch_counts.items():
            completed = min(max(step - self.epoch_step_start(epoch), 0), count)
            order = [key for key in self.local_order if key[0] == epoch]
            done = []
            for key in order:
                values = set(self.local_batches[key])
                if consumed & values:
                    if not values <= consumed:
                        raise ValueError("Resume contains a partial local batch")
                    done.append(key)
            if len(done) != completed * self.planner.num_replicas or (
                self.in_order and done != order[: len(done)]
            ):
                raise ValueError(
                    "Epoch checkpoint cursor and consumed occurrences disagree"
                )

    def publications(self, consumed, metadata):
        if metadata:
            if (metadata.get("training_plan") or {}).get(
                "epoch_pipeline_identity"
            ) != self.identity:
                raise ValueError("Epoch checkpoint has a different dataset or schedule")
            step = int(metadata["optimizer_step"])
            self.validate_consumed(consumed, step)
        elif consumed:
            raise ValueError("Saved epoch occurrences require checkpoint metadata")
        for step, batch in enumerate(self.batches):
            sequence = self.offsets[step]
            for group in batch.assignments:
                for index in group:
                    if sequence not in consumed:
                        yield sequence, self.dataset[index]
                    sequence += 1


def configure_epoch_pipeline(producer_config, consumer_config, overrides):
    """Prepare once in the Driver, before creating Producer/Consumer actors."""
    from omegaconf import OmegaConf, open_dict

    from verl_speco.trainer.epoch_preparation import ensure_prepared

    training = consumer_config.actor_rollout_ref.rollout.drafter.training
    get = (
        training.get
        if hasattr(training, "get")
        else lambda key: getattr(training, key, None)
    )
    epoch_save_interval = training.get("save_interval_epochs", 0)
    if type(epoch_save_interval) is not int or epoch_save_interval < 0:
        raise ValueError("save_interval_epochs must be a non-negative integer")
    if epoch_save_interval and get("num_epochs") is None:
        raise ValueError("save_interval_epochs requires num_epochs")
    if epoch_save_interval and int(training.get("save_interval_steps", 0) or 0) > 0:
        raise ValueError(
            "save_interval_epochs and save_interval_steps cannot both be enabled"
        )
    size = training.get("context_parallel_size", 1)
    if get("num_epochs") is None and get("max_packed_tokens") is None:
        if type(size) is not int or size != 1:
            raise ValueError(
                "context_parallel_size requires num_epochs and max_packed_tokens"
            )
        return None
    runtime_cfg = consumer_config.speco.draft_training
    cp = {
        "ranks_per_node": int(runtime_cfg.nproc_per_node),
        "nodes": int(runtime_cfg.nnodes),
        "size": size,
        "method": training.get("context_parallel_method", "ulysses"),
    }
    groups = plan_cp_groups(**cp)
    source_mode = consumer_config.speco.draft_training.get("data_source", "online")
    if source_mode not in {"online", "saved_hidden"}:
        raise ValueError(
            "Epoch reference training requires online or saved_hidden data"
        )
    prefix = "actor_rollout_ref.rollout.drafter.training."
    explicit = [
        o.split("=", 1)[0].lstrip("+")[len(prefix) :]
        for o in overrides
        if o.split("=", 1)[0].lstrip("+").startswith(prefix)
    ]
    config = EpochBatchConfig.from_training(training, explicit_fields=explicit)
    if any(
        o.split("=", 1)[0].lstrip("+") == "speco.standalone_tq_producer.max_samples"
        for o in overrides
    ):
        raise ValueError(
            "Epoch batching cannot be combined with explicit producer max_samples"
        )
    source = producer_config.speco.standalone_tq_producer.input_path
    preparation = OmegaConf.create(
        OmegaConf.to_container(consumer_config, resolve=True)
    )
    with open_dict(preparation):
        preparation.actor_rollout_ref.rollout.drafter.training.feature_store.path = (
            source
        )
    drafter = consumer_config.actor_rollout_ref.rollout.drafter
    draft_path = str(drafter.get("model_path") or "").strip()
    config_path = Path(draft_path) / "config.json" if draft_path else None
    algorithm = str(drafter.get("speculative_algorithm", "DSPARK")).lower()
    from verl_speco.data.prepare_policy import resolve_prepare_block_size

    configured_block_size = training.get(f"{algorithm}_block_size")
    block_size = resolve_prepare_block_size(algorithm, configured_block_size)
    # Fresh drafters use the same training-config fallback as the backend.
    if config_path is not None and config_path.is_file():
        block_size = int(
            json.loads(config_path.read_text(encoding="utf-8")).get(
                "block_size", block_size
            )
        )
    if (
        algorithm in {"dspark", "dsv4_dspark", "dflash2"}
        and configured_block_size is not None
    ):
        block_size = int(configured_block_size)
    from verl_speco.data.prepare_policy import normalize_prepare_options
    from verl_speco.standalone_tq_producer import standalone_token_config

    producer = producer_config.speco.standalone_tq_producer
    algorithm_name = consumer_config.actor_rollout_ref.rollout.drafter.get(
        "speculative_algorithm", "DSPARK"
    )
    effective = standalone_token_config(
        dict(producer),
        {
            **dict(training),
            "speculative_algorithm": algorithm_name,
            f"{str(algorithm_name).lower()}_block_size": block_size,
        },
    )
    keys = (
        "max_sequence_length",
        "max_feature_length",
        "min_feature_rows",
        "min_response_feature_rows",
        "response_block_size",
        "min_supervised_tokens",
        "on_truncated_supervision",
        "preserve_prompt_context",
        "response_feature_budget",
    )
    options = normalize_prepare_options(
        {
            **{key: effective[key] for key in keys if key in effective},
            **dict(training.get("prepare_token_config") or {}),
        },
        algorithm=algorithm_name,
        block_size=block_size,
    )
    with open_dict(preparation):
        preparation.actor_rollout_ref.rollout.drafter.training.prepare_token_config = (
            options
        )
        preparation.actor_rollout_ref.rollout.drafter.training[
            f"{algorithm}_block_size"
        ] = block_size
    if source_mode == "online":
        producer = producer_config.speco.standalone_tq_producer
        if producer.get("source_proportional_field") or producer.get(
            "source_route_wave_samples", 0
        ):
            raise ValueError(
                "Epoch plans own ordering; source-proportional/routed sampling is incompatible"
            )
        if (producer.get("render_boundary") or {}).get("enabled", False):
            raise ValueError("Prepared epoch requests use the local tokenizer boundary")
        with open_dict(preparation):
            pt = preparation.actor_rollout_ref.rollout.drafter.training
            pt.prepare_token_config = options
            pt.prepare_tokenizer_path = (
                training.get("prepare_tokenizer_path") or producer.tokenizer_path
            )
            pt.prepare_trust_remote_code = producer.get("trust_remote_code", False)
            pt.prepare_parser_strict_roles = producer.get("parser_strict_roles", False)
    prepared = ensure_prepared(preparation, rank=0)
    dataset = PreparedDataset(prepared)
    if dataset.metadata.get("source_mode", "saved_hidden") != source_mode:
        raise ValueError("Prepared data mode differs from the Producer source")
    prepared_block_size = dataset.metadata["preprocessing"].get("block_size")
    # DSpark preparation does not depend on block size; the plan still does.
    if (
        algorithm not in {"dspark", "dsv4_dspark"}
        and prepared_block_size is not None
        and int(prepared_block_size) != block_size
    ):
        raise ValueError("Prepared block_size differs from the training block_size")
    if source_mode == "online":
        from transformers import AutoTokenizer

        from verl_speco.data.prepare import tokenizer_fingerprint

        tokenizer = AutoTokenizer.from_pretrained(
            preparation.actor_rollout_ref.rollout.drafter.training.prepare_tokenizer_path,
            trust_remote_code=producer.get("trust_remote_code", False),
        )
        if dataset.metadata["preprocessing"][
            "tokenizer_fingerprint"
        ] != tokenizer_fingerprint(tokenizer):
            raise ValueError(
                "Prepared tokenizer/template differs from the online Producer"
            )
    config = replace(config, alignment=block_size)
    recipe = {
        "in_order": training.get("in_order", True),
        "context_limit": epoch_context_limit(config),
        "prepared_metadata": prepared,
        "batch_config": asdict(config),
        "num_replicas": len(groups),
        **({"algorithm": "EAGLE3"} if str(algorithm_name).upper() == "EAGLE3" else {}),
        **({"context_parallel": cp} if size > 1 else {}),
        "source_mode": source_mode,
        **({"saved_hidden_root": str(source)} if source_mode == "saved_hidden" else {}),
        "feature_recovery": {
            "retries": producer.get("generation_validation_retries", 2),
            "max_consecutive_failures": producer.get(
                "max_consecutive_feature_drops", 20
            ),
        },
    }
    if type(recipe["in_order"]) is not bool:
        raise ValueError("in_order must be a boolean")
    pipeline = EpochReferencePipeline(recipe, dataset=dataset)
    for runtime in (producer_config, consumer_config):
        with open_dict(runtime):
            if "standalone_tq_producer" not in runtime.speco:
                runtime.speco.standalone_tq_producer = {}
            runtime.speco.standalone_tq_producer._prepared_epoch_identity = (
                pipeline.identity
            )
            t = runtime.actor_rollout_ref.rollout.drafter.training
            t._epoch_pipeline = recipe
            t.prepared_metadata = prepared
            # Internal execution limits derived from epochs; no user max_steps override.
            t.max_steps = len(pipeline.batches)
            t.step = len(pipeline.batches)
            t.deterministic_step_rng = True
            t.packing = {
                **dict(t.get("packing") or {}),
                "enable": True,
                "max_packed_len": config.max_packed_tokens,
            }
    if source_mode == "online":
        for runtime in (producer_config, consumer_config):
            with open_dict(runtime):
                p = runtime.speco.standalone_tq_producer
                p.deterministic_publication = pipeline.in_order
                # The prepared scheduler owns shuffle, including Parquet inputs.
                p.shuffle = False
                window = int(
                    p.get("max_ordered_inflight", 0)
                    or (
                        int(p.get("max_inflight_requests", 64))
                        + int(p.get("input_queue_size", 32))
                        + int(p.get("publish_queue_size", 16))
                    )
                )
                p.max_ordered_inflight = max(window, pipeline.max_samples)
                # Reserve capture capacity before requests: out-of-order published
                # payloads must not occupy all credits and block another rank's batch.
                references = int(p.get("max_published_references", 0))
                if references:
                    current = int(p.get("max_reference_execution_slots", 0))
                    p.max_reference_execution_slots = min(
                        current or references, references
                    )
                byte_limit = int(p.get("max_published_file_tensor_bytes", 0))
                if byte_limit and not p.get("max_reserved_file_tensor_bytes", 0):
                    p.max_reserved_file_tensor_bytes = byte_limit
    return pipeline


class LocalBatchPublication:
    """Publish whole local batches, without binding them to training ranks."""

    def __init__(self, pipeline, consumed):
        self.pipeline = pipeline
        self.expected = {
            key: values
            for key, values in pipeline.local_batches.items()
            if not set(values) <= consumed
        }
        if any(set(values) & consumed for values in self.expected.values()):
            raise ValueError("Cannot publish a partially consumed local batch")
        self.pending, self.complete, self.ready = {}, {}, deque()
        self.completion_order = defaultdict(deque)
        self.remaining_epochs = Counter(key[0] for key in self.expected)
        self.epochs = deque(sorted(self.remaining_epochs))
        self.order = [key for key in pipeline.local_order if key in self.expected]
        self.ordinal = 0

    def add(self, sequence, item):
        key = self.pipeline.sequence_batch[sequence]
        values = self.pending.setdefault(key, {})
        if sequence in values or key not in self.expected:
            raise ValueError("Duplicate local batch occurrence")
        values[sequence] = item
        if len(values) == len(self.expected[key]):
            self.complete[key] = [values[seq] for seq in self.expected[key]]
            del self.pending[key]
            if not self.pipeline.in_order:
                self.completion_order[key[0]].append(key)
            else:
                while (
                    self.ordinal < len(self.order)
                    and self.order[self.ordinal] in self.complete
                ):
                    head = self.order[self.ordinal]
                    self.ordinal += 1
                    self.ready.append(self.complete.pop(head))
                    del self.expected[head]

    def pop(self):
        if self.pipeline.in_order:
            return self.ready.popleft() if self.ready else None
        if not self.epochs:
            return None
        # Prefetch may cross epochs; publication/updates do not mix epochs.
        epoch = self.epochs[0]
        if not self.completion_order[epoch]:
            return None
        key = self.completion_order[epoch].popleft()
        del self.expected[key]
        self.remaining_epochs[epoch] -= 1
        if not self.remaining_epochs[epoch]:
            self.epochs.popleft()
        return self.complete.pop(key)

    def finish(self):
        if self.expected or self.pending or self.complete:
            raise RuntimeError("Publication ended with incomplete local batches")
