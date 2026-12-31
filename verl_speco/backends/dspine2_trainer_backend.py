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
"""Standalone warm-start training on verified Qwen4 DSpine2 prefix traces."""

import json
import logging
import math
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel

from verl_speco.backends.dspine2_objective import full_loss
from verl_speco.backends.optimizers import build_drafter_optimizer
from verl_speco.integration.dspine2 import (
    NUM_PROPOSALS,
    read_config,
    validate_draft_config,
    is_minimal_spine_config,
)
from verl_speco.models.dspine2.backbone import DSpine2Full
from verl_speco.models.dspine2.modeling_dspine2 import DSpine2Tail, shortlist_loss
from verl_speco.producer.dspine2_trace import TraceDataset, digest, draft_identity

logger = logging.getLogger(__name__)


def _ddp_loss(local_sum, global_count, world_size):
    # DDP averages gradients, even on ranks whose candidates all missed.
    return local_sum * world_size / global_count.clamp_min(1)


class DSpine2TrainerBackend:
    """Replay either the full five-layer draft or just its causal tail."""

    model_type = "dspine2"

    def __init__(self, config, target_model_config):
        self.drafter = config.rollout.drafter
        self.training = self.drafter.training
        mode = self.training.get("dspine2_mode", "tail")
        if mode not in ("full", "tail"):
            raise ValueError("DSPINE2 mode must be full or tail")
        self.full = mode == "full"
        if (
            self.training.get("mode") != "offline"
            or self.training.feature_store.type != "dspine2_trace"
        ):
            raise ValueError(
                "DSPINE2 training requires offline feature_store.type=dspine2_trace"
            )
        self.source = Path(self.drafter.model_path)
        self.config = read_config(self.source)
        validate_draft_config(self.config)
        self.source_identity = draft_identity(self.source)

    def build_model(self):
        model = DSpine2Full(self.config) if self.full else DSpine2Tail(self.config)
        with safe_open(self.source / "model.safetensors", framework="pt") as source:
            keys = set(source.keys())
            required = set(model.state_dict())
            missing = required - keys
            if self.full:
                minimal = is_minimal_spine_config(self.config)
                tables = ("core_ids",) if minimal else (
                    "cluster_token_ids", "cluster_valid_mask", "cluster_is_novel", "core_ids"
                )
                frozen = {"bridge." + k for k in tables}
                if not minimal:
                    frozen |= {"bridge.centroids_raw", "bridge.centroids_unit"}
                missing |= frozen - keys
                extra = keys - required - frozen
                if not missing:
                    model.bridge.install_tables(
                        {k: source.get_tensor("bridge." + k) for k in tables},
                        self.config,
                    )
            else:
                extra = {k for k in keys - required if k.startswith("tail_corrector.")}
            if missing or extra:
                raise ValueError(
                    f"DSPINE2 {'full' if self.full else 'tail'} mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
                )
            state = {key: source.get_tensor(key) for key in required}
            if self.full and is_minimal_spine_config(self.config):
                state["bridge.core_ids"] = source.get_tensor("bridge.core_ids")
        for name, tensor in state.items():
            if name == "bridge.core_ids":
                if tensor.dtype not in (torch.int32, torch.int64):
                    raise ValueError("Invalid DSPINE2 bridge.core_ids")
                continue
            if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid DSPINE2 weight {name}")
        model.float().load_state_dict(state, strict=True)
        return model, self.config

    def compute_loss(self, model, batch, vocab, device):
        labels = batch["labels"].long()
        previous = torch.cat((batch["anchor"].long()[:, None], labels[:, :-1]), dim=1)
        valid = torch.arange(NUM_PROPOSALS) < batch["lengths"][:, None]

        def feature(x):
            return x.detach().to(device=device, dtype=torch.float32)

        if self.full:
            trace = {
                key: feature(x) if x.is_floating_point() else x.to(device)
                for key, x in batch.items()
            }
            outputs = model(trace, vocab, previous.to(device))
            distributed = isinstance(model, DistributedDataParallel)
            draft = model.module if distributed else model
            target_cluster = getattr(draft.bridge, "target_cluster", None)
            loss, covered, hits = full_loss(
                outputs,
                trace["teacher"],
                labels.to(device),
                valid.to(device),
                vocab,
                target_cluster,
                self.config["dspine2_config"]["pass1_topk_cand"],
                self.training.dspine2_chunk_rows,
                distributed=distributed,
            )
            return loss, covered, hits, int(valid.sum())

        states = model(
            feature(batch["hidden"]),
            feature(batch["predicted"]),
            feature(batch["spine"]),
            feature(vocab["embedding"][previous]),
            feature(vocab["head"][previous]),
        )
        loss, count, hits = shortlist_loss(
            states,
            batch["candidates"].long(),
            labels,
            valid,
            vocab["head"],
            self.training.dspine2_chunk_rows,
        )
        return loss, count, hits, int(valid.sum())

    def save(self, model, optimizer, recipe, step, consumed):
        """Publish the complete serving checkpoint and separate FP32 resume state."""
        root = Path(self.drafter.checkpoint_path)
        root.mkdir(parents=True, exist_ok=True)
        dest = root / f"draft_step_{step}"
        if dest.exists():
            raise FileExistsError(dest)
        if draft_identity(self.source) != self.source_identity:
            raise ValueError("DSPINE2 source changed during training")
        with tempfile.TemporaryDirectory(dir=root) as staging:
            temp = Path(staging)
            weights = load_file(self.source / "model.safetensors")
            masters = {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            }
            for key, value in masters.items():
                converted = value.to(weights[key].dtype)
                if not torch.isfinite(converted).all():
                    raise ValueError(f"Non-finite DSPINE2 export {key}")
                weights[key] = converted
            save_file(weights, temp / "model.safetensors", metadata={"format": "pt"})
            for filename in (
                "config.json",
                "tokenizer_config.json",
                "generation_config.json",
            ):
                if (self.source / filename).is_file():
                    shutil.copyfile(self.source / filename, temp / filename)
            torch.save(
                {
                    "model": masters,
                    "optimizer": optimizer.state_dict(),
                    "recipe": recipe,
                    "step": step,
                    "consumed": consumed,
                },
                temp / "resume.pt",
            )
            meta = {
                "complete": True,
                "step": step,
                "trainer_state": {"optimizer_steps_total": step},
                "trace_sha256": recipe["trace"],
                "resume_sha256": digest(temp / "resume.pt"),
            }
            (temp / "metadata.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
            temp.rename(dest)
        return dest

    def run(self, *, device, rank, world_size):
        cfg = self.training
        if (
            cfg.optimizer != "adamw"
            or cfg.lr_scheduler_type != "constant"
            or cfg.lr_warmup_steps
            or cfg.gradient_accumulation_steps != 1
            or cfg.strategy not in (None, "ddp")
            or cfg.use_logits
        ):
            raise ValueError(
                "DSPINE2 supports DDP, constant AdamW, no warmup, one batch per update and trace labels"
            )
        if not cfg.feature_store.path or not self.drafter.checkpoint_path:
            raise ValueError(
                "DSPINE2 requires feature_store.path and drafter.checkpoint_path"
            )
        for key in ("batch_size_per_gpu", "max_steps", "dspine2_chunk_rows"):
            if type(cfg[key]) is not int or cfg[key] < 1:
                raise ValueError(f"DSPINE2 {key} must be a positive integer")
        if (
            not math.isfinite(cfg.lr)
            or cfg.lr <= 0
            or not math.isfinite(cfg.weight_decay)
        ):
            raise ValueError("Invalid DSPINE2 optimizer settings")
        data = TraceDataset(
            cfg.feature_store.path, self.source, self.config, full=self.full
        )
        if self.full:
            data.vocab = {
                k: v.to(device=device, dtype=torch.float32)
                for k, v in data.vocab.items()
            }
        model, _ = self.build_model()
        model.to(device)
        optimizer = build_drafter_optimizer(model, cfg)
        size = cfg.batch_size_per_gpu
        stride = size * world_size
        recipe = {
            "version": 2 if self.full else 1,
            "trace": data.identity,
            "world_size": world_size,
            "batch": size,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "betas": list(cfg.adamw_betas),
            "chunk_rows": cfg.dspine2_chunk_rows,
            "shuffle": cfg.feature_store.shuffle,
            "repeat": cfg.feature_store.repeat,
            "seed": cfg.seed,
        }
        step = consumed = 0
        if cfg.dspine2_resume_from:
            path = Path(cfg.dspine2_resume_from)
            meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            if (
                not meta["complete"]
                or digest(path / "resume.pt") != meta["resume_sha256"]
            ):
                raise ValueError("Incomplete DSPINE2 resume checkpoint")
            state = torch.load(
                path / "resume.pt", map_location="cpu", weights_only=True
            )
            if state["recipe"] != recipe:
                raise ValueError("DSPINE2 resume recipe changed")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            step, consumed = state["step"], state["consumed"]
            del state
        if world_size > 1:
            records: list[object] = [None] * world_size
            dist.all_gather_object(records, (recipe, step, consumed, cfg.max_steps))
            if any(r != records[0] for r in records):
                raise ValueError(
                    "Inconsistent DSPINE2 trace or resume plan across ranks"
                )
        train_model = (
            DistributedDataParallel(model, broadcast_buffers=False)
            if world_size > 1
            else model
        )
        n = len(data.rows)
        epoch, skipped = -1, 0
        order: list[int] = []
        while step < cfg.max_steps:
            if not cfg.feature_store.repeat and consumed + stride > n:
                raise ValueError("DSPINE2 traces exhausted before max_steps")
            indices = []
            for pos in range(consumed + rank * size, consumed + (rank + 1) * size):
                current, offset = divmod(pos, n)
                if current != epoch:
                    epoch = current
                    generator = torch.Generator().manual_seed(cfg.seed + epoch)
                    order = (
                        torch.randperm(n, generator=generator).tolist()
                        if cfg.feature_store.shuffle
                        else list(range(n))
                    )
                indices.append(order[offset])
            optimizer.zero_grad(set_to_none=True)
            loss, count, hits, valid = self.compute_loss(
                train_model, data.batch(indices), data.vocab, device
            )
            stats = torch.stack(
                [
                    loss.detach(),
                    loss.new_tensor(count),
                    torch.as_tensor(hits, device=device, dtype=loss.dtype),
                    loss.new_tensor(valid),
                ]
            )
            if world_size > 1:
                dist.all_reduce(stats)
            consumed += stride
            denominator = stats[3] if self.full else stats[1]
            _ddp_loss(loss, denominator, world_size).backward()
            if not denominator.item():
                skipped += stride
                if skipped >= 2 * n:
                    raise ValueError("No verified tokens in DSPINE2 candidate sets")
                continue
            skipped = 0
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            step += 1
            if rank == 0:
                logger.info(
                    "DSPINE2 step=%d loss=%.6f coverage=%.4f top1=%.4f",
                    step,
                    stats[0] / denominator,
                    stats[1] / stats[3],
                    stats[2] / stats[1].clamp_min(1),
                )
            if (cfg.save_interval_steps and step % cfg.save_interval_steps == 0) or (
                step == cfg.max_steps and cfg.save_final_checkpoint
            ):
                self._save_on_leader(
                    model, optimizer, recipe, step, consumed, rank, world_size
                )
        return {"rank": rank, "optimizer_steps": step, "consumed": consumed}

    def _save_on_leader(
        self, model, optimizer, recipe, step, consumed, rank, world_size
    ):
        error = None
        if rank == 0:
            try:
                self.save(model, optimizer, recipe, step, consumed)
            except Exception as exc:
                error = exc
        if world_size > 1:
            status = [str(error) if error is not None else None]
            dist.broadcast_object_list(status, src=0)
            if status[0] is not None:
                raise RuntimeError(f"DSPINE2 export failed: {status[0]}") from error
        elif error is not None:
            raise error
