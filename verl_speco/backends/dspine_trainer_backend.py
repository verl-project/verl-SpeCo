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
"""Train Tencent's Qwen3 DSpine drafter on target hidden-state captures."""

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from verl_speco.backends.dspine_objective import (
    backbone_ce_statistics,
    causal_block_visibility,
    dspine_loss,
    prepare_blocks,
    replacement_probability,
    teacher_schedule_steps,
)
from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.optimizers import build_drafter_optimizer
from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel
from verl_speco.models.dspine.checkpoint import load_dspine_checkpoint
from verl_speco.models.dspine.configuration_dspine import refinement_head_topk
from verl_speco.trainer.feature_store import validate_dspine_dtypes


logger = logging.getLogger(__name__)


def _validate_loss_config(training):
    for key in (
        "dflash_block_size",
        "dflash_num_anchors",
        "dspine_projection_chunk_size",
        "lr_decay_steps",
        "lr_warmup_steps",
    ):
        if key in training and type(training[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    defaults = {
        "ce_target_source": "labels",
        "dspine_bridge_only": False,
        "ttt_length": 1,
        "dflash_sampled_ce_negatives": 0,
        "dflash_sliding_window": None,
        "dflash_per_position_loss_weight": "fixed_exp_decay",
        "dflash_front_position_weight": 1.0,
        "dflash_front_position_count": 0,
        "dflash_dpace_alpha": 0.5,
        "dflash_loss_mode": "full_vocab",
        "dflash_ce_loss_alpha": 1.0,
        "dflash_lk_loss_alpha": 0.0,
    }
    vat_defaults = {
        "kd_weight": None,
        "kd_temperature": 2.0,
        "accept_head_weight": 1.0,
        "self_cov_weight": 0.0,
        "self_cov_floor": 1e-6,
        "accept_mode": "greedy",
        "chunk_size": 1024,
    }
    unsupported = [
        k for k, default in defaults.items() if training.get(k, default) != default
    ]
    if training.get("vocab_mapping_path") not in (None, ""):
        unsupported.append("vocab_mapping_path")
    unsupported.extend(
        f"vat.{k}"
        for k, v in (training.get("vat") or {}).items()
        if k not in vat_defaults or v != vat_defaults[k]
    )
    if (training.get("drafter_opd") or {}).get("enable"):
        unsupported.append("drafter_opd.enable")
    if unsupported:
        raise ValueError(
            f"DSpine does not implement these loss overrides: {', '.join(unsupported)}"
        )


class DSpineTrainingModel(nn.Module):
    # verl's FSDP2 policy looks for decoder classes on the training wrapper.
    _no_split_modules = DSpineDraftModel._no_split_modules

    def __init__(self, draft_model, training):
        super().__init__()
        _validate_loss_config(training)
        self.draft_model = draft_model
        self.config = config = draft_model.config
        spec = config.dflash_config
        self.block_size = config.block_size
        self.num_anchors = training.get("dflash_num_anchors", 512)

        self.anchor_chunk = training.get("dspine_anchor_chunk")
        if self.anchor_chunk is not None and (
            type(self.anchor_chunk) is not int or self.anchor_chunk < 0
        ):
            raise ValueError(
                "dspine_anchor_chunk must be null or a non-negative integer"
            )
        # The number of eligible anchors varies across rollouts. Splitting them
        # can give FSDP ranks different numbers of decoder all-gathers.
        if training.get("mode") == "online":
            if self.anchor_chunk is None:
                self.anchor_chunk = 0
            if 0 < self.anchor_chunk < self.num_anchors:
                raise ValueError(
                    "Online DSpine requires one decoder forward per rank. Set "
                    "dspine_anchor_chunk=0 or >= dflash_num_anchors."
                )
        self._logged_chunked_forward = False
        self._warned_dense_mask = False
        if self.anchor_chunk:
            logger.info(
                "DSPINE_ANCHOR_CONFIG sampled_cap=%s physical_chunk=%s block_size=%s",
                self.num_anchors,
                self.anchor_chunk,
                self.block_size,
            )
        self.gamma = float(training.get("dflash_loss_decay_gamma", 7.0))
        self.chunk_size = training.get("dspine_projection_chunk_size", 32)
        self.schedule_steps = teacher_schedule_steps(training)
        self.warmup_steps = training.get("lr_warmup_steps", 0)
        if (
            min(self.num_anchors, self.chunk_size) < 1
            or not math.isfinite(self.gamma)
            or self.gamma <= 0
            or self.warmup_steps < 0
        ):
            raise ValueError(
                "Invalid DSpine anchor count, chunk size, decay, or schedule"
            )
        self.schedule = spec.get("selected_prefix_feature_teacher_schedule")
        # Serving-only exports need not contain the training recipe.
        self.teacher_layers = spec.get("selected_prefix_feature_teacher_layers")
        if not isinstance(self.teacher_layers, (list, tuple)) or any(
            type(layer) is not int for layer in self.teacher_layers
        ):
            raise ValueError(
                "DSpine requires selected_prefix_feature_teacher_layers as integer layer IDs"
            )
        self.use_teacher_codes = spec.get("selected_prefix_feature_gt_training")
        if type(self.use_teacher_codes) is not bool:
            raise ValueError(
                "DSpine requires a boolean selected_prefix_feature_gt_training"
            )
        if (
            not isinstance(self.schedule, Mapping)
            or self.schedule.get("kind") != "block_bernoulli"
            or not set(self.teacher_layers).issubset(
                spec["selected_prefix_feature_layers"]
            )
        ):
            raise ValueError(
                "DSpine requires a block-Bernoulli schedule in valid feature layers"
            )
        # Validate even when teacher codes are disabled or the model only evaluates.
        try:
            replacement_probability(0, self.schedule_steps, self.schedule)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid DSpine teacher replacement schedule") from exc
        refine = spec.get("selected_prefix_last_write_refine")
        self.top_k = refinement_head_topk(refine)
        weight = refine.get("weight")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
            raise ValueError(
                "selected_prefix_last_write_refine.weight must be finite and >= 0"
            )
        self.refinement_weight = float(weight)
        if self.top_k > config.vocab_size:
            raise ValueError("DSpine head_topk exceeds checkpoint vocabulary")

    def _effective_chunk(self, device_type):
        if self.anchor_chunk is not None:
            return self.anchor_chunk
        return 32 if device_type == "npu" and self.num_anchors > 32 else 0

    def _check_dense_mask(self, batch_size, context_length, anchors):
        # This is the size of one boolean mask, not an estimate of peak HBM.
        physical = min(self._effective_chunk("npu") or anchors, anchors)
        query_length = physical * self.block_size
        mask_bytes = batch_size * query_length * (context_length + query_length)
        if not self._warned_dense_mask and (
            mask_bytes >= 64 * 1024**2
            or (batch_size >= 16 and anchors >= 512 and context_length >= 3072)
        ):
            self._warned_dense_mask = True
            logger.warning(
                "DSpine dense attention mask requires %.1f MiB before attention "
                "workspaces (batch=%s, context=%s, sampled anchors=%s, "
                "anchors per group=%s). Chunking still retains outputs for all "
                "anchors. If memory is tight reduce batch_size_per_gpu or "
                "dflash_num_anchors. In standalone training a smaller positive "
                "dspine_anchor_chunk only bounds the size of each attention group.",
                mask_bytes / 1024**2,
                batch_size,
                context_length,
                anchors,
                physical,
            )

    def forward(
        self,
        input_ids,
        label_ids,
        label_mask,
        attention_mask,
        hidden_states,
        target_last_hidden_states,
        lm_head_weight,
        optimizer_step,
        *,
        actor_embedding_rows=None,
        sample_seed=None,
        ce_only=False,
        window_ce_stats=None,
        reduce_statistics=None,
        padding_rank=False,
    ):
        model = self.draft_model
        if input_ids.ndim != 2:
            raise ValueError("DSpine input_ids must have shape [batch, context_length]")
        bsz, ctx_len = input_ids.shape
        if attention_mask.shape != input_ids.shape:
            raise ValueError("DSpine attention_mask must match input_ids")
        if label_ids.shape not in ((bsz, ctx_len), (bsz, ctx_len + 1)):
            raise ValueError(
                "DSpine label_ids must match input_ids with at most one trailing label"
            )
        if label_mask.shape != label_ids.shape:
            raise ValueError("DSpine label_mask must match label_ids")
        width = model.config.target_hidden_size
        if hidden_states.shape != (bsz, ctx_len, width * model.num_context_layers):
            raise ValueError(
                "DSpine requires all configured auxiliary layers in checkpoint order"
            )
        if target_last_hidden_states is None or target_last_hidden_states.shape != (
            bsz,
            ctx_len,
            width,
        ):
            raise ValueError(
                "DSpine requires normalized, aligned target_last_hidden_states"
            )
        if tuple(lm_head_weight.shape) != (model.config.vocab_size, model.hidden_size):
            raise ValueError("DSpine requires the full target vocabulary head")
        device = input_ids.device
        generator = (
            None
            if sample_seed is None
            else torch.Generator(device=device).manual_seed(sample_seed)
        )
        blocks = prepare_blocks(
            label_ids,
            label_mask,
            attention_mask,
            self.num_anchors,
            self.block_size,
            model.mask_token_id,
            generator,
        )
        positions = blocks.positions.flatten(1)
        qlen = positions.shape[1]
        nblocks = blocks.anchors.shape[1]
        if device.type == "npu":
            self._check_dense_mask(bsz, ctx_len, nblocks)
        p = (
            replacement_probability(optimizer_step, self.schedule_steps, self.schedule)
            if self.training and self.use_teacher_codes
            else 0.0
        )
        # All logical anchors and teacher replacements are chosen once per update.
        selected = None
        if p > 0:
            selected = (
                torch.rand(blocks.keep.shape, device=device, generator=generator) < p
            ) & blocks.keep

        context_feature = model.extract_context_feature(hidden_states.detach())
        context_positions = torch.arange(ctx_len, device=device).expand(bsz, -1)
        context_valid = attention_mask.bool()
        chunk = self._effective_chunk(device.type)
        chunked = bool(chunk and nblocks > chunk)

        def forward_blocks(context, start, stop):
            # Anchors share target context but never attend to another anchor's draft.
            # Build the mask inside the checkpoint to avoid saving any dense masks.
            group = slice(start, stop)
            group_positions = blocks.positions[:, group].flatten(1)
            group_len = group_positions.size(1)
            visible = causal_block_visibility(
                blocks.anchors[:, group],
                blocks.keep[:, group],
                context_valid,
                self.block_size,
            )
            block_mask = dense = None
            if input_ids.is_cuda:
                from verl_speco.models.dflash.flex_attention import (
                    compile_friendly_create_block_mask,
                )

                # On CUDA, compiling the varying per-chunk mask closures can
                # produce incorrect backward gradients (PyTorch 2.8). Retain
                # FlexAttention, but construct chunked masks eagerly.
                if chunked:
                    from torch.nn.attention.flex_attention import create_block_mask

                    make_mask = create_block_mask
                else:
                    make_mask = compile_friendly_create_block_mask
                block_mask = make_mask(
                    visible, bsz, None, group_len, ctx_len + group_len, device
                )
            else:
                row = torch.arange(bsz, device=device)[:, None, None]
                query = torch.arange(group_len, device=device)[None, :, None]
                key = torch.arange(ctx_len + group_len, device=device)[None, None, :]
                dense = visible(row, None, query, key)[:, None]
            replace_masks = (
                {}
                if selected is None
                else {layer: selected[:, group] for layer in self.teacher_layers}
            )
            noisy_ids = blocks.noisy_ids[:, group].flatten(1)
            noise_embedding = None
            if actor_embedding_rows is not None:
                ids, rows = actor_embedding_rows
                noise_embedding = nn.functional.embedding(
                    torch.searchsorted(ids, noisy_ids), rows
                )
            result = model(
                noisy_ids,
                context,
                group_positions,
                context_positions,
                block_mask=block_mask,
                dense_attention_mask=dense,
                noise_embedding=noise_embedding,
                block_token_ids=blocks.target_ids[:, group],
                replace_masks=replace_masks,
                return_dspine_output=not ce_only,
                refine_predecessor_ids=blocks.predecessors[:, group].flatten(1),
            )
            if ce_only:
                return result
            return result.hidden_states, result.refined_hidden, result.layer_features

        if chunked:
            if not self._logged_chunked_forward:
                logger.info(
                    "DSPINE_ANCHOR_CHUNK_ACTIVE sampled_shape=%s chunk=%s logical_step=%s",
                    nblocks,
                    chunk,
                    optimizer_step,
                )
                self._logged_chunked_forward = True
            pieces = []
            for start in range(0, nblocks, chunk):
                stop = min(start + chunk, nblocks)
                if torch.is_grad_enabled():
                    # Explicit bounds survive backward recomputation. This attention path
                    # has no dropout and all random choices were made outside this closure.
                    piece = checkpoint(
                        forward_blocks,
                        context_feature,
                        start,
                        stop,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    piece = forward_blocks(context_feature, start, stop)
                pieces.append(piece)
            if ce_only:
                draft_hidden = torch.cat(pieces, dim=1)
            else:
                hidden, refined, features = zip(*pieces)
                draft_hidden = torch.cat(hidden, dim=1)
                draft_refined = torch.cat(refined, dim=1)
                layer_features = torch.cat(features, dim=2)
                del hidden, refined, features
            # Drop the individual checkpoint outputs before the projection.
            del pieces, piece
        else:
            output = forward_blocks(context_feature, 0, nblocks)
            if ce_only:
                draft_hidden = output
            else:
                draft_hidden, draft_refined, layer_features = output
            del output
        active_rows = blocks.scored.reshape(-1).nonzero(as_tuple=True)[0]
        # All ranks traverse the same model graph, even if the current rank's
        # batch contains no valid adjacent pair and contributes zero gradient.
        if active_rows.numel() == 0:
            active_rows = active_rows.new_zeros(1)
        row_batch = active_rows // qlen
        teacher_pos = (positions.reshape(-1)[active_rows] - 1).clamp(0, ctx_len - 1)
        # Embeddings accept int32 IDs, but both CE passes require int64 targets.
        targets = blocks.target_ids.reshape(-1)[active_rows].long()
        hidden_rows = draft_hidden.flatten(0, 1)[active_rows]
        del draft_hidden
        slots = active_rows % self.block_size
        active = blocks.scored.reshape(-1)[active_rows]
        if ce_only:
            return backbone_ce_statistics(
                hidden_rows,
                targets,
                slots,
                active,
                lm_head_weight,
                self.gamma,
                self.chunk_size,
            )
        beta = (
            min(optimizer_step / self.warmup_steps, 1.0) if self.warmup_steps else 1.0
        )
        refined_rows = draft_refined.flatten(0, 1)[active_rows]
        feature_rows = layer_features.flatten(1, 2).index_select(1, active_rows)
        del draft_refined, layer_features
        total, stats = dspine_loss(
            hidden_rows,
            refined_rows,
            feature_rows,
            model.token_codes(targets),
            target_last_hidden_states[row_batch, teacher_pos],
            targets,
            slots,
            active,
            lm_head_weight,
            block_size=self.block_size,
            top_k=self.top_k,
            chunk_size=self.chunk_size,
            gamma=self.gamma,
            alignment_beta=beta,
            refinement_weight=self.refinement_weight,
            window_ce_stats=window_ce_stats,
            reduce_statistics=reduce_statistics,
        )
        # SpecForge reduces the summed objective per input sequence. Position
        # diagnostics remain normalized by the actual number of scored tokens.
        count = stats["count_per_position"]
        return {
            "total_local_ploss": total,
            "total_local_vloss": total.new_zeros(()),
            # Real sequences with no supervised pair count in a nonempty
            # window. A synthetic padding rank or an entirely empty update does not.
            "local_num_tokens": (stats["window_ce_weight"] > 0).float()
            * (0 if padding_rank else bsz),
            "p_weight": 1.0,
            "v_weight": 0.0,
            "accuracy": stats["correct_count"] / stats["eval_token_count"].clamp_min(1),
            "loss_per_position": stats["loss_sum_per_position"] / count.clamp_min(1),
            "acc_per_position": stats["correct_per_position"] / count.clamp_min(1),
            "count_per_position": count,
            "diagnostics": stats,
        }


class DSpineTrainerBackend(DFlashTrainerBackend):
    actor_input_embedding: torch.Tensor | None = None
    target_model_cache_sha256: str | None = None
    allow_legacy_features = False
    _warned_legacy_features = False

    def __init__(self, config, target_model_config):
        super().__init__(config, target_model_config)
        # The trainer chooses its sharding mesh before calling build_model().
        drafter = getattr(getattr(config, "rollout", None), "drafter", None)
        training = getattr(drafter, "training", {})
        mode = training.get("mode", "offline")
        if mode not in {"offline", "online"}:
            raise ValueError(f"Unsupported DSpine training mode: {mode}")
        self.requires_actor_snapshot = mode == "online"
        if self.requires_actor_snapshot and training.get("use_data_buffer", False):
            raise ValueError("Online DSpine requires current-step features only")

    @property
    def model_type(self):
        return "dspine"

    def setup_optimizer(self, drafter_model, drafter_train_config):
        # Online publication keeps a full actor snapshot alive. Avoid AdamW's
        # foreach intermediates in that mode without mutating shared Hydra cfg.
        return build_drafter_optimizer(
            drafter_model,
            drafter_train_config,
            adamw_foreach=False if self.requires_actor_snapshot else None,
        )

    def build_model(self):
        spec_path = self.config.rollout.drafter.model_path
        target_path = self.config.model.path
        training = self.config.rollout.drafter.training
        config = DSpineConfig.from_pretrained(spec_path)
        self.mask_token_id = config.mask_token_id
        target_config = self._get_target_hf_config()
        if not self.requires_actor_snapshot:
            from verl_speco.trainer.target_feature_replay import (
                dspine_target_fingerprint,
            )

            self.target_fingerprint = dspine_target_fingerprint(target_path)
        text = getattr(target_config, "text_config", target_config)
        dimensions = (text.hidden_size, text.vocab_size, text.num_hidden_layers)
        if dimensions != (
            config.target_hidden_size,
            config.vocab_size,
            config.num_target_layers,
        ):
            raise ValueError(
                f"DSpine checkpoint dimensions disagree with target (hidden, vocab, layers)={dimensions}"
            )
        if training.get("use_logits", False) or training.get("packing", {}).get(
            "enable", False
        ):
            raise ValueError("DSpine requires unpacked target hidden-state supervision")
        if training.get("dflash_block_size", config.block_size) != config.block_size:
            raise ValueError("DSpine block size must match the draft checkpoint")

        draft_model = DSpineDraftModel(config)
        load_dspine_checkpoint(draft_model, spec_path)
        draft_model.load_embedding(target_path)
        draft_model.freeze_embedding()
        self.target_lm_head = self._build_target_lm_head(target_path, target_config)
        return DSpineTrainingModel(draft_model, training), config

    @staticmethod
    def check_full_draft(draft) -> None:
        """Reject a frozen decoder or trainable target embedding before sharding."""
        if draft.embed_tokens.weight.requires_grad:
            raise RuntimeError("DSpine target embedding must remain frozen")
        trainable = 0
        for name, parameter in draft.named_parameters():
            if parameter is draft.embed_tokens.weight:
                continue
            if not parameter.requires_grad:
                raise RuntimeError(f"Unexpected frozen DSpine draft parameter: {name}")
            trainable += parameter.numel()
        logger.info(
            "DSPINE_FULL_DRAFT_OK trainable=%s decoder_layers=%s",
            trainable,
            len(draft.layers),
        )

    @staticmethod
    def check_shards(model, mesh) -> None:
        """Verify FSDP2 placement before allocating the optimizer state."""
        shard_size = mesh.size()
        total = local = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            placements: tuple[Any, ...] = getattr(parameter, "placements", ())
            if (
                len(placements) != 1
                or not placements[0].is_shard()
                or parameter.device_mesh != mesh
            ):
                raise RuntimeError(f"Expected full DSpine FSDP2 sharding for {name}")
            total += parameter.numel()
            local += parameter.to_local().numel()
        if not local or (shard_size > 1 and local >= total):
            raise RuntimeError(f"Invalid DSpine trainable shard {local}/{total}")
        logger.info(
            "DSPINE_FSDP_OK shard_size=%s rank=%s local_trainable=%s global_trainable=%s",
            shard_size,
            dist.get_rank(),
            local,
            total,
        )

    @staticmethod
    def shard_mesh(mesh, strategy: str):
        # HSDP on (dp, 1) would shard over the singleton SP dimension.
        # Use the existing DP group for FSDP2 and leave sample routing
        # and metric reduction on the original two-dimensional mesh.
        if (
            strategy != "fsdp2"
            or mesh is None
            or mesh.mesh_dim_names != ("dp", "sp")
            or mesh.mesh.tolist() != [[rank] for rank in range(dist.get_world_size())]
        ):
            raise ValueError(
                "Online DSpine requires FSDP2 and TP1 replicas in rank order"
            )
        return mesh["dp"]

    @staticmethod
    def stage_embedding(
        weight,
        input_embedding,
        *,
        target_head,
        global_step,
        row_indices,
        source_vocab_size,
        synchronous: bool,
    ) -> torch.Tensor:
        """Accept only a full embedding paired with a full head from the same step."""
        if not synchronous:
            raise ValueError("DSpine requires synchronous old-logprob capture")
        if (
            type(global_step) is not int
            or global_step < 0
            or row_indices is not None
            or weight.ndim != 2
            or not weight.is_floating_point()
            or (target_head is not None and weight.shape != target_head.weight.shape)
            or not isinstance(input_embedding, torch.Tensor)
            or not input_embedding.is_floating_point()
            or input_embedding.shape != weight.shape
            or (
                source_vocab_size is not None
                and (
                    type(source_vocab_size) is not int
                    or source_vocab_size != weight.size(0)
                )
            )
        ):
            raise ValueError(
                "DSpine requires matching full actor input embedding and LM head snapshots"
            )
        return input_embedding.detach().cpu().contiguous()

    @staticmethod
    def validate_snapshot(
        batch,
        step: int,
        *,
        applied: int | None,
        embedding,
        device,
        group,
    ) -> None:
        """Fail all FSDP ranks before forward if a capture or actor version differs."""
        captures = batch.get("_speco_dspine_capture_steps")
        valid = (
            applied == step
            and captures
            and all(version == applied for version in captures)
            and embedding is not None
        )
        # Reduce min(version) and -max(version) together. A missing or stale
        # local pair contributes -1 so that peers also avoid entering FSDP.
        version = step if valid else -1
        bounds = torch.tensor([version, -version], dtype=torch.int64, device=device)
        if group is not None:
            dist.all_reduce(bounds, op=dist.ReduceOp.MIN, group=group)
        minimum, negative_maximum = bounds.tolist()
        if minimum < 0 or minimum != -negative_maximum:
            raise RuntimeError(
                f"DSpine actor snapshot mismatch: step={step}, captures={captures}, applied={applied}, "
                f"rank range=[{minimum}, {-negative_maximum}]"
            )

    def _validate_offline_features(self, items):
        for item in items:
            if str(item.get("algorithm", "")).strip().upper() != "DSPINE":
                raise ValueError(
                    "DSpine requires features captured for the DSPINE algorithm"
                )
            captured = item.get("target_model_cache_sha256")
            fingerprint = item.get("target_config_sha256")
            if captured is None:
                if not self.allow_legacy_features:
                    raise ValueError(
                        "DSpine features lack a verified target identity. Recapture them "
                        "or set dspine_allow_legacy_features=true for trusted legacy "
                        "features on the same mount."
                    )
                source = item.get("target_model_path")
                if (
                    not source
                    or Path(source).resolve() != Path(self.config.model.path).resolve()
                ):
                    raise ValueError("Legacy DSpine feature target path differs")
                if not fingerprint:
                    raise ValueError("Legacy DSpine features lack a target config hash")
                if not self._warned_legacy_features:
                    logger.warning(
                        "Legacy DSpine features only bind the target path and config. "
                        "The original target weights cannot be verified."
                    )
                    self._warned_legacy_features = True
            elif (
                not isinstance(captured, str)
                or captured != self.target_model_cache_sha256
            ):
                raise ValueError(
                    "DSpine capture and training target model contents differ"
                )
            if fingerprint is not None and fingerprint != self.target_fingerprint:
                raise ValueError(
                    "DSpine capture and training target config fingerprints differ"
                )

    @staticmethod
    def mask_invalid_labels(batch, bad_target_rows):
        # Hidden row p supervises label p+1, including the trailing label.
        mask_key = "label_mask" if "label_mask" in batch else "loss_mask"
        mask = batch[mask_key].clone()
        rows = min(bad_target_rows.size(1), mask.size(1) - 1)
        mask[:, 1 : rows + 1].masked_fill_(bad_target_rows[:, :rows], 0.0)
        batch[mask_key] = mask

    def preprocess_individual_items(self, items, device, model_config):
        if self.requires_actor_snapshot:
            if not 0 <= self.mask_token_id < model_config.vocab_size:
                raise ValueError(
                    "Online DSpine mask token ID outside the actor vocabulary"
                )
        else:
            self._validate_offline_features(items)
        for item in items:
            if self.requires_actor_snapshot:
                step = item.get("global_step")
                if type(step) is not int or step < 0:
                    raise ValueError(
                        "Online DSpine capture requires a non-negative global_step"
                    )
            if item.get("hidden_states_layout") != "dflash_aux_plus_last":
                raise ValueError(
                    "DSpine requires dflash_aux_plus_last with normalized final target hidden states"
                )
            if item.get("last_hidden_state_norm") != "target_final_norm":
                raise ValueError(
                    "DSpine requires normalized final target hidden states"
                )
            layer_ids = item.get("target_layer_ids")
            if layer_ids is None or list(layer_ids) != list(
                model_config.target_layer_ids
            ):
                raise ValueError(
                    f"DSpine capture layer IDs {layer_ids} disagree with checkpoint {model_config.target_layer_ids}"
                )
            hidden = item["hidden_states"]
            layers = hidden if isinstance(hidden, (list, tuple)) else [hidden]
            validate_dspine_dtypes(item["input_ids"], layers)
            if self.requires_actor_snapshot:
                # Validate before the batch-readiness vote. A bad local index
                # must not strand other ranks in the first FSDP all-gather.
                ids = item["input_ids"]
                if ((ids < 0) | (ids >= model_config.vocab_size)).any():
                    raise ValueError(
                        "Online DSpine token ID outside the actor vocabulary"
                    )
        return super().preprocess_individual_items(items, device, model_config)

    def prepare_accumulation_window(
        self, model, batches, step, device, reduce_statistics
    ):
        """Stage each crop once and replay its anchor and teacher draws for backward."""
        staged = []
        statistics = torch.zeros(2, device=device, dtype=torch.float32)
        for batch in batches:
            if batch is None:
                return []
            seed = int(torch.randint(2**32, (), dtype=torch.int64).item())
            with (
                torch.no_grad(),
                torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16),
            ):
                statistics += self.compute_loss(
                    model,
                    {**batch, "optimizer_step": step},
                    0,
                    ce_only=True,
                    sample_seed=seed,
                )
            saved = {
                key: value.cpu() if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            saved["_speco_dspine_sample_seed"] = seed
            staged.append(saved)
            del batch
        statistics, _ = reduce_statistics(statistics)
        if not statistics[1].item():
            return []
        for saved in staged:
            saved["_speco_dspine_window_ce"] = statistics
        return staged

    def window_loss_options(self, batch, accumulation_steps, reduce_statistics):
        stats = batch.get("_speco_dspine_window_ce")
        if accumulation_steps > 1 and stats is None:
            raise ValueError(
                "DSpine accumulation needs CE statistics for the entire optimizer window"
            )
        return {
            "reduce_statistics": reduce_statistics,
            "window_ce_stats": stats,
            "sample_seed": batch.get("_speco_dspine_sample_seed"),
            "padding_rank": batch.get("_speco_sample_count") == 0,
        }

    def compute_loss(self, model, batch, _current_pad_size, **objective_options):
        if getattr(self, "use_ulysses_sp", False):
            raise NotImplementedError(
                "DSpine training does not support Ulysses sequence parallelism"
            )
        if batch.get("document_ids") is not None or batch.get(
            "last_hidden_state_norm"
        ) not in (None, "target_final_norm"):
            raise ValueError(
                "DSpine expects unpacked sequences with normalized final target hidden states"
            )
        if self.target_lm_head is None:
            raise ValueError("DSpine requires the frozen target lm_head")
        labels = batch.get("label_ids", batch["input_ids"])
        if self.requires_actor_snapshot:
            if self.actor_input_embedding is None:
                raise RuntimeError(
                    "DSpine requires the actor embedding for the capture step"
                )
            # Every noisy token is a label or the mask. Select only these rows
            # on the host before FSDP can materialize the entire table on device.
            ids = torch.unique(
                torch.cat(
                    (
                        labels.clamp_min(0).flatten(),
                        labels.new_tensor([self.mask_token_id]),
                    )
                )
            )
            rows = self.actor_input_embedding.index_select(0, ids.cpu())
            objective_options["actor_embedding_rows"] = ids, rows.to(labels.device)
        return model(
            input_ids=batch["input_ids"],
            label_ids=labels,
            label_mask=batch.get("label_mask", batch["loss_mask"]),
            attention_mask=batch["attention_mask"],
            hidden_states=batch["hidden_states"],
            target_last_hidden_states=batch.get("target_last_hidden_states"),
            lm_head_weight=self.target_lm_head.fc.weight,
            optimizer_step=batch["optimizer_step"],
            **objective_options,
        )
