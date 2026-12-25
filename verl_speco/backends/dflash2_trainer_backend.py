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

import logging
import os
from copy import deepcopy

from huggingface_hub import snapshot_download
import torch
import torch.nn.functional as F

from verl_speco.backends.dflash_trainer_backend import (
    DFlashTrainerBackend,
    DFlashTrainingModel,
    _sliding_window_config,
)
from verl_speco.data.prepare_policy import resolve_dflash2_block_size
from verl_speco.models.dflash import resolve_rope_theta
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
from verl_speco.producer.target_config import (
    extract_target_text_config,
    find_broken_cached_hub_target_config,
    find_broken_local_target_config,
    has_local_or_cached_target_config,
    resolve_target_local_files_only,
    target_uses_final_norm,
)
from verl_speco.trainer.checkpoint import log_drafter_checkpoint_step

logger = logging.getLogger(__name__)

# Substrings that mark a parameter as belonging to one of the two modules DFlash2
# adds on top of the DFlash backbone.
_DFLASH2_MODULE_KEY_MARKERS = ("attention_conv.", "mlp_conv.", "candidate_selector.")


def _is_dflash2_module_key(key: str) -> bool:
    return any(marker in key for marker in _DFLASH2_MODULE_KEY_MARKERS)


class DFlash2TrainingModel(DFlashTrainingModel):
    """DFlash training wrapper plus the DFlash2 candidate-selector objective.

    The dynamic convolutions live inside the draft model, so they are already
    exercised by the inherited CE path. Only the selector needs its own loss: it
    learns to re-rank the drafter's own top-k candidates using the previous
    token, which at training time is teacher-forced to the ground truth.
    """

    _no_split_modules = ["DFlashDecoderLayer"]
    _auxiliary_on_empty = True

    def __init__(self, *args, selector_loss_weight: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.selector_loss_weight = float(selector_loss_weight)
        if self.loss_mode != "full_vocab":
            raise ValueError(
                "DFlash2's candidate selector scores real vocabulary ids, so it "
                f"requires loss_mode='full_vocab'; got {self.loss_mode!r}. A "
                "restricted/sampled vocabulary would make the selector's "
                "candidate ids meaningless."
            )

    def _auxiliary_loss(
        self,
        *,
        input_ids,
        safe_label_indices,
        active_mask,
        active_hidden,
        active_logits,
        active_targets,
        active_weights,
        loss_scale=None,
    ):
        selector = self.draft_model.candidate_selector
        if self.selector_loss_weight <= 0:
            return None, {}

        device = active_hidden.device
        if active_logits is None:
            # Keep the selector in the DDP graph on padding ranks and windows
            # where all labels were masked.
            active_logits = active_hidden.new_empty(
                (0, selector.successor_codebook.num_embeddings)
            )
        top_k = min(selector.top_k, active_logits.shape[-1])
        # Detach the backbone inputs. The selector is an auxiliary head that
        # re-ranks whatever the drafter already produced, so its objective must
        # not reshape the drafter itself: torch.topk passes gradient through the
        # selected logits, and hidden_projection would otherwise push gradient
        # back through the backbone as well. Leaving them attached also breaks
        # any DFlash/DFlash2 comparison, because the two backbones would then be
        # trained under different effective objectives rather than differing
        # only by architecture.
        unary, candidates = torch.topk(
            active_logits.detach(), top_k, dim=-1, sorted=False
        )
        selector_hidden = active_hidden.detach()

        # Teacher-forced predecessor: the token immediately before the slot this
        # row predicts. Block-relative position 0 is the anchor and never carries
        # loss weight, so index - 1 stays inside the sequence for every active row.
        predecessor_indices = (safe_label_indices - 1).clamp(
            min=0, max=max(input_ids.size(1) - 1, 0)
        )
        flat_predecessor_indices = predecessor_indices.flatten(1)
        predecessor_ids = torch.gather(input_ids, 1, flat_predecessor_indices)
        predecessor_ids = predecessor_ids.reshape(-1)[active_mask]

        scores = selector.pair_scores(
            selector_hidden, unary.float(), candidates, predecessor_ids
        )

        # The selector can only learn on rows whose ground truth survived the
        # drafter's own top-k; elsewhere there is no correct choice to make.
        # Those rows are zero-weighted rather than sliced out, so the autograd
        # graph covers the same parameters on every rank. Slicing here would
        # make the selector parameters receive gradients only on the ranks that
        # happened to have coverage this step, which desyncs the FSDP2/DDP
        # gradient reduction.
        target_hits = candidates == active_targets.unsqueeze(-1)
        learnable = target_hits.any(dim=-1)
        # argmax over an all-False row yields 0; the row is masked out below.
        row_targets = torch.argmax(target_hits.int(), dim=-1)
        per_row = F.cross_entropy(scores, row_targets, reduction="none")
        finite = torch.isfinite(per_row)
        per_row = torch.where(finite, per_row, torch.zeros_like(per_row))
        row_weights = (
            active_weights.float()
            * learnable.to(torch.float32)
            * finite.to(torch.float32)
        )
        loss_sum = (per_row * row_weights).sum()
        weight_count = row_weights.sum()
        selector_loss = loss_sum / weight_count.clamp_min(1e-6)

        with torch.no_grad():
            scored = learnable & finite
            # Control for the selector's own accuracy. S_t(a, b) starts from the
            # drafter's logit U_t(b), so once the backbone ranks the truth first
            # on its own the selector scores perfectly without the bilinear term
            # having learned anything. Measuring the unary-only ranking on the
            # same rows is what isolates the selector's actual contribution:
            # the lift is selector_correct_count - selector_base_correct_count.
            metrics = {
                "selector_loss": selector_loss.detach().float(),
                "selector_loss_sum": loss_sum.detach().float(),
                "selector_weight_count": weight_count.detach().float(),
                "selector_correct_count": (
                    (torch.argmax(scores, dim=-1) == row_targets) & scored
                )
                .float()
                .sum(),
                "selector_base_correct_count": (
                    (torch.argmax(unary, dim=-1) == row_targets) & scored
                )
                .float()
                .sum(),
                "selector_token_count": scored.float().sum(),
                "selector_coverage_count": learnable.float().sum(),
                "selector_active_count": torch.tensor(
                    float(active_targets.numel()), dtype=torch.float32, device=device
                ),
            }
        loss = selector_loss if loss_scale is None else loss_sum * loss_scale
        return self.selector_loss_weight * loss, metrics


class DFlash2TrainerBackend(DFlashTrainerBackend):
    # Upstream z-lab DFlash2 checkpoints store the two selector codebooks as bare
    # ``nn.Parameter`` tensors, while this overlay holds them in ``nn.Embedding``
    # modules, whose state dict spells the same tensor with a trailing
    # ``.weight``. Every other DFlash2 parameter name matches upstream exactly.
    # Publish-side inverse: vllm_runtime._dflash2_engine_param_name — keep the
    # two in sync when adding aliases here.
    _CHECKPOINT_KEY_ALIASES = {
        "candidate_selector.predecessor_codebook": (
            "candidate_selector.predecessor_codebook.weight"
        ),
        "candidate_selector.successor_codebook": (
            "candidate_selector.successor_codebook.weight"
        ),
    }

    @property
    def model_type(self):
        return "dflash2"

    def _training_value(self, training_cfg, dflash2_key: str, dflash_key: str, default):
        value = training_cfg.get(dflash2_key, None)
        if value is not None:
            return value
        return training_cfg.get(dflash_key, default)

    def _normalize_draft_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        # Enforce uniform ``model.`` vs unprefixed layout across DFlash2 keys
        # (matching ``DFlash2DraftModel.from_pretrained``) before stripping
        # wrapper prefixes and checking collisions.
        wrapper_prefixes = (
            "_orig_mod.draft_model.",
            "module.draft_model.",
            "draft_model.",
            "module.",
        )
        model_prefixed: list[str] = []
        unprefixed_core: list[str] = []
        for key in state_dict:
            stripped = key
            for prefix in wrapper_prefixes:
                if stripped.startswith(prefix):
                    stripped = stripped[len(prefix) :]
                    break
            if stripped.startswith("model."):
                model_prefixed.append(key)
            elif (
                stripped.startswith("layers.")
                or stripped
                in {
                    "fc.weight",
                    "hidden_norm.weight",
                    "norm.weight",
                    "embed_tokens.weight",
                }
                or _is_dflash2_module_key(stripped)
            ):
                unprefixed_core.append(key)
        if model_prefixed and unprefixed_core:
            raise ValueError(
                "Mixed 'model.'-prefixed and unprefixed DFlash2 checkpoint keys: "
                f"prefixed={sorted(model_prefixed)[:4]} "
                f"unprefixed={sorted(unprefixed_core)[:4]}"
            )
        return super()._normalize_draft_state_dict(state_dict)

    def _validate_normalized_state(
        self, draft_model, normalized_state, model_path: str
    ) -> None:
        """Fail loud when a checkpoint has partial, renamed, or mismatched weights.

        Validates names AND tensor shapes of all required backbone weights and
        all DFlash2-specific weights (dynamic convolutions + candidate selector)
        before ``load_state_dict(..., strict=False)`` runs, so a renamed or
        shape-mismatched tensor can never be silently dropped into a cold-start
        or randomly initialized parameter. A checkpoint carrying a complete
        backbone and zero DFlash2 keys is still accepted (legitimate plain
        DFlash warm-start).
        """
        model_state = draft_model.state_dict()
        expected_dflash2 = {key for key in model_state if _is_dflash2_module_key(key)}
        expected_backbone = {
            key
            for key in model_state
            if key != "embed_tokens.weight" and key not in expected_dflash2
        }

        missing_backbone = sorted(expected_backbone.difference(normalized_state))
        if missing_backbone:
            raise ValueError(
                "Incomplete DFlash2 backbone checkpoint: "
                f"missing={missing_backbone[:8]}"
                f"{'...' if len(missing_backbone) > 8 else ''} "
                f"model_path={model_path}"
            )
        mismatched_backbone = [
            (key, tuple(normalized_state[key].shape), tuple(model_state[key].shape))
            for key in sorted(expected_backbone)
            if tuple(normalized_state[key].shape) != tuple(model_state[key].shape)
        ]
        if mismatched_backbone:
            raise ValueError(
                "DFlash2 checkpoint has shape-mismatched backbone weights: "
                f"mismatched={mismatched_backbone[:8]} model_path={model_path}"
            )

        if "embed_tokens.weight" in normalized_state:
            actual_embed_shape = tuple(normalized_state["embed_tokens.weight"].shape)
            expected_embed_shape = tuple(model_state["embed_tokens.weight"].shape)
            if actual_embed_shape != expected_embed_shape:
                raise ValueError(
                    "DFlash2 checkpoint has shape-mismatched embed_tokens.weight: "
                    f"checkpoint={actual_embed_shape} model={expected_embed_shape} "
                    f"model_path={model_path}"
                )
        elif getattr(draft_model.config, "has_embed_tokens", True) is not False:
            raise ValueError(
                f"DFlash2 checkpoint {model_path!r} is missing 'embed_tokens.weight' "
                "and config does not declare has_embed_tokens=False."
            )

        mismatched_dflash2 = [
            (key, tuple(normalized_state[key].shape), tuple(model_state[key].shape))
            for key in sorted(expected_dflash2.intersection(normalized_state))
            if tuple(normalized_state[key].shape) != tuple(model_state[key].shape)
        ]
        if mismatched_dflash2:
            raise ValueError(
                "DFlash2 checkpoint has shape-mismatched DFlash2 module weights "
                "(refusing to drop mismatched tensors and leave them randomly "
                f"initialized): mismatched={mismatched_dflash2[:8]} "
                f"model_path={model_path}"
            )

        allowed_keys = expected_backbone | expected_dflash2 | {"embed_tokens.weight"}
        unexpected = sorted(set(normalized_state) - allowed_keys)
        valid_present = {
            key
            for key in expected_dflash2
            if key in normalized_state
            and tuple(normalized_state[key].shape) == tuple(model_state[key].shape)
        }
        if valid_present and valid_present != expected_dflash2:
            raise ValueError(
                "DFlash2 checkpoint carries only part of the DFlash2 modules under the "
                "expected parameter names, so the rest would silently stay at their "
                f"cold-start values: missing={sorted(expected_dflash2 - valid_present)} "
                f"unrecognized={unexpected[:8]} model_path={model_path}. Add the "
                "renamed keys to DFlash2TrainerBackend._CHECKPOINT_KEY_ALIASES."
            )
        if unexpected:
            raise ValueError(
                "DFlash2 checkpoint contains unrecognized or renamed keys "
                "(refusing to silently drop tensors): "
                f"unrecognized={unexpected[:8]}"
                f"{'...' if len(unexpected) > 8 else ''} "
                f"model_path={model_path}. Add valid renamed keys to "
                "DFlash2TrainerBackend._CHECKPOINT_KEY_ALIASES."
            )
        draft_model._has_loaded_embed_tokens = "embed_tokens.weight" in normalized_state

    def _resolve_spec_model_path(self, spec_model_path) -> str | None:
        """Distinguish intentional cold start from an explicitly requested checkpoint."""
        if spec_model_path is None:
            return None
        raw_path = os.fspath(spec_model_path).strip()
        if not raw_path or raw_path.startswith("/path/to/"):
            return None
        if os.path.isdir(raw_path):
            config_path = os.path.join(raw_path, "config.json")
            if not os.path.isfile(config_path):
                raise FileNotFoundError(
                    f"DFlash2 drafter checkpoint directory {raw_path!r} is missing "
                    "config.json"
                )
            return raw_path
        if (
            os.path.isabs(raw_path)
            or raw_path.startswith(("./", "../", "~"))
            or os.path.exists(raw_path)
        ):
            raise FileNotFoundError(
                f"Explicitly configured DFlash2 drafter model_path {raw_path!r} "
                "does not exist; leave rollout.drafter.model_path empty for "
                "cold-start initialization."
            )
        local_files_only = resolve_target_local_files_only(
            self.config, self.target_model_config
        )
        resolved_dir = snapshot_download(
            repo_id=raw_path, local_files_only=local_files_only
        )
        config_path = os.path.join(resolved_dir, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Resolved DFlash2 drafter Hub snapshot {resolved_dir!r} for "
                f"{raw_path!r} is missing config.json"
            )
        return resolved_dir

    def _resolved_block_size(self, drafter_config) -> int:
        """Single source of truth for the block size.

        The convolutions are built from ``drafter_config.block_size`` while the
        training wrapper takes its own ``dflash2_block_size``. If those disagree
        the conv's notion of a block spans several anchor blocks, and its causal
        tap silently reads across an anchor boundary without tripping the
        block-multiple guard. Resolve once and apply to both.
        """
        training_cfg = self.config.rollout.drafter.training
        return resolve_dflash2_block_size(
            training_cfg, getattr(drafter_config, "block_size", 8)
        )

    def _build_fallback_config(self, target_hf_config):
        training_cfg = self.config.rollout.drafter.training
        target_text_config = extract_target_text_config(target_hf_config)
        hidden_size_cfg = self._training_value(
            training_cfg, "dflash2_hidden_size", "dflash_hidden_size", None
        )
        hidden_size = int(
            hidden_size_cfg
            if hidden_size_cfg is not None
            else target_text_config.hidden_size
        )
        num_context_layers = int(
            self._training_value(
                training_cfg, "dflash2_num_target_layers", "dflash_num_target_layers", 5
            )
        )
        target_num_hidden_layers = int(
            getattr(target_text_config, "num_hidden_layers", 36)
        )
        mask_token_id_cfg = self._training_value(
            training_cfg, "dflash2_mask_token_id", "dflash_mask_token_id", None
        )
        mask_token_id = int(
            mask_token_id_cfg
            if mask_token_id_cfg is not None
            else target_text_config.vocab_size - 1
        )
        target_layer_ids = self._training_value(
            training_cfg, "dflash2_target_layer_ids", "dflash_target_layer_ids", None
        )
        if target_layer_ids is not None:
            target_layer_ids = [int(layer_id) for layer_id in target_layer_ids]
            num_context_layers = len(target_layer_ids)
        else:
            from verl_speco.models.dflash import build_target_layer_ids

            target_layer_ids = build_target_layer_ids(
                num_context_layers, target_num_hidden_layers
            )
        target_head_dim = getattr(target_text_config, "head_dim", None)
        intermediate_size_cfg = self._training_value(
            training_cfg,
            "dflash2_intermediate_size",
            "dflash_intermediate_size",
            None,
        )
        target_intermediate_size = getattr(
            target_text_config, "intermediate_size", None
        )
        intermediate_size = int(
            intermediate_size_cfg
            if intermediate_size_cfg is not None
            else (
                target_intermediate_size
                if target_intermediate_size is not None
                else hidden_size * 4
            )
        )
        num_hidden_layers = int(
            self._training_value(
                training_cfg,
                "dflash2_num_hidden_layers",
                "dflash_num_hidden_layers",
                5,
            )
        )
        sliding_window = self._training_value(
            training_cfg, "dflash2_sliding_window", "dflash_sliding_window", None
        )
        return DFlash2Config(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=int(getattr(target_text_config, "num_attention_heads")),
            num_key_value_heads=int(
                getattr(
                    target_text_config,
                    "num_key_value_heads",
                    getattr(target_text_config, "num_attention_heads"),
                )
            ),
            head_dim=int(target_head_dim) if target_head_dim is not None else None,
            vocab_size=int(target_text_config.vocab_size),
            rms_norm_eps=float(getattr(target_text_config, "rms_norm_eps", 1e-6)),
            max_position_embeddings=int(
                getattr(target_text_config, "max_position_embeddings", 32768)
            ),
            rope_theta=resolve_rope_theta(target_text_config),
            num_target_layers=target_num_hidden_layers,
            num_context_layers=num_context_layers,
            target_hidden_size=int(target_text_config.hidden_size),
            target_num_hidden_layers=target_num_hidden_layers,
            target_layer_ids=target_layer_ids,
            mask_token_id=mask_token_id,
            block_size=int(training_cfg.get("dflash2_block_size", 8)),
            num_anchors=int(training_cfg.get("dflash2_num_anchors", 512)),
            loss_decay_gamma=float(training_cfg.get("dflash2_loss_decay_gamma", 7.0)),
            conv_kernel_size=int(training_cfg.get("dflash2_conv_kernel_size", 2)),
            conv_group_size=int(training_cfg.get("dflash2_conv_group_size", 16)),
            selector_rank=int(training_cfg.get("dflash2_selector_rank", 256)),
            selector_top_k=int(training_cfg.get("dflash2_selector_top_k", 16)),
            selector_loss_weight=float(
                training_cfg.get("dflash2_selector_loss_weight", 1.0)
            ),
            **_sliding_window_config(sliding_window, num_hidden_layers),
            architectures=["DFlash2DraftModel"],
        )

    def build_model(self):
        target_model_path = self.config.model.path
        spec_model_path = self.config.rollout.drafter.model_path
        resolved_spec_path = self._resolve_spec_model_path(spec_model_path)
        self.resolved_spec_model_path = resolved_spec_path
        target_hf_config = self._get_target_hf_config()
        normalized_state = None

        if resolved_spec_path is not None:
            drafter_config = DFlash2Config.from_dflash2_pretrained(resolved_spec_path)
            log_drafter_checkpoint_step(
                logger, resolved_spec_path, action="Loading DFlash2 drafter weights"
            )
            normalized_state = self._normalize_draft_state_dict(
                self._load_draft_state_dict(resolved_spec_path)
            )
        else:
            drafter_config = self._build_fallback_config(target_hf_config)

        if not isinstance(drafter_config, DFlash2Config):
            raise TypeError(
                f"DFlash2 config is not a DFlash2Config: {type(drafter_config)}"
            )
        drafter_config = self._normalize_dflash_config(
            drafter_config,
            target_hf_config,
            normalized_state,
            resolved_spec_path or "",
        )
        # Pin the config's block size to the one the trainer will use, so the
        # convolutions and the block layout cannot drift apart.
        block_size = self._resolved_block_size(drafter_config)
        drafter_config.block_size = block_size

        draft_model = DFlash2DraftModel(deepcopy(drafter_config))
        if resolved_spec_path is not None:
            self._load_draft_checkpoint(
                draft_model, resolved_spec_path, normalized_state=normalized_state
            )
        draft_model.load_embedding(target_model_path)
        draft_model.freeze_embedding()

        self.target_lm_head = self._build_target_lm_head(
            target_model_path, target_hf_config
        )
        training_cfg = self.config.rollout.drafter.training
        verifier_norm = None
        tq_expected = (
            training_cfg.get("transfer_queue", {}).get("expected_feature", {}) or {}
        )
        if (
            training_cfg.get("mode") == "offline"
            and (training_cfg.get("feature_store") or {}).get("type")
            in {"tq", "ray_reference"}
            and not training_cfg.get("use_logits", False)
            and tq_expected.get("payload_kind") == "vllm_reference"
            and tq_expected.get("hidden_states_layout") == "dflash_aux_plus_last"
        ):
            from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

            trust_remote_code = bool(
                self.config.model.get("trust_remote_code", False)
                if hasattr(self.config.model, "get")
                else getattr(self.config.model, "trust_remote_code", False)
            )
            verifier_norm = load_vllm_final_norm(
                target_model_path,
                dtype=torch.bfloat16,
                trust_remote_code=trust_remote_code,
                target_config=target_hf_config,
            )
        else:
            broken_reason = find_broken_local_target_config(
                target_model_path
            ) or find_broken_cached_hub_target_config(target_model_path)
            if broken_reason is not None:
                raise ValueError(
                    f"{broken_reason}; refusing to resolve DFlash2 verifier norm for "
                    f"{target_model_path!r}"
                )
            uses_final_norm = (
                target_uses_final_norm(target_model_path)
                if has_local_or_cached_target_config(target_model_path)
                else target_uses_final_norm(target_hf_config)
            )
            if uses_final_norm is False:
                verifier_norm = torch.nn.Identity().eval().requires_grad_(False)
        clip = training_cfg.get("hidden_state_clip_value", 1.0e4)
        training_model = DFlash2TrainingModel(
            draft_model=draft_model,
            verifier_norm=verifier_norm,
            target_hidden_clip_value=float(clip)
            if clip is not None and float(clip) > 0
            else None,
            block_size=block_size,
            num_anchors=int(
                training_cfg.get(
                    "dflash2_num_anchors", getattr(drafter_config, "num_anchors", 512)
                )
            ),
            loss_decay_gamma=float(
                training_cfg.get(
                    "dflash2_loss_decay_gamma",
                    getattr(drafter_config, "loss_decay_gamma", 7.0),
                )
            ),
            selector_loss_weight=float(
                training_cfg.get(
                    "dflash2_selector_loss_weight",
                    getattr(drafter_config, "selector_loss_weight", 1.0),
                )
            ),
        )
        if training_model.selector_loss_weight <= 0 and (
            (training_cfg.get("feature_store") or {}).get("type")
            in {"ray_reference", "tq"}
        ):
            # Standalone DDP expects every trainable parameter to enter backward.
            draft_model.candidate_selector.requires_grad_(False)
        return training_model, drafter_config


__all__ = ["DFlash2TrainerBackend", "DFlash2TrainingModel"]
