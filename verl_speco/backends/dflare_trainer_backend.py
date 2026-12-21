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
from typing import Any

import torch

from verl_speco.backends.dflash_trainer_backend import (
    DFlashTrainerBackend,
    DFlashTrainingModel,
    _sliding_window_config,
)
from verl_speco.backends.lr_scheduler import _RESUME_OPTIMIZER_STEPS_KEY
from verl_speco.models.dflash import build_target_layer_ids, resolve_rope_theta
from verl_speco.models.dflare import DFlareConfig, DFlareDraftModel
from verl_speco.trainer.checkpoint import log_drafter_checkpoint_step

logger = logging.getLogger(__name__)

_VALID_GAMMA_SCHEDULES = frozenset({"fixed", "linear", "epoch_step"})


def compute_dflare_decay_gamma(
    *,
    schedule: str,
    step: int,
    base_gamma: float,
    gamma_start: float = 4.5,
    gamma_max: float = 9.5,
    total_steps: int = 0,
    steps_per_epoch: int = 0,
    epoch_increment: float = 1.0,
) -> float:
    """Resolve the active exponential position-weight decay rate ``gamma``.

    Defaults to ``fixed`` (constant ``base_gamma``). ``linear`` implements
    Eq. (6) of the DFlare paper, and ``epoch_step`` implements Appendix A.1's
    per-epoch stepped schedule.
    """
    normalized = str(schedule or "fixed").strip().lower()
    if normalized not in _VALID_GAMMA_SCHEDULES:
        raise ValueError(
            f"Unsupported dflare_gamma_schedule={schedule!r}; expected one of "
            f"{sorted(_VALID_GAMMA_SCHEDULES)}"
        )
    if normalized == "fixed":
        return float(base_gamma)
    step_clamped = max(int(step), 0)
    if normalized == "linear":
        if int(total_steps) <= 0:
            raise ValueError(
                "dflare_gamma_schedule='linear' requires dflare_gamma_total_steps > 0, "
                f"got {total_steps}"
            )
        progress = min(step_clamped / float(total_steps), 1.0)
        return float(gamma_start) + progress * (float(gamma_max) - float(gamma_start))
    # normalized == "epoch_step"
    if int(steps_per_epoch) <= 0:
        raise ValueError(
            "dflare_gamma_schedule='epoch_step' requires dflare_gamma_steps_per_epoch > 0, "
            f"got {steps_per_epoch}"
        )
    epoch_idx = step_clamped // int(steps_per_epoch)
    gamma = float(gamma_start) + epoch_idx * float(epoch_increment)
    if float(gamma_max) > 0:
        gamma = min(gamma, float(gamma_max))
    return gamma


class DFlareTrainingModel(DFlashTrainingModel):
    """DFlare training wrapper built directly on top of ``DFlashTrainingModel``.

    Reuses the full DFlash block-diffusion training machinery (anchor sampling,
    FlexAttention / dense SDPA masks, CE / restricted_ce / sampled_ce, LK,
    D-PACE, VAT, Draft-OPD) while adding optional progressive position-weight
    decay scheduling (defaulting to ``fixed``) and layer-fusion diagnostics.
    """

    _no_split_modules = ["DFlareDecoderLayer"]

    def __init__(
        self,
        *args,
        gamma_schedule: str = "fixed",
        gamma_start: float = 4.5,
        gamma_max: float = 9.5,
        gamma_total_steps: int = 0,
        gamma_steps_per_epoch: int = 0,
        gamma_epoch_increment: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.gamma_schedule = str(gamma_schedule or "fixed").strip().lower()
        self.gamma_start = float(gamma_start)
        self.gamma_max = float(gamma_max)
        self.gamma_total_steps = int(gamma_total_steps)
        self.gamma_steps_per_epoch = int(gamma_steps_per_epoch)
        self.gamma_epoch_increment = float(gamma_epoch_increment)
        self._optimizer_step = 0
        # Validate schedule configuration upfront so misconfigured runs fail fast.
        self._effective_loss_decay_gamma()

    def set_optimizer_step(self, step: int) -> None:
        self._optimizer_step = max(int(step), 0)

    def advance_optimizer_step(self) -> None:
        self._optimizer_step += 1

    def _effective_loss_decay_gamma(self) -> float | None:
        if self.gamma_schedule == "fixed":
            return self.loss_decay_gamma
        return compute_dflare_decay_gamma(
            schedule=self.gamma_schedule,
            step=self._optimizer_step,
            base_gamma=float(self.loss_decay_gamma or 0.0),
            gamma_start=self.gamma_start,
            gamma_max=self.gamma_max,
            total_steps=self.gamma_total_steps,
            steps_per_epoch=self.gamma_steps_per_epoch,
            epoch_increment=self.gamma_epoch_increment,
        )

    def _cached_decay_weights(self, device: torch.device):
        if self.gamma_schedule == "fixed":
            return super()._cached_decay_weights(device)
        gamma = float(self._effective_loss_decay_gamma() or 0.0)
        k = self._cached_arange(
            "decay_positions", self.block_size, device, view_shape=(1, 1, -1)
        )
        return torch.exp(-(k - 1).clamp(min=0).float() / gamma)

    def forward(self, *args, **kwargs):
        (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            diagnostics,
        ) = super().forward(*args, **kwargs)
        with torch.no_grad():
            device = loss.device
            gamma = float(self._effective_loss_decay_gamma() or 0.0)
            diagnostics["decay_gamma"] = torch.tensor(
                gamma, dtype=torch.float32, device=device
            )
            diagnostics["dflare_metric_count"] = torch.ones(
                (), dtype=torch.float32, device=device
            )
            if hasattr(self.draft_model, "get_fusion_probabilities"):
                probs = self.draft_model.get_fusion_probabilities().detach().float()
                probs = probs.clamp_min(1e-12)
                if getattr(self.draft_model, "use_fusion_softmax", True):
                    entropy = -(probs * probs.log()).sum(dim=-1).mean()
                    diagnostics["fusion_entropy_mean"] = entropy.to(device=device)
        return (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            diagnostics,
        )


class DFlareTrainerBackend(DFlashTrainerBackend):
    """Trainer backend for DFlare (adaptive layer fusion + heterogeneous KV)."""

    @property
    def model_type(self):
        return "dflare"

    def _training_value(
        self, training_cfg, dflare_key: str, dflash_key: str, default: Any
    ):
        value = training_cfg.get(dflare_key, None)
        if value is not None:
            return value
        return training_cfg.get(dflash_key, default)

    def _max_window(self) -> int:
        training_cfg = self.config.rollout.drafter.training
        return int(
            self._training_value(
                training_cfg, "dflare_max_window", "dflash_max_window", 512
            )
        )

    def _opd_block_size(self) -> int:
        training_cfg = self.config.rollout.drafter.training
        return int(
            self._training_value(
                training_cfg, "dflare_block_size", "dflash_block_size", 16
            )
        )

    def setup_optimizer(self, drafter_model, drafter_train_config):
        optimizer = super().setup_optimizer(drafter_model, drafter_train_config)
        module = (
            drafter_model.module if hasattr(drafter_model, "module") else drafter_model
        )
        set_step = getattr(module, "set_optimizer_step", None)
        if callable(set_step):
            set_step(int(drafter_train_config.get(_RESUME_OPTIMIZER_STEPS_KEY, 0) or 0))
        return optimizer

    def on_optimizer_step(self, drafter_model, step: int | None = None) -> None:
        module = (
            drafter_model.module if hasattr(drafter_model, "module") else drafter_model
        )
        if step is not None:
            set_step = getattr(module, "set_optimizer_step", None)
            if callable(set_step):
                set_step(int(step))
            return
        advance = getattr(module, "advance_optimizer_step", None)
        if callable(advance):
            advance()

    def _infer_num_context_layers_from_state(
        self, normalized_state: dict[str, torch.Tensor], target_hidden_size: int
    ) -> int | None:
        del target_hidden_size
        fusion_weights = normalized_state.get("layer_fusion_weights")
        if fusion_weights is None:
            return None
        if fusion_weights.ndim != 2:
            raise ValueError(
                "DFlare layer_fusion_weights must be rank-2 [num_layers, num_context_layers], "
                f"got shape {tuple(fusion_weights.shape)}"
            )
        return int(fusion_weights.shape[1])

    def _normalize_dflash_config(
        self, drafter_config, target_hf_config, normalized_state, spec_model_path
    ):
        training_cfg = self.config.rollout.drafter.training
        if getattr(drafter_config, "num_context_layers", None) is None:
            configured = training_cfg.get("dflare_num_target_layers", None)
            if configured is not None:
                drafter_config.num_context_layers = int(configured)
        return super()._normalize_dflash_config(
            drafter_config, target_hf_config, normalized_state, spec_model_path
        )

    def _load_draft_checkpoint(
        self,
        draft_model: DFlareDraftModel,
        model_path: str,
        normalized_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        if normalized_state is None:
            normalized_state = self._normalize_draft_state_dict(
                self._load_draft_state_dict(model_path)
            )
        required_backbone_keys = {
            "layer_fusion_weights",
            "hidden_norm.weight",
            "norm.weight",
        }
        if getattr(draft_model.config, "use_heterogeneous_kv", True):
            for layer_idx in range(draft_model.num_layers):
                required_backbone_keys.add(
                    f"layers.{layer_idx}.self_attn.k_proj_target.weight"
                )
                required_backbone_keys.add(
                    f"layers.{layer_idx}.self_attn.v_proj_target.weight"
                )
        missing_backbone_keys = sorted(
            required_backbone_keys.difference(normalized_state)
        )
        if missing_backbone_keys:
            raise ValueError(
                "DFlare checkpoint does not carry canonical verl-SpeCo parameter names; "
                f"missing={missing_backbone_keys} model_path={model_path}"
            )
        self._validate_normalized_state(draft_model, normalized_state, model_path)

        model_state = draft_model.state_dict()
        filtered_state: dict[str, torch.Tensor] = {}
        unexpected = []
        mismatched = []
        for key, value in normalized_state.items():
            if key not in model_state:
                unexpected.append(key)
                continue
            if tuple(model_state[key].shape) != tuple(value.shape):
                mismatched.append(
                    (key, tuple(value.shape), tuple(model_state[key].shape))
                )
                if key in required_backbone_keys:
                    raise ValueError(
                        f"DFlare required parameter {key!r} shape mismatch after config normalization: "
                        f"checkpoint={tuple(value.shape)} model={tuple(model_state[key].shape)}"
                    )
                continue
            filtered_state[key] = value

        missing, _ = draft_model.load_state_dict(filtered_state, strict=False)
        if unexpected or missing or mismatched:
            log = logger.warning if (unexpected or mismatched) else logger.debug
            log(
                "DFlare draft checkpoint load report from %s: loaded=%s missing=%s unexpected=%s mismatched=%s",
                model_path,
                len(filtered_state),
                list(missing),
                unexpected,
                mismatched,
            )

    def _build_fallback_config(self, target_hf_config):
        training_cfg = self.config.rollout.drafter.training
        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        hidden_size_cfg = self._training_value(
            training_cfg, "dflare_hidden_size", "dflash_hidden_size", None
        )
        hidden_size = int(
            hidden_size_cfg
            if hidden_size_cfg is not None
            else target_text_config.hidden_size
        )
        num_context_layers = int(training_cfg.get("dflare_num_target_layers", 9))
        num_hidden_layers = int(training_cfg.get("dflare_num_hidden_layers", 7))
        target_num_hidden_layers = int(
            getattr(target_text_config, "num_hidden_layers", 36)
        )
        mask_token_id_cfg = self._training_value(
            training_cfg, "dflare_mask_token_id", "dflash_mask_token_id", None
        )
        mask_token_id = int(
            mask_token_id_cfg
            if mask_token_id_cfg is not None
            else target_text_config.vocab_size - 1
        )
        target_layer_ids = self._training_value(
            training_cfg, "dflare_target_layer_ids", "dflash_target_layer_ids", None
        )
        if target_layer_ids is None:
            target_layer_ids = build_target_layer_ids(
                num_context_layers, target_num_hidden_layers
            )
        sliding_window_cfg = self._training_value(
            training_cfg, "dflare_sliding_window", "dflash_sliding_window", None
        )
        swa_kwargs = _sliding_window_config(sliding_window_cfg, num_hidden_layers)
        head_dim = getattr(target_text_config, "head_dim", None)
        extra_kwargs: dict[str, Any] = {}
        if head_dim is not None:
            extra_kwargs["head_dim"] = int(head_dim)
        return DFlareConfig(
            hidden_size=hidden_size,
            intermediate_size=int(
                getattr(target_text_config, "intermediate_size", hidden_size * 4)
            ),
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=int(getattr(target_text_config, "num_attention_heads")),
            num_key_value_heads=int(
                getattr(
                    target_text_config,
                    "num_key_value_heads",
                    getattr(target_text_config, "num_attention_heads"),
                )
            ),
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
            block_size=int(training_cfg.get("dflare_block_size", 16)),
            num_anchors=int(training_cfg.get("dflare_num_anchors", 512)),
            loss_decay_gamma=float(training_cfg.get("dflare_loss_decay_gamma", 7.0)),
            fusion_init_mode=str(
                training_cfg.get("dflare_fusion_init_mode", "distance_prior")
            ),
            fusion_init_alpha=float(training_cfg.get("dflare_fusion_init_alpha", 2.0)),
            use_heterogeneous_kv=bool(
                training_cfg.get("dflare_use_heterogeneous_kv", True)
            ),
            use_fusion_softmax=bool(
                training_cfg.get("dflare_use_fusion_softmax", True)
            ),
            activation_checkpointing=bool(
                training_cfg.get("dflare_activation_checkpointing", False)
            ),
            architectures=["DFlareDraftModel"],
            **swa_kwargs,
            **extra_kwargs,
        )

    def build_model(self):
        target_model_path = self.config.model.path
        spec_model_path = self.config.rollout.drafter.model_path
        config_path = (
            os.path.join(spec_model_path, "config.json") if spec_model_path else None
        )
        target_hf_config = self._get_target_hf_config()
        normalized_state = None

        if config_path and os.path.exists(config_path):
            drafter_config = DFlareConfig.from_dflare_pretrained(spec_model_path)
            if spec_model_path and os.path.exists(spec_model_path):
                log_drafter_checkpoint_step(
                    logger, spec_model_path, action="Loading DFlare drafter weights"
                )
                normalized_state = self._normalize_draft_state_dict(
                    self._load_draft_state_dict(spec_model_path)
                )
        else:
            drafter_config = self._build_fallback_config(target_hf_config)

        if not isinstance(drafter_config, DFlareConfig):
            raise TypeError(
                f"DFlare config is not a DFlareConfig: {type(drafter_config)}"
            )
        drafter_config = self._normalize_dflash_config(
            drafter_config, target_hf_config, normalized_state, spec_model_path
        )
        training_cfg = self.config.rollout.drafter.training
        # Apply runtime activation-checkpointing override even when resuming from a
        # saved checkpoint whose config.json recorded a different flag.
        if training_cfg.get("dflare_activation_checkpointing", None) is not None:
            drafter_config.activation_checkpointing = bool(
                training_cfg.get("dflare_activation_checkpointing")
            )

        block_size = int(
            training_cfg.get(
                "dflare_block_size", getattr(drafter_config, "block_size", 16)
            )
        )
        drafter_config.block_size = block_size

        draft_model = DFlareDraftModel(deepcopy(drafter_config))
        if (
            spec_model_path
            and os.path.exists(spec_model_path)
            and config_path
            and os.path.exists(config_path)
        ):
            self._load_draft_checkpoint(
                draft_model, spec_model_path, normalized_state=normalized_state
            )
        draft_model.load_embedding(target_model_path)
        draft_model.freeze_embedding()

        self.target_lm_head = self._build_target_lm_head(
            target_model_path, target_hf_config
        )
        verifier_norm = None
        tq_expected = training_cfg.get("transfer_queue", {}).get("expected_feature", {})
        if (
            training_cfg.get("mode") == "offline"
            and training_cfg.get("feature_store", {}).get("type")
            in {"tq", "ray_reference"}
            and not training_cfg.get("use_logits", False)
            and tq_expected.get("payload_kind") == "vllm_reference"
            and tq_expected.get("hidden_states_layout") == "dflash_aux_plus_last"
        ):
            from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

            verifier_norm = load_vllm_final_norm(
                target_model_path,
                dtype=torch.bfloat16,
                trust_remote_code=bool(
                    self.config.model.get("trust_remote_code", False)
                ),
            )
        clip = training_cfg.get("hidden_state_clip_value", 1.0e4)
        gamma_total_steps = int(training_cfg.get("dflare_gamma_total_steps", 0) or 0)
        if (
            gamma_total_steps <= 0
            and str(training_cfg.get("dflare_gamma_schedule", "fixed")).strip().lower()
            == "linear"
        ):
            # Fall back to global total_training_steps when not explicitly pinned.
            gamma_total_steps = int(training_cfg.get("total_training_steps", 0) or 0)
        training_model = DFlareTrainingModel(
            draft_model=draft_model,
            verifier_norm=verifier_norm,
            target_hidden_clip_value=float(clip)
            if clip is not None and float(clip) > 0
            else None,
            block_size=block_size,
            num_anchors=int(
                training_cfg.get(
                    "dflare_num_anchors", getattr(drafter_config, "num_anchors", 512)
                )
            ),
            loss_decay_gamma=float(
                training_cfg.get(
                    "dflare_loss_decay_gamma",
                    getattr(drafter_config, "loss_decay_gamma", 7.0),
                )
            ),
            gamma_schedule=str(training_cfg.get("dflare_gamma_schedule", "fixed")),
            gamma_start=float(training_cfg.get("dflare_gamma_start", 4.5)),
            gamma_max=float(training_cfg.get("dflare_gamma_max", 9.5)),
            gamma_total_steps=gamma_total_steps,
            gamma_steps_per_epoch=int(
                training_cfg.get("dflare_gamma_steps_per_epoch", 0) or 0
            ),
            gamma_epoch_increment=float(
                training_cfg.get("dflare_gamma_epoch_increment", 1.0)
            ),
            front_position_weight=float(
                self._training_value(
                    training_cfg,
                    "dflare_front_position_weight",
                    "dflash_front_position_weight",
                    1.0,
                )
            ),
            front_position_count=int(
                self._training_value(
                    training_cfg,
                    "dflare_front_position_count",
                    "dflash_front_position_count",
                    0,
                )
            ),
            loss_mode=str(
                self._training_value(
                    training_cfg,
                    "dflare_loss_mode",
                    "dflash_loss_mode",
                    "full_vocab",
                )
            ),
            sampled_ce_negatives=int(
                self._training_value(
                    training_cfg,
                    "dflare_sampled_ce_negatives",
                    "dflash_sampled_ce_negatives",
                    0,
                )
            ),
            ce_loss_alpha=float(
                self._training_value(
                    training_cfg,
                    "dflare_ce_loss_alpha",
                    "dflash_ce_loss_alpha",
                    1.0,
                )
            ),
            lk_loss_alpha=float(
                self._training_value(
                    training_cfg,
                    "dflare_lk_loss_alpha",
                    "dflash_lk_loss_alpha",
                    0.0,
                )
            ),
            per_position_loss_weight=str(
                self._training_value(
                    training_cfg,
                    "dflare_per_position_loss_weight",
                    "dflash_per_position_loss_weight",
                    "fixed_exp_decay",
                )
            ),
            vat_config=training_cfg.get("vat", {}),
            drafter_opd_config=training_cfg.get("drafter_opd", {}),
            dpace_alpha=float(
                self._training_value(
                    training_cfg,
                    "dflare_dpace_alpha",
                    "dflash_dpace_alpha",
                    0.5,
                )
            ),
            lk_temperature=float(training_cfg.get("lk_temperature", 1.0)),
            lk_loss_type=str(
                self._training_value(
                    training_cfg,
                    "dflare_lk_loss_type",
                    "dflash_lk_loss_type",
                    "alpha",
                )
            ),
            lk_hybrid_eta=float(
                self._training_value(
                    training_cfg,
                    "dflare_lk_hybrid_eta",
                    "dflash_lk_hybrid_eta",
                    3.0,
                )
            ),
            lk_chunk_size=int(training_cfg.get("lk_chunk_size", 1024)),
        )
        return training_model, drafter_config


__all__ = [
    "DFlareTrainerBackend",
    "DFlareTrainingModel",
    "compute_dflare_decay_gamma",
]
