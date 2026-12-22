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
"""LiLiCorr trainer backend (arXiv:2608.20530).

LiLiCorr binds the DFlash backbone; only the auxiliary objective changes. The
lattice head is a *block-shaped* objective (candidates per slot, teacher-forced
predecessor, greedy walk for metrics), so it plugs into the block-layout hook
``DFlashTrainingModel._block_lattice_loss`` instead of the flattened
``_auxiliary_loss``. Everything else — anchor sampling, FSDP/DDP, Muon, LR, TQ,
checkpoints — is inherited unchanged. The lattice objective and head wiring are
a modified adaptation of speculators' ``models/lilicorr`` (commit d8c73a88;
Apache-2.0; itself derived from NVIDIA ModelOpt) for verl-SpeCo.
"""

from __future__ import annotations

import logging
import os
from copy import deepcopy

import torch

from verl_speco.backends.dflash_trainer_backend import (
    DFlashTrainerBackend,
    DFlashTrainingModel,
    _sliding_window_config,
)
from verl_speco.models.dflash import build_target_layer_ids, resolve_rope_theta
from verl_speco.models.lilicorr import (
    LiLiCorrConfig,
    LiLiCorrDraftModel,
    compute_lattice_terms,
)
from verl_speco.trainer.checkpoint import log_drafter_checkpoint_step

logger = logging.getLogger(__name__)


def _lilicorr_sliding_window(training_cfg) -> object:
    window = training_cfg.get("lilicorr_sliding_window", None)
    if window is None:
        window = training_cfg.get("dflash_sliding_window", None)
    return window


def _reject_lilicorr_loss_override(training_cfg, key: str, default) -> None:
    value = training_cfg.get(key, default)
    if value is None:
        value = default
    current: object
    expected: object
    if isinstance(default, bool):
        current, expected = bool(value), bool(default)
    elif isinstance(default, (int, float)):
        current, expected = float(value), float(default)
    else:
        current = str(value).strip().lower()
        expected = str(default).strip().lower()
    if current != expected:
        raise ValueError(
            f"LiLiCorr does not support {key}={value!r}; use DFlash/DSpark "
            "or remove the override."
        )


def _validate_lilicorr_loss_config(training_cfg) -> None:
    _reject_lilicorr_loss_override(training_cfg, "dflash_front_position_weight", 1.0)
    _reject_lilicorr_loss_override(training_cfg, "dflash_front_position_count", 0)
    _reject_lilicorr_loss_override(
        training_cfg, "dflash_per_position_loss_weight", "fixed_exp_decay"
    )
    _reject_lilicorr_loss_override(training_cfg, "dflash_ce_loss_alpha", 1.0)
    _reject_lilicorr_loss_override(training_cfg, "dflash_lk_loss_alpha", 0.0)
    _reject_lilicorr_loss_override(training_cfg, "dflash_dpace_alpha", 0.5)
    _reject_lilicorr_loss_override(training_cfg, "lk_temperature", 1.0)
    _reject_lilicorr_loss_override(training_cfg, "dflash_lk_loss_type", "alpha")
    _reject_lilicorr_loss_override(training_cfg, "dflash_lk_hybrid_eta", 3.0)
    _reject_lilicorr_loss_override(training_cfg, "lk_chunk_size", 1024)
    _reject_lilicorr_loss_override(training_cfg, "dflash_loss_mode", "full_vocab")
    _reject_lilicorr_loss_override(training_cfg, "dflash_loss_decay_gamma", 7.0)
    _reject_lilicorr_loss_override(training_cfg, "dflash_num_anchors", 512)
    _reject_lilicorr_loss_override(training_cfg, "dflash_block_size", 16)


class LiLiCorrTrainingModel(DFlashTrainingModel):
    """DFlash training wrapper plus the LiLiCorr lattice objective.

    ``loss = dflash_loss + lilicorr_w_ce * CE + lilicorr_w_pen * penalty`` — the
    paper's ``base`` objective (0.25 each), with no margin hinge: the training
    reference (speculators' ``models/lilicorr/core.py``) does not implement one.
    """

    def __init__(
        self,
        *args,
        lilicorr_w_ce: float = 0.25,
        lilicorr_w_pen: float = 0.25,
        loss_chunk_anchors: int | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.loss_mode != "full_vocab":
            raise ValueError(
                "LiLiCorr requires loss_mode='full_vocab': vLLM cannot serve a "
                "reduced draft vocabulary, so the candidate lattice must cover "
                f"real ids. Got {self.loss_mode!r}."
            )
        self.lilicorr_w_ce = float(lilicorr_w_ce)
        self.lilicorr_w_pen = float(lilicorr_w_pen)
        self.lilicorr_loss_chunk_anchors = (
            int(loss_chunk_anchors) if loss_chunk_anchors else None
        )

    # Name-shadowing the base's ``None`` class attribute makes the block hook run.
    def _block_lattice_loss(
        self,
        *,
        draft_hidden,
        lm_head_weight,
        aligned_target_hidden,
        base_loss_mask,
        valid_label_mask,
        block_keep_mask,
        anchor_positions,
        context_feature,
        document_ids,
        seq_len,
        target_hidden_is_raw,
    ):
        # The DFlash base hook normalizes raw targets before this override runs.
        _ = target_hidden_is_raw
        if aligned_target_hidden is None:
            raise ValueError(
                "LiLiCorr needs the target's final hidden states: enable "
                "'dflash_aux_plus_last' hidden-state collection (dflash_aux alone "
                "stops at the aux layers, so the target argmax / distractor cost "
                "cannot be formed)."
            )
        head = getattr(self.draft_model, "lilicorr", None)
        if head is None:
            raise ValueError("LiLiCorr head is missing from the draft model")

        block = self.block_size
        bsz = draft_hidden.shape[0]
        n_blocks = anchor_positions.shape[1]
        draft_blocks = draft_hidden.view(bsz, n_blocks, block, -1)
        target_blocks = aligned_target_hidden.view(bsz, n_blocks, block, -1)

        # ``base_loss_mask`` additionally zeroes rows where raw-target
        # normalization failed (bad_target_rows), so those non-finite/clipped
        # target-hidden rows are excluded from the lattice teacher. The anchor
        # column (offset 0) is already sliced off by ``[:, :, 1:]`` in
        # ``valid_block``, so base_loss_mask's anchor zeroing does not interfere.
        slot_mask = (base_loss_mask.view(bsz, n_blocks, block) > 0) & (
            valid_label_mask.view(bsz, n_blocks, block)
        )

        # Context row immediately before the anchor token, projected exactly like
        # the context the draft attends to. Positions outside the context window
        # are invalid anchors (the block layout already drops them).
        context_len = context_feature.size(1)
        prev_pos = (anchor_positions - 1).clamp(min=0, max=context_len - 1)
        anchor_valid = (anchor_positions > 0) & (anchor_positions < seq_len)
        if document_ids is not None:
            doc_len = document_ids.shape[1]
            doc_anchor = torch.gather(
                document_ids, 1, anchor_positions.clamp(max=doc_len - 1)
            )
            doc_prev = torch.gather(document_ids, 1, prev_pos)
            anchor_valid = anchor_valid & (doc_anchor == doc_prev)
            last_pos = (anchor_positions + block - 1).clamp(max=doc_len - 1)
            doc_last = torch.gather(document_ids, 1, last_pos)
            doc_ok = doc_anchor == doc_last
        else:
            doc_ok = torch.ones_like(anchor_positions, dtype=torch.bool)

        valid_block = (
            slot_mask[:, :, 1:].all(-1) & block_keep_mask.bool() & anchor_valid & doc_ok
        )

        # Gather per-sample context rows: context_feature is [bsz, seq, H], so
        # each sample's anchor comes from its own context row, not batch 0.
        # A zeroed (invalid) row still projects to a bias, which the head-side
        # anchor_valid mask suppresses.
        context_dim = context_feature.size(-1)
        anchor_hidden = context_feature.gather(
            1, prev_pos.unsqueeze(-1).expand(-1, -1, context_dim)
        )  # [bsz, nb, H]

        chunk = self.lilicorr_loss_chunk_anchors or n_blocks
        loss, metrics = compute_lattice_terms(
            head=head,
            embed_tokens=self.draft_model.embed_tokens,
            lm_head_weight=lm_head_weight,
            block_size=block,
            draft_hidden=draft_blocks,
            target_hidden=target_blocks,
            anchor_hidden=anchor_hidden,
            anchor_valid=anchor_valid,
            valid_block=valid_block,
            slot_mask=slot_mask,
            w_ce=self.lilicorr_w_ce,
            w_pen=self.lilicorr_w_pen,
            chunk_blocks=chunk,
        )
        return loss, metrics


class LiLiCorrTrainerBackend(DFlashTrainerBackend):
    @property
    def model_type(self):
        return "lilicorr"

    def _training_value(
        self, training_cfg, lilicorr_key: str, dflash_key: str, default
    ):
        value = training_cfg.get(lilicorr_key, None)
        if value is not None:
            return value
        value = training_cfg.get(dflash_key, None)
        if value is not None:
            return value
        return default

    def preprocess_individual_items(self, items, device, model_config):
        # The base DFlash preprocessor crops to ``dflash_max_window``; LiLiCorr
        # exposes its own window key so the two families stay independently
        # tunable. Map it just for the duration of this call and restore the
        # previous value afterwards so other consumers are not affected.
        training_cfg = self.config.rollout.drafter.training
        window = training_cfg.get("lilicorr_max_window", None)
        saved = training_cfg.get("dflash_max_window", None)
        had_key = "dflash_max_window" in training_cfg
        if window is not None:
            training_cfg["dflash_max_window"] = int(window)
        try:
            return super().preprocess_individual_items(items, device, model_config)
        finally:
            if had_key:
                training_cfg["dflash_max_window"] = saved
            elif "dflash_max_window" in training_cfg:
                del training_cfg["dflash_max_window"]

    def _normalize_draft_state_dict(self, state_dict):
        # Released LiLiCorr checkpoints may prefix the head with ``model.``;
        # strip it before the base aliasing/validation so every head weight
        # reaches the model.
        stripped = {}
        source_keys = {}
        for key, value in state_dict.items():
            normalized_key = key[len("model.") :] if key.startswith("model.") else key
            if normalized_key in stripped:
                raise ValueError(
                    f"Conflicting LiLiCorr checkpoint keys {source_keys[normalized_key]!r} "
                    f"and {key!r} both normalize to {normalized_key!r}"
                )
            source_keys[normalized_key] = key
            stripped[normalized_key] = value
        return super()._normalize_draft_state_dict(stripped)

    def _validate_normalized_state(
        self,
        draft_model,
        normalized_state: dict,
        model_path: str,
    ) -> None:
        """Reject checkpoints whose lattice head weights are incomplete.

        The base gate only knows the DFlash backbone and silently drops
        unrecognized keys; a LiLiCorr checkpoint without the full
        ``lilicorr.*`` head would leave part of the lattice head randomly
        initialized.
        """
        head_state = {
            key: tensor.shape
            for key, tensor in draft_model.state_dict().items()
            if key.startswith("lilicorr.")
        }
        missing = sorted(head_state.keys() - normalized_state.keys())
        if missing:
            raise ValueError(
                f"LiLiCorr checkpoint at {model_path} is missing lattice-head "
                f"weights: {missing[:8]}{'...' if len(missing) > 8 else ''}. "
                "The checkpoint must be a trained LiLiCorr drafter, not a plain "
                "DFlash model."
            )
        mismatched = [
            (key, tuple(shape), tuple(normalized_state[key].shape))
            for key, shape in head_state.items()
            if normalized_state[key].shape != shape
        ]
        if mismatched:
            raise ValueError(
                f"LiLiCorr checkpoint at {model_path} has mismatched lattice-head "
                f"weight shapes (key, expected, actual): {mismatched[:8]}"
            )

    def _build_fallback_config(self, target_hf_config):
        training_cfg = self.config.rollout.drafter.training
        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        hidden_size = int(
            self._training_value(
                training_cfg,
                "lilicorr_backbone_hidden_size",
                "dflash_hidden_size",
                None,
            )
            or target_text_config.hidden_size
        )
        num_context_layers = int(
            self._training_value(
                training_cfg,
                "lilicorr_num_target_layers",
                "dflash_num_target_layers",
                5,
            )
        )
        target_num_hidden_layers = int(
            getattr(target_text_config, "num_hidden_layers", 36)
        )
        mask_token_id = int(
            self._training_value(
                training_cfg,
                "lilicorr_mask_token_id",
                "dflash_mask_token_id",
                target_text_config.vocab_size - 1,
            )
        )
        target_layer_ids = self._training_value(
            training_cfg, "lilicorr_target_layer_ids", "dflash_target_layer_ids", None
        )
        if target_layer_ids is not None:
            target_layer_ids = [int(layer_id) for layer_id in target_layer_ids]
            num_context_layers = len(target_layer_ids)
        else:
            target_layer_ids = build_target_layer_ids(
                num_context_layers, target_num_hidden_layers
            )
        num_hidden_layers = int(
            self._training_value(
                training_cfg,
                "lilicorr_num_hidden_layers",
                "dflash_num_hidden_layers",
                5,
            )
        )
        target_head_dim = getattr(target_text_config, "head_dim", None)
        return LiLiCorrConfig(
            hidden_size=hidden_size,
            intermediate_size=int(
                getattr(target_text_config, "intermediate_size", hidden_size * 4)
            ),
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=int(target_text_config.num_attention_heads),
            num_key_value_heads=int(
                getattr(
                    target_text_config,
                    "num_key_value_heads",
                    target_text_config.num_attention_heads,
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
            target_layer_ids=list(target_layer_ids),
            mask_token_id=mask_token_id,
            # The draft backbone has its own layer count; the target's
            # layer_types list cannot be copied verbatim (length must match).
            **_sliding_window_config(
                _lilicorr_sliding_window(training_cfg), num_hidden_layers
            ),
            block_size=int(training_cfg.get("lilicorr_block_size", 16)),
            num_anchors=int(training_cfg.get("lilicorr_num_anchors", 128)),
            loss_decay_gamma=float(training_cfg.get("lilicorr_loss_decay_gamma", 7.0)),
            lilicorr_candidate_topk=training_cfg.get("lilicorr_candidate_topk", 8),
            lilicorr_hidden_size=int(training_cfg.get("lilicorr_hidden_size") or 1024),
            lilicorr_factor_dim=int(training_cfg.get("lilicorr_factor_dim", 1024)),
            lilicorr_num_layers=int(training_cfg.get("lilicorr_num_layers", 2)),
            lilicorr_num_heads=int(training_cfg.get("lilicorr_num_heads", 8)),
            lilicorr_mlp_ratio=float(training_cfg.get("lilicorr_mlp_ratio", 2.0)),
            lilicorr_logit_scale=float(training_cfg.get("lilicorr_logit_scale", 8.0)),
            lilicorr_vector_eps=float(training_cfg.get("lilicorr_vector_eps", 1e-4)),
            sample_from_anchor=False,
            causal=True,
        )

    def build_model(self):
        target_model_path = self.config.model.path
        spec_model_path = self.config.rollout.drafter.model_path
        config_path = (
            os.path.join(spec_model_path, "config.json") if spec_model_path else None
        )
        target_hf_config = self._get_target_hf_config()
        has_checkpoint = config_path is not None and os.path.exists(config_path)

        if has_checkpoint:
            drafter_config = LiLiCorrConfig.from_lilicorr_pretrained(spec_model_path)
        else:
            drafter_config = self._build_fallback_config(target_hf_config)

        if not isinstance(drafter_config, LiLiCorrConfig):
            raise TypeError(
                f"LiLiCorr config is not a LiLiCorrConfig: {type(drafter_config)}"
            )
        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        target_hidden_size = int(
            getattr(target_text_config, "hidden_size", None)
            or drafter_config.target_hidden_size
        )
        if drafter_config.hidden_size != target_hidden_size:
            raise ValueError(
                f"LiLiCorr backbone hidden_size={drafter_config.hidden_size} must "
                f"match target hidden_size={target_hidden_size} to share the target "
                "token embeddings and LM head."
            )

        normalized_state = None
        if has_checkpoint:
            log_drafter_checkpoint_step(
                logger, spec_model_path, action="Loading LiLiCorr drafter weights"
            )
            normalized_state = self._normalize_draft_state_dict(
                self._load_draft_state_dict(spec_model_path)
            )
        drafter_config = self._normalize_dflash_config(
            drafter_config, target_hf_config, normalized_state, spec_model_path
        )

        training_cfg = self.config.rollout.drafter.training
        requested_block_size = int(
            training_cfg.get("lilicorr_block_size", drafter_config.block_size)
        )
        if requested_block_size != int(drafter_config.block_size):
            raise ValueError(
                "LiLiCorr lilicorr_block_size="
                f"{requested_block_size} does not match the checkpoint/derived "
                f"block_size={drafter_config.block_size} at {spec_model_path}."
            )
        # Fail-closed: LiLiCorr requires hidden-state supervision, not logits.
        if training_cfg.get("use_logits", False):
            raise ValueError(
                "LiLiCorr requires hidden-state supervision (use_logits=False); "
                "the lattice head reads the target's final hidden states for the "
                "ground-truth argmax and the distractor penalty."
            )
        # Fail-closed: LiLiCorr does not support Draft-OPD or VAT objectives.
        if (training_cfg.get("drafter_opd", {}) or {}).get("enable", False):
            raise ValueError(
                "LiLiCorr does not support Draft-OPD; disable "
                "drafter.training.drafter_opd.enable."
            )
        if (
            str(training_cfg.get("dflash_per_position_loss_weight", "")).lower()
            == "vat"
        ):
            raise ValueError(
                "LiLiCorr does not support the VAT objective; use the DFlash "
                "or DSpark backend for drafter.training.dflash_per_position_loss_weight=vat."
            )
        _validate_lilicorr_loss_config(training_cfg)

        drafter_config.num_anchors = int(
            training_cfg.get("lilicorr_num_anchors", drafter_config.num_anchors)
        )
        drafter_config.loss_decay_gamma = float(
            training_cfg.get(
                "lilicorr_loss_decay_gamma", drafter_config.loss_decay_gamma
            )
        )
        drafter_config.sync_dflash_config()
        draft_model = LiLiCorrDraftModel(deepcopy(drafter_config))
        if has_checkpoint:
            self._load_draft_checkpoint(
                draft_model, spec_model_path, normalized_state=normalized_state
            )
        draft_model.load_embedding(target_model_path)
        draft_model.freeze_embedding()

        self.target_lm_head = self._build_target_lm_head(
            target_model_path, target_hf_config
        )
        # The standalone vLLM reference producer sends the target's *raw*
        # residual stream for the final-layer teacher; normalizing it needs the
        # verifier's final norm, exactly like the DFlash backend.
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
                target_config=target_hf_config,
            )
        clip = training_cfg.get("hidden_state_clip_value", 1.0e4)
        return LiLiCorrTrainingModel(
            draft_model=draft_model,
            verifier_norm=verifier_norm,
            target_hidden_clip_value=float(clip)
            if clip is not None and float(clip) > 0
            else None,
            block_size=int(
                training_cfg.get("lilicorr_block_size", drafter_config.block_size)
            ),
            num_anchors=drafter_config.num_anchors,
            loss_decay_gamma=drafter_config.loss_decay_gamma,
            loss_mode="full_vocab",
            lilicorr_w_ce=float(training_cfg.get("lilicorr_w_ce", 0.25)),
            lilicorr_w_pen=float(training_cfg.get("lilicorr_w_pen", 0.25)),
            loss_chunk_anchors=int(
                training_cfg.get("lilicorr_loss_chunk_anchors", 128)
            ),
        ), drafter_config


__all__ = ["LiLiCorrTrainerBackend", "LiLiCorrTrainingModel"]
