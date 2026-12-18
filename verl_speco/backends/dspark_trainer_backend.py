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
from typing import Any, Optional, cast

import torch
import torch.nn.functional as F

from verl_speco.backends.dflash_trainer_backend import (
    DFlashTrainerBackend,
    DFlashTrainingModel,
    _block_acceptance_counts,
    _check_block_drafter_rows,
    _resolve_sliding_windows,
    _sliding_window_config,
    build_dflash_attention_masks,
    _document_boundary_validity,
)
from verl_speco.backends.lk_loss import (
    adaptive_hybrid_loss_components,
    negative_log_acceptance_loss,
    negative_log_overlap_loss,
)
from verl_speco.backends.target_hidden import gather_aligned_target_hidden
from verl_speco.integration.oldlogprob_prefix_alignment import (
    DSPARK_RESPONSE_WINDOW_CONTEXT_TOKENS,
    resolve_dspark_block_size,
)
from verl_speco.models.dflash import resolve_rope_theta
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.ops.dspark_fused_loss import (
    _validate_label_tensor,
    fused_chunked_vocab_loss,
    fused_label_cross_entropy,
    fused_label_cross_entropy_with_metrics,
    fused_loss_capability,
    fused_total_variation,
    fused_total_variation_and_label_ce_with_metrics,
    fused_total_variation_and_teacher_ce_with_metrics,
)
from verl_speco.trainer.checkpoint import log_drafter_checkpoint_step


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_CE_TARGET_SOURCE_LABELS = "labels"
_CE_TARGET_SOURCE_TARGET_ARGMAX = "target_argmax"
_CE_TARGET_SOURCES = {_CE_TARGET_SOURCE_LABELS, _CE_TARGET_SOURCE_TARGET_ARGMAX}


def _nested_get(config: Any, path: tuple[str, ...], default: Any = None) -> Any:
    """Read a nested config value from a mapping or attribute chain."""

    current = config
    for key in path:
        if current is None:
            return default
        if hasattr(current, "get"):
            current = current.get(key, default)
        else:
            current = getattr(current, key, default)
    return current


class DSparkTrainingModel(DFlashTrainingModel):
    """Training wrapper around DSparkDraftModel.

    It reuses the DFlash block drafter backbone and changes the target alignment
    to DSpark semantics:

    - anchor token `x[a]` seeds position 0,
    - labels are `x[a + 1 : a + 1 + block_size]`,
    - previous tokens are `[x[a], labels[:-1]]`,
    - every supervised position, including position 0, contributes to CE.
    """

    draft_model: DSparkDraftModel

    def __init__(
        self,
        draft_model: DSparkDraftModel,
        block_size: int = 7,
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        loss_mode: str = "full_vocab",
        sampled_ce_negatives: int = 0,
        per_position_loss_weight: str = "fixed_exp_decay",
        dpace_alpha: float = 0.5,
        ce_loss_alpha: float = 0.1,
        l1_loss_alpha: float = 0.9,
        lk_loss_alpha: float = 0.0,
        lk_temperature: float = 1.0,
        lk_loss_type: str = "alpha",
        lk_hybrid_eta: float = 3.0,
        confidence_head_alpha: float = 0.0,
        l1_chunk_size: int = 0,
        distribution_loss_impl: str = "auto",
        ce_target_source: str = _CE_TARGET_SOURCE_LABELS,
        confidence_target_mode: str = "greedy",
        vat_config: dict | None = None,
        drafter_opd_config: dict | None = None,
        debug_log: bool = False,
        debug_log_first_n: int = 2,
        debug_log_interval: int = 100,
        verifier_norm: Optional[torch.nn.Module] = None,
        target_hidden_clip_value: Optional[float] = None,
        fused_joint_ce_tv: bool = False,
        fast_logits_metrics: bool = False,
        inplace_logits_grad: bool = False,
        fused_chunked_loss: bool | str = False,
        fused_chunk_size: int = 1024,
        fused_chunked_overlap_streams: bool = True,
        response_window_sampling: bool = False,
        rolling_rollout_windows: bool = False,
    ):
        super().__init__(
            draft_model=draft_model,
            block_size=block_size,
            num_anchors=num_anchors,
            loss_decay_gamma=loss_decay_gamma,
            front_position_weight=1.0,
            front_position_count=0,
            loss_mode=loss_mode,
            sampled_ce_negatives=sampled_ce_negatives,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            vat_config=vat_config,
            vat_layout="dspark",
            drafter_opd_config=drafter_opd_config,
            lk_temperature=lk_temperature,
            lk_loss_type=lk_loss_type,
            lk_hybrid_eta=lk_hybrid_eta,
        )
        self.response_window_sampling = (
            response_window_sampling or rolling_rollout_windows
        )
        self.rolling_rollout_windows = rolling_rollout_windows
        self.min_anchor_gap = self.block_size
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.verifier_norm = (
            verifier_norm.eval().requires_grad_(False)
            if verifier_norm is not None
            else None
        )
        self.target_hidden_clip_value = target_hidden_clip_value
        self.fused_joint_ce_tv = bool(fused_joint_ce_tv)
        self.fast_logits_metrics = bool(fast_logits_metrics)
        self.inplace_logits_grad = bool(inplace_logits_grad)
        self._logged_inplace_logits_grad_skip = False
        if isinstance(fused_chunked_loss, bool):
            fused_chunked_mode = "true" if fused_chunked_loss else "false"
        else:
            fused_chunked_mode = (
                str(fused_chunked_loss if fused_chunked_loss is not None else "false")
                .strip()
                .lower()
            )
        if fused_chunked_mode not in {"auto", "true", "false"}:
            raise ValueError(
                "dspark_fused_chunked_loss must be 'auto', 'true', or 'false', "
                f"got {fused_chunked_loss!r}"
            )
        self.fused_chunked_loss_mode = fused_chunked_mode
        self.fused_chunk_size = max(int(fused_chunk_size or 0), 0)
        self.fused_chunked_overlap_streams = bool(fused_chunked_overlap_streams)
        self._logged_fused_chunked_loss = False
        self.l1_loss_alpha = float(l1_loss_alpha)
        self.lk_loss_alpha = float(lk_loss_alpha)
        self.confidence_head_alpha = float(confidence_head_alpha)
        self.l1_chunk_size = int(l1_chunk_size or 0)
        self.distribution_loss_impl = str(distribution_loss_impl).lower()
        if self.distribution_loss_impl not in {"auto", "fused", "eager"}:
            raise ValueError(
                "distribution_loss_impl must be one of: auto, fused, eager"
            )
        self.ce_target_source = str(
            ce_target_source or _CE_TARGET_SOURCE_LABELS
        ).lower()
        if self.ce_target_source not in _CE_TARGET_SOURCES:
            raise ValueError(
                "ce_target_source must be one of: "
                f"{', '.join(sorted(_CE_TARGET_SOURCES))}"
            )
        self.confidence_target_mode = str(confidence_target_mode or "greedy").lower()
        if self.confidence_target_mode not in {"greedy", "probabilistic"}:
            raise ValueError(
                "dspark_confidence_target_mode must be one of: greedy, probabilistic"
            )
        self._logged_distribution_loss_backend: Optional[str] = None
        self._distribution_loss_by_device: dict[str, bool] = {}
        confidence_head = getattr(self.draft_model, "confidence_head", None)
        self.confidence_loss_enabled = (
            self.confidence_head_alpha > 0 and self.vat_objective is None
        )
        if self.vat_objective is not None:
            if getattr(self.config, "dspark_bonus_anchor", False):
                raise ValueError("VAT does not support DSpark bonus-anchor checkpoints")
            if confidence_head is None:
                raise ValueError("DSpark VAT requires a confidence head")
        elif self.confidence_loss_enabled and confidence_head is None:
            raise ValueError(
                "DSpark confidence loss is enabled but the draft model has no "
                "confidence head; set dspark_confidence_head_alpha=0 or load a "
                "checkpoint that carries one."
            )
        if confidence_head is not None:
            train_confidence_head = (
                self.vat_objective is not None or self.confidence_loss_enabled
            )
            confidence_head.requires_grad_(train_confidence_head)
            if self.vat_objective is not None:
                logger.info(
                    "[dspark-trainer] confidence head is trainable (VAT supervision)"
                )
            elif self.confidence_loss_enabled:
                logger.info(
                    "[dspark-trainer] confidence head is trainable (alpha=%.4f)",
                    self.confidence_head_alpha,
                )
            else:
                logger.info(
                    "[dspark-trainer] confidence head is loaded but frozen because confidence loss is disabled"
                )
        if self.opd_objective is not None:
            if getattr(self.config, "dspark_bonus_anchor", False):
                raise ValueError(
                    "Draft-OPD does not support DSpark bonus-anchor checkpoints"
                )
            if self.ce_target_source != "labels":
                raise ValueError("Draft-OPD requires ce_target_source=labels")
            if self.confidence_loss_enabled:
                raise ValueError(
                    "Draft-OPD observed confidence supervision requires VAT; disable the original confidence loss"
                )
        self.debug_log = bool(debug_log)
        self.debug_log_first_n = max(int(debug_log_first_n), 0)
        self.debug_log_interval = max(int(debug_log_interval), 1)
        self._debug_forward_count = 0

    def _use_fused_distribution_loss(self, device: torch.device) -> bool:
        if self.distribution_loss_impl == "eager":
            return False
        device_key = str(device)
        cached = self._distribution_loss_by_device.get(device_key)
        if cached is not None:
            return cached
        capability = fused_loss_capability(device)
        if not capability.available and self.distribution_loss_impl == "fused":
            raise RuntimeError(
                "DSpark fused distribution loss was requested but is unavailable: "
                f"{capability.reason}"
            )
        use_fused = capability.available
        resolved = capability.backend if use_fused else f"eager ({capability.reason})"
        if resolved != self._logged_distribution_loss_backend:
            logger.info(
                "[dspark-trainer] distribution loss implementation: %s", resolved
            )
            self._logged_distribution_loss_backend = resolved
        self._distribution_loss_by_device[device_key] = use_fused
        return use_fused

    def _sample_window_anchors(self, context_len, loss_mask, next_token_loss_mask):
        """Sample complete response blocks with a bounded gap between anchors."""
        bsz = loss_mask.shape[0]
        device = loss_mask.device
        labels = loss_mask if next_token_loss_mask is None else next_token_loss_mask
        label_shift = int(next_token_loss_mask is None)
        last_anchor = min(context_len, labels.shape[1] - label_shift) - self.block_size
        if last_anchor < 0:
            shape = (bsz, self.num_anchors)
            return torch.zeros(shape, dtype=torch.long, device=device), torch.zeros(
                shape, dtype=torch.bool, device=device
            )
        positions = torch.arange(last_anchor + 1, device=device)
        valid = loss_mask[:, positions] > 0.5
        for offset in range(label_shift, label_shift + self.block_size):
            valid = valid & (labels[:, positions + offset] > 0.5)

        def right_limits(gap):
            limits = []
            upper = torch.full_like(gap, last_anchor)
            for _ in range(self.num_anchors):
                upper = torch.where(
                    valid & (positions <= upper[:, None]), positions, -1
                ).amax(dim=1)
                limits.append(upper)
                upper = upper - gap
            return limits

        # Reserve enough room to the right and preserve the configured gap when it fits.
        gap = torch.full((bsz,), self.min_anchor_gap, device=device, dtype=torch.long)
        latest = right_limits(gap)
        relax = ((loss_mask > 0.5).sum(dim=1) < 512) & (latest[-1] < 0)
        candidate_count = valid.sum(dim=1)
        short_gap = ((candidate_count - 1) // max(self.num_anchors - 1, 1)).clamp(
            1, self.min_anchor_gap
        )
        gap = torch.where(relax, short_gap, gap)
        latest = [
            torch.where(relax, short, normal)
            for short, normal in zip(right_limits(gap), latest, strict=True)
        ]
        if self.rolling_rollout_windows:
            # Preserve the reference rollout's uniform draws over feasible anchors.
            selected, active = [], []
            lower = torch.zeros_like(gap)
            for upper in reversed(latest):
                eligible = (
                    valid
                    & (positions >= lower[:, None])
                    & (positions <= upper[:, None])
                )
                has_anchor = eligible.any(dim=1)
                scores = torch.rand(valid.shape, device=device).masked_fill(
                    ~eligible, 2.0
                )
                anchor = positions[scores.argmin(dim=1)]
                selected.append(torch.where(has_anchor, anchor, 0))
                active.append(has_anchor)
                lower = torch.where(has_anchor, anchor + gap, lower)
            return torch.stack(selected, dim=1), torch.stack(active, dim=1)

        # Draw one target per stratum of the candidate span. Choosing the
        # nearest feasible anchor keeps the gap and reserves space for later anchors.
        first = torch.where(valid, positions, last_anchor + 1).amin(dim=1)
        span = (latest[0] - first + 1).clamp_min(0)
        count = (torch.stack(latest, dim=1) >= 0).sum(dim=1)
        jitter = torch.rand((bsz, self.num_anchors), device=device)
        selected = []
        active = []
        lower = torch.zeros_like(gap)
        for slot, upper in enumerate(reversed(latest)):
            eligible = (
                valid & (positions >= lower[:, None]) & (positions <= upper[:, None])
            )
            has_anchor = upper >= 0
            ordinal = count - self.num_anchors + slot
            target = first + span * (ordinal + jitter[:, slot]) / count.clamp_min(1)
            distance = (positions - target[:, None]).abs()
            index = distance.masked_fill(~eligible, torch.inf).argmin(dim=1)
            anchor = positions[index]
            selected.append(torch.where(has_anchor, anchor, 0))
            active.append(has_anchor)
            lower = torch.where(has_anchor, anchor + gap, lower)
        return torch.stack(selected, dim=1), torch.stack(active, dim=1)

    def _sample_anchor_positions(
        self,
        seq_len: int,
        loss_mask: torch.Tensor,
        device: torch.device,
        document_ids: Optional[torch.Tensor] = None,
        next_token_loss_mask: Optional[torch.Tensor] = None,
        context_len: int | None = None,
    ):
        if getattr(self, "response_window_sampling", False):
            if document_ids is not None:
                raise ValueError(
                    "DSpark response-window sampling requires unpacked training samples"
                )
            return self._sample_window_anchors(
                seq_len if context_len is None else context_len,
                loss_mask,
                next_token_loss_mask,
            )
        bsz = loss_mask.shape[0]
        uses_aligned_next_tokens = next_token_loss_mask is not None
        num_candidates = max(seq_len if uses_aligned_next_tokens else seq_len - 1, 0)
        if num_candidates <= 0:
            anchors = torch.zeros(
                bsz, self.num_anchors, dtype=torch.long, device=device
            )
            keep_mask = torch.zeros(
                bsz, self.num_anchors, dtype=torch.bool, device=device
            )
            return anchors, keep_mask

        if uses_aligned_next_tokens:
            aligned_next_mask = cast(torch.Tensor, next_token_loss_mask)
            valid = (loss_mask[:, :num_candidates] > 0.5) & (
                aligned_next_mask[:, :num_candidates] > 0.5
            )
        else:
            valid = (loss_mask[:, :num_candidates] > 0.5) & (
                loss_mask[:, 1 : num_candidates + 1] > 0.5
            )
        indices = (
            self._cached_arange("dspark_anchor_indices", num_candidates, device)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        if document_ids is not None:
            # Keep the whole anchor window inside one document so a block never
            # spans a packing boundary.
            valid = _document_boundary_validity(
                valid,
                indices=indices,
                document_ids=document_ids,
                block_size=self.block_size,
                seq_len=seq_len,
                label_shift=0 if uses_aligned_next_tokens else 1,
            )
        valid_counts = valid.sum(dim=1)
        masked_indices = torch.where(valid, indices, seq_len + 1)
        random_vals = torch.rand(bsz, num_candidates, device=device)
        random_vals = torch.where(valid, random_vals, 2.0)
        take_n = min(self.num_anchors, num_candidates)
        _, top_idx = torch.topk(
            random_vals, k=take_n, dim=1, largest=False, sorted=False
        )
        selected = torch.gather(masked_indices, 1, top_idx).sort(dim=1).values
        if take_n < self.num_anchors:
            selected = torch.cat(
                [
                    selected,
                    torch.zeros(
                        bsz, self.num_anchors - take_n, dtype=torch.long, device=device
                    ),
                ],
                dim=1,
            )
        keep_mask = self._cached_arange(
            "dspark_anchor_keep", self.num_anchors, device
        ).unsqueeze(0) < valid_counts.unsqueeze(1).clamp(max=self.num_anchors)
        return torch.where(keep_mask, selected, 0), keep_mask

    def _validate_preselected_anchors(
        self, anchors, keep, *, seq_len, label_mask, document_ids, next_token_loss_mask
    ):
        """Accept an existing sample only when it remains valid for this batch."""
        if (
            not isinstance(anchors, torch.Tensor)
            or not isinstance(keep, torch.Tensor)
            or anchors.dtype != torch.long
            or keep.dtype != torch.bool
            or anchors.device != label_mask.device
            or keep.device != label_mask.device
            or anchors.ndim != 2
            or anchors.shape != keep.shape
            or anchors.size(0) != label_mask.size(0)
            or not 0 < anchors.size(1) <= self.num_anchors
        ):
            raise ValueError("Invalid preselected anchor tensors")
        aligned = next_token_loss_mask is not None
        if aligned and (
            next_token_loss_mask.shape != label_mask.shape
            or next_token_loss_mask.device != label_mask.device
        ):
            raise ValueError(
                "Preselected anchor next-token mask must match the loss mask"
            )
        if document_ids is not None and (
            document_ids.shape != label_mask.shape
            or document_ids.device != label_mask.device
        ):
            raise ValueError("Preselected anchor document IDs must match the loss mask")
        candidates = max(label_mask.size(1) if aligned else label_mask.size(1) - 1, 0)
        if bool(
            (
                keep & ((anchors < 0) | (anchors >= candidates) | (anchors >= seq_len))
            ).any()
        ):
            raise ValueError("Preselected anchor is outside the valid context")
        safe = torch.where(keep, anchors, 0)
        if candidates:
            selected = torch.gather(label_mask, 1, safe) > 0.5
            next_mask = next_token_loss_mask if aligned else label_mask
            next_index = safe if aligned else safe + 1
            selected &= torch.gather(next_mask, 1, next_index) > 0.5
            if getattr(self, "response_window_sampling", False):
                if document_ids is not None:
                    raise ValueError(
                        "DSpark response-window sampling requires unpacked training samples"
                    )
                last_index = next_index + self.block_size - 1
                selected &= (last_index < next_mask.size(1)) & (
                    safe + self.block_size <= seq_len
                )
                for offset in range(1, self.block_size):
                    index = (next_index + offset).clamp(max=next_mask.size(1) - 1)
                    selected &= torch.gather(next_mask, 1, index) > 0.5
            if document_ids is not None:
                docs = torch.gather(document_ids, 1, safe)
                tail = (safe + self.block_size - 1 + (0 if aligned else 1)).clamp(
                    max=label_mask.size(1) - 1
                )
                selected &= (docs >= 0) & (docs == torch.gather(document_ids, 1, tail))
            if bool((keep & ~selected).any()):
                raise ValueError(
                    "Preselected anchor violates loss or document boundaries"
                )
        for positions, active in zip(safe, keep, strict=True):
            selected = positions[active]
            if selected.numel() != torch.unique(selected).numel():
                raise ValueError("Preselected anchors must be unique within a row")
        return safe, keep

    def _build_label_tensors(
        self,
        *,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        next_token_ids: Optional[torch.Tensor] = None,
        next_token_loss_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        n_blocks = anchor_positions.shape[1]
        label_offsets = (
            self._cached_arange(
                "dspark_label_offsets", self.block_size, device, view_shape=(1, 1, -1)
            )
            + 1
        )
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        label_source = input_ids
        label_mask_source = loss_mask
        gather_indices = label_indices
        if next_token_ids is not None:
            if next_token_loss_mask is None:
                raise ValueError("DSpark next_token_ids requires next_token_loss_mask")
            if (
                next_token_ids.shape != input_ids.shape
                or next_token_loss_mask.shape != loss_mask.shape
            ):
                raise ValueError(
                    "DSpark next-token labels must align with context rows: "
                    f"input={tuple(input_ids.shape)} next_ids={tuple(next_token_ids.shape)} "
                    f"mask={tuple(loss_mask.shape)} next_mask={tuple(next_token_loss_mask.shape)}"
                )
            label_source = next_token_ids
            label_mask_source = next_token_loss_mask
            gather_indices = label_indices - 1
        valid_label_mask = gather_indices < label_source.size(1)
        safe_label_indices = gather_indices.clamp(max=max(label_source.size(1) - 1, 0))
        safe_label_indices = torch.where(
            block_keep_mask.unsqueeze(-1),
            safe_label_indices,
            torch.zeros_like(safe_label_indices),
        )
        target_ids = torch.gather(
            label_source.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
        )
        target_loss_mask = torch.gather(
            label_mask_source.unsqueeze(1).expand(-1, n_blocks, -1),
            2,
            safe_label_indices,
        )
        eval_mask = (
            valid_label_mask & (target_loss_mask > 0.5) & block_keep_mask.unsqueeze(-1)
        )
        eval_mask = eval_mask.to(torch.int32).cumprod(dim=-1).bool()

        anchor_token_ids = torch.gather(
            input_ids, 1, anchor_positions.clamp(0, max(seq_len - 1, 0))
        )
        prev_token_ids = torch.cat(
            [anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]], dim=-1
        )
        return target_ids, prev_token_ids, eval_mask, label_indices

    def _markov_bias_for_active(
        self,
        *,
        active_hidden: torch.Tensor,
        active_prev_tokens: torch.Tensor,
        restricted_vocab: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        markov_head = getattr(self.draft_model, "markov_head", None)
        if markov_head is None:
            return None
        if markov_head.__class__.__name__ == "DSparkRNNMarkovHead":
            raise NotImplementedError(
                "DSpark rnn markov_head_type requires full-block logits and is not supported yet"
            )

        if restricted_vocab is None:
            return markov_head.compute_step_bias(active_prev_tokens, active_hidden)

        prev_embeddings = markov_head.get_prev_embeddings(active_prev_tokens)
        if hasattr(markov_head, "gate_proj"):
            gate = torch.sigmoid(
                markov_head.gate_proj(
                    torch.cat([active_hidden, prev_embeddings], dim=-1)
                )
            )
            prev_embeddings = gate.to(prev_embeddings.dtype) * prev_embeddings
        markov_w2 = markov_head.markov_w2.weight.index_select(
            0, restricted_vocab.to(markov_head.markov_w2.weight.device)
        )
        return F.linear(prev_embeddings, markov_w2.to(prev_embeddings.dtype))

    def _markov_inputs_for_active(
        self,
        *,
        active_hidden: torch.Tensor,
        active_prev_tokens: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return ``(markov_in, markov_w2_weight)`` for chunked fused projection."""
        markov_head = getattr(self.draft_model, "markov_head", None)
        if markov_head is None:
            return None, None
        if markov_head.__class__.__name__ == "DSparkRNNMarkovHead":
            raise NotImplementedError(
                "DSpark rnn markov_head_type requires full-block logits and is not supported yet"
            )
        prev_embeddings = markov_head.get_prev_embeddings(active_prev_tokens)
        if hasattr(markov_head, "gate_proj"):
            # Zero upstream gradients cannot protect the gate's backward from NaNs.
            gate_input = torch.cat([active_hidden, prev_embeddings], dim=-1)
            valid = torch.isfinite(gate_input).all(dim=-1, keepdim=True)
            gate = torch.sigmoid(
                markov_head.gate_proj(torch.where(valid, gate_input, 0.0))
            )
            gated = gate.to(prev_embeddings.dtype) * torch.where(
                valid, prev_embeddings, 0.0
            )
            # The loss checks both the original hidden states and these embeddings.
            prev_embeddings = torch.where(valid, gated, prev_embeddings)
        return prev_embeddings, markov_head.markov_w2.weight

    def _can_use_fused_chunked_loss(
        self,
        *,
        lm_head_weight: torch.Tensor,
        use_fused_loss: bool,
        has_preselected_scales: bool = False,
    ) -> bool:
        if self.fused_chunked_loss_mode == "false":
            return False
        if self.fused_chunked_loss_mode == "auto" and not use_fused_loss:
            return False
        if self.loss_mode != "full_vocab":
            return False
        if self.per_position_loss_weight == "dpace":
            return False
        if self.lk_loss_alpha > 0:
            return False
        if self.vat_objective is not None:
            return False
        if self.opd_objective is not None and self.opd_objective.loss_type == "e2e_tv":
            return False
        if has_preselected_scales:
            return False
        if lm_head_weight.requires_grad or hasattr(lm_head_weight, "_local_tensor"):
            return False
        markov_head = getattr(self.draft_model, "markov_head", None)
        if markov_head is not None:
            if markov_head.__class__.__name__ == "DSparkRNNMarkovHead":
                return False
            mw2 = getattr(getattr(markov_head, "markov_w2", None), "weight", None)
            if mw2 is None or hasattr(mw2, "_local_tensor"):
                return False
        return True

    def _can_use_joint_fused_ce_tv(self, use_fused_loss: bool) -> bool:
        return (
            self.fused_joint_ce_tv
            and use_fused_loss
            and self.loss_mode == "full_vocab"
            and self.lk_loss_alpha == 0
            and (self.l1_loss_alpha > 0 or self.confidence_loss_enabled)
            and (self.opd_objective is None or self.opd_objective.loss_type != "e2e_tv")
        )

    def _gather_aligned_target_hidden(
        self,
        *,
        target_last_hidden_states: Optional[torch.Tensor],
        label_indices: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        return gather_aligned_target_hidden(
            target_last_hidden_states, label_indices, block_keep_mask
        )

    def _compute_confidence_loss_terms(
        self,
        *,
        hidden_chunk: torch.Tensor,
        prev_chunk: torch.Tensor,
        weights_chunk: torch.Tensor,
        acceptance_target: torch.Tensor,
        expected_shape: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Zero weights alone cannot prevent NaN * 0 in linear or BCE backward.
        valid = (weights_chunk > 0) & torch.isfinite(acceptance_target)
        hidden_chunk = torch.where(valid.unsqueeze(-1), hidden_chunk, 0.0)
        acceptance_target = torch.where(valid, acceptance_target, 0.0)
        confidence_logits = self.draft_model.predict_confidence(
            hidden_chunk, prev_token_ids=prev_chunk
        )
        if confidence_logits is None:
            raise ValueError(
                "DSpark confidence loss requires draft_model.confidence_head"
            )
        if confidence_logits.shape != expected_shape:
            raise ValueError(
                "DSpark confidence logits must match the active-token shape: "
                f"expected={expected_shape} got={tuple(confidence_logits.shape)}"
            )
        valid = valid & torch.isfinite(confidence_logits)
        logits = torch.where(valid, confidence_logits.float(), 0.0)
        confidence_weights = torch.where(valid, weights_chunk, 0.0)
        bce = F.binary_cross_entropy_with_logits(
            logits, acceptance_target, reduction="none"
        )
        conf_sum = (bce * confidence_weights).sum()
        conf_den = confidence_weights.sum()
        accept_sum = (acceptance_target * confidence_weights).sum()
        pred_sum = (logits.detach().sigmoid() * confidence_weights).sum()
        return conf_sum, conf_den, accept_sum, pred_sum

    def _joint_loss_chunks(
        self,
        logits: torch.Tensor,
        teacher_hidden: torch.Tensor,
        labels: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        validate_labels: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor]]:
        """Chunk teacher projection and CE/TV together, keeping reductions batch-wide."""
        size = self.l1_chunk_size if self.l1_chunk_size > 0 else logits.size(0)
        teacher_ce = self.ce_target_source == _CE_TARGET_SOURCE_TARGET_ARGMAX
        greedy = (
            self.confidence_loss_enabled and self.confidence_target_mode == "greedy"
        )
        options = {"return_metrics": self.fast_logits_metrics or greedy}
        if greedy and not self.fast_logits_metrics:
            options["return_top5"] = False
        if greedy and self.l1_loss_alpha <= 0:
            options["compute_tv"] = False
        if (
            self.inplace_logits_grad
            and self.vat_objective is None
            and self.opd_objective is None
        ):
            options["inplace"] = True
        if not teacher_ce:
            if validate_labels and size < logits.size(0):
                _validate_label_tensor(logits, labels)
                validate_labels = False
            if not validate_labels:
                options["validate_labels"] = False

        chunks = logits.split(size) if size < logits.size(0) else (logits,)
        parts = []
        for index, draft in enumerate(chunks):
            start = index * size
            with torch.no_grad():
                target = F.linear(teacher_hidden[start : start + size], lm_head_weight)
            if teacher_ce:
                tv, ce, metrics = fused_total_variation_and_teacher_ce_with_metrics(
                    draft, target, **options
                )
            else:
                tv, ce, metrics = fused_total_variation_and_label_ce_with_metrics(
                    draft, target, labels[start : start + size], **options
                )
            if greedy:
                at_draft = target.gather(-1, metrics["draft_argmax"][:, None]).squeeze(
                    -1
                )
                metrics["acceptance"] = (
                    (at_draft.float() - metrics["lse_t"]).exp().clamp_(0, 1)
                )
            metrics.pop("lse_t", None)
            if len(chunks) == 1:
                return tv, ce, metrics
            parts.append((tv, ce, metrics))
        tvs, ces, chunk_metrics = zip(*parts, strict=True)
        return (
            torch.cat(tvs) if tvs[0] is not None else None,
            torch.cat(ces),
            {
                key: torch.cat([part[key] for part in chunk_metrics])
                for key in chunk_metrics[0]
            },
        )

    def _compute_distribution_losses_for_active(
        self,
        *,
        active_hidden: torch.Tensor,
        active_prev_tokens: torch.Tensor,
        active_target_hidden: torch.Tensor,
        active_weights: torch.Tensor,
        lm_head_weight: torch.Tensor,
        use_fused: bool = False,
        active_draft_logits: Optional[torch.Tensor] = None,
        active_draft_log_probs: Optional[torch.Tensor] = None,
        active_target_logits: Optional[torch.Tensor] = None,
        preselected_lk_weight: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        """Compute the DSpark distribution losses for the active (valid) rows.

        Returns ``(l1_sum, l1_den, confidence_sum, confidence_den,
        acceptance_sum, confidence_pred_sum, lk_sum, lk_den, lk_diagnostics)``.

        The confidence head learns the analytical rejection-sampling acceptance
        rate ``alpha = sum_v min(p_v, q_v) = 1 - d_TV`` between the target
        (verifier) and draft distributions, mirroring ``speculators``. The
        acceptance target is built from the frozen full-vocab distributions and
        is detached; the confidence term itself flows into the head and, through
        the shared draft hidden/Markov features, the draft backbone. Both losses
        share the same per-chunk draft/target distributions, so the draft
        full-vocab forward is not repeated when both are enabled.

        ``active_target_logits`` may carry the verifier logits already computed
        for target-argmax CE, avoiding a second target LM-head projection.
        """
        if active_hidden.numel() == 0:
            zero = active_weights.new_zeros(())
            return (
                zero,
                zero,
                zero,
                zero,
                zero,
                zero,
                zero,
                zero,
                {
                    "count": zero,
                    "acceptance_sum": zero,
                    "kl_weight_sum": zero,
                    "forward_kl_sum": zero,
                    "tv_sum": zero,
                },
            )

        l1_enabled = self.l1_loss_alpha > 0
        confidence_enabled = self.confidence_loss_enabled

        l1_sum = active_weights.new_zeros((), dtype=torch.float32)
        l1_den = active_weights.new_zeros((), dtype=torch.float32)
        if l1_enabled:
            l1_den = active_weights.float().sum()
        conf_sum = active_weights.new_zeros((), dtype=torch.float32)
        conf_den = active_weights.new_zeros((), dtype=torch.float32)
        accept_sum = active_weights.new_zeros((), dtype=torch.float32)
        pred_sum = active_weights.new_zeros((), dtype=torch.float32)

        lk_sum = active_weights.new_zeros((), dtype=torch.float32)
        loss_den = (
            active_weights.float().sum()
            if self.lk_loss_alpha > 0
            else active_weights.new_zeros((), dtype=torch.float32)
        )
        diagnostic_count = active_weights.new_zeros((), dtype=torch.float32)
        acceptance_sum = active_weights.new_zeros((), dtype=torch.float32)
        forward_kl_sum = active_weights.new_zeros((), dtype=torch.float32)
        tv_sum = active_weights.new_zeros((), dtype=torch.float32)
        weighted_forward_kl_sum = active_weights.new_zeros((), dtype=torch.float32)
        weighted_tv_sum = active_weights.new_zeros((), dtype=torch.float32)
        active_count = int(active_hidden.size(0))
        expected_shape = (active_count, int(lm_head_weight.size(0)))
        for name, tensor in (
            ("draft log probabilities", active_draft_log_probs),
            ("draft logits", active_draft_logits),
            ("target logits", active_target_logits),
        ):
            if tensor is not None and tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"DSpark precomputed {name} must have shape "
                    f"{expected_shape}, got {tuple(tensor.shape)}"
                )

        chunk_size = self.l1_chunk_size if self.l1_chunk_size > 0 else active_count
        for start in range(0, active_count, chunk_size):
            end = min(start + chunk_size, active_count)
            hidden_chunk = active_hidden[start:end]
            prev_chunk = active_prev_tokens[start:end]
            target_hidden_chunk = active_target_hidden[start:end]
            weights_chunk = active_weights[start:end].float()

            draft_logits: torch.Tensor | None = None
            draft_probs: torch.Tensor | None
            target_probs: torch.Tensor | None = None
            if not use_fused and active_draft_log_probs is not None:
                draft_probs = active_draft_log_probs[start:end].exp()
            elif use_fused and active_draft_logits is not None:
                draft_logits = active_draft_logits[start:end]
                draft_probs = None
            else:
                draft_logits = F.linear(hidden_chunk, lm_head_weight)
                markov_bias = self._markov_bias_for_active(
                    active_hidden=hidden_chunk,
                    active_prev_tokens=prev_chunk,
                    restricted_vocab=None,
                )
                if markov_bias is not None:
                    draft_logits = draft_logits + markov_bias
                draft_probs = (
                    None if use_fused else torch.softmax(draft_logits.float(), dim=-1)
                )

            with torch.no_grad():
                target_logits = (
                    active_target_logits[start:end]
                    if active_target_logits is not None
                    else F.linear(target_hidden_chunk, lm_head_weight)
                )
                if not use_fused:
                    target_probs = torch.softmax(target_logits.float(), dim=-1)

            if use_fused:
                if draft_logits is None:
                    raise RuntimeError(
                        "DSpark fused distribution loss requires draft logits"
                    )
                if l1_enabled:
                    can_inplace_tv = (
                        self.inplace_logits_grad
                        and active_draft_logits is None
                        and self.lk_loss_alpha <= 0
                    )
                    tv_kwargs = {"inplace": True} if can_inplace_tv else {}
                    tv = fused_total_variation(draft_logits, target_logits, **tv_kwargs)
                else:
                    # Confidence-only: the varying part is discarded, so skip
                    # building an autograd graph for the fused TV.
                    with torch.no_grad():
                        tv = fused_total_variation(draft_logits, target_logits)
                l1_dist = 2.0 * tv
                probabilistic_target = (1.0 - tv).clamp(0.0, 1.0)
            else:
                if draft_probs is None:
                    if draft_logits is None:
                        raise RuntimeError(
                            "DSpark distribution loss requires draft logits or "
                            "probabilities"
                        )
                    draft_probs = torch.softmax(draft_logits.float(), dim=-1)
                if l1_enabled:
                    l1_dist = (draft_probs - target_probs).abs().sum(dim=-1)
                else:
                    # Confidence-only: the varying part is discarded, so skip
                    # building an autograd graph for the eager L1 distance.
                    with torch.no_grad():
                        l1_dist = (draft_probs - target_probs).abs().sum(dim=-1)
                probabilistic_target = (1.0 - 0.5 * l1_dist).clamp(0.0, 1.0)

            if l1_enabled:
                l1_sum = l1_sum + (l1_dist * weights_chunk).sum()

            if self.lk_loss_alpha > 0:
                if active_draft_log_probs is not None:
                    draft_logit_proxy = active_draft_log_probs[start:end].float()
                elif draft_logits is not None:
                    draft_logit_proxy = draft_logits.float()
                else:
                    raise RuntimeError(
                        "DSpark LK loss requires draft logits or log probabilities"
                    )
                temperature = self.lk_temperature
                if self.lk_loss_type == "neg_log_overlap":
                    with torch.no_grad():
                        target_lk_log_probs = F.log_softmax(
                            target_logits.float() / temperature, dim=-1
                        )
                    lk_loss = negative_log_overlap_loss(
                        F.log_softmax(draft_logit_proxy / temperature, dim=-1),
                        target_lk_log_probs,
                    )
                    lk_sum = lk_sum + (lk_loss * weights_chunk).sum()
                else:
                    draft_lk_probs = torch.softmax(
                        draft_logit_proxy / temperature, dim=-1
                    )
                    target_lk_probs = torch.softmax(
                        target_logits.float() / temperature, dim=-1
                    )
                    if self.lk_loss_type == "adaptive_hybrid":
                        acceptance, forward_kl, tv = adaptive_hybrid_loss_components(
                            draft_lk_probs,
                            target_lk_probs,
                            target_lk_probs,
                        )
                        diagnostic_count = diagnostic_count + float(end - start)
                        acceptance_sum = acceptance_sum + acceptance.sum()
                        forward_kl_sum = forward_kl_sum + forward_kl.sum()
                        tv_sum = tv_sum + tv.sum()
                        weighted_forward_kl_sum = (
                            weighted_forward_kl_sum + (forward_kl * weights_chunk).sum()
                        )
                        weighted_tv_sum = weighted_tv_sum + (tv * weights_chunk).sum()
                    else:
                        lk_loss = negative_log_acceptance_loss(
                            draft_lk_probs,
                            target_lk_probs,
                        )
                        lk_sum = lk_sum + (lk_loss * weights_chunk).sum()

            if confidence_enabled:
                # The head must predict the acceptance the *served* proposal
                # mode yields. 'probabilistic' drafting samples the draft
                # softmax, so acceptance = sum_v min(p_draft, p_target) = 1-TV.
                # 'greedy' drafting (the serving default) proposes
                # argmax(p_draft) and the rejection sampler treats the draft as
                # one-hot, so acceptance collapses to p_target[argmax(p_draft)].
                if self.confidence_target_mode == "greedy":
                    # argmax is invariant to the softmax, so reuse draft_probs
                    # when present (eager) and fall back to the logits (fused).
                    draft_source = (
                        draft_probs if draft_probs is not None else draft_logits
                    )
                    if draft_source is None:
                        raise RuntimeError(
                            "DSpark greedy confidence target requires draft logits"
                        )
                    if target_probs is None:
                        target_probs = torch.softmax(target_logits.float(), dim=-1)
                    draft_argmax = draft_source.argmax(dim=-1, keepdim=True)
                    acceptance_target = (
                        target_probs.gather(-1, draft_argmax).squeeze(-1).detach()
                    )
                else:
                    acceptance_target = probabilistic_target.detach()
                c_sum, c_den, accepted, predicted = self._compute_confidence_loss_terms(
                    hidden_chunk=hidden_chunk,
                    prev_chunk=prev_chunk,
                    weights_chunk=weights_chunk,
                    acceptance_target=acceptance_target,
                    expected_shape=tuple(l1_dist.shape),
                )
                conf_sum = conf_sum + c_sum
                conf_den = conf_den + c_den
                accept_sum = accept_sum + accepted
                pred_sum = pred_sum + predicted
        kl_weight = diagnostic_count.new_zeros(())
        if self.lk_loss_alpha > 0 and self.lk_loss_type == "adaptive_hybrid":
            mean_acceptance = acceptance_sum / diagnostic_count.clamp_min(1.0)
            kl_weight = (
                torch.exp(-self.lk_hybrid_eta * mean_acceptance.detach())
                if preselected_lk_weight is None
                else preselected_lk_weight.detach()
            )
            lk_sum = (
                kl_weight * weighted_forward_kl_sum
                + (1.0 - kl_weight) * weighted_tv_sum
            )
        return (
            l1_sum,
            l1_den,
            conf_sum,
            conf_den,
            accept_sum,
            pred_sum,
            lk_sum,
            loss_den,
            {
                "count": diagnostic_count,
                "acceptance_sum": acceptance_sum,
                "kl_weight_sum": kl_weight * diagnostic_count,
                "forward_kl_sum": forward_kl_sum,
                "tv_sum": tv_sum,
            },
        )

    def _should_debug_log(self) -> bool:
        if not self.debug_log:
            return False
        rank = 0
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        if rank != 0:
            return False
        count = self._debug_forward_count
        return count <= self.debug_log_first_n or count % self.debug_log_interval == 0

    def _log_debug_preview(
        self,
        *,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        target_ids: torch.Tensor,
        prev_token_ids: torch.Tensor,
        eval_mask: torch.Tensor,
        active_logits: Optional[torch.Tensor],
        loss: torch.Tensor,
    ) -> None:
        if not self._should_debug_log():
            return
        valid_anchor = torch.nonzero(block_keep_mask, as_tuple=False)
        preview: dict[str, Any] = {}
        if valid_anchor.numel() > 0:
            batch_idx = int(valid_anchor[0, 0].detach().cpu().item())
            block_idx = int(valid_anchor[0, 1].detach().cpu().item())
            anchor = int(anchor_positions[batch_idx, block_idx].detach().cpu().item())
            preview = {
                "anchor": anchor,
                "anchor_token": int(input_ids[batch_idx, anchor].detach().cpu().item()),
                "labels": target_ids[batch_idx, block_idx]
                .detach()
                .cpu()
                .tolist()[: min(self.block_size, 8)],
                "prev": prev_token_ids[batch_idx, block_idx]
                .detach()
                .cpu()
                .tolist()[: min(self.block_size, 8)],
                "eval": eval_mask[batch_idx, block_idx]
                .to(torch.int32)
                .detach()
                .cpu()
                .tolist()[: min(self.block_size, 8)],
            }
        logger.info(
            "[dspark-trainer] batch input_shape=%s loss_tokens=%s anchors=%s sampled=%s preview=%s logits_shape=%s loss=%.6f",
            tuple(input_ids.shape),
            int(eval_mask.detach().sum().cpu().item()),
            int(block_keep_mask.numel()),
            int(block_keep_mask.detach().sum().cpu().item()),
            preview,
            tuple(active_logits.shape) if active_logits is not None else None,
            float(loss.detach().float().cpu().item()),
        )

    def _forward_anchor_blocks(
        self,
        input_ids,
        context_feature,
        anchor_positions,
        block_keep_mask,
        *,
        document_ids=None,
    ):
        seq_len = input_ids.shape[1]
        device = input_ids.device
        noise_embedding = self._create_noise_embed(
            input_ids, anchor_positions, block_keep_mask
        )
        context_position_ids, draft_position_ids = self._create_position_ids(
            anchor_positions, seq_len
        )
        windows = _resolve_sliding_windows(self.draft_model.config)
        if getattr(self, "response_window_sampling", False):
            # The bound applies independently to each anchor and each layer.
            windows = [
                DSPARK_RESPONSE_WINDOW_CONTEXT_TOKENS
                if window is None
                else min(window, DSPARK_RESPONSE_WINDOW_CONTEXT_TOKENS)
                for window in windows
            ]
        block_mask, dense_attention_mask = build_dflash_attention_masks(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            ctx_len=seq_len,
            block_size=self.block_size,
            device=device,
            windows=windows,
            document_ids=document_ids,
        )

        return self.draft_model(
            draft_input_ids=None,
            context_feature=context_feature,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
            dense_attention_mask=dense_attention_mask,
            noise_embedding=noise_embedding,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: list[torch.Tensor],
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
        label_ids: Optional[torch.Tensor] = None,
        label_mask: Optional[torch.Tensor] = None,
        target_hidden_is_raw: bool = False,
        hidden_source: Optional[str] = None,
        opd_trace: Optional[torch.Tensor] = None,
        capture_sample_coverage: bool = False,
        next_token_ids: Optional[torch.Tensor] = None,
        next_token_loss_mask: Optional[torch.Tensor] = None,
        preselected_anchor_positions: Optional[torch.Tensor] = None,
        preselected_anchor_keep_mask: Optional[torch.Tensor] = None,
        preselected_lk_weight: Optional[torch.Tensor] = None,
        preselected_confidence_scale: Optional[torch.Tensor] = None,
        preselected_l1_scale: Optional[torch.Tensor] = None,
        preselected_lk_scale: Optional[torch.Tensor] = None,
        preselected_ce_scale: Optional[torch.Tensor] = None,
        preselected_restricted_vocab: Optional[torch.Tensor] = None,
        specopd_batch: Optional[dict] = None,
        dpace_anchor_count: Optional[torch.Tensor] = None,
        *,
        preselected_selector_scale: Optional[torch.Tensor] = None,
        validated_label_vocab_size: int | None = None,
        separate_lattice_loss: bool = False,
    ):
        if separate_lattice_loss:
            raise ValueError("Separate lattice loss is only supported by LiLiCorr")
        if preselected_selector_scale is not None:
            raise ValueError("Selector loss scaling is only supported by DFlash2")
        if specopd_batch is not None:
            from verl_speco.backends.specopd_forward import proposal_loss

            return proposal_loss(self, specopd_batch, lm_head_weight)
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if preselected_restricted_vocab is not None and (
            self.loss_mode not in {"restricted_ce", "sampled_ce"}
            or not isinstance(preselected_restricted_vocab, torch.Tensor)
            or preselected_restricted_vocab.ndim != 1
            or preselected_restricted_vocab.dtype != torch.long
            or preselected_restricted_vocab.device != device
            or (
                preselected_restricted_vocab.numel() > 0
                and (
                    bool((preselected_restricted_vocab < 0).any())
                    or bool(
                        (preselected_restricted_vocab >= lm_head_weight.size(0)).any()
                    )
                    or bool(
                        (
                            preselected_restricted_vocab[1:]
                            <= preselected_restricted_vocab[:-1]
                        ).any()
                    )
                )
            )
        ):
            raise ValueError("Invalid preselected restricted vocabulary")
        if preselected_lk_weight is not None and (
            self.lk_loss_type != "adaptive_hybrid"
            or self.lk_loss_alpha <= 0
            or not isinstance(preselected_lk_weight, torch.Tensor)
            or preselected_lk_weight.numel() != 1
            or preselected_lk_weight.device != device
            or not bool(torch.isfinite(preselected_lk_weight).all())
            or not bool(
                ((preselected_lk_weight >= 0) & (preselected_lk_weight <= 1)).all()
            )
        ):
            raise ValueError("Invalid preselected adaptive LK weight")
        if preselected_confidence_scale is not None and (
            not self.confidence_loss_enabled
            or not isinstance(preselected_confidence_scale, torch.Tensor)
            or preselected_confidence_scale.numel() != 1
            or preselected_confidence_scale.device != device
            or not bool(torch.isfinite(preselected_confidence_scale).all())
            or not bool((preselected_confidence_scale >= 0).all())
        ):
            raise ValueError("Invalid preselected confidence loss scale")
        for scale, enabled in (
            (preselected_l1_scale, self.l1_loss_alpha > 0),
            (preselected_lk_scale, self.lk_loss_alpha > 0),
        ):
            if scale is not None and (
                not enabled
                or not isinstance(scale, torch.Tensor)
                or scale.numel() != 1
                or scale.device != device
                or not bool(torch.isfinite(scale).all())
                or not bool((scale >= 0).all())
            ):
                raise ValueError("Invalid preselected auxiliary loss scale")
        if preselected_ce_scale is not None and (
            self.per_position_loss_weight != "dpace"
            or not isinstance(preselected_ce_scale, torch.Tensor)
            or preselected_ce_scale.numel() != 1
            or preselected_ce_scale.device != device
            or not bool(torch.isfinite(preselected_ce_scale).all())
            or not bool(
                ((preselected_ce_scale >= 0) & (preselected_ce_scale <= 1)).all()
            )
            or (self.l1_loss_alpha > 0 and preselected_l1_scale is None)
            or (self.lk_loss_alpha > 0 and preselected_lk_scale is None)
            or (self.confidence_head_alpha > 0 and preselected_confidence_scale is None)
        ):
            raise ValueError("Invalid preselected D-PACE numerator scales")
        self._debug_forward_count += 1
        if label_ids is None:
            label_ids = input_ids
        if label_mask is None:
            label_mask = loss_mask
        label_len = label_ids.shape[1]
        context_feature = self.draft_model.extract_context_feature(hidden_states_list)
        uses_aligned_next_tokens = next_token_loss_mask is not None
        if (
            preselected_anchor_positions is None
            and preselected_anchor_keep_mask is None
        ):
            anchor_positions, block_keep_mask = self._sample_anchor_positions(
                seq_len if uses_aligned_next_tokens else label_len,
                loss_mask if uses_aligned_next_tokens else label_mask,
                device,
                document_ids=document_ids,
                next_token_loss_mask=next_token_loss_mask,
                context_len=seq_len,
            )
        else:
            anchor_positions, block_keep_mask = self._validate_preselected_anchors(
                preselected_anchor_positions,
                preselected_anchor_keep_mask,
                seq_len=seq_len,
                label_mask=loss_mask if uses_aligned_next_tokens else label_mask,
                document_ids=document_ids,
                next_token_loss_mask=next_token_loss_mask,
            )
        # Anchors must point at a real context row (the hidden states may be one
        # row shorter than the label sequence when a trailing label token exists).
        if self.opd_objective is not None:
            anchor_positions, block_keep_mask, observed, visible, rejected = (
                self.opd_objective.plan(anchor_positions, block_keep_mask, opd_trace)
            )
        block_keep_mask = block_keep_mask & (anchor_positions < seq_len)
        n_blocks = anchor_positions.shape[1]
        draft_hidden = self._forward_anchor_blocks(
            input_ids,
            context_feature,
            anchor_positions,
            block_keep_mask,
            document_ids=document_ids,
        ).view(bsz, n_blocks, self.block_size, -1)

        label_source_ids = input_ids if uses_aligned_next_tokens else label_ids
        label_source_mask = loss_mask if uses_aligned_next_tokens else label_mask
        target_ids, prev_token_ids, eval_mask, label_indices = (
            self._build_label_tensors(
                input_ids=label_source_ids,
                loss_mask=label_source_mask,
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                next_token_ids=next_token_ids,
                next_token_loss_mask=next_token_loss_mask,
            )
        )
        aligned_target_hidden = self._gather_aligned_target_hidden(
            target_last_hidden_states=target_last_hidden_states,
            label_indices=label_indices,
            block_keep_mask=block_keep_mask,
        )
        if target_hidden_is_raw:
            if (
                hidden_source != "standalone_vllm_reference"
                or self.verifier_norm is None
            ):
                raise ValueError(
                    "Raw DSpark targets require the standalone vLLM file model path"
                )
            if aligned_target_hidden is None:
                raise ValueError("Target final norm requires target_last_hidden_states")
            # Like speculators: select supervision positions first, then apply
            # the frozen verifier norm in forward before projecting targets.
            with (
                torch.no_grad(),
                torch.autocast(device_type=device.type, enabled=False),
            ):
                self.verifier_norm.eval()
                aligned_target_hidden = self.verifier_norm(aligned_target_hidden)
                bad_target_rows = ~torch.isfinite(aligned_target_hidden).all(dim=-1)
                clip = self.target_hidden_clip_value
                if clip is not None:
                    bad_target_rows |= (
                        aligned_target_hidden.float().abs().amax(dim=-1) > clip
                    )
                aligned_target_hidden = torch.nan_to_num(
                    aligned_target_hidden, nan=0.0, posinf=0.0, neginf=0.0
                )
                if clip is not None:
                    aligned_target_hidden = aligned_target_hidden.clamp(-clip, clip)
            eval_mask = eval_mask & ~bad_target_rows
        elif (
            self.ce_target_source == _CE_TARGET_SOURCE_TARGET_ARGMAX
            and aligned_target_hidden is not None
        ):
            # A nonfinite teacher row cannot supply a CE label or an acceptance reference.
            eval_mask = eval_mask & torch.isfinite(aligned_target_hidden).all(dim=-1)

        if self.opd_objective is not None:
            eval_mask = self.opd_objective.mask(eval_mask, visible).bool()
        base_loss_mask = eval_mask.float()
        # DSpark's auxiliary distribution losses retain the fixed exponential
        # position weights even when CE uses dynamic D-PACE weights.
        weight_mask = base_loss_mask
        if (
            self.opd_objective is None
            and self.vat_objective is None
            and self.loss_decay_gamma is not None
            and self.loss_decay_gamma > 0
        ):
            positions = self._cached_arange(
                "dspark_decay_positions", self.block_size, device, view_shape=(1, 1, -1)
            )
            weight_mask = weight_mask * torch.exp(
                -positions.float() / float(self.loss_decay_gamma)
            )

        if self.opd_objective is not None:
            weight_mask = self.opd_objective.weights(
                weight_mask,
                observed,
                rejected,
                gamma=self.loss_decay_gamma if self.vat_objective is None else None,
            )
        flat_targets = target_ids.reshape(-1)
        flat_prev_tokens = prev_token_ids.reshape(-1)
        flat_weights = weight_mask.reshape(-1)
        active_mask = flat_weights > 0
        flat_hidden = draft_hidden.reshape(-1, draft_hidden.size(-1))
        active_hidden = flat_hidden[active_mask]
        active_targets = flat_targets[active_mask]
        active_prev_tokens = flat_prev_tokens[active_mask]
        active_weights = flat_weights[active_mask]
        active_target_hidden = (
            aligned_target_hidden.reshape(-1, aligned_target_hidden.size(-1))[
                active_mask
            ]
            if aligned_target_hidden is not None
            else None
        )
        loss_per_token = torch.zeros_like(flat_weights)

        sanitized_rows = torch.zeros((), dtype=torch.float32, device=device)
        local_ploss_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_ce_den = torch.zeros((), dtype=torch.float32, device=device)
        local_l1_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_l1_den = torch.zeros((), dtype=torch.float32, device=device)
        local_lk_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_lk_den = torch.zeros((), dtype=torch.float32, device=device)
        lk_diagnostics = {
            "count": torch.zeros((), dtype=torch.float32, device=device),
            "acceptance_sum": torch.zeros((), dtype=torch.float32, device=device),
            "kl_weight_sum": torch.zeros((), dtype=torch.float32, device=device),
            "forward_kl_sum": torch.zeros((), dtype=torch.float32, device=device),
            "tv_sum": torch.zeros((), dtype=torch.float32, device=device),
        }
        local_conf_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_conf_den = torch.zeros((), dtype=torch.float32, device=device)
        confidence_accept_sum = torch.zeros((), dtype=torch.float32, device=device)
        confidence_pred_sum = torch.zeros((), dtype=torch.float32, device=device)
        active_logits = None
        active_log_probs = None
        restricted_vocab = None
        fused_draft_argmax: torch.Tensor | None = None
        fused_top5_hit: torch.Tensor | None = None
        use_fused_loss = self._use_fused_distribution_loss(device)
        vat_loss = flat_hidden[:0].sum()
        vat_metrics = {}
        if self.vat_objective is not None:
            vat_logits = F.linear(active_hidden, lm_head_weight)
            markov_bias = self._markov_bias_for_active(
                active_hidden=active_hidden,
                active_prev_tokens=active_prev_tokens,
                restricted_vocab=None,
            )
            if markov_bias is not None:
                vat_logits = vat_logits + markov_bias
            confidence_logits = self.draft_model.predict_confidence(
                active_hidden, prev_token_ids=active_prev_tokens
            )
            weight_mask, vat_loss, vat_metrics = self.vat_objective(
                vat_logits,
                active_hidden,
                active_target_hidden,
                lm_head_weight,
                base_loss_mask,
                active_mask,
                active_targets,
                confidence_logits,
                observed_accepted=observed if self.opd_objective is not None else None,
            )
            if self.opd_objective is not None:
                weight_mask = self.opd_objective.weights(
                    weight_mask, observed, rejected
                )
            flat_weights = weight_mask.reshape(-1)
            active_weights = flat_weights[active_mask]
        if active_targets.numel() == 0:
            # Preserve zero-gradient paths through the backbone and optional
            # heads so other ranks can safely reduce a nonempty batch.
            dummy_hidden = torch.nan_to_num(
                flat_hidden[:1], nan=0.0, posinf=0.0, neginf=0.0
            )
            dummy_prev = flat_prev_tokens[:1]
            loss = (dummy_hidden * 0.0).sum()
            markov_head = getattr(self.draft_model, "markov_head", None)
            # RNN Markov training is already unsupported for active anchors;
            # keep an empty batch usable rather than introducing a new error.
            dummy_bias = (
                None
                if markov_head is not None
                and markov_head.__class__.__name__ == "DSparkRNNMarkovHead"
                else self._markov_bias_for_active(
                    active_hidden=dummy_hidden,
                    active_prev_tokens=dummy_prev,
                    restricted_vocab=None,
                )
            )
            if dummy_bias is not None:
                loss = (
                    loss
                    + (
                        torch.nan_to_num(dummy_bias, nan=0.0, posinf=0.0, neginf=0.0)
                        * 0.0
                    ).sum()
                )
            if self.confidence_loss_enabled:
                dummy_confidence = self.draft_model.predict_confidence(
                    dummy_hidden,
                    prev_token_ids=dummy_prev,
                )
                if dummy_confidence is not None:
                    loss = (
                        loss
                        + (
                            torch.nan_to_num(
                                dummy_confidence, nan=0.0, posinf=0.0, neginf=0.0
                            )
                            * 0.0
                        ).sum()
                    )
        else:
            ce_targets = active_targets
            active_target_logits = None
            needs_target_distribution = (
                self.l1_loss_alpha > 0
                or self.lk_loss_alpha > 0
                or self.confidence_loss_enabled
            ) and not (
                self.opd_objective is not None
                and self.opd_objective.loss_type == "e2e_tv"
            )
            # Confidence is reduced separately from the chunked vocabulary loss.
            has_preselected_scales = any(
                scale is not None
                for scale in (
                    preselected_lk_weight,
                    preselected_l1_scale,
                    preselected_lk_scale,
                    preselected_ce_scale,
                )
            )
            teacher_ce = self.ce_target_source == _CE_TARGET_SOURCE_TARGET_ARGMAX
            use_fused_chunked_loss = self._can_use_fused_chunked_loss(
                lm_head_weight=lm_head_weight,
                use_fused_loss=use_fused_loss,
                has_preselected_scales=has_preselected_scales,
            ) and (
                (not needs_target_distribution and not teacher_ce)
                or active_target_hidden is not None
            )
            if use_fused_chunked_loss:
                has_target = needs_target_distribution or teacher_ce
                resolved_chunk_size = (
                    self.fused_chunk_size
                    if self.fused_chunk_size > 0
                    else (self.l1_chunk_size if self.l1_chunk_size > 0 else 1024)
                )
                if not self._logged_fused_chunked_loss:
                    logger.info(
                        "[dspark-trainer] unified fused chunked vocab loss enabled "
                        "(mode=%s chunk_size=%s triton=%s ce_source=%s conf_mode=%s)",
                        self.fused_chunked_loss_mode,
                        resolved_chunk_size,
                        use_fused_loss,
                        self.ce_target_source,
                        self.confidence_target_mode,
                    )
                    self._logged_fused_chunked_loss = True
                markov_in, markov_w2_weight = self._markov_inputs_for_active(
                    active_hidden=active_hidden,
                    active_prev_tokens=active_prev_tokens,
                )
                chunked_finite_target_hidden: Optional[torch.Tensor] = None
                if has_target:
                    assert active_target_hidden is not None
                    if target_hidden_is_raw or teacher_ce:
                        # Raw and teacher-argmax rows were already filtered before compaction.
                        chunked_finite_target_hidden = torch.ones(
                            active_hidden.size(0), device=device, dtype=torch.bool
                        )
                    else:
                        chunked_finite_target_hidden = torch.isfinite(
                            active_target_hidden
                        ).all(dim=-1)
                validate_labels = not teacher_ce and (
                    validated_label_vocab_size != lm_head_weight.size(0)
                    or next_token_ids is not None
                    or uses_aligned_next_tokens
                )
                greedy_conf = bool(
                    self.confidence_loss_enabled
                    and self.confidence_target_mode == "greedy"
                )
                need_tv = bool(
                    self.l1_loss_alpha > 0
                    or (self.confidence_loss_enabled and not greedy_conf)
                )
                (
                    combined_vocab_loss,
                    active_loss_raw,
                    chunked_tv,
                    chunked_greedy_accept,
                    fused_draft_argmax,
                    fused_top5_hit,
                    chunked_target_argmax,
                    effective_target_valid,
                ) = fused_chunked_vocab_loss(
                    active_hidden=active_hidden,
                    lm_head_weight=lm_head_weight,
                    active_weights=active_weights,
                    markov_in=markov_in,
                    markov_w2_weight=markov_w2_weight,
                    active_target_hidden=(active_target_hidden if has_target else None),
                    labels=(None if teacher_ce else ce_targets),
                    finite_target_hidden=chunked_finite_target_hidden,
                    ce_loss_alpha=self.ce_loss_alpha,
                    l1_loss_alpha=self.l1_loss_alpha,
                    has_target=has_target,
                    teacher_ce=teacher_ce,
                    compute_tv=need_tv,
                    compute_greedy=greedy_conf,
                    return_metrics=True,
                    return_top5=True,
                    chunk_size=resolved_chunk_size,
                    validate_labels=validate_labels,
                    use_triton=use_fused_loss,
                    overlap_streams=self.fused_chunked_overlap_streams,
                )
                if teacher_ce:
                    active_targets = chunked_target_argmax
                finite_loss = torch.isfinite(active_loss_raw)
                sanitized_rows = (~finite_loss).sum().to(dtype=torch.float32)
                active_loss = torch.where(
                    finite_loss, active_loss_raw, torch.zeros_like(active_loss_raw)
                )
                active_loss_weights = active_weights * finite_loss.to(
                    dtype=active_weights.dtype
                )
                loss_per_token[active_mask] = active_loss
                local_ce_den = active_loss_weights.sum()
                local_ploss_sum = (active_loss * active_loss_weights).sum()
                if needs_target_distribution:
                    distribution_mask = finite_loss & effective_target_valid
                    dist_weights = active_weights.float() * distribution_mask.float()
                    if self.l1_loss_alpha > 0:
                        safe_tv = torch.where(
                            distribution_mask,
                            chunked_tv,
                            torch.zeros_like(chunked_tv),
                        )
                        local_l1_sum = (2.0 * safe_tv * dist_weights).sum()
                        local_l1_den = dist_weights.sum()
                    if self.confidence_loss_enabled:
                        if greedy_conf:
                            acceptance_target = torch.where(
                                distribution_mask,
                                chunked_greedy_accept,
                                torch.zeros_like(chunked_greedy_accept),
                            ).detach()
                        else:
                            acceptance_target = torch.where(
                                distribution_mask,
                                (1.0 - chunked_tv).clamp(0.0, 1.0),
                                torch.zeros_like(chunked_tv),
                            ).detach()
                        (
                            local_conf_sum,
                            local_conf_den,
                            confidence_accept_sum,
                            confidence_pred_sum,
                        ) = self._compute_confidence_loss_terms(
                            hidden_chunk=active_hidden,
                            prev_chunk=active_prev_tokens,
                            weights_chunk=dist_weights,
                            acceptance_target=acceptance_target,
                            expected_shape=tuple(active_loss.shape),
                        )
                        confidence_loss = (
                            local_conf_sum / local_conf_den.clamp(min=1e-6)
                            if preselected_confidence_scale is None
                            else local_conf_sum
                            * preselected_confidence_scale.detach()
                            / local_ce_den.clamp(min=1e-6)
                        )
                        loss = combined_vocab_loss + (
                            confidence_loss * self.confidence_head_alpha
                        )
                    else:
                        loss = combined_vocab_loss
                else:
                    loss = combined_vocab_loss
            else:
                use_joint_fused_ce_tv = (
                    self._can_use_joint_fused_ce_tv(use_fused_loss)
                    and active_target_hidden is not None
                )
                joint_tv: torch.Tensor | None = None
                joint_finite_target_hidden: torch.Tensor | None = None

                if self.ce_target_source == _CE_TARGET_SOURCE_TARGET_ARGMAX:
                    if self.loss_mode != "full_vocab":
                        raise ValueError(
                            "DSpark target_argmax CE currently requires "
                            "dspark_loss_mode='full_vocab'"
                        )
                    if self.l1_chunk_size > 0 and not use_joint_fused_ce_tv:
                        raise ValueError(
                            "DSpark target_argmax CE currently requires "
                            "dspark_l1_chunk_size=0"
                        )
                    if active_target_hidden is None:
                        raise ValueError(
                            "DSpark target_argmax CE requires target_last_hidden_states"
                        )
                    if not use_joint_fused_ce_tv:
                        with torch.no_grad():
                            active_target_logits = F.linear(
                                active_target_hidden, lm_head_weight
                            )
                            ce_targets = active_target_logits.argmax(dim=-1)
                            # Align the accuracy/acceptance diagnostics with the training
                            # objective: measure draft argmax against the TARGET model's
                            # argmax (the real speculative acceptance reference) rather
                            # than the dataset label. This makes `sim_acc_len` the same
                            # quantity that serving measures.
                            active_targets = ce_targets
                if self.loss_mode in {"restricted_ce", "sampled_ce"}:
                    restricted_vocab = (
                        self._build_restricted_vocab(
                            input_ids, ce_targets, int(lm_head_weight.shape[0])
                        )
                        if preselected_restricted_vocab is None
                        else preselected_restricted_vocab
                    )
                    if preselected_restricted_vocab is not None:
                        active_ce_targets = torch.searchsorted(
                            restricted_vocab, ce_targets
                        )
                        if (
                            not restricted_vocab.numel()
                            or bool(
                                (active_ce_targets >= restricted_vocab.numel()).any()
                            )
                            or not bool(
                                (
                                    restricted_vocab[active_ce_targets] == ce_targets
                                ).all()
                            )
                        ):
                            raise ValueError(
                                "Preselected restricted vocabulary omits CE targets"
                            )
                    else:
                        active_ce_targets = torch.searchsorted(
                            restricted_vocab, ce_targets
                        )
                    restricted_weight = lm_head_weight.index_select(0, restricted_vocab)
                    active_logits = F.linear(active_hidden, restricted_weight)
                    markov_bias = self._markov_bias_for_active(
                        active_hidden=active_hidden,
                        active_prev_tokens=active_prev_tokens,
                        restricted_vocab=restricted_vocab,
                    )
                    if markov_bias is not None:
                        active_logits = active_logits + markov_bias
                    if use_fused_loss:
                        can_inplace_restricted_ce = (
                            self.inplace_logits_grad
                            and self.vat_objective is None
                            and self.opd_objective is None
                        )
                        ce_kwargs: dict[str, Any] = {}
                        if can_inplace_restricted_ce:
                            ce_kwargs["inplace"] = True
                        if self.fast_logits_metrics:
                            active_loss, ce_metrics = (
                                fused_label_cross_entropy_with_metrics(
                                    active_logits,
                                    active_ce_targets,
                                    **ce_kwargs,
                                )
                            )
                            fused_draft_argmax = ce_metrics["draft_argmax"]
                            fused_top5_hit = ce_metrics["top5_hit"]
                        else:
                            active_loss = fused_label_cross_entropy(
                                active_logits, active_ce_targets, **ce_kwargs
                            )
                    else:
                        active_loss = F.cross_entropy(
                            active_logits, active_ce_targets, reduction="none"
                        )
                else:
                    if self.vat_objective is not None:
                        active_logits = vat_logits
                    else:
                        active_logits = F.linear(active_hidden, lm_head_weight)
                        markov_bias = self._markov_bias_for_active(
                            active_hidden=active_hidden,
                            active_prev_tokens=active_prev_tokens,
                            restricted_vocab=None,
                        )
                        if markov_bias is not None:
                            active_logits = active_logits + markov_bias
                    validate_labels = (
                        self.ce_target_source == _CE_TARGET_SOURCE_LABELS
                        and (
                            validated_label_vocab_size != lm_head_weight.size(0)
                            or next_token_ids is not None
                            or uses_aligned_next_tokens
                        )
                    )
                    if use_joint_fused_ce_tv:
                        assert active_target_hidden is not None
                        # Raw and teacher-argmax rows were already filtered before compaction.
                        safe_target_hidden = active_target_hidden
                        if (
                            not target_hidden_is_raw
                            and self.ce_target_source == _CE_TARGET_SOURCE_LABELS
                        ):
                            joint_finite_target_hidden = torch.isfinite(
                                active_target_hidden
                            ).all(dim=-1)
                            safe_target_hidden = torch.where(
                                joint_finite_target_hidden[:, None],
                                active_target_hidden,
                                0.0,
                            )
                        joint_tv, active_loss, joint_metrics = self._joint_loss_chunks(
                            active_logits,
                            safe_target_hidden,
                            ce_targets,
                            lm_head_weight,
                            validate_labels=validate_labels,
                        )
                        if self.ce_target_source == _CE_TARGET_SOURCE_TARGET_ARGMAX:
                            active_targets = joint_metrics["target_argmax"]
                        fused_draft_argmax = joint_metrics.get("draft_argmax")
                        if self.fast_logits_metrics:
                            fused_top5_hit = joint_metrics["top5_hit"]
                    elif use_fused_loss:
                        can_inplace_ce = (
                            self.inplace_logits_grad
                            and self.l1_loss_alpha <= 0
                            and self.lk_loss_alpha <= 0
                            and self.vat_objective is None
                            and self.opd_objective is None
                        )
                        if (
                            self.inplace_logits_grad
                            and not can_inplace_ce
                            and not self._logged_inplace_logits_grad_skip
                        ):
                            logger.warning(
                                "[dspark-trainer] skipping in-place logits gradient "
                                "overwrite because active_logits is shared across multiple "
                                "autograd losses (enable dspark_fused_joint_ce_tv=True "
                                "with dspark_lk_loss_alpha=0 "
                                "for single-consumer joint CE+TV)"
                            )
                            self._logged_inplace_logits_grad_skip = True
                        inplace_kwargs = {"inplace": True} if can_inplace_ce else {}
                        if not validate_labels:
                            inplace_kwargs["validate_labels"] = False
                        if self.fast_logits_metrics:
                            active_loss, ce_metrics = (
                                fused_label_cross_entropy_with_metrics(
                                    active_logits,
                                    ce_targets,
                                    **inplace_kwargs,
                                )
                            )
                            fused_draft_argmax = ce_metrics["draft_argmax"]
                            fused_top5_hit = ce_metrics["top5_hit"]
                        else:
                            active_loss = fused_label_cross_entropy(
                                active_logits,
                                ce_targets,
                                **inplace_kwargs,
                            )
                    else:
                        active_log_probs = F.log_softmax(active_logits.float(), dim=-1)
                        active_loss = F.nll_loss(
                            active_log_probs, ce_targets, reduction="none"
                        )

                finite_loss = torch.isfinite(active_loss)
                sanitized_rows = (~finite_loss).sum().to(dtype=torch.float32)
                active_loss = torch.where(
                    finite_loss, active_loss, torch.zeros_like(active_loss)
                )
                ce_active_weights = active_weights
                if self.per_position_loss_weight == "dpace":
                    if dpace_anchor_count is not None and (
                        not torch.is_tensor(dpace_anchor_count)
                        or dpace_anchor_count.numel() != 1
                        or dpace_anchor_count.device != device
                        or not bool(torch.isfinite(dpace_anchor_count).all())
                        or not bool((dpace_anchor_count >= 0).all())
                    ):
                        raise ValueError("Invalid D-PACE sequence anchor count")
                    weight_anchor_count = dpace_anchor_count
                    if weight_anchor_count is None and document_ids is not None:
                        block_loss_valid = torch.zeros_like(base_loss_mask)
                        block_loss_valid.view(-1)[active_mask] = finite_loss.to(
                            block_loss_valid.dtype
                        )
                        weight_anchor_count = self._dpace_document_anchor_counts(
                            anchor_positions,
                            block_loss_valid.gt(0).any(dim=-1),
                            document_ids,
                            dtype=base_loss_mask.dtype,
                        )
                    ce_weight_mask = self._dpace_weight_mask(
                        per_token_ce=active_loss,
                        finite_loss=finite_loss,
                        active_mask=active_mask,
                        base_loss_mask=base_loss_mask,
                        sequence_anchor_count=weight_anchor_count,
                    )
                    ce_active_weights = ce_weight_mask.reshape(-1)[active_mask]
                active_loss_weights = ce_active_weights * finite_loss.to(
                    dtype=ce_active_weights.dtype
                )
                distribution_loss_weights = active_weights * finite_loss.to(
                    dtype=active_weights.dtype
                )
                loss_per_token[active_mask] = active_loss
                local_ce_den = active_loss_weights.sum()
                valid_token_count = local_ce_den.clamp(min=1e-6)
                local_ploss_sum = (active_loss * active_loss_weights).sum()
                ce_loss = local_ploss_sum / valid_token_count
                if needs_target_distribution:
                    if active_target_hidden is None:
                        raise ValueError(
                            "DSpark L1/LK/confidence losses require target_last_hidden_states. "
                            "Enable old-logprob dflash_aux_plus_last collection or disable "
                            "dspark_l1_loss_alpha, dspark_lk_loss_alpha and dspark_confidence_loss_alpha."
                        )
                    if use_joint_fused_ce_tv:
                        distribution_mask = finite_loss
                        dist_weights = distribution_loss_weights.float()
                        if joint_finite_target_hidden is not None:
                            distribution_mask = finite_loss & joint_finite_target_hidden
                            dist_weights = dist_weights * joint_finite_target_hidden
                        if self.l1_loss_alpha > 0:
                            assert joint_tv is not None
                            l1_dist = 2.0 * joint_tv
                            local_l1_sum = (
                                torch.where(
                                    distribution_mask,
                                    l1_dist,
                                    torch.zeros_like(l1_dist),
                                )
                                * dist_weights
                            ).sum()
                            local_l1_den = dist_weights.sum()
                        if self.confidence_loss_enabled:
                            if self.confidence_target_mode == "greedy":
                                acceptance_target = joint_metrics["acceptance"].detach()
                            else:
                                assert joint_tv is not None
                                acceptance_target = (1.0 - joint_tv.detach()).clamp(
                                    0.0, 1.0
                                )
                            (
                                local_conf_sum,
                                local_conf_den,
                                confidence_accept_sum,
                                confidence_pred_sum,
                            ) = self._compute_confidence_loss_terms(
                                hidden_chunk=active_hidden,
                                prev_chunk=active_prev_tokens,
                                weights_chunk=dist_weights,
                                acceptance_target=acceptance_target,
                                expected_shape=tuple(active_loss.shape),
                            )
                    else:
                        finite_target_hidden = torch.isfinite(active_target_hidden).all(
                            dim=-1
                        )
                        distribution_mask = finite_loss & finite_target_hidden
                        if distribution_mask.any():
                            all_rows = bool(distribution_mask.all())
                            reusable_draft_logits = None
                            reusable_draft_log_probs = None
                            # Full-vocab CE already normalizes the complete LM head and Markov
                            # bias. Restricted/sampled CE must rebuild full-vocab probabilities
                            # for the L1 and confidence targets inside the loss helper.
                            if restricted_vocab is None:
                                if use_fused_loss:
                                    reusable_draft_logits = (
                                        active_logits
                                        if all_rows
                                        else active_logits[distribution_mask]
                                    )
                                else:
                                    if active_log_probs is None:
                                        raise ValueError(
                                            "DSpark distribution losses require active_log_probs"
                                        )
                                    reusable_draft_log_probs = (
                                        active_log_probs
                                        if all_rows
                                        else active_log_probs[distribution_mask]
                                    )
                            (
                                local_l1_sum,
                                local_l1_den,
                                local_conf_sum,
                                local_conf_den,
                                confidence_accept_sum,
                                confidence_pred_sum,
                                local_lk_sum,
                                local_lk_den,
                                lk_diagnostics,
                            ) = self._compute_distribution_losses_for_active(
                                active_hidden=(
                                    active_hidden
                                    if all_rows
                                    else active_hidden[distribution_mask]
                                ),
                                active_prev_tokens=(
                                    active_prev_tokens
                                    if all_rows
                                    else active_prev_tokens[distribution_mask]
                                ),
                                active_target_hidden=(
                                    active_target_hidden
                                    if all_rows
                                    else active_target_hidden[distribution_mask]
                                ),
                                active_weights=(
                                    distribution_loss_weights
                                    if all_rows
                                    else distribution_loss_weights[distribution_mask]
                                ),
                                lm_head_weight=lm_head_weight,
                                use_fused=use_fused_loss,
                                active_draft_logits=reusable_draft_logits,
                                active_draft_log_probs=reusable_draft_log_probs,
                                active_target_logits=(
                                    active_target_logits
                                    if all_rows
                                    else (
                                        active_target_logits[distribution_mask]
                                        if active_target_logits is not None
                                        else None
                                    )
                                ),
                                preselected_lk_weight=preselected_lk_weight,
                            )
                    if preselected_ce_scale is None:
                        l1_loss = (
                            local_l1_sum / local_l1_den.clamp(min=1e-6)
                            if preselected_l1_scale is None
                            else local_l1_sum
                            * preselected_l1_scale.detach()
                            / local_ce_den.clamp(min=1e-6)
                        )
                        lk_loss = (
                            local_lk_sum / local_lk_den.clamp(min=1e-6)
                            if preselected_lk_scale is None
                            else local_lk_sum
                            * preselected_lk_scale.detach()
                            / local_ce_den.clamp(min=1e-6)
                        )
                        confidence_loss = (
                            local_conf_sum / local_conf_den.clamp(min=1e-6)
                            if preselected_confidence_scale is None
                            else local_conf_sum
                            * preselected_confidence_scale.detach()
                            / local_ce_den.clamp(min=1e-6)
                        )
                else:
                    l1_loss = local_ploss_sum.new_zeros(())
                    lk_loss = local_ploss_sum.new_zeros(())
                    confidence_loss = local_ploss_sum.new_zeros(())
                if preselected_ce_scale is None:
                    loss = (
                        (ce_loss * self.ce_loss_alpha)
                        + (l1_loss * self.l1_loss_alpha)
                        + (lk_loss * self.lk_loss_alpha)
                        + (confidence_loss * self.confidence_head_alpha)
                    )
                else:
                    loss = (
                        local_ploss_sum
                        * preselected_ce_scale.detach()
                        * self.ce_loss_alpha
                    )
                    if preselected_l1_scale is not None:
                        loss = (
                            loss
                            + local_l1_sum
                            * preselected_l1_scale.detach()
                            * self.l1_loss_alpha
                        )
                    if preselected_lk_scale is not None:
                        loss = (
                            loss
                            + local_lk_sum
                            * preselected_lk_scale.detach()
                            * self.lk_loss_alpha
                        )
                    if preselected_confidence_scale is not None:
                        loss = (
                            loss
                            + local_conf_sum
                            * preselected_confidence_scale.detach()
                            * self.confidence_head_alpha
                        )

        if self.opd_objective is not None and self.opd_objective.loss_type == "e2e_tv":
            opd_logits = active_logits
            if opd_logits is None:
                opd_logits = F.linear(active_hidden, lm_head_weight)
                bias = self._markov_bias_for_active(
                    active_hidden=active_hidden,
                    active_prev_tokens=active_prev_tokens,
                    restricted_vocab=None,
                )
                if bias is not None:
                    opd_logits = opd_logits + bias
            loss = self.opd_objective(
                opd_logits,
                active_target_hidden,
                lm_head_weight,
                base_loss_mask,
                active_mask,
                position_weights=weight_mask,
            )
        opd_metrics = (
            self.opd_objective.metrics(loss, observed, base_loss_mask)
            if self.opd_objective is not None
            else {}
        )
        loss = loss + vat_loss
        with torch.no_grad():
            flat_eval_mask = eval_mask.reshape(-1)
            binary_eval_mask = flat_eval_mask & (flat_weights > 0)
            correct = torch.zeros_like(flat_weights, dtype=torch.bool)
            top1_correct = torch.zeros((), dtype=torch.float32, device=device)
            top5_correct = torch.zeros((), dtype=torch.float32, device=device)
            quality_token_count = torch.zeros((), dtype=torch.float32, device=device)
            sampled_vocab_size = torch.tensor(
                float(restricted_vocab.numel())
                if restricted_vocab is not None
                else float(lm_head_weight.shape[0]),
                dtype=torch.float32,
                device=device,
            )
            if (
                active_logits is not None or fused_draft_argmax is not None
            ) and active_targets.numel() > 0:
                metric_targets = (
                    active_ce_targets
                    if restricted_vocab is not None
                    else active_targets
                )
                if fused_draft_argmax is not None:
                    pred_local = fused_draft_argmax
                else:
                    assert active_logits is not None
                    pred_local = active_logits.argmax(dim=-1)
                active_correct = pred_local.eq(metric_targets)
                correct[active_mask] = active_correct
                top1_correct = active_correct.float().sum()
                if fused_top5_hit is None:
                    assert active_logits is not None
                    topk = min(5, active_logits.size(-1))
                    top_ids = active_logits.topk(topk, dim=-1).indices
                    fused_top5_hit = top_ids.eq(metric_targets.unsqueeze(-1)).any(
                        dim=-1
                    )
                top5_correct = fused_top5_hit.float().sum()
                quality_token_count = active_targets.new_tensor(
                    float(active_targets.numel()), dtype=torch.float32
                )

            binary_weights = binary_eval_mask.view(
                bsz, n_blocks, self.block_size
            ).float()
            loss_3d = loss_per_token.view(bsz, n_blocks, self.block_size)
            correct_3d = correct.view(bsz, n_blocks, self.block_size).float()
            count_per_position = binary_weights.sum(dim=(0, 1)).to(torch.float32)
            loss_sum_per_position = (loss_3d * binary_weights).sum(dim=(0, 1))
            correct_per_position = correct_3d.sum(dim=(0, 1))
            loss_per_position = loss_sum_per_position / count_per_position.clamp(
                min=1.0
            )
            acc_per_position = correct_per_position / count_per_position.clamp(min=1.0)
            # Prefix acceptance per block; the per-position accuracies above are
            # marginals and cannot be combined into it. Labels here are shifted
            # by one, so unlike DFlash there is no anchor column: every position
            # is a real prediction and none may be sliced off.
            accepted_length_sum, scored_block_count = _block_acceptance_counts(
                correct.view(bsz, n_blocks, self.block_size),
                binary_weights > 0,
            )
            valid_token_count = active_weights.sum().to(dtype=torch.float32)
            weighted_token_count = flat_weights.sum().to(dtype=torch.float32)
            accuracy = correct.float().sum() / binary_eval_mask.float().sum().clamp(
                min=1.0
            )

        self._log_debug_preview(
            input_ids=input_ids,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            target_ids=target_ids,
            prev_token_ids=prev_token_ids,
            eval_mask=eval_mask,
            active_logits=active_logits,
            loss=loss,
        )

        diagnostics = {
            "correct_count": correct.float().sum().detach(),
            "eval_token_count": binary_eval_mask.float().sum().detach(),
            "top1_correct_count": top1_correct.detach(),
            "top5_correct_count": top5_correct.detach(),
            "quality_token_count": quality_token_count.detach(),
            "valid_token_count": valid_token_count.detach(),
            "weighted_token_count": weighted_token_count.detach(),
            "ce_loss_sum": local_ploss_sum.detach(),
            "active_target_count": torch.tensor(
                active_targets.numel(), dtype=torch.float32, device=device
            ),
            "ce_weighted_token_count": local_ce_den.detach(),
            "l1_loss_sum": local_l1_sum.detach(),
            "l1_weighted_token_count": local_l1_den.detach(),
            "lk_loss_sum": local_lk_sum.detach(),
            "lk_weighted_token_count": local_lk_den.detach(),
            "lk_diagnostic_token_count": lk_diagnostics["count"].detach(),
            "lk_acceptance_sum": lk_diagnostics["acceptance_sum"].detach(),
            "lk_kl_weight_sum": lk_diagnostics["kl_weight_sum"].detach(),
            "lk_forward_kl_sum": lk_diagnostics["forward_kl_sum"].detach(),
            "lk_tv_sum": lk_diagnostics["tv_sum"].detach(),
            "confidence_loss_sum": local_conf_sum.detach(),
            "confidence_weighted_token_count": local_conf_den.detach(),
            "confidence_accept_rate_sum": confidence_accept_sum.detach(),
            "confidence_pred_mean_sum": confidence_pred_sum.detach(),
            "sanitized_rows": sanitized_rows.detach(),
            "masked_rows": (~binary_eval_mask & flat_eval_mask).float().sum().detach(),
            "sampled_vocab_size": sampled_vocab_size.detach(),
            "loss_mode_id": torch.tensor(
                {"full_vocab": 0.0, "restricted_ce": 1.0, "sampled_ce": 2.0}.get(
                    self.loss_mode, 0.0
                ),
                dtype=torch.float32,
                device=device,
            ),
            "distribution_loss_impl_id": torch.tensor(
                1.0 if use_fused_loss else 0.0,
                dtype=torch.float32,
                device=device,
            ),
            "loss_sum_per_position": loss_sum_per_position.detach(),
            "correct_per_position": correct_per_position.detach(),
            "count_per_position": count_per_position.detach(),
            "accepted_length_sum": accepted_length_sum.detach(),
            "scored_block_count": scored_block_count.detach(),
            "local_ploss_sum": local_ploss_sum.detach(),
        }
        diagnostics.update(vat_metrics)
        diagnostics.update(opd_metrics)
        if self.vat_objective is not None:
            diagnostics["vat/ce_loss"] = (
                local_ploss_sum / local_ce_den.clamp_min(1e-6)
            ).detach()

        if capture_sample_coverage:
            with torch.no_grad():
                rows = torch.arange(bsz, device=device).view(bsz, 1)
                if document_ids is None:
                    anchor_sample_ids = rows.expand_as(anchor_positions)
                else:
                    anchor_sample_ids = document_ids.gather(
                        1, anchor_positions.clamp(max=seq_len - 1)
                    )
                if active_targets.numel() > 0:
                    sample_ids = anchor_sample_ids.unsqueeze(-1).expand_as(eval_mask)
                    active_sample_ids = sample_ids.reshape(-1)[active_mask][
                        active_loss_weights > 0
                    ]
                    diagnostics["active_sample_indices"] = active_sample_ids.unique()
                else:
                    diagnostics["active_sample_indices"] = rows.reshape(-1)[:0]
        return (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            diagnostics,
        )


class DSparkTrainerBackend(DFlashTrainerBackend):
    def __init__(self, config, target_model_config):
        training_cfg = _nested_get(config, ("rollout", "drafter", "training"), {})
        if _nested_get(training_cfg, ("dspark_response_window_sampling",), False):
            if self.model_type != "dspark":
                raise ValueError(
                    f"{self.model_type} does not support dspark_response_window_sampling."
                )
            if _nested_get(training_cfg, ("packing", "enable"), False):
                raise ValueError(
                    "DSpark response-window sampling requires unpacked training samples. "
                    "Set actor_rollout_ref.rollout.drafter.training.packing.enable=false."
                )
        super().__init__(config, target_model_config)

    @property
    def model_type(self):
        return "dspark"

    def _training_value(
        self, training_cfg, dspark_key: str, dflash_key: str, default: Any
    ):
        value = training_cfg.get(dspark_key, None)
        if value is not None:
            return value
        return training_cfg.get(dflash_key, default)

    def _build_target_lm_head(self, target_model_path: str, target_hf_config=None):
        target_lm_head = super()._build_target_lm_head(
            target_model_path, target_hf_config
        )
        actor_config = getattr(self.config, "actor", None)
        actor_strategy = (
            ""
            if actor_config is None
            else (
                actor_config.get("strategy", "")
                if hasattr(actor_config, "get")
                else getattr(actor_config, "strategy", "")
            )
        )
        target_weight = getattr(getattr(target_lm_head, "fc", None), "weight", None)
        if str(actor_strategy).lower() == "veomni" and torch.is_tensor(target_weight):
            target_weight_tensor = cast(torch.Tensor, target_weight)
            if (
                target_weight_tensor.device.type == "npu"
                and target_weight_tensor.dtype != torch.bfloat16
            ):
                target_lm_head = target_lm_head.to(dtype=torch.bfloat16)
                logger.debug(
                    "[dspark-trainer] keep the frozen NPU VeOmni target lm_head in bfloat16"
                )
        return target_lm_head

    def _normalize_dflash_config(
        self, drafter_config, target_hf_config, normalized_state, spec_model_path
    ):
        training_cfg = self.config.rollout.drafter.training
        if training_cfg.get("dspark_num_target_layers", None) is not None:
            if getattr(drafter_config, "num_context_layers", None) is None:
                drafter_config.num_context_layers = int(
                    training_cfg["dspark_num_target_layers"]
                )
        drafter_config = super()._normalize_dflash_config(
            drafter_config,
            target_hf_config,
            normalized_state,
            spec_model_path,
        )
        return self._normalize_dspark_confidence_config(
            drafter_config, normalized_state, spec_model_path, training_cfg
        )

    def _normalize_dspark_confidence_config(
        self, drafter_config, normalized_state, spec_model_path, training_cfg
    ):
        """Resolve the confidence-head topology from config, checkpoint and training.

        Whether the head exists, and whether its input includes the Markov
        previous-token embedding, follows what is actually present. Training
        knobs may only align with the checkpoint topology; a mismatch fails
        closed instead of silently loading an incompatible head through
        ``strict=False``. A markov-less head with ``markov_rank>0`` is only
        valid for offline training because the served vLLM head is Markov-fused.
        """
        training_head_alpha = float(
            training_cfg.get("dspark_confidence_head_alpha", 0.0) or 0.0
        )
        training_loss_alpha = float(
            training_cfg.get("dspark_confidence_loss_alpha", 0.0) or 0.0
        )
        if training_head_alpha < 0 or training_loss_alpha < 0:
            raise ValueError(
                "DSpark confidence-head and loss alphas must be non-negative"
            )

        state = normalized_state or {}
        confidence_weight = state.get("confidence_head.proj.weight")
        confidence_bias = state.get("confidence_head.proj.bias")
        if (confidence_weight is None) != (confidence_bias is None):
            raise ValueError(
                "DSpark checkpoint must contain both confidence_head.proj.weight "
                f"and confidence_head.proj.bias: model_path={spec_model_path}"
            )

        training_requests_head = training_head_alpha > 0 or training_loss_alpha > 0
        config_enables_head = bool(
            getattr(drafter_config, "enable_confidence_head", False)
        )
        checkpoint_has_head = confidence_weight is not None
        enable_confidence_head = (
            training_requests_head or config_enables_head or checkpoint_has_head
        )
        confidence_with_markov = bool(
            getattr(drafter_config, "confidence_head_with_markov", True)
        )
        if training_requests_head:
            confidence_with_markov = bool(
                training_cfg.get("dspark_confidence_head_with_markov", True)
            )

        if checkpoint_has_head:
            if confidence_weight.ndim != 2 or int(confidence_weight.shape[0]) != 1:
                raise ValueError(
                    "DSpark confidence_head.proj.weight must have shape [1, input_dim], "
                    f"got {tuple(confidence_weight.shape)} in {spec_model_path}"
                )
            if confidence_bias.ndim != 1 or tuple(confidence_bias.shape) != (1,):
                raise ValueError(
                    "DSpark confidence_head.proj.bias must have shape [1], "
                    f"got {tuple(confidence_bias.shape)} in {spec_model_path}"
                )
            hidden_size = int(drafter_config.hidden_size)
            markov_rank = int(getattr(drafter_config, "markov_rank", 0))
            confidence_input_dim = int(confidence_weight.shape[1])
            if confidence_input_dim == hidden_size:
                checkpoint_with_markov = False
            elif confidence_input_dim == hidden_size + markov_rank and markov_rank > 0:
                checkpoint_with_markov = True
            else:
                raise ValueError(
                    "DSpark confidence-head input dim is incompatible with the draft "
                    f"hidden/Markov dimensions: checkpoint={confidence_input_dim} "
                    f"hidden_size={hidden_size} markov_rank={markov_rank} "
                    f"model_path={spec_model_path}"
                )
            source_config = getattr(drafter_config, "_source_checkpoint_config", None)
            topology_is_explicit = training_requests_head or (
                isinstance(source_config, dict)
                and "confidence_head_with_markov" in source_config
            )
            if (
                topology_is_explicit
                and confidence_with_markov != checkpoint_with_markov
            ):
                raise ValueError(
                    "DSpark confidence-head topology disagrees with its checkpoint: "
                    f"configured_with_markov={confidence_with_markov} "
                    f"checkpoint_with_markov={checkpoint_with_markov} "
                    f"model_path={spec_model_path}"
                )
            confidence_with_markov = checkpoint_with_markov

        if enable_confidence_head:
            markov_rank = int(getattr(drafter_config, "markov_rank", 0))
            if confidence_with_markov and markov_rank <= 0:
                raise ValueError(
                    "DSpark confidence_head_with_markov requires dspark_markov_rank > 0"
                )
            training_mode = (
                str(training_cfg.get("mode", "online") or "online").strip().lower()
            )
            if (
                training_mode not in {"offline", "collect_only"}
                and training_requests_head
                and not checkpoint_has_head
                and not config_enables_head
            ):
                # A fresh head is created from a checkpoint that does not declare
                # one. The running engine was built without it, so it will skip
                # the published weights until it is restarted from a checkpoint
                # whose config.json declares the head.
                logger.warning(
                    "[dspark-trainer] training a fresh confidence head from a "
                    "checkpoint that does not declare one; a rollout engine "
                    "started from this checkpoint will not register the head and "
                    "will skip its published weights. Restart the engine from a "
                    "checkpoint whose config.json declares "
                    "enable_confidence_head=true to serve the trained head."
                )
            dynamic_spec_config = _nested_get(
                self.config,
                (
                    "rollout",
                    "engine_kwargs",
                    "vllm",
                    "additional_config",
                    "dynamic_spec_config",
                ),
                None,
            )
            dynamic_method = (
                dynamic_spec_config.get("method")
                if hasattr(dynamic_spec_config, "get")
                else getattr(dynamic_spec_config, "method", None)
            )
            dynamic_serving = (
                dynamic_method is not None
                and str(dynamic_method).strip().lower() == "dspark"
            )
            if dynamic_serving and not confidence_with_markov and markov_rank > 0:
                # The vLLM-Ascend confidence-thresholded dynamic verify budget
                # assumes a Markov-fused confidence head. The engine itself
                # follows the checkpoint topology, so this only restricts the
                # dynamic path; static serving and offline export may be
                # markov-less.
                raise ValueError(
                    "DSpark dynamic_spec_config.method=dspark requires "
                    "dspark_confidence_head_with_markov=True because the "
                    "vLLM-Ascend dynamic verify-budget consumer assumes a "
                    "Markov-fused head. Set dspark_confidence_head_with_markov=True, "
                    "or drop rollout.engine_kwargs.vllm.additional_config."
                    "dynamic_spec_config (static serving and offline training may "
                    "be markov-less)."
                )
            drafter_config.enable_confidence_head = True
            drafter_config.confidence_head_with_markov = confidence_with_markov
            drafter_config.confidence_detach_backbone = bool(
                training_cfg.get("dspark_confidence_detach_backbone", False)
            )
            drafter_config.confidence_head_alpha = max(
                float(getattr(drafter_config, "confidence_head_alpha", 0.0)),
                training_head_alpha,
                training_loss_alpha,
            )
            logger.info(
                "[dspark-trainer] confidence head enabled "
                "(with_markov=%s detach_backbone=%s head_alpha=%.4f loss_alpha=%.4f "
                "checkpoint_has_head=%s)",
                confidence_with_markov,
                drafter_config.confidence_detach_backbone,
                training_head_alpha,
                training_loss_alpha,
                checkpoint_has_head,
            )
        return drafter_config

    def _build_fallback_config(self, target_hf_config):
        training_cfg = self.config.rollout.drafter.training
        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        hidden_size_cfg = self._training_value(
            training_cfg, "dspark_hidden_size", "dflash_hidden_size", None
        )
        hidden_size = int(
            hidden_size_cfg
            if hidden_size_cfg is not None
            else target_text_config.hidden_size
        )
        num_context_layers = int(
            self._training_value(
                training_cfg, "dspark_num_target_layers", "dflash_num_target_layers", 5
            )
        )
        target_num_hidden_layers = int(
            getattr(target_text_config, "num_hidden_layers", 36)
        )
        mask_token_id_cfg = self._training_value(
            training_cfg, "dspark_mask_token_id", "dflash_mask_token_id", None
        )
        mask_token_id = int(
            mask_token_id_cfg
            if mask_token_id_cfg is not None
            else target_text_config.vocab_size - 1
        )
        target_layer_ids = self._training_value(
            training_cfg, "dspark_target_layer_ids", "dflash_target_layer_ids", None
        )
        target_head_dim = getattr(target_text_config, "head_dim", None)
        if target_layer_ids is None:
            from verl_speco.models.dflash import build_target_layer_ids

            target_layer_ids = build_target_layer_ids(
                num_context_layers, target_num_hidden_layers
            )
        confidence_head_alpha = max(
            float(training_cfg.get("dspark_confidence_head_alpha", 0.0) or 0.0),
            float(training_cfg.get("dspark_confidence_loss_alpha", 0.0) or 0.0),
        )
        confidence_loss_alpha = float(
            training_cfg.get("dspark_confidence_loss_alpha", 0.0)
        )
        intermediate_size_cfg = self._training_value(
            training_cfg, "dspark_intermediate_size", "dflash_intermediate_size", None
        )
        intermediate_size = int(
            intermediate_size_cfg
            if intermediate_size_cfg is not None
            else getattr(target_text_config, "intermediate_size", hidden_size * 4)
        )
        num_hidden_layers = int(
            self._training_value(
                training_cfg,
                "dspark_num_hidden_layers",
                "dflash_num_hidden_layers",
                1,
            )
        )
        sliding_window = self._training_value(
            training_cfg, "dspark_sliding_window", "dflash_sliding_window", None
        )
        return DSparkConfig(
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
            block_size=int(training_cfg.get("dspark_block_size", 7)),
            num_anchors=int(training_cfg.get("dspark_num_anchors", 512)),
            markov_rank=int(training_cfg.get("dspark_markov_rank", 256)),
            markov_head_type=str(
                training_cfg.get("dspark_markov_head_type", "vanilla")
            ),
            confidence_head_alpha=confidence_head_alpha,
            enable_confidence_head=bool(
                confidence_head_alpha > 0.0 or confidence_loss_alpha > 0.0
            ),
            confidence_head_with_markov=bool(
                training_cfg.get("dspark_confidence_head_with_markov", True)
            ),
            ce_loss_alpha=float(training_cfg.get("dspark_ce_loss_alpha", 0.1)),
            l1_loss_alpha=float(training_cfg.get("dspark_l1_loss_alpha", 0.9)),
            **_sliding_window_config(sliding_window, num_hidden_layers),
        )

    def build_model(self):
        target_model_path = self.config.model.path
        spec_model_path = self.config.rollout.drafter.model_path
        config_path = os.path.join(spec_model_path, "config.json")
        target_hf_config = self._get_target_hf_config()
        normalized_state = None

        if config_path and os.path.exists(config_path):
            drafter_config = DSparkConfig.from_dspark_pretrained(spec_model_path)
            if spec_model_path and os.path.exists(spec_model_path):
                log_drafter_checkpoint_step(
                    logger, spec_model_path, action="Loading DSpark drafter weights"
                )
                normalized_state = self._normalize_draft_state_dict(
                    self._load_draft_state_dict(spec_model_path)
                )
        else:
            drafter_config = self._build_fallback_config(target_hf_config)

        if not isinstance(drafter_config, DSparkConfig):
            raise TypeError(
                f"DSpark config is not a DSparkConfig: {type(drafter_config)}"
            )
        drafter_config = self._normalize_dflash_config(
            drafter_config, target_hf_config, normalized_state, spec_model_path
        )

        if (
            spec_model_path
            and os.path.exists(spec_model_path)
            and os.path.exists(config_path)
        ):
            draft_model = DSparkDraftModel(deepcopy(drafter_config))
            self._load_draft_checkpoint(
                draft_model, spec_model_path, normalized_state=normalized_state
            )
        else:
            draft_model = DSparkDraftModel(deepcopy(drafter_config))
        draft_model.load_embedding(target_model_path)
        draft_model.freeze_embedding()

        self.target_lm_head = self._build_target_lm_head(
            target_model_path, target_hf_config
        )
        training_cfg = self.config.rollout.drafter.training
        l1_loss_alpha = float(
            training_cfg.get(
                "dspark_l1_loss_alpha",
                getattr(drafter_config, "l1_loss_alpha", 0.9),
            )
        )
        lk_loss_alpha = float(training_cfg.get("dspark_lk_loss_alpha", 0.0))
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
        return DSparkTrainingModel(
            draft_model=draft_model,
            fused_joint_ce_tv=bool(training_cfg.get("dspark_fused_joint_ce_tv", False)),
            fast_logits_metrics=bool(
                training_cfg.get("dspark_fast_logits_metrics", False)
            ),
            inplace_logits_grad=bool(
                training_cfg.get("dspark_inplace_logits_grad", False)
            ),
            fused_chunked_loss=training_cfg.get("dspark_fused_chunked_loss", False),
            fused_chunk_size=int(
                training_cfg.get("dspark_fused_chunk_size", 1024) or 0
            ),
            fused_chunked_overlap_streams=bool(
                training_cfg.get("dspark_fused_chunked_overlap_streams", True)
            ),
            verifier_norm=verifier_norm,
            target_hidden_clip_value=float(clip)
            if clip is not None and float(clip) > 0
            else None,
            block_size=resolve_dspark_block_size(
                training_cfg, drafter_config.block_size
            ),
            num_anchors=int(
                training_cfg.get(
                    "dspark_num_anchors", getattr(drafter_config, "num_anchors", 512)
                )
            ),
            loss_decay_gamma=float(
                training_cfg.get(
                    "dspark_loss_decay_gamma",
                    getattr(drafter_config, "loss_decay_gamma", 7.0),
                )
            ),
            loss_mode=str(training_cfg.get("dspark_loss_mode", "full_vocab")),
            sampled_ce_negatives=int(
                training_cfg.get("dspark_sampled_ce_negatives", 0)
            ),
            per_position_loss_weight=str(
                training_cfg.get("dspark_per_position_loss_weight", "fixed_exp_decay")
            ),
            vat_config=training_cfg.get("vat", {}),
            drafter_opd_config=training_cfg.get("drafter_opd", {}),
            dpace_alpha=float(training_cfg.get("dspark_dpace_alpha", 0.5)),
            ce_loss_alpha=float(
                training_cfg.get(
                    "dspark_ce_loss_alpha",
                    getattr(drafter_config, "ce_loss_alpha", 0.1),
                )
            ),
            l1_loss_alpha=l1_loss_alpha,
            lk_loss_alpha=lk_loss_alpha,
            lk_temperature=float(training_cfg.get("lk_temperature", 1.0)),
            lk_loss_type=str(training_cfg.get("dspark_lk_loss_type", "alpha")),
            lk_hybrid_eta=float(training_cfg.get("dspark_lk_hybrid_eta", 3.0)),
            confidence_head_alpha=float(
                training_cfg.get("dspark_confidence_loss_alpha", 0.0)
            ),
            l1_chunk_size=int(training_cfg.get("dspark_l1_chunk_size", 0)),
            response_window_sampling=bool(
                training_cfg.get("dspark_response_window_sampling", False)
            ),
            rolling_rollout_windows=bool(
                training_cfg.get("collect_hidden_states_from_rollout", False)
            ),
            distribution_loss_impl=str(
                training_cfg.get("dspark_distribution_loss_impl", "auto")
            ),
            ce_target_source=str(training_cfg.get("ce_target_source", "labels")),
            confidence_target_mode=str(
                training_cfg.get("dspark_confidence_target_mode", "greedy")
            ),
            debug_log=bool(training_cfg.get("dspark_debug_log", False)),
            debug_log_first_n=int(training_cfg.get("dspark_debug_log_first_n", 2)),
            debug_log_interval=int(training_cfg.get("dspark_debug_log_interval", 100)),
        ), drafter_config

    def _preprocess_label(self) -> str:
        """Backend name used in preprocessing error messages."""
        return "DSpark"

    def _preprocess_window_key(self) -> str:
        """Training-config key holding the optional preprocessing crop."""
        return "dspark_max_window"

    def _preprocess_default_num_target_layers(self) -> int:
        """Fallback context-layer count when the model config does not set one."""
        return 5

    def _preprocess_requires_target_hidden(self, training_cfg) -> bool:
        """Whether the configured losses need the final target hidden state.

        When True, items carrying the aux-only layout are rejected up front: the
        l1/confidence/target-argmax losses cannot be computed without
        ``target_last_hidden_states``. Mirrors the DSpark build defaults
        (``dspark_l1_loss_alpha`` defaults to 0.9, matching the hidden-states
        layout resolver).
        """
        return (
            float(training_cfg.get("dspark_l1_loss_alpha", 0.9) or 0.0) > 0
            or float(training_cfg.get("dspark_confidence_loss_alpha", 0.0) or 0.0) > 0
            or str(training_cfg.get("ce_target_source", "labels") or "labels").lower()
            == "target_argmax"
        )

    def preprocess_individual_items(self, items, device, model_config):
        label = self._preprocess_label()
        window_key = self._preprocess_window_key()
        res = {
            "ids": [],
            "h_states": [],
            "masks": [],
            "target_last_h_states": [],
            "next_token_ids": [],
            "next_token_masks": [],
        }
        raw_max_window = self.config.rollout.drafter.training.get(window_key)
        max_window = (
            None
            if raw_max_window is None or str(raw_max_window).strip() == ""
            else int(raw_max_window)
        )
        if max_window is not None and max_window < 0:
            raise ValueError(f"{window_key} must be non-negative")
        if max_window == 0:
            max_window = None
        pad_id = int(getattr(model_config, "pad_token_id", 0) or 0)
        h_dim = int(
            getattr(model_config, "target_hidden_size", model_config.hidden_size)
        )
        num_context_layers = int(
            getattr(
                model_config,
                "num_context_layers",
                getattr(
                    model_config,
                    "num_target_layers",
                    self._preprocess_default_num_target_layers(),
                ),
            )
        )
        expected_hidden_dim = h_dim * num_context_layers
        requires_target_hidden = self._preprocess_requires_target_hidden(
            self.config.rollout.drafter.training
        )

        opd_cfg = self.config.rollout.drafter.training.get("drafter_opd", {})
        if opd_cfg.get("enable", False):
            res["opd_trace"] = []
        for item in items:
            layout = item.get("hidden_states_layout")
            if layout not in (None, "dflash_aux", "dflash_aux_plus_last"):
                raise ValueError(
                    f"{label} expected hidden_states_layout='dflash_aux' or 'dflash_aux_plus_last', got {layout!r}. "
                    f"This usually means EAGLE3 aux+last hidden states were routed into {label} training."
                )
            if requires_target_hidden and layout == "dflash_aux":
                raise ValueError(
                    f"{label} target-hidden losses are enabled (l1/tv/"
                    "confidence/target-argmax) but the feature item layout is "
                    "'dflash_aux'; expected 'dflash_aux_plus_last' with the final "
                    "target hidden states."
                )
            ids = item["input_ids"].to(device, non_blocking=True)
            raw_h = item["hidden_states"]
            full_h = (
                torch.cat(raw_h, dim=-1) if isinstance(raw_h, (list, tuple)) else raw_h
            )
            full_h = full_h.to(device, dtype=torch.bfloat16)
            if full_h.size(-1) < expected_hidden_dim:
                raise ValueError(
                    f"{label} expected at least {expected_hidden_dim} hidden dims "
                    f"({num_context_layers} context layers of size {h_dim}), got {full_h.size(-1)}"
                )
            target_last_h = None
            if layout == "dflash_aux_plus_last":
                expected_with_last = expected_hidden_dim + h_dim
                if full_h.size(-1) != expected_with_last:
                    raise ValueError(
                        f"{label} hidden_states_layout='dflash_aux_plus_last' expected exactly "
                        f"{expected_with_last} hidden dims ({num_context_layers} context layers plus final hidden), "
                        f"got {full_h.size(-1)}"
                    )
                target_last_h = full_h[..., expected_hidden_dim:expected_with_last]
                full_h = full_h[..., :expected_hidden_dim]
            elif layout == "dflash_aux" and full_h.size(-1) != expected_hidden_dim:
                raise ValueError(
                    f"{label} hidden_states_layout='dflash_aux' expected exactly {expected_hidden_dim} hidden dims "
                    f"({num_context_layers} context layers of size {h_dim}), got {full_h.size(-1)}"
                )

            if item.get("loss_mask") is not None:
                item_loss_mask = item["loss_mask"].to(
                    device, dtype=torch.float32, non_blocking=True
                )
            elif "prompts" in item and "responses" in item:
                item_loss_mask = torch.zeros_like(ids, dtype=torch.float32)
                prompt_len = item["prompts"].size(0)
                responses = item["responses"]
                item_loss_mask[prompt_len : prompt_len + responses.size(0)] = (
                    responses != pad_id
                ).float()[: max(0, ids.size(0) - prompt_len)]
            else:
                item_loss_mask = torch.zeros_like(ids, dtype=torch.float32)
                item_loss_mask[:] = 1.0

            next_token_ids = item.get("next_token_ids")
            next_token_mask = item.get("next_token_loss_mask")
            if next_token_ids is not None or next_token_mask is not None:
                if next_token_ids is None or next_token_mask is None:
                    raise ValueError(
                        "DSpark requires both next_token_ids and next_token_loss_mask"
                    )
                next_token_ids = next_token_ids.to(device, non_blocking=True)
                next_token_mask = next_token_mask.to(
                    device, dtype=torch.float32, non_blocking=True
                )
                if next_token_ids.size(0) != ids.size(0) or next_token_mask.size(
                    0
                ) != ids.size(0):
                    raise ValueError(
                        "DSpark next-token labels must match input rows: "
                        f"input_rows={ids.size(0)}, next_ids={next_token_ids.size(0)}, "
                        f"next_mask={next_token_mask.size(0)}"
                    )

            _check_block_drafter_rows(
                int(ids.size(0)),
                int(full_h.size(0)),
                int(item_loss_mask.size(0)),
                label,
            )
            if max_window is None:
                start, end = 0, ids.size(0)
            else:
                nonzero = torch.nonzero(item_loss_mask)
                if nonzero.numel() > 0:
                    r_start = nonzero[0, 0]
                    start = torch.clamp(
                        r_start - (max_window // 2),
                        min=0,
                        max=max(0, ids.size(0) - max_window),
                    ).item()
                    end = min(start + max_window, ids.size(0))
                else:
                    start, end = max(0, ids.size(0) - max_window), ids.size(0)

            if opd_cfg.get("enable", False):
                from verl_speco.backends.drafter_opd import preprocess_trace

                res["opd_trace"].append(
                    preprocess_trace(
                        item,
                        start=start,
                        end=end,
                        layout="dspark",
                        capacity=int(
                            self.config.rollout.drafter.training.get(
                                "dspark_block_size", model_config.block_size
                            )
                        ),
                        device=device,
                        aligned_next_tokens=next_token_ids is not None,
                    )
                )
            # ``ids`` / ``item_loss_mask`` carry the (optional) trailing label
            # token; the hidden context is one row shorter when it is present.
            hidden_end = max(start, min(end, int(full_h.size(0))))
            res["ids"].append(ids[start:end])
            res["h_states"].append(full_h[start:hidden_end, :expected_hidden_dim])
            res["masks"].append(item_loss_mask[start:end])
            res["next_token_ids"].append(
                next_token_ids[start:end] if next_token_ids is not None else None
            )
            res["next_token_masks"].append(
                next_token_mask[start:end] if next_token_mask is not None else None
            )
            if target_last_h is not None:
                res["target_last_h_states"].append(target_last_h[start:hidden_end])
            else:
                res["target_last_h_states"].append(None)
        return res

    def compute_loss(self, model, batch, _current_pad_size):
        if batch.get("specopd", False):
            from verl_speco.backends.specopd_forward import compute_specopd_backend_loss

            return compute_specopd_backend_loss(self, model, batch)
        if getattr(self, "use_ulysses_sp", False):
            raise NotImplementedError(
                "DSpark drafter training does not support Ulysses sequence parallel yet"
            )
        if self.target_lm_head is None:
            raise ValueError("DSpark target_lm_head is not initialized")

        draft_model = model.module if hasattr(model, "module") else model
        hidden_states = batch["hidden_states"]
        num_context_layers = draft_model.draft_model.num_context_layers
        per_layer_dim = hidden_states.shape[-1] // num_context_layers
        hidden_states_list = list(hidden_states.split(per_layer_dim, dim=-1))

        target_norm_kwargs = {}
        if batch.get("last_hidden_state_norm") not in {
            None,
            "target_final_norm",
            "raw_target_residual",
        }:
            raise ValueError("Unknown DSpark final hidden state")
        if batch.get("last_hidden_state_norm") == "raw_target_residual":
            training = self.config.rollout.drafter.training
            if (
                batch.get("hidden_source") != "standalone_vllm_reference"
                or training.get("mode") != "offline"
                or training.get("feature_store", {}).get("type")
                not in {"tq", "ray_reference"}
                or training.get("use_logits", False)
                or training.get("transfer_queue", {})
                .get("expected_feature", {})
                .get("payload_kind")
                != "vllm_reference"
            ):
                raise ValueError(
                    "Raw DSpark targets are restricted to standalone vLLM file input"
                )
            target_norm_kwargs = {
                "target_hidden_is_raw": True,
                "hidden_source": batch["hidden_source"],
            }
        if (
            batch.get("hidden_source") == "standalone_vllm_reference"
            and "validated_label_vocab_size" in batch
        ):
            target_norm_kwargs["validated_label_vocab_size"] = batch[
                "validated_label_vocab_size"
            ]
        anchor_kwargs = {}
        if (
            "preselected_anchor_positions" in batch
            or "preselected_anchor_keep_mask" in batch
        ):
            if any(
                not isinstance(batch.get(key), torch.Tensor)
                for key in (
                    "preselected_anchor_positions",
                    "preselected_anchor_keep_mask",
                )
            ):
                raise ValueError(
                    "Preselected anchor positions and keep mask must both be tensors"
                )
            anchor_kwargs = {
                key: batch.get(key)
                for key in (
                    "preselected_anchor_positions",
                    "preselected_anchor_keep_mask",
                )
            }
        if "preselected_lk_weight" in batch:
            anchor_kwargs["preselected_lk_weight"] = batch["preselected_lk_weight"]
        if "preselected_confidence_scale" in batch:
            anchor_kwargs["preselected_confidence_scale"] = batch[
                "preselected_confidence_scale"
            ]
        for key in (
            "preselected_l1_scale",
            "preselected_lk_scale",
            "preselected_ce_scale",
            "preselected_restricted_vocab",
            "dpace_anchor_count",
        ):
            if key in batch:
                anchor_kwargs[key] = batch[key]
        if batch.get("capture_sample_coverage"):
            target_norm_kwargs["capture_sample_coverage"] = True
        loss, accuracy, loss_pp, acc_pp, count_pp, diagnostics = model(
            input_ids=batch["input_ids"],
            hidden_states_list=hidden_states_list,
            loss_mask=batch["loss_mask"],
            lm_head_weight=self.target_lm_head.fc.weight,
            target_last_hidden_states=batch.get("target_last_hidden_states"),
            document_ids=batch.get("document_ids"),
            opd_trace=batch.get("opd_trace"),
            next_token_ids=batch.get("next_token_ids"),
            next_token_loss_mask=batch.get("next_token_loss_mask"),
            label_ids=batch.get("label_ids"),
            label_mask=batch.get("label_mask"),
            **anchor_kwargs,
            **target_norm_kwargs,
        )
        local_num_tokens = diagnostics.get("ce_weighted_token_count")
        if not torch.is_tensor(local_num_tokens):
            local_num_tokens = count_pp.sum()
        local_num_tokens = local_num_tokens.to(loss.device, dtype=loss.dtype)
        return {
            "total_local_vloss": torch.tensor(0.0, device=batch["input_ids"].device),
            "total_local_ploss": loss
            if "preselected_ce_scale" in batch
            else loss * local_num_tokens,
            "local_num_tokens": local_num_tokens,
            "active_sample_indices": diagnostics.get("active_sample_indices"),
            "v_weight": 0.0,
            "p_weight": 1.0,
            "accuracy": accuracy.detach(),
            "loss_per_position": loss_pp.detach(),
            "acc_per_position": acc_pp.detach(),
            "count_per_position": count_pp.detach(),
            "diagnostics": {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in diagnostics.items()
            },
        }
