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
import logging
import glob
import json
import math
import os
from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from transformers import AutoConfig

from verl.utils.device import get_device_id, get_device_name
from verl_speco.backends.dpace_loss import dpace_position_weights
from verl_speco.backends.lk_loss import (
    adaptive_hybrid_loss_components,
    negative_log_acceptance_loss,
    negative_log_overlap_loss,
)
from verl_speco.backends.lr_scheduler import build_drafter_lr_scheduler
from verl_speco.backends.opd_distribution import token_total_variation
from verl_speco.backends.optimizers import build_drafter_optimizer
from verl_speco.backends.target_hidden import (
    gather_aligned_target_hidden,
    normalize_raw_target_hidden,
)
from verl_speco.models.dflash import (
    DFlashConfig,
    DFlashDraftModel,
    build_target_layer_ids,
    resolve_rope_theta,
)
from verl_speco.models.dflash.flex_attention import compile_friendly_create_block_mask
from verl_speco.models.target.target_head import TargetHead
from verl_speco.trainer.checkpoint import log_drafter_checkpoint_step


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

device_name = get_device_name()


class _SyncedTargetHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.fc = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, hidden_states):
        return self.fc(hidden_states)


def _block_acceptance_counts(
    block_correct: torch.Tensor, block_scored: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accepted draft tokens summed over blocks, and the number of scored blocks.

    A greedy verifier takes a drafted block prefix and rejects everything from
    the first mismatch onward, so position ``k`` only counts when ``0..k`` are
    all correct. That is a prefix property, and it cannot be recovered from the
    per-position marginal accuracies, which count each position independently.

    Both arguments cover the **drafted** positions only, shaped
    ``[bsz, n_blocks, n_drafted]``. Callers own that slicing because the block
    layouts differ: DFlash keeps an unscored anchor at column 0 and must drop
    it, while Domino and DSpark build shifted labels where every column is a
    real prediction. Slicing inside here would silently discard their first
    drafted token and, worse, stop a wrong first token from truncating the
    block, which is the exact failure the metric exists to catch.

    ``block_scored`` must be the same mask the correctness was computed under,
    so that an unscored position reads as "no more prefix" rather than as a
    mismatch. Unscored positions terminate the prefix, because nothing beyond
    the supervised region can be counted as accepted.

    Returned as a sum and a count rather than a mean so the two reduce correctly
    across microbatches and across ranks. ``cumsum`` rather than ``cumprod``
    because it is the more broadly supported primitive across backends.
    """
    broken = (~(block_correct & block_scored)).cumsum(dim=-1)
    accepted = (broken == 0).sum(dim=-1)
    return accepted.sum().float(), block_scored.any(dim=-1).sum().float()


def _create_dflash_mask_mod(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
):
    """Create DFlash block attention mask.

    A query block can attend to context tokens before its anchor and draft
    tokens inside the same block. Different sampled blocks are isolated. When
    ``sliding_window`` is set, context attention is capped to that many tokens
    before the anchor. ``document_ids`` additionally isolates packed documents.
    """

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        anchor_pos = anchor_positions[b, q_block_id]
        is_context = kv_idx < ctx_len
        mask_context = is_context & (kv_idx < anchor_pos)
        if sliding_window is not None:
            mask_context = mask_context & (kv_idx >= anchor_pos - sliding_window)
        if document_ids is not None:
            # document_ids covers the context only; draft keys never read it, so
            # clamp the lookup to keep the draft half of KV in range.
            kv_ctx_idx = (
                min(kv_idx, ctx_len - 1)
                if isinstance(kv_idx, int)
                else kv_idx.clamp(max=ctx_len - 1)
            )
            doc = document_ids[b, kv_ctx_idx]
            mask_context = (
                mask_context & (doc >= 0) & (doc == document_ids[b, anchor_pos])
            )
        is_draft = kv_idx >= ctx_len
        kv_block_id = (kv_idx - ctx_len) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)
        keep = block_keep_mask[b, q_block_id]
        # Match the dense path: an unused query sees only its own draft key.
        # Some attention kernels produce NaN for completely masked rows.
        return ((mask_context | mask_draft) & keep) | (
            ~keep & (kv_idx == ctx_len + q_idx)
        )

    dflash_mask_mod.__name__ = (
        f"dflash_mask_A{anchor_positions.shape[1]}_B{block_size}_C{ctx_len}"
    )
    return dflash_mask_mod


def _create_dflash_dense_attention_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense equivalent of :func:`_create_dflash_mask_mod` for SDPA devices.

    PyTorch FlexAttention is only used on CUDA, so other devices need an
    explicit boolean mask with ``True`` entries for each visible key. See
    :func:`_create_dflash_mask_mod` for the ``sliding_window``/``document_ids``
    semantics.
    """

    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    draft_len = num_blocks * block_size

    query_indices = torch.arange(draft_len, device=device)
    query_block_ids = query_indices // block_size
    query_anchors = anchor_positions.index_select(1, query_block_ids)
    query_valid = block_keep_mask.index_select(1, query_block_ids)

    context_indices = torch.arange(ctx_len, device=device)
    context_allowed = context_indices.view(1, 1, ctx_len) < query_anchors.unsqueeze(-1)
    if sliding_window is not None:
        context_allowed = context_allowed & (
            context_indices.view(1, 1, ctx_len)
            >= (query_anchors - sliding_window).unsqueeze(-1)
        )
    if document_ids is not None:
        query_docs = torch.gather(document_ids, 1, query_anchors)
        context_allowed = (
            context_allowed
            & (document_ids.unsqueeze(1) == query_docs.unsqueeze(-1))
            & (document_ids.unsqueeze(1) >= 0)
        )

    draft_block_ids = torch.arange(draft_len, device=device) // block_size
    draft_allowed = (
        query_block_ids.view(1, draft_len, 1) == draft_block_ids.view(1, 1, draft_len)
    ).expand(bsz, -1, -1)
    allowed = torch.cat([context_allowed, draft_allowed], dim=-1)

    # Some SDPA kernels do not define fully masked rows safely. Dummy anchor
    # rows are excluded from every loss, so let each one attend only to itself.
    total_len = ctx_len + draft_len
    key_indices = torch.arange(total_len, device=device)
    safe_self = key_indices.view(1, 1, total_len) == (ctx_len + query_indices).view(
        1, draft_len, 1
    )
    allowed = torch.where(query_valid.unsqueeze(-1), allowed, safe_self)
    return allowed.unsqueeze(1)


def _resolve_sliding_windows(config) -> list[int | None]:
    """Return the per-layer sliding window (``None`` disables it for that layer)."""

    num_layers = int(getattr(config, "num_hidden_layers", 1))
    window = getattr(config, "sliding_window", None)
    if not bool(getattr(config, "use_sliding_window", False)) or window is None:
        return [None] * num_layers
    window = int(window)
    layer_types = getattr(config, "layer_types", None)
    if not layer_types or len(layer_types) != num_layers:
        return [window] * num_layers
    return [
        window if str(layer_type) == "sliding_attention" else None
        for layer_type in layer_types
    ]


def _sliding_window_config(window, num_layers: int) -> dict:
    """Draft-config kwargs for an all-sliding fallback backbone."""

    if window is None:
        return {}
    return {
        "sliding_window": int(window),
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * int(num_layers),
    }


def build_dflash_attention_masks(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    device: torch.device,
    windows: list[int | None],
    document_ids: torch.Tensor | None = None,
):
    """Build the attention masks shared by the DFlash-family training models.

    Returns ``(block_mask, dense_attention_mask)``. When all layers share one
    window the two entries are single mask objects; mixed layer types yield
    per-layer lists so :meth:`DFlashDraftModel.forward` can index them.
    """
    bsz, num_blocks = anchor_positions.shape
    draft_len = num_blocks * block_size

    def build(window: int | None):
        if device.type == "cuda":
            block_mask = compile_friendly_create_block_mask(
                mask_mod=_create_dflash_mask_mod(
                    anchor_positions,
                    block_keep_mask,
                    ctx_len,
                    block_size,
                    sliding_window=window,
                    document_ids=document_ids,
                ),
                B=bsz,
                H=None,
                Q_LEN=draft_len,
                KV_LEN=ctx_len + draft_len,
                device=device,
            )
            return block_mask, None
        dense_mask = _create_dflash_dense_attention_mask(
            anchor_positions,
            block_keep_mask,
            ctx_len,
            block_size,
            sliding_window=window,
            document_ids=document_ids,
        )
        return None, dense_mask

    unique_windows: list[int | None] = []
    for window in windows:
        if window not in unique_windows:
            unique_windows.append(window)
    cache = {window: build(window) for window in unique_windows}
    if len(unique_windows) == 1:
        return cache[unique_windows[0]]
    block_masks = [cache[window][0] for window in windows]
    dense_masks = [cache[window][1] for window in windows]
    return block_masks, dense_masks


def _document_boundary_validity(
    valid: torch.Tensor,
    *,
    indices: torch.Tensor,
    document_ids: torch.Tensor,
    block_size: int,
    seq_len: int,
    label_shift: int = 0,
) -> torch.Tensor:
    """Drop candidate anchors whose labels would cross a document boundary.

    ``indices`` holds candidate anchor positions as ``[B, N]`` and
    ``document_ids`` the per-token document id (``-1`` marks packing padding). A
    candidate stays valid only when its whole label span shares one non-negative
    document id, so an anchored draft never crosses a packing boundary.

    ``label_shift`` selects the label layout: DFlash keeps same-position blocks
    whose last label sits at ``anchor + block_size - 1`` (``label_shift=0``),
    while DSpark/DOMINO use next-token shifted labels ending at ``anchor +
    block_size`` (``label_shift=1``).
    """

    docs = document_ids[:, : indices.shape[1]]
    window_tail = (indices + block_size - 1 + label_shift).clamp(max=seq_len - 1)
    tail_docs = torch.gather(document_ids, 1, window_tail)
    return valid & (docs >= 0) & (docs == tail_docs)


class DFlashTrainingModel(nn.Module):
    _auxiliary_on_empty = False

    """Training wrapper around DFlashDraftModel.

    This class is deliberately kept in the backend module rather than the model
    package because it contains training-only behavior: anchor sampling, block
    mask construction, label gathering, loss weighting, and metrics.
    """

    _no_split_modules = ["DFlashDecoderLayer"]

    def __init__(
        self,
        draft_model: DFlashDraftModel,
        block_size: int = 16,
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        front_position_weight: float = 1.0,
        front_position_count: int = 0,
        loss_mode: str = "full_vocab",
        sampled_ce_negatives: int = 0,
        ce_loss_alpha: float = 1.0,
        lk_loss_alpha: float = 0.0,
        tv_loss_alpha: float = 0.0,
        tv_loss_type: str = "e2e_tv",
        tv_temperature: float = 1.0,
        tv_chunk_size: int = 1024,
        distribution_loss_impl: str = "auto",
        per_position_loss_weight: str = "fixed_exp_decay",
        dpace_alpha: float = 0.5,
        lk_temperature: float = 1.0,
        lk_loss_type: str = "alpha",
        lk_hybrid_eta: float = 3.0,
        lk_chunk_size: int = 1024,
        verifier_norm: torch.nn.Module | None = None,
        target_hidden_clip_value: float | None = None,
        vat_config: dict | None = None,
        vat_layout: str = "dflash",
        drafter_opd_config: dict | None = None,
    ):
        super().__init__()
        self.verifier_norm = (
            verifier_norm.eval().requires_grad_(False)
            if verifier_norm is not None
            else None
        )
        self.target_hidden_clip_value = target_hidden_clip_value
        self.draft_model = draft_model
        self.config = draft_model.config
        self.block_size = block_size
        self.num_anchors = num_anchors
        self.loss_decay_gamma = loss_decay_gamma
        self.front_position_weight = float(front_position_weight)
        self.front_position_count = max(int(front_position_count), 0)
        self.loss_mode = str(loss_mode or "full_vocab")
        self.sampled_ce_negatives = max(int(sampled_ce_negatives), 0)
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.lk_loss_alpha = float(lk_loss_alpha)
        self.tv_loss_alpha = float(tv_loss_alpha)
        if not math.isfinite(self.tv_loss_alpha) or self.tv_loss_alpha < 0:
            raise ValueError(
                f"tv_loss_alpha must be finite and non-negative, got {tv_loss_alpha!r}"
            )
        self.tv_loss_type = str(tv_loss_type or "e2e_tv").strip().lower()
        if self.tv_loss_type not in {"tv", "e2e_tv"}:
            raise ValueError(
                f"tv_loss_type must be 'tv' or 'e2e_tv', got {tv_loss_type!r}"
            )
        self.tv_temperature = float(tv_temperature)
        if not math.isfinite(self.tv_temperature) or self.tv_temperature <= 0:
            raise ValueError(
                f"tv_temperature must be finite and positive, got {tv_temperature!r}"
            )
        self.tv_chunk_size = max(int(tv_chunk_size or 0), 0)
        self.distribution_loss_impl = (
            str(distribution_loss_impl or "auto").strip().lower()
        )
        if self.distribution_loss_impl not in {"auto", "fused", "eager"}:
            raise ValueError(
                "distribution_loss_impl must be 'auto', 'fused', or 'eager', "
                f"got {distribution_loss_impl!r}"
            )
        self.per_position_loss_weight = (
            str(per_position_loss_weight or "fixed_exp_decay").strip().lower()
        )
        if self.per_position_loss_weight not in {"fixed_exp_decay", "dpace", "vat"}:
            raise ValueError(
                "per_position_loss_weight must be 'fixed_exp_decay', 'dpace' or 'vat', "
                f"got {per_position_loss_weight!r}"
            )
        self.dpace_alpha = float(dpace_alpha)
        if not 0.0 <= self.dpace_alpha <= 1.0:
            raise ValueError(f"dpace_alpha must be in [0, 1], got {dpace_alpha!r}")
        self.lk_temperature = float(lk_temperature)
        if not math.isfinite(self.lk_temperature) or self.lk_temperature <= 0:
            raise ValueError(
                f"lk_temperature must be finite and positive, got {lk_temperature!r}"
            )
        self.lk_loss_type = str(lk_loss_type or "alpha").strip().lower()
        if self.lk_loss_type not in {"alpha", "adaptive_hybrid", "neg_log_overlap"}:
            raise ValueError(
                "lk_loss_type must be 'alpha', 'adaptive_hybrid' or "
                f"'neg_log_overlap', got {lk_loss_type!r}"
            )
        self.lk_chunk_size = max(int(lk_chunk_size or 0), 0)
        self.lk_hybrid_eta = float(lk_hybrid_eta)
        if not math.isfinite(self.lk_hybrid_eta) or self.lk_hybrid_eta < 0:
            raise ValueError(
                f"lk_hybrid_eta must be finite and non-negative, got {lk_hybrid_eta!r}"
            )
        self._tensor_template_cache: dict[tuple, torch.Tensor] = {}
        self.opd_objective = None
        if drafter_opd_config and drafter_opd_config.get("enable", False):
            from verl_speco.backends.drafter_opd import DraftOPDObjective

            self.opd_objective = DraftOPDObjective(
                drafter_opd_config,
                layout=vat_layout,
                loss_mode=self.loss_mode,
                per_position_loss_weight=self.per_position_loss_weight,
                temperature=lk_temperature,
            )
            if self.opd_objective.loss_type == "e2e_tv" and self.tv_loss_alpha > 0:
                raise ValueError(
                    "Standalone tv_loss_alpha > 0 cannot be combined with "
                    "drafter_opd e2e_tv (mutually exclusive objectives)"
                )
        self.vat_objective = None
        if self.per_position_loss_weight == "vat":
            from verl_speco.backends.verification_aware import VATObjective

            self.vat_objective = VATObjective(
                self.config.hidden_size,
                layout=vat_layout,
                gamma=loss_decay_gamma,
                config=vat_config or {},
                loss_mode=self.loss_mode,
            )

    def _auxiliary_loss(
        self,
        *,
        input_ids: torch.Tensor,
        safe_label_indices: torch.Tensor,
        active_mask: torch.Tensor,
        active_hidden: torch.Tensor,
        active_logits: torch.Tensor | None,
        active_targets: torch.Tensor,
        active_weights: torch.Tensor,
        loss_scale: torch.Tensor | None = None,
        active_target_hidden: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
        """Extra loss term contributed by a DFlash variant's own head.

        Called once per step with the intermediates of the main CE path, at the
        point where they all exist. Plain DFlash has no auxiliary head and
        returns ``None``, leaving the loss untouched.

        Args:
            input_ids: ``[bsz, seq_len]`` full sequence, for variants that need
                neighbouring tokens (for example a predecessor token).
            safe_label_indices: ``[bsz, n_blocks, block_size]`` clamped absolute
                positions each block slot predicts.
            active_mask: ``[bsz * n_blocks * block_size]`` bool mask of the rows
                that carry loss weight.
            active_hidden: ``[num_active, hidden]`` backbone states of those rows.
            active_logits: ``[num_active, vocab]`` drafter logits of those rows.
            active_targets: ``[num_active]`` ground-truth token ids.
            active_weights: ``[num_active]`` per-row loss weights.

        Returns:
            tuple: ``(loss_or_None, metrics)`` to add to the total loss and the
            diagnostics dict.
        """
        return None, {}

    def _cached_arange(
        self,
        name: str,
        length: int,
        device: torch.device,
        *,
        view_shape: tuple[int, ...] | None = None,
    ):
        key = (name, int(length), device.type, device.index, view_shape)
        cached = self._tensor_template_cache.get(key)
        if cached is None or cached.device != device:
            cached = torch.arange(int(length), device=device)
            if view_shape is not None:
                cached = cached.view(*view_shape)
            self._tensor_template_cache[key] = cached
        return cached

    def _cached_decay_weights(self, device: torch.device):
        gamma = float(self.loss_decay_gamma or 0.0)
        key = ("decay_weights", self.block_size, gamma, device.type, device.index)
        cached = self._tensor_template_cache.get(key)
        if cached is None or cached.device != device:
            k = self._cached_arange(
                "decay_positions", self.block_size, device, view_shape=(1, 1, -1)
            )
            cached = torch.exp(-(k - 1).clamp(min=0).float() / gamma)
            self._tensor_template_cache[key] = cached
        return cached

    def _lk_chunk_terms(
        self,
        draft_hidden: torch.Tensor,
        target_hidden: torch.Tensor,
        weights: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Chunked LK terms: (acc_sum, kl_sum, tv_sum, weighted_a, weighted_b).

        For ``alpha`` and ``neg_log_overlap`` only ``weighted_a`` (weighted
        ``-log`` acceptance / overlap) is set. For ``adaptive_hybrid``,
        ``weighted_a``/``weighted_b`` are the weighted forward KL / TV sums that
        the caller blends with the global mean acceptance.
        """
        temperature = self.lk_temperature
        weights = weights.float()
        zero = weights.new_zeros(())
        draft_logits = F.linear(draft_hidden, lm_head_weight).float() / temperature
        with torch.no_grad():
            target_logits = (
                F.linear(target_hidden, lm_head_weight).float() / temperature
            )
        if self.lk_loss_type == "neg_log_overlap":
            with torch.no_grad():
                target_log_probs = F.log_softmax(target_logits, dim=-1)
            lk_loss = negative_log_overlap_loss(
                F.log_softmax(draft_logits, dim=-1),
                target_log_probs,
            )
            return zero, zero, zero, (lk_loss * weights).sum(), zero

        draft_probs = torch.softmax(draft_logits, dim=-1)
        with torch.no_grad():
            target_probs = torch.softmax(target_logits, dim=-1)
        if self.lk_loss_type == "adaptive_hybrid":
            acceptance, forward_kl, tv = adaptive_hybrid_loss_components(
                draft_probs, target_probs, target_probs
            )
            return (
                acceptance.sum(),
                forward_kl.sum(),
                tv.sum(),
                (forward_kl * weights).sum(),
                (tv * weights).sum(),
            )
        lk_loss = negative_log_acceptance_loss(draft_probs, target_probs)
        return zero, zero, zero, (lk_loss * weights).sum(), zero

    def _tv_chunk_from_logits(
        self,
        draft_logits: torch.Tensor,
        target_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token full-vocab TV distance from materialized draft logits."""
        with torch.no_grad():
            target_logits = F.linear(target_hidden, lm_head_weight)
        return token_total_variation(
            draft_logits,
            target_logits,
            proposal_temperature=self.tv_temperature,
            target_temperature=self.tv_temperature,
            implementation=self.distribution_loss_impl,
        )

    def _tv_chunk_from_hidden(
        self,
        draft_hidden: torch.Tensor,
        target_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token full-vocabulary TV distance from draft hidden states."""
        draft_logits = F.linear(draft_hidden, lm_head_weight)
        return self._tv_chunk_from_logits(draft_logits, target_hidden, lm_head_weight)

    @staticmethod
    def _dpace_document_anchor_counts(
        anchor_positions: torch.Tensor,
        valid_blocks: torch.Tensor,
        document_ids: torch.Tensor | None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor | None:
        """Count D-PACE anchor blocks per packed document.

        A packed row can contain several documents. Normalizing the physical
        row instead would make the objective depend on the packing layout, so
        each block is scaled by the number of valid anchors in its own
        document. Return ``None`` when the batch has no document ids, which
        keeps the per-row fallback for unpacked batches.

        ``valid_blocks`` is the per-block mask of positions that survived the
        loss-mask and finite-CE checks, matching ``base_loss_mask`` after
        ``finite_loss`` is applied in :meth:`_dpace_weight_mask`.
        """
        if document_ids is None:
            return None
        positions = anchor_positions.clamp(min=0, max=max(document_ids.size(1) - 1, 0))
        block_documents = torch.gather(document_ids, 1, positions)
        same_document = block_documents.unsqueeze(2).eq(block_documents.unsqueeze(1))
        counts = (same_document & valid_blocks.unsqueeze(1)).sum(dim=-1)
        counts = counts.to(dtype=dtype)
        return torch.where(valid_blocks, counts, torch.zeros_like(counts))

    def _dpace_weight_mask(
        self,
        *,
        per_token_ce: torch.Tensor,
        finite_loss: torch.Tensor,
        active_mask: torch.Tensor,
        base_loss_mask: torch.Tensor,
        sequence_anchor_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ce_grid = torch.zeros_like(base_loss_mask, dtype=torch.float32)
        ce_grid.view(-1)[active_mask] = per_token_ce.detach().float()
        valid_mask = base_loss_mask.clone()
        valid_mask.view(-1)[active_mask] *= finite_loss.to(valid_mask.dtype)
        return dpace_position_weights(
            ce_grid,
            valid_mask,
            dpace_alpha=self.dpace_alpha,
            sequence_anchor_count=sequence_anchor_count,
        ).to(dtype=base_loss_mask.dtype)

    def _sample_anchor_positions(
        self,
        seq_len: int,
        loss_mask: torch.Tensor,
        device: torch.device,
        document_ids: torch.Tensor | None = None,
    ):
        bsz = loss_mask.shape[0]
        max_anchor = max(seq_len - self.block_size, 0)
        if max_anchor == 0:
            anchors = torch.zeros(
                bsz, self.num_anchors, dtype=torch.long, device=device
            )
            keep_mask = torch.zeros(
                bsz, self.num_anchors, dtype=torch.bool, device=device
            )
            return anchors, keep_mask

        valid = loss_mask[:, : max_anchor + 1] > 0.5
        indices = (
            self._cached_arange("anchor_indices", max_anchor + 1, device)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        if document_ids is not None:
            valid = _document_boundary_validity(
                valid,
                indices=indices,
                document_ids=document_ids,
                block_size=self.block_size,
                seq_len=seq_len,
            )
        valid_counts = valid.sum(dim=1)
        masked_indices = torch.where(valid, indices, seq_len + 1)
        random_vals = torch.rand(bsz, max_anchor + 1, device=device)
        random_vals = torch.where(valid, random_vals, 2.0)
        # We only need ``num_anchors`` sampled positions.  Sorting every
        # candidate position is unnecessarily expensive on the DFlash training
        # hot path; selecting the smallest random values with topk keeps the
        # same uniform-without-replacement sampling semantics for valid anchors.
        take_n = min(self.num_anchors, masked_indices.shape[1])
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
            "anchor_keep", self.num_anchors, device
        ).unsqueeze(0) < valid_counts.unsqueeze(1).clamp(max=self.num_anchors)
        return torch.where(keep_mask, selected, 0), keep_mask

    def _create_position_ids(self, anchor_positions: torch.Tensor, seq_len: int):
        bsz = anchor_positions.shape[0]
        device = anchor_positions.device
        context_position_ids = (
            self._cached_arange("context_positions", seq_len, device)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        offsets = self._cached_arange(
            "block_offsets", self.block_size, device, view_shape=(1, 1, -1)
        )
        draft_position_ids = anchor_positions.unsqueeze(-1) + offsets
        return context_position_ids, draft_position_ids.view(bsz, -1)

    def _create_noise_embed(
        self,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ):
        bsz, seq_len = input_ids.shape
        n_blocks = anchor_positions.shape[1]
        device = input_ids.device
        noise_ids = torch.full(
            (bsz, n_blocks * self.block_size),
            self.draft_model.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        block_starts = (
            (self._cached_arange("block_starts", n_blocks, device) * self.block_size)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        anchor_tokens = torch.gather(
            input_ids, 1, anchor_positions.clamp(0, seq_len - 1)
        )
        batch_idx = (
            self._cached_arange("batch_indices", bsz, device)
            .unsqueeze(1)
            .expand(bsz, n_blocks)
        )
        noise_ids[batch_idx, block_starts] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(
                self.draft_model.mask_token_id, dtype=torch.long, device=device
            ),
        )
        return self.draft_model.embed_tokens(noise_ids)

    def _build_restricted_vocab(
        self, input_ids: torch.Tensor, active_targets: torch.Tensor, vocab_size: int
    ) -> torch.Tensor:
        candidates = [active_targets]
        flat_input_ids = input_ids.reshape(-1)
        flat_input_ids = flat_input_ids[
            (flat_input_ids >= 0) & (flat_input_ids < vocab_size)
        ]
        if flat_input_ids.numel() > 0:
            candidates.append(flat_input_ids)
        if self.loss_mode == "sampled_ce" and self.sampled_ce_negatives > 0:
            candidates.append(
                torch.randint(
                    low=0,
                    high=vocab_size,
                    size=(self.sampled_ce_negatives,),
                    dtype=torch.long,
                    device=input_ids.device,
                )
            )
        return torch.unique(torch.cat(candidates), sorted=True)

    @staticmethod
    def _gather_dflash_aligned_target_hidden(
        target_last_hidden_states: torch.Tensor | None,
        label_indices: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        return gather_aligned_target_hidden(
            target_last_hidden_states, label_indices, block_keep_mask
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states_list: list[torch.Tensor],
        loss_mask: torch.Tensor,
        lm_head_weight: torch.Tensor,
        target_last_hidden_states: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        label_ids: torch.Tensor | None = None,
        label_mask: torch.Tensor | None = None,
        target_hidden_is_raw: bool = False,
        hidden_source: str | None = None,
        opd_trace: torch.Tensor | None = None,
        *,
        preselected_anchor_positions: torch.Tensor | None = None,
        preselected_anchor_keep_mask: torch.Tensor | None = None,
        preselected_ce_scale: torch.Tensor | None = None,
        preselected_selector_scale: torch.Tensor | None = None,
        preselected_tv_scale: torch.Tensor | None = None,
        dpace_anchor_count: torch.Tensor | None = None,
    ):
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if label_ids is None:
            label_ids = input_ids
        if label_mask is None:
            label_mask = loss_mask
        label_len = label_ids.shape[1]
        context_feature = self.draft_model.extract_context_feature(hidden_states_list)
        if preselected_anchor_positions is None:
            anchor_positions, block_keep_mask = self._sample_anchor_positions(
                label_len, label_mask, device, document_ids=document_ids
            )
        else:
            anchor_positions = preselected_anchor_positions
            block_keep_mask = preselected_anchor_keep_mask
        if self.opd_objective is not None:
            anchor_positions, block_keep_mask, observed, visible, rejected = (
                self.opd_objective.plan(anchor_positions, block_keep_mask, opd_trace)
            )
        # Anchors must point at a real context row (the hidden states may be one
        # row shorter than the label sequence when a trailing label token exists).
        block_keep_mask = block_keep_mask & (anchor_positions < seq_len)
        n_blocks = anchor_positions.shape[1]
        noise_embedding = self._create_noise_embed(
            input_ids, anchor_positions, block_keep_mask
        )
        context_position_ids, draft_position_ids = self._create_position_ids(
            anchor_positions, seq_len
        )

        block_mask, dense_attention_mask = build_dflash_attention_masks(
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            ctx_len=seq_len,
            block_size=self.block_size,
            device=device,
            windows=_resolve_sliding_windows(self.draft_model.config),
            document_ids=document_ids,
        )

        draft_hidden = self.draft_model(
            draft_input_ids=None,
            context_feature=context_feature,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
            dense_attention_mask=dense_attention_mask,
            noise_embedding=noise_embedding,
        )
        label_offsets = self._cached_arange(
            "label_offsets", self.block_size, device, view_shape=(1, 1, -1)
        )
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        valid_label_mask = label_indices < label_len
        safe_label_indices = label_indices.clamp(max=label_len - 1)
        target_ids = torch.gather(
            label_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
        )
        aligned_target_hidden = self._gather_dflash_aligned_target_hidden(
            target_last_hidden_states, label_indices, block_keep_mask
        )

        weight_mask = (
            block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
        )
        weight_mask = weight_mask * valid_label_mask.float()
        pos_in_block = self._cached_arange(
            "pos_in_block", self.block_size, device, view_shape=(1, 1, -1)
        )
        weight_mask = weight_mask * (pos_in_block > 0).float()
        original_loss_mask = torch.gather(
            label_mask.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_label_indices
        )
        weight_mask = weight_mask * original_loss_mask
        if target_hidden_is_raw:
            if (
                hidden_source != "standalone_vllm_reference"
                or self.verifier_norm is None
            ):
                raise ValueError(
                    "Raw DFlash targets require the standalone vLLM file model path"
                )
            if aligned_target_hidden is None:
                raise ValueError("Target final norm requires target_last_hidden_states")
            aligned_target_hidden, bad_target_rows = normalize_raw_target_hidden(
                self.verifier_norm,
                aligned_target_hidden,
                clip=self.target_hidden_clip_value,
            )
            weight_mask = weight_mask * (~bad_target_rows).float()
        if self.opd_objective is not None:
            weight_mask = self.opd_objective.mask(weight_mask, visible)
        binary_eval_mask = weight_mask.view(-1)
        base_loss_mask = weight_mask.clone()

        if (
            self.opd_objective is None
            and self.vat_objective is None
            and self.loss_decay_gamma is not None
            and self.loss_decay_gamma > 0
        ):
            decay_weights = self._cached_decay_weights(device)
            weight_mask = weight_mask * decay_weights
        if self.front_position_count > 0 and self.front_position_weight != 1.0:
            front_count = min(self.front_position_count, self.block_size)
            front_mask = (pos_in_block > 0) & (pos_in_block <= front_count)
            front_weights = torch.where(
                front_mask,
                torch.full(
                    (),
                    self.front_position_weight,
                    dtype=weight_mask.dtype,
                    device=device,
                ),
                torch.ones((), dtype=weight_mask.dtype, device=device),
            )
            weight_mask = weight_mask * front_weights

        if self.opd_objective is not None:
            weight_mask = self.opd_objective.weights(
                weight_mask,
                observed,
                rejected,
                gamma=self.loss_decay_gamma if self.vat_objective is None else None,
            )
        flat_targets = target_ids.view(-1)
        flat_weights = weight_mask.view(-1)
        active_mask = flat_weights > 0
        flat_hidden = draft_hidden.view(-1, draft_hidden.size(-1))
        active_hidden = flat_hidden[active_mask]
        active_targets = flat_targets[active_mask]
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
        local_lk_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_lk_den = torch.zeros((), dtype=torch.float32, device=device)
        lk_diagnostic_count = torch.zeros((), dtype=torch.float32, device=device)
        lk_acceptance_sum = torch.zeros((), dtype=torch.float32, device=device)
        lk_kl_weight_sum = torch.zeros((), dtype=torch.float32, device=device)
        lk_forward_kl_sum = torch.zeros((), dtype=torch.float32, device=device)
        lk_tv_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_tv_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_tv_den = torch.zeros((), dtype=torch.float32, device=device)
        tv_overlap_sum = torch.zeros((), dtype=torch.float32, device=device)
        tv_token_count = torch.zeros((), dtype=torch.float32, device=device)
        tv_e2e_accept_len_sum = torch.zeros((), dtype=torch.float32, device=device)
        tv_e2e_block_count = torch.zeros((), dtype=torch.float32, device=device)
        finite_loss = torch.zeros(0, dtype=torch.bool, device=device)
        active_logits = None
        active_loss_weights = active_weights
        vat_loss = flat_hidden[:0].sum()
        vat_metrics = {}
        if self.vat_objective is not None:
            # Acceptance depends on every visible token, including positions
            # with zero training weight. Select loss terms only after matching.
            vat_active_mask = base_loss_mask.reshape(-1) > 0
            vat_hidden = flat_hidden[vat_active_mask]
            vat_target_hidden = (
                aligned_target_hidden.reshape(-1, aligned_target_hidden.size(-1))[
                    vat_active_mask
                ]
                if aligned_target_hidden is not None
                else None
            )
            all_vat_logits = F.linear(vat_hidden, lm_head_weight)
            weight_mask, vat_loss, vat_metrics = self.vat_objective(
                all_vat_logits,
                vat_hidden,
                vat_target_hidden,
                lm_head_weight,
                base_loss_mask,
                vat_active_mask,
                flat_targets[vat_active_mask],
                observed_accepted=observed if self.opd_objective is not None else None,
                position_weights=front_weights
                if self.front_position_count > 0 and self.front_position_weight != 1.0
                else None,
            )
            vat_logits = all_vat_logits[active_mask[vat_active_mask]]
            if self.front_position_count > 0 and self.front_position_weight != 1.0:
                weight_mask = weight_mask * front_weights
            if self.opd_objective is not None:
                weight_mask = self.opd_objective.weights(
                    weight_mask, observed, rejected
                )
            flat_weights = weight_mask.reshape(-1)
            active_weights = flat_weights[active_mask]
        if active_targets.numel() == 0:
            loss = flat_hidden[:0].sum()
        else:
            if self.loss_mode in {"restricted_ce", "sampled_ce"}:
                vocab_size = int(lm_head_weight.shape[0])
                restricted_vocab = self._build_restricted_vocab(
                    input_ids, active_targets, vocab_size
                )
                restricted_weight = lm_head_weight.index_select(0, restricted_vocab)
                active_logits = F.linear(active_hidden, restricted_weight)
                ce_targets = torch.searchsorted(restricted_vocab, active_targets)
            else:
                active_logits = (
                    vat_logits
                    if self.vat_objective is not None
                    else F.linear(active_hidden, lm_head_weight)
                )
                ce_targets = active_targets
            if self.ce_loss_alpha > 0:
                active_loss = F.cross_entropy(
                    active_logits, ce_targets, reduction="none"
                )
            else:
                with torch.no_grad():
                    active_loss = F.cross_entropy(
                        active_logits, ce_targets, reduction="none"
                    )
            finite_loss = torch.isfinite(active_loss)
            sanitized_rows = (~finite_loss).sum().to(dtype=torch.float32)
            active_loss = torch.where(
                finite_loss, active_loss, torch.zeros_like(active_loss)
            )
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
                weight_mask = self._dpace_weight_mask(
                    per_token_ce=active_loss,
                    finite_loss=finite_loss,
                    active_mask=active_mask,
                    base_loss_mask=base_loss_mask,
                    sequence_anchor_count=weight_anchor_count,
                )
                flat_weights = weight_mask.view(-1)
                active_weights = flat_weights[active_mask]
            active_loss_weights = active_weights * finite_loss.to(
                dtype=active_weights.dtype
            )
            loss_per_token[active_mask] = active_loss
            local_ce_den = active_loss_weights.sum()
            valid_token_count = local_ce_den.clamp(min=1e-6)
            local_ploss_sum = (active_loss * active_loss_weights).sum()
            loss = (
                local_ploss_sum / valid_token_count
                if preselected_ce_scale is None
                else local_ploss_sum * preselected_ce_scale
            )

        ce_loss = loss
        lk_loss = local_ploss_sum.new_zeros(())
        if (
            self.lk_loss_alpha > 0
            and active_targets.numel() > 0
            and not (
                self.opd_objective is not None
                and self.opd_objective.loss_type == "e2e_tv"
            )
        ):
            if active_target_hidden is None:
                raise ValueError(
                    "DFlash LK loss requires target_last_hidden_states. "
                    "Enable dflash_aux_plus_last hidden-state collection."
                )
            lk_idx = (
                finite_loss & torch.isfinite(active_target_hidden).all(dim=-1)
            ).nonzero(as_tuple=True)[0]
            lk_count = int(lk_idx.numel())
            if lk_count > 0:
                lk_hidden = active_hidden[lk_idx]
                lk_target_hidden = active_target_hidden[lk_idx]
                lk_weights = active_loss_weights[lk_idx]
                lk_sums = [torch.zeros((), dtype=torch.float32, device=device)] * 5
                chunk = self.lk_chunk_size if self.lk_chunk_size > 0 else lk_count
                for start in range(0, lk_count, chunk):
                    end = min(start + chunk, lk_count)
                    args = (
                        lk_hidden[start:end],
                        lk_target_hidden[start:end],
                        lk_weights[start:end],
                        lm_head_weight,
                    )
                    terms = (
                        checkpoint(self._lk_chunk_terms, *args, use_reentrant=False)
                        if torch.is_grad_enabled()
                        else self._lk_chunk_terms(*args)
                    )
                    lk_sums = [acc + term for acc, term in zip(lk_sums, terms)]
                acc_sum, kl_sum, tv_sum, weighted_a, weighted_b = lk_sums
                local_lk_den = lk_weights.sum()
                if self.lk_loss_type == "adaptive_hybrid":
                    count = acc_sum.new_tensor(float(lk_count))
                    kl_weight = torch.exp(
                        -self.lk_hybrid_eta * (acc_sum / count).detach()
                    )
                    local_lk_sum = (
                        kl_weight * weighted_a + (1.0 - kl_weight) * weighted_b
                    )
                    lk_diagnostic_count = count
                    lk_acceptance_sum = acc_sum.detach()
                    lk_kl_weight_sum = (kl_weight * count).detach()
                    lk_forward_kl_sum = kl_sum.detach()
                    lk_tv_sum = tv_sum.detach()
                else:
                    local_lk_sum = weighted_a
                lk_loss = local_lk_sum / local_lk_den.clamp(min=1e-6)

        tv_loss = flat_hidden[:0].sum()
        if (
            self.tv_loss_alpha > 0
            and active_targets.numel() > 0
            and not (
                self.opd_objective is not None
                and self.opd_objective.loss_type == "e2e_tv"
            )
        ):
            if active_target_hidden is None or aligned_target_hidden is None:
                raise ValueError(
                    "DFlash TV loss requires target_last_hidden_states. "
                    "Enable dflash_aux_plus_last hidden-state collection."
                )
            score_full_visible_prefix = (
                self.tv_loss_type == "e2e_tv"
                and self.front_position_count > 0
                and self.front_position_weight <= 0
            )
            if score_full_visible_prefix:
                # Zeroing front-position loss weights must not break prefix survival
                # for later draft slots: compute TV across the full visible prefix
                # and weight the e2e objective on positively weighted slots.
                tv_source_mask = base_loss_mask.reshape(-1) > 0
                tv_source_hidden = flat_hidden[tv_source_mask]
                tv_source_target = aligned_target_hidden.reshape(
                    -1, aligned_target_hidden.size(-1)
                )[tv_source_mask]
                tv_idx = (
                    torch.isfinite(tv_source_hidden).all(dim=-1)
                    & torch.isfinite(tv_source_target).all(dim=-1)
                ).nonzero(as_tuple=True)[0]
                use_logits_input = False
                tv_draft_input = tv_source_hidden[tv_idx]
                tv_target_hidden = tv_source_target[tv_idx]
            else:
                tv_source_mask = active_mask
                tv_idx = (
                    finite_loss & torch.isfinite(active_target_hidden).all(dim=-1)
                ).nonzero(as_tuple=True)[0]
                use_logits_input = (
                    self.loss_mode == "full_vocab" and active_logits is not None
                )
                tv_draft_input = (
                    active_logits[tv_idx]
                    if use_logits_input and active_logits is not None
                    else active_hidden[tv_idx]
                )
                tv_target_hidden = active_target_hidden[tv_idx]
            tv_count = int(tv_idx.numel())
            if tv_count > 0:
                chunk = self.tv_chunk_size if self.tv_chunk_size > 0 else tv_count
                tv_chunks = []
                tv_fn = (
                    self._tv_chunk_from_logits
                    if use_logits_input
                    else self._tv_chunk_from_hidden
                )
                for start in range(0, tv_count, chunk):
                    end = min(start + chunk, tv_count)
                    tv_args = (
                        tv_draft_input[start:end],
                        tv_target_hidden[start:end],
                        lm_head_weight,
                    )
                    tv_chunk = (
                        checkpoint(tv_fn, *tv_args, use_reentrant=False)
                        if torch.is_grad_enabled()
                        else tv_fn(*tv_args)
                    )
                    tv_chunks.append(tv_chunk.float())
                tv_values = torch.cat(tv_chunks, dim=0)
                tv_finite = torch.isfinite(tv_values)
                tv_values_safe = torch.where(
                    tv_finite, tv_values, torch.zeros_like(tv_values)
                )
                tv_token_count = tv_finite.float().sum().detach()
                tv_overlap_sum = (
                    ((1.0 - tv_values_safe).clamp(0.0, 1.0) * tv_finite.float())
                    .sum()
                    .detach()
                )

                source_flat_indices = tv_source_mask.nonzero(as_tuple=True)[0]
                tv_flat_indices = source_flat_indices[tv_idx]
                tv_grid = (
                    torch.zeros(
                        base_loss_mask.numel(), dtype=torch.float32, device=device
                    )
                    .scatter(0, tv_flat_indices, tv_values_safe)
                    .view_as(base_loss_mask)
                )
                tv_valid_flat = torch.zeros(
                    base_loss_mask.numel(), dtype=torch.bool, device=device
                )
                tv_valid_flat[tv_flat_indices] = tv_finite
                tv_valid_grid = tv_valid_flat.view_as(base_loss_mask)
                valid_prefix = tv_valid_grid[..., 1:].long().cumprod(dim=-1)
                valid_prefix_bool = valid_prefix.bool()
                alpha = (1.0 - tv_grid[..., 1:]).clamp(0.0, 1.0)
                safe_alpha = torch.where(
                    valid_prefix_bool, alpha, torch.ones_like(alpha)
                )
                survival = safe_alpha.cumprod(dim=-1) * valid_prefix.float()
                prefix_counts = valid_prefix.float().sum(dim=-1)
                valid_blocks = prefix_counts > 0
                expected_accept_len = survival.sum(dim=-1)
                tv_e2e_accept_len_sum = (
                    (expected_accept_len * valid_blocks.float()).sum().detach()
                )
                tv_e2e_block_count = valid_blocks.float().sum().detach()

                if self.tv_loss_type == "e2e_tv":
                    # Bebop Eq. 13 optimizes equal-weight expected survival
                    # length across valid block slots (the survival product
                    # already upweights earlier slots; positive decay/front
                    # weight magnitudes are not multiplied in here).
                    if score_full_visible_prefix:
                        loss_pos_mask = valid_prefix_bool & (weight_mask[..., 1:] > 0)
                        loss_pos_float = loss_pos_mask.float()
                        loss_counts = loss_pos_float.sum(dim=-1)
                        loss_blocks = loss_counts > 0
                        per_block_e2e = 1.0 - (survival * loss_pos_float).sum(
                            dim=-1
                        ) / loss_counts.clamp_min(1.0)
                        local_tv_den = loss_blocks.float().sum()
                        local_tv_sum = (per_block_e2e * loss_blocks.float()).sum()
                    else:
                        per_block_e2e = 1.0 - (
                            expected_accept_len / prefix_counts.clamp_min(1.0)
                        )
                        local_tv_den = valid_blocks.float().sum()
                        local_tv_sum = (per_block_e2e * valid_blocks.float()).sum()
                    tv_loss = (
                        local_tv_sum * preselected_tv_scale
                        if preselected_tv_scale is not None
                        else local_tv_sum / local_tv_den.clamp_min(1.0)
                    )
                else:
                    tv_weights = active_loss_weights[tv_idx].float() * tv_finite.float()
                    local_tv_den = tv_weights.sum()
                    local_tv_sum = (tv_values_safe * tv_weights).sum()
                    tv_loss = (
                        local_tv_sum * preselected_tv_scale
                        if preselected_tv_scale is not None
                        else local_tv_sum / local_tv_den.clamp_min(1e-6)
                    )

        loss = flat_hidden[:0].sum()
        if self.ce_loss_alpha > 0:
            loss = loss + (ce_loss * self.ce_loss_alpha)
        if self.lk_loss_alpha > 0:
            loss = loss + (lk_loss * self.lk_loss_alpha)
        if self.tv_loss_alpha > 0:
            loss = loss + (tv_loss * self.tv_loss_alpha)

        if self.opd_objective is not None and self.opd_objective.loss_type == "e2e_tv":
            opd_logits = (
                active_logits
                if active_targets.numel()
                else F.linear(active_hidden, lm_head_weight)
            )
            opd_active_mask = active_mask
            opd_target_hidden = active_target_hidden
            if self.front_position_count > 0 and self.front_position_weight == 0:
                # Zero loss weight does not remove a probability from later prefixes.
                # Keep CE/VAT selection intact; score the full visible prefix for TV.
                opd_active_mask = base_loss_mask.reshape(-1) > 0
                opd_logits = F.linear(flat_hidden[opd_active_mask], lm_head_weight)
                opd_target_hidden = (
                    aligned_target_hidden.reshape(-1, aligned_target_hidden.size(-1))[
                        opd_active_mask
                    ]
                    if aligned_target_hidden is not None
                    else None
                )
            loss = self.opd_objective(
                opd_logits,
                opd_target_hidden,
                lm_head_weight,
                base_loss_mask,
                opd_active_mask,
                position_weights=weight_mask,
            )
        opd_metrics = (
            self.opd_objective.metrics(loss, observed, base_loss_mask)
            if self.opd_objective is not None
            else {}
        )
        loss = loss + vat_loss
        backbone_loss = loss
        auxiliary_loss: torch.Tensor | None = None
        auxiliary_metrics: dict[str, torch.Tensor] = {}
        if active_logits is not None or self._auxiliary_on_empty:
            auxiliary_loss, auxiliary_metrics = self._auxiliary_loss(
                input_ids=input_ids,
                safe_label_indices=safe_label_indices,
                active_mask=active_mask,
                active_hidden=active_hidden,
                active_logits=active_logits,
                active_targets=active_targets,
                active_weights=active_weights,
                loss_scale=preselected_selector_scale,
                active_target_hidden=active_target_hidden,
                lm_head_weight=lm_head_weight,
            )
            if auxiliary_loss is not None:
                loss = loss + auxiliary_loss

        with torch.no_grad():
            correct = torch.zeros_like(binary_eval_mask, dtype=torch.bool)
            top1_correct_count = torch.zeros((), dtype=torch.float32, device=device)
            top5_correct_count = torch.zeros((), dtype=torch.float32, device=device)
            quality_token_count = torch.zeros((), dtype=torch.float32, device=device)
            quality_topk = 5
            quality_step_stats = []
            if active_logits is not None:
                quality_mask = finite_loss
                quality_token_count = quality_mask.float().sum()
                if self.loss_mode in {"restricted_ce", "sampled_ce"}:
                    active_top1_ids = restricted_vocab[
                        torch.argmax(active_logits, dim=-1)
                    ]
                else:
                    active_top1_ids = torch.argmax(active_logits, dim=-1)
                active_pred_ids = active_top1_ids
                correct[active_mask] = active_pred_ids == active_targets
                if quality_mask.any():
                    top1_correct_count = (
                        (active_top1_ids[quality_mask] == active_targets[quality_mask])
                        .float()
                        .sum()
                    )
                    quality_topk = min(5, int(active_logits.size(-1)))
                    if quality_topk > 1:
                        active_topk = active_logits.topk(quality_topk, dim=-1).indices
                        if self.loss_mode in {"restricted_ce", "sampled_ce"}:
                            active_topk = restricted_vocab[active_topk]
                        top5_correct_count = (
                            (
                                active_topk[quality_mask]
                                == active_targets[quality_mask].unsqueeze(-1)
                            )
                            .any(dim=-1)
                            .float()
                            .sum()
                        )
                    else:
                        top5_correct_count = top1_correct_count
                    flat_position_ids = pos_in_block.expand(bsz, n_blocks, -1).reshape(
                        -1
                    )
                    active_position_ids = flat_position_ids[active_mask]
                    quality_position_ids = active_position_ids[quality_mask]
                    quality_top1_hits = (
                        active_top1_ids[quality_mask] == active_targets[quality_mask]
                    )
                    if quality_topk > 1:
                        quality_topk_hits = (
                            active_topk[quality_mask]
                            == active_targets[quality_mask].unsqueeze(-1)
                        ).any(dim=-1)
                    else:
                        quality_topk_hits = quality_top1_hits
                    for pos in range(1, self.block_size):
                        position_mask = quality_position_ids == pos
                        if not position_mask.any():
                            continue
                        step_tokens = position_mask.float().sum()
                        step_top1_correct = (
                            quality_top1_hits[position_mask].float().sum()
                        )
                        step_topk_correct = (
                            quality_topk_hits[position_mask].float().sum()
                        )
                        quality_step_stats.append(
                            {
                                "step": pos - 1,
                                "tokens": int(step_tokens.detach().cpu().item()),
                                "top1": round(
                                    float(
                                        (step_top1_correct / step_tokens.clamp_min(1))
                                        .detach()
                                        .cpu()
                                        .item()
                                    ),
                                    6,
                                ),
                                f"top{quality_topk}": round(
                                    float(
                                        (step_topk_correct / step_tokens.clamp_min(1))
                                        .detach()
                                        .cpu()
                                        .item()
                                    ),
                                    6,
                                ),
                            }
                        )
                    logger.warning(
                        "[drafter logits quality] valid_tokens=%s top1_acc=%.6f top%s_acc=%.6f "
                        "local_ploss_sum=%.6f local_tokens=%s per_step=%s",
                        int(quality_token_count.detach().cpu().item()),
                        float(
                            (top1_correct_count / quality_token_count.clamp_min(1))
                            .detach()
                            .cpu()
                            .item()
                        ),
                        quality_topk,
                        float(
                            (top5_correct_count / quality_token_count.clamp_min(1))
                            .detach()
                            .cpu()
                            .item()
                        ),
                        float(local_ploss_sum.detach().float().cpu().item()),
                        int(quality_token_count.detach().cpu().item()),
                        quality_step_stats,
                    )
            actual_token_count = binary_eval_mask.sum().clamp(min=1e-6)
            accuracy = correct.sum().float() / actual_token_count
            binary_weights = binary_eval_mask.view(bsz, n_blocks, self.block_size)
            count_per_position = binary_weights.sum(dim=(0, 1))
            count_per_pos = count_per_position.clamp(min=1.0)
            loss_sum_per_position = (
                loss_per_token.view(bsz, n_blocks, self.block_size) * binary_weights
            ).sum(dim=(0, 1))
            correct_3d = correct.view(bsz, n_blocks, self.block_size)
            pred_valid_3d = binary_weights[:, :, 1:].bool()
            pred_correct_3d = correct_3d[:, :, 1:] & pred_valid_3d
            simulated_accept_length_sum = pred_correct_3d.float().cumprod(dim=-1).sum()
            simulated_accept_block_count = pred_valid_3d.any(dim=-1).float().sum()
            correct_per_position = correct_3d.float().sum(dim=(0, 1))
            loss_per_position = loss_sum_per_position / count_per_pos
            acc_per_position = correct_per_position / count_per_pos
            # Prefix acceptance per block; the per-position accuracies above are
            # marginals and cannot be combined into it. Column 0 is this layout's
            # anchor, so it is dropped. The scoring mask is intersected with the
            # reweighted mask because `correct` was only written where
            # `active_mask` held: a position zeroed by loss decay or by
            # `front_position_weight` is unscored, not a mismatch, and reading it
            # as a mismatch would truncate every block's prefix.
            block_drafted = slice(1, None)
            block_scored = (binary_weights > 0) & (
                flat_weights.view(bsz, n_blocks, self.block_size) > 0
            )
            accepted_length_sum, scored_block_count = _block_acceptance_counts(
                correct.view(bsz, n_blocks, self.block_size)[:, :, block_drafted],
                block_scored[:, :, block_drafted],
            )
            masked_rows = (binary_eval_mask <= 0.5).sum().to(dtype=torch.float32)
            diagnostics = {
                "correct_count": correct.sum().float(),
                "eval_token_count": binary_eval_mask.sum().float(),
                "top1_correct_count": top1_correct_count,
                "top5_correct_count": top5_correct_count,
                "quality_token_count": quality_token_count,
                "valid_token_count": binary_eval_mask.sum().float(),
                "weighted_token_count": flat_weights.sum().float(),
                "simulated_accept_length_sum": simulated_accept_length_sum,
                "simulated_accept_block_count": simulated_accept_block_count,
                "ce_loss_sum": local_ploss_sum,
                "ce_weighted_token_count": local_ce_den,
                "lk_loss_sum": local_lk_sum,
                "lk_weighted_token_count": local_lk_den,
                "lk_diagnostic_token_count": lk_diagnostic_count,
                "lk_acceptance_sum": lk_acceptance_sum,
                "lk_kl_weight_sum": lk_kl_weight_sum,
                "lk_forward_kl_sum": lk_forward_kl_sum,
                "lk_tv_sum": lk_tv_sum,
                "tv_loss_sum": local_tv_sum.detach(),
                "tv_loss_weight_sum": local_tv_den.detach(),
                "tv_overlap_sum": tv_overlap_sum,
                "tv_token_count": tv_token_count,
                "tv_e2e_accept_len_sum": tv_e2e_accept_len_sum,
                "tv_e2e_block_count": tv_e2e_block_count,
                "sanitized_rows": sanitized_rows,
                "masked_rows": masked_rows,
                "loss_sum_per_position": loss_sum_per_position,
                "correct_per_position": correct_per_position,
                "count_per_position": count_per_position,
                "accepted_length_sum": accepted_length_sum,
                "scored_block_count": scored_block_count,
                "sampled_vocab_size": torch.tensor(
                    float(restricted_vocab.numel())
                    if self.loss_mode in {"restricted_ce", "sampled_ce"}
                    and active_targets.numel() > 0
                    else float(lm_head_weight.shape[0]),
                    dtype=torch.float32,
                    device=device,
                ),
                "loss_mode_id": torch.tensor(
                    {"full_vocab": 0.0, "restricted_ce": 1.0, "sampled_ce": 2.0}.get(
                        self.loss_mode, 0.0
                    ),
                    dtype=torch.float32,
                    device=device,
                ),
            }
            diagnostics.update(auxiliary_metrics)
            diagnostics.update(vat_metrics)
            diagnostics.update(opd_metrics)
            if self.vat_objective is not None:
                diagnostics["vat/ce_loss"] = ce_loss.detach()

        if auxiliary_loss is not None:
            diagnostics["_backbone_loss_tensor"] = backbone_loss
            diagnostics["_auxiliary_loss_tensor"] = auxiliary_loss

        return (
            loss,
            accuracy,
            loss_per_position,
            acc_per_position,
            count_per_position,
            diagnostics,
        )


def _check_block_drafter_rows(
    ids_rows: int, hidden_rows: int, mask_rows: int, algorithm: str
) -> None:
    """Validate block-drafter label/context row counts.

    The online builder keeps one extra trailing token in ``input_ids`` /
    ``loss_mask`` (the label for the last context row). Block drafters use the
    hidden rows as the context window, so ``input_ids`` may be at most one row
    longer than the hidden states; the label sequence is passed alongside the
    context sequence.
    """
    if mask_rows != ids_rows or not (0 <= ids_rows - hidden_rows <= 1):
        raise ValueError(
            f"{algorithm} input/hidden/mask row mismatch: "
            f"input_rows={ids_rows}, hidden_rows={hidden_rows}, mask_rows={mask_rows}"
        )


class DFlashTrainerBackend:
    # Checkpoint parameter names that differ from this overlay's own spelling,
    # as ``{checkpoint key: model key}``. Variants fill this in when the released
    # checkpoint holds a tensor in a different module type than the overlay does.
    _CHECKPOINT_KEY_ALIASES: dict[str, str] = {}

    # Hot-publish contract: the block drafters read logits off the frozen target
    # head and keep the target-seeded embedding frozen, so neither belongs in the
    # published delta. DSpark and Domino inherit this.
    trains_draft_lm_head = False
    trains_draft_embeddings = False

    def __init__(self, config, target_model_config):
        self.config = config
        self.target_model_config = target_model_config
        self.target_lm_head = None

    @property
    def model_type(self):
        return "dflash"

    def setup_optimizer(self, drafter_model, drafter_train_config):
        return build_drafter_optimizer(drafter_model, drafter_train_config)

    def setup_scheduler(self, optimizer, train_cfg):
        return build_drafter_lr_scheduler(optimizer, train_cfg)

    def _get_target_hf_config(self):
        target_hf_config = getattr(self.target_model_config, "hf_config", None)
        if target_hf_config is not None:
            return target_hf_config
        if hasattr(self.target_model_config, "hidden_size") and hasattr(
            self.target_model_config, "vocab_size"
        ):
            return self.target_model_config
        config_path = (
            getattr(self.target_model_config, "local_hf_config_path", None)
            or getattr(self.target_model_config, "hf_config_path", None)
            or getattr(self.target_model_config, "path", None)
        )
        if config_path is None:
            raise ValueError("Cannot resolve target HF config for DFlash drafter")
        return AutoConfig.from_pretrained(
            config_path,
            trust_remote_code=bool(
                getattr(self.target_model_config, "trust_remote_code", False)
            ),
        )

    def _build_fallback_config(self, target_hf_config):
        training_cfg = self.config.rollout.drafter.training
        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        hidden_size_cfg = training_cfg.get("dflash_hidden_size", None)
        hidden_size = int(
            hidden_size_cfg
            if hidden_size_cfg is not None
            else target_text_config.hidden_size
        )
        num_context_layers = self._cfg_int(training_cfg, "dflash_num_target_layers", 5)
        target_num_hidden_layers = int(
            getattr(target_text_config, "num_hidden_layers", 36)
        )
        mask_token_id_cfg = training_cfg.get("dflash_mask_token_id", None)
        mask_token_id = int(
            mask_token_id_cfg
            if mask_token_id_cfg is not None
            else target_text_config.vocab_size - 1
        )
        target_head_dim = getattr(target_text_config, "head_dim", None)
        target_layer_ids = training_cfg.get("dflash_target_layer_ids", None)
        if target_layer_ids is None:
            target_layer_ids = build_target_layer_ids(
                num_context_layers, target_num_hidden_layers
            )
        num_hidden_layers = self._cfg_int(training_cfg, "dflash_num_hidden_layers", 1)
        return DFlashConfig(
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
            **_sliding_window_config(
                training_cfg.get("dflash_sliding_window", None), num_hidden_layers
            ),
            architectures=["DFlashDraftModel"],
        )

    @staticmethod
    def _target_rope_theta(target_text_config) -> float:
        rope_theta = getattr(target_text_config, "rope_theta", None)
        if rope_theta is not None:
            return float(rope_theta)
        rope_parameters = getattr(target_text_config, "rope_parameters", None)
        if (
            isinstance(rope_parameters, dict)
            and rope_parameters.get("rope_theta") is not None
        ):
            return float(rope_parameters["rope_theta"])
        return 10000.0

    def _load_state_file(self, path: str) -> dict:
        if path.endswith(".safetensors"):
            with safe_open(path, framework="pt", device="cpu") as f:
                return {key: f.get_tensor(key) for key in f.keys()}
        return torch.load(path, map_location="cpu", weights_only=True)

    def _load_draft_state_dict(self, model_path: str) -> dict[str, torch.Tensor]:
        state_dict: dict[str, torch.Tensor] = {}
        index_paths = glob.glob(os.path.join(model_path, "*.index.json"))
        if index_paths:
            if len(index_paths) > 1:
                raise FileNotFoundError(
                    f"Multiple index.json files found in {model_path}"
                )
            with open(index_paths[0], "r", encoding="utf-8") as f:
                index_json = json.load(f)
            for shard_file in sorted(set(index_json.get("weight_map", {}).values())):
                state_dict.update(
                    self._load_state_file(os.path.join(model_path, shard_file))
                )
        else:
            safetensors_path = os.path.join(model_path, "model.safetensors")
            pytorch_path = os.path.join(model_path, "pytorch_model.bin")
            if os.path.exists(safetensors_path):
                state_dict = self._load_state_file(safetensors_path)
            elif os.path.exists(pytorch_path):
                state_dict = self._load_state_file(pytorch_path)
            else:
                raise FileNotFoundError(
                    f"No model index, model.safetensors or pytorch_model.bin found in {model_path}"
                )
        return state_dict

    def _normalize_draft_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        normalized_state: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            normalized_key = key
            for prefix in (
                "_orig_mod.draft_model.",
                "module.draft_model.",
                "draft_model.",
                "module.",
            ):
                if normalized_key.startswith(prefix):
                    normalized_key = normalized_key[len(prefix) :]
                    break
            normalized_state[normalized_key] = value
        # Aliases run after prefix stripping, and a key already spelled the way
        # the model spells it wins, so a checkpoint this overlay wrote itself is
        # never rewritten.
        for source, target in self._CHECKPOINT_KEY_ALIASES.items():
            if source in normalized_state:
                normalized_state.setdefault(target, normalized_state.pop(source))
        return normalized_state

    def _validate_normalized_state(
        self,
        draft_model: DFlashDraftModel,
        normalized_state: dict[str, torch.Tensor],
        model_path: str,
    ) -> None:
        """Variant hook to reject a checkpoint the base gate cannot judge.

        The base gate only knows the DFlash backbone, and unrecognized keys are
        dropped rather than raised on, so a variant whose extra modules arrive
        under other names must say so here.
        """

    def _infer_num_context_layers_from_state(
        self, normalized_state: dict[str, torch.Tensor], target_hidden_size: int
    ) -> int | None:
        fc_weight = normalized_state.get("fc.weight")
        if fc_weight is None:
            return None
        if fc_weight.ndim != 2:
            raise ValueError(
                f"DFlash fc.weight must be rank-2, got shape {tuple(fc_weight.shape)}"
            )
        input_dim = int(fc_weight.shape[1])
        if input_dim % int(target_hidden_size) != 0:
            raise ValueError(
                f"DFlash fc.weight input dim {input_dim} is not divisible by "
                f"target_hidden_size={target_hidden_size}"
            )
        return input_dim // int(target_hidden_size)

    def _normalize_dflash_config(
        self,
        drafter_config: DFlashConfig,
        target_hf_config,
        normalized_state: dict[str, torch.Tensor] | None,
        spec_model_path: str,
    ) -> DFlashConfig:
        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        target_hidden_size = int(
            getattr(target_text_config, "hidden_size", None)
            or getattr(drafter_config, "target_hidden_size")
        )
        target_num_hidden_layers_value = getattr(
            target_text_config, "num_hidden_layers", None
        ) or getattr(drafter_config, "target_num_hidden_layers", 36)
        if target_num_hidden_layers_value is None:
            raise ValueError("target_num_hidden_layers must be set for DFlash")
        target_num_hidden_layers = int(target_num_hidden_layers_value)

        nested_dflash_config = getattr(drafter_config, "dflash_config", None)
        nested_target_layer_ids = None
        if isinstance(nested_dflash_config, dict):
            nested_target_layer_ids = nested_dflash_config.get("target_layer_ids")

        target_layer_ids = getattr(drafter_config, "target_layer_ids", None)
        if target_layer_ids is None and nested_target_layer_ids is not None:
            target_layer_ids = nested_target_layer_ids
        if target_layer_ids is not None:
            target_layer_ids = [int(layer_id) for layer_id in target_layer_ids]

        state_num_context_layers = None
        if normalized_state is not None:
            state_num_context_layers = self._infer_num_context_layers_from_state(
                normalized_state, target_hidden_size
            )

        ids_num_context_layers = (
            len(target_layer_ids) if target_layer_ids is not None else None
        )
        configured_num_target_layers = int(
            getattr(drafter_config, "num_target_layers", target_num_hidden_layers)
        )
        configured_num_context_layers = getattr(
            drafter_config, "num_context_layers", None
        )
        if configured_num_context_layers is not None:
            configured_num_context_layers = int(configured_num_context_layers)

        if (
            state_num_context_layers is not None
            and ids_num_context_layers is not None
            and state_num_context_layers != ids_num_context_layers
        ):
            raise ValueError(
                f"DFlash checkpoint/config mismatch in {spec_model_path}: fc.weight implies "
                f"{state_num_context_layers} context layers, but target_layer_ids has {ids_num_context_layers} entries"
            )

        num_context_layers = (
            state_num_context_layers
            or ids_num_context_layers
            or configured_num_context_layers
        )
        if num_context_layers is None:
            if configured_num_target_layers == target_num_hidden_layers:
                num_context_layers = int(
                    self.config.rollout.drafter.training.get(
                        "dflash_num_target_layers", 5
                    )
                )
            else:
                # Backward compatibility for older local configs that used
                # num_target_layers as the concatenated hidden-state count.
                num_context_layers = configured_num_target_layers
        if target_layer_ids is None:
            target_layer_ids = build_target_layer_ids(
                int(num_context_layers), target_num_hidden_layers
            )
        if len(target_layer_ids) != int(num_context_layers):
            raise ValueError(
                f"DFlash expected {num_context_layers} target layer ids, got {len(target_layer_ids)} "
                f"in {spec_model_path}"
            )

        if (
            configured_num_target_layers != target_num_hidden_layers
            or configured_num_context_layers != int(num_context_layers)
        ):
            logger.debug(
                "Normalizing DFlash training config: num_target_layers=%s->%s "
                "num_context_layers=%s->%s (state_context_layers=%s target_layer_ids=%s model_path=%s)",
                configured_num_target_layers,
                target_num_hidden_layers,
                configured_num_context_layers,
                num_context_layers,
                state_num_context_layers,
                target_layer_ids,
                spec_model_path,
            )

        drafter_config.num_target_layers = target_num_hidden_layers
        drafter_config.num_context_layers = int(num_context_layers)
        drafter_config.target_hidden_size = target_hidden_size
        drafter_config.target_num_hidden_layers = target_num_hidden_layers
        drafter_config.target_layer_ids = target_layer_ids
        return drafter_config

    def _load_draft_checkpoint(
        self,
        draft_model: DFlashDraftModel,
        model_path: str,
        normalized_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        if normalized_state is None:
            normalized_state = self._normalize_draft_state_dict(
                self._load_draft_state_dict(model_path)
            )
        required_backbone_keys = {"fc.weight", "hidden_norm.weight", "norm.weight"}
        missing_backbone_keys = sorted(
            required_backbone_keys.difference(normalized_state)
        )
        if missing_backbone_keys:
            raise ValueError(
                "DFlash/DSpark checkpoint does not use the canonical vLLM parameter names; "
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
                if key == "fc.weight":
                    raise ValueError(
                        "DFlash fc.weight shape mismatch after config normalization: "
                        f"checkpoint={tuple(value.shape)} model={tuple(model_state[key].shape)}"
                    )
                continue
            filtered_state[key] = value

        missing, _ = draft_model.load_state_dict(filtered_state, strict=False)
        if unexpected or missing or mismatched:
            # Dropped and shape-mismatched keys mean checkpoint tensors did not
            # reach the model, which shows up later only as a weak drafter, so
            # say so at warning level. Missing keys alone are routine (the
            # embedding is loaded separately), so they stay at debug.
            log = logger.warning if (unexpected or mismatched) else logger.debug
            log(
                "DFlash draft checkpoint load report from %s: loaded=%s missing=%s unexpected=%s mismatched=%s",
                model_path,
                len(filtered_state),
                list(missing),
                unexpected,
                mismatched,
            )

    def build_model(self):
        target_model_path = self.config.model.path
        spec_model_path = self.config.rollout.drafter.model_path
        config_path = os.path.join(spec_model_path, "config.json")
        target_hf_config = self._get_target_hf_config()
        normalized_state = None

        if config_path and os.path.exists(config_path):
            drafter_config = DFlashConfig.from_dflash_pretrained(spec_model_path)
            if spec_model_path and os.path.exists(spec_model_path):
                log_drafter_checkpoint_step(
                    logger, spec_model_path, action="Loading DFlash drafter weights"
                )
                normalized_state = self._normalize_draft_state_dict(
                    self._load_draft_state_dict(spec_model_path)
                )
        else:
            drafter_config = self._build_fallback_config(target_hf_config)

        if not isinstance(drafter_config, DFlashConfig):
            raise TypeError(
                f"DFlash config is not a DFlashConfig: {type(drafter_config)}"
            )
        drafter_config = self._normalize_dflash_config(
            drafter_config, target_hf_config, normalized_state, spec_model_path
        )

        if (
            spec_model_path
            and os.path.exists(spec_model_path)
            and os.path.exists(config_path)
        ):
            draft_model = DFlashDraftModel(deepcopy(drafter_config))
            self._load_draft_checkpoint(
                draft_model, spec_model_path, normalized_state=normalized_state
            )
        else:
            draft_model = DFlashDraftModel(deepcopy(drafter_config))
        draft_model.load_embedding(target_model_path)
        draft_model.freeze_embedding()

        self.target_lm_head = self._build_target_lm_head(
            target_model_path, target_hf_config
        )
        training_cfg = self.config.rollout.drafter.training
        verifier_norm = self._resolve_verifier_norm(training_cfg, target_model_path)
        clip = training_cfg.get("hidden_state_clip_value", 1.0e4)
        return DFlashTrainingModel(
            draft_model=draft_model,
            verifier_norm=verifier_norm,
            target_hidden_clip_value=float(clip)
            if clip is not None and float(clip) > 0
            else None,
            block_size=self._cfg_int(training_cfg, "dflash_block_size", 16),
            num_anchors=self._cfg_int(training_cfg, "dflash_num_anchors", 512),
            loss_decay_gamma=self._cfg_float(
                training_cfg, "dflash_loss_decay_gamma", 7.0
            ),
            front_position_weight=self._cfg_float(
                training_cfg, "dflash_front_position_weight", 1.0
            ),
            front_position_count=self._cfg_int(
                training_cfg, "dflash_front_position_count", 0
            ),
            loss_mode=str(training_cfg.get("dflash_loss_mode") or "full_vocab"),
            sampled_ce_negatives=self._cfg_int(
                training_cfg, "dflash_sampled_ce_negatives", 0
            ),
            ce_loss_alpha=self._cfg_float(training_cfg, "dflash_ce_loss_alpha", 1.0),
            lk_loss_alpha=self._cfg_float(training_cfg, "dflash_lk_loss_alpha", 0.0),
            tv_loss_alpha=self._cfg_float(training_cfg, "dflash_tv_loss_alpha", 0.0),
            tv_loss_type=str(training_cfg.get("dflash_tv_loss_type") or "e2e_tv"),
            tv_temperature=self._cfg_float(training_cfg, "dflash_tv_temperature", 1.0),
            tv_chunk_size=self._cfg_int(training_cfg, "dflash_tv_chunk_size", 1024),
            distribution_loss_impl=str(
                training_cfg.get("dflash_distribution_loss_impl") or "auto"
            ),
            per_position_loss_weight=str(
                training_cfg.get("dflash_per_position_loss_weight") or "fixed_exp_decay"
            ),
            vat_config=training_cfg.get("vat") or {},
            drafter_opd_config=training_cfg.get("drafter_opd") or {},
            dpace_alpha=self._cfg_float(training_cfg, "dflash_dpace_alpha", 0.5),
            lk_temperature=self._cfg_float(training_cfg, "lk_temperature", 1.0),
            lk_loss_type=str(training_cfg.get("dflash_lk_loss_type") or "alpha"),
            lk_hybrid_eta=self._cfg_float(training_cfg, "dflash_lk_hybrid_eta", 3.0),
            lk_chunk_size=self._cfg_int(training_cfg, "lk_chunk_size", 1024),
        ), drafter_config

    @staticmethod
    def _cfg_float(cfg, key: str, default: float) -> float:
        value = cfg.get(key, default)
        return float(default if value is None else value)

    @staticmethod
    def _cfg_int(cfg, key: str, default: int) -> int:
        value = cfg.get(key, default)
        return int(default if value is None else value)

    def _resolve_verifier_norm(self, training_cfg, target_model_path: str):
        """Load target final RMSNorm when consuming raw vLLM reference hidden states."""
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

            return load_vllm_final_norm(
                target_model_path,
                dtype=torch.bfloat16,
                trust_remote_code=bool(
                    self.config.model.get("trust_remote_code", False)
                ),
            )
        return None

    def _build_target_lm_head(self, target_model_path: str, target_hf_config=None):
        target_device = (
            torch.device(f"{device_name}:{get_device_id()}")
            if device_name != "cpu"
            else torch.device("cpu")
        )
        synced_shape = getattr(self, "_initial_target_lm_head_shape", None)
        if synced_shape is not None and len(synced_shape) == 2:
            vocab_size, hidden_size = int(synced_shape[0]), int(synced_shape[1])
            target_text_config = getattr(
                target_hf_config, "text_config", target_hf_config
            )
            expected_hidden = getattr(target_text_config, "hidden_size", hidden_size)
            if int(expected_hidden) != hidden_size:
                raise ValueError(
                    "Synced DFlash target lm_head hidden size mismatch: "
                    f"synced={hidden_size}, target_config={expected_hidden}"
                )
            target_lm_head = _SyncedTargetHead(
                hidden_size=hidden_size, vocab_size=vocab_size
            )
            target_lm_head = target_lm_head.to(
                target_device, dtype=torch.bfloat16
            ).eval()
            for param in target_lm_head.parameters():
                param.requires_grad_(False)
            logger.debug(
                "[DFlash target lm_head] build synced target head shape=(%s, %s) without loading full checkpoint",
                vocab_size,
                hidden_size,
            )
            return target_lm_head

        target_lm_head = (
            TargetHead.from_pretrained(model_path=target_model_path)
            .to(target_device)
            .eval()
        )
        for param in target_lm_head.parameters():
            param.requires_grad_(False)
        return target_lm_head

    def preprocess_individual_items(self, items, device, model_config):
        res = {"ids": [], "h_states": [], "masks": [], "target_last_h_states": []}
        max_window = int(
            self.config.rollout.drafter.training.get("dflash_max_window", 512)
        )
        pad_id = int(getattr(model_config, "pad_token_id", 0) or 0)
        h_dim = int(
            getattr(model_config, "target_hidden_size", model_config.hidden_size)
        )
        num_context_layers = int(
            getattr(
                model_config,
                "num_context_layers",
                getattr(model_config, "num_target_layers", 5),
            )
        )
        expected_hidden_dim = h_dim * num_context_layers

        opd_cfg = self.config.rollout.drafter.training.get("drafter_opd", {})
        if opd_cfg.get("enable", False):
            res["opd_trace"] = []
        for item in items:
            layout = item.get("hidden_states_layout")
            if layout not in (None, "dflash_aux", "dflash_aux_plus_last"):
                raise ValueError(
                    "DFlash expected hidden_states_layout='dflash_aux' or "
                    f"'dflash_aux_plus_last', got {layout!r}. "
                    "This usually means EAGLE3 aux+last hidden states were routed into DFlash training."
                )
            ids = item["input_ids"].to(device, non_blocking=True)
            raw_h = item["hidden_states"]
            full_h = (
                torch.cat(raw_h, dim=-1) if isinstance(raw_h, (list, tuple)) else raw_h
            )
            full_h = full_h.to(device, dtype=torch.bfloat16)
            if full_h.size(-1) < expected_hidden_dim:
                raise ValueError(
                    f"DFlash expected at least {expected_hidden_dim} hidden dims "
                    f"({num_context_layers} context layers of size {h_dim}), got {full_h.size(-1)}"
                )
            target_last_h = None
            if layout == "dflash_aux_plus_last":
                expected_with_last = expected_hidden_dim + h_dim
                if full_h.size(-1) != expected_with_last:
                    raise ValueError(
                        "DFlash hidden_states_layout='dflash_aux_plus_last' expected "
                        f"exactly {expected_with_last} hidden dims, got {full_h.size(-1)}"
                    )
                target_last_h = full_h[..., expected_hidden_dim:expected_with_last]
                full_h = full_h[..., :expected_hidden_dim]
            elif layout == "dflash_aux" and full_h.size(-1) != expected_hidden_dim:
                raise ValueError(
                    f"DFlash hidden_states_layout='dflash_aux' expected exactly {expected_hidden_dim} hidden dims "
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
                rhs = (responses != pad_id).float()[: max(0, ids.size(0) - prompt_len)]
                item_loss_mask[prompt_len : prompt_len + rhs.size(0)] = rhs

            else:
                item_loss_mask = torch.zeros_like(ids, dtype=torch.float32)
                item_loss_mask[:] = 1.0
            _check_block_drafter_rows(
                int(ids.size(0)),
                int(full_h.size(0)),
                int(item_loss_mask.size(0)),
                "DFlash",
            )
            nonzero = torch.nonzero(item_loss_mask)
            if max_window == 0:
                start, end = 0, ids.size(0)
            elif nonzero.numel() > 0:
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
                        layout="dflash",
                        capacity=int(
                            self.config.rollout.drafter.training.get(
                                "dflash_block_size", 16
                            )
                        )
                        - 1,
                        device=device,
                    )
                )
            # ``ids`` / ``item_loss_mask`` carry the (optional) trailing label
            # token; the hidden context is one row shorter when it is present.
            hidden_end = max(start, min(end, int(full_h.size(0))))
            res["ids"].append(ids[start:end])
            res["h_states"].append(full_h[start:hidden_end, :expected_hidden_dim])
            res["masks"].append(item_loss_mask[start:end])
            if target_last_h is not None:
                res["target_last_h_states"].append(target_last_h[start:end])
            else:
                res["target_last_h_states"].append(None)
        return res

    def compute_loss(self, model, batch, _current_pad_size):
        if getattr(self, "use_ulysses_sp", False):
            raise NotImplementedError(
                "DFlash drafter training does not support Ulysses sequence parallel yet"
            )
        if self.target_lm_head is None:
            raise ValueError("DFlash target_lm_head is not initialized")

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
            raise ValueError("Unknown DFlash final hidden state")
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
                    "Raw DFlash targets are restricted to standalone vLLM file input"
                )
            target_norm_kwargs = {
                "target_hidden_is_raw": True,
                "hidden_source": batch["hidden_source"],
            }

        part_kwargs = {
            name: batch[name]
            for name in (
                "preselected_anchor_positions",
                "preselected_anchor_keep_mask",
                "preselected_ce_scale",
                "preselected_selector_scale",
                "preselected_tv_scale",
                "dpace_anchor_count",
            )
            if name in batch
        }
        preselected_scale_keys = (
            "preselected_ce_scale",
            "preselected_selector_scale",
            "preselected_tv_scale",
        )
        inner = model
        seen_ids: set[int] = set()
        while id(inner) not in seen_ids:
            seen_ids.add(id(inner))
            nxt = getattr(inner, "module", None)
            if nxt is None:
                nxt = getattr(inner, "_orig_mod", None)
            if nxt is None:
                break
            inner = nxt
        preselected_scaled = any(key in part_kwargs for key in preselected_scale_keys)
        if preselected_scaled:
            missing_scales: list[str] = []
            if (
                getattr(inner, "ce_loss_alpha", 0.0) > 0
                and "preselected_ce_scale" not in part_kwargs
            ):
                missing_scales.append("preselected_ce_scale")
            if (
                getattr(inner, "tv_loss_alpha", 0.0) > 0
                and "preselected_tv_scale" not in part_kwargs
            ):
                missing_scales.append("preselected_tv_scale")
            if (
                getattr(inner, "selector_loss_weight", 0.0) > 0
                and "preselected_selector_scale" not in part_kwargs
            ):
                missing_scales.append("preselected_selector_scale")
            if missing_scales:
                raise ValueError(
                    "Partial preselected loss scales cannot be mixed with unscaled "
                    f"active objectives; missing={missing_scales}"
                )
        loss, accuracy, loss_pp, acc_pp, count_pp, diagnostics = model(
            input_ids=batch["input_ids"],
            hidden_states_list=hidden_states_list,
            loss_mask=batch["loss_mask"],
            lm_head_weight=self.target_lm_head.fc.weight,
            target_last_hidden_states=batch.get("target_last_hidden_states"),
            document_ids=batch.get("document_ids"),
            opd_trace=batch.get("opd_trace"),
            label_ids=batch.get("label_ids"),
            label_mask=batch.get("label_mask"),
            **target_norm_kwargs,
            **part_kwargs,
        )
        backbone_loss_tensor = diagnostics.pop("_backbone_loss_tensor", None)
        auxiliary_loss_tensor = diagnostics.pop("_auxiliary_loss_tensor", None)
        ce_alpha = float(getattr(inner, "ce_loss_alpha", 1.0))
        tv_alpha = float(getattr(inner, "tv_loss_alpha", 0.0))
        lk_alpha = float(getattr(inner, "lk_loss_alpha", 0.0))
        selector_weight = float(getattr(inner, "selector_loss_weight", 0.0))
        tv_loss_type = str(getattr(inner, "tv_loss_type", "e2e_tv") or "e2e_tv")
        vat_active = getattr(inner, "vat_objective", None) is not None
        opd_objective = getattr(inner, "opd_objective", None)
        opd_e2e_active = getattr(opd_objective, "loss_type", None) == "e2e_tv"
        backbone_candidates: list[object] = []
        if opd_e2e_active:
            backbone_candidates.append(diagnostics.get("ce_weighted_token_count"))
            backbone_candidates.append(count_pp.sum())
        else:
            if ce_alpha > 0:
                backbone_candidates.append(diagnostics.get("ce_weighted_token_count"))
            if tv_alpha > 0 and tv_loss_type != "e2e_tv":
                backbone_candidates.append(diagnostics.get("tv_loss_weight_sum"))
            if lk_alpha > 0:
                backbone_candidates.append(diagnostics.get("lk_weighted_token_count"))
        if vat_active:
            backbone_candidates.append(count_pp.sum())
        if not opd_e2e_active and tv_alpha > 0 and tv_loss_type == "e2e_tv":
            backbone_candidates.append(diagnostics.get("tv_loss_weight_sum"))

        def _pick_positive_den(candidates: list[object]) -> torch.Tensor:
            tensors = [cand for cand in candidates if isinstance(cand, torch.Tensor)]
            for cand in tensors:
                if float(cand.detach().float().item()) > 0:
                    return cand.to(loss.device, dtype=loss.dtype)
            fallback = tensors[0] if tensors else count_pp.sum()
            return fallback.to(loss.device, dtype=loss.dtype)

        den_candidates = list(backbone_candidates)
        if selector_weight > 0:
            sel_den_raw = diagnostics.get("selector_weight_count")
            if not opd_e2e_active and tv_alpha > 0 and tv_loss_type == "e2e_tv":
                den_candidates.insert(-1, sel_den_raw)
            else:
                den_candidates.append(sel_den_raw)
        local_num_tokens = _pick_positive_den(den_candidates)
        result: dict[str, Any] = {
            "total_local_vloss": torch.tensor(0.0, device=batch["input_ids"].device),
            "total_local_ploss": (
                loss if preselected_scaled else loss * local_num_tokens
            ),
            "local_num_tokens": local_num_tokens,
            "normalize_by_exact_mass": (
                tv_alpha > 0 or (preselected_scaled and selector_weight > 0)
            ),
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
        candidate_selector = getattr(
            getattr(inner, "draft_model", None), "candidate_selector", None
        )
        sel_den = diagnostics.get("selector_weight_count")
        if (
            not preselected_scaled
            and isinstance(backbone_loss_tensor, torch.Tensor)
            and isinstance(auxiliary_loss_tensor, torch.Tensor)
            and selector_weight > 0
            and isinstance(sel_den, torch.Tensor)
            and candidate_selector is not None
        ):
            backbone_den = _pick_positive_den(backbone_candidates)
            aux_den = sel_den.to(loss.device, dtype=loss.dtype)
            result["auxiliary_accumulation"] = {
                "backbone_ploss": backbone_loss_tensor * backbone_den,
                "backbone_num_tokens": backbone_den,
                "aux_ploss": auxiliary_loss_tensor * aux_den,
                "aux_num_tokens": aux_den,
                "aux_param_ids": frozenset(
                    id(param) for param in candidate_selector.parameters()
                ),
            }
        return result
