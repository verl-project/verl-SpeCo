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
import math
import os
from typing import Any, Optional, cast

import torch
from torch.nn import SmoothL1Loss
from torch.nn import functional as F
from transformers import AutoConfig

from verl.utils.device import get_device_id, get_device_name
from verl_speco.backends.lk_loss import (
    adaptive_diagnostics_to_rows,
    adaptive_hybrid_acceptance_loss,
    full_vocab_subset_log_probs,
    full_vocab_subset_probs,
    negative_log_acceptance_loss,
    negative_log_overlap_loss,
)
from verl_speco.backends.lr_scheduler import build_drafter_lr_scheduler
from verl_speco.backends.optimizers import build_drafter_optimizer
from verl_speco.models.auto import (
    AutoDraftModelConfig,
    AutoEagle3DraftModel,
    eagle3_draft_config_from_target,
)
from verl_speco.models.eagle.llama_eagle import (
    resolve_eagle3_num_aux_hidden_states,
    validate_eagle3_attention_backend_ttt,
)
from verl_speco.models.target.target_head import TargetHead
from verl_speco.ops.eagle_soft_cross_entropy import (
    EAGLE_SOFT_CE_BLOCK_ROWS,
    BlockwiseSoftCrossEntropy,
)
from verl_speco.trainer.checkpoint import log_drafter_checkpoint_step


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

device_name = get_device_name()
_LAST_HIDDEN_LOGPROB_CHECK_ENV = "VERL_DRAFTER_LAST_HIDDEN_LOGPROB_CHECK"
_LAST_HIDDEN_LOGPROB_CHECK_MAX_LOGS_ENV = (
    "VERL_DRAFTER_LAST_HIDDEN_LOGPROB_CHECK_MAX_LOGS"
)
_HIDDEN_BLOCK_DEBUG_LOG_COUNT = 0
_RAW_TOPK_DEBUG_LOG_COUNT = 0
_RAW_HIDDEN_METADATA_SOURCE = "raw_hidden_metadata"


class _Eagle3VllmTargetHead(torch.nn.Module):
    """EAGLE3-owned verifier norm and head for raw standalone vLLM residuals."""

    def __init__(self, head, verifier_norm, clip_value=None):
        super().__init__()
        self.fc = head.fc.requires_grad_(False)
        self.verifier_norm = verifier_norm.eval().requires_grad_(False)
        self.clip_value = clip_value

    def forward(self, hidden_states, *, hidden_is_raw=False, hidden_source=None):
        if not hidden_is_raw:
            return self.fc(hidden_states)
        if hidden_source != "standalone_vllm_reference":
            raise ValueError(
                "EAGLE3 verifier norm accepts standalone vLLM file residuals only"
            )
        with (
            torch.no_grad(),
            torch.autocast(device_type=hidden_states.device.type, enabled=False),
        ):
            hidden_states = self.verifier_norm(hidden_states)
            bad_rows = ~torch.isfinite(hidden_states).all(dim=-1)
            if self.clip_value is not None:
                bad_rows |= hidden_states.float().abs().amax(dim=-1) > self.clip_value
            hidden_states = torch.nan_to_num(
                hidden_states, nan=0.0, posinf=0.0, neginf=0.0
            )
            if self.clip_value is not None:
                hidden_states = hidden_states.clamp(-self.clip_value, self.clip_value)
        return self.fc(hidden_states), bad_rows


class _SyncedTargetHead(torch.nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.fc = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, hidden_states):
        return self.fc(hidden_states)


def _env_flag_enabled(name: str, default: bool = False) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on", "y"}:
        return True
    if normalized in {"0", "false", "no", "off", "n"}:
        return False
    return default


def _last_hidden_logprob_check_enabled() -> bool:
    return _env_flag_enabled(_LAST_HIDDEN_LOGPROB_CHECK_ENV, default=False)


def _last_hidden_logprob_check_max_logs() -> int:
    raw_value = os.getenv(_LAST_HIDDEN_LOGPROB_CHECK_MAX_LOGS_ENV)
    if raw_value is None:
        return 8
    try:
        return max(0, int(raw_value))
    except (TypeError, ValueError):
        return 8


def _log_eagle3_hidden_block_check(
    full_h: torch.Tensor, h_dim: int, item_idx: int, item: dict
) -> None:
    global _HIDDEN_BLOCK_DEBUG_LOG_COUNT
    if not _last_hidden_logprob_check_enabled():
        return
    if _HIDDEN_BLOCK_DEBUG_LOG_COUNT >= _last_hidden_logprob_check_max_logs():
        return
    try:
        with torch.no_grad():
            rows = min(int(full_h.size(0)), 128)
            blocks = int(full_h.size(-1)) // int(h_dim)
            block_stats = []
            for block_idx in range(min(blocks, 6)):
                block = full_h[
                    :rows, block_idx * h_dim : (block_idx + 1) * h_dim
                ].float()
                block_stats.append(
                    {
                        "block": block_idx,
                        "mean_row_norm": round(
                            float(block.norm(dim=-1).mean().detach().cpu().item()), 6
                        ),
                        "mean_abs": round(
                            float(block.abs().mean().detach().cpu().item()), 6
                        ),
                    }
                )
            logger.debug(
                "[drafter hidden block check] item_idx=%s full_shape=%s h_dim=%s blocks=%s block_stats=%s "
                "hidden_lm_head_fingerprint=%s sglang_lh_check=%s sglang_filter=%s sglang_select=%s "
                "global_step=%s feature_pos=(%s,%s) target_pos=(%s,%s)",
                item_idx,
                tuple(full_h.shape),
                h_dim,
                blocks,
                block_stats,
                item.get("hidden_lm_head_fingerprint"),
                item.get("hidden_last_hidden_logprob_check"),
                item.get("hidden_last_hidden_filter"),
                item.get("hidden_last_hidden_select"),
                item.get("global_step"),
                item.get("_verl_feature_start"),
                item.get("_verl_feature_end"),
                item.get("_verl_target_position_start"),
                item.get("_verl_target_position_end"),
            )
            _HIDDEN_BLOCK_DEBUG_LOG_COUNT += 1
    except Exception as exc:  # noqa: BLE001
        logger.debug("[drafter hidden block check] failed: %s", exc)


def _log_eagle3_raw_topk_check(
    last_h_states: torch.Tensor,
    target_model,
    item_idx: int,
    item: dict,
    *,
    target_token_to_local: torch.Tensor | None = None,
) -> None:
    global _RAW_TOPK_DEBUG_LOG_COUNT
    if not _last_hidden_logprob_check_enabled():
        return
    if _RAW_TOPK_DEBUG_LOG_COUNT >= _last_hidden_logprob_check_max_logs():
        return
    if item.get("hidden_target_logprobs_source") != _RAW_HIDDEN_METADATA_SOURCE:
        return
    raw_target_logprobs = item.get("hidden_raw_target_logprobs")
    if not torch.is_tensor(raw_target_logprobs):
        return
    raw_target_logprobs = cast(torch.Tensor, raw_target_logprobs)
    if raw_target_logprobs.dim() != 3 or raw_target_logprobs.size(-1) < 2:
        return
    if target_model is None:
        logger.debug(
            "[drafter raw topk check] skip item_idx=%s: missing synced target_model",
            item_idx,
        )
        return
    if last_h_states.device.type == "cpu":
        logger.debug(
            "[drafter raw topk check] skip item_idx=%s: CPU-prepared batch", item_idx
        )
        return
    try:
        with torch.no_grad():
            max_rows = 128
            target_device = next(target_model.parameters()).device
            target_token_to_local_device = (
                target_token_to_local.to(device=target_device, dtype=torch.long)
                if target_token_to_local is not None
                else None
            )

            def _evaluate_shift(hidden_start: int, raw_start: int) -> dict | None:
                rows = min(
                    int(last_h_states.size(0)) - hidden_start,
                    int(raw_target_logprobs.size(0)) - raw_start,
                    max_rows,
                )
                if rows <= 0:
                    return None

                check_hidden = last_h_states[hidden_start : hidden_start + rows].to(
                    device=target_device
                )
                target_scores = target_model(check_hidden).float()
                raw_slice = raw_target_logprobs[raw_start : raw_start + rows]
                raw_top1_ids = raw_slice[:, 0, 1].to(
                    device=target_scores.device, dtype=torch.long
                )
                raw_top1_logprobs = raw_slice[:, 0, 0].to(
                    device=target_scores.device, dtype=torch.float32
                )

                local_raw_top1_ids = raw_top1_ids
                mapped_vocab = False
                if target_token_to_local_device is not None and int(
                    target_scores.size(-1)
                ) < int(target_token_to_local_device.numel()):
                    in_vocab = (raw_top1_ids >= 0) & (
                        raw_top1_ids < int(target_token_to_local_device.numel())
                    )
                    local_raw_top1_ids = torch.full_like(raw_top1_ids, -1)
                    local_raw_top1_ids[in_vocab] = target_token_to_local_device[
                        raw_top1_ids[in_vocab]
                    ]
                    mapped_vocab = True

                valid = (
                    (local_raw_top1_ids >= 0)
                    & (local_raw_top1_ids < int(target_scores.size(-1)))
                    & torch.isfinite(raw_top1_logprobs)
                )
                result = {
                    "hidden_start": hidden_start,
                    "raw_start": raw_start,
                    "rows": rows,
                    "valid_rows": int(valid.detach().sum().cpu().item()),
                    "valid_ratio": float(valid.detach().float().mean().cpu().item()),
                    "target_vocab": int(target_scores.size(-1)),
                    "mapped_vocab": mapped_vocab,
                }
                if not bool(valid.any()):
                    return result

                target_logprobs = F.log_softmax(target_scores, dim=-1)
                target_top1_ids = target_logprobs.argmax(dim=-1)
                row_ids = torch.arange(rows, device=target_scores.device)
                target_at_raw_top1 = target_logprobs[
                    row_ids[valid], local_raw_top1_ids[valid]
                ]
                diff = (target_at_raw_top1 - raw_top1_logprobs[valid]).abs()
                top1_match = (
                    (target_top1_ids[valid] == local_raw_top1_ids[valid]).float().mean()
                )
                result.update(
                    {
                        "top1_match": float(top1_match.detach().cpu().item()),
                        "logprob_abs_diff_mean": float(
                            diff.mean().detach().cpu().item()
                        ),
                    }
                )
                return result

            baseline = _evaluate_shift(0, 0)
            if baseline is None:
                return
            if baseline["valid_rows"] <= 0:
                logger.debug(
                    "[drafter raw topk check] no valid raw ids item_idx=%s rows=%s target_vocab=%s "
                    "raw_shape=%s mapped_vocab=%s",
                    item_idx,
                    baseline["rows"],
                    baseline["target_vocab"],
                    tuple(raw_target_logprobs.shape),
                    baseline["mapped_vocab"],
                )
                _RAW_TOPK_DEBUG_LOG_COUNT += 1
                return
            logger.debug(
                "[drafter raw topk check] source=%s item_idx=%s rows=%s valid_rows=%s top1_match=%.6f "
                "valid_ratio=%.6f logprob_abs_diff_mean=%.6g raw_topk=%s mapped_vocab=%s sglang_attach=%s",
                item.get("hidden_target_logprobs_source"),
                item_idx,
                baseline["rows"],
                baseline["valid_rows"],
                baseline.get("top1_match", 0.0),
                baseline["valid_ratio"],
                baseline.get("logprob_abs_diff_mean", float("nan")),
                int(raw_target_logprobs.size(1)),
                baseline["mapped_vocab"],
                item.get("hidden_raw_topk_logprob_check"),
            )
            shift_results = []
            for shift in (-2, -1, 0, 1, 2):
                # shift means raw_index = hidden_index + shift.
                hidden_start = max(0, -shift)
                raw_start = max(0, shift)
                result = _evaluate_shift(hidden_start, raw_start)
                if result is None:
                    continue
                result["shift"] = shift
                shift_results.append(result)
            if shift_results:
                best = max(
                    shift_results,
                    key=lambda x: (
                        x.get("top1_match", -1.0),
                        -x.get("logprob_abs_diff_mean", float("inf")),
                        x.get("valid_rows", 0),
                    ),
                )
                logger.debug(
                    "[drafter raw topk shift check] item_idx=%s shift_means='raw_index=hidden_index+shift' "
                    "shifts=%s best=%s sglang_attach=%s",
                    item_idx,
                    shift_results,
                    best,
                    item.get("hidden_raw_topk_logprob_check"),
                )
            _RAW_TOPK_DEBUG_LOG_COUNT += 1
    except Exception as exc:  # noqa: BLE001
        logger.debug("[drafter raw topk check] failed: %s", exc)


def _masked_soft_cross_entropy(
    logits: torch.Tensor,
    target_p: torch.Tensor,
    position_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        logits.device.type == "npu"
        and torch.is_grad_enabled()
        and logits.requires_grad
        and not target_p.requires_grad
        and logits.shape == target_p.shape
        and logits.shape[:-1] == position_mask.shape
        and logits.is_contiguous()
        and target_p.is_contiguous()
        and position_mask.numel() > EAGLE_SOFT_CE_BLOCK_ROWS
    ):
        loss, valid = BlockwiseSoftCrossEntropy.apply(
            logits.flatten(0, -2), target_p.flatten(0, -2), position_mask.flatten()
        )
        return loss.reshape_as(position_mask), valid.reshape_as(position_mask)

    logits = logits.float()
    target_p = target_p.float()
    finite_logits = torch.isfinite(logits).all(dim=-1)
    finite_target = torch.isfinite(target_p).all(dim=-1) & (target_p.sum(dim=-1) > 0)
    valid_position = (position_mask > 0) & finite_logits & finite_target

    # Invalid rows already contribute zero to the loss. Mask both inputs before
    # log_softmax so NaN/Inf rows cannot leak into backward. A scalar fill avoids
    # allocating a full vocabulary-sized zero tensor.
    valid_rows = valid_position.unsqueeze(-1)
    safe_logits = torch.where(valid_rows, logits, 0.0)
    safe_target = torch.where(valid_rows, target_p, 0.0)

    log_probs = F.log_softmax(safe_logits, dim=-1)
    per_token_ploss = -(safe_target * log_probs).sum(dim=-1)
    per_token_ploss = torch.where(valid_position, per_token_ploss, 0.0)
    return per_token_ploss, valid_position


def _pad_topk_logprobs_for_future_shift(
    target_topk_logprobs: torch.Tensor, length: int
) -> torch.Tensor:
    if length <= 0:
        return target_topk_logprobs

    pad_shape = list(target_topk_logprobs.shape)
    pad_shape[1] = length
    pad = torch.empty(
        pad_shape,
        dtype=target_topk_logprobs.dtype,
        device=target_topk_logprobs.device,
    )
    pad[..., 0] = float("-inf")
    pad[..., 1] = -1
    if target_topk_logprobs.size(-1) > 2:
        pad[..., 2:] = 0
    return torch.cat([target_topk_logprobs, pad], dim=1)


def _target_topk_to_draft_ids(
    token_ids: torch.Tensor,
    valid: torch.Tensor,
    t2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    t2d = t2d.to(device=token_ids.device, dtype=torch.bool)
    vocab_size = int(t2d.numel())
    if vocab_size <= 0:
        raise ValueError("EAGLE3 target-to-draft vocab mask is empty")

    safe_token_ids = token_ids.clamp(min=0, max=vocab_size - 1)
    in_range = (token_ids >= 0) & (token_ids < vocab_size)
    in_draft_vocab = valid & in_range & t2d[safe_token_ids]

    target_to_draft = torch.cumsum(t2d.to(torch.long), dim=0) - 1
    draft_ids = target_to_draft[safe_token_ids]
    draft_ids = torch.where(in_draft_vocab, draft_ids, torch.zeros_like(draft_ids))
    return draft_ids, in_draft_vocab


def _draft_vocab_accuracy_counts(
    logits: torch.Tensor,
    labels: torch.Tensor,
    t2d: torch.Tensor,
    d2t: torch.Tensor,
    position_mask: torch.Tensor,
    *,
    topk: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count true-token hits, treating labels outside the draft vocab as misses.

    ``logits`` are over the draft vocabulary while ``labels`` are target-vocab
    token IDs. Comparing draft/draft argmax (or target/draft argmax) would count
    an OOV label as correct whenever the draft matches a restricted target
    distribution. Serving semantics require the real token, so map the draft
    prediction through ``d2t`` and reject labels whose ``t2d`` bit is false.
    """

    target_vocab_size = int(t2d.numel())
    safe_labels = labels.clamp(min=0, max=max(target_vocab_size - 1, 0))
    in_vocab = (labels >= 0) & (labels < target_vocab_size) & t2d[safe_labels]
    draft_to_target = torch.arange(
        d2t.numel(), device=logits.device, dtype=torch.long
    ) + d2t.to(logits.device, dtype=torch.long)
    draft_top1 = logits.argmax(dim=-1)
    draft_target_top1 = draft_to_target[draft_top1]
    top1_correct = (
        ((draft_target_top1 == labels) & in_vocab & position_mask).float().sum()
    )
    if topk > 1:
        draft_topk = logits.topk(min(int(topk), logits.size(-1)), dim=-1).indices
        draft_target_topk = draft_to_target[draft_topk]
        topk_correct = (
            (
                (
                    (draft_target_topk == labels.unsqueeze(-1)) & in_vocab.unsqueeze(-1)
                ).any(dim=-1)
                & position_mask
            )
            .float()
            .sum()
        )
    else:
        topk_correct = top1_correct
    return top1_correct, topk_correct


def _sparse_restricted_topk_cross_entropy(
    logits: torch.Tensor,
    target_topk_logprobs: torch.Tensor,
    t2d: torch.Tensor,
    position_mask: torch.Tensor,
    min_intersection: int = 1,
    min_hit_mass: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    if target_topk_logprobs.dim() != 4 or target_topk_logprobs.size(-1) < 2:
        raise ValueError(
            "target_topk_logprobs must have shape [batch, seq, topk, 2+] for sparse restricted CE, "
            f"but got shape={tuple(target_topk_logprobs.shape)}"
        )

    logits = logits.float()
    logprobs = target_topk_logprobs[..., 0].float()
    token_ids = target_topk_logprobs[..., 1].long()
    valid_topk = torch.isfinite(logprobs)
    draft_ids, in_draft_vocab = _target_topk_to_draft_ids(token_ids, valid_topk, t2d)

    finite_logits = torch.isfinite(logits).all(dim=-1)
    intersection_count = in_draft_vocab.sum(dim=-1)
    hit_mass = torch.where(
        in_draft_vocab,
        logprobs.exp(),
        torch.zeros_like(logprobs, dtype=torch.float32),
    ).sum(dim=-1)
    valid_position = (
        (position_mask > 0)
        & finite_logits
        & (intersection_count >= int(min_intersection))
    )
    if min_hit_mass is not None:
        valid_position = valid_position & (hit_mass >= float(min_hit_mass))

    safe_logits = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
    student_log_probs = F.log_softmax(safe_logits, dim=-1)
    gathered_student_log_probs = torch.gather(
        student_log_probs, dim=-1, index=draft_ids.clamp_min(0)
    )

    teacher_weights = torch.where(
        in_draft_vocab,
        logprobs.exp()
        / hit_mass.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1),
        torch.zeros_like(logprobs, dtype=torch.float32),
    )
    teacher_weights = torch.where(
        valid_position.unsqueeze(-1),
        teacher_weights,
        torch.zeros_like(teacher_weights),
    )
    per_token_ploss = -(teacher_weights * gathered_student_log_probs).sum(dim=-1)
    per_token_ploss = torch.where(
        valid_position, per_token_ploss, torch.zeros_like(per_token_ploss)
    )

    masked_teacher_logprobs = torch.where(
        in_draft_vocab,
        logprobs,
        torch.full_like(logprobs, float("-inf")),
    )
    best_sparse_idx = masked_teacher_logprobs.argmax(dim=-1, keepdim=True)
    target_top1 = torch.gather(draft_ids, dim=-1, index=best_sparse_idx).squeeze(-1)

    stats = {
        "base_tokens": (position_mask > 0).float().sum(),
        "valid_tokens": valid_position.float().sum(),
        "intersection_sum": torch.where(
            position_mask > 0,
            intersection_count.float(),
            torch.zeros_like(intersection_count, dtype=torch.float32),
        ).sum(),
        "hit_mass_sum": torch.where(
            position_mask > 0,
            hit_mass.float(),
            torch.zeros_like(hit_mass, dtype=torch.float32),
        ).sum(),
    }
    return per_token_ploss, valid_position, target_top1, stats


def _log_topk_draft_vocab_coverage(
    target_topk_logprobs: torch.Tensor,
    t2d: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
) -> None:
    if (
        not isinstance(target_topk_logprobs, torch.Tensor)
        or target_topk_logprobs.dim() != 3
        or target_topk_logprobs.size(-1) < 2
        or target_topk_logprobs.numel() == 0
    ):
        return

    with torch.no_grad():
        device = target_topk_logprobs.device
        t2d = t2d.to(device=device, dtype=torch.bool)
        vocab_size = int(t2d.numel())
        if vocab_size <= 0:
            return

        logprobs = target_topk_logprobs[..., 0].detach().float()
        token_ids = target_topk_logprobs[..., 1].detach().long()
        in_range = (token_ids >= 0) & (token_ids < vocab_size)
        valid = torch.isfinite(logprobs) & in_range
        safe_token_ids = token_ids.clamp(min=0, max=vocab_size - 1)
        in_draft_vocab = valid & t2d[safe_token_ids]

        valid_count = valid.sum(dim=-1)
        hit_count = in_draft_vocab.sum(dim=-1)
        topk_mass = torch.where(valid, logprobs.exp(), torch.zeros_like(logprobs)).sum(
            dim=-1
        )
        hit_mass = torch.where(
            in_draft_vocab, logprobs.exp(), torch.zeros_like(logprobs)
        ).sum(dim=-1)
        active_rows = valid_count > 0

        if loss_mask is not None:
            flat_loss_mask = loss_mask.detach().to(device=device).reshape(-1)
            common_rows = min(active_rows.numel(), flat_loss_mask.numel())
            if common_rows <= 0:
                return
            active_rows = active_rows[:common_rows] & (flat_loss_mask[:common_rows] > 0)
            valid_count = valid_count[:common_rows]
            hit_count = hit_count[:common_rows]
            topk_mass = topk_mass[:common_rows]
            hit_mass = hit_mass[:common_rows]
            in_draft_vocab = in_draft_vocab[:common_rows]
            valid = valid[:common_rows]

        if not active_rows.any():
            return

        active_valid_count = valid_count[active_rows].float()
        active_hit_count = hit_count[active_rows].float()
        active_topk_mass = topk_mass[active_rows].float()
        active_hit_mass = hit_mass[active_rows].float()
        hit_ratio = active_hit_count / active_valid_count.clamp_min(1)
        hit_mass_ratio = active_hit_mass / active_topk_mass.clamp_min(
            torch.finfo(torch.float32).tiny
        )
        top1_in_draft = in_draft_vocab[:, 0] & valid[:, 0]
        top1_valid_rows = active_rows & valid[:, 0]
        top1_in_draft_ratio = (
            top1_in_draft[top1_valid_rows].float().mean()
            if top1_valid_rows.any()
            else torch.tensor(0.0, device=device)
        )

        logger.debug(
            "[drafter logits coverage] rows=%s active_rows=%s target_vocab=%s draft_vocab=%s "
            "topk_mean=%.2f hit_tokens_mean=%.2f hit_ratio_mean=%.6f "
            "hit_mass_mean=%.6f hit_mass_p50=%.6f hit_mass_p5=%.6f "
            "hit_mass_ratio_mean=%.6f top1_in_draft=%.6f rows_no_hit=%s",
            int(valid_count.numel()),
            int(active_rows.sum().detach().cpu().item()),
            vocab_size,
            int(t2d.sum().detach().cpu().item()),
            float(active_valid_count.mean().detach().cpu().item()),
            float(active_hit_count.mean().detach().cpu().item()),
            float(hit_ratio.mean().detach().cpu().item()),
            float(active_hit_mass.mean().detach().cpu().item()),
            float(torch.quantile(active_hit_mass, 0.50).detach().cpu().item()),
            float(torch.quantile(active_hit_mass, 0.05).detach().cpu().item()),
            float(hit_mass_ratio.mean().detach().cpu().item()),
            float(top1_in_draft_ratio.detach().cpu().item()),
            int((active_hit_count <= 0).sum().detach().cpu().item()),
        )


def _build_topk_draft_vocab_coverage_mask(
    target_topk_logprobs: torch.Tensor,
    t2d: torch.Tensor,
    min_hit_mass_ratio: float | None = None,
    require_top1: bool = False,
) -> torch.Tensor | None:
    if min_hit_mass_ratio is None and not require_top1:
        return None
    if (
        not isinstance(target_topk_logprobs, torch.Tensor)
        or target_topk_logprobs.dim() != 3
        or target_topk_logprobs.size(-1) < 2
        or target_topk_logprobs.numel() == 0
    ):
        return None

    with torch.no_grad():
        device = target_topk_logprobs.device
        t2d = t2d.to(device=device, dtype=torch.bool)
        vocab_size = int(t2d.numel())
        if vocab_size <= 0:
            return None

        logprobs = target_topk_logprobs[..., 0].detach().float()
        token_ids = target_topk_logprobs[..., 1].detach().long()
        in_range = (token_ids >= 0) & (token_ids < vocab_size)
        valid = torch.isfinite(logprobs) & in_range
        safe_token_ids = token_ids.clamp(min=0, max=vocab_size - 1)
        in_draft_vocab = valid & t2d[safe_token_ids]

        valid_count = valid.sum(dim=-1)
        topk_mass = torch.where(valid, logprobs.exp(), torch.zeros_like(logprobs)).sum(
            dim=-1
        )
        hit_mass = torch.where(
            in_draft_vocab, logprobs.exp(), torch.zeros_like(logprobs)
        ).sum(dim=-1)
        keep_mask = valid_count > 0

        if min_hit_mass_ratio is not None:
            hit_mass_ratio = hit_mass / topk_mass.clamp_min(
                torch.finfo(torch.float32).tiny
            )
            keep_mask = keep_mask & (hit_mass_ratio >= float(min_hit_mass_ratio))
        if require_top1:
            keep_mask = keep_mask & in_draft_vocab[:, 0]

        total_rows = int(keep_mask.numel())
        kept_rows = int(keep_mask.sum().detach().cpu().item())
        logger.debug(
            "[drafter logits coverage mask] rows=%s kept=%s dropped=%s min_hit_mass_ratio=%s require_top1=%s",
            total_rows,
            kept_rows,
            total_rows - kept_rows,
            min_hit_mass_ratio,
            require_top1,
        )
        return keep_mask.to(dtype=torch.float32).unsqueeze(0)


def _apply_coverage_mask_to_loss_mask(
    loss_mask: torch.Tensor, coverage_mask: torch.Tensor | None
) -> torch.Tensor:
    if coverage_mask is None:
        return loss_mask

    coverage_mask = coverage_mask.to(device=loss_mask.device, dtype=loss_mask.dtype)
    common_rows = min(loss_mask.size(-1), coverage_mask.size(-1))
    if common_rows <= 0:
        return loss_mask

    masked_loss_mask = loss_mask.clone()
    masked_loss_mask[..., :common_rows] = (
        masked_loss_mask[..., :common_rows] * coverage_mask[..., :common_rows]
    )
    return masked_loss_mask


class Eagle3TrainerBackend:
    # Hot-publish contract: which target-seeded drafter tensors this backend owns
    # and therefore has to ship to the rollout engine. The EAGLE-3 draft has its
    # own lm_head over the draft vocabulary, but seeds the embedding from the
    # target and freezes it.
    trains_draft_lm_head = True
    trains_draft_embeddings = False

    def __init__(self, config, target_model_config):
        self.config = config
        self.target_model_config = target_model_config
        self.criterion = SmoothL1Loss(reduction="none")
        self.target_model: Any = None
        self.vocab_size: Optional[int] = None
        self._target_token_to_draft_index: Optional[torch.Tensor] = None
        self._draft_vocab_is_identity: Optional[bool] = None
        self._draft_vocab_size: Optional[int] = None

    @property
    def model_type(self):
        return "eagle3"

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
            raise ValueError("Cannot resolve target HF config for EAGLE3 drafter")
        return AutoConfig.from_pretrained(
            config_path,
            trust_remote_code=bool(
                getattr(self.target_model_config, "trust_remote_code", False)
            ),
        )

    def build_model(self):
        """build eagle3 draft model"""
        logger.debug(
            f"Initializing Eagle3 model with type: {getattr(self.target_model_config, 'model_type', None)}"
        )
        spec_model_path = self.config.rollout.drafter.model_path
        config_path = os.path.join(spec_model_path, "config.json")
        target_hf_config = self._get_target_hf_config()
        training_cfg = self.config.rollout.drafter.training

        # 1. Load config
        if os.path.exists(config_path):
            drafter_config = AutoDraftModelConfig.from_file(config_path)
        else:
            drafter_config = eagle3_draft_config_from_target(
                target_hf_config,
                training_cfg.get("eagle3_target_layer_ids"),
            )
            drafter_config.dtype = torch.bfloat16

        if not hasattr(drafter_config, "pretraining_tp"):
            drafter_config.pretraining_tp = 1
        if not hasattr(drafter_config, "draft_vocab_size"):
            drafter_config.draft_vocab_size = drafter_config.vocab_size
        if not hasattr(drafter_config, "target_hidden_size"):
            drafter_config.target_hidden_size = target_hf_config.hidden_size
        requested_attention_backend = str(
            training_cfg.get("eagle3_attention_backend", "auto")
        )
        ttt_length = int(training_cfg.get("ttt_length", 1))
        validate_eagle3_attention_backend_ttt(requested_attention_backend, ttt_length)
        drafter_config.attention_backend = requested_attention_backend

        self.vocab_size = drafter_config.vocab_size

        factory_cls = AutoEagle3DraftModel

        drafter_module = factory_cls.from_config(drafter_config)
        checkpoint_has_vocab_mapping = False

        # Initialize model
        if spec_model_path and os.path.exists(spec_model_path):
            log_drafter_checkpoint_step(
                logger, spec_model_path, action="Loading EAGLE3 drafter weights"
            )
            loaded = factory_cls.from_pretrained(
                spec_model_path,
                config=drafter_config,
                output_loading_info=True,
            )
            if isinstance(loaded, tuple):
                drafter_module, loading_info = loaded
                missing_keys = set(loading_info.get("missing_keys", []))
                checkpoint_has_vocab_mapping = not {"t2d", "d2t"}.intersection(
                    missing_keys
                )
            else:
                drafter_module = loaded
                checkpoint_has_vocab_mapping = self._has_valid_vocab_mapping(
                    drafter_module
                )

        # Reuse the target model embedding and lm_head
        reset_rope_buffers = getattr(drafter_module, "reset_rope_buffers", None)
        if callable(reset_rope_buffers):
            reset_count = reset_rope_buffers(dtype=torch.float32)
            if reset_count:
                logger.debug(
                    "Reset %s EAGLE3 rotary embedding buffers after checkpoint load",
                    reset_count,
                )

        target_model_path = self.config.model.path

        drafter_module.load_embedding(target_model_path)
        drafter_module.freeze_embedding()

        if drafter_module.draft_vocab_size != drafter_module.vocab_size:
            if checkpoint_has_vocab_mapping and self._has_valid_vocab_mapping(
                drafter_module
            ):
                logger.debug("Using EAGLE3 vocab mapping loaded from draft checkpoint")
            else:
                raise ValueError(
                    "EAGLE3 draft_vocab_size differs from target vocab_size, but the draft checkpoint "
                    "does not provide valid t2d/d2t vocab mapping buffers"
                )
        self._validate_vocab_mapping(drafter_module)
        t2d = drafter_module.t2d.to(dtype=torch.bool)
        self._draft_vocab_size = int(drafter_module.draft_vocab_size)
        self._draft_vocab_is_identity = (
            drafter_module.draft_vocab_size == drafter_module.vocab_size
        )
        target_token_to_draft_index = torch.cumsum(t2d.to(dtype=torch.long), dim=0) - 1
        target_token_to_draft_index = torch.where(
            t2d,
            target_token_to_draft_index,
            torch.full_like(target_token_to_draft_index, -1),
        )
        self._target_token_to_draft_index = target_token_to_draft_index.detach().to(
            "cpu"
        )

        use_logits = training_cfg.get("use_logits", False)
        if not use_logits:
            target_device = (
                torch.device(f"{device_name}:{get_device_id()}")
                if device_name != "cpu"
                else torch.device("cpu")
            )
            self.target_model = self._build_target_model(
                target_model_path, target_hf_config
            )
            if (
                not self._draft_vocab_is_identity
                and training_cfg.get("mode") == "offline"
                and isinstance(self.target_model, TargetHead)
                and self.target_model.fc.out_features == t2d.numel()
                and not _last_hidden_logprob_check_enabled()
            ):
                # Match the original target_scores[..., t2d] column order.
                self.target_model.restrict_vocab(t2d)
            self.target_model = self.target_model.to(target_device).eval()
            for param in self.target_model.parameters():
                param.requires_grad_(False)

        return drafter_module, drafter_config

    def _has_valid_vocab_mapping(self, drafter_module) -> bool:
        try:
            self._validate_vocab_mapping(drafter_module)
            return True
        except (AttributeError, ValueError):
            return False

    def _validate_vocab_mapping(self, drafter_module) -> None:
        # Subclasses share this validator, so name the algorithm that actually
        # failed instead of always blaming EAGLE3.
        label = str(self.model_type).upper()
        if not hasattr(drafter_module, "t2d") or not hasattr(drafter_module, "d2t"):
            raise AttributeError(
                f"{label} draft model does not have t2d/d2t vocab mapping buffers"
            )

        if drafter_module.t2d.numel() != drafter_module.vocab_size:
            raise ValueError(
                f"{label} t2d shape mismatch: expected {drafter_module.vocab_size}, "
                f"got {drafter_module.t2d.numel()}"
            )
        if drafter_module.d2t.numel() != drafter_module.draft_vocab_size:
            raise ValueError(
                f"{label} d2t shape mismatch: expected {drafter_module.draft_vocab_size}, "
                f"got {drafter_module.d2t.numel()}"
            )

        selected_vocab_size = int(drafter_module.t2d.sum().item())
        if selected_vocab_size != drafter_module.draft_vocab_size:
            raise ValueError(
                f"{label} vocab mapping selects {selected_vocab_size} tokens, "
                f"but draft_vocab_size is {drafter_module.draft_vocab_size}"
            )

    def _build_target_model(self, target_model_path: str, target_hf_config=None):
        """
        Build the target head. Prefer the synced lightweight lm_head when available;
        otherwise load the target head from the target checkpoint.
        """
        synced_shape = getattr(self, "_initial_target_lm_head_shape", None)
        if synced_shape is not None and len(synced_shape) == 2:
            vocab_size, hidden_size = int(synced_shape[0]), int(synced_shape[1])
            expected_hidden = getattr(target_hf_config, "hidden_size", hidden_size)
            if int(expected_hidden) != hidden_size:
                raise ValueError(
                    "Synced target lm_head hidden size mismatch: "
                    f"synced={hidden_size}, target_config={expected_hidden}"
                )
            logger.debug(
                "[drafter target lm_head] build synced target head shape=(%s, %s) without loading full checkpoint",
                vocab_size,
                hidden_size,
            )
            return self._maybe_build_vllm_target_head(
                _SyncedTargetHead(hidden_size=hidden_size, vocab_size=vocab_size),
                target_model_path,
            )

        target_head = TargetHead.from_pretrained(
            model_path=target_model_path,
        )

        return self._maybe_build_vllm_target_head(target_head, target_model_path)

    def _maybe_build_vllm_target_head(self, head, target_model_path):
        training = self.config.rollout.drafter.training
        if (
            self.model_type != "eagle3"
            or training.get("mode") != "offline"
            or training.get("feature_store", {}).get("type")
            not in {"tq", "ray_reference"}
            or training.get("use_logits", False)
            or training.get("transfer_queue", {})
            .get("expected_feature", {})
            .get("payload_kind")
            != "vllm_reference"
        ):
            return head
        from verl_speco.trainer.target_feature_replay import load_vllm_final_norm

        norm = load_vllm_final_norm(
            target_model_path,
            dtype=torch.bfloat16,
            trust_remote_code=bool(self.config.model.get("trust_remote_code", False)),
        )
        clip = training.get("hidden_state_clip_value", 1.0e4)
        return _Eagle3VllmTargetHead(
            head, norm, float(clip) if clip is not None and float(clip) > 0 else None
        )

    def preprocess_individual_items(self, items, device, model_config):
        """
        Process one sample: crop the window, build masks, and keep dimensions aligned.
        """
        res = {
            "ids": [],
            "h_states": [],
            "masks": [],
            "hidden_positions": [],
            "position_ids": [],
            "last_h_states": [],
            "target_logprobs": [],
            "target_logz": [],
        }
        pad_id = int(getattr(model_config, "pad_token_id", 0) or 0)
        h_dim = getattr(model_config, "target_hidden_size", model_config.hidden_size)
        num_aux_hidden_states = resolve_eagle3_num_aux_hidden_states(model_config)
        aux_hidden_size = num_aux_hidden_states * h_dim
        use_logits = bool(self.config.rollout.drafter.training.get("use_logits", False))

        for item_idx, item in enumerate(items):
            layout = item.get("hidden_states_layout")
            if layout == "dflash_aux":
                raise ValueError(
                    "EAGLE3 received hidden_states_layout='dflash_aux'. "
                    "DFlash aux hidden states must not be routed into EAGLE3 training."
                )
            # 1. 鎼繍鍒癎PU
            # 1. Move tensors to the target device
            ids = item["input_ids"].to(device, non_blocking=True)

            raw_h = item["hidden_states"]

            if isinstance(raw_h, (list, tuple)):
                # Concatenate hidden states from multiple layers
                full_h = torch.cat(raw_h, dim=-1).to(device, dtype=torch.bfloat16)
            else:
                full_h = raw_h.to(device, dtype=torch.bfloat16)

            min_hidden_size = aux_hidden_size if use_logits else aux_hidden_size + h_dim
            if full_h.size(-1) < min_hidden_size:
                raise ValueError(
                    f"EAGLE3 expected at least {min_hidden_size} hidden dims "
                    f"({num_aux_hidden_states} aux layers"
                    f"{'' if use_logits else ' plus final last_hidden'} of size {h_dim}), got {full_h.size(-1)}"
                )
            if not use_logits:
                _log_eagle3_hidden_block_check(full_h, h_dim, item_idx, item)

            h_states = full_h[:, :aux_hidden_size]
            if not use_logits:
                last_h_states = full_h[:, aux_hidden_size : aux_hidden_size + h_dim]
                _log_eagle3_raw_topk_check(
                    last_h_states,
                    getattr(self, "target_model", None),
                    item_idx,
                    item,
                    target_token_to_local=getattr(
                        self, "_target_token_to_draft_index", None
                    ),
                )

            # Compute loss_mask if not present (for DataBuffer items)
            full_len = ids.size(0)
            if "loss_mask" not in item:
                item_loss_mask = torch.zeros_like(ids, dtype=torch.float32)
                if "prompts" in item and "responses" in item:
                    prompt_len = item["prompts"].size(0)
                    response_len = item["responses"].size(0)
                    for j in range(response_len):
                        token_idx = prompt_len + j
                        if token_idx < full_len and item["responses"][j] != pad_id:
                            item_loss_mask[token_idx] = 1.0
                elif "responses" in item:
                    response_start = full_len - item["responses"].size(0)
                    response_mask = (item["responses"] != pad_id).float()
                    item_loss_mask[response_start:] = response_mask
                else:
                    # If no response info, assume all tokens are valid
                    item_loss_mask[:] = 1.0
            else:
                item_loss_mask = item["loss_mask"].to(
                    device, dtype=torch.float32, non_blocking=True
                )
            item_hidden_positions = item.get("hidden_positions")
            if item_hidden_positions is not None:
                item_hidden_positions = item_hidden_positions.to(
                    device, dtype=torch.long, non_blocking=True
                )
            item_position_ids = item.get("position_ids")
            if item_position_ids is None:
                if item_hidden_positions is not None:
                    item_position_ids = item_hidden_positions + 1
                else:
                    item_position_ids = torch.arange(
                        full_len, device=device, dtype=torch.long
                    )
            else:
                item_position_ids = item_position_ids.to(
                    device, dtype=torch.long, non_blocking=True
                )

            start = 0
            end = full_len
            res["ids"].append(ids[start:end])
            res["h_states"].append(h_states[start:end])
            res["hidden_positions"].append(
                item_hidden_positions[start:end]
                if item_hidden_positions is not None
                else None
            )
            res["position_ids"].append(item_position_ids[start:end])
            if not use_logits:
                res["last_h_states"].append(last_h_states[start:end])
                target_logz_item = item.get("target_logz")
                res["target_logz"].append(
                    target_logz_item.to(device, dtype=torch.float32, non_blocking=True)[
                        start:end
                    ]
                    if torch.is_tensor(target_logz_item)
                    else None
                )
            res["masks"].append(item_loss_mask[start:end])
            target_logprobs_item = None
            if use_logits and item.get("target_logprobs") is not None:
                target_end = max(start, end - 1)
                target_logprobs_item = item["target_logprobs"].to(
                    device, dtype=torch.float32
                )[start:target_end]
            res["target_logprobs"].append(target_logprobs_item)

        return res

    def compute_loss(self, model, batch, _current_pad_size):
        """
        Compute Eagle3 multi-step prediction losses
        """
        input_ids = batch["input_ids"]
        hidden_states = batch["hidden_states"]
        last_hidden_states = batch.get("last_hidden_states", None)
        target_logz = batch.get("target_logz", None)
        if batch.get("last_hidden_state_norm") not in {
            None,
            "target_final_norm",
            "raw_target_residual",
        }:
            raise ValueError("Unknown EAGLE3 final hidden state")
        raw_target_hidden = batch.get("last_hidden_state_norm") == "raw_target_residual"
        if raw_target_hidden:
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
                or not isinstance(self.target_model, _Eagle3VllmTargetHead)
            ):
                raise ValueError(
                    "Raw EAGLE3 targets are restricted to standalone vLLM file input"
                )
        attention_mask = batch["attention_mask"]
        loss_mask = batch["loss_mask"]
        position_ids = batch["position_ids"]
        use_logits = self.config.rollout.drafter.training.use_logits
        use_sparse_restricted_ce = bool(use_logits)
        ce_loss_alpha = float(
            self.config.rollout.drafter.training.get("eagle3_ce_loss_alpha", 1.0)
        )
        lk_loss_alpha = float(
            self.config.rollout.drafter.training.get("eagle3_lk_loss_alpha", 0.0)
        )
        lk_loss_type = str(
            self.config.rollout.drafter.training.get("eagle3_lk_loss_type", "alpha")
        ).lower()
        if lk_loss_type not in {"alpha", "adaptive_hybrid", "neg_log_overlap"}:
            raise ValueError(
                "eagle3_lk_loss_type must be 'alpha', 'adaptive_hybrid' or "
                f"'neg_log_overlap', got {lk_loss_type!r}"
            )
        lk_hybrid_eta = float(
            self.config.rollout.drafter.training.get("eagle3_lk_hybrid_eta", 3.0)
        )
        if not math.isfinite(lk_hybrid_eta) or lk_hybrid_eta < 0:
            raise ValueError(
                "eagle3_lk_hybrid_eta must be finite and non-negative, "
                f"got {lk_hybrid_eta!r}"
            )
        lk_temperature = float(
            self.config.rollout.drafter.training.get("lk_temperature", 1.0)
        )
        if not math.isfinite(lk_temperature) or lk_temperature <= 0:
            raise ValueError(
                f"lk_temperature must be finite and positive, got {lk_temperature!r}"
            )
        if use_sparse_restricted_ce and lk_loss_alpha > 0:
            raise ValueError("EAGLE3 LK loss requires use_logits=False")
        if lk_loss_alpha > 0 and not torch.is_tensor(target_logz):
            raise ValueError(
                "EAGLE3 LK loss requires actor-side target_logz collected from "
                "the old-logprob forward"
            )
        logits_sparse_min_intersection = int(
            self.config.rollout.drafter.training.get(
                "logits_sparse_min_intersection", 1
            )
        )
        logits_sparse_min_mass = self.config.rollout.drafter.training.get(
            "logits_sparse_min_mass", None
        )
        logits_coverage_mask_min_ratio = self.config.rollout.drafter.training.get(
            "logits_coverage_mask_min_ratio", None
        )
        logits_coverage_mask_require_top1 = bool(
            self.config.rollout.drafter.training.get(
                "logits_coverage_mask_require_top1", False
            )
        )
        ttt_length = int(self.config.rollout.drafter.training.get("ttt_length", 1))
        if ttt_length < 1:
            raise ValueError(f"EAGLE3 ttt_length must be >= 1, got {ttt_length}")
        diagnostics_enabled = logger.isEnabledFor(logging.DEBUG)
        draft_model = model.module if hasattr(model, "module") else model

        # Forward pass
        outputs = model(
            input_ids=input_ids,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            position_ids=position_ids,
            ttt_length=ttt_length,
        )

        all_step_logits = outputs["logits"]
        all_step_position_mask = outputs["position_masks"]
        target_scores = None
        target_topk_logprobs_for_loss = None
        metric_input_ids = input_ids

        # Gather outputs if using Ulysses SP
        if getattr(self, "use_ulysses_sp", False):
            from verl.utils.ulysses import gather_outputs_and_unpad

            all_step_logits = [
                gather_outputs_and_unpad(
                    logits.squeeze(0),
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=_current_pad_size,
                ).unsqueeze(0)
                for logits in all_step_logits
            ]

            all_step_position_mask = [
                gather_outputs_and_unpad(
                    m.squeeze(0),
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=_current_pad_size,
                ).unsqueeze(0)
                for m in all_step_position_mask
            ]

            if diagnostics_enabled:
                metric_input_ids = gather_outputs_and_unpad(
                    input_ids.squeeze(0),
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=_current_pad_size,
                ).unsqueeze(0)

            loss_mask = gather_outputs_and_unpad(
                loss_mask.squeeze(0),
                gather_dim=0,
                unpad_dim=0,
                padding_size=_current_pad_size,
            ).unsqueeze(0)

            if use_logits:
                target_topk_logprobs = gather_outputs_and_unpad(
                    batch["target_logprobs"].squeeze(0),
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=_current_pad_size,
                ).unsqueeze(0)
                _log_topk_draft_vocab_coverage(
                    target_topk_logprobs.squeeze(0),
                    draft_model.t2d,
                    loss_mask.squeeze(0),
                )
                coverage_mask = _build_topk_draft_vocab_coverage_mask(
                    target_topk_logprobs.squeeze(0),
                    draft_model.t2d,
                    min_hit_mass_ratio=logits_coverage_mask_min_ratio,
                    require_top1=logits_coverage_mask_require_top1,
                )
                loss_mask = _apply_coverage_mask_to_loss_mask(loss_mask, coverage_mask)
                target_topk_logprobs_for_loss = target_topk_logprobs
            else:
                if last_hidden_states is None:
                    raise ValueError(
                        "last_hidden_states is required when use_logits=False"
                    )
                last_hidden_states = gather_outputs_and_unpad(
                    last_hidden_states.squeeze(0),
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=_current_pad_size,
                ).unsqueeze(0)
                if torch.is_tensor(target_logz):
                    target_logz = gather_outputs_and_unpad(
                        target_logz.squeeze(0),
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=_current_pad_size,
                    ).unsqueeze(0)
                with torch.no_grad():
                    if raw_target_hidden:
                        target_scores, bad_target_rows = self.target_model(
                            last_hidden_states,
                            hidden_is_raw=True,
                            hidden_source=batch["hidden_source"],
                        )
                        loss_mask = loss_mask.masked_fill(bad_target_rows, 0.0)
                    else:
                        target_scores = self.target_model(last_hidden_states)
        else:
            all_step_logits = all_step_logits
            all_step_position_mask = all_step_position_mask
            loss_mask = loss_mask
            if use_logits:
                target_topk_logprobs = batch["target_logprobs"]
                _log_topk_draft_vocab_coverage(
                    target_topk_logprobs.squeeze(0),
                    draft_model.t2d,
                    loss_mask.squeeze(0),
                )
                coverage_mask = _build_topk_draft_vocab_coverage_mask(
                    target_topk_logprobs.squeeze(0),
                    draft_model.t2d,
                    min_hit_mass_ratio=logits_coverage_mask_min_ratio,
                    require_top1=logits_coverage_mask_require_top1,
                )
                loss_mask = _apply_coverage_mask_to_loss_mask(loss_mask, coverage_mask)
                target_topk_logprobs_for_loss = target_topk_logprobs
            else:
                if last_hidden_states is None:
                    raise ValueError(
                        "last_hidden_states is required when use_logits=False"
                    )
                with torch.no_grad():
                    if raw_target_hidden:
                        target_scores, bad_target_rows = self.target_model(
                            last_hidden_states,
                            hidden_is_raw=True,
                            hidden_source=batch["hidden_source"],
                        )
                        loss_mask = loss_mask.masked_fill(bad_target_rows, 0.0)
                    else:
                        target_scores = self.target_model(last_hidden_states)

        length = len(all_step_logits)
        if length == 0:
            return {
                "total_local_vloss": torch.tensor(0.0, device=input_ids.device),
                "total_local_ploss": torch.tensor(0.0, device=input_ids.device),
                "local_num_tokens": torch.tensor(0.0, device=input_ids.device),
                "v_weight": 0.0,
                "p_weight": 0.0,
            }
        # With Ulysses SP, logits and masks are gathered back to full sequence
        # length above, so metric_input_ids is gathered too. Use the actual
        # logits length for target/mask/label alignment.
        seq_length = all_step_logits[0].shape[1]
        target_device = all_step_logits[0].device
        if loss_mask.device != target_device:
            loss_mask = loss_mask.to(target_device)
        # TTT step ``idx`` supervises x[p + idx + 2]; the shifted batch stores
        # x[p + 1] at input row p, so label_source[j] = input_ids[j + 1].
        # The label mapping is diagnostics-only; keep the hot path free of the
        # extra gather/index work (and of any dependency on d2t) above DEBUG.
        if diagnostics_enabled:
            label_source = torch.full(
                (metric_input_ids.size(0), seq_length + length),
                -1,
                dtype=torch.long,
                device=target_device,
            )
            available_inputs = min(metric_input_ids.size(1), seq_length + 1)
            if available_inputs > 1:
                label_source[:, : available_inputs - 1] = metric_input_ids[
                    :, 1:available_inputs
                ].to(target_device)
            target_to_draft_mask = draft_model.t2d.to(target_device, dtype=torch.bool)

        target_p_padded = None
        target_lk_p_padded = None
        target_lk_logp_padded = None
        target_position_mask_padded = None
        target_topk_logprobs_padded = None
        sparse_loss_mask_padded = None
        if use_sparse_restricted_ce:
            if target_topk_logprobs_for_loss is None:
                raise ValueError("target_logprobs is required when use_logits=True")
            if target_topk_logprobs_for_loss.device != target_device:
                target_topk_logprobs_for_loss = target_topk_logprobs_for_loss.to(
                    target_device
                )
            target_topk_logprobs_padded = _pad_topk_logprobs_for_future_shift(
                target_topk_logprobs_for_loss,
                length=length,
            )
            sparse_loss_mask_padded = F.pad(
                loss_mask.float(), pad=(0, length), mode="constant", value=0.0
            )
        else:
            if target_scores is None:
                raise ValueError("target_scores is required when use_logits=False")
            if target_scores.device != target_device:
                target_scores = target_scores.to(target_device)
            if torch.is_tensor(target_logz) and target_logz.device != target_device:
                target_logz = target_logz.to(target_device)
            target_p_padded, target_position_mask_padded = (
                self._compute_target_p_padded(
                    target_scores=target_scores,
                    t2d=draft_model.t2d,
                    loss_mask=loss_mask,
                    length=length,
                    allow_inplace=lk_loss_alpha <= 0,
                )
            )
            if lk_loss_alpha > 0:
                if lk_loss_type == "neg_log_overlap":
                    target_lk_logp_padded = self._compute_target_acceptance_logp_padded(
                        target_scores=target_scores,
                        target_logz=cast(torch.Tensor, target_logz),
                        t2d=draft_model.t2d,
                        loss_mask=loss_mask,
                        length=length,
                        temperature=lk_temperature,
                    )
                else:
                    target_lk_p_padded = self._compute_target_acceptance_p_padded(
                        target_scores=target_scores,
                        target_logz=cast(torch.Tensor, target_logz),
                        t2d=draft_model.t2d,
                        loss_mask=loss_mask,
                        length=length,
                        temperature=lk_temperature,
                    )
            # Clean up large tensors to free memory
            del target_scores

        total_local_ploss = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        total_local_tokens = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        quality_top1_correct = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        quality_topk_correct = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        quality_tokens = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)
        quality_topk = min(5, int(all_step_logits[0].size(-1)))
        quality_step_stats = []
        collect_diagnostics = (
            bool(getattr(self, "enable_standalone_training_metrics", False))
            or lk_loss_alpha > 0
        )
        loss_sum_per_position = None
        correct_per_position = None
        count_per_position = None
        if collect_diagnostics:
            loss_sum_per_position = torch.zeros(
                length, device=input_ids.device, dtype=torch.float32
            )
            correct_per_position = torch.zeros(
                length, device=input_ids.device, dtype=torch.float32
            )
            count_per_position = torch.zeros(
                length, device=input_ids.device, dtype=torch.float32
            )
        adaptive_lk_step_stats: list[tuple[int, dict[str, torch.Tensor]]] = []
        lk_metric_sums = (
            {
                key: torch.zeros((), device=input_ids.device, dtype=torch.float32)
                for key in (
                    "lk_loss_sum",
                    "lk_weighted_token_count",
                    "lk_diagnostic_token_count",
                    "lk_acceptance_sum",
                    "lk_kl_weight_sum",
                    "lk_forward_kl_sum",
                    "lk_tv_sum",
                )
            }
            if collect_diagnostics and lk_loss_alpha > 0
            else {}
        )
        adaptive_telemetry_interval = int(
            self.config.rollout.drafter.training.get(
                "eagle3_lk_telemetry_interval_steps", 20
            )
            or 0
        )
        adaptive_call = int(getattr(self, "_adaptive_lk_telemetry_calls", 0)) + 1
        self._adaptive_lk_telemetry_calls = adaptive_call
        log_adaptive_telemetry = adaptive_telemetry_interval > 0 and (
            adaptive_call == 1 or adaptive_call % adaptive_telemetry_interval == 0
        )
        sparse_base_tokens = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        sparse_valid_tokens = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        sparse_intersection_sum = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        sparse_hit_mass_sum = torch.tensor(
            0.0, device=input_ids.device, dtype=torch.float32
        )
        gamma = 0.8
        # The per-step quality stats below are log-only, and every one of them
        # forces a device sync. Collect them only when the log will be emitted,
        # matching how the EAGLE-1/2 backend gates the same diagnostics.

        # Preprocess shifted targets
        for idx in range(length):
            # Slice-align each step with its corresponding future target.
            # target_p shifts forward as idx increases.
            logits = all_step_logits[idx]
            step_position_mask = all_step_position_mask[idx]
            if step_position_mask.dim() == 3:
                step_position_mask = step_position_mask.squeeze(-1)
            if use_sparse_restricted_ce:
                target_position_mask = sparse_loss_mask_padded[
                    :, idx : idx + seq_length
                ]
            else:
                target_position_mask = target_position_mask_padded[
                    :, idx : idx + seq_length
                ]
            if target_position_mask.dim() == 3:
                target_position_mask = target_position_mask.squeeze(-1)
            position_mask = step_position_mask * target_position_mask

            base_valid_position = position_mask > 0
            if use_sparse_restricted_ce:
                target_topk = target_topk_logprobs_padded[
                    :, idx : idx + seq_length, :, :
                ].contiguous()
                per_token_ploss, valid_position, target_top1, sparse_stats = (
                    _sparse_restricted_topk_cross_entropy(
                        logits=logits,
                        target_topk_logprobs=target_topk,
                        t2d=draft_model.t2d,
                        position_mask=position_mask,
                        min_intersection=logits_sparse_min_intersection,
                        min_hit_mass=logits_sparse_min_mass,
                    )
                )
                sparse_base_tokens += sparse_stats["base_tokens"].to(
                    device=input_ids.device
                )
                sparse_valid_tokens += sparse_stats["valid_tokens"].to(
                    device=input_ids.device
                )
                sparse_intersection_sum += sparse_stats["intersection_sum"].to(
                    device=input_ids.device
                )
                sparse_hit_mass_sum += sparse_stats["hit_mass_sum"].to(
                    device=input_ids.device
                )
                per_token_ploss = per_token_ploss * ce_loss_alpha
            else:
                target_p = target_p_padded[:, idx : idx + seq_length, :].contiguous()
                per_token_ce_loss, valid_position = _masked_soft_cross_entropy(
                    logits=logits,
                    target_p=target_p,
                    position_mask=position_mask,
                )
                per_token_ploss = per_token_ce_loss * ce_loss_alpha
                if lk_loss_alpha > 0:
                    if lk_loss_type == "neg_log_overlap":
                        target_lk_logp = target_lk_logp_padded[
                            :, idx : idx + seq_length, :
                        ].contiguous()
                        per_token_lk_loss = negative_log_overlap_loss(
                            F.log_softmax(logits.float() / lk_temperature, dim=-1),
                            target_lk_logp,
                        )
                        per_token_lk_loss = torch.where(
                            valid_position,
                            per_token_lk_loss,
                            torch.zeros_like(per_token_lk_loss),
                        )
                    else:
                        target_lk_p = target_lk_p_padded[
                            :, idx : idx + seq_length, :
                        ].contiguous()
                        draft_lk_p = torch.softmax(
                            logits.float() / lk_temperature, dim=-1
                        )
                        if lk_loss_type == "adaptive_hybrid":
                            target_lk_mass = target_lk_p.sum(dim=-1, keepdim=True)
                            target_kl_p = target_lk_p / target_lk_mass.clamp_min(
                                torch.finfo(torch.float32).tiny
                            )
                            per_token_lk_loss, lk_diagnostics = (
                                adaptive_hybrid_acceptance_loss(
                                    draft_probs=draft_lk_p,
                                    target_acceptance_probs=target_lk_p,
                                    target_kl_probs=target_kl_p,
                                    position_mask=valid_position,
                                    eta=lk_hybrid_eta,
                                )
                            )
                            if log_adaptive_telemetry:
                                adaptive_lk_step_stats.append((idx, lk_diagnostics))
                            if lk_metric_sums:
                                count = valid_position.float().sum().detach()
                                lk_metric_sums["lk_diagnostic_token_count"] += count
                                for key in (
                                    "acceptance",
                                    "kl_weight",
                                    "forward_kl",
                                    "tv",
                                ):
                                    lk_metric_sums[f"lk_{key}_sum"] += (
                                        lk_diagnostics[key].detach() * count
                                    )
                        else:
                            per_token_lk_loss = negative_log_acceptance_loss(
                                draft_lk_p,
                                target_lk_p,
                            )
                            per_token_lk_loss = torch.where(
                                valid_position,
                                per_token_lk_loss,
                                torch.zeros_like(per_token_lk_loss),
                            )
                    if lk_metric_sums:
                        lk_metric_sums["lk_loss_sum"] += (
                            per_token_lk_loss.detach().sum()
                        )
                        lk_metric_sums["lk_weighted_token_count"] += (
                            valid_position.float().sum().detach()
                        )
                    per_token_ploss = per_token_ploss + (
                        per_token_lk_loss * lk_loss_alpha
                    )
            if diagnostics_enabled and (
                base_valid_position.any()
                and not valid_position[base_valid_position].all()
            ):
                dropped_tokens = (base_valid_position & ~valid_position).sum()
                logger.debug(
                    "Dropping %s EAGLE3 target positions with non-finite logits or targets",
                    int(dropped_tokens.detach().cpu().item()),
                )
            with torch.no_grad():
                if diagnostics_enabled and valid_position.any():
                    step_labels = label_source[:, idx : idx + seq_length]
                    step_top1_correct, step_topk_correct = _draft_vocab_accuracy_counts(
                        logits,
                        step_labels,
                        target_to_draft_mask,
                        draft_model.d2t,
                        valid_position,
                        topk=quality_topk,
                    )
                    quality_top1_correct += step_top1_correct
                    quality_topk_correct += step_topk_correct
                    step_tokens = valid_position.float().sum()
                    quality_tokens += step_tokens
                    if collect_diagnostics:
                        correct_per_position[idx] = step_top1_correct
                        count_per_position[idx] = step_tokens
                    quality_step_stats.append(
                        {
                            "step": idx,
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
            step_loss_sum = per_token_ploss.sum()
            if collect_diagnostics:
                loss_sum_per_position[idx] = step_loss_sum

            # Apply EAGLE3 step-wise temporal decay
            total_local_ploss += (gamma**idx) * step_loss_sum
            total_local_tokens += valid_position.float().sum()

        if (
            diagnostics_enabled
            and use_sparse_restricted_ce
            and sparse_base_tokens.detach().float().item() > 0
        ):
            logger.debug(
                "[drafter sparse restricted ce] base_tokens=%s valid_tokens=%s dropped=%s "
                "intersection_mean=%.6f hit_mass_mean=%.6f min_intersection=%s min_hit_mass=%s",
                int(sparse_base_tokens.detach().cpu().item()),
                int(sparse_valid_tokens.detach().cpu().item()),
                int((sparse_base_tokens - sparse_valid_tokens).detach().cpu().item()),
                float(
                    (sparse_intersection_sum / sparse_base_tokens.clamp_min(1))
                    .detach()
                    .cpu()
                    .item()
                ),
                float(
                    (sparse_hit_mass_sum / sparse_base_tokens.clamp_min(1))
                    .detach()
                    .cpu()
                    .item()
                ),
                logits_sparse_min_intersection,
                logits_sparse_min_mass,
            )

        if diagnostics_enabled and quality_tokens.detach().float().item() > 0:
            logger.debug(
                "[drafter logits quality] valid_tokens=%s top1_acc=%.6f top%s_acc=%.6f "
                "local_ploss_sum=%.6f local_tokens=%s per_step=%s",
                int(quality_tokens.detach().cpu().item()),
                float((quality_top1_correct / quality_tokens).detach().cpu().item()),
                quality_topk,
                float((quality_topk_correct / quality_tokens).detach().cpu().item()),
                float(total_local_ploss.detach().float().cpu().item()),
                int(total_local_tokens.detach().cpu().item()),
                quality_step_stats,
            )
        if adaptive_lk_step_stats:
            diagnostic_rows = adaptive_diagnostics_to_rows(
                [diagnostics for _idx, diagnostics in adaptive_lk_step_stats]
            )
            formatted_stats = [
                {
                    "step": idx,
                    "acceptance": round(row[0], 6),
                    "kl_weight": round(row[1], 6),
                    "forward_kl": round(row[2], 6),
                    "tv": round(row[3], 6),
                }
                for (idx, _diagnostics), row in zip(
                    adaptive_lk_step_stats, diagnostic_rows, strict=True
                )
            ]
            logger.info(
                "[drafter adaptive hybrid lk] eta=%.6f per_step=%s",
                lk_hybrid_eta,
                formatted_stats,
            )

        result = {
            "total_local_vloss": torch.tensor(0.0, device=input_ids.device),
            "total_local_ploss": total_local_ploss,
            "local_num_tokens": total_local_tokens,
            "v_weight": 0.0,
            "p_weight": 1.0,
        }
        if collect_diagnostics:
            result["diagnostics"] = {
                "correct_count": quality_top1_correct.detach(),
                "eval_token_count": quality_tokens.detach(),
                "top1_correct_count": quality_top1_correct.detach(),
                "top5_correct_count": quality_topk_correct.detach(),
                "quality_token_count": quality_tokens.detach(),
                "valid_token_count": quality_tokens.detach(),
                "weighted_token_count": total_local_tokens.detach(),
                "loss_sum_per_position": loss_sum_per_position.detach(),
                "correct_per_position": correct_per_position.detach(),
                "count_per_position": count_per_position.detach(),
                **lk_metric_sums,
            }
        return result

    def _compute_target_p_padded(
        self, target_scores, t2d, loss_mask, length, *, allow_inplace=False
    ):
        with torch.no_grad():
            target_p, position_mask = self._compute_target_p(
                target_scores=target_scores,
                t2d=t2d,
                loss_mask=loss_mask,
                allow_inplace=allow_inplace,
            )

            assert len(target_p.shape) == 3
            target_p_padded = F.pad(
                target_p,
                pad=(0, 0, 0, length),
                mode="constant",
                # Future-shift padding is masked out by position_mask_padded.
                value=1 / target_p.shape[-1],
            )
            position_mask_padded = F.pad(
                position_mask,
                pad=(0, length),
                mode="constant",
                value=0.0,
            )

            return target_p_padded, position_mask_padded

    def _target_acceptance_inputs(
        self,
        target_scores,
        target_logz,
        t2d,
        loss_mask,
    ):
        """Normalize LK target inputs and build a finite-row mask."""

        loss_mask = loss_mask.to(device=target_scores.device)
        t2d = t2d.to(device=target_scores.device, dtype=torch.bool)
        if target_scores.size(-1) == t2d.numel():
            target_subset_scores = target_scores[..., t2d]
        elif (
            self._draft_vocab_size is not None
            and target_scores.size(-1) == self._draft_vocab_size
        ) or target_scores.size(-1) == int(t2d.sum().detach().item()):
            target_subset_scores = target_scores
        else:
            raise ValueError(
                "EAGLE3 target score vocab size mismatch for LK loss: "
                f"target_scores={target_scores.size(-1)}, target_vocab={t2d.numel()}"
            )
        finite_target_mask = torch.isfinite(target_subset_scores).any(dim=-1)
        finite_target_mask &= torch.isfinite(target_logz)
        finite_target_mask &= loss_mask.to(dtype=torch.bool)
        safe_scores = torch.where(
            torch.isfinite(target_subset_scores),
            target_subset_scores.float(),
            torch.full_like(
                target_subset_scores.float(), torch.finfo(torch.float32).min
            ),
        )
        safe_scores = torch.where(
            finite_target_mask.unsqueeze(-1),
            safe_scores,
            torch.zeros_like(safe_scores),
        )
        safe_logz = torch.where(
            finite_target_mask,
            target_logz.float(),
            torch.full_like(
                target_logz.float(), math.log(max(int(safe_scores.size(-1)), 1))
            ),
        )
        return safe_scores, safe_logz, finite_target_mask

    def _compute_target_acceptance_p_padded(
        self,
        target_scores,
        target_logz,
        t2d,
        loss_mask,
        length,
        temperature=1.0,
    ):
        with torch.no_grad():
            safe_scores, safe_logz, finite_target_mask = self._target_acceptance_inputs(
                target_scores=target_scores,
                target_logz=target_logz,
                t2d=t2d,
                loss_mask=loss_mask,
            )
            target_probs = full_vocab_subset_probs(
                safe_scores,
                safe_logz,
                temperature=float(temperature),
                validation_tolerance=float(
                    self.config.rollout.drafter.training.get(
                        "lk_target_logz_tolerance", 5e-2
                    )
                ),
            )
            target_probs = torch.where(
                finite_target_mask.unsqueeze(-1),
                target_probs,
                torch.zeros_like(target_probs),
            )
            target_probs = F.pad(
                target_probs,
                pad=(0, 0, 0, length),
                mode="constant",
                value=0.0,
            )
            return target_probs.detach()

    def _compute_target_acceptance_logp_padded(
        self,
        target_scores,
        target_logz,
        t2d,
        loss_mask,
        length,
        temperature=1.0,
    ):
        with torch.no_grad():
            safe_scores, safe_logz, finite_target_mask = self._target_acceptance_inputs(
                target_scores=target_scores,
                target_logz=target_logz,
                t2d=t2d,
                loss_mask=loss_mask,
            )
            target_log_probs = full_vocab_subset_log_probs(
                safe_scores,
                safe_logz,
                temperature=float(temperature),
                validation_tolerance=float(
                    self.config.rollout.drafter.training.get(
                        "lk_target_logz_tolerance", 5e-2
                    )
                ),
            )
            floor = math.log(torch.finfo(torch.float32).tiny)
            target_log_probs = torch.where(
                finite_target_mask.unsqueeze(-1),
                target_log_probs,
                torch.full_like(target_log_probs, floor),
            )
            target_log_probs = F.pad(
                target_log_probs,
                pad=(0, 0, 0, length),
                mode="constant",
                value=floor,
            )
            return target_log_probs.detach()

    def _compute_target_p(self, target_scores, t2d, loss_mask, *, allow_inplace=False):
        loss_mask = loss_mask.to(device=target_scores.device)
        t2d = t2d.to(device=target_scores.device, dtype=torch.bool)
        if target_scores.size(-1) == t2d.numel():
            if self._draft_vocab_is_identity is True:
                target_subset_scores = target_scores
            elif (
                self._draft_vocab_is_identity is None
                and int(t2d.sum().detach().item()) == t2d.numel()
            ):
                target_subset_scores = target_scores
            else:
                target_subset_scores = target_scores[..., t2d]
        elif (
            self._draft_vocab_size is not None
            and target_scores.size(-1) == self._draft_vocab_size
        ) or target_scores.size(-1) == int(t2d.sum().detach().item()):
            target_subset_scores = target_scores
        else:
            raise ValueError(
                "EAGLE3 target score vocab size mismatch: "
                f"target_scores={target_scores.size(-1)}, target_vocab={t2d.numel()}, draft_vocab={int(t2d.sum().detach().item())}"
            )
        if target_subset_scores.size(-1) == 0:
            raise ValueError("EAGLE3 target-to-draft vocab mask selects zero tokens")
        finite_target_mask = torch.isfinite(target_subset_scores).any(dim=-1)
        position_mask = finite_target_mask.float() * loss_mask.float()
        target_subset_scores = target_subset_scores.float()
        finite_scores = torch.isfinite(target_subset_scores)
        finite_floor = torch.finfo(target_subset_scores.dtype).min
        if allow_inplace:
            invalid_scores = ~finite_scores
            target_subset_scores.masked_fill_(invalid_scores, finite_floor)
            target_subset_scores.masked_fill_(~finite_target_mask.unsqueeze(-1), 0.0)
        else:
            target_subset_scores = torch.where(
                finite_scores,
                target_subset_scores,
                torch.full_like(target_subset_scores, finite_floor),
            )
            target_subset_scores = torch.where(
                finite_target_mask.unsqueeze(-1),
                target_subset_scores,
                torch.zeros_like(target_subset_scores),
            )
        target_p = F.softmax(target_subset_scores, dim=-1)
        if allow_inplace:
            target_p.masked_fill_(invalid_scores, 0.0)
            target_p.masked_fill_(~finite_target_mask.unsqueeze(-1), 0.0)
        else:
            target_p = torch.where(
                finite_scores & finite_target_mask.unsqueeze(-1),
                target_p,
                torch.zeros_like(target_p),
            )
        target_p = target_p.detach()
        return target_p, position_mask
