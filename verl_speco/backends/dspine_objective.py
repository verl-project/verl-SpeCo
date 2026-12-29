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
"""DSpine training blocks and loss. Positions refer to the unshifted token sequence."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def teacher_schedule_steps(training):
    """Resolve the same teacher horizon for training and resume checks."""
    steps = training.get("dspine_schedule_steps")
    if steps is None:
        # Match standalone training's default when no limit is supplied.
        steps = training.get("max_steps", training.get("step", 1000))
    if type(steps) is not int or steps < 1:
        raise ValueError(
            "Set a positive integer dspine_schedule_steps or a positive max_steps"
        )
    return steps


@dataclass
class DSpineBlocks:
    anchors: Tensor
    keep: Tensor
    positions: Tensor
    target_ids: Tensor
    predecessors: Tensor
    noisy_ids: Tensor
    scored: Tensor


def prepare_blocks(
    label_ids,
    label_mask,
    attention_mask,
    num_anchors,
    block_size,
    mask_token_id,
    generator=None,
):
    """Sample adjacent supervised tokens and score only the consecutive predicted prefix."""
    batch, label_length = label_ids.shape
    context_length = attention_mask.shape[1]
    if label_mask.shape != label_ids.shape or attention_mask.shape[0] != batch:
        raise ValueError(
            "DSpine label and attention masks must align with their token rows"
        )
    if context_length < 1 or label_length not in (context_length, context_length + 1):
        raise ValueError(
            "DSpine expects one label per context row and optionally a trailing label"
        )
    device = label_ids.device
    supervised = label_mask > 0.5
    # Some collators use -100 as the ignore index. Masked positions still
    # pass through the codebook during batched teacher replacement and refine.
    label_ids = label_ids.masked_fill(~supervised & (label_ids < 0), mask_token_id)
    # A trailing label may exist for each unpadded row. Its preceding hidden
    # row, rather than the presence of its own hidden row, authorizes its use.
    valid_teacher = F.pad(attention_mask.bool(), (1, 0), value=False)[:, :label_length]
    pair_width = label_length - 1
    eligible = (
        supervised[:, :pair_width]
        & supervised[:, 1:]
        & attention_mask[:, :pair_width].bool()
    )
    available = int(eligible.sum(-1).max().item())
    count = min(num_anchors, max(1, available))
    if pair_width:
        scores = torch.rand(
            eligible.shape, device=device, generator=generator
        ).masked_fill(~eligible, 2.0)
        selected = scores.topk(count, largest=False).indices
        selected = (
            selected.masked_fill(~eligible.gather(1, selected), label_length)
            .sort(-1)
            .values
        )
        keep = selected < label_length
        anchors = selected.masked_fill(~keep, 0)
    else:
        anchors = label_ids.new_zeros((batch, 1))
        keep = torch.zeros_like(anchors, dtype=torch.bool)

    slots = torch.arange(block_size, device=device)
    positions = anchors[..., None] + slots
    safe = positions.clamp_max(label_length - 1)
    rows = torch.arange(batch, device=device)[:, None, None]
    target_ids = label_ids[rows, safe]
    predecessors = label_ids[rows, (safe - 1).clamp_min(0)]
    allowed = (
        (positions < label_length) & supervised[rows, safe] & valid_teacher[rows, safe]
    )
    # Slot 0 is a known anchor; an unsupervised token terminates the entire
    # scored suffix, even if supervision resumes later in the same rollout.
    scored = (
        (allowed | (slots == 0)).long().cumprod(-1).bool()
        & keep[..., None]
        & (slots > 0)
    )
    noisy_ids = torch.full_like(target_ids, mask_token_id)
    noisy_ids[..., 0] = torch.where(keep, target_ids[..., 0], mask_token_id)
    return DSpineBlocks(
        anchors, keep, positions, target_ids, predecessors, noisy_ids, scored
    )


def causal_block_visibility(
    anchors, keep, context_valid, block_size, sliding_window=None
):
    """FlexAttention mask predicate. Its indices can also be broadcast into an SDPA mask."""
    context_length = context_valid.shape[1]
    query_length = anchors.shape[1] * block_size

    def visible(batch, head, query, key):
        # FlexAttention may probe beyond the actual length at tile boundaries.
        block = (query // block_size).clamp_max(anchors.shape[1] - 1)
        anchor = anchors[batch, block]
        prefix = (key < anchor) & context_valid[
            batch, key.clamp_max(context_length - 1)
        ]
        draft_key = key - context_length
        same_block = (draft_key >= 0) & (draft_key // block_size == block)
        causal = same_block & (draft_key <= query)
        if sliding_window is not None:
            # Context keys are absolute. Draft indices are relative to this
            # group of blocks. The current query occupies one window slot.
            position = anchor + query % block_size
            prefix = prefix & (key > position - sliding_window)
            causal = causal & (draft_key > query - sliding_window)
        # Excluded rows get a defined softmax on their own token.
        return (query < query_length) & torch.where(
            keep[batch, block], prefix | causal, draft_key == query
        )

    return visible


def replacement_probability(step, total_steps, schedule):
    hold, end, peak = (
        float(schedule[k])
        for k in ("hold_fraction", "zero_fraction", "peak_probability")
    )
    if not (total_steps > 0 and 0 <= hold < end <= 1 and 0 <= peak <= 1):
        raise ValueError(
            "Invalid DSpine teacher replacement schedule or optimizer-step horizon"
        )
    return peak * min(1.0, max(0.0, (end - step / total_steps) / (end - hold)))


def _project_rows(
    hidden, refined, teacher_hidden, targets, weight, top_k, candidate_mass_threshold
):
    """Per-row statistics. No full-vocabulary tensors leave a projection chunk."""
    with torch.no_grad():
        teacher_logits = F.linear(teacher_hidden.to(weight.dtype), weight).float()
        teacher_probs = teacher_logits.softmax(-1)
    logits = F.linear(hidden.to(weight.dtype), weight).float()
    ce = F.cross_entropy(logits, targets, reduction="none")
    l1 = (logits.softmax(-1) - teacher_probs).abs().sum(-1)
    ids = logits.detach().topk(top_k, dim=-1).indices
    covered = ids.eq(targets[:, None])
    candidate_weights = F.embedding(ids, weight)
    scores = torch.einsum(
        "rh,rkh->rk", refined.to(weight.dtype), candidate_weights
    ).float()
    refined_ce = F.cross_entropy(scores, covered.long().argmax(-1), reduction="none")
    teacher_topk = teacher_logits.gather(1, ids).softmax(-1)
    refined_l1 = (scores.softmax(-1) - teacher_topk).abs().sum(-1)
    mass = teacher_probs.gather(1, ids).sum(-1)
    return (
        ce,
        l1,
        refined_ce,
        refined_l1,
        covered.any(-1),
        mass > candidate_mass_threshold,
        ids[:, 0].eq(targets),
    )


def _slot_weights(slots, active, gamma):
    return active.float() * torch.exp(-(slots - 1).clamp_min(0).float() / gamma)


@torch.no_grad()
def backbone_ce_statistics(hidden, targets, slots, active, head, gamma, chunk_size):
    """Compute the two alignment statistics without materializing teacher or refinement logits."""
    weights = _slot_weights(slots, active, gamma)
    numerator = weights.new_zeros(())
    for start in range(0, targets.numel(), chunk_size):
        rows = slice(start, start + chunk_size)
        logits = F.linear(hidden[rows].to(head.dtype), head).float()
        numerator += (
            F.cross_entropy(logits, targets[rows], reduction="none") * weights[rows]
        ).sum()
    return torch.stack((numerator, weights.sum()))


def dspine_loss(
    hidden,
    refined,
    features,
    target_codes,
    teacher_hidden,
    targets,
    slots,
    active,
    lm_head_weight,
    *,
    block_size,
    top_k,
    chunk_size,
    gamma,
    alignment_beta,
    refinement_weight,
    window_ce_stats=None,
    reduce_statistics=None,
):
    """Return the sequence-summed #1038 objective plus detached block-position statistics.

    Inputs consist of selected rows. A single inactive dummy row is sufficient
    to keep every gradient edge on an otherwise empty distributed rank.
    """
    values = []
    weight = lm_head_weight.detach()
    for start in range(0, targets.numel(), chunk_size):
        s = slice(start, start + chunk_size)
        args = (
            hidden[s],
            refined[s],
            teacher_hidden[s].detach(),
            targets[s],
            weight,
            top_k,
            1.0e-4,
        )
        if torch.is_grad_enabled() and (hidden.requires_grad or refined.requires_grad):
            values.append(
                checkpoint(
                    _project_rows, *args, use_reentrant=False, preserve_rng_state=False
                )
            )
        else:
            values.append(_project_rows(*args))
    ce, l1, pair_ce, pair_l1, covered, mass_ok, correct = (
        torch.cat(x) for x in zip(*values)
    )
    with torch.autocast(device_type=features.device.type, enabled=False):
        distance = 1 - F.cosine_similarity(
            features.float(), target_codes.detach().float().unsqueeze(0), dim=-1
        )
        alignment = distance.mean(dim=0)
    mask = active.float()
    weights = _slot_weights(slots, active, gamma)
    count = mask.sum()
    ce_sum = (ce * weights).sum()
    l1_sum = (l1 * weights).sum()
    # One detached CE scale per optimizer update. The single-microbatch path
    # can reduce its statistics here and avoid replaying the draft forward.
    if window_ce_stats is None:
        window_ce_stats = torch.stack((ce_sum.detach(), weights.sum()))
        if reduce_statistics is not None:
            window_ce_stats, _ = reduce_statistics(window_ce_stats)
    window_sum, window_weight = window_ce_stats.detach().unbind()
    ce_mean = window_sum / torch.where(window_weight > 0, window_weight, 1.0)
    ce_weights, l1_weights = weights * covered, weights * mass_ok

    def masked_mean(rows, row_weights):
        # A fractional nonzero denominator must be retained exactly.
        denom = row_weights.sum()
        return (rows * row_weights).sum() / torch.where(denom > 0, denom, 1.0)

    pair_mean = 0.1 * masked_mean(pair_ce, ce_weights) + 0.9 * masked_mean(
        pair_l1, l1_weights
    )
    pair_loss = count * pair_mean
    alignment_sum = (weights * alignment).sum()
    base = 0.1 * ce_sum + 0.9 * l1_sum
    refinement = refinement_weight * pair_loss
    aligned = 0.5 * alignment_beta * ce_mean * alignment_sum
    total = base + refinement + aligned
    with torch.no_grad():

        def per_slot(value):
            return value.new_zeros(block_size).scatter_add_(0, slots, value * mask)

        counts = per_slot(torch.ones_like(mask))
        diagnostics = {
            "eval_token_count": count,
            "valid_token_count": count,
            "correct_count": (correct * mask).sum(),
            "weighted_token_count": weights.sum(),
            "ce_loss_sum": ce_sum.detach(),
            "ce_weighted_token_count": weights.sum(),
            "l1_loss_sum": l1_sum.detach(),
            "l1_weighted_token_count": weights.sum(),
            "count_per_position": counts,
            "loss_sum_per_position": per_slot(ce.detach()),
            "correct_per_position": per_slot(correct.float()),
            # These three are weighted contributions to the optimized loss.
            "base_contribution": base.detach(),
            "alignment_contribution": aligned.detach(),
            "refinement_contribution": refinement.detach(),
            "refinement_loss_sum": pair_loss.detach(),
            "alignment_loss_sum": alignment_sum.detach(),
            "window_ce_weight": window_weight,
            "candidate_coverage_count": (covered * mask).sum(),
        }
    return total, diagnostics
