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
"""Verified-block adaptation of verl-SpeCo #220 (2f8cdb3b), dspine_objective.py.

We already have pre-sampling verifier logits, so no teacher reprojection or
DFlash anchor sampling is needed. As in #220, project only a chunk at a time,
keep CE and probability mass masks separate, and detach the alignment scale.
"""

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from verl_speco.backends.opd_distribution import token_total_variation


def _project_rows(hidden, refined, teacher_logits, targets, head, top_k):
    logits = F.linear(hidden, head)
    ce = F.cross_entropy(logits, targets, reduction="none")
    l1 = 2 * token_total_variation(logits, teacher_logits, implementation="eager")
    ids = logits.detach().topk(top_k, dim=-1).indices
    matches = ids == targets[:, None]
    scores = torch.einsum("rh,rkh->rk", refined, F.embedding(ids, head))
    pair_ce = F.cross_entropy(scores, matches.long().argmax(-1), reduction="none")
    candidate_logits = teacher_logits.gather(1, ids)
    pair_l1 = 2 * token_total_variation(
        scores, candidate_logits, implementation="eager"
    )
    mass = teacher_logits.softmax(-1).gather(1, ids).sum(-1)
    correct = ids.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1) == targets
    return ce, l1, pair_ce, pair_l1, matches.any(-1), mass > 1e-4, correct


def full_loss(
    outputs,
    teacher,
    labels,
    valid,
    vocab,
    clusters,
    top_k,
    chunk_rows,
    *,
    distributed=False,
):
    """Summed loss for the backend's global supervised-token normalization."""
    hidden, refined, predictions, routers = outputs
    head = vocab["head"]
    rows = (hidden[valid], refined[valid], teacher[valid].detach(), labels[valid])
    chunks = [
        checkpoint(
            _project_rows,
            *parts,
            head,
            top_k,
            use_reentrant=False,
            preserve_rng_state=False,
        )
        for parts in zip(*(x.split(chunk_rows) for x in rows), strict=True)
    ]
    ce, l1, pair_ce, pair_l1, covered, mass_ok, correct = (
        torch.cat(parts) for parts in zip(*chunks, strict=True)
    )

    # Each of the four QSP hops sends positions 0..5 to positions 1..6.
    # Discrete top-k cannot train router logits. Supervise the gold cluster.
    send = valid[:, :-1]
    ids = labels[:, :-1][send]
    alignment = 1 - F.cosine_similarity(
        predictions[:, send], vocab["embedding"][ids][None], dim=-1
    )
    if clusters is None:
        route_ce = ce.new_zeros(())
    else:
        route_ce = F.cross_entropy(
            routers[:, send].flatten(0, 1),
            clusters[ids].repeat(routers.size(0)),
            reduction="sum",
        )
    stats = torch.stack(
        (valid.sum(), covered.sum(), mass_ok.sum(), ce.detach().sum(), send.sum())
    ).float()
    if distributed:
        dist.all_reduce(stats)
    count, hits, mass, ce_sum, send_count = stats.unbind()
    # The outer DDP reduction divides by count. Scale here so masked means
    # match the global concatenated batch, including ranks with zero hits.
    base = 0.1 * ce.sum() + 0.9 * l1.sum()
    refinement = count * (
        0.1 * pair_ce[covered].sum() / hits.clamp_min(1)
        + 0.9 * pair_l1[mass_ok].sum() / mass.clamp_min(1)
    )
    auxiliary = (0.5 * ce_sum * alignment.sum() + 0.1 * count * route_ce) / (
        send_count.clamp_min(1) * routers.size(0)
    )
    return base + refinement + auxiliary, int(covered.sum()), correct.sum()
