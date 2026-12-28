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
"""Validate variable-length DSpark windows against committed trajectories."""

import hashlib
import re

import numpy as np
import torch


PREFIX_ROWS = 2048
BLOCK_ROWS = 16
RESPONSE_ROWS = 96
MAX_WINDOW_ROWS = PREFIX_ROWS + RESPONSE_ROWS
WINDOWS_PER_SESSION = 2
WINDOW_QUOTA_PER_REPLICA = 10
ROLLOUT_HIDDEN_LAYERS = 6
ROLLOUT_HIDDEN_WIDTH = 5120
CAPTURE_DIR_ENV = "SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"
REQUEST_KEY = "speco_online_rollout_hidden"
SESSION_KEY = "_speco_rollout_hidden_session"
SESSION_RE = re.compile(r"session-sample-[0-9]+-rollout-[0-9]+-[0-9a-f]{32}\Z")


def token_digest(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype="<u4").tobytes()).hexdigest()


def window_supervision_start(start: int, prompt: int) -> int:
    """Use captured prompt rows, or a full prefix for a late response window."""
    return prompt if start < prompt else start + PREFIX_ROWS


def verified_sample(
    payload, ids, loss_mask, *, session, step, rows, width, min_version
):
    if payload.get("session") != session:
        return None, "session"
    revision = payload.get("target_revision")
    if type(revision) is not int or not min_version <= revision + 1 <= step:
        return None, "revision"
    start = payload.get("start_position")
    prompt = payload.get("prompt_length")
    if (
        type(start) is not int
        or start < 0
        or type(prompt) is not int
        or not 0 < prompt < ids.numel()
        or loss_mask.shape != ids.shape
        or token_digest(ids[:prompt]) != payload.get("prompt_digest")
    ):
        return None, "prompt"

    inputs, labels = payload.get("input_ids"), payload.get("next_token_ids")
    hidden, present = payload.get("hidden_states"), payload.get("present")
    if not all(torch.is_tensor(value) for value in (inputs, labels, hidden, present)):
        return None, "layout"
    count = inputs.numel()
    if (
        not BLOCK_ROWS <= count <= rows
        or start + count >= ids.numel()
        or inputs.shape != (count,)
        or labels.shape != (count,)
        or present.shape != (count,)
        or present.dtype != torch.bool
        or not bool(present.all())
        or hidden.shape != (ROLLOUT_HIDDEN_LAYERS, count, width)
        or hidden.dtype != torch.bfloat16
    ):
        return None, "layout"

    tokens = ids[start : start + count + 1]
    if not torch.equal(inputs, tokens[:-1]):
        return None, "input_ids"
    # Prefill rows have no sampled next token. Their labels come from the
    # committed trajectory after its prompt digest and input IDs are verified.
    prefill = torch.arange(start, start + count) < prompt
    if not bool(((labels == tokens[1:]) | (prefill & (labels == -1))).all()):
        return None, "next_token_ids"

    mask = loss_mask[start : start + count + 1].bool()
    anchors = mask.unfold(0, BLOCK_ROWS + 1, 1).all(dim=-1)
    earliest = window_supervision_start(start, prompt) - start
    anchors[:earliest] = False
    candidates = torch.nonzero(anchors).flatten()
    if candidates.numel() == 0:
        return None, "no_complete_block_or_prefix"
    first_anchor = int(candidates[0])
    context_start = max(0, first_anchor - PREFIX_ROWS)
    context_end = min(count, first_anchor + RESPONSE_ROWS)
    retained_hidden = hidden[:, context_start:context_end]
    if not bool(torch.isfinite(retained_hidden).all()):
        return None, "nonfinite_hidden"
    tokens = tokens[context_start : context_end + 1]
    supervision = mask[context_start : context_end + 1].clone()
    supervision[: first_anchor - context_start] = False
    feature_rows = context_end - context_start

    return {
        "input_ids": tokens.unsqueeze(0),
        "prompts": None,
        "responses": None,
        "speco_window_loss_mask": supervision.unsqueeze(0),
        "hidden_states_layout": "dflash_aux_plus_last",
        "hidden_position_start": 0,
        "hidden_position_end": feature_rows,
        "hidden_positions": torch.arange(feature_rows).unsqueeze(0),
        "hidden_states": retained_hidden,
        "global_step": step,
        "target_version": revision + 1,
        "_speco_rollout_context_start": start + context_start,
        "_speco_global_sample_id": f"rollout:{session}:{start + first_anchor}:{revision}",
    }, None
