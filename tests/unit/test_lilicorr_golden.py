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
"""Offline golden regression for the LiLiCorr head and lattice terms.

The speculators reference package is not installed in CI, so
``test_lilicorr_head_parity.py`` always skips. This test pins the same
numerics with committed golden values and needs only torch.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from verl_speco.models.lilicorr import LiLiCorrHead, compute_lattice_terms

_GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "data", "lilicorr_golden.json")


def _head(*, candidate_topk: int = 2) -> LiLiCorrHead:
    torch.manual_seed(7)
    head = LiLiCorrHead(
        model_hidden_size=8,
        block_size=4,
        candidate_topk=candidate_topk,
        hidden_size=8,
        factor_dim=4,
        num_layers=1,
        num_heads=2,
        mlp_ratio=2.0,
        logit_scale=8.0,
        vector_eps=1e-6,
        rms_norm_eps=1e-6,
    )
    with torch.no_grad():
        for param in head.parameters():
            param.normal_(std=0.1)
    return head


def test_head_rejects_invalid_candidate_topk():
    with pytest.raises(ValueError, match="power of two <= 16"):
        _head(candidate_topk=17)


def test_head_matches_golden_tensors():
    golden = json.load(open(_GOLDEN_PATH, encoding="utf-8"))
    head = _head()
    gen = torch.Generator().manual_seed(123)

    def randn(*shape):
        return torch.randn(*shape, generator=gen)

    token_embeddings = randn(2, 3, 2, 8)
    log_probs = randn(2, 3, 2).log_softmax(-1)
    pass_hidden = randn(2, 3, 8)
    anchor_hidden = randn(2, 8)
    anchor_valid = torch.tensor([True, False])

    with torch.no_grad():
        log_start, log_pair = head(
            token_embeddings, log_probs, pass_hidden, anchor_hidden, anchor_valid
        )

    torch.testing.assert_close(
        log_start,
        torch.tensor(golden["head"]["log_start"]),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        log_pair,
        torch.tensor(golden["head"]["log_pair"]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_lattice_terms_match_golden_metrics():
    golden = json.load(open(_GOLDEN_PATH, encoding="utf-8"))
    head = _head(candidate_topk=8)
    embed = torch.nn.Embedding(8, 8)
    lm_head = torch.nn.Linear(8, 8, bias=False)
    torch.manual_seed(5)
    draft_hidden = torch.randn(2, 2, 4, 8)
    target_hidden = torch.randn(2, 2, 4, 8)
    anchor_hidden = torch.randn(2, 2, 8)

    loss, metrics = compute_lattice_terms(
        head=head,
        embed_tokens=embed,
        lm_head_weight=lm_head.weight,
        block_size=4,
        draft_hidden=draft_hidden,
        target_hidden=target_hidden,
        anchor_hidden=anchor_hidden,
        anchor_valid=torch.ones(2, 2, dtype=torch.bool),
        valid_block=torch.ones(2, 2, dtype=torch.bool),
        slot_mask=torch.ones(2, 2, 4, dtype=torch.bool),
        chunk_blocks=1,
    )

    assert torch.allclose(
        loss, torch.tensor(golden["lattice"]["loss"]), atol=1e-5, rtol=1e-5
    )
    assert metrics["lilicorr_supervised_token_count"].item() > 0
    assert metrics["lilicorr_ce_sum"].item() > 0
    assert metrics["lilicorr_penalty_sum"].item() > 0
    for key, expected in golden["lattice"].items():
        if key == "loss":
            continue
        value = metrics[key].detach()
        if key in {"lilicorr_ce_sum", "lilicorr_penalty_sum"}:
            value = value / metrics["lilicorr_supervised_token_count"]
        if key in {"lilicorr_ce_total", "lilicorr_penalty_total"}:
            torch.testing.assert_close(value, metrics["lilicorr_supervised_token_count"])
            continue
        assert torch.allclose(
            value,
            torch.tensor(expected),
            atol=1e-5,
            rtol=1e-5,
        ), key
