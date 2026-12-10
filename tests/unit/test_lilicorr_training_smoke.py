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
"""End-to-end smoke for the LiLiCorr training hook (CPU, tiny dims).

Exercises the real DFlash forward: anchor sampling, block layout, the lattice
objective, metrics plumbing, and backward into the backbone.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from verl_speco.backends.lilicorr_trainer_backend import (
    LiLiCorrTrainerBackend,
    LiLiCorrTrainingModel,
)
from verl_speco.models.lilicorr import LiLiCorrConfig, LiLiCorrDraftModel, compute_lattice_terms
from verl_speco.models.lilicorr.modeling_lilicorr import LiLiCorrHead
from verl_speco.trainer.base_trainer import DrafterBaseTrainer

HIDDEN = 32
VOCAB = 8  # == candidate_topk: keep every gt in the lattice so the smoke has supervision
BLOCK = 4
CONTEXT_LAYERS = 2
SEQ = 24


def _tiny_config() -> LiLiCorrConfig:
    return LiLiCorrConfig(
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=VOCAB,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        num_target_layers=8,
        num_context_layers=CONTEXT_LAYERS,
        target_hidden_size=HIDDEN,
        target_num_hidden_layers=8,
        target_layer_ids=[1, 6],
        mask_token_id=VOCAB - 1,
        block_size=BLOCK,
        num_anchors=2,
        loss_decay_gamma=0.0,
        lilicorr_hidden_size=None,
        lilicorr_factor_dim=8,
        lilicorr_num_layers=1,
        lilicorr_num_heads=2,
        lilicorr_candidate_topk=8,
    )


def test_forward_backward_produces_lattice_metrics():
    torch.manual_seed(0)
    cfg = _tiny_config()
    draft_model = LiLiCorrDraftModel(cfg)
    lm_head_weight = torch.randn(VOCAB, HIDDEN, requires_grad=False) * 0.02

    model = LiLiCorrTrainingModel(
        draft_model=draft_model,
        block_size=BLOCK,
        num_anchors=2,
        loss_decay_gamma=0.0,
        loss_mode="full_vocab",
        lilicorr_w_ce=0.25,
        lilicorr_w_pen=0.25,
        loss_chunk_anchors=1,
    )

    input_ids = torch.randint(0, VOCAB, (1, SEQ))
    loss_mask = torch.ones(1, SEQ)
    hidden_list = [torch.randn(1, SEQ, HIDDEN) for _ in range(CONTEXT_LAYERS)]
    target_last = torch.randn(1, SEQ, HIDDEN)
    document_ids = torch.zeros(1, SEQ, dtype=torch.long)

    loss, _, _, _, _, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last,
        document_ids=document_ids,
    )

    assert torch.isfinite(loss)
    for key in (
        "lilicorr_ce_sum",
        "lilicorr_penalty_sum",
        "lilicorr_eal_sum",
        "lilicorr_top1_eal_sum",
        "lilicorr_oracle_eal_sum",
    ):
        assert key in diagnostics, key
        assert torch.isfinite(torch.as_tensor(diagnostics[key]))

    loss.backward()
    # The lattice terms must reach the head and the backbone.
    head_grad = draft_model.lilicorr.out_head.weight.grad
    assert head_grad is not None and head_grad.abs().sum() > 0


def test_backend_returns_separate_lattice_loss_for_training():
    config = _tiny_config()
    model = LiLiCorrTrainingModel(
        draft_model=LiLiCorrDraftModel(config), block_size=BLOCK, num_anchors=2
    )
    backend = object.__new__(LiLiCorrTrainerBackend)
    backend.target_lm_head = SimpleNamespace(fc=torch.nn.Linear(HIDDEN, VOCAB, bias=False))
    batch = {
        "input_ids": torch.randint(0, VOCAB, (1, SEQ)),
        "loss_mask": torch.ones(1, SEQ),
        "hidden_states": torch.randn(1, SEQ, HIDDEN * CONTEXT_LAYERS),
        "target_last_hidden_states": torch.randn(1, SEQ, HIDDEN),
    }
    result = backend.compute_loss(model, batch, 0)
    assert result["lattice_token_count"] > 0
    head_weight = model.draft_model.lilicorr.out_head.weight
    assert torch.autograd.grad(
        result["total_local_ploss"], head_weight, allow_unused=True, retain_graph=True
    )[0] is None
    gradient = torch.autograd.grad(result["lattice_loss_sum"], head_weight)[0]
    assert gradient.abs().sum() > 0


def test_lattice_gradients_are_invariant_to_rank_partition():
    torch.manual_seed(0)
    head = LiLiCorrHead(
        model_hidden_size=4, block_size=3, candidate_topk=2, hidden_size=4,
        factor_dim=4, num_layers=1, num_heads=1, mlp_ratio=2.0, logit_scale=8.0,
        vector_eps=1e-4, rms_norm_eps=1e-6,
    )
    embedding = torch.nn.Embedding(4, 4)
    draft = torch.tensor([3., 2., 1., 0.]).expand(2, 1, 3, 4).clone().requires_grad_()
    target = torch.zeros_like(draft)
    target[0, ..., 0] = 10
    target[1, ..., 3] = 10

    def lattice_terms(rows):
        valid = torch.ones(draft[rows].size(0), 1, dtype=torch.bool)
        return compute_lattice_terms(
            head=head, embed_tokens=embedding, lm_head_weight=torch.eye(4), block_size=3,
            draft_hidden=draft[rows], target_hidden=target[rows],
            anchor_hidden=torch.zeros(valid.size(0), 1, 4),
            anchor_valid=valid, valid_block=valid,
            slot_mask=valid.unsqueeze(-1).expand(-1, -1, 3),
        )

    combined_loss, _ = lattice_terms(slice(None))
    partitions = [lattice_terms(slice(rank, rank + 1))[1] for rank in range(2)]
    assert [item["lilicorr_supervised_token_count"].item() for item in partitions] == [2, 0]
    totals = torch.stack([
        sum(item["lattice_loss_sum"].detach() for item in partitions),
        sum(item["lilicorr_supervised_token_count"] for item in partitions),
    ])
    trainer = object.__new__(DrafterBaseTrainer)
    trainer._reduce_loss_statistics = lambda values: (totals, 2)
    rank_losses = []
    for item in partitions:
        local_loss, global_loss = trainer._normalize_lattice_loss(
            item["lattice_loss_sum"], item["lilicorr_supervised_token_count"]
        )
        torch.testing.assert_close(global_loss, combined_loss)
        rank_losses.append(local_loss * 2)
    params = (draft, head.out_head.weight)
    combined_grads = torch.autograd.grad(combined_loss, params)
    partition_grads = torch.autograd.grad(torch.stack(rank_losses).mean(), params)
    for actual, expected in zip(partition_grads, combined_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_config_validation_rejects_bad_topk():
    import pytest

    with pytest.raises(ValueError, match="power of two"):
        LiLiCorrConfig(
            hidden_size=HIDDEN,
            num_hidden_layers=1,
            num_attention_heads=4,
            vocab_size=VOCAB,
            block_size=BLOCK,
            lilicorr_candidate_topk=3,
            lilicorr_hidden_size=None,
            lilicorr_num_heads=2,
        )
