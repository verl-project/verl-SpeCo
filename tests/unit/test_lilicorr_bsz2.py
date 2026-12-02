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
"""bsz>1 anchor correctness for the LiLiCorr block lattice loss."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from verl_speco.backends.lilicorr_trainer_backend import LiLiCorrTrainingModel
from verl_speco.models.lilicorr import LiLiCorrConfig, LiLiCorrDraftModel
from verl_speco.trainer.base_trainer import DrafterBaseTrainer

HIDDEN = 32
VOCAB = 37
BLOCK = 4
CONTEXT_LAYERS = 2
SEQ = 8
N_BLOCKS = 2


def _tiny_model() -> tuple[LiLiCorrTrainingModel, torch.Tensor]:
    cfg = LiLiCorrConfig(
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
        num_anchors=N_BLOCKS,
        loss_decay_gamma=0.0,
        lilicorr_hidden_size=None,
        lilicorr_factor_dim=8,
        lilicorr_num_layers=1,
        lilicorr_num_heads=2,
        lilicorr_candidate_topk=8,
    )
    torch.manual_seed(0)
    model = LiLiCorrTrainingModel(
        draft_model=LiLiCorrDraftModel(cfg),
        block_size=BLOCK,
        num_anchors=N_BLOCKS,
        loss_decay_gamma=0.0,
        loss_mode="full_vocab",
    )
    lm_head_weight = torch.randn(VOCAB, HIDDEN) * 0.02
    return model, lm_head_weight


def _inputs(seed: int = 1):
    gen = torch.Generator().manual_seed(seed)
    bsz = 2
    draft_hidden = torch.randn(bsz, N_BLOCKS * BLOCK, HIDDEN, generator=gen)
    target_hidden = torch.randn(bsz, N_BLOCKS * BLOCK, HIDDEN, generator=gen)
    context_feature = torch.randn(bsz, SEQ - 2, HIDDEN, generator=gen)
    anchor_positions = torch.tensor([[1, 4], [1, 4]], dtype=torch.long)
    base_loss_mask = torch.ones(bsz, N_BLOCKS * BLOCK)
    valid_label_mask = torch.ones(bsz, N_BLOCKS * BLOCK, dtype=torch.bool)
    block_keep_mask = torch.ones(bsz, N_BLOCKS, dtype=torch.bool)
    return {
        "draft_hidden": draft_hidden,
        "lm_head_weight": None,
        "aligned_target_hidden": target_hidden,
        "base_loss_mask": base_loss_mask,
        "valid_label_mask": valid_label_mask,
        "block_keep_mask": block_keep_mask,
        "anchor_positions": anchor_positions,
        "context_feature": context_feature,
        "document_ids": None,
        "seq_len": SEQ,
        "target_hidden_is_raw": False,
    }


def _loss(model, lm_head_weight, **overrides):
    kwargs = _inputs()
    kwargs.update(overrides)
    kwargs["lm_head_weight"] = lm_head_weight
    return model._block_lattice_loss(**kwargs)[0]


def test_bsz2_loss_is_finite_and_gradients_flow():
    model, lm_head_weight = _tiny_model()
    kwargs = _inputs()
    kwargs["lm_head_weight"] = lm_head_weight
    kwargs["draft_hidden"].requires_grad_(True)
    loss, metrics = model._block_lattice_loss(**kwargs)
    assert torch.isfinite(loss)
    loss.backward()
    assert kwargs["draft_hidden"].grad is not None
    assert kwargs["draft_hidden"].grad.abs().sum() > 0
    assert model.draft_model.lilicorr.out_head.weight.grad is not None
    assert "lilicorr_ce_sum" in metrics


def test_bsz2_batch1_context_affects_loss():
    model, lm_head_weight = _tiny_model()
    context = _inputs()["context_feature"]
    loss_a = _loss(model, lm_head_weight)
    perturbed = context.clone()
    perturbed[1] += 100.0
    loss_b = _loss(model, lm_head_weight, context_feature=perturbed)
    assert not torch.allclose(loss_a, loss_b, atol=1e-4), (
        "batch 1 context must drive batch 1's anchor; old batch-0 indexing "
        "left the loss unchanged"
    )


def test_bsz2_batch0_context_affects_loss():
    model, lm_head_weight = _tiny_model()
    context = _inputs()["context_feature"]
    loss_a = _loss(model, lm_head_weight)
    perturbed = context.clone()
    perturbed[0] += 100.0
    loss_b = _loss(model, lm_head_weight, context_feature=perturbed)
    assert not torch.allclose(loss_a, loss_b, atol=1e-4)


def test_is_block_drafter_backend_includes_lilicorr():
    trainer = SimpleNamespace(backend=SimpleNamespace(model_type="lilicorr"))
    assert DrafterBaseTrainer._is_block_drafter_backend(trainer) is True


def test_bad_target_rows_are_excluded_from_lattice():
    model, lm_head_weight = _tiny_model()

    def metrics(**overrides):
        kwargs = _inputs()
        kwargs.update(overrides)
        kwargs["lm_head_weight"] = lm_head_weight
        with torch.no_grad():
            return model._block_lattice_loss(**kwargs)[1]

    full = metrics()
    masked = _inputs()["base_loss_mask"]
    masked[0, 1] = 0
    excluded = metrics(base_loss_mask=masked)
    assert (
        excluded["lilicorr_supervised_token_count"]
        < full["lilicorr_supervised_token_count"]
    )
