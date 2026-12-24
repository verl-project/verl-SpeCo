# SPDX-License-Identifier: Apache-2.0
"""Packed-document isolation and execution-only memory optimizations."""

from copy import deepcopy
from contextlib import nullcontext

import pytest
import torch

from verl_speco.models.dspark import DSparkConfig
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dspark import DSparkDraftModel
from verl_speco.trainer.standalone_batch_prepare import _pack


def config(**extra):
    values = dict(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        block_size=2,
        num_anchors=2,
        target_hidden_size=8,
        num_target_layers=4,
        target_num_hidden_layers=4,
        num_context_layers=1,
        target_layer_ids=[1],
        vocab_size=16,
        markov_rank=4,
        mask_token_id=15,
        max_position_embeddings=32,
        confidence_head_alpha=0.2,
    )
    return DSparkConfig(**{**values, **extra})


def packed_data(lengths=(9, 11, 7, 13), block_size=2):
    chunks = [
        dict(
            input_ids=torch.randint(1, 15, (length,)),
            hidden_states=torch.randn(length, 8),
            target_last_hidden_states=torch.randn(length, 8),
            loss_mask=torch.ones(length),
            position_ids=torch.arange(length),
        )
        for length in lengths
    ]
    batch = _pack(chunks, block_size, 0, cast_hidden_bfloat=False, flatten_hidden=False)
    return dict(
        input_ids=batch["input_ids"],
        hidden_states_list=[batch["hidden_states"]],
        target_last_hidden_states=batch["target_last_hidden_states"],
        loss_mask=batch["loss_mask"],
        document_ids=batch["document_ids"],
        lm_head_weight=torch.randn(16, 8),
    )


def training_model(kind="gqa", **options):
    cfg = config(
        draft_attn=kind,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        num_anchors=8,
    )
    draft = DSparkDraftModel(cfg)
    draft.freeze_embedding()
    return DSparkTrainingModel(
        draft,
        block_size=2,
        num_anchors=8,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        confidence_head_alpha=1.0,
        distribution_loss_impl="eager",
        force_dense_attention=True,
        confidence_target_mode="probabilistic",
        **options,
    )


@pytest.mark.parametrize("kind", ["gqa", "mla"])
@pytest.mark.parametrize("source", ["labels", "target_argmax"])
@pytest.mark.parametrize("amp", [False, True])
def test_chunked_packed_loss_and_all_gradients_match_reference(kind, source, amp):
    torch.manual_seed(718)
    model = training_model(kind, loss_chunk_size=3, ce_target_source=source)
    reference = deepcopy(model)
    reference.loss_chunk_size = 0
    data = packed_data()
    outputs = []
    for current in [model, reference]:
        torch.manual_seed(912)
        with torch.autocast("cpu", dtype=torch.bfloat16) if amp else nullcontext():
            output = current(**data)
        output[0].backward()
        outputs.append(output)
    tolerance = dict(atol=2e-3, rtol=3e-2) if amp else dict(atol=2e-6, rtol=2e-5)
    for got, want in zip(outputs[0][:5], outputs[1][:5], strict=True):
        torch.testing.assert_close(got, want, **tolerance)
    for name in outputs[0][5]:
        torch.testing.assert_close(
            outputs[0][5][name], outputs[1][5][name], **tolerance
        )
    for (name, param), (_, other) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if param.requires_grad:
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, other.grad, **tolerance, msg=name)


@pytest.mark.parametrize("lk_type", ["alpha", "neg_log_overlap", "adaptive_hybrid"])
@pytest.mark.parametrize("weight_mode", ["fixed_exp_decay", "dpace"])
def test_chunking_preserves_global_loss_normalization(lk_type, weight_mode):
    torch.manual_seed(62)
    model = training_model(
        loss_chunk_size=3,
        lk_loss_alpha=0.3,
        lk_loss_type=lk_type,
        per_position_loss_weight=weight_mode,
    )
    reference = deepcopy(model)
    reference.loss_chunk_size = 0
    data = packed_data()
    losses = []
    for current in [model, reference]:
        torch.manual_seed(19)
        loss = current(**data)[0]
        loss.backward()
        losses.append(loss)
    torch.testing.assert_close(*losses, atol=2e-6, rtol=2e-5)
    for (name, p), (_, q) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if p.requires_grad:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5, msg=name)


def test_packed_empty_supervision_has_zero_gradients():
    model = training_model(loss_chunk_size=3)
    data = packed_data()
    data["loss_mask"].zero_()
    loss = model(**data)[0]
    assert loss.item() == 0
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
            assert not p.grad.count_nonzero(), name
