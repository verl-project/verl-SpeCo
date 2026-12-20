# SPDX-License-Identifier: Apache-2.0
"""Packed-document isolation and execution-only memory optimizations."""

from copy import deepcopy
from contextlib import nullcontext

import pytest
import torch

from test_mamba_block import config
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dspark import DSparkDraftModel
from verl_speco.trainer.standalone_batch_prepare import _pack


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_packed_fp32_inputs_under_bf16_autocast(device, recompute, empty):
    """FP32 residuals may reach attention even while projections use BF16."""
    from torch.utils.checkpoint import checkpoint

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(412)
    layer = DSparkDraftModel(config()).layers[0].self_attn.to(device)
    reference = deepcopy(layer)
    context = torch.randn(1, 12, 8, device=device, requires_grad=True)
    queries = torch.randn(1, 6, 8, device=device, requires_grad=True)
    ctx = context.detach().clone().requires_grad_()
    qry = queries.detach().clone().requires_grad_()
    anchors = torch.tensor([[1, 7, 99]], device=device)
    keep = torch.tensor([[not empty, not empty, False]], device=device)
    docs = torch.tensor([[0] * 5 + [-1] + [1] * 5 + [-1]], device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        inputs = dict(block_layout=(anchors, keep, docs))
        if recompute:
            got = checkpoint(
                layer, queries, context, None, None, **inputs, use_reentrant=False
            )
        else:
            got = layer(queries, context, None, None, **inputs)
        if empty:
            dummy = reference._sequence(
                ctx[0, :1],
                qry[0, :2].unsqueeze(0),
                anchors.new_zeros(1),
                keep.new_zeros(1),
            )
            want = dummy.new_zeros(qry.shape) + dummy.sum() * 0
        else:
            first = reference._sequence(
                ctx[0, :5], qry[0, :2].unsqueeze(0), anchors[0, :1], keep[0, :1]
            )
            second = reference._sequence(
                ctx[0, 6:11],
                qry[0, 2:4].unsqueeze(0),
                anchors[0, 1:2] - 6,
                keep[0, 1:2],
            )
            want = torch.cat((first, second, torch.zeros_like(first)), dim=1)
    assert queries.dtype == torch.float32
    assert got.dtype == want.dtype == torch.bfloat16
    torch.testing.assert_close(got, want, atol=0, rtol=0)
    upstream = torch.randn_like(got)
    got.backward(upstream)
    want.backward(upstream)
    for a, b in zip(
        [context, queries, *layer.parameters()],
        [ctx, qry, *reference.parameters()],
        strict=True,
    ):
        assert a.grad is not None
        torch.testing.assert_close(a.grad, b.grad, atol=2e-3, rtol=3e-2)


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


def training_model(kind="mamba2_block", **options):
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


@pytest.mark.parametrize("width", [1, 4])
def test_packed_attention_matches_independent_documents_and_gradients(width):
    torch.manual_seed(412)
    layer = DSparkDraftModel(config(mamba_conv_width=width)).layers[0].self_attn
    layer.chunk_size = 3
    reference = deepcopy(layer)
    context = torch.randn(1, 14, 8, requires_grad=True)
    queries = torch.randn(1, 10, 8, requires_grad=True)
    docs = torch.tensor([[4] * 5 + [-1] * 2 + [9] * 6 + [-1]])
    anchors = torch.tensor([[11, 2, 7, 0, 99]])
    keep = torch.tensor([[True, True, True, True, False]])
    got = layer(queries, context, None, None, block_layout=(anchors, keep, docs))
    ctx = context.detach().clone().requires_grad_()
    qry = queries.detach().clone().requires_grad_()
    expected = []
    for i, anchor in enumerate(anchors[0].tolist()):
        if not keep[0, i]:
            expected.append(torch.zeros_like(qry[0, i * 2 : i * 2 + 2]))
            continue
        start = 7 if anchor >= 7 else 0
        state = reference.initial_state()
        for token in ctx[0, start:anchor]:
            state = reference.append_context(state, token[None])
        expected.append(reference.propose(state, qry[:, i * 2 : i * 2 + 2])[0])
    want = torch.cat(expected).unsqueeze(0)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    upstream = torch.randn_like(got)
    got.backward(upstream)
    want.backward(upstream)
    for a, b in zip(
        [context, queries, *layer.parameters()],
        [ctx, qry, *reference.parameters()],
        strict=True,
    ):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-4)
    assert not context.grad[0, 5:7].count_nonzero()

    # Earlier documents, alignment padding and the anchor's future are invisible.
    changed = context.detach().clone()
    changed[:, :7] += 100
    changed[:, 11:] -= 100
    other = layer(
        queries.detach(), changed, None, None, block_layout=(anchors, keep, docs)
    )
    torch.testing.assert_close(other[:, :2], got[:, :2], atol=0, rtol=0)


@pytest.mark.parametrize("invalid", ["padding", "repeated", "shape"])
def test_reject_invalid_documents(invalid):
    layer = DSparkDraftModel(config()).layers[0].self_attn
    docs = torch.tensor([[0, 0, -1, 1, 1, 1]])
    anchors = torch.tensor([[1, 4]])
    if invalid == "padding":
        anchors[0, 0] = 2
    elif invalid == "repeated":
        docs[0, 4:] = 0
    else:
        docs = docs[:, :-1]
    with pytest.raises(ValueError):
        layer(
            torch.randn(1, 4, 8),
            torch.randn(1, 6, 8),
            None,
            None,
            block_layout=(anchors, anchors >= 0, docs),
        )


@pytest.mark.parametrize("kind", ["gqa", "mla", "mamba2_block"])
@pytest.mark.parametrize("source", ["labels", "target_argmax"])
@pytest.mark.parametrize("amp", [False, True])
def test_chunked_packed_loss_and_all_gradients_match_reference(kind, source, amp):
    torch.manual_seed(718)
    model = training_model(kind, loss_chunk_size=3, ce_target_source=source)
    reference = deepcopy(model)
    reference.loss_chunk_size = 0
    reference.draft_model.mamba_gradient_checkpointing = False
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


def test_full_anchor_budget_reduces_saved_storage_without_changing_gradients():
    """Keep four documents, 512 anchors and block size 8; only shrink width/vocab."""
    torch.manual_seed(36)
    cfg = config(block_size=8, num_anchors=512, max_position_embeddings=1024)
    draft = DSparkDraftModel(cfg)
    draft.freeze_embedding()
    model = DSparkTrainingModel(
        draft,
        block_size=8,
        num_anchors=512,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        confidence_head_alpha=1.0,
        confidence_target_mode="probabilistic",
        distribution_loss_impl="eager",
        loss_chunk_size=256,
    )
    reference = deepcopy(model)
    reference.loss_chunk_size = 0
    reference.draft_model.mamba_gradient_checkpointing = False
    data = packed_data((137, 141, 149, 157), 8)
    retained = []
    results = []
    for current in [model, reference]:
        storages = {}
        parameters = {p.untyped_storage().data_ptr() for p in current.parameters()}

        def save(tensor):
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in parameters:
                storages[storage.data_ptr()] = storage.nbytes()
            return tensor

        torch.manual_seed(763)
        with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
            result = current(**data)
            retained.append(sum(storages.values()))
            result[0].backward()
        results.append(result)
    torch.testing.assert_close(results[0][0], results[1][0], atol=2e-6, rtol=2e-5)
    assert results[0][5]["active_target_count"] > 3000
    assert retained[0] < retained[1] * 0.65, retained
    print(f"saved storage: optimized={retained[0]} reference={retained[1]} bytes")
    for (name, p), (_, q) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if p.requires_grad:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=3e-5, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("fused", [False, True])
def test_cuda_chunked_loss_gradients_and_peak_memory(fused):
    from verl_speco.ops.dspark_fused_loss import fused_loss_capability

    if fused and not fused_loss_capability(torch.device("cuda")).available:
        pytest.skip("Native fused loss unavailable")
    torch.manual_seed(921)
    model = training_model(loss_chunk_size=3).cuda()
    model.distribution_loss_impl = "fused" if fused else "eager"
    reference = deepcopy(model)
    reference.loss_chunk_size = 0
    reference.draft_model.mamba_gradient_checkpointing = False
    data = packed_data()
    data = {
        key: [item.cuda() for item in value]
        if isinstance(value, list)
        else value.cuda()
        for key, value in data.items()
    }
    outputs = []
    peaks = []
    for current in (model, reference):
        torch.manual_seed(623)
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = current(**data)
        result[0].backward()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - start)
        outputs.append(result)
    torch.testing.assert_close(outputs[0][0], outputs[1][0], atol=2e-3, rtol=3e-2)
    for (name, p), (_, q) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        if p.requires_grad:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-3, rtol=3e-2, msg=name)
    # Tiny CUDA allocations/workspaces have coarse granularity. The CPU test
    # carries the deterministic retained-storage assertion; report GPU peaks.
    print(
        f"CUDA fused={fused} peak delta bytes optimized={peaks[0]} reference={peaks[1]}"
    )
