# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest
import torch
import torch.distributed as dist

from mla_test_utils import mla_training_inputs, wrap_mla_draft
from standalone_test_utils import collect_gloo_workers, gloo_process_group
from verl_speco.models.dflash.draft_attention import (
    inspect_target_attention,
    select_draft_attention,
)
from verl_speco.models.dflash.draft_attention.cache import cache_bytes
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.draft_attention_runtime import UnsupportedDraftRuntime, validate_runtime


def config(**extra):
    params = dict(
        draft_attn="mamba2_block",
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        mamba_head_dim=4,
        mamba_state_size=5,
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
    return DSparkConfig(**{**params, **extra})


def test_selection_and_storage():
    profile = inspect_target_attention(
        dict(num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
    )
    assert (
        select_draft_attention(profile, draft_model="dspark", mode="target").name
        == "gqa"
    )
    spec = select_draft_attention(profile, draft_model="dspark", mode="mamba2_block")
    assert (
        spec.name == "mamba2_block" and spec.config_kwargs["num_key_value_heads"] == 1
    )
    with pytest.raises(ValueError):
        select_draft_attention(profile, draft_model="dflash", mode="mamba2_block")
    for invalid in [
        dict(sliding_window=4),
        dict(mamba_head_dim=3),
        dict(mamba_version=2),
    ]:
        with pytest.raises(ValueError):
            config(**invalid)
    cfg = config()
    assert cache_bytes(cfg, 1) == cache_bytes(cfg, 9000) == 2 * (4 * 8 * 5 + 2 * 3 * 13)
    with pytest.raises(ValueError):
        cache_bytes(cfg, 1, tp_size=2)
    for platform in ["vllm", "vllm_ascend"]:
        with pytest.raises(UnsupportedDraftRuntime):
            validate_runtime("dspark", cfg.to_dict(), platform)


@pytest.mark.parametrize("width", [1, 4])
def test_scan_matches_incremental_and_gradients(width):
    torch.manual_seed(22)
    layer = DSparkDraftModel(config(mamba_conv_width=width)).layers[0].self_attn
    layer.chunk_size = 3
    ref = deepcopy(layer)
    context = torch.randn(2, 11, 8, requires_grad=True)
    query = torch.randn(2, 10, 8, requires_grad=True)
    anchors = torch.tensor([[10, 3, 3, 0, 99], [7, 8, 6, 1, 4]])
    keep = anchors < 11

    def run(ctx):
        return layer(query, ctx, None, None, block_layout=(anchors, keep)).view(
            2, 5, 2, 8
        )

    output = run(context)
    altered = context.detach().clone()
    altered[:, 3:] += 20
    torch.testing.assert_close(run(altered)[0, 1:4], output[0, 1:4])
    q = query.detach().clone().requires_grad_()
    ctx = context.detach().clone().requires_grad_()
    expected = []
    for row in range(2):
        results = []
        for idx, end in enumerate(anchors[row].tolist()):
            block = q[row, 2 * idx : 2 * idx + 2]
            if end >= 11:
                results.append(torch.zeros_like(block))
                continue
            state = ref.initial_state()
            for token in ctx[row, :end]:
                state = ref.append_context(state, token[None])
            snapshot = tuple(t.clone() for t in state)
            results.append(ref.propose(state, block[None])[0])
            torch.testing.assert_close(state, snapshot, rtol=0, atol=0)
        expected.append(torch.stack(results))
    expected = torch.stack(expected)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)
    grad = torch.randn_like(output)
    output.backward(grad)
    expected.backward(grad)
    for got, want in zip(
        [context, query, *layer.parameters()], [ctx, q, *ref.parameters()], strict=True
    ):
        assert got.grad is not None
        torch.testing.assert_close(got.grad, want.grad, atol=1e-5, rtol=1e-4)


def test_training_reload(tmp_path):
    torch.manual_seed(4)
    model = wrap_mla_draft(DSparkDraftModel(config()))
    data = mla_training_inputs()
    model(**data, document_ids=torch.zeros_like(data["input_ids"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model(**data)[0].backward()
    optimizer.step()
    model.draft_model.save_pretrained(tmp_path)
    cfg = DSparkConfig.from_dspark_pretrained(tmp_path)
    assert cfg.architectures == ["DSparkMambaBlockTrainingModel"]
    from safetensors.torch import load_file

    restored = DSparkDraftModel(cfg)
    restored.load_state_dict(load_file(tmp_path / "model.safetensors"), strict=True)
    other = wrap_mla_draft(restored)
    torch.manual_seed(78)
    expected = model(**data)
    torch.manual_seed(78)
    torch.testing.assert_close(other(**data)[:5], expected[:5], rtol=0, atol=0)


def test_overfit_and_empty_supervision():
    torch.manual_seed(173)
    model = wrap_mla_draft(DSparkDraftModel(config()))
    data = mla_training_inputs()
    data.update(
        preselected_anchor_positions=torch.tensor([[2, 5]]),
        preselected_anchor_keep_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    losses = []
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss = model(**data)[0]
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    data["preselected_anchor_keep_mask"].zero_()
    data["loss_mask"].zero_()
    optimizer.zero_grad(set_to_none=True)
    loss = model(**data)[0]
    assert loss.item() == 0
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None and not p.grad.count_nonzero()


def test_bfloat16_long_gap():
    torch.manual_seed(44)
    layer = DSparkDraftModel(config()).layers[0].self_attn
    ctx = torch.randn(1, 192, 8)
    anchors = torch.tensor([[175, 160]])
    blocks = torch.randn(1, 4, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = layer(blocks, ctx, None, None, block_layout=(anchors, anchors >= 0))
        state = layer.append_context(layer.initial_state(), ctx[0, :175])
        assert state[0].dtype == torch.float32
        torch.testing.assert_close(
            output[:, :2], layer.propose(state, blocks[:, :2]), atol=0.01, rtol=0.01
        )
    output.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()
    )


def _worker(rank, port, results, packed=False):
    torch.set_num_threads(1)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=90):
        torch.manual_seed(23)
        raw = wrap_mla_draft(DSparkDraftModel(config()))
        ref = deepcopy(raw)
        if packed:
            raw.loss_chunk_size = 3
            ref.draft_model.mamba_gradient_checkpointing = False
        ddp = torch.nn.parallel.DistributedDataParallel(raw, broadcast_buffers=False)
        optimizers = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (ddp, ref)]
        for step in range(2):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            torch.manual_seed(57 + step)
            data = mla_training_inputs()
            data.update(
                preselected_anchor_positions=torch.tensor([[2, 5], [2, 5]]),
                preselected_anchor_keep_mask=torch.ones(2, 2, dtype=torch.bool),
            )
            for key in ["input_ids", "loss_mask", "target_last_hidden_states"]:
                data[key] = data[key].repeat_interleave(2, 0)
            data["hidden_states_list"] = [torch.randn(2, 9, 8)]
            if packed:
                data["document_ids"] = torch.tensor([[0] * 4 + [1] * 5] * 2)
                data["preselected_anchor_positions"] = torch.tensor([[1, 5]] * 2)
            ref(**data)[0].backward()
            local = {
                k: v[rank : rank + 1]
                if torch.is_tensor(v) and k != "lm_head_weight"
                else v
                for k, v in data.items()
            }
            local["hidden_states_list"] = [
                data["hidden_states_list"][0][rank : rank + 1]
            ]
            ddp(**local)[0].backward()
            for p, q in zip(raw.parameters(), ref.parameters(), strict=True):
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)
            for opt in optimizers:
                opt.step()
            torch.testing.assert_close(
                raw.state_dict(), ref.state_dict(), atol=1e-5, rtol=1e-4
            )
        results.put((rank, step + 1))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("packed", [False, True])
def test_two_rank_dspark(packed):
    assert sorted(
        collect_gloo_workers(_worker, lambda r, p, q: (r, p, q, packed), timeout=160)
    ) == [(0, 2), (1, 2)]
