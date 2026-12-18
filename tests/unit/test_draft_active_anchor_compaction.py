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
from copy import deepcopy

import pytest
import torch
from standalone_test_utils import collect_gloo_workers, gloo_process_group

from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


def _training_model(algorithm, num_anchors=16, block_size=4):
    common = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=32,
        num_context_layers=2,
        target_hidden_size=32,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=128,
    )
    if algorithm == "dflash":
        return DFlashTrainingModel(
            DFlashDraftModel(DFlashConfig(**common)),
            block_size=block_size,
            num_anchors=num_anchors,
        )
    if algorithm == "dflash2":
        return DFlash2TrainingModel(
            DFlash2DraftModel(
                DFlash2Config(
                    **common,
                    block_size=block_size,
                    num_anchors=num_anchors,
                    conv_group_size=16,
                    selector_rank=8,
                    selector_top_k=8,
                )
            ),
            block_size=block_size,
            num_anchors=num_anchors,
        )
    return DSparkTrainingModel(
        DSparkDraftModel(
            DSparkConfig(
                **common,
                block_size=block_size,
                num_anchors=num_anchors,
                markov_rank=8,
            )
        ),
        block_size=block_size,
        num_anchors=num_anchors,
        l1_loss_alpha=0.5,
        ce_loss_alpha=0.5,
    )


def _devices_and_dtypes():
    cases = [("cpu", torch.float32)]
    if hasattr(torch, "npu") and torch.npu.is_available():
        cases.extend([("npu", torch.float32), ("npu", torch.bfloat16)])
    return cases


def _disable_compaction(monkeypatch, reference):
    monkeypatch.setattr(
        reference, "_compact_active_anchors", lambda a, k, *aux: (a, k, aux)
    )


@pytest.mark.parametrize("algorithm", ["dflash", "dspark", "dflash2"])
@pytest.mark.parametrize("device,dtype", _devices_and_dtypes())
@pytest.mark.parametrize(
    "layout",
    ["short_response", "multi_sample_imbalanced", "non_contiguous_preselected"],
)
def test_active_anchor_compaction_preserves_outputs_and_gradients(
    algorithm, device, dtype, layout, monkeypatch
):
    torch.manual_seed(123)
    model = _training_model(algorithm, num_anchors=16, block_size=4).to(device)
    reference = deepcopy(model)
    _disable_compaction(monkeypatch, reference)

    bsz, seq_len = 2, 48
    ids = torch.randint(0, 31, (bsz, seq_len), device=device)
    hidden = [
        torch.randn(bsz, seq_len, 32, device=device, dtype=dtype) for _ in range(2)
    ]
    target = torch.randn(bsz, seq_len, 32, device=device, dtype=dtype)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    kwargs = dict(
        input_ids=ids,
        hidden_states_list=hidden,
        loss_mask=mask,
        lm_head_weight=torch.randn(32, 32, device=device) / 6,
        target_last_hidden_states=target,
    )
    if layout == "short_response":
        mask[:, -8:] = 1
        expected_blocks = 7 if algorithm == "dspark" else 5
    elif layout == "multi_sample_imbalanced":
        mask[0, -12:] = 1
        mask[1, -5:] = 1
        expected_blocks = 11 if algorithm == "dspark" else 9
    else:
        mask[:, 16:] = 1
        anchors = torch.zeros(bsz, 16, dtype=torch.long, device=device)
        keep = torch.zeros(bsz, 16, dtype=torch.bool, device=device)
        anchors[0, 2], keep[0, 2] = 20, True
        anchors[0, 9], keep[0, 9] = 28, True
        anchors[1, 5], keep[1, 5] = 24, True
        kwargs["preselected_anchor_positions"] = anchors
        kwargs["preselected_anchor_keep_mask"] = keep
        expected_blocks = 3

    seen = {}

    def record_forward(module, args, inputs, output):
        seen["draft_tokens"] = inputs["draft_position_ids"].shape[1]

    handle = model.draft_model.register_forward_hook(record_forward, with_kwargs=True)
    try:
        with torch.autocast(
            device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
        ):
            torch.manual_seed(99)
            expected = reference(**kwargs)
            torch.manual_seed(99)
            actual = model(**kwargs)
        expected[0].backward()
        actual[0].backward()
    finally:
        handle.remove()

    assert seen["draft_tokens"] == expected_blocks * 4
    torch.testing.assert_close(actual[4], expected[4], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    if algorithm != "dspark":
        torch.testing.assert_close(
            actual[5]["masked_rows"], expected[5]["masked_rows"], rtol=0, atol=0
        )
    tol = 2e-3 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual[0], expected[0], rtol=tol, atol=tol)
    torch.testing.assert_close(actual[2], expected[2], rtol=tol, atol=tol)

    diff_sq, ref_sq = 0.0, 0.0
    for (name, p), (ref_name, q) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == ref_name
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            diff_sq += (p.grad.float() - q.grad.float()).square().sum().item()
            ref_sq += q.grad.float().square().sum().item()
    assert ref_sq > 0
    assert (diff_sq / ref_sq) ** 0.5 < (0.015 if dtype == torch.bfloat16 else 2e-4)


@pytest.mark.parametrize("algorithm", ["dflash", "dspark", "dflash2"])
def test_active_anchor_compaction_guards_and_empty_batch(algorithm, monkeypatch):
    model = _training_model(algorithm, num_anchors=16, block_size=4)
    anchors = torch.tensor([[10, 12, 0, 0], [0, 0, 0, 0]])
    keep = torch.tensor([[True, True, False, False], [False, False, False, False]])
    comp_a, comp_k, _ = model._compact_active_anchors(anchors, keep)
    assert comp_a.shape == (2, 2)
    assert comp_k.shape == (2, 2)

    with monkeypatch.context() as patch:
        patch.setattr(torch.compiler, "is_compiling", lambda: True)
        full_a, full_k, _ = model._compact_active_anchors(anchors, keep)
        assert full_a.shape == (2, 4) and full_k.shape == (2, 4)

    with monkeypatch.context() as patch:
        patch.setattr(torch.jit, "is_tracing", lambda: True)
        full_a, full_k, _ = model._compact_active_anchors(anchors, keep)
        assert full_a.shape == (2, 4) and full_k.shape == (2, 4)

    model.draft_model._balance = True
    full_a, full_k, _ = model._compact_active_anchors(anchors, keep)
    assert full_a.shape == (2, 4) and full_k.shape == (2, 4)
    model.eval()
    eval_a, eval_k, _ = model._compact_active_anchors(anchors, keep)
    assert eval_a.shape == (2, 2) and eval_k.shape == (2, 2)
    model.train()
    model.draft_model._balance = False

    # All-empty batch retains 1 dummy block with zero loss and finite zero gradients.
    seen = {}

    def _record_empty(module, args, kw, out):
        seen["len"] = kw["draft_position_ids"].shape[1]

    model.draft_model.register_forward_hook(_record_empty, with_kwargs=True)
    ids = torch.randint(0, 31, (1, 32))
    hidden = [torch.randn(1, 32, 32) for _ in range(2)]
    out = model(
        input_ids=ids,
        hidden_states_list=hidden,
        loss_mask=torch.zeros_like(ids, dtype=torch.float32),
        lm_head_weight=torch.randn(32, 32) / 6,
        target_last_hidden_states=torch.randn(1, 32, 32),
    )
    out[0].backward()
    assert seen["len"] == 4
    assert float(out[0].detach()) == 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all()
            assert torch.count_nonzero(p.grad) == 0


@pytest.mark.parametrize("algorithm", ["dflash", "dspark"])
def test_active_anchor_compaction_with_opd_objective(algorithm, monkeypatch):
    torch.manual_seed(55)
    common = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=32,
        num_context_layers=2,
        target_hidden_size=32,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    opd_cfg = {
        "enable": True,
        "anchor_planner": "mixed",
        "random_anchor_ratio": 0.25,
        "loss": "ce",
    }
    if algorithm == "dflash":
        model = DFlashTrainingModel(
            DFlashDraftModel(DFlashConfig(**common)),
            block_size=4,
            num_anchors=16,
            drafter_opd_config=opd_cfg,
        )
    else:
        model = DSparkTrainingModel(
            DSparkDraftModel(
                DSparkConfig(**common, block_size=4, num_anchors=16, markov_rank=8)
            ),
            block_size=4,
            num_anchors=16,
            l1_loss_alpha=0.0,
            ce_loss_alpha=1.0,
            drafter_opd_config=opd_cfg,
        )
    reference = deepcopy(model)
    _disable_compaction(monkeypatch, reference)

    seq_len = 32
    ids = torch.randint(0, 31, (1, seq_len))
    hidden = [torch.randn(1, seq_len, 32) for _ in range(2)]
    mask = torch.zeros(1, seq_len, dtype=torch.float32)
    mask[:, -8:] = 1
    opd_trace = torch.full((1, seq_len, 3), -1, dtype=torch.long)
    opd_trace[0, 24] = torch.tensor([1, 3, 1])
    opd_trace[0, 27] = torch.tensor([2, 3, 0])
    weight = torch.randn(32, 32) / 6

    seen = {}

    def _record_opd(module, args, kw, out):
        seen["len"] = kw["draft_position_ids"].shape[1]

    model.draft_model.register_forward_hook(_record_opd, with_kwargs=True)
    torch.manual_seed(77)
    expected = reference(ids, hidden, mask, weight, opd_trace=opd_trace)
    torch.manual_seed(77)
    actual = model(ids, hidden, mask, weight, opd_trace=opd_trace)
    expected[0].backward()
    actual[0].backward()

    assert seen["len"] < 16 * 4
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=2e-5)
    for (_, p), (_, q) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-5)


def _compaction_ddp_worker(rank, port, algorithm, strategy, results):
    import torch.distributed as dist

    torch.set_num_threads(1)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=60):
        torch.manual_seed(11)
        raw = _training_model(algorithm, num_anchors=16, block_size=4)
        reference = deepcopy(raw)
        seen = []
        raw.draft_model.register_forward_hook(
            lambda m, a, kw, o: seen.append(kw["draft_position_ids"].shape[1]),
            with_kwargs=True,
        )
        if strategy == "ddp":
            model = torch.nn.parallel.DistributedDataParallel(
                raw, broadcast_buffers=False
            )
            owner = model.module
        else:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            mesh = init_device_mesh("cpu", (2,))
            for layer in raw.draft_model.layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(raw, mesh=mesh)
            model = owner = raw

        inputs = dict(
            input_ids=torch.arange(1, 33).remainder(31).unsqueeze(0),
            hidden_states_list=[torch.randn(1, 32, 32) for _ in range(2)],
            lm_head_weight=torch.randn(32, 32) / 6,
            target_last_hidden_states=torch.randn(1, 32, 32),
        )
        supervised = torch.zeros(1, 32)
        supervised[:, -8:] = 1
        rng = torch.get_rng_state()
        if rank == 0:
            ref_out = reference(**inputs, loss_mask=supervised)
            ref_out[0].backward()
            torch.set_rng_state(rng)
        out = model(
            **inputs,
            loss_mask=supervised if rank == 0 else torch.zeros_like(supervised),
        )
        assert len(seen) == 1
        expected_len = (5 if algorithm != "dspark" else 7) * 4
        assert seen[0] == (expected_len if rank == 0 else 4)
        tokens = (
            (
                out[5]["ce_weighted_token_count"]
                if algorithm == "dspark"
                else out[4].sum()
            )
            .detach()
            .clone()
        )
        global_tokens = tokens.clone()
        dist.all_reduce(global_tokens)
        (out[0] * (tokens / global_tokens.clamp_min(1.0)) * 2).backward()
        max_diff = 0.0
        for p, q in zip(owner.parameters(), reference.parameters(), strict=True):
            if q.grad is not None or hasattr(p.grad, "full_tensor"):
                grad = (
                    p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
                )
                if rank == 0 and q.grad is not None:
                    max_diff = max(max_diff, float((grad - q.grad).abs().max()))
        results.put((rank, max_diff))


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
@pytest.mark.parametrize("algorithm", ["dflash", "dspark"])
@pytest.mark.parametrize("strategy", ["ddp", "fsdp2"])
def test_active_anchor_compaction_with_empty_rank_ddp_fsdp2(algorithm, strategy):
    rows = collect_gloo_workers(
        _compaction_ddp_worker,
        lambda rank, port, results: (rank, port, algorithm, strategy, results),
        timeout=60,
    )
    assert max(diff for _, diff in rows) < 1e-5
