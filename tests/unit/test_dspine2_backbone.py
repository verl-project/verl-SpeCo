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
"""Full b8 replay from selected prefix state, without importing an inference engine."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from verl_speco.backends.dspine2_objective import full_loss
from verl_speco.backends.dspine2_trainer_backend import DSpine2TrainerBackend
from verl_speco.integration.dspine2 import QSA_LAYERS
from verl_speco.models.dspine2.backbone import DSpine2Full
from verl_speco.models.dspine2.decoder import delta_rule
from verl_speco.producer.dspine2_trace import TraceDataset, TraceWriter, snapshot_prefix


def inputs(config, batch, k):
    s = config["dspine2_config"]
    h, n = config["hidden_size"], s["qsa_num_heads"]
    d = h // n
    return dict(
        anchor=torch.arange(batch),
        position=torch.arange(batch) + 32,
        valid_prev=torch.ones(batch, dtype=torch.bool),
        h_prev=torch.randn(batch, h),
        aux_prev=torch.randn(batch, 5, h),
        kv=torch.randn(batch, 5, 2, k, s["qsa_num_kv_heads"], s["qsa_head_dim"]) * 0.2,
        kv_mask=torch.ones(batch, 5, k, dtype=torch.bool),
        state=torch.randn(batch, 2, 2 * n, d, d) * 0.1,
        boundary=torch.randn(batch, 2, 3, h),
        teacher=torch.randn(batch, 7, config["vocab_size"]),
    )


def recipe(source, root):
    return OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "model_path": str(source),
                    "checkpoint_path": str(root / "out"),
                    "training": dict(
                        mode="offline",
                        dspine2_mode="full",
                        dspine2_chunk_rows=2,
                        feature_store=dict(
                            type="dspine2_trace",
                            path=str(root / "traces"),
                            shuffle=True,
                            repeat=True,
                        ),
                        optimizer="adamw",
                        lr=0.001,
                        weight_decay=0.01,
                        adamw_betas=[0.9, 0.95],
                        lr_scheduler_type="constant",
                        lr_warmup_steps=0,
                        gradient_accumulation_steps=1,
                        strategy="ddp",
                        use_logits=False,
                        seed=77,
                        batch_size_per_gpu=2,
                        max_steps=2,
                        dspine2_resume_from=None,
                        save_interval_steps=1,
                        save_final_checkpoint=True,
                    ),
                }
            }
        }
    )


@pytest.fixture
def full(tmp_path):
    torch.manual_seed(17)
    source, target = tmp_path / "draft", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    c = dict(
        architectures=["Qwen4DSpine2DraftModel"],
        hidden_size=8,
        intermediate_size=12,
        rope_theta=10000,
        vocab_size=32,
        rms_norm_eps=1e-6,
        dspine2_config=dict(
            qsa_num_heads=2,
            qsa_num_kv_heads=1,
            qsa_head_dim=8,
            qsa_rotary_dim=4,
            qsp_num_heads=2,
            qsp_spine_dim=4,
            qsp_translator_rank=4,
            ctx_slot_rank=4,
            aux_fusion_rank=3,
            k_sel=3,
            conv_group_size=2,
            tail_num_heads=2,
            tail_intermediate_size=12,
            qsp_num_clusters=4,
            qsp_cluster_cap=8,
            qsp_core_k=4,
            qsp_top_clusters=2,
            pass1_topk_cand=8,
        ),
    )
    (source / "config.json").write_text(json.dumps(c))
    (target / "config.json").write_text(
        json.dumps(
            dict(
                model_type="qwen4_moe",
                hidden_size=8,
                vocab_size=32,
                num_hidden_layers=40,
                layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
            )
        )
    )
    state = DSpine2Full(c).state_dict()
    ids = torch.arange(32).view(4, 8).int()
    state.update(
        {
            "bridge." + k: v
            for k, v in dict(
                cluster_token_ids=ids,
                cluster_valid_mask=ids >= 0,
                cluster_is_novel=ids >= 4,
                core_ids=torch.arange(4),
                centroids_raw=torch.randn(4, 8),
                centroids_unit=torch.randn(4, 8),
            ).items()
        }
    )
    save_file(state, source / "model.safetensors")
    writer = TraceWriter(
        tmp_path / "traces",
        source,
        target,
        torch.randn(32, 8),
        torch.randn(32, 8),
        full=True,
    )
    x = inputs(c, 2, 3)
    x["kv_mask"][1, :, -1] = False
    writer.write(x, torch.randint(0, 32, (2, 8)), torch.tensor([8, 3]))
    backend = DSpine2TrainerBackend(recipe(source, tmp_path), None)
    data = TraceDataset(tmp_path / "traces", source, c, full=True)
    return backend, data


def test_full_gradients_checkpointing_and_causality(full):
    backend, data = full
    model, _ = backend.build_model()
    batch = data.batch([0, 1])
    vocab = data.vocab
    prev = torch.cat((batch["anchor"][:, None], batch["labels"][:, :-1]), 1)

    def run(recompute):
        model.zero_grad(set_to_none=True)
        outputs = model(batch, vocab, prev, recompute=recompute)
        loss, _, _ = full_loss(
            outputs,
            batch["teacher"],
            batch["labels"],
            torch.arange(7) < batch["lengths"][:, None],
            vocab,
            model.bridge.target_cluster,
            8,
            1 if recompute else 10,
        )
        loss.backward()
        gradients = {}
        for name, p in model.named_parameters():
            assert (
                p.grad is not None
                and torch.isfinite(p.grad).all()
                and p.grad.abs().max() > 0
            ), name
            gradients[name] = p.grad.clone()
        assert len(gradients) == 238
        return outputs[1].detach(), gradients

    baseline, gradients = run(False)
    actual, recomputed = run(True)
    torch.testing.assert_close(actual, baseline)
    torch.testing.assert_close(gradients, recomputed, atol=3e-5, rtol=1e-4)
    with torch.no_grad():
        prev[0, 4:] = (prev[0, 4:] + 1) % 32
        batch["kv"][1, :, :, -1].fill_(99)
        batch["teacher"].normal_()
        result = model(batch, vocab, prev)[1]
        torch.testing.assert_close(result[0, :4], baseline[0, :4])
        torch.testing.assert_close(result[1], baseline[1])
        single = model(data.batch([1]), vocab, prev[1:])[1]
        torch.testing.assert_close(single[0], baseline[1], atol=1e-5, rtol=1e-4)


def test_full_training_resume_and_export(full, tmp_path):
    backend, data = full
    with pytest.raises(ValueError, match="trace format"):
        TraceDataset(tmp_path / "traces", backend.source, backend.config)
    assert backend.run(device="cpu", rank=0, world_size=1)["optimizer_steps"] == 2
    backend.training.dspine2_resume_from = str(tmp_path / "out/draft_step_1")
    backend.drafter.checkpoint_path = str(tmp_path / "resumed")
    backend.run(device="cpu", rank=0, world_size=1)
    dest = tmp_path / "resumed/draft_step_2"
    exported = load_file(dest / "model.safetensors")
    original = load_file(backend.source / "model.safetensors")
    expected = load_file(tmp_path / "out/draft_step_2/model.safetensors")
    assert exported.keys() == original.keys() == expected.keys()
    assert all(torch.equal(exported[k], expected[k]) for k in exported)
    assert sum(torch.equal(original[k], v) for k, v in exported.items()) == 6
    reloaded = DSpine2TrainerBackend(recipe(dest, tmp_path), None)
    reloaded.build_model()


def test_gdn_matches_wy_and_gradients():
    torch.manual_seed(8)
    q, k, v = [
        torch.randn(1, 7, 2, 4, dtype=torch.double, requires_grad=True)
        for _ in range(3)
    ]
    decay, beta = [
        torch.rand(1, 7, 2, dtype=torch.double, requires_grad=True) for _ in range(2)
    ]
    state = torch.randn(1, 2, 4, 4, dtype=torch.double, requires_grad=True)
    actual = delta_rule(q, k, v, decay, beta, state)
    # Independent chunkwise WY solve as in Tencent's _gdn_state_wy7_gated_norm_kernel.
    qt, kt, vt = [x.transpose(1, 2) for x in (q, k, v)]
    gate = beta.transpose(1, 2).unsqueeze(-1)
    cumulative = decay.transpose(1, 2).cumprod(-1).unsqueeze(-1)
    ratios = (cumulative / cumulative.transpose(-1, -2)).tril()
    lower = ((kt @ kt.transpose(-1, -2)) * gate * ratios).tril(-1)
    delta = torch.linalg.solve_triangular(
        lower + torch.eye(7), gate * (vt - cumulative * (kt @ state)), upper=False
    )
    expected = (
        cumulative * (qt @ state) + ((qt @ kt.transpose(-1, -2)) * ratios) @ delta
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
    args = (q, k, v, decay, beta, state)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), args),
        torch.autograd.grad(expected.sum(), args),
    )


def test_worker_snapshot_precedes_verify_and_masks_padding():
    plain = torch.arange(24).view(6, 1, 4).float()
    hnd = plain.view(2, 3, 1, 4).transpose(1, 2)
    desc = SimpleNamespace(
        is_hnd=True,
        page_size=3,
        kv_quant_mode=0,
        k_buf=hnd,
        v_buf=hnd,
        k_global_scale=2.0,
        v_global_scale=1.0,
    )
    state = torch.arange(16).view(2, 2, 2, 2).float()
    worker = SimpleNamespace(
        _g_valid_prev=torch.tensor([True, False]),
        _g_anc_tok=torch.tensor([1, 2]),
        _g_anc_pos=torch.tensor([13, 0]),
        _g_h_prev=torch.randn(2, 4),
        _g_aux_prev=torch.randn(2, 5, 4),
        _qsa_kv_descs=dict.fromkeys(QSA_LAYERS, desc),
        _g_qsa_sel=torch.tensor([[4, 0, -1], [1, 0, 2]]).expand(5, -1, -1),
        _g_qsa_cnt=torch.tensor([2, 0]).expand(5, -1),
        _g_mamba_slots=torch.tensor([1, -1]),
        _gdn_ssm_pools={34: state, 38: state},
        _g_bnd34=torch.ones(2, 3, 4),
        _g_bnd38=torch.ones(2, 3, 4),
        _g_bnd_val=torch.tensor([[False, True, True], [False] * 3]),
    )
    trace = snapshot_prefix(worker, 2)
    desc.is_hnd = False
    desc.k_buf = desc.v_buf = plain.to(torch.float8_e4m3fn)
    flat = snapshot_prefix(worker, 2)
    assert flat["kv"][0, 0, 0, 0, 0].float().tolist() == [32, 32, 36, 40]
    plain.zero_()
    state.zero_()
    worker._g_anc_tok.zero_()
    assert trace["anchor"].tolist() == [1, 2]
    assert trace["state"][0, 0, 0].tolist() == [[8, 10], [9, 11]]
    assert trace["kv"][0, 0, 0, 0, 0].tolist() == [32, 34, 36, 38]
    assert not trace["kv"][1].any() and not trace["boundary"][:, :, 0].any()
    assert not trace["state"][1].any()
    desc.kv_quant_mode = 1
    with pytest.raises(ValueError, match="FP4"):
        snapshot_prefix(worker, 2)


def test_released_backbone_backward(tmp_path):
    """Opt in on machines with space for FP32 parameters and their gradients."""
    if not (root := os.environ.get("DSPINE2_BACKBONE_ROOT")):
        pytest.skip("Requires real weights and ~7 GiB of available CPU memory")
    torch.manual_seed(17)
    backend = DSpine2TrainerBackend(recipe(Path(root) / "drafter", tmp_path), None)
    model, c = backend.build_model()
    assert len(model.state_dict()) == 238
    x = inputs(c, 1, 3)
    h, size = c["hidden_size"], c["vocab_size"]
    # Overlapping synthetic rows cover every cluster ID without allocating
    # two 248320 x 2048 FP32 matrices. Use 2048 classes for the loss probe.
    vocab = {
        k: (torch.randn(h + size) * 0.02).unfold(0, h, 1)[:size]
        for k in ("head", "embedding")
    }
    previous = torch.arange(7)[None]
    targets = previous + 1
    outputs = model(x, vocab, previous)
    head = {key: value[:2048].contiguous() for key, value in vocab.items()}
    loss, _, _ = full_loss(
        outputs,
        x["teacher"][:, :, :2048],
        targets,
        torch.ones_like(targets, dtype=torch.bool),
        head,
        model.bridge.target_cluster,
        1024,
        2,
    )
    assert torch.isfinite(loss)
    (loss / 7).backward()
    for name, p in model.named_parameters():
        assert (
            p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.abs().max() > 0
        ), name
    before = model.layers[0].qsa_reader.q_proj.weight[0].detach().clone()
    torch.optim.SGD(model.parameters(), lr=1e-3, foreach=False).step()
    assert not torch.equal(model.layers[0].qsa_reader.q_proj.weight[0], before)


def test_refinement_masks_are_independent_and_differentiable():
    """Check the #220 CE/mass cases and exact gradients against dense scoring."""
    from verl_speco.backends.dspine2_objective import _project_rows

    head = torch.eye(4)
    hidden = torch.tensor([[4.0, 3.0, 2.0, 1.0]] * 3, requires_grad=True)
    teacher = torch.tensor(
        [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [-50.0, -60.0, 20.0, 10.0]]
    )
    refined = torch.tensor([[2.0, -3.0, 1.0, 1.0]] * 3, requires_grad=True)
    labels = torch.tensor([1, 3, 0])
    ce, l1, pce, pl1, covered, mass, correct = _project_rows(
        hidden, refined, teacher, labels, head, 2
    )
    assert covered.tolist() == [True, False, True]
    assert mass.tolist() == [True, True, False]
    assert correct.tolist() == [False, False, True]
    actual = 0.1 * (ce.mean() + pce[covered].mean()) + 0.9 * (
        l1.mean() + pl1[mass].mean()
    )
    expected = -0.1 * (
        hidden.log_softmax(-1)[range(3), labels].mean()
        + refined[[0, 2], :2].log_softmax(-1)[[0, 1], [1, 0]].mean()
    )
    expected += 0.9 * (
        (hidden.softmax(-1) - teacher.softmax(-1)).abs().sum(-1).mean()
        + (refined[:2, :2].softmax(-1) - teacher[:2, :2].softmax(-1))
        .abs()
        .sum(-1)
        .mean()
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (hidden, refined)),
        torch.autograd.grad(expected, (hidden, refined)),
    )


def test_full_no_candidates_keeps_backbone_supervision(full):
    backend, data = full
    model, _ = backend.build_model()
    batch = data.batch([0, 1])
    with torch.no_grad():
        prev = torch.cat((batch["anchor"][:, None], batch["labels"][:, :-1]), dim=1)
        hidden = model(batch, data.vocab, prev)[0]
        logits = hidden @ data.vocab["head"].T
        batch["labels"] = logits.argmin(-1)
        batch["teacher"].fill_(-100)
        batch["teacher"].scatter_(-1, batch["labels"].unsqueeze(-1), 100)
    loss, covered, _, n = backend.compute_loss(model, batch, data.vocab, "cpu")
    assert covered == 0 and n == 10 and torch.isfinite(loss)
    loss.backward()
    assert model.layers[0].mlp.up_proj.weight.grad.abs().sum() > 0
    assert model.tail_corrector.pfx_o.weight.grad.abs().sum() == 0


def test_distributed_masks_match_concatenated_gradients(full, monkeypatch):
    """Exercise the DDP math even on Windows builds without a Gloo transport."""
    from verl_speco.backends import dspine2_objective

    backend, data = full
    model, _ = backend.build_model()
    batch = data.batch([0, 1])
    valid = torch.arange(7) < batch["lengths"][:, None]
    previous = torch.cat((batch["anchor"][:, None], batch["labels"][:, :-1]), dim=1)
    outputs = model(batch, data.vocab, previous)
    detached = tuple(t.detach().requires_grad_() for t in outputs)
    top = (detached[0].detach() @ data.vocab["head"].T).argsort(dim=-1, descending=True)
    # One rank has all hard labels covered, the other misses every one.
    labels = torch.stack((top[0, :, 0], top[1, :, -1]))
    teacher = torch.full_like(batch["teacher"], -80.0).scatter_(
        -1, labels[..., None], 80.0
    )
    options = (data.vocab, model.bridge.target_cluster, 8, 3)
    combined, _, _ = full_loss(detached, teacher, labels, valid, *options)
    expected = torch.autograd.grad(combined / valid.sum(), detached)
    contributions = []
    monkeypatch.setattr(
        dspine2_objective.dist,
        "all_reduce",
        lambda values: contributions.append(values.clone()),
    )

    def local(i):
        parts = tuple(
            t[i : i + 1] if j < 2 else t[:, i : i + 1] for j, t in enumerate(detached)
        )
        return full_loss(
            parts,
            teacher[i : i + 1],
            labels[i : i + 1],
            valid[i : i + 1],
            *options,
            distributed=True,
        )[0]

    local(0)
    local(1)
    assert contributions[0][1] == 7 and contributions[1][1] == 0
    total = sum(contributions)
    monkeypatch.setattr(
        dspine2_objective.dist, "all_reduce", lambda values: values.copy_(total)
    )
    actual = torch.autograd.grad((local(0) + local(1)) / valid.sum(), detached)
    torch.testing.assert_close(actual, expected)


def test_malformed_cluster_table_rejected(full):
    backend, _ = full
    file = backend.source / "model.safetensors"
    weights = {key: t.clone() for key, t in load_file(file).items()}
    weights["bridge.cluster_token_ids"][0, 0] = 2
    save_file(weights, file)
    with pytest.raises(ValueError, match="cluster partition"):
        backend.build_model()
