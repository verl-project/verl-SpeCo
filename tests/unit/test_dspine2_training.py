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
"""CPU replay, causal scoring, optimizer resume and full checkpoint round-trip."""

import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from verl_speco.backends.factory import build_trainer_backend
from verl_speco.models.dspine2.modeling_dspine2 import DSpine2Tail, shortlist_loss
from verl_speco.producer.dspine2_trace import TraceDataset, TraceWriter


@pytest.fixture
def setup(tmp_path):
    torch.manual_seed(11)
    config = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "hidden_size": 8,
        "vocab_size": 32,
        "rms_norm_eps": 1e-6,
        "dspine2_config": {
            "pass1_topk_cand": 4,
            "qsp_spine_dim": 4,
            "qsp_translator_rank": 3,
            "tail_intermediate_size": 12,
            "tail_num_heads": 2,
        },
    }
    target = {
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 8,
            "vocab_size": 32,
            "num_hidden_layers": 40,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        },
    }
    source, verifier, traces = [
        tmp_path / name for name in ("draft", "target", "traces")
    ]
    for folder, obj in [(source, config), (verifier, target)]:
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(obj))
    state = DSpine2Tail(config).bfloat16().state_dict()
    state["bridge.core_ids"] = torch.arange(8)
    state["layers.0.mlp.up_proj.weight"] = torch.randn(12, 8)
    save_file(state, source / "model.safetensors")
    writer = TraceWriter(
        traces, source, verifier, torch.randn(32, 8), torch.randn(32, 8)
    )
    for _ in range(2):
        candidates = (
            torch.arange(4).expand(7, 2, -1) + torch.tensor([0, 4])[None, :, None]
        )
        labels = candidates[:, :, 2].T.contiguous()
        labels[0, 1] = 11  # rejected proposal, bonus outside the shortlist
        labels[0, 2:] = -1  # uncommitted garbage must be ignored
        writer.write(
            (
                torch.tensor([1, 5]),
                torch.randn(2, 7, 8),
                torch.randn(2, 7, 8),
                torch.randn(2, 7, 4),
                candidates,
            ),
            torch.cat((labels, torch.tensor([[-1], [12]])), dim=-1),
            torch.tensor([2, 8]),
        )
    training = dict(
        mode="offline",
        max_steps=2,
        batch_size_per_gpu=2,
        seed=123,
        feature_store=dict(
            type="dspine2_trace", path=str(traces), shuffle=True, repeat=True
        ),
        optimizer="adamw",
        adamw_betas=[0.9, 0.95],
        lr=0.01,
        weight_decay=0.01,
        gradient_accumulation_steps=1,
        lr_scheduler_type="constant",
        lr_warmup_steps=0,
        strategy=None,
        use_logits=False,
        save_interval_steps=1,
        save_final_checkpoint=True,
        dspine2_chunk_rows=2,
        dspine2_resume_from=None,
    )
    drafter = dict(
        model_path=str(source),
        checkpoint_path=str(tmp_path / "out"),
        speculative_algorithm="DSPINE2",
        training=training,
    )
    return OmegaConf.create(
        {"actor_rollout_ref": {"model": {}, "rollout": {"drafter": drafter}}}
    )


def test_forward_matches_incremental_prefix_and_separate_samples(setup):
    draft = setup.actor_rollout_ref.rollout.drafter
    config = json.loads((Path(draft.model_path) / "config.json").read_text())
    model = DSpine2Tail(config)
    inputs = [torch.randn(2, 7, dim) for dim in (8, 8, 4, 8, 8)]
    result = model(*inputs)
    # Reference one slot at a time, with explicit prefix state per sample.
    tail, bridge = model.tail_corrector, model.bridge
    for row in range(2):
        keys, values = [], []
        for i in range(7):
            h, ehat, u, emb, weight = [x[row, i] for x in inputs]
            innov = torch.cat((bridge.innov_norm(emb - ehat), bridge.spine_norm(u)))
            h = h + bridge.innov_up(torch.nn.functional.silu(bridge.innov_down(innov)))
            x = torch.cat((tail.h_norm(h), tail.embed_norm(emb), tail.lm_norm(weight)))
            m = h + tail.down_proj(
                tail.up_proj(x) * torch.nn.functional.silu(tail.gate_proj(x))
            )
            norm = tail.pfx_norm(m)
            keys.append(tail.pfx_k(norm).view(2, 4))
            values.append(tail.pfx_v(norm).view(2, 4))
            scores = (tail.pfx_q(norm).view(2, 4) * torch.stack(keys)).sum(-1) / 2
            scores -= torch.arange(i, -1, -1)[:, None] * torch.tensor([0.25, 0.5])
            out = (scores.softmax(0).unsqueeze(-1) * torch.stack(values)).sum(0)
            torch.testing.assert_close(result[row, i], m + tail.pfx_o(out.flatten()))


def test_trace_alignment_and_chunk_gradients(setup):
    backend = build_trainer_backend(setup.actor_rollout_ref, None)
    data = TraceDataset(
        backend.training.feature_store.path, backend.source, backend.config
    )
    batch = data.batch([0, 1])
    assert batch["labels"].tolist() == [[2, 11, 0, 0, 0, 0, 0], [6] * 7]
    assert batch["lengths"].tolist() == [2, 7]
    assert batch["candidates"][1, 0].tolist() == [4, 5, 6, 7]
    x = torch.randn(2, 7, 8, requires_grad=True)
    head = data.vocab["head"]
    valid = torch.arange(7) < batch["lengths"][:, None]
    loss, n, _ = shortlist_loss(x, batch["candidates"], batch["labels"], valid, head, 2)
    assert n == 8
    ref_x = torch.cat((x[0, :1], x[1]))
    weights = torch.stack([head[:4]] + [head[4:8]] * 7)
    reference = torch.nn.functional.cross_entropy(
        torch.einsum("bh,bkh->bk", ref_x, weights), torch.full((8,), 2), reduction="sum"
    )
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss, x)[0], torch.autograd.grad(reference, x)[0]
    )


def test_train_resume_export(setup, tmp_path, monkeypatch):
    from ci.run_manual_example import (
        DSPINE2_TRAIN,
        STANDALONE_EXPORTS,
        _standalone_result,
    )
    from verl_speco.trainer import draft_training_loop as loop

    monkeypatch.setattr(loop, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(loop, "_init_distributed", lambda: (0, 0, 1))
    draft = setup.actor_rollout_ref.rollout.drafter
    cfg = draft.training
    result = loop.run_standalone_draft_training(setup)
    assert result["optimizer_steps"] == 2
    cfg.dspine2_resume_from = str(tmp_path / "out/draft_step_1")
    draft.checkpoint_path = str(tmp_path / "resumed")
    assert loop.run_standalone_draft_training(setup) == result
    new = tmp_path / "resumed/draft_step_2"
    assert _standalone_result(new, 2, STANDALONE_EXPORTS[DSPINE2_TRAIN])["completed"]
    old = load_file(Path(draft.model_path) / "model.safetensors")
    expected = load_file(tmp_path / "out/draft_step_2/model.safetensors")
    actual = load_file(new / "model.safetensors")
    assert old.keys() == expected.keys() == actual.keys()
    for key in expected:
        assert torch.equal(actual[key], expected[key])
        assert actual[key].dtype == old[key].dtype
    for key in ("bridge.core_ids", "layers.0.mlp.up_proj.weight"):
        assert torch.equal(old[key], actual[key])
    assert not torch.equal(
        old["tail_corrector.pfx_o.weight"], actual["tail_corrector.pfx_o.weight"]
    )
    cfg.lr *= 2
    with pytest.raises(ValueError, match="recipe changed"):
        loop.run_standalone_draft_training(setup)
    draft.model_path = str(new)
    build_trainer_backend(setup.actor_rollout_ref, None).build_model()


@pytest.mark.parametrize("empty_rank", [False, True])
def test_uneven_rank_gradients_match_global_mean(setup, empty_rank):
    from verl_speco.backends.dspine2_trainer_backend import _ddp_loss

    backend = build_trainer_backend(setup.actor_rollout_ref, None)
    data = TraceDataset(
        backend.training.feature_store.path, backend.source, backend.config
    )
    model, _ = backend.build_model()

    def score(rows):
        batch = data.batch(rows)
        if empty_rank and 0 in rows:
            batch["labels"][0].fill_(15)
        return backend.compute_loss(model, batch, data.vocab, "cpu")[:2]

    loss, n = score([0, 1])
    assert n == (7 if empty_rank else 8)
    expected = torch.autograd.grad(loss / n, model.parameters())
    local = [score([i]) for i in range(2)]
    count = torch.tensor(sum(size for _, size in local))
    grads = [
        torch.autograd.grad(_ddp_loss(value, count, 2), model.parameters())
        for value, _ in local
    ]
    for a, b, want in zip(*grads, expected, strict=True):
        torch.testing.assert_close((a + b) / 2, want)


def _run_ddp(rank, config, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=90),
    )
    try:
        backend = build_trainer_backend(config.actor_rollout_ref, None)
        backend.run(device="cpu", rank=rank, world_size=2)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires CPU Gloo")
def test_two_ranks_match_global_batch(setup, tmp_path):
    if sys.platform == "win32":
        # Some Windows wheels expose Gloo but have no transport compiled in.
        try:
            dist.ProcessGroupGloo(dist.FileStore(str(tmp_path / "probe"), 1), 0, 1)
        except RuntimeError as exc:
            if "unsupported gloo device" in str(exc):
                pytest.skip(str(exc))
            raise
    draft = setup.actor_rollout_ref.rollout.drafter
    cfg = draft.training
    cfg.batch_size_per_gpu = 1
    cfg.feature_store.shuffle = False
    # Rank 0 supervises one slot and rank 1 supervises seven.
    torch.multiprocessing.spawn(
        _run_ddp, args=(setup, (tmp_path / "gloo").as_uri()), nprocs=2
    )
    cfg.batch_size_per_gpu = 2
    draft.checkpoint_path = str(tmp_path / "baseline")
    backend = build_trainer_backend(setup.actor_rollout_ref, None)
    backend.run(device="cpu", rank=0, world_size=1)

    def state(folder):
        return torch.load(
            tmp_path / folder / "draft_step_2/resume.pt", weights_only=True
        )

    single, ddp = state("baseline"), state("out")
    assert single["consumed"] == ddp["consumed"] == 4
    torch.testing.assert_close(ddp["model"], single["model"], atol=2e-6, rtol=1e-5)


def test_no_supervised_tokens_never_advances_optimizer(setup, tmp_path):
    backend = build_trainer_backend(setup.actor_rollout_ref, None)
    for path in Path(backend.training.feature_store.path).glob("block-*.safetensors"):
        from safetensors import safe_open

        with safe_open(path, framework="pt") as source:
            meta = source.metadata()
            data = {k: source.get_tensor(k).clone() for k in source.keys()}
        data["labels"].fill_(15)
        save_file(data, path, metadata=meta)
    with pytest.raises(ValueError, match="No verified tokens"):
        backend.run(device="cpu", rank=0, world_size=1)
    assert not (tmp_path / "out").exists()


def test_source_change_prevents_export(setup, tmp_path):
    backend = build_trainer_backend(setup.actor_rollout_ref, None)
    model, _ = backend.build_model()
    (backend.source / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="source changed"):
        backend.save(
            model, torch.optim.AdamW(model.parameters()), {"trace": "test"}, 1, 1
        )
    assert not (tmp_path / "out/draft_step_1").exists()


def test_reject_mixed_targets_and_partial_weights(setup):
    backend = build_trainer_backend(setup.actor_rollout_ref, None)
    root = Path(backend.training.feature_store.path)
    save_file({"head": torch.randn(32, 8)}, root / "vocab.safetensors")
    with pytest.raises(ValueError, match="vocabulary changed"):
        TraceDataset(root, backend.source, backend.config)
    path = backend.source / "model.safetensors"
    save_file({"tail_corrector.pfx_k.weight": torch.ones(8, 8)}, path)
    with pytest.raises(ValueError, match="tail mismatch"):
        backend.build_model()


def test_released_checkpoint_tail_update_and_roundtrip(tmp_path):
    """Optional 1.2 GB real drafter, synthetic inputs, no Qwen4 target weights."""
    import os

    from safetensors import safe_open

    if not (root := os.environ.get("DSPINE2_REFERENCE_ROOT")):
        pytest.skip("Requires the local Tencent DSpine2 b8 checkpoint")
    source = Path(root) / "drafter"
    if not (source / "model.safetensors").is_file():
        pytest.skip("Reference directory contains configs only")
    cfg = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "DSPINE2",
                    "model_path": str(source),
                    "checkpoint_path": str(tmp_path),
                    "training": {
                        "mode": "offline",
                        "feature_store": {"type": "dspine2_trace"},
                        "dspine2_chunk_rows": 1,
                    },
                }
            }
        }
    )
    backend = build_trainer_backend(cfg, None)
    model, config = backend.build_model()
    assert len(model.state_dict()) == 15
    h, k = config["hidden_size"], config["dspine2_config"]["pass1_topk_cand"]
    torch.manual_seed(10)
    # All IDs are in the first K rows, so a small frozen vocabulary suffices.
    vocab = {"embedding": torch.randn(k, h) * 0.02, "head": torch.randn(k, h) * 0.02}
    batch = dict(
        hidden=torch.randn(1, 7, h),
        predicted=torch.randn(1, 7, h) * 0.02,
        spine=torch.randn(1, 7, 512),
        candidates=torch.arange(k).expand(1, 7, k),
        anchor=torch.tensor([0]),
        labels=torch.arange(1, 8)[None],
        lengths=torch.tensor([7]),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)
    loss, count, _, _ = backend.compute_loss(model, batch, vocab, "cpu")
    assert torch.isfinite(loss) and count == 7
    (loss / count).backward()
    for name, p in model.named_parameters():
        assert (
            p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.abs().sum() > 0
        ), name
    optim.step()
    optim.zero_grad(set_to_none=True)
    export = backend.save(model, optim, {"trace": "synthetic"}, 1, 1)
    with (
        safe_open(source / "model.safetensors", framework="pt") as before,
        safe_open(export / "model.safetensors", framework="pt") as after,
    ):
        assert len(after.keys()) == 244 and after.keys() == before.keys()
        changed = {
            key
            for key in after.keys()
            if not torch.equal(before.get_tensor(key), after.get_tensor(key))
        }
        # Small RMSNorm updates can disappear on BF16 export. They must
        # survive in FP32 master weights, while all 229 frozen keys stay exact.
        assert changed and changed <= set(model.state_dict())
        for key, value in model.state_dict().items():
            assert not torch.equal(value, before.get_tensor(key).float()), key
            assert torch.equal(
                after.get_tensor(key), value.to(before.get_tensor(key).dtype)
            )
    cfg.rollout.drafter.model_path = str(export)
    rebuilt, _ = build_trainer_backend(cfg, None).build_model()
    for key, value in rebuilt.state_dict().items():
        assert torch.equal(value, model.state_dict()[key].bfloat16().float())
