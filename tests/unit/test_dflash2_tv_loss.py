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
"""Unit tests for DFlash2 TV / Bebop e2e TV loss, layout routing, and enrichment."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _tiny_dflash2_config(**overrides):
    from verl_speco.models.dflash2 import DFlash2Config

    kwargs = dict(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=24,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=23,
        block_size=4,
        num_anchors=4,
        conv_kernel_size=2,
        conv_group_size=4,
        selector_rank=6,
        selector_top_k=5,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )
    kwargs.update(overrides)
    return DFlash2Config(**kwargs)


def _load_enrich_module():
    script_path = (
        Path(__file__).resolve().parents[2]
        / "tools"
        / "enrich_dflash2_shard_last_hidden.py"
    )
    spec = importlib.util.spec_from_file_location(
        "enrich_dflash2_shard_last_hidden", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dflash2_e2e_tv_loss_matches_bebop_eq13_and_backprops() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    torch.manual_seed(42)
    config = _tiny_dflash2_config()
    draft_model = DFlash2DraftModel(config)
    bsz, seq_len = 2, 12
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    target_last_hidden = torch.randn(bsz, seq_len, config.hidden_size)
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.float32)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)
    temperature = 0.8

    model = DFlash2TrainingModel(
        draft_model=draft_model,
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        ce_loss_alpha=0.0,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        tv_temperature=temperature,
        tv_chunk_size=3,
        distribution_loss_impl="eager",
        selector_loss_weight=0.0,
    )

    torch.manual_seed(7)
    loss, _, _, _, _, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )

    assert torch.isfinite(loss)
    assert float(diagnostics["tv_token_count"]) > 0
    assert float(diagnostics["tv_e2e_block_count"]) > 0
    expected_accept_len = float(diagnostics["tv_e2e_accept_len_sum"]) / float(
        diagnostics["tv_e2e_block_count"]
    )
    # With full valid blocks of size 4 (3 drafted tokens), e2e_tv = 1 - E[L] / 3.
    assert float(loss) == pytest.approx(1.0 - expected_accept_len / 3.0, rel=1e-5)

    loss.backward()
    assert model.draft_model.fc.weight.grad is not None
    assert torch.isfinite(model.draft_model.fc.weight.grad).all()
    assert model.draft_model.fc.weight.grad.abs().sum().item() > 0


def test_dflash2_per_step_tv_and_hybrid_ce_tv_combine_cleanly() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    config = _tiny_dflash2_config()
    bsz, seq_len = 2, 12
    torch.manual_seed(11)
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    target_last_hidden = torch.randn(bsz, seq_len, config.hidden_size)
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.float32)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)

    def run(ce_alpha: float, tv_alpha: float):
        torch.manual_seed(100)
        draft = DFlash2DraftModel(config)
        model = DFlash2TrainingModel(
            draft_model=draft,
            block_size=config.block_size,
            num_anchors=config.num_anchors,
            ce_loss_alpha=ce_alpha,
            tv_loss_alpha=tv_alpha,
            tv_loss_type="tv",
            tv_temperature=0.8,
            distribution_loss_impl="eager",
            selector_loss_weight=0.0,
        )
        torch.manual_seed(200)
        return model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
            target_last_hidden_states=target_last_hidden,
        )

    ce_only, _, _, _, _, _ = run(1.0, 0.0)
    tv_only, _, _, _, _, _ = run(0.0, 1.0)
    hybrid, _, _, _, _, diag = run(0.2, 0.8)

    assert float(hybrid) == pytest.approx(
        0.2 * float(ce_only) + 0.8 * float(tv_only), rel=1e-5
    )
    assert float(diag["tv_weighted_token_count"]) > 0
    assert float(diag["tv_loss_sum"]) / float(
        diag["tv_weighted_token_count"]
    ) == pytest.approx(float(tv_only), rel=1e-5)


def test_dflash2_tv_loss_requires_target_last_hidden_states() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    config = _tiny_dflash2_config()
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        ce_loss_alpha=0.0,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        distribution_loss_impl="eager",
    )
    bsz, seq_len = 1, 10
    with pytest.raises(ValueError, match="target_last_hidden_states"):
        model(
            input_ids=torch.randint(0, config.vocab_size, (bsz, seq_len)),
            hidden_states_list=[
                torch.randn(bsz, seq_len, config.target_hidden_size)
                for _ in config.target_layer_ids
            ],
            loss_mask=torch.ones(bsz, seq_len),
            lm_head_weight=torch.randn(config.vocab_size, config.hidden_size),
            target_last_hidden_states=None,
        )


def test_dflash2_selector_tv_loss_matches_exact_topk_tv_and_detaches_backbone() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    torch.manual_seed(5)
    config = _tiny_dflash2_config()
    temp = 0.8
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        selector_loss_weight=1.0,
        selector_loss_type="tv",
        selector_tv_temperature=temp,
    )

    n_rows = 8
    active_hidden = torch.randn(n_rows, config.hidden_size, requires_grad=True)
    active_logits = torch.randn(n_rows, config.vocab_size, requires_grad=True)
    active_target_hidden = torch.randn(n_rows, config.hidden_size)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)
    bsz, n_blocks = 1, 2
    safe_label_indices = torch.arange(1, 1 + n_blocks * config.block_size).reshape(
        bsz, n_blocks, config.block_size
    )
    active_mask = torch.ones(bsz * n_blocks * config.block_size, dtype=torch.bool)
    input_ids = torch.randint(0, config.vocab_size, (bsz, n_rows + 1))

    loss, metrics = model._auxiliary_loss(
        input_ids=input_ids,
        safe_label_indices=safe_label_indices,
        active_mask=active_mask,
        active_hidden=active_hidden,
        active_logits=active_logits,
        active_targets=torch.randint(0, config.vocab_size, (n_rows,)),
        active_weights=torch.ones(n_rows),
        active_target_hidden=active_target_hidden,
        lm_head_weight=lm_head_weight,
    )
    assert loss is not None and torch.isfinite(loss)
    assert "selector_loss" in metrics

    # Cross-check exact full-vocab TV distance of the top-k selector distribution.
    with torch.no_grad():
        unary, cands = torch.topk(
            active_logits.detach(), config.selector_top_k, dim=-1, sorted=False
        )
        preds = torch.gather(input_ids, 1, (safe_label_indices - 1).reshape(bsz, -1))
        scores = model.draft_model.candidate_selector.pair_scores(
            active_hidden.detach(), unary.float(), cands, preds.reshape(-1)
        )
        q_sel = torch.softmax(scores.float() / temp, dim=-1)
        p_full = torch.softmax(
            torch.nn.functional.linear(active_target_hidden, lm_head_weight).float()
            / temp,
            dim=-1,
        )
        p_cand = torch.gather(p_full, -1, cands)
        expected = (1.0 - torch.minimum(q_sel, p_cand).sum(dim=-1)).mean()
        torch.testing.assert_close(loss, expected)

    loss.backward()
    assert active_hidden.grad is None
    assert active_logits.grad is None
    assert (
        model.draft_model.candidate_selector.hidden_projection.weight.grad is not None
    )


def test_resolve_drafter_hidden_states_layout_for_dflash2_tv() -> None:
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
    )

    assert resolve_drafter_hidden_states_layout("DFLASH2", {}) == "dflash_aux"
    assert (
        resolve_drafter_hidden_states_layout("DFLASH2", {"dflash2_tv_loss_alpha": 1.0})
        == "dflash_aux_plus_last"
    )
    assert (
        resolve_drafter_hidden_states_layout(
            "DFLASH2",
            {"dflash2_tv_loss_alpha": 0.0, "dflash_tv_loss_alpha": 1.0},
        )
        == "dflash_aux"
    )
    assert (
        resolve_drafter_hidden_states_layout(
            "DFLASH2",
            {"dflash2_selector_loss_weight": 1.0, "dflash2_selector_loss_type": "tv"},
        )
        == "dflash_aux_plus_last"
    )
    assert (
        resolve_drafter_hidden_states_layout("DFLASH", {"dflash_tv_loss_alpha": 0.5})
        == "dflash_aux_plus_last"
    )


def test_enrich_dflash2_shard_last_hidden_roundtrip_and_sanity_gate(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.trainer.feature_store import (
        DraftFeatureSample,
        TorchShardFeatureStore,
    )

    enrich = _load_enrich_module()

    vocab_size, hidden_size, n_ctx = 16, 8, 2
    # Deterministic backbone + lm_head where position t predicts token (t+1)%vocab.
    class _FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
            torch.nn.init.orthogonal_(self.embed_tokens.weight)

        def forward(
            self,
            input_ids,
            attention_mask=None,
            use_cache=False,
            return_dict=True,
        ):
            # Map token id -> embedding of next token id to match input_ids[1:].
            next_tok = (input_ids + 1) % vocab_size
            out = self.embed_tokens(next_tok)
            return type("Out", (), {"last_hidden_state": out})()

    backbone = _FakeBackbone().eval()
    lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(backbone.embed_tokens.weight)

    in_dir = tmp_path / "feature_in"
    out_dir = tmp_path / "feature_out"
    src = TorchShardFeatureStore(
        in_dir,
        max_samples_per_shard=2,
        metadata={"algorithm": "DFLASH2", "hidden_states_layout": "dflash_aux"},
    )
    for idx in range(4):
        seq_len = 6 + idx
        ids = torch.arange(seq_len, dtype=torch.long) % vocab_size
        mask = torch.zeros(seq_len, dtype=torch.float32)
        mask[2:] = 1.0
        aux = torch.randn(seq_len, n_ctx * hidden_size, dtype=torch.bfloat16)
        src.write_many(
            [
                DraftFeatureSample(
                    input_ids=ids,
                    loss_mask=mask,
                    hidden_states=aux,
                    algorithm="DFLASH2",
                    metadata={
                        "sample_id": f"s-{idx}",
                        "hidden_states_layout": "dflash_aux",
                    },
                )
            ]
        )
    src.flush()

    # First enrich 2 samples, then resume for the remaining 2.
    s1 = enrich.enrich_store(
        input_store_path=in_dir,
        output_store_path=out_dir,
        backbone=backbone,
        lm_head=lm_head,
        hidden_size=hidden_size,
        batch_size=2,
        limit=2,
        sanity_check_samples=2,
        min_sanity_top5=0.9,
    )
    assert s1["newly_enriched"] == 2
    assert s1["sanity_top1_acc"] == pytest.approx(1.0)

    s2 = enrich.enrich_store(
        input_store_path=in_dir,
        output_store_path=out_dir,
        backbone=backbone,
        lm_head=lm_head,
        hidden_size=hidden_size,
        batch_size=2,
        resume=True,
        sanity_check_samples=2,
        min_sanity_top5=0.9,
    )
    assert s2["resumed_samples"] == 2
    assert s2["newly_enriched"] == 2
    assert s2["total_samples"] == 4

    dst = TorchShardFeatureStore(out_dir, read_only=True, strict_schema=True)
    keys = list(dst.iter_keys(shuffle=False))
    assert len(keys) == 4
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["hidden_states_layout"] == "dflash_aux_plus_last"

    # Confirm DFlash2TrainerBackend.preprocess_individual_items unpacks aux + last.
    backend = DFlash2TrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DFLASH2",
                        "training": {"dflash_max_window": 64},
                    }
                },
                "model": {"path": ""},
            }
        ),
        None,
    )
    cfg = _tiny_dflash2_config(
        hidden_size=hidden_size,
        target_hidden_size=hidden_size,
        num_context_layers=n_ctx,
        vocab_size=vocab_size,
    )
    item = dst.read(keys[0]).to_training_item()
    assert item["hidden_states"].shape == (6, (n_ctx + 1) * hidden_size)
    pre = backend.preprocess_individual_items([item], torch.device("cpu"), cfg)
    assert pre["h_states"][0].shape == (6, n_ctx * hidden_size)
    assert pre["target_last_h_states"][0].shape == (6, hidden_size)

    # Sanity check spanning multiple batches must fail closed without committing
    # any corrupt shard or manifest entry that a subsequent --resume would skip.
    bad_dir = tmp_path / "feature_bad"
    bad_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    with torch.no_grad():
        bad_head.weight.copy_(-backbone.embed_tokens.weight)
    with pytest.raises(RuntimeError, match="sanity check failed"):
        enrich.enrich_store(
            input_store_path=in_dir,
            output_store_path=bad_dir,
            backbone=backbone,
            lm_head=bad_head,
            hidden_size=hidden_size,
            batch_size=2,
            max_samples_per_shard=2,
            sanity_check_samples=4,
            min_sanity_top5=0.9,
        )
    assert not (bad_dir / "manifest.jsonl").exists()
    assert not list(bad_dir.glob("*.pt"))

    recovered = enrich.enrich_store(
        input_store_path=in_dir,
        output_store_path=bad_dir,
        backbone=backbone,
        lm_head=lm_head,
        hidden_size=hidden_size,
        batch_size=2,
        max_samples_per_shard=2,
        resume=True,
        sanity_check_samples=4,
        min_sanity_top5=0.9,
    )
    assert recovered["resumed_samples"] == 0
    assert recovered["newly_enriched"] == 4
    assert recovered["total_samples"] == 4


def test_dflash2_e2e_tv_zero_front_position_weight_preserves_gradients() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    torch.manual_seed(23)
    config = _tiny_dflash2_config()
    draft_model = DFlash2DraftModel(config)
    bsz, seq_len = 2, 12
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    target_last_hidden = torch.randn(bsz, seq_len, config.hidden_size)
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.float32)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)

    model = DFlash2TrainingModel(
        draft_model=draft_model,
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        front_position_count=1,
        front_position_weight=0.0,
        ce_loss_alpha=0.0,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        tv_temperature=1.0,
        tv_chunk_size=3,
        distribution_loss_impl="eager",
        selector_loss_weight=0.0,
    )

    torch.manual_seed(9)
    loss, _, _, _, _, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )

    assert torch.isfinite(loss)
    assert float(loss) > 0.0
    assert float(diagnostics["tv_loss_sum"]) > 0.0
    assert float(diagnostics["tv_e2e_block_count"]) > 0.0
    assert float(diagnostics["tv_weighted_token_count"]) > 0.0

    loss.backward()
    assert model.draft_model.fc.weight.grad is not None
    assert torch.isfinite(model.draft_model.fc.weight.grad).all()
    assert model.draft_model.fc.weight.grad.abs().sum().item() > 0.0


def test_standalone_console_logging_includes_dflash2_tv_metrics(caplog) -> None:
    import logging

    from verl_speco.trainer.draft_training_loop import (
        _log_standalone_step_metrics,
        _standalone_step_metrics,
    )

    class _FakeBackend:
        model_type = "dflash2"

    class _FakeTrainer:
        backend = _FakeBackend()
        optimizer = None
        training_steps = 12

        def get_training_metrics(self):
            return {
                "dflash2/tv_loss": 0.4215,
                "dflash2/tv_overlap": 0.7134,
                "dflash2/tv_e2e_accept_len": 4.0512,
                "dflash2/ce_loss": 1.9876,
                "dflash2/selector_loss": 0.8765,
                "dflash2/selector_accuracy": 0.6543,
                "dflash2/top1_acc": 0.51,
                "dflash2/top5_acc": 0.77,
            }

    metrics = _standalone_step_metrics(
        _FakeTrainer(),
        successful_steps=12,
        attempted_batches=12,
        step_elapsed_sec=0.312,
    )
    assert metrics["train/tv_loss"] == pytest.approx(0.4215)
    assert metrics["train/tv_overlap"] == pytest.approx(0.7134)
    assert metrics["train/tv_e2e_accept_len"] == pytest.approx(4.0512)
    assert metrics["train/ce_loss"] == pytest.approx(1.9876)
    assert metrics["train/selector_loss"] == pytest.approx(0.8765)
    assert metrics["train/selector_acc"] == pytest.approx(0.6543)

    with caplog.at_level(logging.INFO, logger="verl_speco.trainer.draft_training_loop"):
        _log_standalone_step_metrics(metrics, rank=0)
    joined = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "tv_loss=0.4215" in joined
    assert "tv_overlap=0.7134" in joined
    assert "tv_e2e_accept_len=4.0512" in joined
    assert "ce_loss=1.9876" in joined
    assert "selector_loss=0.8765" in joined
    assert "selector_acc=0.6543" in joined

