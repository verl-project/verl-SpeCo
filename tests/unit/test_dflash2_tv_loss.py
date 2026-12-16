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

    captured_draft_hidden: list[torch.Tensor] = []
    hook = model.draft_model.register_forward_hook(
        lambda _mod, _inp, out: captured_draft_hidden.append(out.detach())
    )
    anchors = torch.tensor([[1, 5], [2, 6]], dtype=torch.long)
    keep_mask = torch.ones((bsz, 2), dtype=torch.bool)
    try:
        loss, _, _, _, _, diagnostics = model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
            target_last_hidden_states=target_last_hidden,
            preselected_anchor_positions=anchors,
            preselected_anchor_keep_mask=keep_mask,
        )
    finally:
        hook.remove()

    assert torch.isfinite(loss)
    assert float(diagnostics["tv_token_count"]) > 0
    assert float(diagnostics["tv_e2e_block_count"]) == 4.0

    # Independent brute-force Bebop Eq. 13 oracle (no reliance on diagnostics).
    draft_h = captured_draft_hidden[0].reshape(
        bsz, 2, config.block_size, config.hidden_size
    )
    block_losses: list[float] = []
    for b in range(bsz):
        for blk in range(2):
            anchor = int(anchors[b, blk].item())
            survival = 1.0
            expected_len = 0.0
            for pos in range(1, config.block_size):
                label_pos = anchor + pos
                q_logits = (
                    torch.nn.functional.linear(draft_h[b, blk, pos], lm_head_weight)
                    .float()
                    / temperature
                )
                p_logits = (
                    torch.nn.functional.linear(
                        target_last_hidden[b, label_pos - 1], lm_head_weight
                    ).float()
                    / temperature
                )
                q = torch.softmax(q_logits, dim=-1)
                p = torch.softmax(p_logits, dim=-1)
                tv = 0.5 * torch.abs(p - q).sum().item()
                survival *= max(0.0, min(1.0, 1.0 - tv))
                expected_len += survival
            block_losses.append(1.0 - expected_len / float(config.block_size - 1))
    brute_force_loss = sum(block_losses) / len(block_losses)
    assert float(loss) == pytest.approx(brute_force_loss, rel=1e-5, abs=1e-6)

    loss.backward()
    assert model.draft_model.fc.weight.grad is not None
    assert torch.isfinite(model.draft_model.fc.weight.grad).all()
    assert model.draft_model.fc.weight.grad.abs().sum().item() > 0


@pytest.mark.parametrize("tv_loss_type", ["tv", "e2e_tv"])
def test_dflash_non2_tv_and_e2e_tv_loss_backprops(tv_loss_type: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    torch.manual_seed(31)
    cfg = DFlashConfig(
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
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )
    bsz, seq_len = 2, 12
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, cfg.target_hidden_size) for _ in cfg.target_layer_ids
    ]
    target_last_hidden = torch.randn(bsz, seq_len, cfg.hidden_size)
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.float32)
    lm_head_weight = torch.randn(cfg.vocab_size, cfg.hidden_size)

    model = DFlashTrainingModel(
        draft_model=DFlashDraftModel(cfg),
        block_size=cfg.block_size,
        num_anchors=cfg.num_anchors,
        ce_loss_alpha=0.0,
        tv_loss_alpha=1.0,
        tv_loss_type=tv_loss_type,
        tv_temperature=1.0,
        tv_chunk_size=3,
        distribution_loss_impl="eager",
    )
    loss, _, _, _, _, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    assert torch.isfinite(loss) and float(loss) > 0.0
    assert float(diagnostics["tv_loss_weight_sum"]) > 0.0
    loss.backward()
    assert model.draft_model.fc.weight.grad is not None
    assert model.draft_model.fc.weight.grad.abs().sum().item() > 0.0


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
    assert float(diag["tv_loss_weight_sum"]) > 0
    assert float(diag["tv_loss_sum"]) / float(
        diag["tv_loss_weight_sum"]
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
    # DFLASH2 reads dflash2_* exclusively and does not inherit legacy dflash_* keys.
    assert (
        resolve_drafter_hidden_states_layout("DFLASH2", {"dflash_tv_loss_alpha": 1.0})
        == "dflash_aux"
    )
    assert (
        resolve_drafter_hidden_states_layout("DFLASH2", {"dflash_lk_loss_alpha": 1.0})
        == "dflash_aux"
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

    # Same-directory input/output must fail closed.
    with pytest.raises(ValueError, match="distinct directories"):
        enrich.enrich_store(
            input_store_path=in_dir,
            output_store_path=in_dir,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            resume=True,
        )

    # Resume validation: replacing either already-committed shard A1 or pending
    # shard A2 in-place (same filename and sample count), or changing the target
    # checkpoint fingerprint, must fail before writing or growing manifest.jsonl.
    partial_in = tmp_path / "partial_in"
    partial_out = tmp_path / "partial_out"
    partial_src = TorchShardFeatureStore(
        partial_in,
        max_samples_per_shard=2,
        metadata={"algorithm": "DFLASH2", "hidden_states_layout": "dflash_aux"},
    )
    for idx in range(4):
        seq_len = 6 + idx
        ids = torch.arange(seq_len, dtype=torch.long) % vocab_size
        mask = torch.zeros(seq_len, dtype=torch.float32)
        mask[2:] = 1.0
        aux = torch.randn(seq_len, n_ctx * hidden_size, dtype=torch.bfloat16)
        # Exercise the +1 shifted contiguous position_ids convention too.
        pos_ids = torch.arange(1, seq_len + 1, dtype=torch.long)
        partial_src.write_many(
            [
                DraftFeatureSample(
                    input_ids=ids,
                    loss_mask=mask,
                    hidden_states=aux,
                    position_ids=pos_ids,
                    algorithm="DFLASH2",
                    metadata={
                        "sample_id": f"p-{idx}",
                        "hidden_states_layout": "dflash_aux",
                    },
                )
            ]
        )
    partial_src.flush()

    enrich.enrich_store(
        input_store_path=partial_in,
        output_store_path=partial_out,
        backbone=backbone,
        lm_head=lm_head,
        hidden_size=hidden_size,
        target_fingerprint="target-fp-v1",
        batch_size=2,
        limit=2,
        sanity_check_samples=2,
        min_sanity_top5=0.9,
    )
    manifest_before = (partial_out / "manifest.jsonl").read_text(encoding="utf-8")

    # Mismatched target checkpoint fingerprint fails before appending.
    with pytest.raises(ValueError, match="target checkpoint fingerprint"):
        enrich.enrich_store(
            input_store_path=partial_in,
            output_store_path=partial_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            target_fingerprint="target-fp-v2",
            batch_size=2,
            resume=True,
            sanity_check_samples=2,
            min_sanity_top5=0.9,
        )
    assert (partial_out / "manifest.jsonl").read_text(encoding="utf-8") == manifest_before

    # Replace ONLY the pending (unprocessed) second shard A2 -> B2 in-place
    # with the same filename and same sample count.
    src_manifest_entries = [
        json.loads(line)
        for line in (partial_in / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    second_shard_path = partial_in / src_manifest_entries[1]["path"]
    second_payload = torch.load(
        second_shard_path, map_location="cpu", weights_only=False
    )
    second_payload["samples"][0]["input_ids"] = (
        second_payload["samples"][0]["input_ids"] + 1
    ) % vocab_size
    torch.save(second_payload, second_shard_path)

    with pytest.raises(ValueError, match="shard content changed"):
        enrich.enrich_store(
            input_store_path=partial_in,
            output_store_path=partial_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            target_fingerprint="target-fp-v1",
            batch_size=2,
            resume=True,
            sanity_check_samples=2,
            min_sanity_top5=0.9,
        )
    assert (partial_out / "manifest.jsonl").read_text(encoding="utf-8") == manifest_before

    # Packed / non-contiguous or cropped position_ids must be rejected.
    packed_sample = DraftFeatureSample(
        input_ids=torch.arange(6, dtype=torch.long),
        loss_mask=torch.ones(6, dtype=torch.float32),
        hidden_states=torch.zeros(6, n_ctx * hidden_size, dtype=torch.bfloat16),
        position_ids=torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long),
        algorithm="DFLASH2",
    )
    with pytest.raises(ValueError, match="Packed or non-contiguous"):
        enrich._validate_sample_for_prefill(packed_sample)

    cropped_sample = DraftFeatureSample(
        input_ids=torch.arange(6, dtype=torch.long),
        loss_mask=torch.ones(6, dtype=torch.float32),
        hidden_states=torch.zeros(6, n_ctx * hidden_size, dtype=torch.bfloat16),
        position_ids=torch.arange(5, 11, dtype=torch.long),
        algorithm="DFLASH2",
    )
    with pytest.raises(ValueError, match="starting at position 0 or 1"):
        enrich._validate_sample_for_prefill(cropped_sample)

    # Cropped rollout windows (feature_start > 0) without position_ids must fail.
    cropped_meta_sample = DraftFeatureSample(
        input_ids=torch.arange(4, dtype=torch.long),
        loss_mask=torch.ones(4, dtype=torch.float32),
        hidden_states=torch.zeros(4, n_ctx * hidden_size, dtype=torch.bfloat16),
        position_ids=None,
        algorithm="DFLASH2",
        metadata={"feature_start": 6},
    )
    with pytest.raises(ValueError, match="Cropped-prefix"):
        enrich._validate_sample_for_prefill(cropped_meta_sample)

    # Tensor document_ids with multiple documents must fail before writing even
    # when position_ids are contiguous and no other packed metadata is present.
    single_doc_tensor_sample = DraftFeatureSample(
        input_ids=torch.arange(4, dtype=torch.long),
        loss_mask=torch.ones(4, dtype=torch.float32),
        hidden_states=torch.zeros(4, n_ctx * hidden_size, dtype=torch.bfloat16),
        position_ids=torch.arange(4, dtype=torch.long),
        algorithm="DFLASH2",
        metadata={"document_ids": torch.tensor([0, 0, 0, 0], dtype=torch.long)},
    )
    enrich._validate_sample_for_prefill(single_doc_tensor_sample)

    multi_doc_in = tmp_path / "multi_doc_in"
    multi_doc_out = tmp_path / "multi_doc_out"
    multi_doc_src = TorchShardFeatureStore(
        multi_doc_in,
        max_samples_per_shard=1,
        metadata={"algorithm": "DFLASH2", "hidden_states_layout": "dflash_aux"},
    )
    multi_doc_src.write_many(
        [
            DraftFeatureSample(
                input_ids=torch.arange(4, dtype=torch.long),
                loss_mask=torch.ones(4, dtype=torch.float32),
                hidden_states=torch.zeros(4, n_ctx * hidden_size, dtype=torch.bfloat16),
                position_ids=torch.arange(4, dtype=torch.long),
                algorithm="DFLASH2",
                metadata={
                    "sample_id": "multi-doc-tensor",
                    "document_ids": torch.tensor([0, 0, 1, 1], dtype=torch.long),
                },
            )
        ]
    )
    multi_doc_src.flush()
    with pytest.raises(ValueError, match="Multi-document"):
        enrich.enrich_store(
            input_store_path=multi_doc_in,
            output_store_path=multi_doc_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            batch_size=1,
            max_samples_per_shard=1,
            sanity_check_samples=1,
            min_sanity_top5=0.9,
        )
    assert not (multi_doc_out / "manifest.jsonl").exists()
    assert not list(multi_doc_out.glob("*.pt"))

    # Default Python API fingerprint must cover backbone weights, not only lm_head.
    import copy

    backbone_fp_out = tmp_path / "backbone_fp_out"
    enrich.enrich_store(
        input_store_path=in_dir,
        output_store_path=backbone_fp_out,
        backbone=backbone,
        lm_head=lm_head,
        hidden_size=hidden_size,
        batch_size=1,
        max_samples_per_shard=1,
        limit=1,
        sanity_check_samples=1,
        min_sanity_top5=0.9,
    )
    backbone_manifest_before = (backbone_fp_out / "manifest.jsonl").read_text(
        encoding="utf-8"
    )
    shifted_backbone = copy.deepcopy(backbone)
    with torch.no_grad():
        shifted_backbone.embed_tokens.weight.mul_(2.0)
    with pytest.raises(ValueError, match="target checkpoint fingerprint"):
        enrich.enrich_store(
            input_store_path=in_dir,
            output_store_path=backbone_fp_out,
            backbone=shifted_backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            batch_size=1,
            max_samples_per_shard=1,
            resume=True,
            sanity_check_samples=1,
            min_sanity_top5=0.9,
        )
    assert (backbone_fp_out / "manifest.jsonl").read_text(
        encoding="utf-8"
    ) == backbone_manifest_before


def test_enrich_cli_resolves_hub_snapshot_once_and_respects_offline_flag(
    tmp_path: Path, monkeypatch
) -> None:
    import sys

    pytest.importorskip("torch")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    enrich = _load_enrich_module()

    snapshot_dir = tmp_path / "cached_snapshot"
    snapshot_dir.mkdir()
    download_calls: list[tuple[str, bool]] = []

    def _fake_snapshot_download(*, repo_id: str, local_files_only: bool) -> str:
        download_calls.append((repo_id, local_files_only))
        return str(snapshot_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    # Local directories bypass Hub resolution completely.
    assert (
        enrich._resolve_target_model_dir(str(snapshot_dir), local_files_only=True)
        == snapshot_dir
    )
    assert download_calls == []

    fp_paths: list[Path] = []
    load_calls: list[tuple[str, bool]] = []
    enrich_calls: list[str] = []

    def _fake_fp(path: Path) -> str:
        fp_paths.append(path)
        return "target-checkpoint-v1-sha256-fake"

    def _fake_load(target_model_path: str, **kwargs):
        load_calls.append((target_model_path, bool(kwargs["local_files_only"])))
        return object(), object(), 8

    def _fake_enrich_store(**kwargs):
        enrich_calls.append(str(kwargs["target_fingerprint"]))
        return {}

    monkeypatch.setattr(enrich, "checkpoint_fingerprint", _fake_fp)
    monkeypatch.setattr(enrich, "load_target_backbone_and_head", _fake_load)
    monkeypatch.setattr(enrich, "enrich_store", _fake_enrich_store)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "enrich_dflash2_shard_last_hidden.py",
            "--input-store",
            str(tmp_path / "in"),
            "--output-store",
            str(tmp_path / "out"),
            "--target-model",
            "org/fake-target",
            "--dtype",
            "float32",
            "--device",
            "cpu",
        ],
    )
    assert enrich.main() == 0
    assert download_calls == [("org/fake-target", True)]
    assert fp_paths == [snapshot_dir]
    assert load_calls == [(str(snapshot_dir), True)]
    assert enrich_calls == ["target-checkpoint-v1-sha256-fake"]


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
    assert float(diagnostics["tv_loss_weight_sum"]) > 0.0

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


def test_standalone_tracking_selects_dflash_and_dflash2_tv_metrics() -> None:
    from verl_speco.trainer.standalone_tracking import (
        _select_standalone_tracking_metrics,
    )

    for prefix in ("dflash", "dflash2"):
        raw = {
            f"{prefix}/loss": 0.41,
            f"{prefix}/ce_loss": 1.85,
            f"{prefix}/tv_loss": 0.41,
            f"{prefix}/tv_overlap": 0.72,
            f"{prefix}/tv_e2e_accept_len": 3.45,
            f"{prefix}/top1_acc": 0.55,
            f"{prefix}/mean_acceptance_length": 4.10,
            "train/lr": 1e-5,
        }
        if prefix == "dflash2":
            raw["dflash2/selector_loss"] = 0.77
            raw["dflash2/selector_accuracy"] = 0.66
        selected = _select_standalone_tracking_metrics(raw)
        for key in (
            f"{prefix}/ce_loss",
            f"{prefix}/tv_loss",
            f"{prefix}/tv_overlap",
            f"{prefix}/tv_e2e_accept_len",
        ):
            assert selected[key] == pytest.approx(raw[key])
        if prefix == "dflash2":
            assert selected["dflash2/selector_loss"] == pytest.approx(0.77)
            assert selected["dflash2/selector_accuracy"] == pytest.approx(0.66)


def test_dflash_fallback_defaults_null_layer_counts() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend

    backend = DFlashTrainerBackend.__new__(DFlashTrainerBackend)
    training = {"dflash_num_target_layers": None, "dflash_num_hidden_layers": None}
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training=training))
    )
    target = SimpleNamespace(
        hidden_size=16, num_hidden_layers=12, num_attention_heads=4, vocab_size=64
    )
    config = backend._build_fallback_config(target)
    assert config.num_context_layers == 5
    assert len(config.target_layer_ids) == 5
    assert config.num_hidden_layers == 1


def test_dflash2_tv_null_string_knobs_use_defaults() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from types import SimpleNamespace

    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel

    config = _tiny_dflash2_config()
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        tv_loss_type=None,  # type: ignore[arg-type]
        distribution_loss_impl=None,  # type: ignore[arg-type]
        selector_loss_type=None,  # type: ignore[arg-type]
    )
    assert model.tv_loss_type == "e2e_tv"
    assert model.distribution_loss_impl == "auto"
    assert model.selector_loss_type == "ce"

    # Numeric None/null config knobs must fall back cleanly instead of float(None).
    null_cfg = {
        "dflash2_ce_loss_alpha": None,
        "dflash2_tv_loss_alpha": None,
        "dflash2_tv_temperature": None,
        "dflash2_tv_chunk_size": None,
        "dflash2_front_position_weight": None,
        "dflash2_front_position_count": None,
        "dflash2_selector_loss_weight": None,
        "dflash2_selector_loss_type": "tv",
    }
    assert (
        DFlashTrainerBackend._cfg_float(null_cfg, "dflash2_ce_loss_alpha", 1.0) == 1.0
    )
    assert (
        DFlashTrainerBackend._cfg_float(null_cfg, "dflash2_tv_loss_alpha", 0.0) == 0.0
    )
    assert (
        DFlashTrainerBackend._cfg_int(null_cfg, "dflash2_tv_chunk_size", 1024) == 1024
    )
    assert (
        DFlashTrainerBackend._cfg_float(null_cfg, "dflash2_front_position_weight", 1.0)
        == 1.0
    )
    assert (
        DFlashTrainerBackend._cfg_int(null_cfg, "dflash2_front_position_count", 0) == 0
    )
    assert (
        resolve_drafter_hidden_states_layout("DFLASH2", null_cfg)
        == "dflash_aux_plus_last"
    )

    # _build_fallback_config and _resolved_block_size must also survive numeric None.
    fallback_backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    fallback_backend.config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                training={
                    **null_cfg,
                    "dflash2_block_size": None,
                    "dflash2_num_anchors": None,
                    "dflash2_loss_decay_gamma": None,
                    "dflash2_conv_kernel_size": None,
                    "dflash2_conv_group_size": None,
                    "dflash2_selector_rank": None,
                    "dflash2_selector_top_k": None,
                }
            )
        )
    )
    fake_target_cfg = SimpleNamespace(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=64,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_theta=10000.0,
    )
    fb_cfg = fallback_backend._build_fallback_config(fake_target_cfg)
    assert fb_cfg.block_size == 8
    assert fb_cfg.selector_loss_weight == 1.0
    assert fallback_backend._resolved_block_size(fb_cfg) == 8

    # compute_loss with only preselected_tv_scale (without preselected_ce_scale)
    # must treat pure-TV loss as already window-scaled and fail closed on hybrid
    # objectives when any active term is missing its preselected scale.
    torch.manual_seed(31)
    tv_model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=2,
        ce_loss_alpha=0.0,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        distribution_loss_impl="eager",
        selector_loss_weight=0.0,
    )
    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(
        fc=torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    )
    bsz, seq_len = 1, 10
    batch = {
        "input_ids": torch.randint(0, config.vocab_size, (bsz, seq_len)),
        "hidden_states": torch.randn(
            bsz, seq_len, config.num_context_layers * config.target_hidden_size
        ),
        "loss_mask": torch.ones(bsz, seq_len, dtype=torch.float32),
        "target_last_hidden_states": torch.randn(bsz, seq_len, config.hidden_size),
        "preselected_anchor_positions": torch.tensor([[1, 5]], dtype=torch.long),
        "preselected_anchor_keep_mask": torch.tensor([[True, True]], dtype=torch.bool),
    }
    unscaled = backend.compute_loss(tv_model, batch, 0)
    scale = unscaled["local_num_tokens"] / unscaled["diagnostics"][
        "tv_loss_weight_sum"
    ].clamp_min(1.0)
    scaled = backend.compute_loss(
        tv_model, {**batch, "preselected_tv_scale": scale}, 0
    )
    assert float(scaled["total_local_ploss"].detach()) == pytest.approx(
        float(unscaled["total_local_ploss"].detach()), rel=1e-5, abs=1e-6
    )

    hybrid_model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=2,
        ce_loss_alpha=0.5,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        distribution_loss_impl="eager",
        selector_loss_weight=0.0,
    )
    hybrid_unscaled = backend.compute_loss(hybrid_model, batch, 0)
    with pytest.raises(ValueError, match="preselected_ce_scale"):
        backend.compute_loss(
            hybrid_model, {**batch, "preselected_tv_scale": scale}, 0
        )
    ce_scale = hybrid_unscaled["local_num_tokens"] / hybrid_unscaled["diagnostics"][
        "ce_weighted_token_count"
    ].clamp_min(1e-6)
    tv_scale = hybrid_unscaled["local_num_tokens"] / hybrid_unscaled["diagnostics"][
        "tv_loss_weight_sum"
    ].clamp_min(1.0)
    hybrid_scaled = backend.compute_loss(
        hybrid_model,
        {
            **batch,
            "preselected_ce_scale": ce_scale,
            "preselected_tv_scale": tv_scale,
        },
        0,
    )
    assert float(hybrid_scaled["total_local_ploss"].detach()) == pytest.approx(
        float(hybrid_unscaled["total_local_ploss"].detach()), rel=1e-5, abs=1e-6
    )


def test_enrich_prefill_forwards_position_ids_when_supported() -> None:
    torch = pytest.importorskip("torch")
    enrich = _load_enrich_module()

    seen_pos: list[torch.Tensor] = []

    class _PosAwareBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(16, 4)

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            return_dict=True,
        ):
            assert position_ids is not None
            seen_pos.append(position_ids.detach().clone())
            out = self.embed_tokens(input_ids) + position_ids.unsqueeze(-1).float()
            return type("Out", (), {"last_hidden_state": out})()

    backbone = _PosAwareBackbone().eval()
    ids = [torch.tensor([1, 2, 3, 4], dtype=torch.long)]
    pos = [torch.tensor([1, 2, 3, 4], dtype=torch.long)]
    res = enrich._extract_last_hidden_batch(
        backbone, ids, position_ids_list=pos, pad_token_id=0
    )
    assert len(res) == 1 and res[0].shape == (4, 4)
    assert len(seen_pos) == 1
    assert seen_pos[0].tolist() == [[1, 2, 3, 4]]


def test_enrich_fresh_fingerprint_check_and_resume_manifest_shrink(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from verl_speco.trainer.feature_store import (
        DraftFeatureSample,
        TorchShardFeatureStore,
    )

    enrich = _load_enrich_module()
    vocab_size, hidden_size, n_ctx = 16, 16, 2

    class _SimpleBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.eye(vocab_size, hidden_size))

        def forward(
            self, input_ids, attention_mask=None, use_cache=False, return_dict=True
        ):
            next_tok = (input_ids + 1) % vocab_size
            out = self.embed_tokens(next_tok)
            return type("Out", (), {"last_hidden_state": out})()

    backbone = _SimpleBackbone().eval()
    lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    with torch.no_grad():
        lm_head.weight.copy_(backbone.embed_tokens.weight)

    def _make_sample(idx: int, extra_meta: dict | None = None) -> DraftFeatureSample:
        ids = torch.arange(6, dtype=torch.long) % vocab_size
        meta = {"sample_id": f"s-{idx}", "hidden_states_layout": "dflash_aux"}
        if extra_meta:
            meta.update(extra_meta)
        return DraftFeatureSample(
            input_ids=ids,
            loss_mask=torch.ones(6, dtype=torch.float32),
            hidden_states=torch.zeros(6, n_ctx * hidden_size, dtype=torch.bfloat16),
            position_ids=torch.arange(6, dtype=torch.long),
            algorithm="DFLASH2",
            metadata=meta,
        )

    # 1) Fresh enrich rejects mismatched comparable fingerprint in source metadata.json.
    bad_meta_in = tmp_path / "bad_meta_in"
    bad_meta_out = tmp_path / "bad_meta_out"
    src1 = TorchShardFeatureStore(
        bad_meta_in,
        max_samples_per_shard=1,
        metadata={
            "algorithm": "DFLASH2",
            "hidden_states_layout": "dflash_aux",
            "target_checkpoint_fingerprint": "target-checkpoint-v1-sha256-wrong",
        },
    )
    src1.write_many([_make_sample(0)])
    src1.flush()
    with pytest.raises(ValueError, match="Source store target checkpoint fingerprint"):
        enrich.enrich_store(
            input_store_path=bad_meta_in,
            output_store_path=bad_meta_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            target_fingerprint="target-checkpoint-v1-sha256-right",
            batch_size=1,
            max_samples_per_shard=1,
            sanity_check_samples=1,
            min_sanity_top5=0.5,
        )
    assert not (bad_meta_out / "manifest.jsonl").exists()
    assert not list(bad_meta_out.glob("*.pt"))

    # 1b) Omitting target_fingerprint when source carries a disk checkpoint
    # fingerprint fails with a clear scheme-mismatch error rather than falsely
    # claiming the weights differ.
    with pytest.raises(ValueError, match="scheme mismatch"):
        enrich.enrich_store(
            input_store_path=bad_meta_in,
            output_store_path=bad_meta_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            batch_size=1,
            max_samples_per_shard=1,
            sanity_check_samples=1,
            min_sanity_top5=0.5,
        )
    assert not (bad_meta_out / "manifest.jsonl").exists()
    assert not list(bad_meta_out.glob("*.pt"))

    # 2) Fresh enrich rejects mismatched comparable fingerprint on sample metadata.
    bad_sample_in = tmp_path / "bad_sample_in"
    bad_sample_out = tmp_path / "bad_sample_out"
    src2 = TorchShardFeatureStore(
        bad_sample_in,
        max_samples_per_shard=1,
        metadata={
            "algorithm": "DFLASH2",
            "hidden_states_layout": "dflash_aux",
            "target_revision": "Qwen/Qwen3-8B",
        },
    )
    src2.write_many(
        [_make_sample(0, {"target_model_revision": "target-checkpoint-v1-sha256-bad"})]
    )
    src2.flush()
    with pytest.raises(ValueError, match="Sample target checkpoint fingerprint"):
        enrich.enrich_store(
            input_store_path=bad_sample_in,
            output_store_path=bad_sample_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            target_fingerprint="target-checkpoint-v1-sha256-right",
            batch_size=1,
            max_samples_per_shard=1,
            sanity_check_samples=1,
            min_sanity_top5=0.5,
        )
    assert not (bad_sample_out / "manifest.jsonl").exists()
    assert not list(bad_sample_out.glob("*.pt"))

    # 3) Legacy non-hash target_revision passes, and unlimited --resume rejects
    # both a shrunk and a grown source manifest.jsonl (fixed input snapshot).
    shrink_in = tmp_path / "shrink_in"
    shrink_out = tmp_path / "shrink_out"
    src3 = TorchShardFeatureStore(
        shrink_in,
        max_samples_per_shard=1,
        metadata={
            "algorithm": "DFLASH2",
            "hidden_states_layout": "dflash_aux",
            "target_revision": "Qwen/Qwen3-8B",
        },
    )
    src3.write_many([_make_sample(0), _make_sample(1)])
    src3.flush()
    enrich.enrich_store(
        input_store_path=shrink_in,
        output_store_path=shrink_out,
        backbone=backbone,
        lm_head=lm_head,
        hidden_size=hidden_size,
        target_fingerprint="target-checkpoint-v1-sha256-right",
        batch_size=1,
        max_samples_per_shard=1,
        limit=1,
        sanity_check_samples=1,
        min_sanity_top5=0.5,
    )
    manifest_path = shrink_in / "manifest.jsonl"
    manifest_lines = [
        line
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(manifest_lines) == 2
    out_manifest_before = (shrink_out / "manifest.jsonl").read_text(encoding="utf-8")
    # Omitting target_fingerprint on resume against a saved disk fingerprint
    # must report the same clear scheme-mismatch diagnostic.
    with pytest.raises(ValueError, match="scheme mismatch"):
        enrich.enrich_store(
            input_store_path=shrink_in,
            output_store_path=shrink_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            batch_size=1,
            max_samples_per_shard=1,
            resume=True,
            limit=None,
            sanity_check_samples=1,
            min_sanity_top5=0.5,
        )
    assert (shrink_out / "manifest.jsonl").read_text(
        encoding="utf-8"
    ) == out_manifest_before
    manifest_path.write_text(manifest_lines[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="shard count changed"):
        enrich.enrich_store(
            input_store_path=shrink_in,
            output_store_path=shrink_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            target_fingerprint="target-checkpoint-v1-sha256-right",
            batch_size=1,
            max_samples_per_shard=1,
            resume=True,
            limit=None,
            sanity_check_samples=1,
            min_sanity_top5=0.5,
        )
    assert (shrink_out / "manifest.jsonl").read_text(
        encoding="utf-8"
    ) == out_manifest_before

    # Growing the source store after the initial snapshot must also fail closed.
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    src3.write_many([_make_sample(2)])
    src3.flush()
    with pytest.raises(ValueError, match="shard count changed"):
        enrich.enrich_store(
            input_store_path=shrink_in,
            output_store_path=shrink_out,
            backbone=backbone,
            lm_head=lm_head,
            hidden_size=hidden_size,
            target_fingerprint="target-checkpoint-v1-sha256-right",
            batch_size=1,
            max_samples_per_shard=1,
            resume=True,
            limit=None,
            sanity_check_samples=1,
            min_sanity_top5=0.5,
        )
    assert (shrink_out / "manifest.jsonl").read_text(
        encoding="utf-8"
    ) == out_manifest_before


def test_dflash_rejects_opd_e2e_tv_combined_with_standalone_tv() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
    from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel

    cfg = DFlashConfig(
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
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        DFlashTrainingModel(
            draft_model=DFlashDraftModel(cfg),
            block_size=cfg.block_size,
            num_anchors=cfg.num_anchors,
            tv_loss_alpha=1.0,
            drafter_opd_config={"enable": True, "loss": "e2e_tv"},
        )
    ok = DFlashTrainingModel(
        draft_model=DFlashDraftModel(cfg),
        block_size=cfg.block_size,
        num_anchors=cfg.num_anchors,
        tv_loss_alpha=0.0,
        drafter_opd_config={"enable": True, "loss": "e2e_tv"},
    )
    assert ok.opd_objective is not None and ok.opd_objective.loss_type == "e2e_tv"


@pytest.mark.parametrize("tv_loss_type", ["e2e_tv", "tv"])
@pytest.mark.parametrize("accumulation_steps", [1, 2])
def test_dflash2_pure_tv_training_step_ignores_uniform_front_weight_scale(
    monkeypatch, tv_loss_type: str, accumulation_steps: int
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    import asyncio
    from copy import deepcopy
    from types import SimpleNamespace

    import verl_speco.trainer.base_trainer as trainer_module
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel

    try:
        from tests.unit.standalone_test_utils import make_cpu_trainer
    except ImportError:
        from standalone_test_utils import make_cpu_trainer

    monkeypatch.setattr(trainer_module, "device_name", "cpu")
    config = _tiny_dflash2_config()
    torch.manual_seed(73)
    base_draft = DFlash2DraftModel(config)
    lm_head_fc = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    bsz, seq_len = 1, 10
    batch = {
        "input_ids": torch.randint(0, config.vocab_size, (bsz, seq_len)),
        "hidden_states": torch.randn(
            bsz, seq_len, config.num_context_layers * config.target_hidden_size
        ),
        "loss_mask": torch.ones(bsz, seq_len, dtype=torch.float32),
        "target_last_hidden_states": torch.randn(bsz, seq_len, config.hidden_size),
        "preselected_anchor_positions": torch.tensor([[1, 5]], dtype=torch.long),
        "preselected_anchor_keep_mask": torch.tensor([[True, True]], dtype=torch.bool),
    }

    def _run_step(front_weight: float):
        model = DFlash2TrainingModel(
            draft_model=deepcopy(base_draft),
            block_size=config.block_size,
            num_anchors=2,
            loss_decay_gamma=2.0,
            front_position_count=config.block_size - 1,
            front_position_weight=front_weight,
            ce_loss_alpha=0.0,
            tv_loss_alpha=1.0,
            tv_loss_type=tv_loss_type,
            tv_temperature=1.0,
            tv_chunk_size=4,
            distribution_loss_impl="eager",
            selector_loss_weight=0.0,
        )
        backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
        backend.config = SimpleNamespace(
            rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
        )
        backend.target_lm_head = SimpleNamespace(fc=lm_head_fc)
        with torch.no_grad():
            probe = backend.compute_loss(model, batch, 0)
        trainer = make_cpu_trainer(model, lr=0.01, distributed=False)
        trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
        captured: dict[str, object] = {}

        def _capture_pre_step():
            raw_tokens = float(trainer._current_accumulation_valid_tokens)
            denom = raw_tokens if raw_tokens > 0 else 1.0
            captured["loss"] = (
                float(trainer._current_accumulation_vloss_sum)
                + float(trainer._current_accumulation_ploss_sum)
            ) / denom
            captured["grads"] = {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            return torch.tensor(0.0)

        trainer._clip_training_grad_norm = _capture_pre_step
        for index in range(accumulation_steps):
            ok = asyncio.run(
                trainer.training_step_from_batch(
                    batch,
                    0,
                    raise_on_error=True,
                    accumulation_steps=accumulation_steps,
                    accumulation_index=index,
                )
            )
            assert ok is True
        assert trainer.optimizer_steps_total == 1
        return probe, captured

    probe_one, cap_one = _run_step(1.0)
    # Accumulation scales gradients before BF16 backward. Use a power of two
    # to isolate denominator handling from rounding in the scaled gradients.
    probe_low, cap_low = _run_step(0.05 if accumulation_steps == 1 else 1 / 16)

    assert float(probe_low["diagnostics"]["ce_weighted_token_count"]) < 1.0
    if tv_loss_type == "e2e_tv":
        assert float(probe_one["local_num_tokens"]) == pytest.approx(2.0)
        assert float(probe_low["local_num_tokens"]) == pytest.approx(2.0)
    else:
        assert float(probe_low["local_num_tokens"]) * accumulation_steps < 1.0
        assert float(probe_low["local_num_tokens"]) == pytest.approx(
            float(probe_low["diagnostics"]["tv_loss_weight_sum"])
        )
    assert cap_low["loss"] == pytest.approx(cap_one["loss"], rel=1e-5, abs=1e-6)
    grads_one = cap_one["grads"]
    grads_low = cap_low["grads"]
    assert isinstance(grads_one, dict) and isinstance(grads_low, dict)
    assert grads_one.keys() == grads_low.keys() and len(grads_one) > 0
    total_norm = sum(float(g.norm()) for g in grads_one.values())
    assert total_norm > 0.0
    for name in grads_one:
        torch.testing.assert_close(
            grads_low[name], grads_one[name], rtol=1e-5, atol=1e-6
        )


def test_dflash2_e2e_tv_with_selector_updates_when_tv_prefix_empty(
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    import asyncio
    from types import SimpleNamespace

    import verl_speco.trainer.base_trainer as trainer_module
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel

    try:
        from tests.unit.standalone_test_utils import make_cpu_trainer
    except ImportError:
        from standalone_test_utils import make_cpu_trainer

    monkeypatch.setattr(trainer_module, "device_name", "cpu")
    config = _tiny_dflash2_config(selector_top_k=24)
    torch.manual_seed(79)
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=2,
        ce_loss_alpha=0.0,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        tv_temperature=1.0,
        tv_chunk_size=4,
        distribution_loss_impl="eager",
        selector_loss_weight=1.0,
        selector_loss_type="ce",
    )
    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(
        fc=torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    )
    bsz, seq_len = 1, 10
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.float32)
    # Mask the first predicted position after each anchor (1 -> 2, 5 -> 6) so
    # e2e_tv has zero valid prefixes while later positions (3, 4, 7, 8) keep
    # active selector supervision.
    loss_mask[:, 2] = 0.0
    loss_mask[:, 6] = 0.0
    batch = {
        "input_ids": torch.randint(0, config.vocab_size, (bsz, seq_len)),
        "hidden_states": torch.randn(
            bsz, seq_len, config.num_context_layers * config.target_hidden_size
        ),
        "loss_mask": loss_mask,
        "target_last_hidden_states": torch.randn(bsz, seq_len, config.hidden_size),
        "preselected_anchor_positions": torch.tensor([[1, 5]], dtype=torch.long),
        "preselected_anchor_keep_mask": torch.tensor([[True, True]], dtype=torch.bool),
    }

    with torch.no_grad():
        probe = backend.compute_loss(model, batch, 0)
    assert float(probe["diagnostics"]["tv_loss_weight_sum"]) == 0.0
    assert float(probe["diagnostics"]["selector_weight_count"]) > 0.0
    assert float(probe["local_num_tokens"]) == pytest.approx(
        float(probe["diagnostics"]["selector_weight_count"])
    )

    selector_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if "selector" in name
    }
    assert selector_before
    trainer = make_cpu_trainer(model, lr=0.1, distributed=False)
    trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
    ok = asyncio.run(trainer.training_step_from_batch(batch, 0, raise_on_error=True))
    assert ok is True
    assert trainer.optimizer_steps_total == 1
    changed = any(
        not torch.equal(param.detach(), selector_before[name])
        for name, param in model.named_parameters()
        if name in selector_before
    )
    assert changed is True


def test_dflash2_e2e_tv_with_lk_updates_when_tv_prefix_empty(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    import asyncio
    from types import SimpleNamespace

    import verl_speco.trainer.base_trainer as trainer_module
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel

    try:
        from tests.unit.standalone_test_utils import make_cpu_trainer
    except ImportError:
        from standalone_test_utils import make_cpu_trainer

    monkeypatch.setattr(trainer_module, "device_name", "cpu")
    config = _tiny_dflash2_config()
    torch.manual_seed(83)
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=2,
        ce_loss_alpha=0.0,
        lk_loss_alpha=1.0,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        tv_temperature=1.0,
        tv_chunk_size=4,
        distribution_loss_impl="eager",
        selector_loss_weight=0.0,
    )
    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(
        fc=torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    )
    bsz, seq_len = 1, 10
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.float32)
    loss_mask[:, 2] = 0.0
    loss_mask[:, 6] = 0.0
    batch = {
        "input_ids": torch.randint(0, config.vocab_size, (bsz, seq_len)),
        "hidden_states": torch.randn(
            bsz, seq_len, config.num_context_layers * config.target_hidden_size
        ),
        "loss_mask": loss_mask,
        "target_last_hidden_states": torch.randn(bsz, seq_len, config.hidden_size),
        "preselected_anchor_positions": torch.tensor([[1, 5]], dtype=torch.long),
        "preselected_anchor_keep_mask": torch.tensor([[True, True]], dtype=torch.bool),
    }

    with torch.no_grad():
        probe = backend.compute_loss(model, batch, 0)
    assert float(probe["diagnostics"]["tv_loss_weight_sum"]) == 0.0
    assert float(probe["diagnostics"]["lk_weighted_token_count"]) > 0.0
    assert float(probe["local_num_tokens"]) == pytest.approx(
        float(probe["diagnostics"]["lk_weighted_token_count"])
    )

    fc_before = model.draft_model.fc.weight.detach().clone()
    trainer = make_cpu_trainer(model, lr=0.1, distributed=False)
    trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
    ok = asyncio.run(trainer.training_step_from_batch(batch, 0, raise_on_error=True))
    assert ok is True
    assert trainer.optimizer_steps_total == 1
    assert not torch.equal(model.draft_model.fc.weight.detach(), fc_before)


def test_dflash2_e2e_tv_with_selector_grad_accum_matches_full_batch(
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    import asyncio
    from contextlib import nullcontext
    from copy import deepcopy
    from types import SimpleNamespace

    import verl_speco.trainer.base_trainer as trainer_module
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel

    try:
        from tests.unit.standalone_test_utils import make_cpu_trainer
    except ImportError:
        from standalone_test_utils import make_cpu_trainer

    # Run in pure FP32 to avoid CPU BF16 autocast rounding masking normalization bugs.
    monkeypatch.setattr(trainer_module, "device_name", "cpu")
    monkeypatch.setattr(torch.amp, "autocast", lambda *args, **kwargs: nullcontext())
    config = _tiny_dflash2_config(selector_top_k=24)
    torch.manual_seed(89)
    base_model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(config),
        block_size=config.block_size,
        num_anchors=2,
        ce_loss_alpha=0.0,
        tv_loss_alpha=1.0,
        tv_loss_type="e2e_tv",
        tv_temperature=1.0,
        tv_chunk_size=4,
        distribution_loss_impl="eager",
        selector_loss_weight=1.0,
        selector_loss_type="ce",
    )
    lm_head_fc = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    seq_len = 10

    def _make_mb(mask_first: bool) -> dict[str, torch.Tensor]:
        mask = torch.ones(1, seq_len, dtype=torch.float32)
        if mask_first:
            mask[:, 2] = 0.0
            mask[:, 6] = 0.0
        return {
            "input_ids": torch.randint(0, config.vocab_size, (1, seq_len)),
            "hidden_states": torch.randn(
                1, seq_len, config.num_context_layers * config.target_hidden_size
            ),
            "loss_mask": mask,
            "target_last_hidden_states": torch.randn(1, seq_len, config.hidden_size),
            "preselected_anchor_positions": torch.tensor([[1, 5]], dtype=torch.long),
            "preselected_anchor_keep_mask": torch.tensor(
                [[True, True]], dtype=torch.bool
            ),
        }

    mb0 = _make_mb(mask_first=False)
    mb1 = _make_mb(mask_first=True)
    full_batch = {key: torch.cat([mb0[key], mb1[key]], dim=0) for key in mb0}

    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(fc=lm_head_fc)

    with torch.no_grad():
        p0 = backend.compute_loss(base_model, mb0, 0)
        p1 = backend.compute_loss(base_model, mb1, 0)
    assert float(p0["diagnostics"]["tv_loss_weight_sum"]) == pytest.approx(2.0)
    assert float(p1["diagnostics"]["tv_loss_weight_sum"]) == 0.0
    assert float(p0["diagnostics"]["selector_weight_count"]) > 0.0
    assert float(p1["diagnostics"]["selector_weight_count"]) > 0.0

    def _run_and_capture(batches: list[dict[str, torch.Tensor]]):
        model = deepcopy(base_model)
        trainer = make_cpu_trainer(model, lr=0.05, distributed=False)
        trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
        captured: dict[str, object] = {}

        def _hook():
            raw_tokens = float(trainer._current_accumulation_valid_tokens)
            denom = raw_tokens if raw_tokens > 0 else 1.0
            captured["loss"] = (
                float(trainer._current_accumulation_vloss_sum)
                + float(trainer._current_accumulation_ploss_sum)
            ) / denom
            captured["grads"] = {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            return torch.tensor(0.0)

        trainer._clip_training_grad_norm = _hook

        async def _run():
            n = len(batches)
            for idx, item in enumerate(batches):
                ok = await trainer.training_step_from_batch(
                    item,
                    0,
                    raise_on_error=True,
                    accumulation_steps=n,
                    accumulation_index=idx,
                )
                assert ok is True

        asyncio.run(_run())
        assert trainer.optimizer_steps_total == 1
        params = {name: param.detach().clone() for name, param in model.named_parameters()}
        return captured, params

    full_cap, full_params = _run_and_capture([full_batch])
    accum_cap, accum_params = _run_and_capture([mb0, mb1])

    assert accum_cap["loss"] == pytest.approx(full_cap["loss"], rel=1e-5, abs=1e-6)
    full_grads = full_cap["grads"]
    accum_grads = accum_cap["grads"]
    assert isinstance(full_grads, dict) and isinstance(accum_grads, dict)
    assert full_grads.keys() == accum_grads.keys()
    backbone_keys = [name for name in full_grads if "candidate_selector" not in name]
    selector_keys = [name for name in full_grads if "candidate_selector" in name]
    assert backbone_keys and selector_keys
    assert sum(float(full_grads[k].norm()) for k in backbone_keys) > 0.0
    assert sum(float(full_grads[k].norm()) for k in selector_keys) > 0.0
    for name in full_grads:
        torch.testing.assert_close(
            accum_grads[name], full_grads[name], rtol=1e-5, atol=1e-6
        )
    for name in full_params:
        torch.testing.assert_close(
            accum_params[name], full_params[name], rtol=1e-5, atol=1e-6
        )
