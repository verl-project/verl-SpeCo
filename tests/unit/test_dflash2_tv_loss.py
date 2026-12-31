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
"""Unit tests for DFlash2 TV / Bebop e2e TV loss, and layout routing."""

from __future__ import annotations


import pytest

pytestmark = pytest.mark.usefixtures("cpu_training_only")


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
                    torch.nn.functional.linear(
                        draft_h[b, blk, pos], lm_head_weight
                    ).float()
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
    scaled = backend.compute_loss(tv_model, {**batch, "preselected_tv_scale": scale}, 0)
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
        backend.compute_loss(hybrid_model, {**batch, "preselected_tv_scale": scale}, 0)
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
        assert (
            trainer._last_optimizer_valid_tokens
            == int(probe["diagnostics"]["quality_token_count"]) * accumulation_steps
        )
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


@pytest.mark.parametrize("recipe", ["empty", "ce", "lk", "adaptive_hybrid", "vat"])
def test_dflash2_reject_mixed_tv_accumulation_before_forward(
    monkeypatch,
    recipe,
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
        ce_loss_alpha=0.5 if recipe == "ce" else 0.0,
        lk_loss_alpha=0.5 if recipe in {"lk", "adaptive_hybrid"} else 0.0,
        lk_loss_type="adaptive_hybrid" if recipe == "adaptive_hybrid" else "alpha",
        per_position_loss_weight="vat" if recipe == "vat" else "fixed_exp_decay",
        vat_config={"self_cov_weight": 0.2},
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
    mb1 = _make_mb(mask_first=recipe == "empty")
    if recipe != "empty":
        # Both blocks retain a valid prefix, with three vs two positions.
        mb1["loss_mask"][:, [4, 8]] = 0
    full_batch = {key: torch.cat([mb0[key], mb1[key]], dim=0) for key in mb0}

    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(fc=lm_head_fc)
    backend.enable_standalone_training_metrics = True

    with torch.no_grad():
        p0 = backend.compute_loss(base_model, mb0, 0)
        p1 = backend.compute_loss(base_model, mb1, 0)
    assert float(p0["diagnostics"]["tv_loss_weight_sum"]) == pytest.approx(2.0)
    expected_blocks = 0.0 if recipe == "empty" else 2.0
    assert float(p1["diagnostics"]["tv_loss_weight_sum"]) == expected_blocks
    assert float(p0["diagnostics"]["selector_weight_count"]) > 0.0
    assert float(p1["diagnostics"]["selector_weight_count"]) > 0.0

    if recipe != "empty":
        for mb, count in ((mb0, 3), (mb1, 2)):
            for start in (2, 6):
                assert mb["loss_mask"][0, start : start + 3].sum() == count
    trainer = make_cpu_trainer(base_model, lr=0.05, distributed=False)
    trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
    # The same data is valid in one logical batch.
    assert asyncio.run(
        trainer.training_step_from_batch(full_batch, 0, raise_on_error=True)
    )
    before = deepcopy(base_model.state_dict())
    calls = []
    hook = base_model.register_forward_pre_hook(lambda *_: calls.append(1))
    with pytest.raises(ValueError, match="gradient_accumulation_steps=1"):
        asyncio.run(
            trainer.training_step_from_batch(
                mb0, 1, raise_on_error=True, accumulation_steps=2, accumulation_index=0
            )
        )
    hook.remove()
    assert calls == []
    assert trainer.optimizer_steps_total == 1
    torch.testing.assert_close(base_model.state_dict(), before, rtol=0, atol=0)


@pytest.mark.parametrize("steps", [1, 2])
def test_selector_ce_floor_and_token_log(monkeypatch, steps):
    import asyncio
    from contextlib import nullcontext
    from copy import deepcopy
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel
    import verl_speco.trainer.base_trainer as trainer_module

    try:
        from tests.unit.standalone_test_utils import make_cpu_trainer
    except ImportError:
        from standalone_test_utils import make_cpu_trainer

    monkeypatch.setattr(trainer_module, "device_name", "cpu")
    monkeypatch.setattr(torch.amp, "autocast", lambda *a, **kw: nullcontext())
    torch.manual_seed(89)
    cfg = _tiny_dflash2_config(selector_top_k=24)
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(cfg),
        block_size=4,
        num_anchors=2,
        front_position_count=3,
        front_position_weight=0.05,
    )
    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(fc=torch.nn.Linear(8, 24, bias=False))
    batch = dict(
        input_ids=torch.randint(0, 24, (1, 10)),
        hidden_states=torch.randn(1, 10, 16),
        loss_mask=torch.ones(1, 10),
        preselected_anchor_positions=torch.tensor([[1, 5]]),
        preselected_anchor_keep_mask=torch.tensor([[True, True]]),
    )
    runs = []
    for weight in (0.0, 1.0):
        current = deepcopy(model)
        current.selector_loss_weight = weight
        trainer = make_cpu_trainer(current, lr=0.1, distributed=False)
        trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
        grads = {}
        calls = []

        def record_counts(_model, _inputs, output):
            calls.append(float(output[-1]["quality_token_count"]))

        model_hook = current.register_forward_hook(record_counts)

        def capture():
            grads.update(
                {
                    n: p.grad.detach().clone()
                    for n, p in current.named_parameters()
                    if "candidate_selector" not in n and p.grad is not None
                }
            )
            return torch.tensor(0.0)

        trainer._clip_training_grad_norm = capture
        for i in range(steps):
            assert asyncio.run(
                trainer.training_step_from_batch(
                    batch,
                    0,
                    raise_on_error=True,
                    accumulation_steps=steps,
                    accumulation_index=i,
                )
            )
        model_hook.remove()
        assert calls == [6.0] * steps
        assert grads and any(g.abs().sum() > 0 for g in grads.values())
        runs.append(grads)
    torch.testing.assert_close(*runs, atol=1e-6, rtol=1e-5)
    # Match main's integer weighted mass, distinct from six quality tokens.
    assert 0 < trainer._current_accumulation_valid_tokens < 1
    assert trainer._last_optimizer_valid_tokens == 0
    # A new optimizer step must reset the count, including for sampled anchors.
    batch.pop("preselected_anchor_positions")
    batch.pop("preselected_anchor_keep_mask")
    rng = torch.get_rng_state()
    expected_mass = 0.0
    for _ in range(2):
        with torch.no_grad():
            probe = backend.compute_loss(current, batch, 0)
            assert float(probe["diagnostics"]["quality_token_count"]) == 6
            expected_mass += float(probe["local_num_tokens"])
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(rng)
    for i in range(2):
        assert asyncio.run(
            trainer.training_step_from_batch(
                batch,
                1,
                raise_on_error=True,
                accumulation_steps=2,
                accumulation_index=i,
            )
        )
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert trainer._last_optimizer_valid_tokens == 0
    assert trainer._current_accumulation_valid_tokens == pytest.approx(expected_mass)


def test_empty_selector_tv_keeps_zero_graph():
    torch = pytest.importorskip("torch")
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(_tiny_dflash2_config()),
        block_size=4,
        num_anchors=2,
        selector_loss_type="tv",
    )
    args = dict(
        input_ids=torch.arange(10).unsqueeze(0),
        hidden_states_list=[torch.randn(1, 10, 8) for _ in range(2)],
        loss_mask=torch.zeros(1, 10),
        lm_head_weight=torch.randn(24, 8),
        preselected_anchor_positions=torch.tensor([[1, 5]]),
        preselected_anchor_keep_mask=torch.tensor([[True, True]]),
    )
    loss, *_, metrics = model(**args)
    assert loss.item() == metrics["selector_weight_count"].item() == 0
    loss.backward()
    for param in model.draft_model.candidate_selector.parameters():
        assert param.grad is not None and not param.grad.any()
    args["loss_mask"].fill_(1)
    with pytest.raises(ValueError, match="target_last_hidden_states"):
        model(**args)


def _mixed_rank_worker(
    rank, port, output, strategy, selector_only=False, split=False, extra=None
):
    import asyncio
    from contextlib import nullcontext
    from copy import deepcopy
    from types import SimpleNamespace

    from standalone_test_utils import gloo_process_group, make_cpu_trainer

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=50):
        import torch
        import verl_speco.trainer.base_trainer as trainer_module
        from verl_speco.backends.dflash2_trainer_backend import (
            DFlash2TrainerBackend,
            DFlash2TrainingModel,
        )
        from verl_speco.models.dflash2 import DFlash2DraftModel

        trainer_module.device_name = "cpu"
        torch.amp.autocast = lambda *a, **kw: nullcontext()
        torch.manual_seed(89)
        model = DFlash2TrainingModel(
            draft_model=DFlash2DraftModel(
                _tiny_dflash2_config(selector_top_k=12 if selector_only else 24)
            ),
            block_size=4,
            num_anchors=2,
            ce_loss_alpha=0 if selector_only else 0.5,
            tv_loss_alpha=0 if selector_only else 1,
            lk_loss_alpha=0.5 if extra == "lk" else 0,
            per_position_loss_weight="vat" if extra == "vat" else "fixed_exp_decay",
            vat_config={"self_cov_weight": 0.2},
            tv_loss_type="e2e_tv",
            distribution_loss_impl="eager",
        )
        backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
        backend.config = SimpleNamespace(
            rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
        )
        backend.target_lm_head = SimpleNamespace(fc=torch.nn.Linear(8, 24, bias=False))
        full = dict(
            input_ids=torch.randint(0, 24, (4, 10)),
            hidden_states=torch.randn(4, 10, 16),
            target_last_hidden_states=torch.randn(4, 10, 8),
            loss_mask=torch.ones(4, 10),
            preselected_anchor_positions=torch.tensor([[1, 5]] * 4),
            preselected_anchor_keep_mask=torch.ones(4, 2, dtype=torch.bool),
        )
        full["loss_mask"][2:, [4, 8]] = 0
        full["loss_mask"][3, 2] = 0
        if selector_only and not extra:
            # Tied logits let us set coverage independently of the backbone.
            backend.target_lm_head.fc.weight.detach().zero_()
            chosen = torch.topk(torch.zeros(24), 12, sorted=False).indices
            missing = next(i for i in range(24) if i not in chosen)
            labels = torch.full_like(full["input_ids"], missing)
            labels[:2] = chosen[0]
            full["label_ids"] = labels
            for rank_id in range(2):
                local = {k: v[rank_id * 2 : rank_id * 2 + 2] for k, v in full.items()}
                with torch.no_grad():
                    mass = backend.compute_loss(model, local, 0)["diagnostics"][
                        "selector_weight_count"
                    ]
                assert bool(mass > 0) == (rank_id == 0)
        if extra:
            with torch.no_grad():
                masses = []
                for start in (0, 2):
                    local = {k: v[start : start + 2] for k, v in full.items()}
                    diag = backend.compute_loss(model, local, 0)["diagnostics"]
                    masses.append(
                        diag["selector_weight_count"] / diag["ce_weighted_token_count"]
                    )
                assert not torch.isclose(*masses)
        expected = deepcopy(model)
        # Independent oracle: one forward over the concatenated data, bypassing
        # the trainer's component normalization and distributed reductions.
        result = backend.compute_loss(expected, full, 0)
        (result["total_local_ploss"] / result["local_num_tokens"]).backward()
        if strategy == "fsdp2":
            from standalone_test_utils import shard_cpu_model

            shard_cpu_model(model)
            wrapped = model
        else:
            wrapped = torch.nn.parallel.DistributedDataParallel(model)
        trainer = make_cpu_trainer(wrapped, lr=0.1, distributed=True)
        trainer.backend, trainer.config, trainer.rank = backend, backend.config, rank

        def check():
            for param, ref in zip(
                model.parameters(), expected.parameters(), strict=True
            ):
                if ref.grad is None:
                    assert param.grad is None
                    continue
                grad = param.grad.full_tensor() if strategy == "fsdp2" else param.grad
                torch.testing.assert_close(grad, ref.grad, atol=1e-6, rtol=1e-5)
            return torch.tensor(0.0)

        trainer._clip_training_grad_norm = check
        row = 2 * rank
        batch = {k: v[row : row + 2] for k, v in full.items()}
        if split:
            from verl_speco.trainer.draft_training_loop import (
                _reference_training_parts_across_ranks,
            )

            parts = [
                {
                    k: (
                        v[:, i : i + 1].contiguous()
                        if k.startswith("preselected_")
                        else v
                    )
                    for k, v in batch.items()
                }
                for i in range(2)
            ]
            assert asyncio.run(
                _reference_training_parts_across_ranks(
                    trainer, parts, 0, device=torch.device("cpu")
                )
            )
        else:
            assert asyncio.run(
                trainer.training_step_from_batch(batch, 0, raise_on_error=True)
            )
        output.put((rank, trainer.optimizer_steps_total))


@pytest.mark.parametrize("strategy", ["ddp", "fsdp2"])
def test_mixed_rank_gradients_match_concatenated_batch(strategy):
    from standalone_test_utils import collect_gloo_workers

    assert collect_gloo_workers(
        _mixed_rank_worker,
        lambda rank, port, output: (rank, port, output, strategy),
        timeout=90,
    ) == [(0, 1), (1, 1)]


@pytest.mark.parametrize(
    "split,extra", [(False, None), (True, None), (False, "lk"), (False, "vat")]
)
def test_r8_selector_ce_unequal_coverage(split, extra):
    from standalone_test_utils import collect_gloo_workers

    assert collect_gloo_workers(
        _mixed_rank_worker,
        lambda rank, port, output: (rank, port, output, "ddp", True, split, extra),
        timeout=90,
    ) == [(0, 1), (1, 1)]


def test_cpu_optimizer_does_not_probe_npu():
    import os
    import torch

    assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
    layer = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1, foreach=False)
    layer(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    if hasattr(torch, "npu"):
        assert not torch.npu.is_available()
        assert torch.npu.device_count() == 0


def test_cpu_trainer_explicit_foreach():
    import torch
    from standalone_test_utils import make_cpu_trainer

    trainer = make_cpu_trainer(torch.nn.Linear(2, 1), lr=0.1, distributed=False)
    assert trainer.optimizer.defaults["foreach"] is False


@pytest.mark.parametrize("raw", [None, 1, 1.0, " 1 ", "1.0"])
def test_mixed_tv_one_logical_batch(raw):
    from verl_speco.integration.oldlogprob_layer_ids import validate_tv_accumulation

    validate_tv_accumulation(
        "DFLASH2", {"dflash2_tv_loss_alpha": 1, "gradient_accumulation_steps": raw}
    )


@pytest.mark.parametrize(
    "raw", [True, False, 0, 1.5, "1.00000000000000001", 2, "nan", "invalid"]
)
def test_mixed_tv_invalid_steps(raw):
    from verl_speco.integration.oldlogprob_layer_ids import validate_tv_accumulation

    with pytest.raises(ValueError, match="gradient_accumulation_steps=1"):
        validate_tv_accumulation(
            "DFLASH2", {"dflash2_tv_loss_alpha": 1, "gradient_accumulation_steps": raw}
        )


@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("ce,lk", [(1.0, 0.0), (0.0, 1.0)])
def test_non_tv_legacy_metrics_and_accumulation(monkeypatch, combine, ce, lk):
    import asyncio
    from contextlib import nullcontext
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel
    from verl_speco.trainer import base_trainer as bt

    try:
        from tests.unit.standalone_test_utils import make_cpu_trainer
    except ImportError:
        from standalone_test_utils import make_cpu_trainer

    monkeypatch.setattr(bt, "device_name", "cpu")
    monkeypatch.setattr(torch.amp, "autocast", lambda *a, **kw: nullcontext())
    torch.manual_seed(89)
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(_tiny_dflash2_config(selector_top_k=16)),
        block_size=4,
        num_anchors=2,
        ce_loss_alpha=ce,
        lk_loss_alpha=lk,
    )
    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(fc=torch.nn.Linear(8, 24, bias=False))
    backend.enable_standalone_training_metrics = True
    trainer = make_cpu_trainer(model, lr=0.1, distributed=False)
    trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
    trainer.combine_standalone_metrics = combine
    batch = dict(
        input_ids=torch.randint(0, 24, (1, 10)),
        hidden_states=torch.randn(1, 10, 16),
        target_last_hidden_states=torch.randn(1, 10, 8),
        loss_mask=torch.ones(1, 10),
        preselected_anchor_positions=torch.tensor([[1, 5]]),
        preselected_anchor_keep_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    sizes = []

    def reduce(values):
        sizes.append(values.numel())
        return values, 1

    trainer._reduce_loss_statistics = reduce
    mass = logged = 0.0
    expected_sizes = []
    for index in range(2):
        if index:
            batch["loss_mask"][:, [2, 3, 4]] = 0
        with torch.no_grad():
            result = backend.compute_loss(model, batch, 0)
        assert "supervised_tokens" not in result
        assert not any(k.startswith("tv_") for k in result["diagnostics"])
        local = float(result["local_num_tokens"])
        mass += local
        logged += float(result["total_local_ploss"]) / max(local, 1)
        expected_sizes.append(
            4
            + (trainer._pack_training_diagnostics(result)[1].numel() if combine else 0)
        )
        assert asyncio.run(
            trainer.training_step_from_batch(
                batch,
                0,
                raise_on_error=True,
                accumulation_steps=2,
                accumulation_index=index,
            )
        )
        assert trainer._training_metric_sums["dflash2/loss"] == pytest.approx(logged)
    assert sizes == expected_sizes
    assert trainer._last_optimizer_valid_tokens == int(mass)
    assert trainer.optimizer_steps_total == 1


def _build_selector_model(training, checkpoint_weight=1.0):
    """Use the production builder, replacing only model assets and config loading."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash2 import DFlash2DraftModel

    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        model=SimpleNamespace(path=""),
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(model_path="", training=training)
        ),
    )
    backend._get_target_hf_config = lambda: None
    backend._build_fallback_config = lambda *_: _tiny_dflash2_config(
        num_anchors=2, selector_loss_weight=checkpoint_weight
    )
    backend._normalize_dflash_config = lambda cfg, *_: cfg
    backend._build_target_lm_head = lambda *_: SimpleNamespace(
        fc=torch.nn.Linear(8, 24, bias=False)
    )
    with patch.object(DFlash2DraftModel, "load_embedding", return_value=None):
        model, _ = backend.build_model()
    return backend, model


@pytest.mark.parametrize(
    "tv,weight,mode,trainable,layout",
    [
        (0, 0, "ce", True, "dflash_aux"),
        (0, 1, "ce", True, "dflash_aux"),
        (0, 1, " TV ", True, "dflash_aux_plus_last"),
        (0, 0, " TV ", True, "dflash_aux"),
        (1, 0, "ce", False, "dflash_aux_plus_last"),
        (1, 1, "ce", True, "dflash_aux_plus_last"),
    ],
)
def test_dflash2_builder_selector_contract(tv, weight, mode, trainable, layout):
    pytest.importorskip("torch")
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
        validate_tv_accumulation,
    )

    cfg = dict(
        feature_store={"type": "torch_shard"},
        dflash2_tv_loss_alpha=tv,
        dflash2_selector_loss_weight=weight,
        dflash2_selector_loss_type=mode,
    )
    _, model = _build_selector_model(cfg)
    assert model.selector_loss_type == mode.strip().lower()
    assert resolve_drafter_hidden_states_layout("DFLASH2", cfg) == layout
    params = list(model.draft_model.candidate_selector.parameters())
    assert params and all(p.requires_grad == trainable for p in params)
    if model.mixed_tv:
        with pytest.raises(ValueError, match="gradient_accumulation_steps=1"):
            validate_tv_accumulation(
                "DFLASH2", dict(cfg, gradient_accumulation_steps=2)
            )


def _ddp_pure_tv_builder_worker(rank, port, steps):
    import asyncio

    from standalone_test_utils import gloo_process_group, make_cpu_trainer

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=50):
        import torch
        from verl_speco.trainer import base_trainer as bt

        bt.device_name = "cpu"
        torch.manual_seed(89)
        backend, model = _build_selector_model(
            dict(
                mode="offline",
                strategy="ddp",
                feature_store={"type": "torch_shard"},
                dflash2_ce_loss_alpha=0.0,
                dflash2_tv_loss_alpha=1.0,
                dflash2_selector_loss_weight=0.0,
                dflash2_distribution_loss_impl="eager",
                gradient_accumulation_steps=steps,
            )
        )
        ddp = torch.nn.parallel.DistributedDataParallel(
            model, find_unused_parameters=False, broadcast_buffers=False
        )
        trainer = make_cpu_trainer(ddp, lr=0.1, distributed=True)
        trainer.backend, trainer.config, trainer.rank = backend, backend.config, rank
        before = model.draft_model.fc.weight.detach().clone()
        torch.manual_seed(100 + rank)
        batch = dict(
            input_ids=torch.randint(0, 24, (1, 10)),
            hidden_states=torch.randn(1, 10, 16),
            target_last_hidden_states=torch.randn(1, 10, 8),
            loss_mask=torch.ones(1, 10),
            preselected_anchor_positions=torch.tensor([[1, 5]]),
            preselected_anchor_keep_mask=torch.ones(1, 2, dtype=torch.bool),
        )
        for update in range(2):
            for index in range(steps):
                assert asyncio.run(
                    trainer.training_step_from_batch(
                        batch,
                        update,
                        raise_on_error=True,
                        accumulation_steps=steps,
                        accumulation_index=index,
                    )
                )
            assert trainer.optimizer_steps_total == update + 1
            after = model.draft_model.fc.weight.detach().clone()
            assert torch.isfinite(after).all() and not torch.equal(after, before)
            other = after.clone()
            torch.distributed.broadcast(other, src=0)
            torch.testing.assert_close(after, other, atol=0, rtol=0)
            before = after


@pytest.mark.usefixtures("cpu_training_only")
@pytest.mark.parametrize("steps", [1, 2])
def test_ddp_pure_tv_torch_shard_builder(steps):
    import multiprocessing
    from standalone_test_utils import gloo_workers, join_workers

    with gloo_workers(
        multiprocessing.get_context("spawn"),
        _ddp_pure_tv_builder_worker,
        lambda rank, port: (rank, port, steps),
    ) as workers:
        join_workers(workers, 90)


@pytest.mark.usefixtures("cpu_training_only")
@pytest.mark.parametrize(
    "recipe",
    [
        "tv",
        "e2e_tv",
        "vat",
        "adaptive_hybrid",
        "alpha",
        "empty",
        "coverage",
        "masked",
        "invalid_teacher",
    ],
)
def test_tv_component_gradients(recipe):
    """Check the CE unit floor and per-objective global means before clipping."""
    from types import SimpleNamespace

    import torch
    from standalone_test_utils import make_cpu_trainer
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainerBackend,
        DFlash2TrainingModel,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel

    torch.manual_seed(89)
    small = recipe in {"tv", "e2e_tv"}
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(_tiny_dflash2_config(selector_top_k=24)),
        block_size=4,
        num_anchors=2,
        distribution_loss_impl="eager",
        selector_loss_type="tv",
        selector_loss_weight=1,
        tv_loss_type=recipe if small else "tv",
        tv_loss_alpha=1e-6 if small else 0,
        front_position_count=3 if small or recipe in {"coverage", "masked"} else 0,
        front_position_weight=0.01 if small else 0,
        lk_loss_alpha=0.5 if recipe in {"alpha", "adaptive_hybrid"} else 0,
        lk_loss_type="adaptive_hybrid" if recipe == "adaptive_hybrid" else "alpha",
        per_position_loss_weight="vat"
        if recipe in {"vat", "empty", "coverage", "masked", "invalid_teacher"}
        else "fixed_exp_decay",
        vat_config={"self_cov_weight": 0 if recipe == "masked" else 0.2},
    )
    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.target_lm_head = SimpleNamespace(fc=torch.nn.Linear(8, 24, bias=False))
    trainer = make_cpu_trainer(model, lr=0.1, distributed=False)
    batch = dict(
        input_ids=torch.randint(0, 24, (4, 10)),
        hidden_states=torch.randn(4, 10, 16),
        target_last_hidden_states=torch.randn(4, 10, 8),
        loss_mask=torch.ones(4, 10),
        preselected_anchor_positions=torch.tensor([[1, 5]] * 4),
        preselected_anchor_keep_mask=torch.ones(4, 2, dtype=torch.bool),
    )
    batch["loss_mask"][2:, [4, 8]] = 0
    batch["loss_mask"][3, 2] = 0
    if recipe == "empty":
        batch["loss_mask"][2:] = 0
    if recipe in {"masked", "invalid_teacher"}:
        import asyncio

        if recipe == "invalid_teacher":
            batch["target_last_hidden_states"][0, 1] = float("nan")
        trainer.backend, trainer.config, trainer.rank = backend, backend.config, 0
        assert not asyncio.run(
            trainer.training_step_from_batch(batch, 0, raise_on_error=True)
        )
        assert trainer.optimizer_steps_total == 0
        return
    if recipe == "alpha":
        batch["target_last_hidden_states"][0, 1] = float("nan")
    params = [p for p in model.parameters() if p.requires_grad]
    # Full-batch model means bypass the trainer's distributed component path.
    full = backend.compute_loss(model, batch, 0)
    mass = full["local_num_tokens"]
    expected = full["total_local_ploss"] / mass
    if small:
        assert 0 < mass < 1
        ce = full["component_sums"][0]
        expected = expected - ce / mass + ce
    reference = torch.autograd.grad(expected, params, allow_unused=True)
    parts = [
        backend.compute_loss(model, {k: v[i : i + 2] for k, v in batch.items()}, 0)
        for i in (0, 2)
    ]
    stats = []

    def collect(values):
        stats.append(values)
        return values, 1

    trainer._reduce_loss_statistics = collect
    for part in parts:
        trainer._scale_tv_loss(dict(part))
    trainer._reduce_loss_statistics = lambda _: (sum(stats), 2)
    for part in parts:
        trainer._scale_tv_loss(part)
    actual = sum(p["total_local_ploss"] for p in parts) / sum(
        p["local_num_tokens"] for p in parts
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, params, allow_unused=True),
        reference,
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.parametrize("objective", ["selector", "backbone", "ce"])
def test_tv_rejects_draft_opd(objective):
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    with pytest.raises(ValueError, match="drafter_opd"):
        DFlash2TrainingModel(
            draft_model=DFlash2DraftModel(_tiny_dflash2_config(selector_top_k=24)),
            block_size=4,
            num_anchors=2,
            tv_loss_alpha=float(objective == "backbone"),
            selector_loss_type="tv" if objective == "selector" else "ce",
            selector_loss_weight=1,
            drafter_opd_config={"enable": True, "anchor_planner": "random"},
        )


def test_dflash2_opd_rejected_before_builder_reads_assets():
    from types import SimpleNamespace
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
    )

    training = {"drafter_opd": {"enable": True}}
    backend = DFlash2TrainerBackend.__new__(DFlash2TrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training=training))
    )
    with pytest.raises(ValueError, match="drafter_opd"):
        backend.build_model()
    assert resolve_drafter_hidden_states_layout("DFLASH2", training) == "dflash_aux"
    assert (
        resolve_drafter_hidden_states_layout("DFLASH", training)
        == "dflash_aux_plus_last"
    )


@pytest.mark.parametrize("steps", [None, 1, 1.0, "1.0", "2", 2])
def test_pure_tv_accumulation_contract(steps):
    from verl_speco.integration.oldlogprob_layer_ids import validate_tv_accumulation

    validate_tv_accumulation(
        "DFLASH",
        {
            "dflash_tv_loss_alpha": 1,
            "dflash_ce_loss_alpha": 0,
            "gradient_accumulation_steps": steps,
        },
    )


@pytest.mark.parametrize("scope", ["fixture", "gloo"])
def test_cpu_isolation_preloads_lazy_npu(monkeypatch, tmp_path, scope):
    import importlib
    import os
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch
    from torch.utils.checkpoint import DefaultDeviceType
    from standalone_test_utils import gloo_process_group

    # Simulate a lazy extension registering an accelerator during import.
    fake = SimpleNamespace(
        is_available=Mock(side_effect=AssertionError("unexpected device probe")),
        device_count=lambda: 1,
        is_initialized=lambda: True,
    )
    probe = fake.is_available
    monkeypatch.setattr(torch, "_test_npu", fake, raising=False)
    monkeypatch.setattr(torch, "npu", None, raising=False)
    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "torch_npu.py").write_text(
        "import torch\n"
        "from torch.utils.checkpoint import DefaultDeviceType\n"
        "torch.npu = torch._test_npu\n"
        "DefaultDeviceType.set_device_type('npu')\n"
    )
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
    previous = DefaultDeviceType.get_device_type()
    if scope == "gloo":
        monkeypatch.setattr(
            torch.distributed, "init_process_group", lambda *a, **k: None
        )
        monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
        context = gloo_process_group(0, "unused", timeout=1)
    else:
        from contextlib import contextmanager
        from tests.unit.conftest import cpu_training_only

        context = contextmanager(cpu_training_only.__wrapped__)()
    try:
        with context:
            importlib.import_module("torch_npu")
            assert DefaultDeviceType.get_device_type() == "cpu"
            assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
            assert torch.npu.is_available is not probe
            assert not torch.npu.is_initialized()
            assert torch.npu.device_count() == 0
        probe.assert_not_called()
        assert fake.is_available is probe
        assert DefaultDeviceType.get_device_type() == previous
        assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1"
    finally:
        sys.modules.pop("torch_npu", None)
        DefaultDeviceType.set_device_type(previous)


@pytest.mark.parametrize("weight", [None, 0.0, 0.5])
def test_selector_weight_independent_of_checkpoint(weight):
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_drafter_hidden_states_layout,
        validate_tv_accumulation,
    )

    cfg = dict(dflash2_selector_loss_type="tv", dflash2_selector_loss_weight=weight)
    _, model = _build_selector_model(cfg, checkpoint_weight=0 if weight is None else 2)
    assert model.selector_loss_weight == (1.0 if weight is None else weight)
    assert (
        resolve_drafter_hidden_states_layout("DFLASH2", cfg) == "dflash_aux_plus_last"
    ) == bool(model.selector_loss_weight)
    cfg.update(
        dflash2_tv_loss_alpha=1, dflash2_ce_loss_alpha=0, gradient_accumulation_steps=2
    )
    if model.selector_loss_weight:
        with pytest.raises(ValueError, match="gradient_accumulation_steps"):
            validate_tv_accumulation("DFLASH2", cfg)
    else:
        validate_tv_accumulation("DFLASH2", cfg)


@pytest.mark.parametrize("objective", ["tv", "e2e_tv"])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("chunk", [0, 3])
def test_tv_logits_chunk_storage_and_gradients(monkeypatch, objective, filtered, chunk):
    """Checkpoint inputs must reuse CE logits, even when some rows are invalid."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    torch.manual_seed(37)
    cfg = _tiny_dflash2_config()
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(cfg),
        block_size=cfg.block_size,
        num_anchors=cfg.num_anchors,
        ce_loss_alpha=0.5,
        tv_loss_alpha=1.0,
        tv_loss_type=objective,
        tv_chunk_size=chunk,
        distribution_loss_impl="eager",
        selector_loss_weight=0.0,
    )
    target = torch.randn(2, 12, cfg.hidden_size)
    if filtered:
        target[0, 2] = torch.nan
        target[1, 6] = torch.inf
    batch = dict(
        input_ids=torch.randint(cfg.vocab_size, (2, 12)),
        hidden_states_list=[
            torch.randn(2, 12, cfg.target_hidden_size) for _ in cfg.target_layer_ids
        ],
        target_last_hidden_states=target,
        loss_mask=torch.ones(2, 12),
        lm_head_weight=torch.randn(cfg.vocab_size, cfg.hidden_size),
        preselected_anchor_positions=torch.tensor([[1, 5], [2, 6]]),
        preselected_anchor_keep_mask=torch.ones(2, 2, dtype=torch.bool),
    )
    logits = []
    ce = torch.nn.functional.cross_entropy

    def capture(x, *args, **kwargs):
        logits.append(x)
        return ce(x, *args, **kwargs)

    saved = []

    def pack(t):
        if t.ndim == 2 and t.size(1) == cfg.vocab_size:
            saved.append(t.untyped_storage().data_ptr())
        return t

    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.functional, "cross_entropy", capture)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss, *_, metrics = model(**batch)
    assert len(logits) == 1
    n = 10 if filtered else 12
    assert metrics["tv_token_count"].item() == n
    # CE can save log-softmax outputs. Count only aliases of the original logits.
    assert saved.count(logits[0].untyped_storage().data_ptr()) == (
        n + (chunk or n) - 1
    ) // (chunk or n)
    actual = torch.autograd.grad(loss, logits[0])[0]
    with torch.no_grad():
        torch.testing.assert_close(model(**batch)[0], loss)

    def reference(draft_input, target_hidden, weight, *, use_logits, rows):
        assert use_logits
        return model._tv_chunk_from_logits(draft_input[rows], target_hidden, weight)

    monkeypatch.setattr(model, "_tv_values", reference)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", capture)
    expected = model(**batch)[0]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(actual, torch.autograd.grad(expected, logits[-1])[0])


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("ce", [0.0, 1.0])
def test_selector_tv_rejects_degenerate_top_k(k, ce):
    pytest.importorskip("torch")
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    draft = DFlash2DraftModel(_tiny_dflash2_config(selector_top_k=k))
    with pytest.raises(ValueError, match="selector_top_k >= 2"):
        DFlash2TrainingModel(
            draft_model=draft, ce_loss_alpha=ce, selector_loss_type=" TV "
        )


@pytest.mark.parametrize("width", [1, 2])
def test_selector_tv_effective_candidates(width):
    torch = pytest.importorskip("torch")
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    torch.manual_seed(7)
    model = DFlash2TrainingModel(
        draft_model=DFlash2DraftModel(_tiny_dflash2_config(selector_top_k=2)),
        ce_loss_alpha=0,
        selector_loss_type="tv",
    )
    # Give the teacher and draft opposite rankings for a non-flat TV objective.
    args = dict(
        input_ids=torch.tensor([[0, 1]]),
        safe_label_indices=torch.tensor([[[1]]]),
        active_mask=torch.tensor([True]),
        active_hidden=torch.ones(1, 8),
        active_logits=torch.tensor([[1.0, 0.0]])[:, :width],
        active_targets=torch.tensor([0]),
        active_weights=torch.ones(1),
        active_target_hidden=torch.ones(1, 8),
        lm_head_weight=torch.tensor([[0.0] * 8, [1.0] * 8])[:width],
    )
    if width == 1:
        with pytest.raises(ValueError, match="selector_top_k >= 2"):
            model._auxiliary_loss(**args)
        return
    loss, _ = model._auxiliary_loss(**args)
    loss.backward()
    grad = model.draft_model.candidate_selector.hidden_projection.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize(
    "settings",
    [
        dict(ce_loss_alpha=1),
        dict(tv_loss_alpha=1),
        dict(lk_loss_alpha=1),
        dict(
            per_position_loss_weight="vat",
            vat_config={"kd_weight": None, "accept_head_weight": 0},
        ),
        dict(
            per_position_loss_weight="vat",
            vat_config={"kd_weight": 0, "accept_head_weight": 1},
        ),
        dict(
            per_position_loss_weight="vat",
            vat_config={"kd_weight": 0, "accept_head_weight": 0, "self_cov_weight": 1},
        ),
        dict(selector_loss_type="ce"),
        dict(ce_loss_alpha=1, selector_loss_weight=0),
    ],
)
def test_selector_tv_preserves_other_backbones(settings):
    pytest.importorskip("torch")
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    options = dict(ce_loss_alpha=0, selector_loss_type="tv")
    options.update(settings)
    k = (
        1
        if options["selector_loss_type"] == "ce"
        or options.get("selector_loss_weight") == 0
        else 5
    )
    draft = DFlash2DraftModel(_tiny_dflash2_config(selector_top_k=k))
    draft.freeze_embedding()
    before = [p.requires_grad for p in draft.parameters()]
    DFlash2TrainingModel(draft_model=draft, **options)
    assert draft.fc.weight.requires_grad
    assert [p.requires_grad for p in draft.parameters()] == before


@pytest.mark.parametrize("weight_only_vat", [False, True])
def test_selector_tv_only_adamw_freezes_backbone(weight_only_vat):
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf
    from standalone_test_utils import make_cpu_trainer
    from verl_speco.trainer.draft_training_loop import _trainable_snapshot_parameters

    torch.manual_seed(37)
    cfg = dict(dflash2_ce_loss_alpha=0, dflash2_selector_loss_type="tv")
    if weight_only_vat:
        cfg.update(
            dflash2_per_position_loss_weight="vat",
            vat=dict(kd_weight=0, accept_head_weight=0, self_cov_weight=0),
        )
    backend, model = _build_selector_model(cfg)
    selector = set(model.draft_model.candidate_selector.parameters())
    backbone = {p: p.detach().clone() for p in model.parameters() if p not in selector}
    assert backbone and selector
    assert all(not p.requires_grad for p in backbone)
    assert set(_trainable_snapshot_parameters(model).values()) == selector
    optim_cfg = OmegaConf.create(dict(lr=1e-3, weight_decay=0.1))
    optimizer = backend.setup_optimizer(model, optim_cfg)
    assert {p for group in optimizer.param_groups for p in group["params"]} == selector
    # Keep CPU AdamW from probing accelerator kernels. The second step
    # restores these group options together with the optimizer state.
    for group in optimizer.param_groups:
        group.update(foreach=False, fused=False)
    trainer = make_cpu_trainer(model, lr=1e-3, distributed=False)
    batch = dict(
        input_ids=torch.randint(0, 24, (4, 10)),
        hidden_states=torch.randn(4, 10, 16),
        target_last_hidden_states=torch.randn(4, 10, 8),
        loss_mask=torch.ones(4, 10),
        preselected_anchor_positions=torch.tensor([[1, 5]] * 4),
        preselected_anchor_keep_mask=torch.ones(4, 2, dtype=torch.bool),
    )
    for step in range(2):
        if step:
            state = optimizer.state_dict()
            optimizer = backend.setup_optimizer(model, optim_cfg)
            optimizer.load_state_dict(state)
        optimizer.zero_grad(set_to_none=True)
        before = {p: p.detach().clone() for p in selector}
        result = backend.compute_loss(model, batch, step)
        trainer._scale_tv_loss(result)
        (result["total_local_ploss"] / result["local_num_tokens"]).backward()
        assert all(p.grad is None for p in backbone)
        assert all(torch.isfinite(p.grad).all() for p in selector)
        assert any(p.grad.abs().sum() > 0 for p in selector)
        optimizer.step()
        assert all(torch.equal(p, w) for p, w in backbone.items())
        assert any(not torch.equal(p, w) for p, w in before.items())


@pytest.mark.parametrize("source", ["fresh", "flat", "nested"])
@pytest.mark.parametrize("rank", [0, 1])
def test_selector_tv_only_effective_rank(tmp_path, source, rank):
    import json

    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel

    config = _tiny_dflash2_config(selector_rank=rank, selector_top_k=5)
    if source != "fresh":
        data = config.to_dict()
        if source == "nested":
            del data["selector_rank"]
        else:
            del data["dflash_config"]["selector_rank"]
        (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
        config = DFlash2Config.from_dflash2_pretrained(str(tmp_path))
    draft = DFlash2DraftModel(config)
    assert draft.candidate_selector.rank == rank
    options = dict(draft_model=draft, ce_loss_alpha=0, selector_loss_type="tv")
    if rank == 0:
        before = [p.requires_grad for p in draft.parameters()]
        with pytest.raises(ValueError, match="selector_rank"):
            DFlash2TrainingModel(**options)
        assert [p.requires_grad for p in draft.parameters()] == before
    else:
        model = DFlash2TrainingModel(**options)
        trainable = {p for p in model.parameters() if p.requires_grad}
        assert trainable == set(draft.candidate_selector.parameters())
        assert all(p.numel() > 0 for p in trainable)


@pytest.mark.parametrize(
    "settings",
    [
        dict(selector_loss_type="ce"),
        dict(ce_loss_alpha=1, selector_loss_weight=0),
        dict(ce_loss_alpha=1),
        dict(tv_loss_alpha=1),
        dict(lk_loss_alpha=1),
        dict(per_position_loss_weight="vat", vat_config={"kd_weight": 1}),
    ],
)
def test_selector_zero_rank_preserves_other_objectives(settings):
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    draft = DFlash2DraftModel(_tiny_dflash2_config(selector_rank=0))
    options = dict(ce_loss_alpha=0, selector_loss_type="tv")
    options.update(settings)
    DFlash2TrainingModel(draft_model=draft, **options)
    assert draft.fc.weight.requires_grad


def test_selector_tv_only_zero_rank_with_weight_only_vat():
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
    from verl_speco.models.dflash2 import DFlash2DraftModel

    with pytest.raises(ValueError, match="selector_rank"):
        DFlash2TrainingModel(
            draft_model=DFlash2DraftModel(_tiny_dflash2_config(selector_rank=0)),
            ce_loss_alpha=0,
            selector_loss_type="tv",
            per_position_loss_weight="vat",
            vat_config={"kd_weight": 0, "accept_head_weight": 0, "self_cov_weight": 0},
        )
