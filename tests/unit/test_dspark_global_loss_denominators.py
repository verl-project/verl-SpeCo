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
"""D0-2: DSpark auxiliary losses normalize by their own global denominators."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from verl_speco.backends import loss_terms as loss_terms_mod  # noqa: E402
from verl_speco.backends.dspark_trainer_backend import (  # noqa: E402
    DSparkTrainerBackend,
    DSparkTrainingModel,
)
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel  # noqa: E402

from standalone_test_utils import (  # noqa: E402
    collect_gloo_workers,
    dspark_reference_backend,
    gloo_process_group,
    make_cpu_trainer,
)


def _tiny_dspark_config(*, enable_confidence_head: bool = True) -> DSparkConfig:
    return DSparkConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        markov_rank=4,
        markov_head_type="vanilla",
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_markov=True,
    )


def _tiny_dspark_model(
    *,
    l1_loss_alpha: float = 0.5,
    lk_loss_alpha: float = 0.3,
    lk_loss_type: str = "alpha",
    confidence_head_alpha: float = 0.4,
) -> DSparkTrainingModel:
    config = _tiny_dspark_config(enable_confidence_head=confidence_head_alpha > 0)
    return DSparkTrainingModel(
        draft_model=DSparkDraftModel(config),
        block_size=2,
        num_anchors=2,
        loss_decay_gamma=7.0,
        ce_loss_alpha=0.6,
        l1_loss_alpha=l1_loss_alpha,
        lk_loss_alpha=lk_loss_alpha,
        lk_loss_type=lk_loss_type,
        confidence_head_alpha=confidence_head_alpha,
        per_position_loss_weight="fixed_exp_decay",
    )


def _tiny_batch(batch_size: int = 1) -> dict[str, torch.Tensor]:
    input_ids = torch.arange(1, 7).unsqueeze(0).repeat(batch_size, 1)
    if batch_size > 1:
        input_ids[1] = input_ids[1] + 6
    hidden_states = torch.randn(batch_size, 6, 16)
    loss_mask = torch.ones(batch_size, 6)
    target_hidden = torch.randn(batch_size, 6, 8)
    return {
        "input_ids": input_ids,
        "hidden_states": hidden_states,
        "loss_mask": loss_mask,
        "target_last_hidden_states": target_hidden,
        "preselected_anchor_positions": torch.tensor([[1, 3]]).repeat(batch_size, 1),
        "preselected_anchor_keep_mask": torch.ones(batch_size, 2, dtype=torch.bool),
    }


class _ManualSGD:
    """CPU-safe SGD step that avoids optional accelerator optimizer patches."""

    def __init__(self, parameters, lr: float):
        self.parameters = list(parameters)
        self.param_groups = [{"lr": float(lr)}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.parameters:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        lr = float(self.param_groups[0]["lr"])
        for parameter in self.parameters:
            if parameter.grad is not None:
                parameter.add_(parameter.grad, alpha=-lr)


def _manual_sgd_update(parameters, lr: float) -> None:
    with torch.no_grad():
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.add_(parameter.grad, alpha=-lr)


def _small_dspark_backend(head: torch.Tensor) -> DSparkTrainerBackend:
    backend = DSparkTrainerBackend.__new__(DSparkTrainerBackend)
    backend.target_lm_head = SimpleNamespace(fc=SimpleNamespace(weight=head))
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    backend.use_ulysses_sp = False
    return backend


def test_loss_term_helpers_enforce_contract_and_scale_backward():
    numerator = torch.tensor(2.0, requires_grad=True)
    denominator = torch.tensor(5.0)
    terms = loss_terms_mod.normalize_loss_terms(
        {"ce": {"numerator": numerator, "denominator": denominator, "weight": 3.0}}
    )
    stats = loss_terms_mod.loss_term_statistics(terms)
    assert stats.tolist() == [2.0, 5.0]

    global_stats = loss_terms_mod.split_global_loss_term_statistics(
        terms, torch.tensor([10.0, 20.0])
    )
    objective = loss_terms_mod.global_loss_term_objective(terms, global_stats)
    torch.testing.assert_close(objective, torch.tensor(1.5))

    local_loss = loss_terms_mod.local_loss_term_backward(
        terms, global_stats, reduce_world_size=2
    )
    local_loss.backward()
    # The rank-local objective carries the world-size factor that cancels the
    # FSDP/DDP gradient mean over the two ranks: 2 * 3 / 20.
    torch.testing.assert_close(numerator.grad, torch.tensor(6.0 / 20.0))

    with pytest.raises(ValueError, match="detached"):
        loss_terms_mod.normalize_loss_terms(
            {
                "ce": {
                    "numerator": torch.tensor(1.0, requires_grad=True),
                    "denominator": torch.tensor(1.0, requires_grad=True),
                    "weight": 1.0,
                }
            }
        )
    with pytest.raises(ValueError, match="missing required keys"):
        loss_terms_mod.normalize_loss_terms(
            {"ce": {"numerator": torch.tensor(1.0), "weight": 1.0}}
        )
    with pytest.raises(ValueError, match="non-scalar|scalar"):
        loss_terms_mod.normalize_loss_terms(
            {
                "ce": {
                    "numerator": torch.ones(2),
                    "denominator": torch.tensor(1.0),
                    "weight": 1.0,
                }
            }
        )
    with pytest.raises(ValueError, match="floating dtype"):
        loss_terms_mod.normalize_loss_terms(
            {
                "ce": {
                    "numerator": torch.tensor(1),
                    "denominator": torch.tensor(1.0),
                    "weight": 1.0,
                }
            }
        )
    with pytest.raises(ValueError, match="floating dtype"):
        loss_terms_mod.normalize_loss_terms(
            {
                "ce": {
                    "numerator": torch.tensor(1.0),
                    "denominator": torch.tensor(1),
                    "weight": 1.0,
                }
            }
        )
    bf16_terms = loss_terms_mod.normalize_loss_terms(
        {
            "ce": {
                "numerator": torch.tensor(2.0, dtype=torch.bfloat16),
                "denominator": torch.tensor(5.0, dtype=torch.bfloat16),
                "weight": 1.0,
            }
        }
    )
    bf16_stats = loss_terms_mod.loss_term_statistics(bf16_terms)
    assert bf16_stats.dtype == torch.float32
    floor_terms = loss_terms_mod.normalize_loss_terms(
        {
            "ce": {
                "numerator": torch.tensor(1.0),
                "denominator": torch.tensor(1.0),
                "weight": 1.0,
                "denominator_floor": 0.0,
            }
        }
    )
    floor_stats = loss_terms_mod.split_global_loss_term_statistics(
        floor_terms, torch.tensor([4.0, 1e-8])
    )
    assert floor_stats["ce"]["denominator"].item() == pytest.approx(1e-8)
    default_stats = loss_terms_mod.split_global_loss_term_statistics(
        terms, torch.tensor([4.0, 1e-8])
    )
    assert default_stats["ce"]["denominator"].item() == pytest.approx(1e-6)
    with pytest.raises(ValueError, match="denominator_floor"):
        loss_terms_mod.normalize_loss_terms(
            {
                "ce": {
                    "numerator": torch.tensor(1.0),
                    "denominator": torch.tensor(1.0),
                    "weight": 1.0,
                    "denominator_floor": -1.0,
                }
            }
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("ce_loss_alpha", -0.1),
        ("ce_loss_alpha", float("nan")),
        ("l1_loss_alpha", float("inf")),
        ("lk_loss_alpha", -1.0),
        ("confidence_head_alpha", -0.5),
    ],
)
def test_dspark_rejects_invalid_loss_alpha_at_init(field, value):
    config = _tiny_dspark_config(enable_confidence_head=True)
    kwargs = {
        "ce_loss_alpha": 0.1,
        "l1_loss_alpha": 0.0,
        "lk_loss_alpha": 0.0,
        "confidence_head_alpha": 0.0,
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match="finite and non-negative"):
        DSparkTrainingModel(draft_model=DSparkDraftModel(config), **kwargs)


def test_dspark_exposes_per_term_local_sums_and_denominators():
    torch.manual_seed(41)
    model = _tiny_dspark_model()
    header = torch.randn(32, 8)
    backend = _small_dspark_backend(header)
    batch = _tiny_batch()

    result = backend.compute_loss(model, batch, 0)

    assert set(result["loss_terms"]) == {"ce", "l1", "lk", "confidence"}
    assert "loss_terms" not in result["diagnostics"]
    weights = {
        "ce": 0.6,
        "l1": 0.5,
        "lk": 0.3,
        "confidence": 0.4,
    }
    expected_diagnostics = {
        "ce": ("ce_loss_sum", "ce_weighted_token_count"),
        "l1": ("l1_loss_sum", "l1_weighted_token_count"),
        "lk": ("lk_loss_sum", "lk_weighted_token_count"),
        "confidence": ("confidence_loss_sum", "confidence_weighted_token_count"),
    }
    for name, term in result["loss_terms"].items():
        assert term["weight"] == pytest.approx(weights[name])
        assert term["numerator"].requires_grad
        assert not term["denominator"].requires_grad
        sum_key, den_key = expected_diagnostics[name]
        torch.testing.assert_close(
            term["numerator"].detach(),
            result["diagnostics"][sum_key],
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            term["denominator"],
            result["diagnostics"][den_key],
            atol=0,
            rtol=0,
        )

    # The legacy local objective still matches its diagnostics for callers that
    # invoke the backend directly.
    legacy_local = sum(
        term["weight"]
        * result["diagnostics"][expected_diagnostics[name][0]]
        / result["diagnostics"][expected_diagnostics[name][1]]
        for name, term in result["loss_terms"].items()
    )
    torch.testing.assert_close(
        result["total_local_ploss"] / result["local_num_tokens"],
        legacy_local,
        atol=1e-6,
        rtol=1e-6,
    )
    direct_diagnostics = model(
        input_ids=batch["input_ids"],
        hidden_states_list=batch["hidden_states"],
        loss_mask=batch["loss_mask"],
        lm_head_weight=header,
        target_last_hidden_states=batch["target_last_hidden_states"],
        preselected_anchor_positions=batch["preselected_anchor_positions"],
        preselected_anchor_keep_mask=batch["preselected_anchor_keep_mask"],
    )[-1]
    assert "_loss_terms" not in direct_diagnostics
    assert model._last_loss_terms is not None


def test_dspark_empty_active_batch_keeps_all_term_keys():
    torch.manual_seed(43)
    model = _tiny_dspark_model()
    header = torch.randn(32, 8)
    backend = _small_dspark_backend(header)
    batch = _tiny_batch()
    batch["loss_mask"] = torch.zeros_like(batch["loss_mask"])
    batch["preselected_anchor_keep_mask"] = torch.zeros_like(
        batch["preselected_anchor_keep_mask"]
    )

    result = backend.compute_loss(model, batch, 0)

    assert set(result["loss_terms"]) == {"ce", "l1", "lk", "confidence"}
    for term in result["loss_terms"].values():
        assert term["numerator"].requires_grad
        assert float(term["denominator"]) == 0.0
    assert torch.isfinite(result["total_local_ploss"])


def test_dspark_adaptive_hybrid_uses_global_reducer_statistics():
    eta = 3.0
    model = _tiny_dspark_model(
        l1_loss_alpha=0.0,
        lk_loss_alpha=1.0,
        lk_loss_type="adaptive_hybrid",
        confidence_head_alpha=0.0,
    )
    draft_probs = torch.tensor([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3]], dtype=torch.float32)
    target_probs = torch.tensor(
        [[0.45, 0.4, 0.15], [0.1, 0.2, 0.7]], dtype=torch.float32
    )
    weights = torch.tensor([1.0, 2.0])
    observed = {}

    def reducer(stats):
        observed["stats"] = stats.detach().clone()
        return (
            torch.stack(
                [
                    torch.tensor(1.5, dtype=stats.dtype),
                    torch.tensor(2.0, dtype=stats.dtype),
                ]
            ),
            2,
        )

    _, _, _, _, _, _, lk_sum, loss_den, _ = (
        model._compute_distribution_losses_for_active(
            active_hidden=torch.zeros(2, 3),
            active_prev_tokens=torch.zeros(2, dtype=torch.long),
            active_target_hidden=target_probs.log(),
            active_weights=weights,
            lm_head_weight=torch.eye(3),
            active_draft_log_probs=draft_probs.log(),
            loss_statistics_reducer=reducer,
        )
    )
    acceptance = torch.minimum(draft_probs, target_probs).sum(dim=-1)
    torch.testing.assert_close(observed["stats"][0], acceptance.sum())
    torch.testing.assert_close(observed["stats"][1], torch.tensor(2.0))
    forward_kl = (target_probs * (target_probs.log() - draft_probs.log())).sum(dim=-1)
    tv = 1.0 - acceptance
    global_weight = torch.exp(-eta * (torch.tensor(1.5) / 2.0))
    expected = (
        global_weight * (forward_kl * weights).sum()
        + (1.0 - global_weight) * (tv * weights).sum()
    )
    torch.testing.assert_close(lk_sum, expected)
    assert loss_den.item() == pytest.approx(weights.sum().item())


def test_dspark_adaptive_hybrid_reduces_empty_active_batch():
    model = _tiny_dspark_model(
        l1_loss_alpha=0.0,
        lk_loss_alpha=1.0,
        lk_loss_type="adaptive_hybrid",
        confidence_head_alpha=0.0,
    )
    torch.manual_seed(42)
    batch = _tiny_batch()
    batch["loss_mask"] = torch.zeros_like(batch["loss_mask"])
    batch["preselected_anchor_keep_mask"] = torch.zeros_like(
        batch["preselected_anchor_keep_mask"]
    )
    calls = []

    def reducer(stats):
        calls.append(stats.detach().clone())
        return stats, 1

    result = model(
        input_ids=batch["input_ids"],
        hidden_states_list=batch["hidden_states"],
        loss_mask=batch["loss_mask"],
        lm_head_weight=torch.randn(32, 8),
        target_last_hidden_states=batch["target_last_hidden_states"],
        preselected_anchor_positions=batch["preselected_anchor_positions"],
        preselected_anchor_keep_mask=batch["preselected_anchor_keep_mask"],
        loss_statistics_reducer=reducer,
    )
    assert result[-1]["lk_weighted_token_count"].item() == 0.0
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], torch.zeros(2))

    calls.clear()
    batch = _tiny_batch()
    batch["target_last_hidden_states"] = torch.full_like(
        batch["target_last_hidden_states"], float("nan")
    )
    result = model(
        input_ids=batch["input_ids"],
        hidden_states_list=batch["hidden_states"],
        loss_mask=batch["loss_mask"],
        lm_head_weight=torch.randn(32, 8),
        target_last_hidden_states=batch["target_last_hidden_states"],
        preselected_anchor_positions=batch["preselected_anchor_positions"],
        preselected_anchor_keep_mask=batch["preselected_anchor_keep_mask"],
        loss_statistics_reducer=reducer,
    )
    assert result[-1]["lk_weighted_token_count"].item() == 0.0
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], torch.zeros(2))


def test_loss_term_backward_scales_p_weight_and_rejects_unsupported_weights(
    monkeypatch,
):
    import verl_speco.trainer.base_trainer as trainer_module

    monkeypatch.setattr(trainer_module, "device_name", "cpu")

    def make_trainer(kind):
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.3, -0.2]]))
        trainer = make_cpu_trainer(model, lr=0.1, distributed=False)
        trainer.optimizer = _ManualSGD(model.parameters(), lr=0.1)
        trainer.rank = 0

        def compute_loss(module, batch, _pad):
            prediction = module(batch["x"]).float().squeeze(-1)
            numerator = (prediction - batch["y"]).square().sum()
            result = {
                "total_local_vloss": numerator * 0,
                "total_local_ploss": numerator * 0,
                "local_num_tokens": torch.tensor(4.0),
                "v_weight": 0.0,
                "p_weight": 2.5,
                "loss_terms": {
                    "ce": {
                        "numerator": numerator,
                        "denominator": torch.tensor(4.0),
                        "weight": 0.5,
                    }
                },
            }
            if kind == "v_weight":
                result["v_weight"] = 1.0
            elif kind == "lattice":
                result["lattice_loss_sum"] = numerator
                result["lattice_token_count"] = torch.tensor(4.0)
            return result

        trainer.backend = SimpleNamespace(
            model_type="dspark",
            compute_loss=compute_loss,
            enable_standalone_training_metrics=False,
        )
        return model, trainer

    x = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])
    y = torch.tensor([0.5, -0.25])
    batch = {"x": x, "y": y, "_speco_sample_count": 1}
    model, trainer = make_trainer("ok")
    weight_ref = model.weight.detach().clone().requires_grad_(True)
    prediction = (x @ weight_ref.T).squeeze(-1)
    reference = 2.5 * 0.5 * ((prediction - y).square().sum() / 4.0)
    reference.backward()
    expected = model.weight.detach() - 0.1 * weight_ref.grad
    assert asyncio.run(trainer._training_step_on_batch(batch, 0))
    torch.testing.assert_close(model.weight, expected, atol=1e-5, rtol=1e-5)

    for kind, message in (
        ("v_weight", "nonzero v_weight"),
        ("lattice", "lattice losses"),
    ):
        _, trainer = make_trainer(kind)
        with pytest.raises(ValueError, match=message):
            asyncio.run(trainer._training_step_on_batch(batch, 0))


def _gloo_term_accumulation_worker(rank, port, results):
    import verl_speco.trainer.base_trainer as trainer_module

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        trainer_module.device_name = "cpu"
        lr = 0.1

        def make_batch(worker, micro):
            generator = torch.Generator().manual_seed(1000 + worker * 17 + micro)
            return {
                "x": torch.randn(2, 2, generator=generator),
                "y": torch.randn(2, generator=generator),
                "z": torch.randn(2, generator=generator),
                "ce_w": torch.rand(2, generator=generator) + 0.5,
                "l1_w": torch.rand(2, generator=generator) + 0.5,
                "ce_den": torch.tensor(1.5 + worker + 2 * micro),
                "l1_den": torch.tensor(0.75 + 2 * worker + micro),
            }

        def local_objective(model, batch):
            with torch.amp.autocast(device_type="cpu", enabled=False):
                prediction = model(batch["x"].float()).float().squeeze(-1)
            ce_num = ((prediction - batch["y"]).square() * batch["ce_w"]).sum()
            l1_num = ((prediction - batch["z"]).square() * batch["l1_w"]).sum()
            return ce_num, l1_num

        def compute_loss(model, batch, _pad):
            ce_num, l1_num = local_objective(model, batch)
            # Legacy fields are deliberately wrong so this test only passes if
            # the trainer consumes the per-term contract.
            legacy = (ce_num / batch["ce_den"] + l1_num / batch["l1_den"]) * 7.0
            return {
                "total_local_vloss": torch.zeros(()),
                "total_local_ploss": legacy,
                "local_num_tokens": batch["ce_den"].detach(),
                "v_weight": 0.0,
                "p_weight": 1.0,
                "loss_terms": {
                    "ce": {
                        "numerator": ce_num,
                        "denominator": batch["ce_den"].detach(),
                        "weight": 0.5,
                    },
                    "l1": {
                        "numerator": l1_num,
                        "denominator": batch["l1_den"].detach(),
                        "weight": 1.5,
                    },
                },
                "diagnostics": {},
            }

        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.3, -0.2]]))
        wrapped = torch.nn.parallel.DistributedDataParallel(model)
        trainer = make_cpu_trainer(wrapped, lr=lr, distributed=True)
        trainer.optimizer = _ManualSGD(wrapped.parameters(), lr=lr)
        trainer.rank = rank
        trainer.backend = SimpleNamespace(
            model_type="dspark",
            compute_loss=compute_loss,
            enable_standalone_training_metrics=False,
        )
        for micro in range(2):
            batch = make_batch(rank, micro)
            batch["_speco_sample_count"] = 1
            ok = asyncio.run(
                trainer._training_step_on_batch(
                    batch,
                    0,
                    accumulation_steps=2,
                    accumulation_index=micro,
                )
            )
            assert ok

        actual = model.weight.detach().clone()

        reference_weight = torch.tensor(
            [[0.3, -0.2]], dtype=torch.float32, requires_grad=True
        )
        reference_loss = torch.zeros(())
        for micro in range(2):
            ce_num = 0.0
            ce_den = 0.0
            l1_num = 0.0
            l1_den = 0.0
            for worker in range(2):
                batch = make_batch(worker, micro)
                prediction = (batch["x"] @ reference_weight.T).squeeze(-1)
                ce_num = (
                    ce_num + ((prediction - batch["y"]).square() * batch["ce_w"]).sum()
                )
                l1_num = (
                    l1_num + ((prediction - batch["z"]).square() * batch["l1_w"]).sum()
                )
                ce_den = ce_den + float(batch["ce_den"])
                l1_den = l1_den + float(batch["l1_den"])
            reference_loss = reference_loss + (
                0.5 * ce_num / ce_den + 1.5 * l1_num / l1_den
            )
        reference_loss = reference_loss / 2.0
        reference_loss.backward()
        expected = reference_weight.detach() - lr * reference_weight.grad
        results.put(
            (
                rank,
                float((actual - expected).abs().max()),
                trainer.optimizer_steps_total,
            )
        )


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
def test_loss_term_contract_accumulation_matches_deepspec_microbatch_mean():
    rows = collect_gloo_workers(
        _gloo_term_accumulation_worker,
        lambda rank, port, results: (rank, port, results),
        timeout=45,
    )
    for _, difference, optimizer_steps in rows:
        assert optimizer_steps == 1
        assert difference < 2e-5


def _gloo_dspark_global_denominators_worker(rank, port, results):
    import verl_speco.trainer.base_trainer as trainer_module

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=60):
        trainer_module.device_name = "cpu"
        predict = DSparkDraftModel.predict_confidence

        def with_invalid_rows(self, draft_hidden, *, prev_token_ids):
            logits = predict(self, draft_hidden, prev_token_ids=prev_token_ids)
            return torch.where(
                prev_token_ids.remainder(3) == 0,
                torch.full_like(logits, float("inf")),
                logits,
            )

        DSparkDraftModel.predict_confidence = with_invalid_rows
        try:
            torch.manual_seed(55)
            model = _tiny_dspark_model(lk_loss_type="adaptive_hybrid")
            torch.manual_seed(56)
            head = torch.randn(32, 8)
            backend = dspark_reference_backend(head)
            observed = {}
            original_compute = backend.compute_loss

            def record_compute(current_model, batch, pad):
                result = original_compute(current_model, batch, pad)
                observed["terms"] = {
                    name: (
                        float(term["numerator"].detach()),
                        float(term["denominator"]),
                    )
                    for name, term in result["loss_terms"].items()
                }
                observed["diagnostics"] = {
                    key: float(result["diagnostics"][key])
                    for key in (
                        "ce_weighted_token_count",
                        "l1_weighted_token_count",
                        "lk_weighted_token_count",
                        "confidence_weighted_token_count",
                    )
                }
                return result

            backend.compute_loss = record_compute

            torch.manual_seed(77)
            hidden_states = torch.randn(2, 6, 16)
            torch.manual_seed(78)
            target_hidden = torch.randn(2, 6, 8)
            target_hidden[0, 1] = float("nan")
            full_batch = {
                "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]),
                "hidden_states": hidden_states,
                "loss_mask": torch.ones(2, 6),
                "target_last_hidden_states": target_hidden,
                "preselected_anchor_positions": torch.tensor([[1, 3], [1, 3]]),
                "preselected_anchor_keep_mask": torch.tensor(
                    [[True, True], [True, False]]
                ),
            }

            reference_model = deepcopy(model)
            reference_result = backend.compute_loss(reference_model, full_batch, 0)
            reference_terms = {
                name: (
                    float(term["numerator"].detach()),
                    float(term["denominator"]),
                )
                for name, term in reference_result["loss_terms"].items()
            }
            reference_loss = reference_result["total_local_ploss"] / (
                reference_result["local_num_tokens"].clamp_min(1.0)
            )
            reference_loss.backward()
            _manual_sgd_update(reference_model.parameters(), lr=0.05)

            local_batch = {
                key: value[rank : rank + 1].clone() for key, value in full_batch.items()
            }
            wrapped = torch.nn.parallel.DistributedDataParallel(
                model, find_unused_parameters=True
            )
            trainer = make_cpu_trainer(wrapped, lr=0.05, distributed=True)
            trainer.optimizer = _ManualSGD(wrapped.parameters(), lr=0.05)
            trainer.rank = rank
            trainer.backend = backend
            local_batch["_speco_sample_count"] = 1
            assert asyncio.run(trainer._training_step_on_batch(local_batch, 0))

            differences = []
            for actual, expected in zip(
                model.parameters(),
                reference_model.parameters(),
                strict=True,
            ):
                differences.append(
                    float((actual.detach() - expected.detach()).abs().max())
                )
            results.put(
                (
                    rank,
                    max(differences),
                    observed["terms"],
                    reference_terms,
                )
            )
        finally:
            DSparkDraftModel.predict_confidence = predict


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
def test_dspark_two_rank_global_denominators_match_single_batch_reference():
    rows = collect_gloo_workers(
        _gloo_dspark_global_denominators_worker,
        lambda rank, port, results: (rank, port, results),
        timeout=60,
    )
    by_rank = {row[0]: row for row in rows}
    for rank in (0, 1):
        assert by_rank[rank][1] < 3e-3

    rank0_terms = by_rank[0][2]
    rank1_terms = by_rank[1][2]
    reference_terms = by_rank[0][3]
    for name in ("ce", "l1", "lk", "confidence"):
        assert rank0_terms[name][1] > 0
        assert rank1_terms[name][1] > 0
        torch.testing.assert_close(
            torch.tensor(reference_terms[name][1]),
            torch.tensor(rank0_terms[name][1] + rank1_terms[name][1]),
            atol=1e-4,
            rtol=1e-4,
        )
    # The ranks have different per-term masses, and the distribution terms do
    # not share the CE token denominator.
    assert abs(rank0_terms["ce"][1] - rank1_terms["ce"][1]) > 1e-3
    assert abs(rank0_terms["ce"][1] - rank0_terms["l1"][1]) > 1e-3
    assert abs(rank1_terms["l1"][1] - rank1_terms["confidence"][1]) > 1e-3
    assert abs(rank0_terms["lk"][1] - rank0_terms["ce"][1]) > 1e-3
