# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import SimpleNamespace
import ast
from pathlib import Path

import pytest
import torch

from mla_test_utils import make_mla_training_model
from verl_speco.draft_attention_runtime import MLA_WEIGHT_NAMES
from verl_speco.models.dspark.mla_reference import DSparkMLAReference
from verl_speco.ops.draft_weight_update import refresh_with_stable_storage


def _payload(model):
    return [
        (
            "module._orig_mod.draft_model." + MLA_WEIGHT_NAMES.get(name, name),
            tensor.clone(),
        )
        for name, tensor in model.state_dict().items()
    ]


@pytest.mark.parametrize("shape", ["tiny", "glm_zero_rope"])
def test_streamed_updates_match_reload_and_preserve_addresses(shape):
    torch.manual_seed(14)
    model = make_mla_training_model(shape).draft_model
    reference = DSparkMLAReference(model)
    parameter_pointers = {
        name: (id(p), p.data_ptr()) for name, p in model.named_parameters()
    }
    derived_pointers = {
        name: (id(t), t.data_ptr()) for name, t in reference.derived.items()
    }
    features, positions = torch.randn(1, 5, 8), torch.arange(5)[None]
    tokens, token_positions = torch.tensor([[1, 15, 15]]), torch.tensor([[5, 6, 7]])
    head = torch.randn(16, 8)
    reference.append_context([features], positions)
    for revision in (1, 2):
        donor = deepcopy(model)
        with torch.no_grad():
            for parameter in donor.parameters():
                if parameter.requires_grad:
                    parameter.add_(torch.randn_like(parameter) * 0.03)
        expected = DSparkMLAReference(donor)
        expected.append_context([features], positions)
        payload = _payload(donor)
        update = reference.begin_weight_update(revision)
        midpoint = len(payload) // 2
        before = reference.logits(tokens, token_positions, head).clone()
        update.add_bucket(payload[:midpoint])
        torch.testing.assert_close(
            reference.logits(tokens, token_positions, head), before, rtol=0, atol=0
        )
        update.add_bucket(payload[midpoint:])
        # Transport buffers may be reused as soon as the staging call returns.
        for _, tensor in payload:
            tensor.zero_()
        assert update.commit() == revision
        assert reference.cache == [] and reference.context_length == 0
        with pytest.raises(RuntimeError, match="Rebuild committed context"):
            reference.forward_block(tokens, token_positions)
        assert parameter_pointers == {
            name: (id(p), p.data_ptr()) for name, p in model.named_parameters()
        }
        assert derived_pointers == {
            name: (id(t), t.data_ptr()) for name, t in reference.derived.items()
        }
        torch.testing.assert_close(
            model.state_dict(), donor.state_dict(), rtol=0, atol=0
        )
        reference.append_context([features], positions)
        torch.testing.assert_close(
            reference.logits(tokens, token_positions, head),
            expected.logits(tokens, token_positions, head),
            rtol=1e-5,
            atol=1e-6,
        )
        for key in reference.derived:
            torch.testing.assert_close(
                reference.derived[key], expected.derived[key], rtol=0, atol=0
            )
        # Compare the refreshed absorbed path to dense training-side attention.
        hidden = model(
            tokens,
            model.extract_context_feature([features]),
            token_positions,
            positions,
        )
        dense_logits = model.apply_markov_logits(
            torch.nn.functional.linear(hidden, head),
            prev_token_ids=tokens,
            draft_hidden=hidden,
        )
        torch.testing.assert_close(
            reference.logits(tokens, token_positions, head),
            dense_logits,
            rtol=1e-4,
            atol=1e-5,
        )
        torch.testing.assert_close(
            model.predict_confidence(
                reference.forward_block(tokens, token_positions), prev_token_ids=tokens
            ),
            donor.predict_confidence(
                expected.forward_block(tokens, token_positions), prev_token_ids=tokens
            ),
            rtol=1e-5,
            atol=1e-6,
        )


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "shape", "dtype", "unknown", "nonfinite"]
)
def test_invalid_update_does_not_mutate_weights_or_cache(fault):
    model = make_mla_training_model().draft_model
    reference = DSparkMLAReference(model)
    reference.append_context([torch.randn(1, 2, 8)], torch.tensor([[0, 1]]))
    before = deepcopy(model.state_dict())
    cached = reference.cache[0][0]
    payload = _payload(model)
    if fault == "missing":
        payload = []
    elif fault == "duplicate":
        payload.append(("context_proj.weight", model.fc.weight.detach().clone()))
    elif fault == "shape":
        payload[0] = (payload[0][0], torch.zeros(1))
    elif fault == "dtype":
        payload[0] = (payload[0][0], payload[0][1].double())
    elif fault == "unknown":
        payload.append(("absent.weight", torch.zeros(1)))
    else:
        payload[0][1].fill_(float("nan"))
    with pytest.raises(ValueError):
        reference.update_weights(payload, revision=1)
    torch.testing.assert_close(before, model.state_dict(), rtol=0, atol=0)
    assert reference.cache[0][0] is cached and reference.context_length == 2
    assert reference.revision == 0 and reference.valid


def test_stale_revision_and_external_mutation_are_rejected():
    reference = DSparkMLAReference(make_mla_training_model().draft_model)
    one, two = reference.begin_weight_update(1), reference.begin_weight_update(2)
    for transaction in (one, two):
        transaction.add_bucket(_payload(reference.model))
    one.commit()
    with pytest.raises(RuntimeError, match="base weight revision"):
        two.commit()
    with pytest.raises(ValueError, match="monotonically"):
        reference.begin_weight_update(1)
    with torch.no_grad():
        reference.model.fc.weight.add_(1)
    with pytest.raises(RuntimeError, match="without a committed"):
        reference.forward_block(torch.tensor([[1]]), torch.tensor([[0]]))


@pytest.mark.parametrize("rebind_data", [False, True])
def test_refresh_restores_parameter_buffer_and_unregistered_tensor_storage(rebind_data):
    model = torch.nn.Module()
    model.W_UV = torch.nn.Parameter(torch.ones(2, 3))
    model.register_buffer("context_norms", torch.ones(2, 3))
    model.prolog_weight = torch.ones(2, 3)
    old = {
        name: (getattr(model, name), getattr(model, name).data_ptr())
        for name in ("W_UV", "context_norms", "prolog_weight")
    }

    def refresh():
        for name in old:
            value = getattr(model, name)
            if rebind_data:
                value.data = torch.full_like(value, 7)
            else:
                setattr(
                    model,
                    name,
                    torch.nn.Parameter(torch.full_like(value, 7))
                    if isinstance(value, torch.nn.Parameter)
                    else torch.full_like(value, 7),
                )

    refresh_with_stable_storage(model, refresh)
    for name, (original, pointer) in old.items():
        assert getattr(model, name) is original and original.data_ptr() == pointer
        torch.testing.assert_close(original, torch.full_like(original, 7))


def test_gpu_refresh_hook_invalidates_cache_and_fails_closed():
    source = (
        Path(__file__).resolve().parents[2] / "tools/vllm_glm5_dspark/glm5_dspark.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Glm5DSparkForCausalLM"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "refresh_after_weight_update"
    )
    namespace = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    calls = []
    attention = SimpleNamespace(
        process_weights_after_loading=lambda: calls.append("attention")
    )
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]),
        process_weights_after_loading=lambda: calls.append("context"),
        _refresh_derived_weights=lambda: calls.extend(["attention", "context"]),
    )
    refresh = namespace[method.name]
    refresh(model, lambda: calls.append("cache"))
    assert calls == ["attention", "context", "cache"] and model._mla_weights_valid

    def fail():
        raise RuntimeError("scheduler invalidation failed")

    with pytest.raises(RuntimeError, match="scheduler invalidation"):
        refresh(model, fail)
    assert not model._mla_weights_valid


def test_derived_refresh_rejects_changed_contract():
    model = torch.nn.Module()
    model.register_buffer("W_UK_T", torch.ones(2, 3))

    def incompatible():
        model.W_UK_T = torch.ones(3, 3)

    with pytest.raises(RuntimeError, match="changed tensor contract"):
        refresh_with_stable_storage(model, incompatible)


def test_bucket_duplicates_abort_and_outdated_transaction():
    reference = DSparkMLAReference(make_mla_training_model().draft_model)
    payload = _payload(reference.model)
    update = reference.begin_weight_update(1)
    update.add_bucket(payload[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        update.add_bucket(payload[:1])
    update.abort()
    with pytest.raises(RuntimeError, match="closed"):
        update.commit()
    assert reference.revision == 0


def test_unexpected_copy_failure_poison_reference(monkeypatch):
    reference = DSparkMLAReference(make_mla_training_model().draft_model)
    reference.append_context([torch.randn(1, 2, 8)], torch.tensor([[0, 1]]))

    def fail(*args, **kwargs):
        raise RuntimeError("injected copy failure")

    monkeypatch.setattr(reference.model, "load_state_dict", fail)
    with pytest.raises(RuntimeError, match="injected copy failure"):
        reference.update_weights(_payload(reference.model), 1)
    assert not reference.valid and reference.cache == []
    with pytest.raises(RuntimeError, match="without a committed"):
        reference.forward_block(torch.tensor([[1]]), torch.tensor([[0]]))
