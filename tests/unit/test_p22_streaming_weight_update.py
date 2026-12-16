# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""CPU numerical and receiver-contract tests; no device IPC is exercised."""

import ast
from copy import deepcopy
from pathlib import Path
import runpy
import weakref

import pytest
import torch

from mla_test_utils import make_mla_training_model
from verl_speco.models.dspark.mla_reference import DSparkMLAReference
from verl_speco.models.dspark.mla_update import derive_mla_weights, training_weight_name
from verl_speco.ops.draft_weight_update import (
    StreamingWeightUpdate,
    refresh_with_stable_storage,
)


ROOT = Path(__file__).resolve().parents[2] / "tools/vllm_glm5_dspark"
OPS = runpy.run_path(str(ROOT / "glm5_dspark_ops.py"))


@pytest.mark.parametrize("shape", ["tiny", "glm_zero_rope"])
@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize(
    "confidence,with_markov", [(False, True), (True, True), (True, False)]
)
def test_source_contract_covers_all_trainable_weights(
    shape, layers, confidence, with_markov
):
    model = make_mla_training_model(shape, confidence).draft_model
    if (confidence and not with_markov) or layers != 1:
        config = deepcopy(model.config)
        config.num_hidden_layers = layers
        config.confidence_head_with_markov = with_markov
        model = type(model)(config)
        model.freeze_embedding()
    actual = dict(
        OPS["canonical_weights"](
            (name, tuple(p.shape))
            for name, p in model.named_parameters()
            if p.requires_grad
        )
    )
    assert actual == OPS["online_weight_shapes"](model.config)


@pytest.mark.parametrize("shape", ["tiny", "glm_zero_rope"])
def test_real_mla_a_b_a_streaming_and_transport_buffer_reuse(shape):
    torch.manual_seed(61)
    model = make_mla_training_model(shape).draft_model
    reference = DSparkMLAReference(model)
    a, b = deepcopy(model), deepcopy(model)
    with torch.no_grad():
        for p in b.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.02)
    features, positions = torch.randn(1, 4, 8), torch.arange(4)[None]
    tokens, token_positions = torch.tensor([[1, 15]]), torch.tensor([[4, 5]])
    head = torch.randn(16, 8)
    addresses = {n: (id(p), p.data_ptr()) for n, p in model.named_parameters()}
    derived_addresses = {n: (id(t), t.data_ptr()) for n, t in reference.derived.items()}
    reference.append_context([features], positions)

    for revision, donor in enumerate((a, b, a), 1):
        events = []

        def load(weights):
            names = set()
            state = dict(model.named_parameters())
            for name, tensor in weights:
                state[training_weight_name(name)].copy_(tensor)
                names.add(name)
            events.append("load")
            return names

        def refresh():
            assert not model._mla_weights_valid
            for name, value in derive_mla_weights(
                model.config, model.state_dict()
            ).items():
                reference.derived[name].copy_(value)
            reference._record_versions()
            events.append("refresh")

        def invalidate():
            assert not model._mla_weights_valid
            assert getattr(model, "_mla_weight_revision", 0) == revision - 1
            reference.reset()
            events.append("cache")

        update = StreamingWeightUpdate(
            model,
            revision,
            shapes=OPS["online_weight_shapes"](model.config),
            dtype=torch.float32,
            device="cpu",
            canonicalize=OPS["canonical_weights"],
            load_bucket=load,
            refresh=refresh,
            synchronize=lambda: events.append("sync"),
            invalidate_cache=invalidate,
        )
        for name, p in donor.named_parameters():
            if not p.requires_grad:
                continue
            tensor = p.detach().clone()
            ref = weakref.ref(tensor)
            update.add_bucket([("module._orig_mod.model.draft_model." + name, tensor)])
            assert events[-2:] == ["load", "sync"]
            tensor.zero_()
            del tensor
            assert ref() is None  # The coordinator retained no transfer tensors.
        assert update.commit() == revision
        assert events[-4:] == ["refresh", "sync", "cache", "sync"]
        assert model._mla_weights_valid and not model._mla_update_active
        update.abort()  # A completed transaction cannot poison a newer generation.
        assert model._mla_weights_valid
        assert addresses == {
            n: (id(p), p.data_ptr()) for n, p in model.named_parameters()
        }
        assert derived_addresses == {
            n: (id(t), t.data_ptr()) for n, t in reference.derived.items()
        }
        assert reference.cache == []
        expected = DSparkMLAReference(donor)
        for instance in (reference, expected):
            instance.append_context([features], positions)
        torch.testing.assert_close(
            model.state_dict(), donor.state_dict(), rtol=0, atol=0
        )
        torch.testing.assert_close(reference.derived, expected.derived, rtol=0, atol=0)
        torch.testing.assert_close(
            reference.logits(tokens, token_positions, head),
            expected.logits(tokens, token_positions, head),
            rtol=1e-5,
            atol=1e-6,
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


def _small_update(*, fail=None, loader_result="valid", replace=False):
    model = torch.nn.Linear(2, 2, bias=False)
    model._mla_weights_valid = True
    events = []
    sync_count = 0

    def synchronize():
        nonlocal sync_count
        sync_count += 1
        events.append("sync")
        if fail == f"sync{sync_count}":
            raise RuntimeError("injected synchronization failure")

    def load(weights):
        assert not model._mla_weights_valid
        if fail == "load":
            raise RuntimeError("injected loader failure")
        for _, value in weights:
            if replace:
                model.weight = torch.nn.Parameter(value.clone())
            else:
                model.weight.copy_(value)
        events.append("load")
        return {"weight"} if loader_result == "valid" else loader_result

    def refresh():
        events.append("refresh")
        if fail == "refresh":
            raise RuntimeError("injected refresh failure")

    def invalidate():
        events.append("cache")
        if fail == "cache":
            raise RuntimeError("injected invalidation failure")

    kwargs = dict(
        shapes={"weight": (2, 2)},
        dtype=torch.float32,
        device="cpu",
        canonicalize=lambda weights: weights,
        load_bucket=load,
        refresh=refresh,
        synchronize=synchronize,
        invalidate_cache=invalidate,
    )
    return model, kwargs, events


@pytest.mark.parametrize(
    "stage", ["sync1", "load", "sync2", "refresh", "sync3", "cache", "sync4"]
)
def test_failures_never_publish_or_allow_reentry(stage):
    model, kwargs, _ = _small_update(fail=stage)
    with pytest.raises(RuntimeError, match="injected"):
        update = StreamingWeightUpdate(model, 1, **kwargs)
        update.add_bucket([("weight", torch.ones(2, 2))])
        update.commit()
    assert not model._mla_weights_valid and not model._mla_update_active
    assert getattr(model, "_mla_weight_revision", 0) == 0
    with pytest.raises(RuntimeError, match="reload"):
        StreamingWeightUpdate(model, 2, **kwargs)


@pytest.mark.parametrize(
    "fault",
    ["missing", "unknown", "duplicate", "shape", "dtype", "nonfinite", "frozen"],
)
def test_invalid_stream_poisoned_without_commit(fault):
    model, kwargs, _ = _small_update()
    update = StreamingWeightUpdate(model, 1, **kwargs)
    bucket = [("weight", torch.ones(2, 2))]
    if fault == "unknown":
        bucket = [("absent", torch.ones(2, 2))]
    elif fault == "frozen":
        bucket = [("embed_tokens.weight", torch.ones(2, 2))]
    elif fault == "shape":
        bucket = [("weight", torch.ones(1))]
    elif fault == "dtype":
        bucket = [("weight", torch.ones(2, 2, dtype=torch.float64))]
    elif fault == "nonfinite":
        bucket[0][1].fill_(float("nan"))
    with pytest.raises(ValueError):
        if fault == "missing":
            update.commit()
        else:
            update.add_bucket(bucket)
            if fault == "duplicate":
                update.add_bucket(bucket)
    assert update.closed and not model._mla_weights_valid
    assert getattr(model, "_mla_weight_revision", 0) == 0


@pytest.mark.parametrize("result", [None, "weight", set()])
def test_partial_loader_confirmation_fails_closed(result):
    model, kwargs, events = _small_update(loader_result=result)
    update = StreamingWeightUpdate(model, 1, **kwargs)
    with pytest.raises(RuntimeError, match="Loader"):
        update.add_bucket([("weight", torch.ones(2, 2))])
    assert update.closed and not model._mla_weights_valid
    assert events == ["sync", "load", "sync"]


def test_replaced_storage_abort_and_overlapping_or_stale_revisions():
    model, kwargs, _ = _small_update(replace=True)
    update = StreamingWeightUpdate(model, 1, **kwargs)
    with pytest.raises(RuntimeError, match="already active"):
        StreamingWeightUpdate(model, 2, **kwargs)
    update.add_bucket([("weight", torch.ones(2, 2))])
    with pytest.raises(RuntimeError, match="storage"):
        update.commit()
    with pytest.raises(RuntimeError, match="closed"):
        update.add_bucket([])
    model, kwargs, _ = _small_update()
    model._mla_weight_revision = 3
    for stale in (True, 0, 3, 2):
        with pytest.raises(ValueError, match="monotonically"):
            StreamingWeightUpdate(model, stale, **kwargs)
    assert model._mla_weights_valid
    update = StreamingWeightUpdate(model, 4, **kwargs)
    update.abort()
    assert not model._mla_weights_valid


def test_gpu_fused_and_context_loader_confirmation():
    names = [
        "layers.0.self_attn.q_a_proj.weight",
        "layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "layers.0.mlp.up_proj.weight",
        "layers.0.mlp.gate_proj.weight",
    ]
    loaded = {
        "model.layers.0.self_attn.fused_qkv_a_proj.weight",
        "model.context_kv_proj.weight",
        "model.layers.0.mlp.gate_up_proj.weight",
    }
    assert OPS["confirm_loaded_weights"](names, loaded) == set(names)
    for omitted in loaded:
        with pytest.raises(RuntimeError, match="did not apply"):
            OPS["confirm_loaded_weights"](names, loaded - {omitted})


@pytest.mark.parametrize("replace", [False, True])
def test_refresh_preserves_layout_when_rebound_view_aliases_original_storage(replace):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.arange(9.0).view(3, 3))
    original = module.weight
    pointer, stride = original.data_ptr(), original.stride()
    expected = original.detach().T.clone()

    def refresh():
        if replace:
            module.weight = torch.nn.Parameter(module.weight.T)
        else:
            module.weight.data = module.weight.data.T

    refresh_with_stable_storage(module, refresh)
    assert module.weight is original
    assert original.data_ptr() == pointer and original.stride() == stride
    torch.testing.assert_close(original, expected, rtol=0, atol=0)


def test_actual_gpu_receiver_entry_and_inference_guards():
    class Engine(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.context_proj = torch.nn.Linear(8, 8, bias=False)
            self.config = make_mla_training_model().draft_model.config
            self._mla_weights_valid = True
            self.received = []

        def load_weights(self, weights):
            self.received.extend(weights)
            return {"model.context_proj.weight"}

    tree = ast.parse((ROOT / "glm5_dspark.py").read_text(encoding="utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Glm5DSparkForCausalLM"
    )
    # Use the real adapter methods with a minimal engine base, skipping only its
    # vLLM constructor. Tensor-parallel loading is not simulated by this double.
    node.body = [
        n
        for n in node.body
        if not (
            isinstance(n, ast.FunctionDef) and n.name in ("__init__", "load_weights")
        )
    ]
    namespace = dict(
        OPS,
        K3DSparkForCausalLM=Engine,
        Glm5DSparkModel=torch.nn.Module,
        is_weights_pre_processed=lambda: False,
        StreamingWeightUpdate=StreamingWeightUpdate,
        refresh_with_stable_storage=refresh_with_stable_storage,
    )
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), "glm5_dspark.py", "exec"),
        namespace,
    )
    model = namespace[node.name]()
    namespace["is_weights_pre_processed"] = lambda: True
    with pytest.raises(RuntimeError, match="preprocessed shared weights"):
        model.begin_weight_update(
            1, synchronize=lambda: None, invalidate_cache=lambda: None
        )
    assert model._mla_weights_valid
    namespace["is_weights_pre_processed"] = lambda: False
    update = model.begin_weight_update(
        1, synchronize=lambda: None, invalidate_cache=lambda: None
    )
    update.add_bucket([("module.draft_model.fc.weight", torch.ones(8, 8))])
    assert model.received[0][0] == "context_proj.weight"
    for method in (
        "forward",
        "precompute_and_store_context_kv",
        "combine_hidden_states",
        "embed_input_ids",
        "compute_logits",
        "compute_confidence",
        "markov_embed",
        "markov_bias",
    ):
        with pytest.raises(RuntimeError, match="valid cache generation"):
            getattr(model, method)()
    update.abort()
    with pytest.raises(RuntimeError, match="reload"):
        model.refresh_after_weight_update(lambda: None)
