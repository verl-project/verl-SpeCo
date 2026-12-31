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
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _minimal_eagle3_config(**overrides) -> dict:
    config = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "attention_bias": False,
        "hidden_act": "silu",
        "hidden_size": 8,
        "intermediate_size": 16,
        "max_position_embeddings": 128,
        "model_type": "llama",
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "num_key_value_heads": 2,
        "pad_token_id": 0,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "tie_word_embeddings": False,
        "target_hidden_size": 4,
        "vocab_size": 32,
    }
    config.update(overrides)
    return config


def _install_fake_flash_attn(monkeypatch, calls=None) -> None:
    pytest.importorskip("torch")
    import torch.nn.functional as F

    from verl_speco.models.eagle import llama_eagle

    def fake_flash_attn(
        q, k, v, *, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs
    ):
        if calls is not None:
            calls.append(q.shape)
        bsz, _seqlen_q, num_heads, _head_dim = q.shape
        num_kv_heads = k.shape[2]
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        if num_heads != num_kv_heads:
            repeats = num_heads // num_kv_heads
            k_t = k_t.repeat_interleave(repeats, dim=1)
            v_t = v_t.repeat_interleave(repeats, dim=1)
        out = F.scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            is_causal=causal,
            dropout_p=dropout_p,
            scale=softmax_scale,
        )
        return out.transpose(1, 2)

    monkeypatch.setattr(llama_eagle, "flash_attn_func", fake_flash_attn)


def test_eagle3_attention_backend_accepts_eager_fallback() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    model = LlamaForCausalLMEagle3(config, attention_backend="eager")

    assert model.attention_backend == "eager"
    assert model.midlayer.self_attn.eager_attention is True


def test_eagle3_eager_backend_matches_sdpa_forward() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    torch.manual_seed(0)
    sdpa = LlamaForCausalLMEagle3(config, attention_backend="sdpa").eval()
    eager = LlamaForCausalLMEagle3(config, attention_backend="eager").eval()
    eager.load_state_dict(sdpa.state_dict())

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])
    hidden_states = torch.randn(2, 4, 12)
    loss_mask = torch.ones(2, 4)
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    position_ids = torch.arange(4).unsqueeze(0).expand(2, -1)

    with torch.no_grad():
        sdpa_out = sdpa(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        eager_out = eager(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )

    assert len(sdpa_out["logits"]) == len(eager_out["logits"])
    for sdpa_logits, eager_logits in zip(
        sdpa_out["logits"], eager_out["logits"], strict=True
    ):
        torch.testing.assert_close(eager_logits, sdpa_logits, rtol=1e-4, atol=1e-4)


def test_eagle3_rejects_flex_attention_backend() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    with pytest.raises(ValueError, match="flex_attention"):
        LlamaForCausalLMEagle3(config, attention_backend="flex_attention")


def test_eagle3_decoder_layer_rejects_flex_attention_backend() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaDecoderLayer

    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    with pytest.raises(ValueError, match="flex_attention"):
        LlamaDecoderLayer(config, attention_backend="flex_attention")


def test_eagle3_pure_causal_mask_probe() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.eagle.llama_eagle import _is_pure_causal_attention_mask

    q_len = 4
    bool_causal = torch.ones((2, 1, q_len, q_len), dtype=torch.bool).tril()
    assert _is_pure_causal_attention_mask(bool_causal, q_len)

    additive = torch.full((2, 1, q_len, q_len), torch.finfo(torch.float32).min)
    additive = additive.masked_fill(
        torch.ones(q_len, q_len, dtype=torch.bool).tril(), 0.0
    )
    assert _is_pure_causal_attention_mask(additive, q_len)

    padded = additive.clone()
    padded[:, :, :, 2:] = torch.finfo(torch.float32).min
    assert not _is_pure_causal_attention_mask(padded, q_len)

    neg_inf = torch.zeros((q_len, q_len), dtype=torch.float32)
    upper = torch.triu(torch.ones(q_len, q_len, dtype=torch.bool), diagonal=1)
    neg_inf = neg_inf.masked_fill(upper, float("-inf"))
    assert _is_pure_causal_attention_mask(neg_inf, q_len)

    finite_bias = torch.zeros((q_len, q_len), dtype=torch.float32)
    finite_bias = finite_bias.masked_fill(upper, -1.0)
    assert not _is_pure_causal_attention_mask(finite_bias, q_len)

    for non_standard in (
        torch.zeros((2, 1, 1, q_len), dtype=torch.float32),
        torch.zeros((1, q_len), dtype=torch.float32),
        torch.zeros((q_len, q_len), dtype=torch.int64),
    ):
        assert not _is_pure_causal_attention_mask(non_standard, q_len)


@pytest.mark.parametrize("mask_value", [None, "ones"])
def test_eagle3_fa_pure_causal_path_skips_mask_probe(
    monkeypatch, mask_value
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle import llama_eagle
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    _install_fake_flash_attn(monkeypatch)

    def fail_probe(*_args, **_kwargs):
        raise AssertionError("pure causal forward should use the precomputed flag")

    monkeypatch.setattr(llama_eagle, "_is_pure_causal_attention_mask", fail_probe)
    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    model = LlamaForCausalLMEagle3(config, attention_backend="fa").eval()
    attention_mask = (
        None if mask_value is None else torch.ones(1, 4, dtype=torch.long)
    )
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            hidden_states=torch.randn(1, 4, 12),
            loss_mask=torch.ones(1, 4),
            attention_mask=attention_mask,
            position_ids=torch.arange(4).unsqueeze(0),
        )
    assert torch.isfinite(out["logits"][0]).all()


@pytest.mark.parametrize("mask_value", [None, "ones"])
def test_eagle3_fa_pure_causal_skips_dense_mask(
    monkeypatch, mask_value
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle import llama_eagle
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    _install_fake_flash_attn(monkeypatch)

    def fail_prepare(*_args, **_kwargs):
        raise AssertionError("pure causal fa forward must not allocate a dense mask")

    monkeypatch.setattr(
        llama_eagle, "prepare_decoder_attention_mask", fail_prepare
    )
    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    model = LlamaForCausalLMEagle3(config, attention_backend="fa").eval()
    attention_mask = (
        None if mask_value is None else torch.ones(1, 4, dtype=torch.long)
    )
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            hidden_states=torch.randn(1, 4, 12),
            loss_mask=torch.ones(1, 4),
            attention_mask=attention_mask,
            position_ids=torch.arange(4).unsqueeze(0),
        )
    assert torch.isfinite(out["logits"][0]).all()


def test_eagle3_fa_backend_requires_flash_attn(monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle import llama_eagle

    monkeypatch.setattr(llama_eagle, "flash_attn_func", None)
    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    with pytest.raises(ImportError, match="flash_attn"):
        llama_eagle.LlamaForCausalLMEagle3(config, attention_backend="fa")


@pytest.mark.parametrize("backend,steps", [("fa", 1), ("eager", 1), ("eager", 2)])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("per_layer", [False, True])
@pytest.mark.parametrize("post", [False, True])
def test_eagle3_backends_match_sdpa_forward_and_gradients(
    monkeypatch, backend, steps, joint, per_layer, post
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    calls = []
    _install_fake_flash_attn(monkeypatch, calls)
    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config(norm_before_fc=joint, fc_norm=per_layer, norm_output=post))
    torch.manual_seed(0)
    sdpa = LlamaForCausalLMEagle3(config, attention_backend="sdpa").train()
    other = LlamaForCausalLMEagle3(config, attention_backend=backend).train()
    other.load_state_dict(sdpa.state_dict())

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    base_hidden = torch.randn(2, 4, 12)
    loss_mask = torch.ones(2, 4)
    attention_mask = torch.ones(2, 4, dtype=torch.long)
    position_ids = torch.arange(4).unsqueeze(0).expand(2, -1)

    def run(model):
        model.zero_grad(set_to_none=True)
        hidden = base_hidden.clone().requires_grad_(True)
        out = model(
            input_ids=input_ids,
            hidden_states=hidden,
            loss_mask=loss_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
            ttt_length=steps,
        )
        logits = torch.stack(out["logits"])
        logits.float().square().mean().backward()
        grads = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        return logits.detach(), hidden.grad.detach().clone(), grads

    sdpa_logits, sdpa_hidden_grad, sdpa_grads = run(sdpa)
    logits, hidden_grad, grads = run(other)

    assert len(calls) == int(backend == "fa")
    assert logits.shape[0] == steps
    torch.testing.assert_close(logits, sdpa_logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hidden_grad, sdpa_hidden_grad, rtol=1e-4, atol=1e-4)
    assert set(grads) == set(sdpa_grads)
    if joint:
        assert "input_norm.weight" in grads
    if per_layer:
        assert "fc_norm.0.weight" in grads
    for name in sdpa_grads:
        torch.testing.assert_close(grads[name], sdpa_grads[name], rtol=1e-4, atol=1e-4)


@pytest.fixture
def eagle3_ttt_case():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from omegaconf import OmegaConf
    from transformers import LlamaConfig
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = LlamaConfig(**_minimal_eagle3_config())
    backend = Eagle3TrainerBackend(OmegaConf.create({
        "rollout": {"drafter": {"model_path": None, "training": {
            "use_logits": False, "eagle3_loss_normalization": "valid_token_mean",
        }}},
        "model": {"path": "unused"},
    }), config)
    backend.target_model = torch.nn.Linear(4, 32, bias=False)
    draft = LlamaForCausalLMEagle3(config)
    batch = dict(input_ids=torch.arange(1, 6)[None], hidden_states=torch.randn(1, 5, 12),
                 last_hidden_states=torch.randn(1, 5, 4),
                 attention_mask=torch.ones(1, 5, dtype=torch.long), loss_mask=torch.ones(1, 5),
                 position_ids=torch.arange(5)[None])
    return backend, draft, batch


@pytest.mark.parametrize("entry", ["build", "loss", "forward"])
@pytest.mark.parametrize("steps", [0, -1, True, False, 1.7, None, "1.7", "1_0", "+2", " 2 ", "٢"])
def test_eagle3_rejects_invalid_ttt_length(eagle3_ttt_case, monkeypatch, entry, steps):
    backend, draft, batch = eagle3_ttt_case
    backend.config.rollout.drafter.training.ttt_length = steps
    with pytest.raises(ValueError, match="ttt_length"):
        if entry == "build":
            monkeypatch.setattr(backend, "_get_target_hf_config", lambda: pytest.fail("loaded target config"))
            backend.build_model()
        elif entry == "forward":
            draft(batch["input_ids"], batch["hidden_states"], batch["loss_mask"], ttt_length=steps)
        else:
            backend.compute_loss(draft, batch, 0)


def test_eagle3_training_ttt_length_default_and_integer_string(eagle3_ttt_case):
    backend, draft, batch = eagle3_ttt_case
    assert backend.compute_loss(draft, batch, 0)["local_num_tokens"] == 5
    import torch

    def train(value):
        backend.config.rollout.drafter.training.ttt_length = value
        draft.zero_grad(set_to_none=True)
        logits = []
        hook = draft.register_forward_hook(lambda m, args, out: logits.extend(out["logits"]))
        try:
            result = backend.compute_loss(draft, batch, 0)
        finally:
            hook.remove()
        assert result["local_num_tokens"] == 5 + 4
        result["total_local_ploss"].backward()
        return logits, {name: p.grad for name, p in draft.named_parameters()}

    reference = train(2)
    for value in ("2", "02"):
        torch.testing.assert_close(train(value), reference, rtol=0, atol=0)


@pytest.mark.parametrize("name,expected", [(None, "eager"), ("", "eager"), ("auto", "sdpa")])
def test_eagle3_attention_override_inherits_config(eagle3_ttt_case, name, expected):
    _, draft, _ = eagle3_ttt_case
    draft.config.attention_backend = "eager"
    assert type(draft)(draft.config, attention_backend=name).attention_backend == expected


@pytest.mark.parametrize("value", [False, 0, [], {}])
@pytest.mark.parametrize("steps", [1, 2])
def test_eagle3_rejects_non_string_backend(eagle3_ttt_case, monkeypatch, value, steps):
    backend, draft, batch = eagle3_ttt_case
    cfg = backend.config.rollout.drafter.training
    cfg.ttt_length = steps
    cfg.eagle3_attention_backend = value
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: pytest.fail("loaded target config"))
    with pytest.raises(ValueError, match="attention_backend"):
        backend.build_model()
    with pytest.raises(ValueError, match="attention_backend"):
        backend.compute_loss(draft, batch, 0)
    with pytest.raises(ValueError, match="attention_backend"):
        type(draft)(draft.config, attention_backend=value)


@pytest.mark.parametrize("name", [None, "", "auto", "sdpa", "eager", "fa", "FA", "flex_attention", "bogus"])
@pytest.mark.parametrize("steps", [1, 2])
def test_eagle3_early_attention_validation(eagle3_ttt_case, monkeypatch, name, steps):
    from verl_speco.models.eagle import llama_eagle

    backend, draft, batch = eagle3_ttt_case
    cfg = backend.config.rollout.drafter.training
    cfg.eagle3_attention_backend = name
    cfg.ttt_length = steps
    monkeypatch.setattr(llama_eagle, "flash_attn_func", None)
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: pytest.fail("loaded target config"))
    if name in ("flex_attention", "bogus", "fa", "FA"):
        error = ImportError if name in ("fa", "FA") and steps == 1 else ValueError
        with pytest.raises(error, match="attention_backend"):
            backend.build_model()
        with pytest.raises(error, match="attention_backend"):
            backend.compute_loss(draft, batch, 0)
    else:
        class TargetRead(Exception):
            pass

        def load():
            raise TargetRead

        monkeypatch.setattr(backend, "_get_target_hf_config", load)
        with pytest.raises(TargetRead):
            backend.build_model()
        assert backend.compute_loss(draft, batch, 0)["local_num_tokens"] == (5 if steps == 1 else 9)


def test_eagle3_fa_backend_rejects_multi_step_ttt(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    _install_fake_flash_attn(monkeypatch)
    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    model = LlamaForCausalLMEagle3(config, attention_backend="fa")
    with pytest.raises(ValueError, match="ttt_length=1"):
        model(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            hidden_states=torch.randn(1, 4, 12),
            loss_mask=torch.ones(1, 4),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
            position_ids=torch.arange(4).unsqueeze(0),
            ttt_length=2,
        )


@pytest.mark.parametrize("implicit", [False, True])
def test_eagle3_fa_backend_falls_back_to_sdpa_for_padding_mask(
    monkeypatch, implicit
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    calls = []
    _install_fake_flash_attn(monkeypatch, calls)
    from verl_speco.models.eagle import llama_eagle

    prepare_calls = []
    original_prepare = llama_eagle.prepare_decoder_attention_mask

    def spy_prepare(*args, **kwargs):
        prepare_calls.append(1)
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(
        llama_eagle, "prepare_decoder_attention_mask", spy_prepare
    )
    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config())
    torch.manual_seed(1)
    sdpa = LlamaForCausalLMEagle3(config, attention_backend="sdpa").eval()
    fa = LlamaForCausalLMEagle3(config, attention_backend="fa").eval()
    fa.load_state_dict(sdpa.state_dict())

    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    hidden_states = torch.randn(2, 4, 12)
    hidden_states[1, 2:] = 100.0
    loss_mask = torch.ones(2, 4)
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    if implicit:
        input_ids = input_ids.masked_fill(attention_mask == 0, config.pad_token_id)
    position_ids = torch.arange(4).unsqueeze(0).expand(2, -1)

    with torch.no_grad():
        sdpa_out = sdpa(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        prepare_calls.clear()
        fa_out = fa(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            attention_mask=None if implicit else attention_mask,
            position_ids=position_ids,
        )

    assert calls == []
    assert len(prepare_calls) == 1
    for sdpa_logits, fa_logits in zip(
        sdpa_out["logits"], fa_out["logits"], strict=True
    ):
        torch.testing.assert_close(fa_logits, sdpa_logits, rtol=1e-4, atol=1e-4)


def test_eagle3_auto_backend_stays_sdpa(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    # Even when CUDA is the current accelerator, auto must not select the flex
    # path before the training forward supplies its KV cache and dense mask.
    monkeypatch.setattr(
        torch,
        "accelerator",
        SimpleNamespace(current_accelerator=lambda: torch.device("cuda")),
    )
    config = AutoDraftModelConfig._config_mapping[
        "LlamaForCausalLMEagle3"
    ].from_dict(_minimal_eagle3_config(attention_backend="auto"))
    model = LlamaForCausalLMEagle3(config)

    assert model.attention_backend == "sdpa"


def test_qwen3_eagle3_config_alias_preserves_five_target_layers(tmp_path) -> None:
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig

    config_path = tmp_path / "config.json"
    config = _minimal_eagle3_config(
        architectures=["Qwen3Eagle3Model"],
        target_layer_ids=[1, 9, 17, 25, 33],
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")

    loaded = AutoDraftModelConfig.from_file(str(config_path))

    assert loaded.architectures == ["LlamaForCausalLMEagle3"]
    assert loaded.target_layer_ids == [1, 9, 17, 25, 33]
    assert loaded.eagle_aux_hidden_state_layer_ids == [1, 9, 17, 25, 33]
    assert loaded.eagle_config["eagle_aux_hidden_state_layer_ids"] == [1, 9, 17, 25, 33]
    assert loaded.num_aux_hidden_states == 5


def test_eagle3_config_only_validation_matches_model_defaults(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.draft_norm import validate_online_eagle3_norm
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    original, rollout = tmp_path / "original", tmp_path / "rollout"
    original.mkdir()
    rollout.mkdir()
    config = _minimal_eagle3_config(target_layer_ids=[1, 4])
    del config["rms_norm_eps"]
    path = original / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    model = LlamaForCausalLMEagle3(AutoDraftModelConfig.from_file(str(path)))
    exported = dict(config, rms_norm_eps=model.config.rms_norm_eps,
                    num_aux_hidden_states=model.fc.in_features // config["target_hidden_size"],
                    eagle_config={"eagle_aux_hidden_state_layer_ids": [1, 4]})
    (rollout / "config.json").write_text(json.dumps(exported), encoding="utf-8")
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.22.0")
    drafter = dict(model_path=str(original), enable_drafter_training=True)
    validate_online_eagle3_norm(drafter, "vllm", str(rollout))


def test_eagle3_model_uses_dynamic_aux_hidden_count() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = AutoDraftModelConfig._config_mapping["LlamaForCausalLMEagle3"].from_dict(
        _minimal_eagle3_config(
            target_hidden_size=4,
            target_layer_ids=[1, 9, 17, 25, 33],
            num_aux_hidden_states=5,
        )
    )
    model = LlamaForCausalLMEagle3(config)

    assert model.num_aux_hidden_states == 5
    assert model.fc.in_features == 20
    projected = model.project_hidden_states(torch.randn(2, 3, 20))
    assert projected.shape == (2, 3, config.hidden_size)

    with pytest.raises(ValueError, match="num_aux_hidden_states=5"):
        model.project_hidden_states(torch.randn(2, 3, 12))


def test_eagle3_model_defaults_missing_pretraining_tp() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaMLP

    raw_config = _minimal_eagle3_config()
    raw_config.pop("pretraining_tp")
    config = AutoDraftModelConfig._config_mapping["LlamaForCausalLMEagle3"].from_dict(
        raw_config
    )
    mlp = LlamaMLP(config)

    output = mlp(torch.randn(2, 3, config.hidden_size))

    assert output.shape == (2, 3, config.hidden_size)


def _eagle_empty_rank_worker(rank, port, strategy, ttt_length, results):
    import os
    os.environ["SPECO_EAGLE3_DISABLE_TORCH_COMPILE"] = "1"
    from copy import deepcopy
    from datetime import timedelta
    from omegaconf import OmegaConf
    import torch
    import torch.distributed as dist
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(27)
        config = AutoDraftModelConfig._config_mapping["LlamaForCausalLMEagle3"].from_dict(
            _minimal_eagle3_config(target_layer_ids=[0, 1], num_aux_hidden_states=2)
        )
        raw = LlamaForCausalLMEagle3(config)
        reference = deepcopy(raw)
        if strategy == "ddp":
            model = torch.nn.parallel.DistributedDataParallel(raw, broadcast_buffers=False)
            compared = model.module
        else:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard
            mesh = init_device_mesh("cpu", (2,))
            fully_shard(raw.midlayer, mesh=mesh)
            fully_shard(raw, mesh=mesh)
            model = compared = raw
        backend = Eagle3TrainerBackend(OmegaConf.create({
            "rollout": {"drafter": {"training": {"use_logits": False, "ttt_length": ttt_length}}},
            "model": {"path": "/unused"},
        }), OmegaConf.create({}))
        backend.target_model = torch.nn.Linear(4, 32, bias=False)
        base_batch = {"input_ids": torch.tensor([[1, 2, 3, 4]]),
                      "hidden_states": torch.randn(1, 4, 8),
                      "last_hidden_states": torch.randn(1, 4, 4),
                      "attention_mask": torch.ones(1, 4, dtype=torch.long),
                      "position_ids": torch.arange(4).unsqueeze(0)}
        rng = torch.get_rng_state()
        if rank == 0:
            ref = backend.compute_loss(reference, {**base_batch, "loss_mask": torch.ones(1, 4)}, 0)
            (ref["total_local_ploss"] / ref["local_num_tokens"]).backward()
            torch.set_rng_state(rng)
        result = backend.compute_loss(model, {**base_batch, "loss_mask": torch.ones(1, 4) if rank == 0 else torch.zeros(1, 4)}, 0)
        count = result["local_num_tokens"].detach().clone()
        total = count.clone()
        dist.all_reduce(total)
        assert total.item() > 0
        (result["total_local_ploss"] * 2.0 / total).backward()
        diffs = []
        for parameter, ref_parameter in zip(compared.parameters(), reference.parameters(), strict=True):
            if not parameter.requires_grad:
                continue
            assert parameter.grad is not None
            grad = parameter.grad.full_tensor() if strategy == "fsdp2" else parameter.grad
            assert torch.isfinite(grad).all()
            if rank == 0:
                diffs.append((grad - ref_parameter.grad).abs().max().item())
        if rank == 0:
            results.put(max(diffs, default=0.0))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("strategy", ["ddp", "fsdp2"])
@pytest.mark.parametrize("ttt_length", [1, 2])
def test_eagle3_empty_supervision_rank_matches_reference(strategy, ttt_length):
    import multiprocessing
    import socket

    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    processes = [context.Process(target=_eagle_empty_rank_worker,
                                 args=(rank, port, strategy, ttt_length, results)) for rank in range(2)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=60)
        assert all(process.exitcode == 0 for process in processes)
        assert results.get(timeout=5) < 1e-5
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        results.close()


def test_eagle3_joint_norm_precedes_per_layer_norm() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = AutoDraftModelConfig._config_mapping["LlamaForCausalLMEagle3"].from_dict(
        _minimal_eagle3_config(norm_before_fc=True, fc_norm=True)
    )
    model = LlamaForCausalLMEagle3(config)
    x = torch.arange(1, 13, dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad():
        model.input_norm.weight.copy_(torch.linspace(0.2, 1.5, 12))
        model.fc.weight.copy_(torch.eye(8, 12))
        chunks = model.input_norm(x).chunk(3, dim=-1)
        expected = torch.cat([norm(chunk) for norm, chunk in zip(model.fc_norm, chunks)], -1)
        torch.testing.assert_close(model.project_hidden_states(x), model.fc(expected))


@pytest.mark.parametrize("mode,source_flag,override,error", [
    ("online", True, None, None),
    ("online", False, None, None),
    ("online", True, True, None),
    ("online", True, False, "eagle3_norm_before_fc"),
    ("online", False, True, "eagle3_norm_before_fc"),
    (" Offline ", True, False, None),
    ("offline", True, False, None),
    ("offline", False, True, "input_norm.weight"),
    ("offline", False, "false", "eagle3_norm_before_fc"),
])
def test_eagle3_checkpoint_norm_policy(tmp_path, mode, source_flag, override, error) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = AutoDraftModelConfig._config_mapping["LlamaForCausalLMEagle3"].from_dict(
        _minimal_eagle3_config(eagle_config={"norm_before_fc": source_flag}, norm_output=True)
    )
    source = LlamaForCausalLMEagle3(config)
    if source_flag:
        with torch.no_grad():
            source.input_norm.weight.fill_(2)
    source.save_pretrained(tmp_path)

    target = tmp_path / "target"
    target.mkdir()
    save_file({"model.embed_tokens.weight": torch.randn(32, 8)}, str(target / "model.safetensors"))
    training = dict(mode=mode, use_logits=True, eagle3_norm_before_fc=override)
    cfg = OmegaConf.create({
        "rollout": {"drafter": {"model_path": str(tmp_path), "training": training}},
        "model": {"path": str(target)},
    })
    backend = Eagle3TrainerBackend(cfg, config)
    if error:
        with pytest.raises(ValueError, match=error):
            backend.build_model()
        return
    if mode == "online":
        cfg.rollout.drafter.training.eagle3_norm_output = False
        with pytest.raises(ValueError, match="eagle3_norm_output"):
            backend.build_model()
    cfg.rollout.drafter.training.eagle3_norm_output = override
    loaded, exported = backend.build_model()
    assert loaded.norm_output is exported.norm_output is (override is not False)
    assert loaded.norm_before_fc is (source_flag if override is None else override)
    assert exported.eagle_config["norm_before_fc"] is loaded.norm_before_fc
    if loaded.norm_before_fc:
        torch.testing.assert_close(loaded.input_norm.weight, source.input_norm.weight)


@pytest.mark.parametrize("value", ["false", "true", "0", "yes", 0, 1, 2])
def test_draft_norm_flags_reject_non_booleans(value):
    pytest.importorskip("torch")
    from transformers import LlamaConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3
    from verl_speco.models.peagle import PeagleConfig

    with pytest.raises(ValueError, match="norm_output"):
        PeagleConfig(norm_output=value)
    with pytest.raises(ValueError, match="fc_norm"):
        PeagleConfig(fc_norm=value)
    with pytest.raises(ValueError, match="fc_norm"):
        LlamaForCausalLMEagle3(LlamaConfig(**_minimal_eagle3_config(fc_norm=value)))
    with pytest.raises(ValueError, match="norm_output"):
        LlamaForCausalLMEagle3(LlamaConfig(**_minimal_eagle3_config(norm_output=value)))
    with pytest.raises(ValueError, match="norm_before_fc"):
        LlamaForCausalLMEagle3(LlamaConfig(**_minimal_eagle3_config(eagle_config={"norm_before_fc": value})))


def test_eagle3_nested_norm_precedence():
    pytest.importorskip("torch")
    from collections import UserDict
    from types import SimpleNamespace
    from transformers import LlamaConfig
    from verl_speco.backends.eagle3_trainer_backend import _configure_eagle3_norm
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    for nested in (UserDict(norm_before_fc=True), SimpleNamespace(norm_before_fc=True)):
        config = LlamaConfig(**_minimal_eagle3_config(norm_before_fc=False))
        config.eagle_config = nested
        assert LlamaForCausalLMEagle3(config).input_norm is not None
        _configure_eagle3_norm(config, {"mode": "offline", "eagle3_norm_before_fc": False})
        assert LlamaForCausalLMEagle3(config).input_norm is None


def test_new_draft_does_not_inherit_target_normalization():
    pytest.importorskip("torch")
    from transformers import LlamaConfig
    from verl_speco.models.auto import eagle3_draft_config_from_target
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    target = LlamaConfig(**_minimal_eagle3_config(
        norm_before_fc=True, eagle_config={"norm_before_fc": True}, norm_output=True, fc_norm=True, use_aux_norm=True
    ))
    target.dflash_config = {"target_layer_ids": [0, 3, 6]}
    draft = LlamaForCausalLMEagle3(eagle3_draft_config_from_target(target))
    assert not getattr(draft.config, "dflash_config", None)
    assert target.dflash_config == {"target_layer_ids": [0, 3, 6]}
    assert draft.fc_norm is None and not getattr(draft.config, "use_aux_norm", False)
    assert draft.input_norm is None and not draft.norm_output
    assert target.eagle_config["norm_before_fc"] is True


@pytest.mark.parametrize("layers", [[1, 4], [1, 4, 7], [7, 4, 1], [1, 4, 7, 8]])
def test_eagle3_online_scratch_norm_reaches_training(tmp_path, monkeypatch, layers):
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaModel
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.integration import oldlogprob_runtime as runtime
    from verl_speco.integration.oldlogprob_layer_ids import resolve_oldlogprob_aux_layer_ids

    stale = {"use_aux_hidden_state": False, "eagle_aux_hidden_state_layer_ids": [2, 6, 9]}
    target = LlamaConfig(**_minimal_eagle3_config(
        fc_norm=True, eagle_config=stale, num_hidden_layers=12, num_aux_hidden_states=3,
    ))
    teacher = LlamaModel(target).eval()
    save_file({"model.embed_tokens.weight": teacher.embed_tokens.weight.detach(),
               "lm_head.weight": torch.randn(32, 8)}, str(tmp_path / "model.safetensors"))
    training = dict(mode="online", use_logits=False, ttt_length=2, collect_hidden_states_from_old_logprob=True,
                    eagle3_norm_before_fc=True, eagle3_norm_output=True, eagle3_target_layer_ids=layers,
                    eagle3_loss_normalization="valid_token_mean")
    cfg = OmegaConf.create({
        "rollout": {"drafter": {"model_path": str(tmp_path / "new"), "training": training,
                                "speculative_algorithm": "EAGLE3"}},
        "model": {"path": str(tmp_path)},
    })
    monkeypatch.setattr("verl_speco.backends.eagle3_trainer_backend.device_name", "cpu")
    backend = Eagle3TrainerBackend(cfg, target)
    model, exported = backend.build_model()
    model.float()
    backend.target_model.float()
    assert model.norm_output and exported.norm_before_fc
    assert model.fc_norm is None and target.fc_norm
    assert exported.num_aux_hidden_states == len(layers) and target.num_aux_hidden_states == 3
    assert exported.eagle_config["eagle_aux_hidden_state_layer_ids"] == layers
    assert exported.eagle_config.get("use_aux_hidden_state", True)
    assert target.eagle_config == stale
    requested = resolve_oldlogprob_aux_layer_ids(cfg.rollout.drafter, target_num_hidden_layers=12)
    assert requested == layers
    ids = torch.arange(1, 8)
    with torch.no_grad():
        output = teacher(ids[None], output_hidden_states=True, use_cache=False)
    # One sample on one rank. Keep production layer selection and concatenation.
    utils = pytest.importorskip("verl.utils")
    tu = SimpleNamespace(get_non_tensor_data=lambda data, key, default: data.get(key, default),
                         assign_non_tensor_data=lambda data, key, value: data.__setitem__(key, value))
    monkeypatch.setattr(utils, "tensordict_utils", tu, raising=False)
    monkeypatch.setattr(runtime, "_build_selection_context", lambda *a: {"batch_size": 1, "hidden_rows": 7})
    monkeypatch.setattr(runtime, "_select_rows_from_local_hidden", lambda ctx, x: x[None])
    monkeypatch.setattr(runtime, "_merge_sp_selected", lambda ctx, x: (x, None))
    monkeypatch.setattr(runtime, "_select_oldlogprob_target_logz", lambda *a, **kw: None)
    request = {runtime.OLD_LOGPROB_COLLECT_MASK_KEY: torch.tensor([True]),
               runtime.OLD_LOGPROB_HIDDEN_LAYOUT_KEY: "eagle3_aux_plus_last"}
    runtime.assign_oldlogprob_aux_layers(request, [1], SimpleNamespace(speculative_algorithm="EAGLE2"))
    assert request[runtime.OLD_LOGPROB_AUX_LAYER_ID_SPACE_KEY] == "decoder"
    runtime.assign_oldlogprob_aux_layers(request, requested, cfg.rollout.drafter)
    assert runtime._oldlogprob_aux_layer_id_space(request) == "output"
    captured = runtime._select_oldlogprob_hidden_states(None, output, {}, request)
    hidden = captured[runtime.OLD_LOGPROB_HIDDEN_STATES_KEY][0]
    item = dict(input_ids=ids, hidden_states=hidden, hidden_states_layout="eagle3_aux_plus_last")
    data = backend.preprocess_individual_items([item], "cpu", exported)
    with pytest.raises(ValueError, match="eagle3_aux_plus_last"):
        extra = torch.cat([hidden, hidden[:, -8:]], dim=-1)
        backend.preprocess_individual_items([dict(item, hidden_states=extra)], "cpu", exported)

    aux, last = data["h_states"][0], data["last_h_states"][0]
    bank = output.hidden_states
    expected = torch.cat([bank[i][0] for i in layers], -1).bfloat16(), bank[-1][0].bfloat16()
    torch.testing.assert_close((aux, last), expected, rtol=0, atol=0)
    start = model.fc.weight.detach().clone()
    optimizer = torch.optim.SGD([model.fc.weight], lr=0.1)

    def update(features, final):
        with torch.no_grad():
            model.fc.weight.copy_(start)
        model.zero_grad(set_to_none=True)
        x = features[None, :-2].float().requires_grad_()
        batch = dict(input_ids=ids[None, 1:-1], hidden_states=x, last_hidden_states=final[None, 1:-1].float(),
                     position_ids=torch.arange(5)[None], loss_mask=torch.ones(1, 5), attention_mask=torch.ones(1, 5))
        loss = backend.compute_loss(model, batch, 0)["total_local_ploss"]
        loss.backward()
        for grad in (x.grad, model.input_norm.weight.grad, model.norm.weight.grad, model.fc.weight.grad):
            assert grad is not None and grad.isfinite().all() and grad.count_nonzero()
        optimizer.step()
        assert not torch.equal(model.fc.weight, start)
        return loss.detach(), model.fc.weight.grad.clone(), model.fc.weight.detach().clone()

    torch.testing.assert_close(update(aux, last), update(*expected))


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_eagle3_capture_matches_raw_engine_input(tmp_path, engine):
    from verl_speco.models.draft_norm import validate_online_eagle3_norm

    path = str(tmp_path)
    drafter = dict(model_path=path, enable_drafter_training=True, speculative_algorithm="EAGLE3",
                   training={"collect_hidden_states_from_old_logprob": True})

    def check(config):
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        validate_online_eagle3_norm(drafter, engine, path)

    from verl_speco.integration.oldlogprob_layer_ids import resolve_oldlogprob_aux_layer_ids as resolve

    check({})
    other = {"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4, 7]}}
    dflash = {"architectures": ["DFlashDraftModel"], "dflash_config": {"target_layer_ids": [3, 5, 8]}}
    assert resolve(drafter, target_num_hidden_layers=12, model_configs=[{}, dflash]) == [2, 6, 9]
    assert resolve(drafter, target_num_hidden_layers=12, model_configs=[other, dflash]) == [1, 4, 7]
    assert resolve({}, target_num_hidden_layers=12, model_configs=[dflash]) == [3, 5, 8]
    if engine == "vllm":
        with pytest.raises(ValueError, match="dflash_config"):
            check({"dflash_config": dflash["dflash_config"]})
        check({**other, "dflash_config": dflash["dflash_config"]})
        check({})
    assert resolve(drafter, target_num_hidden_layers=12, model_configs=[{}, other]) == [2, 6, 9]
    with pytest.raises(ValueError, match="distinct"):
        resolve(drafter, target_num_hidden_layers=6)
    with pytest.raises(ValueError, match="num_aux_hidden_states"):
        check({"num_aux_hidden_states": 2})
    for invalid in ("1,4,7", ["1", "4", "7"], [1, True, 7], [1, 4.1, 7]):
        with pytest.raises(ValueError, match="layer IDs"):
            check({"eagle_config": {"eagle_aux_hidden_state_layer_ids": invalid}})
    check({})
    for outer in ({"eagle_aux_hidden_state_layer_ids": [1, 4, 7]},
                  {"model": {"eagle_config": {"target_hidden_layer_ids": [1, 4, 7]}}}):
        with pytest.raises(ValueError, match="conflict"):
            validate_online_eagle3_norm({**drafter, **outer}, engine, path)


@pytest.mark.parametrize("path_kind", ["none", "blank", "missing", "empty"])
def test_eagle3_scratch_ignores_secondary_checkpoint(tmp_path, path_kind):
    from verl_speco.integration.oldlogprob_layer_ids import resolve_oldlogprob_aux_layer_ids as resolve

    secondary = tmp_path / "old"
    secondary.mkdir()
    stale = {"eagle_config": {"eagle_aux_hidden_state_layer_ids": [7, 8, 9]}}
    (secondary / "config.json").write_text(json.dumps(stale), encoding="utf-8")
    paths = {"none": None, "blank": "", "missing": str(tmp_path / "new"), "empty": str(tmp_path)}
    drafter = dict(speculative_algorithm="EAGLE3", model_path=paths[path_kind],
                   checkpoint_path=str(secondary), training={})
    for requested, expected in [([1, 4], [1, 4]), (None, [2, 6, 9]), ([1, 4, 7], [1, 4, 7])]:
        drafter["training"]["eagle3_target_layer_ids"] = requested
        assert resolve(drafter, target_num_hidden_layers=12, model_configs=[stale]) == expected


def test_eagle3_secondary_cannot_replace_unreadable_draft(tmp_path):
    from verl_speco.integration.oldlogprob_layer_ids import resolve_oldlogprob_aux_layer_ids as resolve

    drafter = dict(speculative_algorithm="EAGLE3", model_path=str(tmp_path), checkpoint_path="old")
    stale = {"target_hidden_layer_ids": [7, 8, 9]}
    (tmp_path / "config.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="config.json"):
        resolve(drafter, target_num_hidden_layers=12, model_configs=[stale])
    (tmp_path / "config.json").write_text('{"target_hidden_layer_ids": [1, 4]}', encoding="utf-8")
    assert resolve(drafter, target_num_hidden_layers=12, model_configs=[stale]) == [1, 4]


@pytest.mark.parametrize("engine,version", [("vllm", "0.22.0"), ("sglang", "0.5.12")])
@pytest.mark.parametrize("mode", [None, "offline", "collect_only"])
def test_eagle3_rollout_only_output_norm(tmp_path, monkeypatch, engine, version, mode):
    from verl_speco.models.draft_norm import validate_online_eagle3_norm

    monkeypatch.setattr("importlib.metadata.version", lambda name: version)
    drafter = dict(enable_drafter_training=mode is not None, training={"mode": mode})
    with pytest.warns(UserWarning, match="local snapshot"):
        validate_online_eagle3_norm(drafter, engine, "org/remote-eagle3")
    with pytest.warns(UserWarning, match="local snapshot"):
        validate_online_eagle3_norm(drafter, engine, str(tmp_path / "missing"))

    def validate(**layout):
        config = {"norm_output": True, **layout}
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        validate_online_eagle3_norm(drafter, engine, str(tmp_path))

    validate(eagle_config={"use_aux_hidden_state": False})
    with pytest.raises(ValueError, match="num_aux_hidden_states"):
        validate(num_aux_hidden_states=2)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.0.1")
    with pytest.raises(ValueError, match="norm_output"):
        validate(eagle_config={"use_aux_hidden_state": False})
    drafter.update(enable_drafter_training=True, training={"mode": "online"}, model_path=str(tmp_path))
    with pytest.raises(ValueError, match="use_aux_hidden_state"):
        validate(eagle_config={"use_aux_hidden_state": False})


def test_eagle3_capture_respects_saved_layers_and_rejects_scratch_conflicts(tmp_path):
    from verl_speco.integration.oldlogprob_layer_ids import resolve_oldlogprob_aux_layer_ids as resolve

    drafter = dict(speculative_algorithm="EAGLE3", model_path=str(tmp_path),
                   training={"eagle3_target_layer_ids": "4,1"})
    assert resolve(drafter, target_num_hidden_layers=None) == [4, 1]
    paired = dict(drafter, training={**drafter["training"], "collect_hidden_states_from_old_logprob": True})
    for kwargs in ({"rollout_engine": "vllm"}, {"capture_impl": "sglang"}):
        with pytest.raises(ValueError, match="target depth"):
            resolve(paired, target_num_hidden_layers=None, **kwargs)
    full = dict(drafter, training={"eagle3_target_layer_ids": [0, 4],
                                   "old_logprob_hidden_capture_impl": "output_hidden_states"})
    assert resolve(full, target_num_hidden_layers=12) == [0, 4]
    with pytest.raises(ValueError, match="target_layer_ids"):
        resolve(full, target_num_hidden_layers=12, capture_impl="forward_hook")
    negative = dict(drafter, training={"eagle3_target_layer_ids": [-8, -3, -1]})
    assert resolve(negative, target_num_hidden_layers=12) == [5, 10, 12]
    for last in (12, -1, 11):
        online = dict(drafter, training={"eagle3_target_layer_ids": [1, last],
                                         "collect_hidden_states_from_old_logprob": True})
        if last == 11:
            assert resolve(online, target_num_hidden_layers=12, rollout_engine="vllm") == [1, 11]
        else:
            with pytest.raises(ValueError, match="final norm"):
                resolve(online, target_num_hidden_layers=12, rollout_engine="vllm")
    with pytest.raises(ValueError, match="target depth"):
        resolve(negative, target_num_hidden_layers=None)
    conflicting = dict(drafter, eagle_aux_hidden_state_layer_ids=[1, 4])
    with pytest.raises(ValueError, match="conflict"):
        resolve(conflicting, target_num_hidden_layers=12)
    saved = {"eagle_config": {"eagle_aux_hidden_state_layer_ids": [4, 1]}}
    drafter["training"]["eagle3_target_layer_ids"] = [1, 4]
    assert resolve(drafter, target_num_hidden_layers=12, model_configs=[saved]) == [4, 1]
    (tmp_path / "config.json").write_text(json.dumps(saved), encoding="utf-8")
    drafter["training"]["eagle3_target_layer_ids"] = None
    assert resolve(drafter, target_num_hidden_layers=12) == [4, 1]
    with pytest.raises(ValueError, match="conflict"):
        resolve(conflicting, target_num_hidden_layers=12, model_configs=[saved])


@pytest.mark.parametrize("value", [True, [True, 4], [1.7, 4], "[1.7,4]", "1,,4", [], [0, 4], [1, 13], [-13]])
def test_eagle3_capture_rejects_invalid_layer_ids(value):
    from verl_speco.integration.oldlogprob_layer_ids import resolve_oldlogprob_aux_layer_ids

    drafter = {"speculative_algorithm": "EAGLE3", "training": {"eagle3_target_layer_ids": value}}
    with pytest.raises(ValueError, match="target_layer_ids"):
        resolve_oldlogprob_aux_layer_ids(drafter, target_num_hidden_layers=12)


@pytest.mark.parametrize("joint,per,post", [
    (False, False, False), (False, True, False), (True, True, True), (False, False, True),
])
@pytest.mark.parametrize("gap", [0, 2, 4])
def test_eagle3_padding_is_excluded_before_norm(gap, joint, per, post):
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf
    from transformers import LlamaConfig
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = LlamaConfig(**_minimal_eagle3_config(norm_before_fc=joint, fc_norm=per, norm_output=post))
    draft = LlamaForCausalLMEagle3(config)
    backend = Eagle3TrainerBackend(OmegaConf.create({
        "rollout": {"drafter": {"training": {
            "use_logits": False, "ttt_length": 2,
            "eagle3_loss_normalization": "valid_token_mean",
        }}},
        "model": {"path": "unused"},
    }), config)
    backend.target_model = torch.nn.Linear(4, 32, bias=False)
    hidden = torch.randn(1, 6, 12)
    valid = torch.ones(1, 6, dtype=torch.bool)
    valid[:, gap:gap + 2] = False
    ids = torch.arange(1, 7).unsqueeze(0).masked_fill(~valid, 0)
    batch = dict(input_ids=ids, attention_mask=valid.long(), loss_mask=valid.float(),
                 last_hidden_states=torch.randn(1, 6, 4), position_ids=torch.arange(6).unsqueeze(0))

    def run(x, staged):
        draft.zero_grad(set_to_none=True)
        inputs = dict(batch, hidden_states=x)
        if staged:
            from verl_speco.trainer.base_trainer import DrafterBaseTrainer

            trainer = object.__new__(DrafterBaseTrainer)
            trainer.config, trainer.backend, trainer.rank = backend.config, backend, 0
            trainer.runtime_device = torch.device("cpu")
            trainer.config.rollout.drafter.training.mode = " Offline "
            trainer.config.rollout.drafter.training.feature_store = {"type": " TQ "}
            inputs = trainer._stage_standalone_cpu_batch(inputs)
        x = inputs["hidden_states"].requires_grad_()
        observed = []
        handle = (draft.input_norm or draft.fc).register_forward_pre_hook(
            lambda _, args: observed.append(args[0] is x)
        )
        try:
            result = backend.compute_loss(draft, inputs, 0)
            # Count valid starts and adjacent pairs without crossing padding.
            expected = valid.sum() + (valid[:, :-1] & valid[:, 1:]).sum()
            assert result["local_num_tokens"] == expected
            loss = result["total_local_ploss"]
        finally:
            handle.remove()
        # Already sanitized rows need no second full hidden-state allocation.
        if staged and (joint or not per):
            assert observed == [True]
        loss.backward()
        assert torch.isfinite(loss) and loss > 0 and torch.isfinite(x.grad).all()
        assert x.grad[valid].count_nonzero() > 0
        assert x.grad[~valid].count_nonzero() == 0
        grads = {name: p.grad.clone() for name, p in draft.named_parameters() if p.grad is not None}
        assert "fc.weight" in grads
        return loss.detach(), x.grad, grads

    reference = run(hidden.masked_fill(~valid.unsqueeze(-1), 0), False)
    for staged in (False, True):
        torch.testing.assert_close(run(hidden.clone(), staged), reference)
        dirty = hidden.clone()
        dirty[:, gap] = float("nan")
        dirty[:, gap + 1] = float("inf")
        torch.testing.assert_close(run(dirty, staged), reference)


@pytest.mark.parametrize("backend,steps", [("sdpa", 1), ("sdpa", 2), ("eager", 2), ("fa", 1)])
@pytest.mark.parametrize("fill", [5.0, float("nan"), float("inf")])
def test_eagle3_implicit_padding_matches_explicit_mask(monkeypatch, backend, steps, fill) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    torch.manual_seed(42)
    if backend == "fa":
        _install_fake_flash_attn(monkeypatch)
    config = LlamaConfig(**_minimal_eagle3_config(pad_token_id=9))
    draft = LlamaForCausalLMEagle3(config, attention_backend=backend)
    ids = torch.tensor([[9, 1, 2, 3, 4], [1, 2, 9, 3, 4], [1, 2, 3, 4, 9]])
    valid = ids.ne(9)
    # The prompt token is visible even though it has no loss.
    loss_mask = (valid & ids.ne(1)).float()
    hidden = torch.randn(3, 5, 12)

    def run(mask, value, sanitized=False):
        draft.zero_grad(set_to_none=True)
        x = hidden.masked_fill(~valid.unsqueeze(-1), value).requires_grad_()
        out = draft(ids, x, loss_mask, attention_mask=mask, ttt_length=steps,
                    position_ids=torch.arange(5)[None], hidden_states_sanitized=sanitized)
        windows = (valid, valid & torch.nn.functional.pad(valid[:, 1:], (0, 1)))
        selected = []
        for logits, positions, expected in zip(
            out["logits"], out["position_masks"], windows[:steps], strict=True
        ):
            assert torch.equal(positions.squeeze(-1).bool(), expected)
            selected.append(logits[expected])
        scores = torch.cat(selected)
        assert torch.isfinite(scores).all()
        scores.square().sum().backward()
        assert x.grad[~valid].count_nonzero() == 0
        grads = {name: p.grad for name, p in draft.named_parameters() if p.requires_grad}
        assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
        return scores.detach(), x.grad, grads

    reference = run(valid.long(), 0.0)
    torch.testing.assert_close(run(None, fill), reference)
    torch.testing.assert_close(run(None, fill, sanitized=True), reference)


@pytest.mark.parametrize("pad", [-1, 32, True, "9"])
def test_eagle3_invalid_pad_id(pad):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    cfg = LlamaConfig(**_minimal_eagle3_config())
    # Exercise the model guard even when Transformers validates assignment.
    object.__setattr__(cfg, "pad_token_id", pad)
    with pytest.raises(ValueError, match="pad_token_id"):
        LlamaForCausalLMEagle3(cfg)


@pytest.mark.parametrize("field", ["input_ids", "loss_mask", "attention_mask", "position_ids"])
@pytest.mark.parametrize("shape", [(3, 4), (2, 3)])
def test_eagle3_padding_shape_mismatch(field, shape):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    draft = LlamaForCausalLMEagle3(LlamaConfig(**_minimal_eagle3_config(pad_token_id=9)))
    args = dict(input_ids=torch.ones(2, 4, dtype=torch.long), loss_mask=torch.ones(2, 4),
                hidden_states=torch.randn(2, 4, 12))
    args[field] = torch.ones(shape, dtype=torch.long)
    with pytest.raises(ValueError, match=field):
        draft(**args)


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_eagle3_padding_preserves_multimodal_position_ids(backend):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from verl_speco.models.auto import AutoEagle3DraftModel

    cfg = _minimal_eagle3_config(hidden_size=16, pad_token_id=9)
    del cfg["rope_scaling"]
    cfg["rope_parameters"] = dict(type="mrope", rope_type="default",
                                  mrope_section=[1, 1, 2], rope_theta=1000000.0)
    draft = AutoEagle3DraftModel.from_config(LlamaConfig.from_dict(cfg), attention_backend=backend)
    ids = torch.tensor([[1, 9, 3, 4, 5], [2, 4, 5, 6, 7]])
    hidden = torch.randn(2, 5, 12)
    shared = torch.arange(5).reshape(1, 1, 5).expand(3, 1, 5).clone()
    shared[1, 0, 3] = 1

    def run(pos, mask):
        draft.zero_grad(set_to_none=True)
        out = draft(ids, hidden, torch.ones_like(ids), attention_mask=mask,
                    position_ids=pos, ttt_length=2)
        logits = torch.cat([x[m.squeeze(-1).bool()] for x, m in
                            zip(out["logits"], out["position_masks"], strict=True)])
        logits.square().sum().backward()
        return logits.detach(), {name: p.grad for name, p in draft.named_parameters()}

    torch.testing.assert_close(run(shared, None), run(shared.expand(3, 2, 5), ids.ne(9)))
    for bad in (shared[:2], shared[0], shared.expand(3, 3, 5), shared[:, :, :4], None):
        with pytest.raises(ValueError, match="position_ids"):
            run(bad, None)


@pytest.mark.parametrize("shape", [(1, 4, 12), (2, 1, 12)])
def test_eagle3_rejects_broadcast_hidden_rows(shape):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    draft = LlamaForCausalLMEagle3(LlamaConfig(**_minimal_eagle3_config(pad_token_id=9)))
    with pytest.raises(ValueError, match="input_ids"):
        draft(torch.ones(2, 4, dtype=torch.long), torch.randn(shape), torch.ones(2, 4))


@pytest.mark.parametrize("pad", [None, 9])
@pytest.mark.parametrize("steps", [1, 2, 3])
def test_eagle3_valid_zero_or_shared_eos_is_supervised(pad, steps):
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf
    from transformers import LlamaConfig
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    torch.manual_seed(42)
    config = LlamaConfig(**_minimal_eagle3_config(
        pad_token_id=pad, eos_token_id=[2, 9] if steps == 2 else 9, norm_output=True))
    draft = LlamaForCausalLMEagle3(config)
    backend = Eagle3TrainerBackend(OmegaConf.create({
        "rollout": {"drafter": {"training": {
            "use_logits": False, "ttt_length": steps,
            "eagle3_loss_normalization": "valid_token_mean",
        }}},
        "model": {"path": "unused"},
    }), config)
    backend.target_model = torch.nn.Linear(4, 32, bias=False)
    token = 0 if pad is None else pad
    with torch.no_grad():
        draft.embed_tokens.weight[token].copy_(draft.embed_tokens.weight[23])
    ids = torch.tensor([[1, 2, token, 4, 5, 6]])
    batch = dict(attention_mask=torch.ones_like(ids), loss_mask=torch.ones_like(ids).float(),
                 position_ids=torch.arange(6).unsqueeze(0), hidden_states=torch.randn(1, 6, 12),
                 last_hidden_states=torch.randn(1, 6, 4))

    def score(inputs):
        draft.zero_grad(set_to_none=True)
        result = backend.compute_loss(draft, dict(batch, input_ids=inputs), 0)
        assert result["local_num_tokens"] == sum(6 - i for i in range(steps))
        loss = result["total_local_ploss"]
        loss.backward()
        return loss.detach(), draft.fc.weight.grad.clone()

    torch.testing.assert_close(score(ids), score(ids.masked_fill(ids == token, 23)))
    if pad is not None:
        # The explicitly valid EOS contributes to later tokens, not just its own loss.
        def after_eos(mask):
            draft.zero_grad(set_to_none=True)
            out = draft(ids, batch["hidden_states"], batch["loss_mask"], attention_mask=mask)
            later = out["logits"][0][:, 3:]
            later.square().sum().backward()
            return later.detach(), draft.fc.weight.grad.clone()

        keep = after_eos(torch.ones_like(ids))
        drop = after_eos(ids.ne(token))
        assert all(not torch.equal(x, y) for x, y in zip(keep, drop, strict=True))
        with pytest.warns(UserWarning, match="attention_mask"):
            implicit = draft(ids, batch["hidden_states"], batch["loss_mask"], ttt_length=steps)
    else:
        implicit = draft(ids, batch["hidden_states"], batch["loss_mask"], ttt_length=steps)
    assert implicit["position_masks"][0].sum() == (6 if pad is None else 5)


def test_eagle3_staged_reference_uses_launcher_mode(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from transformers import LlamaConfig
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.models.draft_norm import resolve_draft_norm
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer
    from verl_speco.trainer.draft_training_loop import _resolve_standalone_training_mode

    config = LlamaConfig(**_minimal_eagle3_config(norm_output=True))
    model = LlamaForCausalLMEagle3(config)
    cfg = OmegaConf.create({"rollout": {"drafter": {"training": {
        "ttt_length": 3, "use_logits": False, "feature_store": {"type": " TQ "},
        "eagle3_loss_normalization": "valid_token_mean",
        "transfer_queue": {"expected_feature": {"payload_kind": "vllm_reference"}},
    }}}, "model": {"path": "unused"}})
    training = cfg.rollout.drafter.training
    for mode in ("missing", None, "", " Offline "):
        if mode != "missing":
            training.mode = mode
        assert _resolve_standalone_training_mode(training) == "offline"
        for flag in ("eagle3_norm_output", "peagle_norm_output"):
            training[flag] = False
            assert resolve_draft_norm(training, flag, True) is False
    training.mode = " Offline "
    backend = Eagle3TrainerBackend(cfg, config)
    head = SimpleNamespace(fc=torch.nn.Linear(4, 32, bias=False))
    monkeypatch.setattr("verl_speco.trainer.target_feature_replay.load_vllm_final_norm",
                        lambda *a, **kw: torch.nn.RMSNorm(4))
    backend.target_model = backend._maybe_build_vllm_target_head(head, "unused")
    trainer = object.__new__(DrafterBaseTrainer)
    trainer.config, trainer.backend, trainer.rank = cfg, backend, 0
    trainer.runtime_device = torch.device("cpu")
    # Non-pad ID at a masked position, with an unscored prompt before it.
    batch = trainer._stage_standalone_cpu_batch(dict(
        input_ids=torch.arange(1, 7).unsqueeze(0),
        attention_mask=torch.tensor([[1, 1, 0, 1, 1, 1]]),
        loss_mask=torch.tensor([[0., 1., 0., 1., 1., 1.]]),
        position_ids=torch.arange(6).unsqueeze(0), hidden_states=torch.randn(1, 6, 12),
        last_hidden_states=torch.randn(1, 6, 4), last_hidden_state_norm="raw_target_residual",
        hidden_source="standalone_vllm_reference",
    ))
    x = batch["hidden_states"].requires_grad_()
    result = backend.compute_loss(model, batch, 0)
    assert result["local_num_tokens"] == 4 + 3 + 1
    result["total_local_ploss"].backward()
    assert x.grad[:, 0].count_nonzero() > 0 and x.grad[:, 2].count_nonzero() == 0
    with pytest.raises(ValueError, match="restricted"):
        backend.compute_loss(model, dict(batch, hidden_source="other"), 0)


@pytest.mark.parametrize("missing", ["norm.weight", "fc_norm.1.weight"])
def test_eagle3_incomplete_norm_checkpoint(tmp_path, missing):
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf
    from transformers import LlamaConfig
    from safetensors.torch import save_file
    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = LlamaConfig(**_minimal_eagle3_config(norm_output=True, fc_norm=True))
    model = LlamaForCausalLMEagle3(config)
    weights = model.state_dict()
    del weights[missing]
    model.save_pretrained(tmp_path, state_dict=weights)
    target = tmp_path / "target"
    target.mkdir()
    save_file({"model.embed_tokens.weight": torch.randn(32, 8)}, str(target / "model.safetensors"))
    cfg = OmegaConf.create({
        "rollout": {"drafter": {"model_path": str(tmp_path), "training": {"use_logits": True}}},
        "model": {"path": str(target)},
    })
    with pytest.raises(ValueError, match=missing):
        Eagle3TrainerBackend(cfg, config).build_model()


@pytest.mark.parametrize("post_norm", [False, True])
def test_eagle3_prediction_state_matches_head_and_next_input(post_norm):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = AutoDraftModelConfig._config_mapping["LlamaForCausalLMEagle3"].from_dict(
        _minimal_eagle3_config(norm_output=post_norm, attention_backend="sdpa")
    )
    draft = LlamaForCausalLMEagle3(config).eval()
    states, head_inputs, next_inputs = [], [], []
    draft.norm.register_forward_hook(lambda _, args, out: states.append((args[0], out)))
    draft.lm_head.register_forward_pre_hook(lambda _, args: head_inputs.append(args[0]))
    draft.midlayer.hidden_norm.register_forward_pre_hook(
        lambda _, args: next_inputs.append(args[0])
    )
    with torch.no_grad():
        draft.norm.weight.fill_(1.5)
        result = draft(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            hidden_states=torch.randn(1, 4, 12),
            loss_mask=torch.ones(1, 4),
            ttt_length=2,
        )
        assert len(states) == len(next_inputs) == len(head_inputs) == 2
        for i, (raw, normalized) in enumerate(states):
            torch.testing.assert_close(head_inputs[i], normalized)
            carried = normalized if post_norm else raw
            actual = next_inputs[i + 1] if i == 0 else result["last_hidden_states"]
            torch.testing.assert_close(actual, carried)
        torch.testing.assert_close(draft.compute_logits(states[-1][0]), result["logits"][-1])
        torch.testing.assert_close(
            draft.compute_logits(result["last_hidden_states"], hidden_is_post_norm=post_norm),
            result["logits"][-1],
        )


@pytest.mark.parametrize("engine", ["reference", "vllm", "sglang"])
@pytest.mark.parametrize("before_fc", [False, True])
@pytest.mark.parametrize("post_norm", [False, True])
def test_eagle3_two_step_rollout_parity(tmp_path, engine, before_fc, post_norm):
    """Share the attention kernel, but let each engine project and carry its own state."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3, prepare_decoder_attention_mask

    if engine != "reference":
        from importlib import import_module, metadata

        from packaging.version import Version

        try:
            installed = Version(metadata.version(engine))
        except metadata.PackageNotFoundError:
            pytest.skip(f"{engine} is not installed")
        if engine == "vllm":
            module = "vllm.model_executor.models.llama_eagle3"
            minimum = "0.22.0" if before_fc or post_norm else "0.18.0"
        else:
            module = "sglang.srt.models.llama_eagle3"
            minimum = "0.5.17" if before_fc else ("0.5.12" if post_norm else "0.5.10")
        if installed < Version(minimum):
            pytest.skip(f"requires {engine}>={minimum} for this normalization policy")
        runtime = import_module(module)

    config = AutoDraftModelConfig._config_mapping["LlamaForCausalLMEagle3"].from_dict(
        _minimal_eagle3_config(norm_output=post_norm, eagle_config={"norm_before_fc": before_fc})
    )
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        trainer = LlamaForCausalLMEagle3(config).eval()
        trainer.norm.weight.copy_(torch.linspace(0.5, 1.5, config.hidden_size))
        trainer.save_pretrained(tmp_path)
        rollout = LlamaForCausalLMEagle3.from_pretrained(tmp_path).eval()
        rollout.reset_rope_buffers(dtype=torch.float32)
        assert rollout.norm_output == post_norm and rollout.norm_before_fc == before_fc
        ids = torch.tensor([[1, 2, 3, 4]])
        aux = torch.randn(1, 4, 12)
        inputs = []
        trainer.midlayer.hidden_norm.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
        result = trainer(input_ids=ids, hidden_states=aux, loss_mask=torch.ones_like(ids).float(), ttt_length=2)
        expected_states = [inputs[1], result["last_hidden_states"]]

        positions = torch.arange(ids.size(1)).unsqueeze(0)
        mask = prepare_decoder_attention_mask(torch.ones_like(ids, dtype=torch.bool), ids.size(), aux, 0)
        cache = [[], []]

        def layer(positions, embeds, hidden_states, *args, **kwargs):
            raw = rollout.backbone(embeds, hidden_states, cache, mask, positions, use_cache=False)
            return raw, torch.zeros_like(raw)

        def norm(hidden, residual):
            raw = hidden + residual
            return rollout.norm(raw), raw

        model = SimpleNamespace(
            layers=[layer], midlayer=layer, norm=norm, norm_output=post_norm, is_mrope_enabled=False,
            use_aux_hidden_state=True, norm_before_fc=before_fc, input_norm=rollout.input_norm,
            fc_norm=None, fc=rollout.fc,
        )
        state = aux
        if engine == "vllm":
            state = runtime.Eagle3LlamaForCausalLM.combine_hidden_states(SimpleNamespace(model=model), aux)
        elif engine == "reference":
            state = rollout.fc(rollout.input_norm(aux) if before_fc else aux)

        for step in range(2):
            embeds = rollout.embed_input_ids(ids)
            if engine == "sglang":
                batch = SimpleNamespace(spec_info=SimpleNamespace(hidden_states=state))
                features, (state,) = runtime.LlamaModel.forward(model, ids, positions, batch, embeds)
            elif engine == "vllm":
                features, state = runtime.LlamaModel.forward(model, ids, positions, state, embeds)
            else:
                raw, _ = layer(positions, embeds, state)
                features = rollout.norm(raw)
                state = features if post_norm else raw
            valid = ids != 0
            torch.testing.assert_close(rollout.lm_head(features)[valid], result["logits"][step][valid])
            torch.testing.assert_close(state[valid], expected_states[step][valid])
            ids = rollout._shift_right(ids)
