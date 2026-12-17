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

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig

from verl_speco.models.eagle import llama_eagle


def _model(backend="sdpa"):
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=128,
        pad_token_id=0,
        max_position_embeddings=256,
        target_hidden_size=64,
        num_aux_hidden_states=3,
        pretraining_tp=1,
    )
    return llama_eagle.LlamaForCausalLMEagle3(config, attention_backend=backend)


def _inputs(device="cpu", length=8):
    return {
        "input_ids": torch.randint(1, 128, (2, length), device=device),
        "hidden_states": torch.randn(2, length, 192, device=device),
        "loss_mask": torch.ones(2, length, device=device),
        "position_ids": torch.arange(length, device=device).expand(2, -1),
    }


@pytest.mark.parametrize("backend", ["auto", "sdpa"])
@pytest.mark.parametrize("mask_type", ["none", "bool", "long"])
@pytest.mark.parametrize("length", [1, 8])
def test_single_step_sdpa_uses_implicit_causal_mask(
    monkeypatch, backend, mask_type, length
):
    model = _model(backend)
    batch = _inputs(length=length)
    mask = (
        None
        if mask_type == "none"
        else torch.ones(2, length, dtype=getattr(torch, mask_type))
    )

    def fail_prepare(*args, **kwargs):
        pytest.fail("The pure causal SDPA path must not build a dense mask")

    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def record_sdpa(*args, **kwargs):
        calls.append((kwargs["attn_mask"], kwargs["is_causal"]))
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(llama_eagle, "prepare_decoder_attention_mask", fail_prepare)
    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", record_sdpa
    )
    out = model(**batch, attention_mask=mask)
    assert torch.isfinite(out["logits"][0]).all()
    assert calls == [(None, True)]


@pytest.mark.parametrize(
    "case",
    [
        "padding",
        "interior_mask",
        "fully_masked",
        "inferred_padding",
        "multi_step",
        "past_cache",
        "eager",
        "compiling",
        "tracing",
    ],
)
def test_sdpa_keeps_dense_mask_for_other_attention_patterns(monkeypatch, case):
    model = _model("eager" if case == "eager" else "sdpa")
    batch = _inputs()
    attention_mask = torch.ones(2, 8, dtype=torch.long)
    if case == "padding":
        attention_mask[1, -2:] = 0
    elif case == "interior_mask":
        attention_mask[1, 3] = 0
    elif case == "fully_masked":
        attention_mask[1, :] = 0
    elif case == "inferred_padding":
        attention_mask = None
        batch["input_ids"][1, -2:] = 0
    elif case == "compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif case == "tracing":
        monkeypatch.setattr(torch.jit, "is_tracing", lambda: True)

    prepare = llama_eagle.prepare_decoder_attention_mask
    calls = []

    def record_prepare(*args, **kwargs):
        calls.append(True)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(llama_eagle, "prepare_decoder_attention_mask", record_prepare)
    out = model(
        **batch,
        attention_mask=attention_mask,
        ttt_length=2 if case == "multi_step" else 1,
        past_key_value=SimpleNamespace() if case == "past_cache" else None,
    )
    assert calls == [True]
    assert len(out["logits"]) == (2 if case == "multi_step" else 1)


@pytest.mark.parametrize("device_type", ["cpu", "npu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_single_step_sdpa_matches_explicit_mask(device_type, dtype):
    if device_type == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU is not available")
        torch.npu.set_device(0)
        torch.npu.manual_seed_all(19)
    torch.manual_seed(19)
    device = torch.device(device_type)
    model = _model().to(device)
    batch = _inputs(device, length=128)
    mask = torch.ones_like(batch["input_ids"])

    def run(implicit):
        model.zero_grad(set_to_none=True)
        hidden = batch["hidden_states"].to(dtype).detach().requires_grad_(True)
        with torch.autocast(
            device_type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
        ):
            if implicit:
                logits = model(
                    **{**batch, "hidden_states": hidden}, attention_mask=mask
                )["logits"][0]
            else:
                dense_mask = llama_eagle.prepare_decoder_attention_mask(
                    mask, batch["input_ids"].shape, hidden, 0
                )
                features = model.backbone(
                    input_embeds=model.embed_input_ids(batch["input_ids"]),
                    hidden_states=model.project_hidden_states(hidden),
                    cache_hidden=None,
                    attention_mask=dense_mask,
                    position_ids=batch["position_ids"],
                    use_cache=False,
                )
                logits = model.compute_logits(features)
            loss = logits.float().square().mean()
        loss.backward()
        grads = [
            p.grad.detach().float().flatten().cpu()
            for p in model.parameters()
            if p.requires_grad
        ]
        return (
            logits.detach().float().cpu(),
            hidden.grad.float().cpu(),
            torch.cat(grads),
        )

    actual = run(True)
    expected = run(False)
    for a, b in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all()
        if dtype == torch.float32:
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        else:
            # Fused and math SDPA may use different BF16 rounding.
            relative_error = (a - b).norm() / b.norm().clamp_min(1e-12)
            assert relative_error < 0.01
