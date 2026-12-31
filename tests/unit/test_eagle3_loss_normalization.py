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

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("omegaconf")


def _minimal_config(**overrides):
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


def _make_backend(**training_overrides):
    from omegaconf import OmegaConf
    from transformers import LlamaConfig

    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config = LlamaConfig(**_minimal_config())
    training = {
        "use_logits": False,
        "ttt_length": 2,
        **training_overrides,
    }
    backend = Eagle3TrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "model_path": "unused",
                        "training": training,
                    }
                },
                "model": {"path": "unused"},
            }
        ),
        config,
    )
    torch.manual_seed(7)
    backend.target_model = torch.nn.Linear(4, 32, bias=False)
    draft = LlamaForCausalLMEagle3(config)
    return backend, draft, config


def _make_batch(
    *,
    lengths=(5,),
    loss_mask=None,
    padding=0,
    **extra,
):
    batch_size = len(lengths)
    width = max(lengths)
    ids = torch.zeros((batch_size, width), dtype=torch.long)
    attention = torch.zeros((batch_size, width), dtype=torch.long)
    mask = torch.zeros((batch_size, width), dtype=torch.float32)
    positions = torch.zeros((batch_size, width), dtype=torch.long)
    for row, length in enumerate(lengths):
        ids[row, :length] = torch.arange(1, length + 1)
        positions[row, :length] = torch.arange(length)
        attention[row, :length] = 1
        if padding:
            attention[row, length:] = 0
        mask[row, :length] = 1.0
    if loss_mask is not None:
        mask = loss_mask.float()
    batch = {
        "input_ids": ids,
        "hidden_states": torch.randn(batch_size, width, 12),
        "last_hidden_states": torch.randn(batch_size, width, 4),
        "attention_mask": attention,
        "loss_mask": mask,
        "position_ids": positions,
    }
    batch.update(extra)
    return batch


def _manual_step_losses(backend, draft, batch, *, steps):
    from verl_speco.backends.eagle3_trainer_backend import _masked_soft_cross_entropy

    captured = {}

    def hook(_module, _args, output):
        captured["outputs"] = output

    handle = draft.register_forward_hook(hook)
    try:
        backend.compute_loss(draft, batch, 0)
    finally:
        handle.remove()
    outputs = captured["outputs"]
    with torch.no_grad():
        target_scores = backend.target_model(batch["last_hidden_states"])
        target_p_padded, target_position_mask_padded = backend._compute_target_p_padded(
            target_scores=target_scores,
            t2d=draft.t2d,
            loss_mask=batch["loss_mask"],
            length=steps,
        )
    seq_length = outputs["logits"][0].shape[1]
    step_losses = []
    valid_counts = []
    for idx in range(steps):
        position_mask = outputs["position_masks"][idx]
        if position_mask.dim() == 3:
            position_mask = position_mask.squeeze(-1)
        target_mask = target_position_mask_padded[:, idx : idx + seq_length]
        if target_mask.dim() == 3:
            target_mask = target_mask.squeeze(-1)
        target_p = target_p_padded[:, idx : idx + seq_length, :].contiguous()
        per_token_loss, valid = _masked_soft_cross_entropy(
            logits=outputs["logits"][idx],
            target_p=target_p,
            position_mask=position_mask * target_mask,
        )
        step_losses.append(per_token_loss.sum().detach())
        valid_counts.append(valid.float().sum().detach())
    return step_losses, valid_counts


def test_eagle3_loss_normalization_config_defaults():
    from omegaconf import OmegaConf

    root = Path(__file__).resolve().parents[2]
    for name in ("speco_base.yaml", "draft_trainer.yaml"):
        training = OmegaConf.load(root / "verl_speco/config" / name)
        training = training.actor_rollout_ref.rollout.drafter.training
        assert training.eagle3_step_loss_decay == pytest.approx(0.8)
        assert training.eagle3_loss_normalization == "local_mean"


@pytest.mark.parametrize(
    "normalization", ["local_mean", "LOCAL_MEAN", " valid_token_mean "]
)
def test_eagle3_loss_normalization_accepts_known_modes(normalization):
    backend, draft, _ = _make_backend(eagle3_loss_normalization=normalization)
    batch = _make_batch(lengths=(4,))
    result = backend.compute_loss(draft, batch, 0)
    assert torch.isfinite(result["total_local_ploss"])
    assert result["local_num_tokens"] > 0


@pytest.mark.parametrize(
    "value",
    [None, "", "mean", "token_mean", 1, False],
)
def test_eagle3_loss_normalization_rejects_invalid_values(value):
    backend, draft, _ = _make_backend()
    backend.config.rollout.drafter.training.eagle3_loss_normalization = value
    batch = _make_batch(lengths=(4,))
    with pytest.raises(ValueError, match="eagle3_loss_normalization"):
        backend.compute_loss(draft, batch, 0)


@pytest.mark.parametrize(
    "value",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, None, "not-a-number"],
)
def test_eagle3_step_loss_decay_rejects_invalid_values(value):
    backend, draft, _ = _make_backend()
    backend.config.rollout.drafter.training.eagle3_step_loss_decay = value
    batch = _make_batch(lengths=(4,))
    with pytest.raises(ValueError, match="eagle3_step_loss_decay"):
        backend.compute_loss(draft, batch, 0)


def test_eagle3_local_mean_matches_unpacked_reference_and_decay():
    backend, draft, _ = _make_backend(ttt_length=3)
    batch = _make_batch(
        lengths=(6, 4),
        loss_mask=torch.tensor(
            [
                [1, 1, 0, 1, 1, 0],
                [1, 0, 1, 1, 0, 0],
            ],
            dtype=torch.float32,
        ),
    )
    result = backend.compute_loss(draft, batch, 0)
    step_losses, valid_counts = _manual_step_losses(backend, draft, batch, steps=3)
    assert sum(valid_counts) > 0

    batch_size, seq_len = batch["input_ids"].shape
    expected_local_mean = sum(
        (0.8**idx) * step_losses[idx].item() for idx in range(3)
    ) / float(batch_size * seq_len)
    actual_local_mean = (
        result["total_local_ploss"] / result["local_num_tokens"]
    ).detach()
    assert actual_local_mean.item() == pytest.approx(
        expected_local_mean, rel=1e-5, abs=1e-6
    )

    # Only the decay weights change between the two runs.
    backend.config.rollout.drafter.training.eagle3_step_loss_decay = 0.9
    decayed = backend.compute_loss(draft, batch, 0)
    expected_decayed = sum(
        (0.9**idx) * step_losses[idx].item() for idx in range(3)
    ) / float(batch_size * seq_len)
    actual_decayed = (
        decayed["total_local_ploss"] / decayed["local_num_tokens"]
    ).detach()
    assert actual_decayed.item() == pytest.approx(expected_decayed, rel=1e-5, abs=1e-6)
    assert actual_decayed.item() != pytest.approx(actual_local_mean.item())


def test_eagle3_valid_token_mean_keeps_legacy_normalization():
    backend, draft, _ = _make_backend(
        ttt_length=3,
        eagle3_loss_normalization="valid_token_mean",
        eagle3_step_loss_decay=0.9,
    )
    batch = _make_batch(
        lengths=(6, 4),
        loss_mask=torch.tensor(
            [
                [1, 1, 0, 1, 1, 0],
                [1, 0, 1, 1, 0, 0],
            ],
            dtype=torch.float32,
        ),
    )
    result = backend.compute_loss(draft, batch, 0)
    step_losses, valid_counts = _manual_step_losses(backend, draft, batch, steps=3)
    denominator = sum(valid_counts)
    expected = (
        sum((0.9**idx) * step_losses[idx].item() for idx in range(3))
        / denominator.item()
    )
    assert result["local_num_tokens"].item() == pytest.approx(denominator.item())
    actual = (result["total_local_ploss"] / result["local_num_tokens"]).detach()
    assert actual.item() == pytest.approx(expected, rel=1e-5, abs=1e-6)


def test_eagle3_local_mean_weights_ranks_equal_but_valid_token_mean_does_not():
    backend, draft, _ = _make_backend(ttt_length=2)
    short_batch = _make_batch(
        lengths=(4,),
        loss_mask=torch.tensor([[1, 1, 0, 0]], dtype=torch.float32),
    )
    long_batch = _make_batch(
        lengths=(8,),
        loss_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.float32),
    )
    local_short = backend.compute_loss(draft, short_batch, 0)
    local_long = backend.compute_loss(draft, long_batch, 0)
    short_ratio = (
        local_short["total_local_ploss"] / local_short["local_num_tokens"]
    ).detach()
    long_ratio = (
        local_long["total_local_ploss"] / local_long["local_num_tokens"]
    ).detach()
    local_reduced = (
        (local_short["total_local_ploss"] + local_long["total_local_ploss"])
        / (local_short["local_num_tokens"] + local_long["local_num_tokens"])
    ).detach()
    assert local_reduced.item() == pytest.approx(
        0.5 * (short_ratio.item() + long_ratio.item()), rel=1e-5, abs=1e-6
    )
    assert local_short["local_num_tokens"].item() == pytest.approx(1.0)
    assert local_long["local_num_tokens"].item() == pytest.approx(1.0)

    backend.config.rollout.drafter.training.eagle3_loss_normalization = (
        "valid_token_mean"
    )
    valid_short = backend.compute_loss(draft, short_batch, 0)
    valid_long = backend.compute_loss(draft, long_batch, 0)
    valid_short_ratio = (
        valid_short["total_local_ploss"] / valid_short["local_num_tokens"]
    ).detach()
    valid_long_ratio = (
        valid_long["total_local_ploss"] / valid_long["local_num_tokens"]
    ).detach()
    valid_reduced = (
        (valid_short["total_local_ploss"] + valid_long["total_local_ploss"])
        / (valid_short["local_num_tokens"] + valid_long["local_num_tokens"])
    ).detach()
    expected_valid_reduced = (
        valid_short["local_num_tokens"] * valid_short_ratio
        + valid_long["local_num_tokens"] * valid_long_ratio
    ) / (valid_short["local_num_tokens"] + valid_long["local_num_tokens"])
    assert valid_reduced.item() == pytest.approx(
        expected_valid_reduced.item(), rel=1e-5, abs=1e-6
    )
    assert local_reduced.item() != pytest.approx(valid_reduced.item(), abs=1e-5)


@pytest.mark.parametrize("packed_field", ["sample_lengths", "document_ids"])
def test_eagle3_local_mean_packed_normalizes_each_sample(packed_field):
    backend, draft, _ = _make_backend(ttt_length=2)
    lengths = (3, 5)
    total = sum(lengths)
    batch = _make_batch(
        lengths=(total,),
        loss_mask=torch.ones((1, total), dtype=torch.float32),
    )
    if packed_field == "sample_lengths":
        batch["sample_lengths"] = torch.tensor(lengths, dtype=torch.long)
    else:
        batch["document_ids"] = torch.cat(
            [
                torch.full((1, length), index, dtype=torch.long)
                for index, length in enumerate(lengths)
            ],
            dim=1,
        )
    result = backend.compute_loss(draft, batch, 0)
    step_losses, _ = _manual_step_losses(backend, draft, batch, steps=2)
    # Recompute per-sample means from the captured token losses.
    from verl_speco.backends.eagle3_trainer_backend import _masked_soft_cross_entropy

    captured = {}

    def hook(_module, _args, output):
        captured["outputs"] = output

    handle = draft.register_forward_hook(hook)
    try:
        backend.compute_loss(draft, batch, 0)
    finally:
        handle.remove()
    outputs = captured["outputs"]
    with torch.no_grad():
        target_scores = backend.target_model(batch["last_hidden_states"])
        target_p_padded, target_position_mask_padded = backend._compute_target_p_padded(
            target_scores=target_scores,
            t2d=draft.t2d,
            loss_mask=batch["loss_mask"],
            length=2,
        )
    seq_length = outputs["logits"][0].shape[1]
    expected = 0.0
    offset = 0
    sample_bounds = []
    for length in lengths:
        sample_bounds.append((offset, offset + length))
        offset += length
    for idx in range(2):
        position_mask = outputs["position_masks"][idx]
        if position_mask.dim() == 3:
            position_mask = position_mask.squeeze(-1)
        target_mask = target_position_mask_padded[:, idx : idx + seq_length]
        if target_mask.dim() == 3:
            target_mask = target_mask.squeeze(-1)
        per_token_loss, _valid = _masked_soft_cross_entropy(
            logits=outputs["logits"][idx],
            target_p=target_p_padded[:, idx : idx + seq_length, :].contiguous(),
            position_mask=position_mask * target_mask,
        )
        per_token_loss = per_token_loss.reshape(-1)
        for start, end in sample_bounds:
            expected += (0.8**idx) * (
                per_token_loss[start:end].sum() / float(end - start)
            ).item()
    expected /= float(len(lengths))
    actual = (result["total_local_ploss"] / result["local_num_tokens"]).detach()
    assert result["local_num_tokens"].item() == pytest.approx(float(len(lengths)))
    assert actual.item() == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert step_losses  # manual helper also ran cleanly


def test_eagle3_resume_recipe_tracks_loss_normalization_and_decay():
    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _validate_resume_training_plan,
    )

    config = {
        "eagle3_loss_normalization": "local_mean",
        "eagle3_step_loss_decay": 0.8,
    }
    recipe = _standalone_recipe(config, None, algorithm="EAGLE3")
    assert recipe["settings"]["eagle3_loss_normalization"] == "local_mean"
    assert recipe["settings"]["eagle3_step_loss_decay"] == pytest.approx(0.8)
    for algorithm in ("", "DSPARK"):
        other = _standalone_recipe(config, None, algorithm=algorithm)
        assert "eagle3_loss_normalization" not in other["settings"]
        assert "eagle3_step_loss_decay" not in other["settings"]
    saved = {
        "optimizer_step": 3,
        "training_plan": {"recipe": recipe},
    }
    for key, value in (
        ("eagle3_loss_normalization", "valid_token_mean"),
        ("eagle3_step_loss_decay", 0.9),
    ):
        changed = dict(config)
        changed[key] = value
        with pytest.raises(ValueError, match="training plan changed"):
            _validate_resume_training_plan(
                saved,
                {"recipe": _standalone_recipe(changed, None, algorithm="EAGLE3")},
            )


def test_eagle3_local_mean_empty_supervision_keeps_zero_denominator():
    backend, draft, _ = _make_backend(ttt_length=2)
    batch = _make_batch(
        lengths=(4,),
        loss_mask=torch.zeros((1, 4), dtype=torch.float32),
    )
    result = backend.compute_loss(draft, batch, 0)
    assert result["local_num_tokens"].item() == pytest.approx(0.0)
    assert result["total_local_ploss"].detach().item() == pytest.approx(0.0)
    result["total_local_ploss"].backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in draft.parameters()
    )


def test_eagle3_loss_normalization_validation_does_not_require_finite_output():
    backend, draft, _ = _make_backend()
    batch = _make_batch(lengths=(4,))
    backend.config.rollout.drafter.training.eagle3_step_loss_decay = math.nan
    with pytest.raises(ValueError, match="finite positive"):
        backend.compute_loss(draft, batch, 0)


def _manual_token_losses(backend, draft, batch, *, steps):
    from verl_speco.backends.eagle3_trainer_backend import _masked_soft_cross_entropy

    captured = {}

    def hook(_module, _args, output):
        captured["outputs"] = output

    handle = draft.register_forward_hook(hook)
    try:
        backend.compute_loss(draft, batch, 0)
    finally:
        handle.remove()
    outputs = captured["outputs"]
    with torch.no_grad():
        target_scores = backend.target_model(batch["last_hidden_states"])
        target_p_padded, target_position_mask_padded = backend._compute_target_p_padded(
            target_scores=target_scores,
            t2d=draft.t2d,
            loss_mask=batch["loss_mask"],
            length=steps,
        )
    seq_length = outputs["logits"][0].shape[1]
    losses = []
    for idx in range(steps):
        position_mask = outputs["position_masks"][idx]
        if position_mask.dim() == 3:
            position_mask = position_mask.squeeze(-1)
        target_mask = target_position_mask_padded[:, idx : idx + seq_length]
        if target_mask.dim() == 3:
            target_mask = target_mask.squeeze(-1)
        per_token, _valid = _masked_soft_cross_entropy(
            logits=outputs["logits"][idx],
            target_p=target_p_padded[:, idx : idx + seq_length, :].contiguous(),
            position_mask=position_mask * target_mask,
        )
        losses.append(per_token.detach())
    return losses


def test_eagle3_local_mean_row_sample_lengths_normalize_padded_rows():
    backend, draft, _ = _make_backend(ttt_length=2)
    lengths = (4, 6)
    batch = _make_batch(
        lengths=lengths,
        loss_mask=torch.tensor(
            [
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.float32,
        ),
        sample_lengths=torch.tensor(lengths, dtype=torch.long),
    )
    result = backend.compute_loss(draft, batch, 0)
    step_losses = _manual_token_losses(backend, draft, batch, steps=2)
    expected = 0.0
    for idx, per_token in enumerate(step_losses):
        row_numerator = sum(
            per_token[row, :length].sum() / float(length)
            for row, length in enumerate(lengths)
        )
        expected += (0.8**idx) * row_numerator.item()
    expected /= float(len(lengths))
    actual = (result["total_local_ploss"] / result["local_num_tokens"]).detach()
    assert result["local_num_tokens"].item() == pytest.approx(float(len(lengths)))
    assert actual.item() == pytest.approx(expected, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("steps", [1, 2])
def test_eagle3_local_mean_backward_matches_reference(steps):
    from copy import deepcopy

    from verl_speco.backends.eagle3_trainer_backend import _masked_soft_cross_entropy

    backend, draft, _ = _make_backend(ttt_length=steps)
    reference = deepcopy(draft)
    batch = _make_batch(
        lengths=(5,),
        loss_mask=torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.float32),
    )
    result = backend.compute_loss(draft, batch, 0)
    actual_loss = result["total_local_ploss"] / result["local_num_tokens"]
    actual_loss.backward()

    outputs = reference(
        input_ids=batch["input_ids"],
        hidden_states=batch["hidden_states"],
        attention_mask=batch["attention_mask"],
        loss_mask=batch["loss_mask"],
        position_ids=batch["position_ids"],
        ttt_length=steps,
    )
    with torch.no_grad():
        target_scores = backend.target_model(batch["last_hidden_states"])
        target_p_padded, target_position_mask_padded = backend._compute_target_p_padded(
            target_scores=target_scores,
            t2d=reference.t2d,
            loss_mask=batch["loss_mask"],
            length=steps,
        )
    seq_length = outputs["logits"][0].shape[1]
    reference_loss = 0.0
    for idx in range(steps):
        position_mask = outputs["position_masks"][idx].squeeze(-1)
        target_mask = target_position_mask_padded[:, idx : idx + seq_length].squeeze(-1)
        per_token, _valid = _masked_soft_cross_entropy(
            logits=outputs["logits"][idx],
            target_p=target_p_padded[:, idx : idx + seq_length, :].contiguous(),
            position_mask=position_mask * target_mask,
        )
        reference_loss = reference_loss + (0.8**idx) * per_token.sum() / (
            batch["input_ids"].shape[0] * seq_length
        )
    reference_loss.backward()
    for (name, actual_param), (ref_name, ref_param) in zip(
        draft.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == ref_name
        if actual_param.grad is None or ref_param.grad is None:
            assert actual_param.grad is None and ref_param.grad is None
            continue
        torch.testing.assert_close(
            actual_param.grad, ref_param.grad, rtol=1e-5, atol=1e-6
        )


def test_eagle3_local_mean_sparse_restricted_ce_forward_backward():
    backend, draft, _ = _make_backend(
        use_logits=True,
        ttt_length=2,
    )
    batch_size, seq_len, vocab, topk = 2, 5, 32, 2
    scores = torch.randn(batch_size, seq_len, vocab)
    log_probs, token_ids = scores.log_softmax(dim=-1).topk(topk, dim=-1)
    target_logprobs = torch.stack(
        (log_probs, token_ids.to(dtype=torch.float32)), dim=-1
    )
    loss_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.float32)
    batch = {
        "input_ids": torch.arange(1, seq_len + 1).repeat(batch_size, 1),
        "hidden_states": torch.randn(batch_size, seq_len, 12),
        "attention_mask": loss_mask.long(),
        "loss_mask": loss_mask,
        "position_ids": torch.arange(seq_len).repeat(batch_size, 1),
        "target_logprobs": target_logprobs,
        "sample_lengths": torch.tensor([5, 3], dtype=torch.long),
    }
    result = backend.compute_loss(draft, batch, 0)
    assert torch.isfinite(result["total_local_ploss"])
    assert result["local_num_tokens"].item() == pytest.approx(2.0)
    (result["total_local_ploss"] / result["local_num_tokens"]).backward()
    assert any(
        parameter.grad is not None and parameter.grad.count_nonzero() > 0
        for parameter in draft.parameters()
    )
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in draft.parameters()
    )


@pytest.mark.parametrize(
    "lk_loss_type", ["alpha", "adaptive_hybrid", "neg_log_overlap"]
)
def test_eagle3_local_mean_lk_loss_forward_backward(lk_loss_type):
    backend, draft, _ = _make_backend(
        use_logits=False,
        ttt_length=2,
        eagle3_ce_loss_alpha=0.0,
        eagle3_lk_loss_alpha=1.0,
        eagle3_lk_loss_type=lk_loss_type,
    )
    with torch.no_grad():
        backend.target_model.weight.zero_()
    batch = _make_batch(
        lengths=(5,),
        loss_mask=torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.float32),
        target_logz=torch.full((1, 5), math.log(32.0)),
    )
    result = backend.compute_loss(draft, batch, 0)
    assert torch.isfinite(result["total_local_ploss"])
    (result["total_local_ploss"] / result["local_num_tokens"]).backward()
    assert any(
        parameter.grad is not None and parameter.grad.count_nonzero() > 0
        for parameter in draft.parameters()
    )
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in draft.parameters()
    )


def _install_fake_flash_attn(monkeypatch):
    import torch.nn.functional as F

    from verl_speco.models.eagle import llama_eagle

    def fake_flash_attn(
        q, k, v, *, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs
    ):
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        if q_t.shape[1] != k_t.shape[1]:
            repeats = q_t.shape[1] // k_t.shape[1]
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


@pytest.mark.parametrize("attention_backend", ["sdpa", "eager", "fa"])
def test_eagle3_local_mean_attention_backends(monkeypatch, attention_backend):
    from transformers import LlamaConfig

    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    if attention_backend == "fa":
        _install_fake_flash_attn(monkeypatch)
    backend, draft, _ = _make_backend(ttt_length=1)
    backend.config.rollout.drafter.training.ttt_length = 1
    draft = LlamaForCausalLMEagle3(
        LlamaConfig(**_minimal_config()), attention_backend=attention_backend
    )
    batch = _make_batch(
        lengths=(4, 6),
        loss_mask=torch.tensor(
            [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32
        ),
        sample_lengths=torch.tensor([4, 6], dtype=torch.long),
    )
    result = backend.compute_loss(draft, batch, 0)
    assert torch.isfinite(result["total_local_ploss"])
    (result["total_local_ploss"] / result["local_num_tokens"]).backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in draft.parameters()
    )


def test_eagle3_local_mean_rejects_bad_metadata_before_forward():
    backend, draft, _ = _make_backend()
    called = []
    handle = draft.register_forward_pre_hook(lambda *_args: called.append(1))
    try:
        bad_batches = [
            ("float length", {"sample_lengths": torch.tensor([4.0])}),
            ("non-positive", {"sample_lengths": torch.tensor([0])}),
            ("packed sum", {"sample_lengths": torch.tensor([2, 2])}),
            (
                "truncated supervision",
                {
                    "sample_lengths": torch.tensor([3]),
                    "loss_mask": torch.ones(1, 5, dtype=torch.float32),
                },
            ),
            (
                "all padding docs",
                {"document_ids": torch.full((1, 5), -1, dtype=torch.long)},
            ),
        ]
        for _name, extra in bad_batches:
            batch = _make_batch(lengths=(5,), **extra)
            with pytest.raises(ValueError):
                backend.compute_loss(draft, batch, 0)
        assert called == []
    finally:
        handle.remove()


def test_eagle3_resume_recipe_legacy_and_canonical_values():
    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _validate_resume_training_plan,
    )
    from verl_speco.trainer.standalone_resume import normalize_standalone_training_plan

    legacy_config = {}
    legacy_recipe = _standalone_recipe(legacy_config, None, algorithm="EAGLE3")
    legacy_plan = {
        "algorithm": "EAGLE3",
        "world_size": 1,
        "recipe": legacy_recipe,
    }
    saved = {
        "optimizer_step": 1,
        "training_plan": legacy_plan,
    }
    explicit_legacy = _standalone_recipe(
        {
            "eagle3_loss_normalization": " valid_TOKEN_mean ",
            "eagle3_step_loss_decay": "0.8",
        },
        None,
        algorithm="EAGLE3",
    )
    assert explicit_legacy["settings"]["eagle3_loss_normalization"] == (
        "valid_token_mean"
    )
    assert explicit_legacy["settings"]["eagle3_step_loss_decay"] == pytest.approx(0.8)
    # normalize fills only missing fields; saved/current canonical legacy values
    # must agree, while the new default local_mean remains distinct.
    _validate_resume_training_plan(
        saved,
        {
            "algorithm": "EAGLE3",
            "world_size": 1,
            "recipe": explicit_legacy,
        },
    )
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(
            saved,
            {
                "algorithm": "EAGLE3",
                "world_size": 1,
                "recipe": _standalone_recipe(
                    {"eagle3_loss_normalization": "local_mean"},
                    None,
                    algorithm="EAGLE3",
                ),
            },
        )
    # Canonicalizing an existing recipe preserves a valid digest and matches
    # equivalent lowercase/float settings.
    canonical = _standalone_recipe(
        {
            "eagle3_loss_normalization": "LOCAL_MEAN",
            "eagle3_step_loss_decay": "0.9",
        },
        None,
        algorithm="EAGLE3",
    )
    assert (
        normalize_standalone_training_plan(
            {"algorithm": "EAGLE3", "recipe": canonical}
        )["recipe"]["sha256"]
        == canonical["sha256"]
    )
    assert canonical["settings"]["eagle3_loss_normalization"] == "local_mean"
    assert canonical["settings"]["eagle3_step_loss_decay"] == pytest.approx(0.9)


def test_prepare_training_batch_eagle3_pads_rows_without_cross_sample_attention():
    import torch.nn as nn
    from omegaconf import OmegaConf

    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    lengths = (6, 8)

    class _FakeBackend:
        model_type = "eagle3"

        def preprocess_individual_items(self, items, dev, model_config):
            return {
                "ids": [torch.arange(1, length + 1) for length in lengths],
                "h_states": [torch.randn(length, 4) for length in lengths],
                "masks": [torch.ones(length) for length in lengths],
                "position_ids": [torch.arange(length) for length in lengths],
                "last_h_states": [torch.randn(length, 4) for length in lengths],
                "target_logz": [None, None],
                "target_logprobs": [None, None],
            }

    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.backend = _FakeBackend()
    trainer._active_training_reservation_id = None
    trainer._bubble_time_enabled = False
    trainer.batch_size = 2
    trainer.current_rl_step = 0
    trainer.training_steps = 0
    trainer.use_data_buffer = False
    trainer.collected_data = [
        {"step": 0, "hidden_states": torch.randn(length, 4)} for length in lengths
    ]
    trainer.config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "training": {
                        "use_logits": False,
                        "ttt_length": 2,
                        "eagle3_loss_normalization": "local_mean",
                        "eagle3_lk_loss_alpha": 0.0,
                        "feature_store": {"type": "torch_shard"},
                        "packing": {"enable": False},
                    }
                }
            }
        }
    )
    trainer.use_ulysses_sp = False
    trainer.rank = 0
    trainer.model_config = None
    trainer.model = nn.Linear(2, 2)

    batch = trainer._prepare_training_batch()

    assert batch is not None
    assert batch["input_ids"].shape == (2, 6)
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1] * 6]
    assert batch["loss_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1] * 6]
    assert batch["last_hidden_states"].shape == (2, 6, 4)
    assert torch.equal(batch["last_hidden_states"][0, 4:], torch.zeros(2, 4))
    assert batch["sample_lengths"].tolist() == [4, 6]
    assert batch["sample_lengths"].device.type == "cpu"


def test_prepare_training_batch_eagle3_pads_target_logprobs():
    import torch.nn as nn
    from omegaconf import OmegaConf

    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    lengths = (6, 8)

    class _FakeBackend:
        model_type = "eagle3"

        def preprocess_individual_items(self, items, dev, model_config):
            target_logprobs = []
            for length in lengths:
                logp = torch.full((length, 2), -1.0)
                ids = torch.zeros((length, 2), dtype=torch.float32)
                ids[:, 1] = 1.0
                target_logprobs.append(torch.stack((logp, ids), dim=-1))
            return {
                "ids": [torch.arange(1, length + 1) for length in lengths],
                "h_states": [torch.randn(length, 4) for length in lengths],
                "masks": [torch.ones(length) for length in lengths],
                "position_ids": [torch.arange(length) for length in lengths],
                "target_logprobs": target_logprobs,
            }

    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.backend = _FakeBackend()
    trainer._active_training_reservation_id = None
    trainer._bubble_time_enabled = False
    trainer.batch_size = 2
    trainer.current_rl_step = 0
    trainer.training_steps = 0
    trainer.use_data_buffer = False
    trainer.collected_data = [
        {
            "step": 0,
            "hidden_states": torch.randn(length, 4),
            "target_logprobs": torch.zeros(1),
        }
        for length in lengths
    ]
    trainer.config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "training": {
                        "use_logits": True,
                        "ttt_length": 2,
                        "feature_store": {"type": "torch_shard"},
                        "packing": {"enable": False},
                    }
                }
            }
        }
    )
    trainer.use_ulysses_sp = False
    trainer.rank = 0
    trainer.model_config = None
    trainer.model = nn.Linear(2, 2)

    batch = trainer._prepare_training_batch()

    assert batch is not None
    assert batch["target_logprobs"].shape == (2, 6, 2, 2)
    assert torch.isneginf(batch["target_logprobs"][0, 4:, :, 0]).all()
    assert torch.equal(
        batch["target_logprobs"][0, 4:, :, 1],
        torch.full((2, 2), -1.0),
    )
    assert batch["sample_lengths"].tolist() == [4, 6]
    assert batch["loss_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1] * 6]
