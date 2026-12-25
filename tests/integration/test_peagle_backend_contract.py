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
"""Contract tests for the P-EAGLE (parallel-drafting) drafter backend.

CPU-light: they exercise the COD sampling, the flex-attention mask predicate, the
draft-model modules, the KL loss, the algorithm routing, and the vLLM guardrail.
The full parallel-drafting forward is validated on GPU by ``ci/peagle_gpu_smoke.py``.
"""

from __future__ import annotations

import pytest


def _tiny_peagle_config():
    from verl_speco.models.peagle import PeagleConfig

    return PeagleConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        num_draft_layers=2,
        target_hidden_size=8,
        num_aux_hidden_states=3,
        vocab_size=32,
        draft_vocab_size=32,
        num_depths=4,
        mask_token_id=31,
        pad_token_id=0,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )


def test_cod_sampling_structure() -> None:
    torch = pytest.importorskip("torch")
    from verl_speco.models.peagle.cod_sampling import generate_cod_sample_indices

    torch.manual_seed(0)
    seq_len = 16
    loss_mask = torch.ones(1, seq_len)
    anchor_pos, depth = generate_cod_sample_indices(
        seq_len, loss_mask, num_depths=4, down_sample_ratio=0.7
    )

    assert anchor_pos.shape == depth.shape
    # Depth 0 keeps every position; deeper depths shrink geometrically.
    assert int((depth == 0).sum()) == seq_len
    assert int((depth == 1).sum()) <= seq_len
    assert int((depth == 1).sum()) >= int((depth == 2).sum())
    # Reference position anchor+depth stays in range.
    assert int((anchor_pos + depth).max()) < seq_len
    assert int(anchor_pos.min()) >= 0


def test_peagle_mask_predicate() -> None:
    torch = pytest.importorskip("torch")
    from verl_speco.models.peagle.peagle_mask import create_peagle_mask_mod

    # One document of length 4, depth-0 positions [0,1,2,3] + one depth-1 element.
    anchor_pos = torch.tensor([0, 1, 2, 3, 1])
    depth = torch.tensor([0, 0, 0, 0, 1])
    lengths = torch.tensor([4])
    mod = create_peagle_mask_mod(anchor_pos, depth, lengths, total_seq_len=4)

    z = torch.tensor(0)
    # depth-0 query 2 attends to earlier depth-0 kv 1 (committed causal context).
    assert bool(mod(z, z, torch.tensor(2), torch.tensor(1)))
    # depth-0 query 1 does NOT attend to later depth-0 kv 2.
    assert not bool(mod(z, z, torch.tensor(1), torch.tensor(2)))
    # depth-1 element (idx 4, anchor 1) attends to its own rollout's depth-0 (idx 1).
    assert bool(mod(z, z, torch.tensor(4), torch.tensor(1)))


def test_peagle_mask_isolates_documents() -> None:
    # Regression guard: with per-document lengths, a depth-0 query in one document
    # must NOT attend to a depth-0 key in another, even though the flat sequence
    # is causal. A single all-ones length (the old attention_mask.sum() behaviour)
    # would merge both documents and leak across them.
    torch = pytest.importorskip("torch")
    from verl_speco.models.peagle.peagle_mask import create_peagle_mask_mod

    # Two documents of length 2 concatenated: positions [0,1] and [2,3], all depth 0.
    anchor_pos = torch.tensor([0, 1, 2, 3])
    depth = torch.tensor([0, 0, 0, 0])
    mod = create_peagle_mask_mod(
        anchor_pos, depth, torch.tensor([2, 2]), total_seq_len=4
    )
    z = torch.tensor(0)

    # Same document: causal depth-0 attention allowed (query 3 -> key 2).
    assert bool(mod(z, z, torch.tensor(3), torch.tensor(2)))
    # Cross document: query 2 (doc B) must NOT attend to key 1 (doc A), despite 2 >= 1.
    assert not bool(mod(z, z, torch.tensor(2), torch.tensor(1)))
    # Merging both into one document (the bug) would have leaked here.
    merged = create_peagle_mask_mod(
        anchor_pos, depth, torch.tensor([4]), total_seq_len=4
    )
    assert bool(merged(z, z, torch.tensor(2), torch.tensor(1)))


def test_peagle_padding_rows_keep_diagonal_self_attention() -> None:
    """Padding rows must not be all-False: eager softmax over an empty row is NaN."""
    torch = pytest.importorskip("torch")
    from verl_speco.models.peagle.peagle_mask import create_peagle_mask_mod

    # Document 0 covers positions [0, 1]; positions 2 and 3 are tail padding.
    anchor_pos = torch.tensor([0, 1, 2, 3])
    depth = torch.tensor([0, 0, 0, 0])
    mod = create_peagle_mask_mod(
        anchor_pos, depth, torch.tensor([2]), total_seq_len=4
    )
    z = torch.tensor(0)

    for q in range(4):
        row = torch.stack([mod(z, z, torch.tensor(q), torch.tensor(k)) for k in range(4)])
        assert bool(row.any()), f"row {q} is fully masked"
    # Padding rows see only themselves; they do not leak into each other.
    assert bool(mod(z, z, torch.tensor(2), torch.tensor(2)))
    assert not bool(mod(z, z, torch.tensor(2), torch.tensor(3)))
    assert bool(mod(z, z, torch.tensor(3), torch.tensor(3)))
    assert not bool(mod(z, z, torch.tensor(3), torch.tensor(2)))


def test_peagle_oov_labels_are_counted_as_misses(monkeypatch) -> None:
    """A draft hit on a restricted target argmax must not count an OOV label."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends import peagle_trainer_backend as peagle_backend
    from verl_speco.backends.peagle_trainer_backend import PEagleTrainingModel
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = _tiny_peagle_config()
    config.vocab_size = 4
    config.draft_vocab_size = 2
    config.num_depths = 1
    draft = LlamaForCausalLMPeagle(config)
    # Draft ids [0, 1] map to target ids [0, 2]; target id 3 is out of vocab.
    draft.t2d.zero_()
    draft.t2d[[0, 2]] = True
    draft.d2t.zero_()
    draft.d2t[1] = 1
    model = PEagleTrainingModel(
        draft, num_depths=1, down_sample_ratio=1.0, down_sample_ratio_min=1.0
    )

    def fake_sample_indices(**_kwargs):
        return torch.arange(4), torch.zeros(4, dtype=torch.long)

    monkeypatch.setattr(
        peagle_backend, "generate_cod_sample_indices", fake_sample_indices
    )
    draft.masked_projected_hidden = lambda: torch.zeros(1, config.hidden_size)
    draft.project_hidden_states = lambda hidden: torch.zeros(
        1, hidden.shape[1], config.hidden_size
    )
    draft.build_peagle_block_mask = lambda **_kwargs: None
    draft.forward_peagle = lambda **kwargs: torch.zeros(
        1, kwargs["sampled_input_ids"].shape[1], config.hidden_size
    )

    def fake_compute_logits(hidden, *, hidden_is_post_norm=False):
        logits = torch.zeros(1, hidden.shape[1], config.draft_vocab_size)
        logits[..., 0] = 10.0
        return logits

    draft.compute_logits = fake_compute_logits

    seq_len = 4
    # labels for rows p=0..3 are input_ids[p+1] = 0, 3(OOV), 2(in-vocab), -1.
    input_ids = torch.tensor([[0, 0, 3, 2]], dtype=torch.long)
    _, loss_den, correct = model(
        input_ids=input_ids,
        aux_hidden=torch.zeros(1, seq_len, 3 * config.target_hidden_size),
        loss_mask=torch.ones(1, seq_len),
        attention_mask=torch.ones(1, seq_len, dtype=torch.long),
        target_logits=torch.zeros(1, seq_len, config.vocab_size),
        seq_lengths=torch.tensor([seq_len]),
    )

    assert float(loss_den) == 4.0
    # Only row 0 (label 0, draft id 0) is a true in-vocab hit.
    assert float(correct) == 1.0


def test_peagle_attention_backend_sdpa_and_eager_match() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from copy import deepcopy

    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = _tiny_peagle_config()
    config.attention_backend = "sdpa"
    model = LlamaForCausalLMPeagle(config).eval()
    eager = deepcopy(model)
    eager.config.attention_backend = "eager"

    n = 4
    anchor_pos = torch.arange(n)
    depth = torch.zeros(n, dtype=torch.long)
    mask = model.build_peagle_block_mask(
        anchor_pos=anchor_pos,
        depth=depth,
        lengths=torch.tensor([n]),
        total_seq_len=n,
    )
    assert isinstance(mask, torch.Tensor)
    input_ids = torch.arange(n).unsqueeze(0)
    hidden = torch.randn(1, n, config.hidden_size)
    position_ids = torch.arange(n).unsqueeze(0)

    kwargs = dict(
        sampled_input_ids=input_ids,
        sampled_projected_hidden=hidden,
        position_ids=position_ids,
        block_mask=mask,
    )
    with torch.no_grad():
        sdpa_out = model.forward_peagle(**kwargs)
        eager_out = eager.forward_peagle(**kwargs)

    torch.testing.assert_close(sdpa_out, eager_out, rtol=1e-4, atol=1e-4)


def test_peagle_auto_backend_is_dense_off_cuda() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = _tiny_peagle_config()
    config.attention_backend = "auto"
    model = LlamaForCausalLMPeagle(config)
    mask = model.build_peagle_block_mask(
        anchor_pos=torch.arange(4),
        depth=torch.zeros(4, dtype=torch.long),
        lengths=torch.tensor([4]),
        total_seq_len=4,
    )
    assert isinstance(mask, torch.Tensor)


def test_peagle_auto_backend_only_uses_flex_on_cuda() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from verl_speco.models.peagle.modeling_peagle import _resolve_attention_backend

    config = _tiny_peagle_config()
    config.attention_backend = "auto"
    assert (
        _resolve_attention_backend(config, SimpleNamespace(type="cuda"))
        == "flex_attention"
    )
    for device_type in ("cpu", "npu", "xpu", "mps"):
        assert (
            _resolve_attention_backend(config, SimpleNamespace(type=device_type))
            == "sdpa"
        )


def test_peagle_dense_attention_does_not_rebuild_diagonal(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import verl_speco.models.peagle.modeling_peagle as modeling_peagle
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = _tiny_peagle_config()
    config.attention_backend = "sdpa"
    model = LlamaForCausalLMPeagle(config).eval()
    n = 4
    mask = model.build_peagle_block_mask(
        anchor_pos=torch.arange(n),
        depth=torch.zeros(n, dtype=torch.long),
        lengths=torch.tensor([n]),
        total_seq_len=n,
    )
    assert isinstance(mask, torch.Tensor)
    assert bool(torch.diagonal(mask, dim1=-2, dim2=-1).all())

    def fail_eye(*_args, **_kwargs):
        raise AssertionError("dense P-EAGLE attention must not rebuild a diagonal mask")

    monkeypatch.setattr(modeling_peagle.torch, "eye", fail_eye)
    with torch.no_grad():
        out = model.forward_peagle(
            sampled_input_ids=torch.arange(n).unsqueeze(0),
            sampled_projected_hidden=torch.randn(1, n, config.hidden_size),
            position_ids=torch.arange(n).unsqueeze(0),
            block_mask=mask,
        )
    assert torch.isfinite(out).all()


def test_peagle_checkpoint_attention_backend_is_validated(tmp_path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")
    from omegaconf import OmegaConf

    from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

    config = _tiny_peagle_config()
    config.save_pretrained(tmp_path)

    def make_backend(backend: str) -> PEagleTrainerBackend:
        return PEagleTrainerBackend(
            OmegaConf.create(
                {
                    "rollout": {
                        "drafter": {
                            "training": {"peagle_attention_backend": backend}
                        }
                    },
                    "model": {"path": "/tmp/none"},
                }
            ),
            OmegaConf.create({}),
        )

    with pytest.raises(ValueError, match="attention_backend"):
        make_backend("garbage")._build_draft_config(str(tmp_path), None)
    loaded = make_backend(" SDPA ")._build_draft_config(str(tmp_path), None)
    assert loaded.attention_backend == "sdpa"


def test_peagle_target_config_attention_backend_is_overridden() -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("omegaconf")
    from omegaconf import OmegaConf

    from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

    backend = PEagleTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "training": {"peagle_attention_backend": "sdpa"}
                    }
                },
                "model": {"path": "/tmp/none"},
            }
        ),
        OmegaConf.create({}),
    )
    base_config = transformers.LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
    )
    cfg_dict = base_config.to_dict()
    cfg_dict["attention_backend"] = "flex_attention"
    cfg_dict["parallel_drafting"] = False
    cfg_dict["norm_output"] = True
    target_config = transformers.LlamaConfig.from_dict(cfg_dict)
    assert target_config.to_dict()["attention_backend"] == "flex_attention"
    assert target_config.to_dict()["parallel_drafting"] is False

    draft_config = backend._build_draft_config(None, target_config)
    assert draft_config.attention_backend == "sdpa"
    assert draft_config.parallel_drafting is True
    assert draft_config.norm_output is False
    backend.config.rollout.drafter.training.peagle_norm_output = True
    assert backend._build_draft_config(None, target_config).norm_output is True


@pytest.mark.parametrize("override", [None, False, True])
def test_peagle_checkpoint_norm_policy(tmp_path, monkeypatch, override) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from safetensors.torch import save_file
    from verl_speco.models.peagle import LlamaForCausalLMPeagle, PeagleConfig

    config = _tiny_peagle_config()
    config.norm_output = True
    source = LlamaForCausalLMPeagle(config)
    with torch.no_grad():
        source.norm.weight.fill_(1.5)
    source.save_pretrained(tmp_path)
    backend, _ = _peagle_backend_and_target()
    monkeypatch.setattr("verl_speco.backends.peagle_trainer_backend.device_name", "cpu")

    target = tmp_path / "target"
    target.mkdir()
    embed, head = torch.randn(32, 8), torch.randn(32, 8)
    save_file({"model.embed_tokens.weight": embed, "lm_head.weight": head}, str(target / "model.safetensors"))
    backend.config.model.path = str(target)
    backend.config.rollout.drafter.model_path = str(tmp_path)
    training = backend.config.rollout.drafter.training
    training.peagle_norm_output = "false"
    with pytest.raises(ValueError, match="peagle_norm_output"):
        backend.build_model()
    training.peagle_norm_output = override
    if override is False:
        with pytest.raises(ValueError, match="peagle_norm_output"):
            backend.build_model()
        training.mode = " Offline "
    model, exported = backend.build_model()
    draft = model.draft_model
    torch.testing.assert_close(draft.embed_tokens.weight, embed)
    torch.testing.assert_close(backend.target_model.fc.weight, head)
    torch.testing.assert_close(draft.norm.weight, source.norm.weight)
    assert draft.config.norm_output is exported.norm_output is (override is not False)
    draft.save_pretrained(tmp_path / "export")
    assert PeagleConfig.from_pretrained(tmp_path / "export").norm_output is exported.norm_output


def test_peagle_output_norm_moves_without_changing_predictions():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = _tiny_peagle_config()
    config.attention_backend = "sdpa"
    model = LlamaForCausalLMPeagle(config).eval()
    pos = torch.arange(4)
    mask = model.build_peagle_block_mask(pos, torch.zeros_like(pos), torch.tensor([4]), 4)
    args = (pos.unsqueeze(0), torch.randn(1, 4, config.hidden_size), pos.unsqueeze(0), mask)
    with torch.no_grad():
        model.norm.weight.fill_(1.5)
        pre = model.forward_peagle(*args)
        expected = model.compute_logits(pre)
        model.config.norm_output = True
        post = model.forward_peagle(*args)
        torch.testing.assert_close(post, model.norm(pre))
        torch.testing.assert_close(model.compute_logits(pre), expected)
        torch.testing.assert_close(model.compute_logits(post, hidden_is_post_norm=True), expected)


@pytest.mark.parametrize("attention", ["eager", "sdpa", "flex_attention"])
def test_peagle_norm_output_gradients(attention):
    torch = pytest.importorskip("torch")
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    device = "cuda" if attention == "flex_attention" else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("P-EAGLE flex attention requires CUDA")
    config = _tiny_peagle_config()
    config.attention_backend = attention
    model = LlamaForCausalLMPeagle(config).to(device)
    with torch.no_grad():
        model.norm.weight.fill_(1.5)
    pos = torch.arange(4, device=device)
    mask = model.build_peagle_block_mask(pos, torch.zeros_like(pos), torch.tensor([4], device=device), 4)
    hidden = torch.randn(1, 4, config.hidden_size, device=device)

    def run(post):
        model.zero_grad(set_to_none=True)
        model.config.norm_output = post
        x = hidden.clone().requires_grad_()
        state = model.forward_peagle(pos[None], x, pos[None], mask)
        logits = model.compute_logits(state, hidden_is_post_norm=post)
        logits.square().mean().backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        assert "norm.weight" in grads
        return logits.detach(), x.grad, grads

    torch.testing.assert_close(run(False), run(True))


def test_peagle_model_modules() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = _tiny_peagle_config()
    model = LlamaForCausalLMPeagle(config)

    # fc fuses num_aux * target_hidden -> hidden; mask_hidden lives at the pre-fc width.
    assert (
        model.fc.in_features == config.num_aux_hidden_states * config.target_hidden_size
    )
    assert model.fc.out_features == config.hidden_size
    assert tuple(model.mask_hidden.shape) == (1, 1, model.fc.in_features)
    assert len(model.layers) == config.num_draft_layers
    assert model.lm_head.out_features == config.draft_vocab_size
    # masked_projected_hidden runs the placeholder through fc -> [1, H].
    assert tuple(model.masked_projected_hidden().shape) == (1, config.hidden_size)
    # identity vocab mapping (draft_vocab == vocab).
    assert int(model.selected_token_ids().numel()) == config.vocab_size


def test_peagle_kl_loss() -> None:
    torch = pytest.importorskip("torch")
    from verl_speco.backends.peagle_trainer_backend import _kl_div_loss

    logits = torch.randn(5, 32)
    # KL(p||p) == 0.
    assert float(_kl_div_loss(logits, logits).abs().max()) < 1e-5
    kl = _kl_div_loss(torch.randn(5, 32), torch.randn(5, 32))
    assert kl.shape == (5,)
    assert bool((kl >= -1e-5).all())


def test_peagle_backend_metadata() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from omegaconf import OmegaConf

    from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

    backend = PEagleTrainerBackend(
        OmegaConf.create(
            {"rollout": {"drafter": {"training": {}}}, "model": {"path": "/tmp/none"}}
        ),
        OmegaConf.create({}),
    )
    assert backend.model_type == "peagle"
    assert backend.supports_ulysses_sp is False


def test_peagle_vllm_guardrail() -> None:
    from verl_speco.integration.vllm_runtime import _speculative_method_from_drafter

    with pytest.raises(ValueError, match="parallel-drafting runtime"):
        _speculative_method_from_drafter({"speculative_algorithm": "PEAGLE"})


def _peagle_backend_and_target(draft_vocab_size=None):
    from omegaconf import OmegaConf
    from transformers import LlamaConfig

    from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

    training: dict = {
        "peagle_num_draft_layers": 1,
        "peagle_num_aux_hidden_states": 3,
        "peagle_num_depths": 2,
    }
    if draft_vocab_size is not None:
        training["peagle_draft_vocab_size"] = draft_vocab_size

    target_hf_config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
        max_position_embeddings=64,
    )
    backend = PEagleTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {"drafter": {"model_path": None, "training": training}},
                "model": {"path": "/tmp/none"},
            }
        ),
        target_hf_config,
    )
    return backend, target_hf_config


def test_peagle_rejects_reduced_draft_vocab_without_mapping() -> None:
    """A reduced draft vocabulary needs a real frequency-derived t2d/d2t pair.

    Without one the model constructor falls back to "the first draft_vocab_size
    target ids", which is an arbitrary slice of any real tokenizer and leaves the
    draft unable to ever emit the rest. EAGLE-3 already refuses this
    configuration; P-EAGLE used to accept it silently.
    """
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    backend, _ = _peagle_backend_and_target(draft_vocab_size=16)

    with pytest.raises(ValueError) as excinfo:
        backend.build_model()

    message = str(excinfo.value)
    assert "draft_vocab_size differs from target vocab_size" in message
    # Name the algorithm the user configured, not the EAGLE-3 backend it reuses.
    assert message.startswith("PEAGLE")


def test_peagle_identity_vocab_mapping_passes_validation() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    backend, target_hf_config = _peagle_backend_and_target()
    draft_config = backend._build_draft_config(None, target_hf_config)
    assert draft_config.draft_vocab_size == draft_config.vocab_size

    # Must not raise: the full-vocabulary default needs no frequency mapping.
    backend._validate_vocab_mapping(LlamaForCausalLMPeagle(draft_config))


def test_vocab_mapping_validation_names_the_failing_algorithm() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
    from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

    empty_config = OmegaConf.create(
        {"rollout": {"drafter": {"training": {}}}, "model": {"path": "/tmp/none"}}
    )
    drafter_without_mapping = SimpleNamespace(vocab_size=32, draft_vocab_size=32)

    for backend_cls, expected_label in (
        (Eagle3TrainerBackend, "EAGLE3"),
        (PEagleTrainerBackend, "PEAGLE"),
    ):
        backend = backend_cls(empty_config, OmegaConf.create({}))
        with pytest.raises(AttributeError) as excinfo:
            backend._validate_vocab_mapping(drafter_without_mapping)
        assert str(excinfo.value).startswith(expected_label)


def test_peagle_batch_assembly_matches_reference_shift() -> None:
    """base_trainer must apply the reference target-wrapper shift for P-EAGLE:
    row p pairs unshifted aux[p] with token x[p+1], supervised by the
    distribution from last_hidden[p+1] and gated by loss_mask[p+1]."""
    pytest.importorskip("torch")
    import torch
    from omegaconf import OmegaConf

    base_trainer_mod = pytest.importorskip("verl_speco.trainer.base_trainer")

    seq_len, hidden = 10, 4
    ids = torch.arange(seq_len, dtype=torch.long)
    aux = torch.randn(seq_len, hidden)
    last_h = torch.randn(seq_len, hidden)
    loss_mask = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.float32)
    position_ids = torch.arange(seq_len, dtype=torch.long)

    class _FakeBackend:
        model_type = "peagle"

        def preprocess_individual_items(self, items, dev, model_config):
            return {
                "ids": [ids],
                "h_states": [aux],
                "masks": [loss_mask],
                "position_ids": [position_ids],
                "last_h_states": [last_h],
            }

    trainer = object.__new__(base_trainer_mod.DrafterBaseTrainer)
    trainer.backend = _FakeBackend()
    trainer.batch_size = 2
    trainer.current_rl_step = 0
    trainer.training_steps = 0
    trainer.use_data_buffer = False
    trainer.collected_data = [{"step": 0, "hidden_states": aux}]
    trainer.config = OmegaConf.create({"rollout": {"drafter": {"training": {}}}})
    trainer.use_ulysses_sp = False
    trainer.rank = 0
    trainer.model_config = None
    trainer.model = torch.nn.Linear(2, 2)

    batch = trainer._prepare_training_batch()

    assert batch is not None
    train_len = seq_len - 1
    assert torch.equal(batch["input_ids"][0], ids[1 : 1 + train_len])
    assert torch.equal(batch["hidden_states"][0], aux[:train_len])
    assert torch.equal(batch["last_hidden_states"][0], last_h[1 : 1 + train_len])
    assert torch.equal(batch["loss_mask"][0], loss_mask[1 : 1 + train_len])
    assert batch["seq_lengths"].tolist() == [train_len]


def test_peagle_layers_are_callable_fsdp_wrap_targets() -> None:
    """The draft layers are the FSDP wrap targets, so their entry point must be
    ``forward``; see ``PEagleTrainingModel`` for why."""
    pytest.importorskip("torch")
    from verl_speco.backends.peagle_trainer_backend import PEagleTrainingModel
    from verl_speco.models.peagle.modeling_peagle import PeagleFusedLayer, PeagleVanillaLayer

    wrap_targets = set(PEagleTrainingModel._no_split_modules)
    assert wrap_targets == {"PeagleFusedLayer", "PeagleVanillaLayer"}
    for layer_cls in (PeagleFusedLayer, PeagleVanillaLayer):
        assert layer_cls.__name__ in wrap_targets
        assert "forward" in vars(layer_cls), f"{layer_cls.__name__} must define forward for FSDP wrapping"
        assert not hasattr(layer_cls, "forward_peagle")


def test_peagle_training_model_wraps_the_draft() -> None:
    pytest.importorskip("torch")
    from verl_speco.backends.peagle_trainer_backend import PEagleTrainingModel
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = _tiny_peagle_config()
    draft = LlamaForCausalLMPeagle(config)
    training_model = PEagleTrainingModel(draft, num_depths=4, down_sample_ratio=0.5, down_sample_ratio_min=0.1)

    assert training_model.draft_model is draft
    assert training_model.config is draft.config
    assert training_model.num_depths == 4
    # The wrapper owns no parameters of its own, so the exported draft is complete.
    assert {name for name, _ in training_model.named_parameters()} == {
        f"draft_model.{name}" for name, _ in draft.named_parameters()
    }


def test_peagle_compute_loss_calls_the_module_forward() -> None:
    """compute_loss must drive the draft through ``model(...)`` so FSDP2 unshards."""
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf

    from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

    backend = PEagleTrainerBackend(
        OmegaConf.create({"rollout": {"drafter": {"training": {}}}, "model": {"path": "/tmp/none"}}),
        OmegaConf.create({}),
    )
    backend.target_model = lambda last_hidden: torch.zeros(*last_hidden.shape[:-1], 6)

    calls = []

    def _model(**kwargs):
        calls.append(kwargs)
        return torch.tensor(8.0), torch.tensor(4.0), torch.tensor(3.0)

    batch = {
        "input_ids": torch.zeros(1, 5, dtype=torch.long),
        "hidden_states": torch.zeros(1, 5, 8),
        "loss_mask": torch.ones(1, 5),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
        "last_hidden_states": torch.zeros(1, 5, 4),
        "seq_lengths": torch.tensor([5]),
    }

    out = backend.compute_loss(_model, batch, 0)

    assert len(calls) == 1
    assert set(calls[0]) == {"input_ids", "aux_hidden", "loss_mask", "attention_mask", "target_logits", "seq_lengths"}
    assert calls[0]["target_logits"].shape == (1, 5, 6)
    assert float(out["total_local_ploss"]) == 8.0
    assert float(out["local_num_tokens"]) == 4.0
    assert float(out["accuracy"]) == pytest.approx(0.75)


def _peagle_training_model_and_batch(batch_size: int, seq_len: int, seq_lengths, config=None):
    import torch

    from verl_speco.backends.peagle_trainer_backend import PEagleTrainingModel
    from verl_speco.models.peagle import LlamaForCausalLMPeagle

    config = config or _tiny_peagle_config()
    model = PEagleTrainingModel(
        LlamaForCausalLMPeagle(config), num_depths=2, down_sample_ratio=0.5
    )
    kwargs = dict(
        input_ids=torch.zeros(batch_size, seq_len, dtype=torch.long),
        aux_hidden=torch.zeros(batch_size, seq_len, config.target_hidden_size * 3),
        loss_mask=torch.ones(batch_size, seq_len),
        attention_mask=torch.ones(batch_size, seq_len, dtype=torch.long),
        target_logits=torch.zeros(batch_size, seq_len, config.vocab_size),
        seq_lengths=seq_lengths,
    )
    return model, kwargs


@pytest.mark.parametrize("post", [False, True])
def test_peagle_masked_rows_do_not_pollute_gradients(post):
    torch = pytest.importorskip("torch")
    backend, target = _peagle_backend_and_target()
    backend.config.rollout.drafter.training.update(mode="online", peagle_norm_output=post)
    config = backend._build_draft_config(None, target)
    assert config.norm_output is post
    model, batch = _peagle_training_model_and_batch(1, 6, None, config)
    batch["attention_mask"][:, 4:] = 0
    batch["loss_mask"][:, 4:] = 0
    batch["aux_hidden"][:, :4].normal_()
    batch["target_logits"][:, :4].normal_()

    def run():
        torch.manual_seed(42)
        model.zero_grad(set_to_none=True)
        loss, count, _ = model(**batch)
        assert count > 0
        loss.backward()
        return loss.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    clean = run()
    for name in ("aux_hidden", "target_logits"):
        batch[name][:, 4] = float("nan")
        batch[name][:, 5] = float("inf")
    torch.testing.assert_close(run(), clean)
    for name in ("aux_hidden", "target_logits"):
        assert batch[name][:, 4].isnan().all() and batch[name][:, 5].isinf().all()


def test_peagle_trainer_scores_each_state_once():
    torch = pytest.importorskip("torch")
    model, batch = _peagle_training_model_and_batch(1, 6, None)
    draft = model.draft_model
    batch["aux_hidden"].normal_()
    with torch.no_grad():
        draft.norm.weight.fill_(1.5)
    norm_calls = []
    draft.norm.register_forward_hook(lambda *_: norm_calls.append(1))

    def run(post):
        torch.manual_seed(42)
        draft.config.norm_output = post
        model.zero_grad(set_to_none=True)
        loss, count, _ = model(**batch)
        assert count > 0
        loss.backward()
        return loss.detach(), draft.norm.weight.grad.clone()

    torch.testing.assert_close(run(False), run(True))
    assert len(norm_calls) == 2


def test_peagle_rejects_packed_lengths_for_a_multi_row_batch() -> None:
    """seq_lengths describes one packed sequence, so it cannot span rows.

    The forward loops over the batch but applies the whole seq_lengths tensor to
    every row, which would silently give row 1 row 0's document layout.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    model, kwargs = _peagle_training_model_and_batch(
        batch_size=2, seq_len=8, seq_lengths=torch.tensor([4, 4])
    )

    with pytest.raises(ValueError, match="single packed sequence"):
        model(**kwargs)


def test_peagle_rejects_packed_lengths_that_do_not_cover_the_sequence() -> None:
    """A short seq_lengths silently turns the tail into unattendable padding."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    model, kwargs = _peagle_training_model_and_batch(
        batch_size=1, seq_len=8, seq_lengths=torch.tensor([3, 2])
    )

    with pytest.raises(ValueError, match="sum to 5"):
        model(**kwargs)


def test_peagle_checkpoint_export_unwraps_the_training_model() -> None:
    pytest.importorskip("torch")
    from types import SimpleNamespace

    base_trainer_mod = pytest.importorskip("verl_speco.trainer.base_trainer")

    draft = SimpleNamespace(name="draft")
    trainer = object.__new__(base_trainer_mod.DrafterBaseTrainer)
    trainer.model = SimpleNamespace(draft_model=draft)

    export_model, strip_prefixes = trainer._get_pretrained_export_model()

    assert export_model is draft
    assert "draft_model." in strip_prefixes
