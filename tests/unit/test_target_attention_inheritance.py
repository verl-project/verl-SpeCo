# SPDX-License-Identifier: Apache-2.0
"""Target structure selection and real local teachers under two-rank CPU/Gloo."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from transformers import (
    AutoModelForCausalLM,
    DeepseekV3Config,
    GlmMoeDsaConfig,
    Qwen3Config,
)

from standalone_test_utils import collect_gloo_workers, gloo_process_group
from tools.validate_draft_attention_training import (
    fixed_logits,
    make_backend,
    weight_digest,
)
from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
from verl_speco.models.dflash.draft_attention import (
    inspect_target_attention,
    select_draft_attention,
)


def teacher_config(family):
    common = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        vocab_size=64,
        max_position_embeddings=128,
    )
    if family == "qwen3":
        return Qwen3Config(**common, num_key_value_heads=1, head_dim=16)
    # Preserve the real MLA projection ranks and head dimensions, reduce only
    # depth, hidden width, head count, vocabulary and expert count for CPU.
    common.update(
        num_key_value_heads=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        moe_intermediate_size=32,
        first_k_dense_replace=4,
    )
    if family == "deepseek_v3":
        return DeepseekV3Config(**common)
    if family == "glm5":
        return GlmMoeDsaConfig(
            **common,
            index_n_heads=2,
            index_head_dim=64,
            index_topk=4,
        )
    raise ValueError(family)


def select(fields, **options):
    return select_draft_attention(
        inspect_target_attention(fields),
        draft_model="dspark",
        draft_attn="target",
        **options,
    )


@pytest.mark.parametrize("family", ["qwen3", "deepseek_v3", "glm5"])
@pytest.mark.parametrize("backend_cls", [DSparkTrainerBackend, DFlashTrainerBackend])
def test_backend_target_inherits_real_config(family, backend_cls):
    target = teacher_config(family)
    prefix = "dspark" if backend_cls is DSparkTrainerBackend else "dflash"
    backend = backend_cls(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "training": {
                            f"{prefix}_draft_attn": "target",
                            "dflash_draft_attn": "gqa",
                        }
                    }
                }
            }
        ),
        target,
    )
    if prefix == "dflash":
        backend.config.rollout.drafter.training.dflash_draft_attn = "target"
    backend.standalone_training = True
    config = backend._build_fallback_config(target)
    if family == "qwen3":
        assert config.draft_attn == "gqa"
        assert config.num_key_value_heads == 1 and config.head_dim == 16
    else:
        assert config.draft_attn == "mla"
        for name in (
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "rope_parameters",
        ):
            assert getattr(config, name) == getattr(target, name)


def test_hybrid_zero_rope_inherits_mla_only():
    fields = teacher_config("glm5").to_dict()
    fields.update(
        layer_types=["linear_attention"] * 3 + ["deepseek_sparse_attention"],
        qk_rope_head_dim=0,
        head_dim=0,
    )
    before = deepcopy(fields)
    spec = select(fields)
    assert spec.name == "mla"
    assert spec.config_kwargs["qk_rope_head_dim"] == 64
    for name in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "v_head_dim"):
        assert spec.config_kwargs[name] == fields[name]
    backend = make_backend(
        "dspark", "unused", SimpleNamespace(**fields), {"dspark_draft_attn": "target"}
    )
    assert backend._build_fallback_config(SimpleNamespace(**fields)).draft_attn == "mla"
    assert fields == before


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"model_type": "deepseek_v4", "compress_ratios": [0, 128]}, "dsv4"),
        ({"layer_types": ["linear_attention"] * 2}, "linear"),
        ({"kv_lora_rank": [256, 512]}, "Inconsistent mla"),
        ({"kv_lora_rank": [None, 512]}, "candidates=.*gqa.*mla"),
        ({"qk_rope_head_dim": 63}, "even"),
        ({"layer_types": ["full_attention"]}, "length"),
    ],
)
def test_target_does_not_silently_fall_back(fields, message):
    target = teacher_config("glm5").to_dict()
    target.update(num_hidden_layers=2, layer_types=["full_attention"] * 2)
    target.update(fields)
    with pytest.raises(ValueError, match=message):
        select(target)
    backend = make_backend(
        "dspark", "unused", SimpleNamespace(**target), {"dspark_draft_attn": "target"}
    )
    with pytest.raises(ValueError, match=message):
        backend._build_fallback_config(SimpleNamespace(**target))


def test_unknown_target_fallback_and_rank_override(caplog):
    fields = teacher_config("qwen3").to_dict()
    fields["layer_types"] = ["future_attention"] * 4
    assert select(fields).name == "gqa"
    assert "unknown" in caplog.text
    spec = select(teacher_config("glm5"), mla_q_lora_rank=12, mla_kv_lora_rank=6)
    assert spec.config_kwargs["q_lora_rank"] == 12
    assert spec.config_kwargs["kv_lora_rank"] == 6
    assert spec.config_kwargs["qk_nope_head_dim"] == 192
    with pytest.raises(ValueError, match="mla_preset"):
        select(teacher_config("glm5"), mla_preset="default")


def _teacher_inputs(teacher, rank):
    ids = (torch.arange(12)[None] + rank * 7 + 1) % 63
    with torch.no_grad():
        output = teacher(ids, output_hidden_states=True, use_cache=False)
    return dict(
        input_ids=ids,
        hidden_states_list=[output.hidden_states[2]],
        target_last_hidden_states=output.hidden_states[-1],
        loss_mask=torch.ones_like(ids, dtype=torch.float32),
        lm_head_weight=teacher.lm_head.weight.detach(),
    )


def _target_worker(rank, port, results, family, directory, override):
    torch.set_num_threads(1)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=120):
        teacher_path = Path(directory) / "teacher"
        teacher = (
            AutoModelForCausalLM.from_pretrained(teacher_path)
            .eval()
            .requires_grad_(False)
        )
        teacher_sha = weight_digest(teacher.state_dict())
        batch = _teacher_inputs(teacher, rank)
        options = {"dspark_draft_attn": "target"}
        if override:
            options.update(dspark_mla_q_lora_rank=12, dspark_mla_kv_lora_rank=6)
        backend = make_backend("dspark", teacher_path, teacher.config, options)
        torch.manual_seed(23)
        raw = backend.build_model()[0]
        config = raw.draft_model.config
        assert config.draft_attn == ("gqa" if family == "qwen3" else "mla")
        if config.draft_attn == "mla":
            for key in (
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
                "rope_parameters",
            ):
                assert getattr(config, key) == getattr(teacher.config, key)
            assert config.q_lora_rank == (
                12 if override else teacher.config.q_lora_rank
            )
            assert config.kv_lora_rank == (
                6 if override else teacher.config.kv_lora_rank
            )
        else:
            assert config.num_key_value_heads == teacher.config.num_key_value_heads
            assert config.head_dim == teacher.config.head_dim
        reference = deepcopy(raw)
        model = torch.nn.parallel.DistributedDataParallel(raw, broadcast_buffers=False)
        training = backend.config.rollout.drafter.training
        optimizer = backend.setup_optimizer(model, training)
        reference_optimizer = backend.setup_optimizer(reference, training)
        initial_sha = weight_digest(raw.state_dict())
        gathered = [None, None]
        dist.all_gather_object(gathered, batch)
        losses = []
        gradient_error = 0.0
        for step in range(3):
            reference_optimizer.zero_grad(set_to_none=True)
            for r, inputs in enumerate(gathered):
                torch.manual_seed(100 + 2 * step + r)
                (reference(**inputs)[0] / 2).backward()
            optimizer.zero_grad(set_to_none=True)
            torch.manual_seed(100 + 2 * step + rank)
            loss = model(**batch)[0]
            assert torch.isfinite(loss)
            loss.backward()
            for param, expected in zip(
                raw.parameters(), reference.parameters(), strict=True
            ):
                if not param.requires_grad:
                    continue
                assert param.grad is not None and torch.isfinite(param.grad).all()
                gradient_error = max(
                    gradient_error, (param.grad - expected.grad).abs().max().item()
                )
            optimizer.step()
            reference_optimizer.step()
            losses.append(float(loss.detach()))
        # Gloo reduction and the reference's sequential sum may round differently.
        parameter_error = max(
            (p - q).abs().max().item()
            for p, q in zip(raw.parameters(), reference.parameters(), strict=True)
        )
        assert gradient_error < 1e-5 and parameter_error < 1e-5
        final_sha = weight_digest(raw.state_dict())
        assert final_sha != initial_sha
        dist.all_gather_object(gathered, final_sha)
        assert gathered[0] == gathered[1]
        checkpoint = Path(directory) / "draft"
        if rank == 0:
            raw.draft_model.save_pretrained(checkpoint)
        dist.barrier()
        backend.config.rollout.drafter.model_path = str(checkpoint)
        # Saved structure wins even over invalid scratch structure/rank options.
        training.dspark_draft_attn = "invalid"
        training.dspark_mla_kv_lora_rank = -1
        reloaded = backend.build_model()[0]
        assert weight_digest(reloaded.state_dict()) == final_sha
        torch.testing.assert_close(
            fixed_logits(raw, batch), fixed_logits(reloaded, batch), rtol=0, atol=0
        )
        assert weight_digest(teacher.state_dict()) == teacher_sha
        assert not any(name.split(".")[0] == "speculators" for name in sys.modules)
        results.put(
            (
                rank,
                dict(
                    family=family,
                    teacher_class=type(teacher).__name__,
                    attention=config.draft_attn,
                    dimensions={
                        key: getattr(config, key)
                        for key in (
                            ("num_key_value_heads", "head_dim")
                            if config.draft_attn == "gqa"
                            else (
                                "q_lora_rank",
                                "kv_lora_rank",
                                "qk_nope_head_dim",
                                "qk_rope_head_dim",
                                "v_head_dim",
                            )
                        )
                    },
                    losses=losses,
                    initial_sha256=initial_sha,
                    final_sha256=final_sha,
                    ddp_reference_gradient_max_error=gradient_error,
                    ddp_reference_parameter_max_error=parameter_error,
                    checkpoint_reload_exact=True,
                    logits_reload_max_error=0.0,
                    teacher_unchanged=True,
                ),
            )
        )


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize(
    "family,override",
    [
        ("qwen3", False),
        ("deepseek_v3", False),
        ("glm5", False),
        ("glm5", True),
    ],
)
def test_target_attention_two_rank_gloo(tmp_path, family, override):
    torch.manual_seed(17)
    teacher = AutoModelForCausalLM.from_config(teacher_config(family)).eval()
    teacher.save_pretrained(tmp_path / "teacher")
    rows = collect_gloo_workers(
        _target_worker,
        lambda rank, port, results: (
            rank,
            port,
            results,
            family,
            str(tmp_path),
            override,
        ),
        timeout=180,
        join_timeout=20,
    )
    assert len({row[1]["final_sha256"] for row in rows}) == 1
    (tmp_path / "target_attention_gloo_result.json").write_text(
        json.dumps(
            dict(world_size=2, steps=3, rank_override=override, rows=rows), indent=2
        ),
        encoding="utf-8",
    )
