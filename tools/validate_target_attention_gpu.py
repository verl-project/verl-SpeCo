# SPDX-License-Identifier: Apache-2.0
"""Bounded GPU/NCCL validation with original public configs and random weights.

Run using torchrun with one or two ranks. No target model weights are downloaded.
The original target JSON is never rewritten. Full-size one-layer draft models
exercise the original hidden/vocabulary/head dimensions with simulated features.
"""

import argparse
import gc
import hashlib
import json
import os
import time
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from transformers import Qwen3Config, Qwen3ForCausalLM

from verl_speco.backends.dspark_trainer_backend import (
    DSparkTrainerBackend,
    DSparkTrainingModel,
)
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


def digest(model):
    result = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            result.update(name.encode())
            result.update(
                parameter.detach()
                .cpu()
                .contiguous()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
    return result.hexdigest()


def backend(target, options):
    result = DSparkTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "training": {
                            "dspark_draft_attn": "target",
                            "dspark_num_hidden_layers": 1,
                            "dspark_num_target_layers": 1,
                            "dspark_target_layer_ids": [1],
                            "dspark_markov_rank": 4,
                            "dspark_block_size": 2,
                            "dspark_num_anchors": 2,
                            **options,
                        }
                    }
                }
            }
        ),
        target,
    )

    result.standalone_training = True
    return result


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run_case(name, target, options, folder, rank, device, steps, real_teacher=False):
    start = time.monotonic()
    original = deepcopy(target)
    cfg = backend(SimpleNamespace(**target), options)._build_fallback_config(
        SimpleNamespace(**target)
    )
    assert target == original
    if name.startswith("deepseek_v4_target"):
        raise AssertionError(
            "DeepSeek-V4 target unexpectedly selected a generic attention"
        )
    if options.get("dspark_draft_attn", "target") == "target":
        if target["model_type"] == "qwen3":
            assert cfg.draft_attn == "gqa"
            for field in ("num_key_value_heads", "head_dim"):
                assert getattr(cfg, field) == target[field]
        else:
            assert cfg.draft_attn == "mla"
            for field in (
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
                "rope_interleave",
                "rope_parameters",
            ):
                assert getattr(cfg, field) == target[field]
            assert cfg.q_lora_rank == options.get(
                "dspark_mla_q_lora_rank", target["q_lora_rank"]
            )
            assert cfg.kv_lora_rank == options.get(
                "dspark_mla_kv_lora_rank", target["kv_lora_rank"]
            )
    assert (
        cfg.hidden_size == target["hidden_size"]
        and cfg.vocab_size == target["vocab_size"]
    )
    assert cfg.num_attention_heads == target["num_attention_heads"]
    assert cfg.target_num_hidden_layers == target["num_hidden_layers"]
    if rank == 0:
        dump(folder / name / "resolved_draft_config.json", cfg.to_dict())
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(71)
    torch.cuda.manual_seed_all(71)
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            draft = DSparkDraftModel(cfg)
    finally:
        torch.set_default_dtype(old_dtype)
    draft.freeze_embedding()
    teacher = None
    if real_teacher:
        teacher = (
            Qwen3ForCausalLM(Qwen3Config(**target))
            .to(device=device, dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
        draft.embed_tokens.weight.data.copy_(teacher.model.embed_tokens.weight)
        head = teacher.lm_head.weight.detach()
    else:
        head = (
            torch.randn(
                cfg.vocab_size, cfg.hidden_size, device=device, dtype=torch.bfloat16
            )
            * 0.02
        )
    raw = DSparkTrainingModel(
        draft,
        block_size=2,
        num_anchors=2,
        distribution_loss_impl="eager",
        force_dense_attention=True,
    )
    model = torch.nn.parallel.DistributedDataParallel(
        raw, device_ids=[device.index], broadcast_buffers=False
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4, foreach=False
    )
    before = digest(raw)
    losses = []
    torch.manual_seed(200 + rank)
    ids = (
        (torch.arange(12, device=device)[None] + rank * 7 + 1) % (cfg.vocab_size - 1)
    ).long()
    if teacher is not None:
        with torch.no_grad():
            output = teacher(ids, output_hidden_states=True, use_cache=False)
        hidden = output.hidden_states[2]
        last = output.hidden_states[-1]
    else:
        hidden = torch.randn(
            1, 12, cfg.target_hidden_size, device=device, dtype=torch.bfloat16
        )
        last = torch.randn_like(hidden)
    batch = dict(
        input_ids=ids,
        hidden_states_list=[hidden],
        target_last_hidden_states=last,
        loss_mask=torch.ones_like(ids, dtype=torch.float32),
        lm_head_weight=head,
    )
    for step in range(steps):
        torch.manual_seed(300 + 2 * step + rank)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch)[0]
        assert torch.isfinite(loss)
        loss.backward()
        for key, parameter in raw.named_parameters():
            if parameter.requires_grad:
                assert (
                    parameter.grad is not None and torch.isfinite(parameter.grad).all()
                ), key
        optimizer.step()
        losses.append(float(loss.detach()))
    after = digest(raw)
    assert after != before
    shas = [None] * dist.get_world_size()
    dist.all_gather_object(shas, after)
    assert len(set(shas)) == 1
    reload_equal = None
    if real_teacher:
        checkpoint = folder / "tiny_qwen3_checkpoint"
        if rank == 0:
            draft.save_pretrained(checkpoint)
        dist.barrier()
        restored_cfg = DSparkConfig.from_dspark_pretrained(checkpoint)
        restored = DSparkDraftModel(restored_cfg).to(
            device=device, dtype=torch.bfloat16
        )
        loader = backend(
            SimpleNamespace(**target),
            {"dspark_draft_attn": "invalid", "dspark_mla_kv_lora_rank": -1},
        )
        loader._load_draft_checkpoint(restored, str(checkpoint))
        # Embedding is intentionally loaded separately by the production loader.
        restored.embed_tokens.weight.data.copy_(draft.embed_tokens.weight)
        for key, value in draft.state_dict().items():
            assert torch.equal(value, restored.state_dict()[key]), key
        restored.freeze_embedding()
        restored_raw = DSparkTrainingModel(
            restored,
            block_size=2,
            num_anchors=2,
            distribution_loss_impl="eager",
            force_dense_attention=True,
        )
        torch.manual_seed(777)
        with torch.no_grad():
            reference_loss = raw(**batch)[0]
        torch.manual_seed(777)
        with torch.no_grad():
            reloaded_loss = restored_raw(**batch)[0]
        assert torch.equal(reference_loss, reloaded_loss)
        reload_equal = True
        del restored_raw, restored
    torch.cuda.synchronize(device)
    result = dict(
        name=name,
        rank=rank,
        status="passed",
        attention=cfg.draft_attn,
        dimensions={
            k: getattr(cfg, k, None)
            for k in (
                "hidden_size",
                "vocab_size",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "q_lora_rank",
                "kv_lora_rank",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
            )
        },
        target_config_unchanged=True,
        losses=losses,
        trainable_sha256=after,
        all_trainable_weights_equal_across_ranks=True,
        initial_trainable_sha256=before,
        checkpoint_reload_exact=reload_equal,
        features="real_random_tiny_qwen3_teacher"
        if real_teacher
        else "simulated_original_hidden_width",
        attention_backend="dense masks + CUDA SDPA",
        dtype="bfloat16",
        steps=steps,
        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        duration_seconds=time.monotonic() - start,
    )
    del model, raw, draft, optimizer, head, hidden, last, batch, teacher
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs", type=Path, default=Path("ci/fixtures/target_attention_official")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    dist.init_process_group("nccl", timeout=timedelta(seconds=240))
    report = dict(
        rank=rank,
        world_size=dist.get_world_size(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(device),
        cases=[],
    )
    try:
        configs = {
            name: json.loads((args.configs / f"{name}.json").read_text())
            for name in ("qwen3_8b", "glm53", "deepseek_v4_flash")
        }
        sources = json.loads((args.configs / "sources.json").read_text())
        for name, config in configs.items():
            assert (
                hashlib.sha256((args.configs / f"{name}.json").read_bytes()).hexdigest()
                == sources[name]["sha256"]
            )
        report["sources"] = sources
        v4 = configs["deepseek_v4_flash"]
        before = deepcopy(v4)
        try:
            backend(SimpleNamespace(**v4), {})._build_fallback_config(
                SimpleNamespace(**v4)
            )
        except ValueError as exc:
            assert "dsv4" in str(exc) and "candidates=[]" in str(exc)
            assert v4 == before
            report["cases"].append(
                dict(
                    name="deepseek_v4_target",
                    status="expected_rejection",
                    error=str(exc),
                )
            )
        else:
            raise AssertionError("DeepSeek-V4 unexpectedly inherited generic attention")
        tiny = Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            num_hidden_layers=4,
            vocab_size=64,
            max_position_embeddings=128,
        ).to_dict()
        cases = [
            ("tiny_qwen3_target", tiny, {}, True),
            ("qwen3_8b_target", configs["qwen3_8b"], {}, False),
            ("glm53_target", configs["glm53"], {}, False),
            (
                "glm53_target_rank_override",
                configs["glm53"],
                {"dspark_mla_q_lora_rank": 1024, "dspark_mla_kv_lora_rank": 256},
                False,
            ),
            ("deepseek_v4_explicit_gqa", v4, {"dspark_draft_attn": "gqa"}, False),
        ]
        for name, target, options, real_teacher in cases:
            result = run_case(
                name, target, options, args.out, rank, device, args.steps, real_teacher
            )
            report["cases"].append(result)
            dump(args.out / f"rank{rank}.json", report)
            if rank == 0:
                print(json.dumps(result), flush=True)
        report["status"] = "passed"
        dump(args.out / f"rank{rank}.json", report)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = repr(exc)
        dump(args.out / f"rank{rank}.json", report)
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
