# SPDX-License-Identifier: Apache-2.0
"""Offline CPU training evidence, using actual trainer backends and a local teacher.

No model downloads or serving engines are needed. The random tiny Qwen3 teacher
tests feature/label plumbing; it does not measure draft acceptance or quality.
Run as ``python -m tools.validate_draft_attention_training --out <new-folder>``.
"""

import argparse
import hashlib
import importlib.abc
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from transformers import Qwen3Config, Qwen3ForCausalLM

from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
from verl_speco.trainer.draft_training_loop import _finalize_standalone_checkpoint_files


class NoSpeculators(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "speculators":
            raise ImportError("This validation must run independently of Speculators")
        return None


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def weight_digest(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        digest.update(key.encode())
        digest.update(
            tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        )
    return digest.hexdigest()


def make_teacher(folder, seed):
    torch.manual_seed(seed)
    config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        max_position_embeddings=64,
    )
    teacher = Qwen3ForCausalLM(config).eval().requires_grad_(False)
    teacher.save_pretrained(folder)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
    with torch.no_grad():
        output = teacher(ids, output_hidden_states=True, use_cache=False)
    return config, dict(
        input_ids=ids,
        # Decoder ID 1 maps to HF/vLLM hidden-state output 2.
        hidden_states_list=[output.hidden_states[2]],
        loss_mask=torch.ones_like(ids, dtype=torch.float32),
        lm_head_weight=teacher.lm_head.weight.detach().clone(),
        target_last_hidden_states=output.hidden_states[-1],
    )


def make_backend(algorithm, teacher_path, teacher_config, options):
    cfg = OmegaConf.create(
        {
            "model": {"path": str(teacher_path)},
            "rollout": {
                "name": "vllm",
                "drafter": {
                    "model_path": None,
                    "training": {
                        "mode": "offline",
                        "lr": 0.003,
                        "lr_scheduler_type": "constant",
                        "lr_warmup_steps": 0,
                        "dflash_num_target_layers": 1,
                        "dflash_target_layer_ids": [1],
                        "dflash_num_hidden_layers": 1,
                        "dflash_block_size": 2,
                        "dflash_num_anchors": 2,
                        "dspark_block_size": 2,
                        "dspark_num_anchors": 2,
                        "dspark_markov_rank": 4,
                        "dspark_distribution_loss_impl": "eager",
                        **options,
                    },
                },
            },
        }
    )
    cls = DFlashTrainerBackend if algorithm == "dflash" else DSparkTrainerBackend
    backend = cls(cfg, teacher_config)
    backend.standalone_training = True
    return backend


def step(model, optimizer, scheduler, inputs, seed=None):
    if seed is not None:
        torch.manual_seed(seed)  # Fixed anchors only for the loss-decrease check.
    optimizer.zero_grad(set_to_none=True)
    result = model(**inputs)
    loss = result[0]
    if not torch.isfinite(loss) or loss.item() <= 0:
        raise AssertionError(f"Invalid loss: {loss}")
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (
            parameter.grad is None or not torch.isfinite(parameter.grad).all()
        ):
            raise AssertionError(f"Missing or nonfinite gradient: {name}")
    optimizer.step()
    scheduler.step()
    return loss.item()


def fixed_logits(model, inputs):
    draft = model.draft_model
    with torch.no_grad():
        tokens = inputs["input_ids"][:, -2:]
        hidden = draft(
            tokens,
            draft.extract_context_feature(inputs["hidden_states_list"]),
            torch.tensor([[12, 13]]),
            torch.arange(12)[None],
        )
        logits = torch.nn.functional.linear(hidden, inputs["lm_head_weight"])
        if draft.config.model_type == "dspark":
            logits = draft.apply_markov_logits(
                logits, prev_token_ids=tokens, draft_hidden=hidden
            )
    return logits


def train_case(
    folder, algorithm, teacher_path, teacher_config, inputs, options, steps, seed
):
    folder.mkdir()
    torch.manual_seed(seed)
    backend = make_backend(algorithm, teacher_path, teacher_config, options)
    model = backend.build_model()[0]
    training = backend.config.rollout.drafter.training
    optimizer = backend.setup_optimizer(model, training)
    scheduler = backend.setup_scheduler(optimizer, training)
    initial = weight_digest(model.state_dict())
    embedding = model.draft_model.embed_tokens.weight.detach().clone()
    losses = [step(model, optimizer, scheduler, inputs, seed + 1) for _ in range(steps)]
    if losses[-1] >= losses[0]:
        raise AssertionError(f"Fixed-batch loss did not decrease: {losses}")
    torch.testing.assert_close(
        embedding, model.draft_model.embed_tokens.weight, rtol=0, atol=0
    )
    if weight_digest(model.state_dict()) == initial:
        raise AssertionError("Optimizer did not update weights")
    checkpoint = folder / "checkpoint"
    model.draft_model.save_pretrained(checkpoint)
    saved_digest = weight_digest(model.state_dict())
    torch.save(
        dict(
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=torch.get_rng_state(),
        ),
        checkpoint / "training_state.pt",
    )
    logits = fixed_logits(model, inputs)
    torch.save(dict(inputs=inputs, logits=logits), folder / "reference.pt")

    # Check saved fields win even against illegal scratch options on reload.
    backend.config.rollout.drafter.model_path = str(checkpoint)
    training[f"{algorithm}_draft_attn"] = "invalid"
    training[f"{algorithm}_mla_q_lora_rank"] = -1
    training[f"{algorithm}_mla_kv_lora_rank"] = -1
    restored = backend.build_model()[0]
    torch.testing.assert_close(fixed_logits(restored, inputs), logits, rtol=0, atol=0)
    restored_optimizer = backend.setup_optimizer(restored, training)
    restored_scheduler = backend.setup_scheduler(restored_optimizer, training)
    saved = torch.load(checkpoint / "training_state.pt", weights_only=True)
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_scheduler.load_state_dict(saved["scheduler"])
    # Construction consumes RNG. Restore the saved boundary for both paths,
    # then let the real anchor sampler advance it without reseeding.
    torch.set_rng_state(saved["rng"])
    expected_loss = step(model, optimizer, scheduler, inputs)
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(saved["rng"])
    actual_loss = step(restored, restored_optimizer, restored_scheduler, inputs)
    if expected_loss != actual_loss:
        raise AssertionError("Resumed next-step loss differs")
    torch.testing.assert_close(
        restored.state_dict(), model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        restored_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    if restored_scheduler.state_dict() != scheduler.state_dict():
        raise AssertionError("Resumed scheduler differs")

    # Finalization must let unbound DFlash/GPU MLA finish and retain resumable
    # weights. It emits a separate, explicit runtime export status.
    write_json(checkpoint / "metadata.json", {"complete": False})
    _finalize_standalone_checkpoint_files(
        SimpleNamespace(config=backend.config, backend=backend),
        str(checkpoint),
        consumed_snapshot=None,
        step=steps,
        input_path=None,
    )
    export = json.loads((checkpoint / "runtime_export.json").read_text())
    config = model.draft_model.config
    result = dict(
        algorithm=algorithm,
        attention=config.draft_attn,
        steps=steps,
        seed=seed,
        dtype="float32",
        device="cpu",
        peak_gpu_memory_bytes=None,
        parameters=sum(p.numel() for p in model.parameters()),
        loss=losses,
        q_lora_rank=getattr(config, "q_lora_rank", None),
        kv_lora_rank=getattr(config, "kv_lora_rank", None),
        qk_rope_head_dim=getattr(config, "qk_rope_head_dim", None),
        checkpoint_sha256=saved_digest,
        reload_logits_max_error=0.0,
        resume_next_step_exact=True,
        runtime_export=export,
    )
    write_json(folder / "result.json", result)
    return result


def run(out, steps=8, seed=73):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    guard = NoSpeculators()
    sys.meta_path.insert(0, guard)
    try:
        torch.set_num_threads(1)
        teacher_path = out / "teacher"
        teacher_config, inputs = make_teacher(teacher_path, seed)
        cases = []
        for algorithm in ("dflash", "dspark"):
            for name, overrides in (
                ("gqa", {"dflash_draft_attn": "gqa"}),
                ("mla_default", {"dflash_draft_attn": "mla"}),
                ("mla_glm5", {"dflash_draft_attn": "mla", "dflash_mla_preset": "glm5"}),
                ("mla_q", {"dflash_draft_attn": "mla", "dflash_mla_q_lora_rank": 12}),
                ("mla_kv", {"dflash_draft_attn": "mla", "dflash_mla_kv_lora_rank": 6}),
                (
                    "mla_q_kv",
                    {
                        "dflash_draft_attn": "mla",
                        "dflash_mla_q_lora_rank": 12,
                        "dflash_mla_kv_lora_rank": 6,
                    },
                ),
            ):
                cases.append(
                    train_case(
                        out / f"{algorithm}_{name}",
                        algorithm,
                        teacher_path,
                        teacher_config,
                        inputs,
                        overrides,
                        steps,
                        seed,
                    )
                )
        try:
            engine = importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            engine = None
        result = dict(
            python=platform.python_version(),
            torch=torch.__version__,
            transformers=importlib.metadata.version("transformers"),
            cuda_available=torch.cuda.is_available(),
            vllm_version=engine,
            gpu_inference="not_tested",
            npu_inference="not_tested",
            speculators_imports=[
                name for name in sys.modules if name.split(".")[0] == "speculators"
            ],
            cases=cases,
        )
        if result["speculators_imports"]:
            raise AssertionError("External dependency was imported")
        write_json(out / "summary.json", result)
        return result
    finally:
        sys.meta_path.remove(guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    run(args.out, args.steps, args.seed)
    print(args.out / "summary.json")


if __name__ == "__main__":
    main()
