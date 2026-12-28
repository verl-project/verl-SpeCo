# Copyright 2026 The verl-SpeCo contributors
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
"""Build matched DAPO-Math GRPO runs for Qwen3-8B on four Ascend NPUs.

See docs/cookbook/dspine-cotrain.md for the external runtime requirements.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

ARMS = ("target", "fixed", "cotrain", "dflash")
ROLLOUT = "actor_rollout_ref.rollout"
DRAFTER = f"{ROLLOUT}.drafter"
TRAINING = f"{DRAFTER}.training"
# RL steps, capture window, anchor cap and update interval. The two
# short checks exercise publication and a subsequent rollout.
PROFILES = {
    "smoke128": (2, 128, 8, 1),
    "smoke512": (2, 512, 32, 1),
    "long": (100, 512, 32, 5),
    "week20-smoke128": (2, 128, 8, 1),
    "week20-smoke512": (2, 512, 32, 1),
    "week20": (20, 512, 32, 5),
}


def arguments(
    arm,
    *,
    model,
    draft,
    train,
    test,
    output,
    profile="short",
    steps=None,
    prompts=None,
    samples=None,
    prompt_length=None,
    response_length=None,
    max_seqs=4,
    memory=0.40,
    seed=42,
    save=True,
):
    """Return shared settings separately so the comparison can audit them."""
    if profile not in ("short", *PROFILES):
        raise ValueError(f"Unknown DSpine profile: {profile}")
    long_context = profile in PROFILES
    if long_context:
        count, window, anchors, interval = PROFILES[profile]
        reduced = profile.startswith("week20")
        prompt_batch = 32
        horizon = 80 if reduced else 400
        if arm == "dflash":
            raise ValueError("Long-context profiles support cotrain, fixed and target")
        if any(
            given is not None and (type(given) is not int or given != value)
            for given, value in zip(
                (steps, prompts, samples, prompt_length, response_length),
                (count, prompt_batch, 5, 512, 8192),
                strict=True,
            )
        ):
            raise ValueError(f"Conflicting budget for the {profile} profile")
        steps, prompts, samples, prompt_length, response_length = (
            count,
            prompt_batch,
            5,
            512,
            8192,
        )
        save = save and count > 2
    else:
        steps = 20 if steps is None else steps
        prompts = 32 if prompts is None else prompts
        samples = 4 if samples is None else samples
        prompt_length = 1024 if prompt_length is None else prompt_length
        response_length = 4096 if response_length is None else response_length
        window, anchors, interval = 32, 2, 1
    if arm not in ARMS or (arm != "target" and not draft):
        raise ValueError(
            "Choose an arm and supply its draft checkpoint for speculative rollout"
        )
    if any(
        type(n) is not int
        for n in (
            steps,
            prompts,
            samples,
            prompt_length,
            response_length,
            max_seqs,
            seed,
        )
    ):
        raise ValueError(
            "Steps, batch sizes, token limits, concurrency and seed must be integers"
        )
    if prompts <= 0 or prompts % 4 or samples < 2 or steps < 1:
        raise ValueError(
            "Use positive steps, a multiple of four prompts and at least two samples per prompt"
        )
    if min(prompt_length, response_length, max_seqs) <= 0 or not 0 < memory < 1:
        raise ValueError("Invalid rollout budget")
    a, r, d, t = "actor_rollout_ref.actor", ROLLOUT, DRAFTER, TRAINING
    context = prompt_length + response_length
    micro = 10 if long_context else 1
    save_freq = 20 if long_context else steps
    test_freq = {"long": 20, "week20": 5}.get(profile, -1)
    common = [
        "algorithm.adv_estimator=grpo",
        "algorithm.use_kl_in_reward=false",
        "trainer.use_v1=false",
        "transfer_queue.enable=false",
        f"data.train_files={json.dumps(str(train))}",
        f"data.val_files={json.dumps(str(test))}",
        f"data.train_batch_size={prompts}",
        f"data.seed={seed}",
        "data.shuffle=true",
        f"data.max_prompt_length={prompt_length}",
        f"data.max_response_length={response_length}",
        "data.filter_overlong_prompts=true",
        "data.filter_overlong_prompts_workers=1",
        "data.dataloader_num_workers=0",
        "+data.apply_chat_template_kwargs.enable_thinking=false",
        f"actor_rollout_ref.model.path={json.dumps(str(model))}",
        "actor_rollout_ref.model.use_remove_padding=true",
        "actor_rollout_ref.model.enable_gradient_checkpointing=true",
        f"{a}.strategy=fsdp2",
        f"{a}.optim.lr=1e-6",
        f"{a}.data_loader_seed={seed}",
        f"{a}.ulysses_sequence_parallel_size=1",
        f"{a}.use_kl_loss={str(long_context).lower()}",
        f"{a}.ppo_mini_batch_size={16 if long_context else prompts}",
        f"{a}.ppo_micro_batch_size_per_gpu={micro}",
        f"{a}.fsdp_config.seed={seed}",
        f"{a}.fsdp_config.param_offload=true",
        f"{a}.fsdp_config.optimizer_offload=true",
        f"{a}.fsdp_config.offload_policy=true",
        f"{a}.optim.override_optimizer_config={{foreach:false}}",
        f"{a}.checkpoint.save_contents=[model]",
        f"{r}.name=vllm",
        f"{r}.tensor_model_parallel_size=1",
        f"{r}.dtype=bfloat16",
        f"{r}.load_format=auto",
        f"{r}.enforce_eager=true",
        f"{r}.free_cache_engine=false",
        f"++{r}.enable_sleep_mode=false",
        f"++{r}.engine_kwargs.vllm.block_size=128",
        f"{r}.disable_log_stats=false",
        f"{r}.enable_prefix_caching=false",
        f"{r}.n={samples}",
        f"{r}.do_sample=true",
        f"{r}.temperature=1.0",
        f"{r}.top_p=1.0",
        f"{r}.top_k=-1",
        f"{r}.log_prob_micro_batch_size_per_gpu={micro}",
        f"{r}.max_num_seqs={max_seqs}",
        f"{r}.max_model_len={context}",
        f"{r}.max_num_batched_tokens={16384 if long_context else max(context, 16 * max_seqs)}",
        f"{r}.gpu_memory_utilization={memory}",
        f"{r}.checkpoint_engine.update_weights_bucket_megabytes=2500",
        f"{r}.val_kwargs.n=1",
        f"{r}.val_kwargs.do_sample=false",
        f"{r}.val_kwargs.temperature=0.0",
        "trainer.project_name=dspine_grpo",
        "trainer.nnodes=1",
        "trainer.n_gpus_per_node=4",
        f"trainer.total_training_steps={steps}",
        'trainer.logger=["console"]',
        "trainer.val_before_train=false",
        "trainer.resume_mode=disable",
        f"trainer.save_freq={save_freq if save else -1}",
        f"trainer.test_freq={test_freq}",
    ]
    if long_context:
        ref = "actor_rollout_ref.ref"
        common += [
            "data.truncation=error",
            f"{a}.kl_loss_coef=0.001",
            f"{a}.kl_loss_type=low_var_kl",
            f"{a}.entropy_coeff=0",
            f"{a}.calculate_entropy=false",
            f"{a}.use_dynamic_bsz=true",
            f"{a}.ppo_max_token_len_per_gpu={context}",
            f"{r}.enable_chunked_prefill=true",
            f"{r}.log_prob_use_dynamic_bsz=true",
            f"{r}.log_prob_max_token_len_per_gpu={context}",
            f"{ref}.ulysses_sequence_parallel_size=1",
            f"{ref}.log_prob_use_dynamic_bsz=true",
            f"{ref}.log_prob_micro_batch_size_per_gpu={micro}",
            f"{ref}.log_prob_max_token_len_per_gpu={context}",
            f"{ref}.fsdp_config.param_offload=true",
            "trainer.critic_warmup=0",
            "trainer.total_epochs=6",
        ]
    run = [
        f"trainer.experiment_name={arm}",
        f"trainer.default_local_dir={json.dumps(str(Path(output) / 'actor-checkpoints'))}",
    ]
    if arm == "target":
        return common, run + [f"{d}.enable=false", f"{d}.enable_drafter_training=false"]
    algorithm = "DFLASH" if arm == "dflash" else "DSPINE"
    run += [
        "speco.runtime.weight_update_mode=compat",
        f"{d}.enable=true",
        f"{d}.model_path={json.dumps(str(draft))}",
        f"{d}.speculative_algorithm={algorithm}",
        f"{d}.rollout.spec_steps=1",
        f"{d}.rollout.spec_topk=1",
        # Ascend's vLLM counts only draft positions. The b16 block also
        # includes one known anchor, which SGLang counts in its width.
        f"{d}.rollout.spec_verify_tokens=15",
    ]
    if arm == "fixed":
        return common, run + [f"{d}.enable_drafter_training=false"]
    run += [
        f"{d}.enable_drafter_training=true",
        f"{d}.checkpoint_path={json.dumps(str(Path(output) / 'draft-checkpoints'))}",
        f"{t}.mode=online",
        f"{t}.scheduler.execution.strategy=sync",
        f"{t}.collect_hidden_states_from_sgl=false",
        f"{t}.collect_hidden_states_from_vllm=false",
        f"{t}.collect_hidden_states_from_rollout=false",
        f"{t}.collect_hidden_states_from_old_logprob=true",
        f"{t}.old_logprob_hidden_capture_impl=forward_hook",
        f"{t}.use_logits=false",
        f"{t}.packing.enable=false",
        f"{t}.use_data_buffer=false",
        f"{t}.target_lm_head_row_restricted_sync=false",
        f"{t}.collect_interval_steps={interval}",
        f"{t}.training_interval_steps={interval}",
        f"{t}.step={20 if long_context else 1}",
        f"{t}.publish_interval_steps=1",
        f"{t}.publish_async=false",
        f"{t}.publish_trainable_only_export=false",
        f"{t}.publish_dtype=bf16",
        f"{t}.draft_update_use_shm=true",
        f"{t}.draft_update_pause_generation=true",
        f"{t}.draft_update_flush_before=true",
        f"{t}.draft_update_flush_after=true",
        f"{t}.draft_update_weights_bucket_megabytes=512",
        f"{t}.max_collect_samples_per_step_per_replica=16",
        f"{t}.hidden_state_window_tokens_per_sample={window}",
        f"{t}.hidden_state_window_min_rows={window}",
        f"{t}.batch_size_per_gpu={4 if long_context else 1}",
        f"{t}.lr={'1e-5' if long_context else '1e-6'}",
        f"{t}.lr_warmup_steps=0",
        f"{t}.dflash_block_size=16",
        f"{t}.dflash_num_anchors={anchors}",
        f"{t}.strategy=fsdp2",
        f"{t}.fsdp_shard_size=-1",
        f"{t}.is_offload_param=true",
        f"{t}.is_offload_optimizer=true",
    ]
    if long_context:
        run += [
            f"{t}.dflash_max_window={window}",
            f"{t}.dflash_hard_sample_ratio=0.3",
            f"{t}.dspine_anchor_chunk=0",
        ]
    if arm == "cotrain":
        run += [
            # Start from draft weights only, even with a training checkpoint.
            # trainer.resume_mode controls the actor independently.
            f"{t}.resume_trainer_state_from_checkpoint=false",
            # Count draft optimizer steps. Both checks use the full schedule.
            f"{t}.dspine_schedule_steps={horizon if long_context else 200}",
            f"{t}.dflash_loss_mode=full_vocab",
            f"{t}.dflash_loss_decay_gamma=7.0",
            f"{t}.dspine_projection_chunk_size=16",
            f"{t}.dspine_bridge_only=false",
        ]
    else:
        run += [f"{t}.dflash_loss_mode=restricted_ce"]
    return common, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    for key in ("model", "draft", "train", "test", "output"):
        parser.add_argument("--" + key, type=Path, required=key != "draft")
    parser.add_argument("--profile", choices=("short", *PROFILES), default="short")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--prompt-length", type=int)
    parser.add_argument("--response-length", type=int)
    parser.add_argument("--max-seqs", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    opts = vars(parser.parse_args())
    dry = opts.pop("dry_run")
    opts["save"] = not opts.pop("no_save")
    common, specific = arguments(**opts)
    command = [sys.executable, "-m", "verl_speco.main", *common, *specific]
    print(shlex.join(command), flush=True)
    if not dry:
        root = str(Path(__file__).resolve().parents[2])
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, (root, os.environ.get("PYTHONPATH")))
        )
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        os.execv(command[0], command)


if __name__ == "__main__":
    main()
