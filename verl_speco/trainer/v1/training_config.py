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

"""Configuration checks shared by the driver and V1 trainers."""


def rollout_reference_enabled(training) -> bool:
    """Reference transport applies only to vLLM rollout collection."""
    return bool(
        training.get("collect_hidden_states_from_vllm", False)
        and training.get("vllm_capture_reference", False)
    )


def validate_v1_training_config(config) -> None:
    drafter = config.actor_rollout_ref.rollout.get("drafter", {}) or {}
    training = drafter.get("training", {}) or {}
    if not bool(drafter.get("enable", False)) or not bool(
        drafter.get("enable_drafter_training", False)
    ):
        return
    if str(config.actor_rollout_ref.rollout.get("name", "")).lower() != "vllm":
        raise ValueError(
            "Phase-1 V1 online SPECO training supports rollout.name=vllm only"
        )
    from verl_speco.integration.oldlogprob_layer_ids import (
        uses_dflash_tv,
        validate_online_accumulation,
    )
    from verl_speco.trainer.scheduler import DrafterScheduleConfig

    validate_online_accumulation(drafter)

    strategy = DrafterScheduleConfig.from_mapping(training).execution_strategy.value
    bubble = strategy == "rollout_idle_worker"
    mode = str(config.trainer.v1.get("trainer_mode", "sync"))
    idle = (training.get("scheduler", {}) or {}).get("idle_worker", {}) or {}
    if bubble and idle.get("v1_head_preparation_enable", False):
        raise ValueError(
            "v1_head_preparation_enable is no longer supported; remove the "
            "override or set it to false. Quota heads are prepared by training preflight."
        )
    if bubble and mode != "sync":
        raise ValueError(
            "V1 Bubble Time supports only trainer_mode=sync; "
            "disable rollout_idle_worker for async training"
        )
    if bubble and str(training.get("mode", "online")).strip().lower() == "collect_only":
        raise ValueError(
            "V1 Bubble Time does not support training.mode=collect_only; "
            "use online training or disable rollout_idle_worker"
        )
    if bubble and not bool(training.get("save_full_drafter_checkpoint", True)):
        raise ValueError(
            "V1 Bubble Time requires save_full_drafter_checkpoint=true "
            "to restore drafter weights and state from a joint checkpoint"
        )
    local_updates = int(
        (config.trainer.v1.get(mode, {}) or {}).get("parameter_sync_step", 1)
    )
    if bubble and local_updates > 1:
        # Sync updates pi after each local batch.
        # A global-step head key would alias distinct policy snapshots.
        raise ValueError(
            f"V1 Bubble {mode} requires parameter_sync_step=1: multiple local "
            "actor updates would mix policy/head snapshots under one quota "
            "version"
        )
    rollout_capture = bool(training.get("collect_hidden_states_from_vllm", False))
    if training.get("vllm_capture_reference", False) and not rollout_capture:
        raise ValueError("Reference capture requires vLLM hidden collection")
    if rollout_reference_enabled(training):
        from verl_speco.specopd_config import spec_opd_enabled
        from verl_speco.trainer.scheduler import DrafterScheduler

        if spec_opd_enabled(training):
            raise ValueError(
                "V1 SpecOPD does not support vLLM rollout reference capture"
            )

        DrafterScheduler.reference_collection_boundary(training)
    if rollout_capture:
        if any(
            float(training.get(key, 0) or 0) > 0
            for key in ("dspark_hard_candidate_ratio", "dspark_hard_sample_ratio")
        ):
            raise ValueError(
                "V1 vLLM rollout capture does not support DSpark hard sampling. "
                "Set both hard sampling ratios to zero or use Actor hidden collection."
            )
        if mode != "sync" and local_updates != 1:
            raise ValueError("Async rollout capture requires parameter_sync_step=1")
        if bool(training.get("collect_hidden_states_from_old_logprob", False)):
            raise ValueError("V1 rollout and actor hidden collection must be exclusive")
    if (
        local_updates != 1
        and strategy == "sync"
        and training.get("collect_hidden_states_from_old_logprob", False)
        and str(training.get("mode") or "online").strip().lower() == "online"
        and uses_dflash_tv(drafter.get("speculative_algorithm"), training)
    ):
        # One global step has one exported head. Local actor updates can
        # change it between old-logprob capture and TV reconstruction.
        raise ValueError(
            f"V1 synchronous old-logprob TV training requires trainer.v1.{mode}.parameter_sync_step=1 "
            "to keep the target head aligned with the collected hidden states"
        )
    if bool(training.get("collect_hidden_states_from_sgl", False)):
        raise ValueError(
            "verl V1 online SPECO training currently requires "
            "collect_hidden_states_from_sgl=false; use old-logprob collection"
        )
    ascend_rollout_capture = bool(
        training.get("collect_hidden_states_from_rollout", False)
    )
    if ascend_rollout_capture:
        import os

        rollout = config.actor_rollout_ref.rollout
        from verl_speco.trainer.v1.rollout_hidden_sample import WINDOW_QUOTA_PER_REPLICA

        batch_size = int(training.get("batch_size_per_gpu", 1))
        if batch_size > WINDOW_QUOTA_PER_REPLICA:
            raise ValueError(
                f"Ascend rollout windows got training.batch_size_per_gpu={batch_size}, "
                f"which exceeds the per-replica window quota of {WINDOW_QUOTA_PER_REPLICA}"
            )
        actor = config.actor_rollout_ref.actor
        correction = config.algorithm.get("rollout_correction", {}) or {}
        if (training.get("packing") or {}).get("enable", False):
            raise ValueError(
                "Ascend rollout windows require training.packing.enable=false"
            )
        if os.getenv("SPECO_VLLM_ACCEPTANCE_SHM_DIR") and not training.get(
            "rollout_hidden_node_local", False
        ):
            raise ValueError(
                "SPECO_VLLM_ACCEPTANCE_SHM_DIR requires rollout_hidden_node_local=true"
            )
        if (
            str(drafter.get("speculative_algorithm", "")).upper() != "DSPARK"
            or mode != "colocate_async"
            or bubble
            or local_updates != 1
            or not rollout.get("calculate_log_probs", False)
            or not training.get("use_data_buffer", False)
            or int(training.get("sample_last_n_steps", 0)) != 1
            or int(training.get("collect_interval_steps", 0)) != 1
            or int(training.get("training_interval_steps", 0)) != 2
            or int(training.get("hidden_state_window_tokens_per_sample", 0)) != 2144
            or int(training.get("dspark_block_size", 0)) != 16
            or training.get("use_logits", False)
            or training.get("collect_hidden_states_from_old_logprob", False)
            or rollout_capture
            or correction.get("bypass_mode", False)
            or (actor.get("policy_loss", {}) or {}).get("loss_mode") != "vanilla"
            or not os.getenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR")
        ):
            raise ValueError(
                "Ascend rolling hidden windows require the Uni-Agent DSpark "
                "colocate_async recipe with 2144 rows, block size 16, "
                "collect interval 1, train interval 2, last_n=1, and a capture spool"
            )
    if (
        not ascend_rollout_capture
        and not rollout_capture
        and not bool(training.get("collect_hidden_states_from_old_logprob", False))
    ):
        raise ValueError(
            "verl V1 online SPECO training requires "
            "training.collect_hidden_states_from_old_logprob=true"
        )
    rollout_correction = config.algorithm.get("rollout_correction", None)
    if rollout_correction and bool(rollout_correction.get("bypass_mode", False)):
        raise ValueError(
            "Phase-1 V1 online SPECO training is incompatible with "
            "algorithm.rollout_correction.bypass_mode=true because hidden "
            "states must be collected from actor old-logprob inference"
        )
    freeze = training.get("drafter_convergence_freeze", {}) or {}
    if (
        not bubble
        and freeze.get("enabled", False)
        and str(config.trainer.v1.get("trainer_mode", "sync"))
        not in {"sync", "colocate_async"}
    ):
        raise ValueError(
            "V1 marginal-utility freeze requires sync or colocate_async for fixed-target paired probes"
        )
