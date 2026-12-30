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
"""Check the synchronous DSpine rollout contract before allocating Ray actors."""

from __future__ import annotations

import os
from collections.abc import Mapping
from importlib import metadata, util
from importlib.machinery import PathFinder
from typing import Any

from packaging.version import InvalidVersion, Version

SHM_TIMEOUT_S = 300
_SHM_ENV = "VERL_SPECO_VLLM_DRAFT_UPDATE_USE_SHM"


def validate_dspine_runtime(*, online: bool) -> None:
    """Check the driver's runtime without importing the NPU plugin before Ray."""
    if online:
        # The older verl server branch can abort requests but cannot close
        # admission while weights are being replaced.
        try:
            installed = Version(metadata.version("vllm"))
        except (metadata.PackageNotFoundError, InvalidVersion) as exc:
            raise RuntimeError(
                "Online DSpine requires identifiable vLLM >= 0.12.0 for pause/resume"
            ) from exc
        if installed < Version("0.12.0"):
            raise ValueError(
                f"Online DSpine requires vLLM >= 0.12.0 for pause/resume, got {installed}"
            )
    spec = util.find_spec("vllm_ascend")
    roots = (spec.submodule_search_locations if spec else None) or ()
    for package, module in (("models", "dspine"), ("spec_decode", "dspine_proposer")):
        name = f"vllm_ascend.{package}.{module}"
        paths = [os.path.join(root, package) for root in roots]
        if not paths or PathFinder.find_spec(name, paths) is None:
            raise RuntimeError(f"DSpine requires the Ascend MRV1 adapter module {name}")


def _lookup(config: Any, path: str, default: Any = None) -> Any:
    value = config
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value.get(key)
    return value


def _require_section(config: Any, path: str) -> Mapping[str, Any]:
    """Report a missing or malformed config section before starting Ray."""
    section = _lookup(config, path)
    if not isinstance(section, Mapping):
        raise ValueError(f"DSpine requires a mapping at {path}")
    return section


def _require_value(path: str, value: Any, expected: Any) -> None:
    # In Python True == 1 == 1.0. These are distinct Hydra settings.
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"DSpine requires {path}={expected!r}, got {value!r}")


def _require_feedback_off(training: Mapping[str, Any]) -> None:
    """Use the shared resolver when available, including its alias checks."""
    try:
        from verl_speco.rollout_feedback_config import resolve_rollout_feedback_config
    except ModuleNotFoundError as exc:
        if exc.name != "verl_speco.rollout_feedback_config":
            raise
        # Older SpeCo versions expose only the two legacy switches.
        for name in ("drafter_opd", "specopd"):
            enabled = training.get(name, {}).get("enable")
            if enabled is not None:
                _require_value(f"training.{name}.enable", enabled, False)
        if training.get("rollout_feedback") is None:
            return
        mode = _require_section(training, "rollout_feedback").get("mode")
        if mode is None or mode is False or str(mode).strip().lower() == "off":
            return
    else:
        feedback = resolve_rollout_feedback_config(training)
        if not feedback.enabled:
            return
        mode = feedback.mode
    raise ValueError(
        f"Online DSpine requires training.rollout_feedback.mode=off, got {mode!r}"
    )


def validate_dspine_grpo(config: Any, *, v1_only: bool = False) -> None:
    """Keep unsupported capture and publication paths out of an online run."""
    actor_ref = _require_section(config, "actor_rollout_ref")
    rollout = _require_section(config, "actor_rollout_ref.rollout")
    draft_path = "actor_rollout_ref.rollout.drafter"
    drafter = _require_section(config, draft_path)
    trainer = _require_section(config, "trainer")
    if v1_only or trainer.get("use_v1", False) is not False:
        raise ValueError(
            "DSpine GRPO requires the legacy verl trainer (trainer.use_v1=false)"
        )
    if (
        rollout.get("name") != "vllm"
        or actor_ref.get("hybrid_engine", True) is not True
    ):
        raise ValueError("DSpine GRPO requires colocated vLLM rollout")
    if _require_section(config, "algorithm").get("adv_estimator") != "grpo":
        raise ValueError(
            "DSpine rollout currently supports algorithm.adv_estimator=grpo"
        )
    _require_value(
        "rollout.tensor_model_parallel_size",
        rollout.get("tensor_model_parallel_size"),
        1,
    )
    _require_value("rollout.enforce_eager", rollout.get("enforce_eager"), True)
    _require_value("trainer.nnodes", trainer.get("nnodes", 1), 1)
    _require_value("drafter.enable", drafter.get("enable"), True)
    online = drafter.get("enable_drafter_training")
    if type(online) is not bool:
        raise ValueError("DSpine requires a boolean enable_drafter_training")
    spec = _require_section(config, f"{draft_path}.rollout")
    for key, required_width in (
        ("spec_steps", 1),
        ("spec_topk", 1),
        ("spec_verify_tokens", 15),
    ):
        _require_value(f"drafter.rollout.{key}", spec.get(key), required_width)

    model = _require_section(config, "actor_rollout_ref.model")
    lora = model.get("lora") or {}
    if not isinstance(lora, Mapping):
        raise ValueError("DSpine requires a mapping at actor_rollout_ref.model.lora")
    if model.get("lora_rank") or lora.get("rank") or model.get("lora_adapter_path"):
        raise ValueError("DSpine rollout requires a full actor without LoRA")
    t = (
        _require_section(config, f"{draft_path}.training")
        if online or "training" in drafter
        else {}
    )
    for name in ("drafter_opd", "specopd"):
        if name in t:
            _require_section(config, f"{draft_path}.training.{name}")
    if not online:
        for key, default in (
            ("collect_hidden_states_from_old_logprob", False),
            ("publish_interval_steps", 0),
        ):
            _require_value(f"training.{key}", t.get(key, default), default)
        return

    bypass = _lookup(config, "algorithm.rollout_correction.bypass_mode")
    if bypass is not None and bypass is not False:
        raise ValueError(
            "Online DSpine requires algorithm.rollout_correction.bypass_mode=false "
            "to collect hidden states during the old-logprob forward"
        )
    actor = _require_section(config, "actor_rollout_ref.actor")
    _require_value("actor.strategy", actor.get("strategy"), "fsdp2")
    runtime = _require_section(config, "speco.runtime")
    _require_value(
        "speco.runtime.weight_update_mode", runtime.get("weight_update_mode"), "compat"
    )
    _require_feedback_off(t)
    _require_value(
        "training.dspine_bridge_only", t.get("dspine_bridge_only", False), False
    )
    _require_value("trainer.resume_mode", trainer.get("resume_mode"), "disable")
    # Both the driver and the Ray runtime can override draft_update_use_shm.
    for forced in (
        os.getenv(_SHM_ENV),
        _lookup(config, f"ray_kwargs.ray_init.runtime_env.env_vars.{_SHM_ENV}"),
    ):
        if forced is not None and str(forced).strip().lower() not in {
            "1",
            "true",
            "on",
            "yes",
            "y",
        }:
            raise ValueError(f"Online DSpine requires {_SHM_ENV} to be true or unset")
    timeout = t.get("draft_update_shm_ack_timeout_s")
    if timeout is not None and (
        type(timeout) is not int or not 1 <= timeout <= SHM_TIMEOUT_S
    ):
        raise ValueError(
            "DSpine requires training.draft_update_shm_ack_timeout_s "
            f"to be null or an integer in [1, {SHM_TIMEOUT_S}]"
        )
    _require_value(
        "training.gradient_accumulation_steps",
        t.get("gradient_accumulation_steps", 1),
        1,
    )
    # Each trigger can resample the same actor snapshot for several optimizer
    # steps. The teacher schedule counts optimizer steps across all triggers.
    for name in (
        "batch_size_per_gpu",
        "step",
        "training_interval_steps",
        "dspine_schedule_steps",
        "dflash_num_anchors",
    ):
        value = t.get(name)
        if type(value) is not int or value < 1:
            raise ValueError(
                f"DSpine co-training requires a positive integer training.{name}"
            )
    steps = trainer.get("total_training_steps")
    if steps is not None and (
        type(steps) is not int or steps < t["training_interval_steps"]
    ):
        raise ValueError(
            "DSpine requires trainer.total_training_steps >= training.training_interval_steps"
        )
    window = t.get("hidden_state_window_tokens_per_sample")
    if window is None:
        window = t.get("hidden_state_window_min_rows", 64)
    if type(window) is not int or window < 1:
        raise ValueError("Online DSpine requires a positive integer capture window")
    chunk = t.get("dspine_anchor_chunk")
    if chunk is not None and (
        type(chunk) is not int or (chunk != 0 and chunk < t["dflash_num_anchors"])
    ):
        raise ValueError(
            "DSpine requires one decoder forward per rank. Set "
            "dspine_anchor_chunk=null, 0 or >= dflash_num_anchors."
        )
    # A window, its embedding and its output projection must all come from
    # the same actor step. Deferred work can cross an actor update.
    expected = {
        "mode": "online",
        "resume_trainer_state_from_checkpoint": False,
        "fsdp_shard_size": -1,
        "dspine_allow_legacy_features": False,
        "dflash_block_size": 16,
        "dflash_loss_mode": "full_vocab",
        "adaptive_schedule.enable": False,
        "publish_dtype": "bf16",
        "publish_param_name_patterns": None,
        "strategy": "fsdp2",
        "scheduler.execution.strategy": "sync",
        "collect_hidden_states_from_old_logprob": True,
        "old_logprob_hidden_capture_impl": "forward_hook",
        "collect_hidden_states_from_vllm": False,
        "collect_hidden_states_from_sgl": False,
        "collect_hidden_states_from_rollout": False,
        "use_data_buffer": False,
        "use_logits": False,
        "packing.enable": False,
        "target_lm_head_row_restricted_sync": False,
        "collect_interval_steps": t["training_interval_steps"],
        "publish_interval_steps": 1,
        "publish_async": False,
        "publish_trainable_only_export": False,
        "draft_update_use_shm": True,
        "draft_update_pause_generation": True,
        "draft_update_flush_before": True,
        "draft_update_flush_after": True,
    }
    for path, required in expected.items():
        value = _lookup(t, path)
        if path == "strategy" and value is None:
            value = actor["strategy"]
        _require_value(f"training.{path}", value, required)


def build_dspine_spec(drafter, rollout, path, *, checkpoint, use_v2):
    """Constrain launch to the Ascend eager proposer and full-snapshot receiver."""
    if not isinstance(checkpoint, dict):
        raise ValueError("DSpine config.json must be a JSON object.")
    block = checkpoint.get("block_size")
    bridge = _lookup(checkpoint, "dflash_config.selected_prefix_code_bridge")
    weights_path = os.path.join(path, "model.safetensors")
    if (
        checkpoint.get("architectures") != ["DSpineDraftModel"]
        or type(block) is not int
        or block != 16
        or not isinstance(bridge, dict)
        or not bridge
        or not os.path.isfile(weights_path)
        or os.path.getsize(weights_path) == 0
    ):
        raise ValueError(
            "DSpine requires a local b16 DSpineDraftModel checkpoint with a bridge and nonempty model.safetensors."
        )
    width = _lookup(drafter, "rollout.spec_verify_tokens")
    if type(width) is not int or width != block - 1:
        raise ValueError(
            f"DSpine requires spec_verify_tokens={block - 1} (block_size minus the anchor)."
        )
    options = drafter.get("vllm") or {}
    tp = options.get("draft_tensor_parallel_size")
    eager = options.get("enforce_eager")
    if (
        options.get("draft_sample_method", "greedy") != "greedy"
        or options.get("speculative_config_overrides")
        or (tp is not None and (type(tp) is not int or tp != 1))
        or options.get("max_model_len") is not None
        or (eager is not None and eager is not True)
    ):
        raise ValueError(
            "DSpine requires greedy proposals, eager TP=1 and the built-in verification configuration."
        )
    if use_v2:
        raise ValueError("This Ascend DSpine receiver requires model runner V1.")
    training = drafter.get("training") or {}
    if _lookup(training, "scheduler.execution.strategy", "sync") != "sync":
        raise ValueError("DSpine requires synchronous rollout scheduling.")
    if drafter.get("enable_drafter_training"):
        if training.get("publish_async") or training.get(
            "publish_trainable_only_export"
        ):
            raise ValueError("DSpine requires synchronous full-checkpoint publication.")
        if not training.get("collect_hidden_states_from_old_logprob"):
            raise ValueError(
                "DSpine requires collect_hidden_states_from_old_logprob=true."
            )
    if rollout is not None:
        required = {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "data_parallel_size": 1,
            "dtype": "bfloat16",
            "quantization": None,
            "enforce_eager": True,
            "load_format": "auto",
            "free_cache_engine": False,
            "enable_sleep_mode": False,
            "enable_prefix_caching": False,
        }
        engine = _lookup(rollout, "engine_kwargs.vllm") or {}

        for key, expected in required.items():
            engine_key = key.replace("_model_parallel_size", "_parallel_size")
            _require_value(key, rollout.get(key), expected)
            _require_value(
                f"{key} (engine_kwargs.vllm.{engine_key})",
                engine.get(engine_key, expected),
                expected,
            )
        if _lookup(rollout, "mtp.enable") and _lookup(rollout, "mtp.enable_rollout"):
            raise ValueError("Disable MTP when selecting DSpine.")
    return {
        "method": "dflash",
        "model": path,
        "num_speculative_tokens": width,
        "draft_sample_method": "greedy",
    }
