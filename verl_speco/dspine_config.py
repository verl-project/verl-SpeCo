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

from collections.abc import Mapping
from typing import Any


def _lookup(config: Any, path: str) -> Any:
    value = config
    for key in path.split("."):
        if not isinstance(value, Mapping):
            return None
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
    if not online:
        return

    actor = _require_section(config, "actor_rollout_ref.actor")
    _require_value("actor.strategy", actor.get("strategy"), "fsdp2")
    runtime = _require_section(config, "speco.runtime")
    _require_value(
        "speco.runtime.weight_update_mode", runtime.get("weight_update_mode"), "compat"
    )
    t = _require_section(config, f"{draft_path}.training")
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
        "fsdp_shard_size": -1,
        "dspine_bridge_only": False,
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
        "specopd.enable": False,
        "drafter_opd.enable": False,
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
