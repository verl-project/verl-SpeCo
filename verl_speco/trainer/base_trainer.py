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
import logging
import json
import math
import os
import glob
import time
import asyncio
import random
import fnmatch
import shutil
from uuid import uuid4
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Any, Callable, TYPE_CHECKING, cast
from omegaconf import open_dict
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.nn import SmoothL1Loss
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl.utils.device import get_device_id, get_device_name, get_torch_device
from verl_speco.trainer.data_buffer import DataBuffer, dspark_history_window
from verl.utils.fsdp_utils import (
    get_fsdp_full_state_dict,
    get_fsdp_wrap_policy,
    apply_fsdp2,
    fsdp2_load_full_state_dict,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    MixedPrecisionPolicy,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.utils.ulysses import (
    get_ulysses_sequence_parallel_group,
    set_ulysses_sequence_parallel_group,
)
from verl_speco.trainer.checkpoint import release_checkpoint_host_memory
from verl_speco.utils.device import current_stream_sync, is_accelerator_device
from verl_speco.trainer.feature_store import DraftFeatureSample
from verl_speco.trainer.standalone_resume import parse_bool_setting
from verl_speco.integration.oldlogprob_layer_ids import (
    resolve_drafter_hidden_states_layout,
)

from verl_speco.integration.verify_trace import TRACE_KEY

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

device_name = get_device_name()

_VAT_METRIC_KEYS = (
    "kd_loss",
    "accept_loss",
    "self_cov_loss",
    "ce_loss",
    "mean_accepted",
    "sim_vs_obs_visible_accept_gap",
)
_OPD_METRIC_KEYS = ("loss", "trace_blocks", "random_blocks", "visible_tokens")

_ALIGNMENT_DEBUG_ENV = "VERL_DRAFTER_ALIGNMENT_DEBUG"
_ALIGNMENT_DEBUG_EVERY_N_STEPS_ENV = "VERL_DRAFTER_ALIGNMENT_DEBUG_EVERY_N_STEPS"
_ALIGNMENT_DEBUG_MAX_SAMPLES_ENV = "VERL_DRAFTER_ALIGNMENT_DEBUG_MAX_SAMPLES_PER_STEP"
_ALIGNMENT_DEBUG_TOKEN_WINDOW_ENV = "VERL_DRAFTER_ALIGNMENT_DEBUG_TOKEN_WINDOW"
_ALIGNMENT_DEBUG_RANKS_ENV = "VERL_DRAFTER_ALIGNMENT_DEBUG_RANKS"
_LAST_HIDDEN_LOGPROB_CHECK_ENV = "VERL_DRAFTER_LAST_HIDDEN_LOGPROB_CHECK"


class DSparkHistoryVersionError(RuntimeError):
    """A buffered sample cannot be paired with its captured teacher head."""


def _training_sample_uid(source_item: dict[str, Any]) -> str:
    """Keep sample identity stable across draws and independent of object lifetime."""
    sample_uid = source_item.get("_speco_sample_uid")
    if sample_uid is None:
        sample_uid = uuid4().hex
        source_item["_speco_sample_uid"] = sample_uid
    return str(sample_uid)


def _env_flag_enabled(name: str, default: bool = False) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on", "y"}:
        return True
    if normalized in {"0", "false", "no", "off", "n"}:
        return False
    return default


def _env_int(name: str, default: int, minimum: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


def alignment_debug_enabled() -> bool:
    return _env_flag_enabled(_ALIGNMENT_DEBUG_ENV, default=False)


def last_hidden_logprob_check_enabled() -> bool:
    return _env_flag_enabled(_LAST_HIDDEN_LOGPROB_CHECK_ENV, default=False)


def alignment_debug_every_n_steps() -> int:
    return _env_int(_ALIGNMENT_DEBUG_EVERY_N_STEPS_ENV, default=50, minimum=1)


def alignment_debug_max_samples_per_step() -> int:
    return _env_int(_ALIGNMENT_DEBUG_MAX_SAMPLES_ENV, default=2, minimum=1)


def alignment_debug_token_window() -> int:
    return _env_int(_ALIGNMENT_DEBUG_TOKEN_WINDOW_ENV, default=3, minimum=1)


def alignment_debug_rank_selected(rank: int | None) -> bool:
    raw_value = os.getenv(_ALIGNMENT_DEBUG_RANKS_ENV, "0").strip().lower()
    if raw_value in {"*", "all"}:
        return True
    if rank is None:
        return False

    try:
        rank_int = int(rank)
    except (TypeError, ValueError):
        return False

    for item in raw_value.replace(",", " ").split():
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            try:
                if int(start) <= rank_int <= int(end):
                    return True
            except ValueError:
                continue
        else:
            try:
                if int(item) == rank_int:
                    return True
            except ValueError:
                continue
    return False


def is_ddp_wrapped(model) -> bool:
    return isinstance(model, torch.nn.parallel.DistributedDataParallel)


def resolve_drafter_strategy(config) -> str:
    """Drafter parallelism strategy from an ``actor_rollout_ref`` config.

    Prefers the drafter-specific ``rollout.drafter.training.strategy`` so the
    drafter can use DDP while the main actor keeps a backend upstream supports
    (fsdp/fsdp2/megatron/veomni). Falls back to ``actor.strategy`` when the
    drafter setting is null.
    """
    training = None
    rollout = getattr(config, "rollout", None)
    if rollout is not None:
        drafter = getattr(rollout, "drafter", None)
        if drafter is not None:
            training = getattr(drafter, "training", None)
    strategy = (
        training.get("strategy")
        if training is not None and hasattr(training, "get")
        else None
    )
    if not strategy:
        actor = getattr(config, "actor", None)
        strategy = (
            actor.get("strategy")
            if actor is not None and hasattr(actor, "get")
            else None
        )
    return str(strategy or "").lower()


@torch.no_grad()
def _clip_dtensor_grad_norm_(
    parameters,
    max_norm: float,
    *,
    disjoint_plain_param_ids: set[int] | None = None,
    replicated_world_size: int = 1,
) -> torch.Tensor:
    """Clip EP/FSDP2 gradients with the true global norm, one coefficient.

    ``torch.nn.utils.clip_grad_norm_`` cannot handle the mixed DTensor
    placements an EP run produces (FSDP2-sharded non-experts + rank-disjoint
    expert slices), and a per-rank coefficient would scale the shared
    parameters inconsistently across ranks. This computes the true global norm
    and applies a single coefficient on every rank.

    Per-parameter contribution semantics:
    - DTensor grads: ``Replicate`` mesh dims are replicas (divide by their size
      before the all-reduce); sharded/other dims are disjoint contributions.
    - Plain-tensor grads (the EP+DDP path): params listed in
      ``disjoint_plain_param_ids`` are rank-disjoint (EP expert slices, summed
      as-is); every other plain param is a replica whose gradient
      ``sync_non_expert_grads`` has already world-averaged, so its squared sum
      is divided by ``replicated_world_size`` instead of being counted once per
      rank.
    """
    params = [p for p in parameters if p.grad is not None]
    local_total = None
    for param in params:
        grad = param.grad
        is_dtensor = hasattr(grad, "to_local")
        local_grad = grad.to_local() if is_dtensor else grad
        squared = local_grad.detach().float().pow(2).sum()

        if is_dtensor:
            # Replicated DTensor dimensions would otherwise be counted once per
            # rank by the all-reduce below. Sharded dims contain disjoint
            # elements.
            replication = 1
            placements = getattr(grad, "placements", ())
            mesh = getattr(grad, "device_mesh", None)
            if mesh is not None:
                from torch.distributed.tensor.placement_types import Replicate

                for dim, placement in enumerate(placements):
                    if isinstance(placement, Replicate):
                        replication *= int(mesh.size(dim))
        elif (
            disjoint_plain_param_ids is not None
            and id(param) not in disjoint_plain_param_ids
        ):
            # EP+DDP: already world-averaged replicated grad -- count it once.
            replication = max(1, int(replicated_world_size))
        else:
            # Plain rank-disjoint contribution (EP expert slice).
            replication = 1
        if replication > 1:
            squared = squared / replication
        local_total = squared if local_total is None else local_total + squared

    if local_total is None:
        # Nothing to clip: return a plain CPU scalar (no accelerator device is
        # required, unlike ``device=<current_device_idx>`` which fails on
        # CPU-only torch builds). The caller only inspects ``isfinite``.
        return torch.zeros(())
    if dist.is_initialized():
        dist.all_reduce(local_total, op=dist.ReduceOp.SUM)
    total_norm = local_total.sqrt()
    clip_coef = min(1.0, float(max_norm) / (float(total_norm.item()) + 1e-6))
    if clip_coef < 1.0:
        for param in params:
            param.grad.mul_(clip_coef)
    return total_norm


class _DrafterOptimizerState:
    """DCP Stateful adapter for FSDP1/FSDP2 optimizer state dicts."""

    def __init__(self, model, optimizer, process_group=None):
        self.model = model
        self.optimizer = optimizer
        self.process_group = process_group

    def _is_ddp(self) -> bool:
        return is_ddp_wrapped(self.model)

    @staticmethod
    def _options():
        from torch.distributed.checkpoint.state_dict import StateDictOptions

        return StateDictOptions(full_state_dict=False, cpu_offload=True)

    def state_dict(self):
        if self._is_ddp():
            # DDP keeps a full optimizer replica on every rank; the DCP
            # optimizer API is only defined for FSDP-wrapped models, so save
            # the plain state dict to stay checkpointable on every torch build.
            return self.optimizer.state_dict()
        if isinstance(self.model, FSDP) and self.process_group is not None:
            from torch.distributed.fsdp import (
                StateDictType,
                ShardedStateDictConfig,
                ShardedOptimStateDictConfig,
            )

            with FSDP.state_dict_type(
                self.model,
                StateDictType.SHARDED_STATE_DICT,
                ShardedStateDictConfig(offload_to_cpu=True),
                ShardedOptimStateDictConfig(offload_to_cpu=True),
            ):
                return FSDP.optim_state_dict(
                    self.model, self.optimizer, group=self.process_group
                )
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

        return get_optimizer_state_dict(
            self.model, self.optimizer, options=self._options()
        )

    def load_state_dict(self, state_dict):
        if self._is_ddp():
            self.optimizer.load_state_dict(state_dict)
            return
        if isinstance(self.model, FSDP) and self.process_group is not None:
            from torch.distributed.fsdp import (
                StateDictType,
                ShardedStateDictConfig,
                ShardedOptimStateDictConfig,
            )

            with FSDP.state_dict_type(
                self.model,
                StateDictType.SHARDED_STATE_DICT,
                ShardedStateDictConfig(offload_to_cpu=True),
                ShardedOptimStateDictConfig(offload_to_cpu=True),
            ):
                local_state = FSDP.optim_state_dict_to_load(
                    self.model, self.optimizer, state_dict, group=self.process_group
                )
                self.optimizer.load_state_dict(local_state)
            return
        from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict

        set_optimizer_state_dict(
            self.model,
            self.optimizer,
            state_dict,
            options=self._options(),
        )


def should_log_alignment(
    step: int | None,
    rank: int | None,
    sample_index: int | None = 0,
    *,
    force: bool = False,
) -> bool:
    if not alignment_debug_enabled() or not alignment_debug_rank_selected(rank):
        return False

    if force:
        return True

    if sample_index is not None:
        try:
            if int(sample_index) >= alignment_debug_max_samples_per_step():
                return False
        except (TypeError, ValueError):
            return False

    if step is None:
        return False

    try:
        step_int = int(step)
    except (TypeError, ValueError):
        return False
    return step_int % alignment_debug_every_n_steps() == 0


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)


def log_alignment_event(
    logger: logging.Logger, payload: dict[str, Any], level: int = logging.INFO
) -> None:
    if not alignment_debug_enabled():
        return
    logger.log(
        level,
        "DRAFTER_ALIGNMENT %s",
        json.dumps(
            _json_safe(payload),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ),
    )


def _tensor_shape(tensor: Optional[torch.Tensor]) -> list[int] | None:
    if torch.is_tensor(tensor):
        tensor = cast(torch.Tensor, tensor)
        return list(tensor.shape)
    return None


def _batch_item_int(value: Any, index: int = 0) -> int | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        flat = value.detach().view(-1).cpu()
        index = min(max(int(index), 0), flat.numel() - 1)
        return int(flat[index].item())
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        index = min(max(int(index), 0), len(value) - 1)
        value = value[index]
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _batch_item_float(value: Any, index: int = 0) -> float | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        flat = value.detach().view(-1).float().cpu()
        index = min(max(int(index), 0), flat.numel() - 1)
        return float(flat[index].item())
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        index = min(max(int(index), 0), len(value) - 1)
        value = value[index]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _batch_item_value(value: Any, index: int = 0) -> Any:
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        flat = value.detach().view(-1).cpu()
        index = min(max(int(index), 0), flat.numel() - 1)
        return flat[index].item()
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        index = min(max(int(index), 0), len(value) - 1)
        return value[index]
    return value


def _tensor_sum_int(tensor: torch.Tensor) -> int:
    return int(tensor.detach().float().sum().cpu().item())


def _tensor_scalar_int(tensor: torch.Tensor) -> int | None:
    if tensor.numel() == 0:
        return None
    return int(tensor.detach().view(-1)[0].cpu().item())


def _target_row_valid_mask(
    target_logprobs: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if target_logprobs is None or target_logprobs.numel() == 0:
        return None
    return torch.isfinite(target_logprobs[..., 0]).any(dim=-1) & (
        target_logprobs[..., 1] >= 0
    ).any(dim=-1)


def _target_top_ids(target_logprobs: torch.Tensor, row: int, limit: int) -> list[int]:
    if (
        target_logprobs is None
        or target_logprobs.numel() == 0
        or row >= target_logprobs.size(0)
    ):
        return []
    token_ids = target_logprobs[row, :, 1].detach().cpu()
    top_ids = []
    for token_id in token_ids[:limit].tolist():
        try:
            token_id_int = int(token_id)
        except (TypeError, ValueError):
            continue
        if token_id_int >= 0:
            top_ids.append(token_id_int)
    return top_ids


def _eagle_target_logprobs_train_start(source_item: dict) -> int:
    hidden_positions = source_item.get("hidden_positions")
    if isinstance(hidden_positions, torch.Tensor) and int(hidden_positions.numel()) > 0:
        feature_start = int(hidden_positions.reshape(-1)[0].item())
    else:
        feature_start = cast(Any, source_item.get("_verl_feature_start"))
    target_position_start = cast(Any, source_item.get("_verl_target_position_start"))
    try:
        return max(int(feature_start) + 1 - int(target_position_start), 0)
    except (TypeError, ValueError):
        # Legacy collected samples include an anchor target row at feature_start.
        return 1


def _first_index(mask: torch.Tensor) -> int | None:
    indices = torch.nonzero(mask, as_tuple=False).view(-1)
    if indices.numel() == 0:
        return None
    return int(indices[0].detach().cpu().item())


def _last_index(mask: torch.Tensor) -> int | None:
    indices = torch.nonzero(mask, as_tuple=False).view(-1)
    if indices.numel() == 0:
        return None
    return int(indices[-1].detach().cpu().item())


def _alignment_window_rows(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    target_logprobs: Optional[torch.Tensor],
    *,
    feature_start: int,
    prompt_len: int | None,
    response_len: int | None,
) -> list[dict]:
    if target_logprobs is None:
        return []
    target_rows = min(
        target_logprobs.size(0),
        max(input_ids.size(0) - 1, 0),
        max(loss_mask.size(0) - 1, 0),
    )
    if target_rows <= 0:
        return []

    row_valid = _target_row_valid_mask(target_logprobs[:target_rows])
    if row_valid is None:
        return []
    active_mask = loss_mask[1 : 1 + target_rows].bool()
    invalid_active_mask = active_mask & ~row_valid

    candidates = [
        ("first_active", _first_index(active_mask)),
        ("first_invalid_active", _first_index(invalid_active_mask)),
        ("last_active", _last_index(active_mask)),
    ]

    rows = []
    seen_rows = set()
    topk_limit = alignment_debug_token_window()
    prompt_len_int = int(prompt_len) if prompt_len is not None else None
    response_len_int = int(response_len) if response_len is not None else None
    for kind, local_row in candidates:
        if local_row is None or local_row in seen_rows:
            continue
        seen_rows.add(local_row)
        predict_token = _tensor_scalar_int(input_ids[local_row + 1])
        orig_hidden_pos = int(feature_start) + local_row
        predict_pos = orig_hidden_pos + 1
        response_idx = None
        if prompt_len_int is not None:
            response_idx_candidate = predict_pos - prompt_len_int
            if response_idx_candidate >= 0 and (
                response_len_int is None or response_idx_candidate < response_len_int
            ):
                response_idx = response_idx_candidate
        top_ids = _target_top_ids(target_logprobs, local_row, topk_limit)
        rows.append(
            {
                "kind": kind,
                "local_row": local_row,
                "orig_hidden_pos": orig_hidden_pos,
                "predict_pos": predict_pos,
                "predict_token": predict_token,
                "response_idx": response_idx,
                "loss": int(loss_mask[local_row + 1].detach().cpu().item() > 0),
                "target_row": orig_hidden_pos,
                "target_valid": bool(row_valid[local_row].detach().cpu().item()),
                "top_ids": top_ids,
                "contains_predict": predict_token in top_ids
                if predict_token is not None
                else None,
            }
        )
    return rows


if TYPE_CHECKING:
    from verl_speco.trainer.checkpoint import StandaloneCheckpointDirectoryLease


class DrafterBaseTrainer:
    combine_standalone_metrics: bool = False
    _standalone_lease_snapshot_provider: Callable[[], dict[str, Any]]
    _standalone_resume_format: str
    _standalone_preserve_packed_samples: bool
    _standalone_validate_grad_graph: bool
    _standalone_training_plan: dict[str, Any]
    _standalone_retention_keep_last: int
    _standalone_retention_delete: bool
    _standalone_retention_run_id: str
    _standalone_retention_protected: tuple[str, ...]
    _standalone_checkpoint_timeout: float
    _standalone_checkpoint_directory_lease: "StandaloneCheckpointDirectoryLease"
    _standalone_input_identity: dict[str, Any] | None
    _standalone_input_fingerprint_provider: Callable[[], dict[str, Any]]

    def __init__(
        self,
        config,
        world_size: int,
        rollout_dp_rank: int,
        training_device_mesh: Optional[DeviceMesh],
        backend,
        training_process_group=None,
        data_parallel_process_group=None,
    ):
        self.config = config
        self.world_size = world_size
        self.rollout_dp_rank = rollout_dp_rank
        self.backend = backend
        self.pad_token_id = 0
        model_cfg = getattr(config, "model", None)
        if model_cfg is not None:
            try:
                configured_pad_id = model_cfg.get("pad_token_id", None)
            except AttributeError:
                configured_pad_id = getattr(model_cfg, "pad_token_id", None)
            if configured_pad_id is not None:
                self.pad_token_id = int(configured_pad_id)
        self.training_device_mesh: Any = training_device_mesh
        if self.training_device_mesh is not None:
            self.training_process_group = self.training_device_mesh["sp"].get_group()
            self.data_parallel_process_group = self.training_device_mesh[
                "dp"
            ].get_group()
            self.training_group_world_size = self.training_device_mesh["sp"].size()
            self.dp_group_world_size = self.training_device_mesh["dp"].size()
            self.rank = self.training_device_mesh["sp"].get_local_rank()
            self.dp_rank = self.training_device_mesh["dp"].get_local_rank()
        else:
            self.training_process_group = training_process_group
            self.data_parallel_process_group = data_parallel_process_group
            self.training_group_world_size = (
                dist.get_world_size(training_process_group)
                if training_process_group is not None
                else 1
            )
            self.dp_group_world_size = (
                dist.get_world_size(data_parallel_process_group)
                if data_parallel_process_group is not None
                else 1
            )
            self.rank = (
                dist.get_rank(training_process_group)
                if training_process_group is not None
                else (dist.get_rank() if dist.is_initialized() else 0)
            )
            self.dp_rank = (
                dist.get_rank(data_parallel_process_group)
                if data_parallel_process_group is not None
                else 0
            )
        training_cfg = config.rollout.drafter.training
        scheduler_cfg = training_cfg.get("scheduler", {}) or {}
        execution_cfg = scheduler_cfg.get("execution", {}) or {}
        self._bubble_time_enabled = (
            str(
                execution_cfg.get(
                    "strategy", training_cfg.get("execution_strategy", "sync")
                )
                or "sync"
            )
            .strip()
            .lower()
            == "rollout_idle_worker"
        )
        # Bubble Time intentionally trains step N data during the step N+1
        # rollout.  Keep that data across RL-step boundaries automatically.
        self.use_data_buffer = bool(
            training_cfg.get("use_data_buffer", False) or self._bubble_time_enabled
        )
        self.dspark_history_window = dspark_history_window(config.rollout.drafter)
        self._ascend_rollout_windows = bool(
            training_cfg.get("collect_hidden_states_from_rollout", False)
        )
        self.current_rl_step = 0
        self.buffer_version = 0

        self.device_id = get_device_id()
        self.device_module = get_torch_device()
        self.runtime_device = (
            torch.device(f"{device_name}:{self.device_id}")
            if device_name != "cpu"
            else torch.device("cpu")
        )
        self.copy_stream = self._create_copy_stream()

        self.is_offload_param = bool(training_cfg.get("is_offload_param", False))
        self.is_offload_optimizer = bool(
            training_cfg.get("is_offload_optimizer", False)
        )
        self.skip_heavy_cleanup_after_drafter_training = bool(
            training_cfg.get("skip_heavy_cleanup_after_drafter_training", False)
        )
        from verl_speco.trainer.gpu_transfer import gpu_transfer_enabled

        # These caches retain CPU storage only. Bubble uses them inside its
        # existing activation/cleanup lease; no accelerator state survives reclaim.
        self._gpu_head_host_reuse = gpu_transfer_enabled(
            training_cfg, "gpu_head_host_reuse"
        )
        self._gpu_optimizer_host_reuse = gpu_transfer_enabled(training_cfg)
        self._gpu_model_offload_reuse = gpu_transfer_enabled(
            training_cfg, "gpu_model_offload_reuse"
        )
        self._gpu_offload_pool_max_bytes = int(
            float(training_cfg.get("gpu_offload_pool_max_gib", 8)) * 1024**3
        )
        self.park_hccl_after_drafter_training = bool(
            training_cfg.get("park_hccl_after_drafter_training", False)
        )
        self._training_initialized = False
        self._training_active = False
        self.training_steps = 0
        self.optimizer_steps_total = 0
        self._alignment_debug_step: int | None = None
        self._alignment_debug_counts: dict[str, int] = {}

        self.collected_data: deque[dict[str, Any]] = deque(
            maxlen=int(
                self.config.rollout.drafter.training.get("current_max_samples", 2000)
            )
        )
        self.shared_data_buffer = None
        self.batch_size = int(
            self.config.rollout.drafter.training.get("batch_size_per_gpu", 4)
        )

        # Initialize DataBuffer for storing data across RL steps
        buffer_max_size = int(
            self.config.rollout.drafter.training.get("data_buffer_max_size", 10000)
        )
        # Only store hidden states in buffer if we're collecting them during generation
        collect_hidden_states_from_rollout = bool(
            (
                self.config.rollout.drafter.training.get(
                    "collect_hidden_states_from_vllm", False
                )
                or self.config.rollout.drafter.training.get(
                    "collect_hidden_states_from_sgl", False
                )
                or self.config.rollout.drafter.training.get(
                    "collect_hidden_states_from_rollout", False
                )
            )
        )

        # DataBuffer define
        self.data_buffer = DataBuffer(
            max_size=buffer_max_size,
            store_hidden_states=collect_hidden_states_from_rollout,
        )

        self.criterion = SmoothL1Loss(reduction="none")

        self._last_ckpt_step = -1
        # New: optional per-step barrier (default False to avoid stalls)
        self.enable_mesh_barrier = bool(
            self.config.rollout.drafter.training.get("enable_step_barrier", False)
        )

        # Track the last pending async checkpoint save future
        self._pending_checkpoint_future: Any = None
        self._pending_full_checkpoint_future: Any = None
        self._full_checkpoint_executor: ThreadPoolExecutor | None = None
        self._pending_publish_state_dict: dict[str, Any] | None = None
        self._pending_publish_step: int | None = None
        self._pending_publish_ready = False
        self.model: Any = None
        self.optimizer: Any = None
        self.lr_scheduler: Any = None
        self.drafter_train_config = None
        self._pending_target_lm_head_weight: Any = None
        self._pending_target_lm_head_row_indices: Any = None
        self._pending_target_lm_head_source_vocab_size: int | None = None
        self._pending_target_lm_head_chunked_apply = False
        self._target_lm_head_weight_step: int | None = None
        self.opd_drafter_revision: int | None = None
        # Version currently materialized in the backend target head. Keep this
        # separate from ``_target_lm_head_weight_step``: the latter is also set
        # when a deferred CPU snapshot is merely staged.
        self._applied_target_lm_head_weight_step: int | None = None
        self._target_lm_head_snapshots: dict[int, dict[str, Any]] = {}
        self._parked_target_lm_head_source: torch.Tensor | None = None
        self._target_lm_head_snapshot_limit = 2
        self._rollout_versioned_heads = bool(
            self.config.rollout.drafter.training.get(
                "collect_hidden_states_from_vllm", False
            )
        )
        self._protected_target_lm_head_versions: set[int] = set()
        self._pending_target_embedding_weight: Any = None
        self._pending_target_embedding_weight_step: int | None = None
        self._pending_target_embedding_row_indices: Any = None
        self._pending_target_embedding_source_vocab_size: int | None = None
        self._target_embedding_weight_step: int | None = None
        self._selected_target_embedding_weight_step: int | None = None
        self._selected_target_embedding_required_version: int | None = None
        # Process-lifetime / model-instance embedding apply markers. Reset on
        # fresh model rebuild in ``_build_draft_model()`` and synchronized with
        # restored checkpoint state when resuming from a saved drafter
        # checkpoint.
        self._applied_target_embedding_weight_step: int | None = None
        self._applied_target_embedding_row_indices: torch.Tensor | None = None
        self._applied_target_embedding_rows_step: int | None = None
        self._has_ever_applied_target_embedding: bool = False
        self._target_embedding_checkpoint_resume_step: int | None = None
        self._target_embedding_snapshots: dict[int, dict[str, Any]] = {}
        self._target_embedding_snapshot_limit = self._target_lm_head_snapshot_limit
        self._target_embedding_snapshot_host_bytes = 0
        self._protected_target_embedding_versions: set[int] = set()
        self._dropped_target_embedding_snapshots = 0
        self._embed_sync_stale_versions = 0
        self._last_target_embedding_sync_metrics: dict[str, float | int] = {}
        self._target_embedding_seed_fallback_version: int | None = None
        self._last_target_version_miss_reason: str | None = None
        self._activation_participating_worker_ids: tuple[str, ...] | None = None
        from verl_speco.trainer.target_embedding_sync import (
            ensure_frozen_draft_embeddings,
            parse_target_embedding_sync_config,
            validate_target_embedding_sync_actor_compatibility,
        )

        self._target_embedding_sync_config = parse_target_embedding_sync_config(
            self.config.rollout.drafter.training
        )
        if self._target_embedding_sync_config.enabled:
            ensure_frozen_draft_embeddings(
                bool(getattr(self.backend, "trains_draft_embeddings", False))
            )
            validate_target_embedding_sync_actor_compatibility(
                self.config, sync_config=self._target_embedding_sync_config
            )
        self._active_training_reservation_id: str | None = None
        self._active_training_target_version: int | None = None
        self._last_prepared_training_items: list[dict[str, Any]] = []
        self._cached_target_lm_head_row_indices: dict[str, Any] | None = None
        self._training_timing_accumulator: dict[str, float] = {}
        self._training_timing_steps = 0
        self._training_metric_sums: dict[str, float] = {}
        self._training_metric_steps = 0
        self._current_accumulation_valid_tokens: int | float = 0.0
        self._current_accumulation_vloss_sum = 0.0
        self._current_accumulation_ploss_sum = 0.0
        self._last_optimizer_valid_tokens = 0
        self._frozen_param_names = (
            set()
            if getattr(self.backend, "trains_draft_embeddings", False)
            else {"model.embed_tokens.weight"}
        )

        # Ulysses Sequence Parallelism configuration. EAGLE3 can slice
        # token-wise training tensors by the rollout TP size, but DFlash anchor
        # sampling needs full local sequences and does not implement SP loss yet.
        rollout_tp_size = int(self.config.rollout.get("tensor_model_parallel_size", 1))
        if self._is_block_drafter_backend():
            self.ulysses_sequence_parallel_size = 1
            if rollout_tp_size > 1 and self.training_group_world_size > 1:
                logger.debug(
                    "[Rank %s] Disable Ulysses SP for %s drafter training: "
                    "rollout_tp=%s training_group_world_size=%s",
                    self.rank,
                    self.backend.model_type,
                    rollout_tp_size,
                    self.training_group_world_size,
                )
        elif not getattr(self.backend, "supports_ulysses_sp", True):
            # Backends that do not implement the SP loss path (e.g. EAGLE-1/2)
            # opt out here so SP is never enabled under them, rather than aborting
            # in compute_loss when rollout_tp > 1 on a multi-rank training group.
            self.ulysses_sequence_parallel_size = 1
            if rollout_tp_size > 1 and self.training_group_world_size > 1:
                logger.debug(
                    "[Rank %s] Disable Ulysses SP for %s drafter training: "
                    "rollout_tp=%s training_group_world_size=%s",
                    self.rank,
                    self.config.rollout.drafter.get(
                        "speculative_algorithm", self.backend.model_type
                    ),
                    rollout_tp_size,
                    self.training_group_world_size,
                )
        else:
            self.ulysses_sequence_parallel_size = min(
                rollout_tp_size,
                self.training_group_world_size,
            )
        self.use_ulysses_sp = (
            self.training_group_world_size > 1
            and self.ulysses_sequence_parallel_size > 1
        )
        if self.use_ulysses_sp and training_cfg.get("drafter_opd", {}).get(
            "enable", False
        ):
            raise ValueError(
                "Draft-OPD does not support Ulysses sequence parallelism > 1"
            )
        setattr(self.backend, "use_ulysses_sp", self.use_ulysses_sp)
        self.use_native_dp_sp = (
            self.training_group_world_size > 1 and self.dp_group_world_size > 1
        )
        self._fsdp_mesh_reuses_default_group = False
        self.fsdp_device_mesh = self._resolve_drafter_fsdp_device_mesh()

        self.checkpoint_dir = self.config.rollout.drafter.get("checkpoint_path")
        self.step = self.config.rollout.drafter.training.step

    def _optimizer_state_on_runtime_device(self) -> bool:
        if self.optimizer is None:
            return True
        for state in self.optimizer.state.values():
            if not isinstance(state, dict):
                continue
            for value in state.values():
                if (
                    torch.is_tensor(value)
                    and value.device.type != self.runtime_device.type
                ):
                    return False
        return True

    @staticmethod
    def _tensor_local_shard(tensor: torch.Tensor) -> torch.Tensor:
        local_tensor = getattr(tensor, "_local_tensor", None)
        return local_tensor if torch.is_tensor(local_tensor) else tensor

    def _use_flattened_drafter_fsdp_mesh(self) -> bool:
        return (
            device_name == "npu"
            and self._drafter_strategy() == "veomni"
            and getattr(self.backend, "model_type", None) == "dspark"
            and self.training_device_mesh is not None
            and self.dp_group_world_size > 1
        )

    def _use_blocking_npu_optimizer_offload(self) -> bool:
        return device_name == "npu" and self._drafter_strategy() == "veomni"

    def _should_park_drafter_hccl(self) -> bool:
        return (
            self.park_hccl_after_drafter_training
            and device_name == "npu"
            and self._drafter_strategy() in ("veomni", "fsdp2")
            and getattr(self.backend, "model_type", None) == "dspark"
        )

    def _park_idle_drafter_hccl(self) -> None:
        """Release idle HCCL communicators without rebuilding the trainer."""

        if not self._should_park_drafter_hccl() or not dist.is_initialized():
            return

        started = time.perf_counter()
        fsdp2 = self._drafter_strategy() == "fsdp2"
        # Use the drafter WORLD as the common barrier across overlapping
        # HSDP, SP and DP groups. Preserve the original VeOmni path.
        candidates = [dist.group.WORLD] if fsdp2 else []
        mesh = self.fsdp_device_mesh
        if mesh is not None:
            if fsdp2 and mesh.ndim > 1:
                dims = mesh.mesh_dim_names or range(mesh.ndim)
                candidates.extend(mesh.get_group(dim) for dim in dims)
            else:
                candidates.append(mesh.get_group())

        groups: list[Any] = []
        for group in (
            *candidates,
            self.training_process_group,
            self.data_parallel_process_group,
        ):
            if group is None or group is dist.GroupMember.NON_GROUP_MEMBER:
                continue
            if all(group is not existing for existing in groups):
                groups.append(group)

        npu_device = torch.device("npu")
        group_backends = []
        for group in groups:
            get_backend = getattr(group, "_get_backend", None)
            if not callable(get_backend):
                if fsdp2:
                    raise RuntimeError("FSDP2 HCCL park: missing group backend API")
                return
            backend = get_backend(npu_device)
            delete_store_key = getattr(backend, "_delete_tcpstore_key", None)
            abort_hccl = getattr(backend, "abort_hccl_comm", None)
            if not callable(delete_store_key) or not callable(abort_hccl):
                if fsdp2:
                    raise RuntimeError("FSDP2 HCCL park: missing HCCL release API")
                return
            group_backends.append((delete_store_key, abort_hccl))

        sync_group = groups[0] if groups else None
        if sync_group is not None and dist.get_world_size(group=sync_group) > 1:
            dist.barrier(group=sync_group)
        if hasattr(self.device_module, "synchronize"):
            self.device_module.synchronize()

        def free_mib():
            try:
                return int(self.device_module.mem_get_info()[0] // (1024 * 1024))
            except Exception:
                return -1

        if fsdp2:
            rank = dist.get_rank()
            free_before = free_mib()
        for delete_store_key, abort_hccl in group_backends:
            delete_store_key()
            abort_hccl("speco drafter idle")

        if hasattr(self.device_module, "synchronize"):
            self.device_module.synchronize()
        if hasattr(self.device_module, "empty_cache"):
            self.device_module.empty_cache()

        if fsdp2:
            logger.warning(
                "[speco timing] drafter_hccl_park_s=%.3f rank=%s groups=%s "
                "rl_step=%s free_before_mib=%s free_after_mib=%s",
                time.perf_counter() - started,
                rank,
                len(groups),
                getattr(self, "current_rl_step", None),
                free_before,
                free_mib(),
            )

    def _offload_optimizer_state_to_cpu(self) -> None:
        if self.optimizer is None or not self.optimizer.state:
            return
        first_offload = (
            device_name in {"npu", "cuda"}
            and self._drafter_strategy() == "fsdp2"
            and not getattr(
                self.optimizer, "_speco_first_blocking_optimizer_offload_done", False
            )
        )
        diagnostic = (
            device_name == "cuda"
            and not self.__dict__.get("_bubble_time_enabled", False)
            and logger.isEnabledFor(logging.DEBUG)
        )
        before = None
        if diagnostic:
            from verl_speco.trainer.performance_diagnostics import (
                optimizer_state_metadata,
            )

            before = optimizer_state_metadata(self.optimizer)
        started = time.perf_counter()
        try:
            if (
                device_name == "cuda"
                and self._drafter_strategy() == "fsdp2"
                and self.__dict__.get("_gpu_optimizer_host_reuse", False)
            ):
                from verl_speco.trainer.gpu_transfer import OptimizerHostBufferPool

                model_pool = self.__dict__.get("_gpu_model_host_pool")
                model_bytes = (
                    sum(entry[2] for entry in model_pool.entries.values())
                    if model_pool is not None
                    else 0
                )
                budget = max(self._gpu_offload_pool_max_bytes - model_bytes, 0)
                pool = getattr(self.optimizer, "_speco_host_buffer_pool", None)
                if pool is None:
                    pool = OptimizerHostBufferPool()
                    self.optimizer._speco_host_buffer_pool = pool
                try:
                    used, stats = pool.offload(
                        self.optimizer,
                        max_bytes=budget,
                        device_module=self.device_module,
                    )
                except Exception:
                    # A copy/wait failure must never fall through to a second
                    # offload or allow cleanup to report a safe boundary.
                    self.optimizer._speco_host_transition_failed = True
                    raise
                self._record_gpu_transfer(
                    "optimizer_offload",
                    {
                        "used_pool": int(used),
                        "first_blocking": int(first_offload),
                        "model_pool_bytes": model_bytes,
                        **stats,
                    },
                )
                if used:
                    # The pool has completed every copy before exposing CPU
                    # state, preserving PR130's first-success completion fence.
                    if first_offload:
                        self.optimizer._speco_first_blocking_optimizer_offload_done = (
                            True
                        )
                    return
            if not first_offload and not self._use_blocking_npu_optimizer_offload():
                offload_fsdp_optimizer(self.optimizer)
                return

            # Complete FSDP2's first accelerator-state transfer before activation
            # cleanup; later calls retain verl's asynchronous path. Keep VeOmni's
            # existing NPU safety policy blocking on every call.
            offloaded = False
            for state in self.optimizer.state.values():
                if not isinstance(state, dict):
                    continue
                for key, value in state.items():
                    local_value = (
                        self._tensor_local_shard(value)
                        if torch.is_tensor(value)
                        else None
                    )
                    if local_value is not None and local_value.device.type != "cpu":
                        state[key] = value.to("cpu", non_blocking=False)
                        offloaded = True
            # Empty/CPU-only initialization and failed copies must not consume the
            # first-offload marker. A replacement optimizer gets its own lifecycle.
            if first_offload and offloaded:
                self.optimizer._speco_first_blocking_optimizer_offload_done = True
        finally:
            if before is not None:
                logger.debug(
                    "[drafter optimizer transfer] action=offload rank=%s step=%s first_blocking=%s "
                    "elapsed_s=%.6f before=%s after=%s timing_mode=host_wall_no_device_sync",
                    getattr(self, "rank", None),
                    getattr(self, "current_rl_step", None),
                    first_offload,
                    time.perf_counter() - started,
                    before,
                    optimizer_state_metadata(self.optimizer),
                )

    def _drafter_strategy(self) -> str:
        """Drafter parallelism strategy (see :func:`resolve_drafter_strategy`)."""
        return resolve_drafter_strategy(self.config)

    def _drafter_ddp_find_unused_parameters(self) -> bool:
        return bool(
            self.config.rollout.drafter.training.get(
                "ddp_find_unused_parameters", False
            )
        )

    def _is_ddp_wrapped(self) -> bool:
        return isinstance(self.model, torch.nn.parallel.DistributedDataParallel)

    def _full_training_group(self):
        """Process group spanning every rank that holds a drafter replica.

        DDP must all-reduce gradients over the same ranks the loss metrics are
        reduced over (SP x DP). Synchronizing only within ``sp`` leaves the
        rollout replicas diverged and leaves the ``reduce_world_size`` loss
        scaling uncancelled on the DP dimension.
        """
        if self.training_device_mesh is None:
            return self.training_process_group
        group = getattr(self, "_full_training_process_group", None)
        if group is None:
            mesh = self.training_device_mesh
            if getattr(mesh, "ndim", 1) > 1:
                # A 2D (DP, SP) mesh has no single group; flatten it so DDP can
                # all-reduce across every replica. Cached to create it once.
                mesh = mesh._flatten(mesh_dim_name="ddp")
            group = mesh.get_group()
            self._full_training_process_group = group
        return group

    def _full_training_world_size(self) -> int:
        if self.training_device_mesh is not None:
            return int(self.training_device_mesh.size())
        return int(self.training_group_world_size)

    def _resolve_fsdp_shard_size(self) -> Optional[int]:
        """Resolve ``fsdp_shard_size``, preferring the drafter-specific setting.

        The drafter's ``rollout.drafter.training.fsdp_shard_size`` wins; the
        actor's ``fsdp_config.fsdp_shard_size`` is only a fallback so an
        actor-side value cannot silently reshape the drafter.
        """

        value = self.config.rollout.drafter.training.get("fsdp_shard_size")
        if value is None:
            actor_config = getattr(self.config, "actor", None)
            if actor_config is not None and hasattr(actor_config, "get"):
                fsdp_config = actor_config.get("fsdp_config")
                if fsdp_config is not None:
                    value = fsdp_config.get("fsdp_shard_size")
        if value is None:
            return None
        value = int(value)
        return value if value > 0 else None

    def _shard_sized_fsdp_mesh(self, mesh):
        """Reshape the FSDP mesh so parameters shard over ``fsdp_shard_size`` ranks."""

        shard_size = self._resolve_fsdp_shard_size()
        world_size = int(mesh.size())
        if shard_size is None or shard_size >= world_size:
            return mesh
        if world_size % shard_size != 0:
            raise ValueError(
                f"fsdp_shard_size={shard_size} must divide the drafter world "
                f"size {world_size}"
            )
        if mesh.mesh_dim_names == ("dp", "sp") and mesh.size(1) == shard_size:
            # FSDP and metric reductions can share the original process groups.
            # Building another mesh with the same ranks creates separate groups.
            logger.info(
                "[drafter-fsdp] reusing training mesh (shard size %s)", shard_size
            )
            return mesh
        ranks = mesh.mesh.reshape(-1)
        logger.info(
            "[drafter-fsdp] fsdp_shard_size=%s -> HSDP mesh dp=%s x sp=%s",
            shard_size,
            world_size // shard_size,
            shard_size,
        )
        return DeviceMesh(
            device_type=mesh.device_type,
            mesh=ranks.reshape(world_size // shard_size, shard_size),
            mesh_dim_names=("dp", "sp"),
        )

    def _resolve_drafter_fsdp_device_mesh(self):
        mesh = self.training_device_mesh
        if mesh is None:
            return None
        if self._use_flattened_drafter_fsdp_mesh():
            # A 2D mesh makes FSDP2 use HSDP: parameters and optimizer state are
            # sharded over SP but replicated over every rollout DP replica. DSpark
            # does not use Ulysses SP, so flatten all drafter ranks into one full-
            # shard dimension while retaining the original dp/sp mesh for data and
            # metric collectives.
            mesh_ranks = mesh.mesh.reshape(-1)
            world_ranks = list(range(dist.get_world_size()))
            covers_default_world = [
                int(rank) for rank in mesh_ranks.tolist()
            ] == world_ranks
            from_group = getattr(DeviceMesh, "from_group", None)
            if covers_default_world and callable(from_group):
                # The SpecoWorker default group already spans these exact ranks.
                # Reusing it avoids creating one more HCCL communicator on every
                # NPU while preserving a 1D full-shard mesh for drafter FSDP2.
                mesh = from_group(
                    dist.group.WORLD,
                    device_type=device_name,
                    mesh=mesh_ranks,
                    mesh_dim_names=("fsdp",),
                )
                self._fsdp_mesh_reuses_default_group = True
            else:
                mesh = mesh._flatten(mesh_dim_name="fsdp")
            if dist.get_rank() == int(mesh.mesh.reshape(-1)[0].item()):
                logger.info(
                    "[drafter-fsdp] NPU VeOmni DSpark uses a 1D full-shard mesh "
                    "across %s ranks instead of dp=%s x sp=%s HSDP "
                    "reuse_default_world_group=%s",
                    mesh.size(),
                    self.dp_group_world_size,
                    self.training_group_world_size,
                    int(self._fsdp_mesh_reuses_default_group),
                )
        return self._shard_sized_fsdp_mesh(mesh)

    def _create_copy_stream(self):
        if device_name == "cpu":
            return None
        stream_cls = getattr(self.device_module, "Stream", None)
        if stream_cls is None:
            return None
        try:
            return stream_cls()
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                f"Failed to create drafter copy stream on {device_name}: {exc}"
            )
            return None

    def _has_mesh_dim(self, dim_name: str) -> bool:
        return (
            self.training_device_mesh is not None
            and getattr(self.training_device_mesh, "mesh_dim_names", None) is not None
            and dim_name in self.training_device_mesh.mesh_dim_names
        )

    def _is_block_drafter_backend(self) -> bool:
        return getattr(getattr(self, "backend", None), "model_type", None) in {
            "dflash",
            "dflash2",
            "dspark",
            "dsv4_dspark",
            "domino",
            "lilicorr",
        }

    def _online_input_tail_rows(self) -> int:
        """Return input rows retained beyond each collected hidden-state row.

        EAGLE-family objectives and DFlash-style block drafters keep one trailing
        label row. DSpark aligns input ids, hidden states, and loss-mask rows
        one-to-one and carries its trailing label separately.
        """
        return 0 if getattr(self.backend, "model_type", None) == "dspark" else 1

    def _packing_enabled(self) -> bool:
        """Document-aware packing is opt-in for the block-drafter family."""

        packing_cfg = self.config.rollout.drafter.training.get("packing", None)
        return bool(
            self._is_block_drafter_backend()
            and packing_cfg is not None
            and packing_cfg.get("enable", False)
        )

    def _block_drafter_metric_prefix(self) -> str:
        model_type = str(getattr(self.backend, "model_type", "dflash") or "dflash")
        if model_type in {
            "dspark",
            "dsv4_dspark",
            "domino",
            "eagle3",
            "dflash2",
            "lilicorr",
        }:
            return model_type
        return "dflash"

    # --- DSV4 DSpark Expert Parallelism (thin delegates) -------------------
    # All logic lives in ``backends.dsv4_ep_utils``; these wrappers keep the
    # shared trainer file small and avoid importing the DSV4 module tree unless
    # the algorithm is actually selected.

    def _is_ep_active(self) -> bool:
        """EP is requested *and* possible (multi-rank process group).

        Cached on first query, so it must not be called before
        ``init_process_group`` (that would pin the result at False); every
        current call site runs after initialization.
        """
        config = getattr(self, "config", None)
        if config is None:
            return False
        cached = getattr(self, "_is_ep_active_cache", None)
        if cached is None:
            from verl_speco.backends.dsv4_ep_utils import is_ep_active

            cached = bool(is_ep_active(config))
            self._is_ep_active_cache = cached
        return cached

    def _is_ep_enabled(self) -> bool:
        """Config-only EP request (no process-group check); see _is_ep_active."""
        config = getattr(self, "config", None)
        if config is None:
            return False
        from verl_speco.backends.dsv4_ep_utils import is_ep_enabled

        return is_ep_enabled(config)

    def _apply_ep_only(self, raw_model) -> None:
        from verl_speco.backends.dsv4_ep_utils import apply_ep_only

        apply_ep_only(self, raw_model)

    def _apply_ep_fsdp2(self, raw_model, fsdp_kwargs, fsdp_config) -> None:
        from verl_speco.backends.dsv4_ep_utils import apply_ep_fsdp2

        apply_ep_fsdp2(self, raw_model, fsdp_kwargs, fsdp_config)

    def _sync_non_expert_grads(self) -> None:
        from verl_speco.backends.dsv4_ep_utils import sync_non_expert_grads

        sync_non_expert_grads(self)

    def _scale_ep_expert_grads(self, factor: float) -> None:
        from verl_speco.backends.dsv4_ep_utils import scale_expert_grads

        scale_expert_grads(self, factor)

    def _dump_local_expert_slices(self, checkpoint_path: str) -> str | None:
        if self.backend.model_type != "dsv4_dspark":
            return None
        from verl_speco.backends.dsv4_ep_utils import dump_local_expert_slices

        return dump_local_expert_slices(self, checkpoint_path)

    def _block_drafter_config_value(self, suffix: str, default: Any) -> Any:
        training_cfg = self.config.rollout.drafter.training
        prefix = self._block_drafter_metric_prefix()
        value = training_cfg.get(f"{prefix}_{suffix}", None)
        if value is not None:
            return value
        return training_cfg.get(f"dflash_{suffix}", default)

    def reset_training_metrics(self) -> None:
        self._opd_replay_filter_counts: dict[str, int] = {}
        self._training_metric_sums = {}
        self._training_metric_steps = 0
        self._training_sample_draws = 0
        self._training_unique_sample_ids: set[str] = set()
        self._dspark_history_micro_batches = 0
        self._dspark_history_selected_samples = 0
        self._dspark_history_prepared_samples = 0
        self._dspark_history_samples_without_head = 0

    def get_training_metrics(self) -> dict[str, float]:
        sums = dict(self._training_metric_sums)
        steps = max(int(self._training_metric_steps), 1)
        metrics: dict[str, float] = {
            f"opd/{key}": float(value)
            for key, value in getattr(self, "_opd_replay_filter_counts", {}).items()
        }
        for key, value in sums.items():
            if key.startswith("timing_s/drafter_"):
                metrics[key] = value
        prefix = self._block_drafter_metric_prefix()
        if f"{prefix}/loss" in sums:
            metrics[f"{prefix}/loss"] = sums[f"{prefix}/loss"] / steps
        vat_batches = sums.get(f"{prefix}/vat/batch_count", 0.0)
        if vat_batches > 0:
            for key in _VAT_METRIC_KEYS:
                if f"{prefix}/vat/{key}" in sums:
                    metrics[f"{prefix}/vat/{key}"] = (
                        sums[f"{prefix}/vat/{key}"] / vat_batches
                    )
        opd_batches = sums.get(f"{prefix}/opd/batch_count", 0.0)
        if opd_batches > 0:
            for key in _OPD_METRIC_KEYS:
                metrics[f"{prefix}/opd/{key}"] = (
                    sums[f"{prefix}/opd/{key}"] / opd_batches
                )
        selector_weight = sums.get(f"{prefix}/selector_weight_count", 0.0)
        if selector_weight > 0:
            metrics[f"{prefix}/selector_loss"] = (
                sums[f"{prefix}/selector_loss_sum"] / selector_weight
            )
        # LiLiCorr CE and penalty are token-weighted; EAL is block-weighted.
        lilicorr_ce_total = sums.get(f"{prefix}/lilicorr_ce_total", 0.0)
        if lilicorr_ce_total > 0:
            metrics[f"{prefix}/lilicorr_ce"] = (
                sums.get(f"{prefix}/lilicorr_ce_sum", 0.0) / lilicorr_ce_total
            )
            metrics[f"{prefix}/lilicorr_penalty"] = sums.get(
                f"{prefix}/lilicorr_penalty_sum", 0.0
            ) / max(sums.get(f"{prefix}/lilicorr_penalty_total", 0.0), 1e-12)
        for lilicorr_name in (
            "lilicorr_eal",
            "lilicorr_top1_eal",
            "lilicorr_oracle_eal",
        ):
            total = sums.get(f"{prefix}/{lilicorr_name}_total", 0.0)
            if total > 0:
                metrics[f"{prefix}/{lilicorr_name}"] = (
                    sums.get(f"{prefix}/{lilicorr_name}_sum", 0.0) / total
                )
        if f"{prefix}/lilicorr_supervised_token_count" in sums:
            metrics[f"{prefix}/lilicorr_supervised_tokens"] = sums[
                f"{prefix}/lilicorr_supervised_token_count"
            ]
        selector_tokens = sums.get(f"{prefix}/selector_token_count", 0.0)
        if selector_tokens > 0:
            metrics[f"{prefix}/selector_accuracy"] = (
                sums.get(f"{prefix}/selector_correct_count", 0.0) / selector_tokens
            )
        correct = sums.get(f"{prefix}/correct_count", 0.0)
        eval_tokens = sums.get(f"{prefix}/eval_token_count", 0.0)
        if eval_tokens > 0:
            metrics[f"{prefix}/accuracy"] = correct / eval_tokens
        scored_blocks = sums.get(f"{prefix}/scored_block_count", 0.0)
        if scored_blocks > 0:
            # Same convention as the rollout-side drafter/spec_decode/
            # mean_acceptance_length: the leading 1.0 is the token the target
            # emits itself at each verification step, not a drafted one, so the
            # training metric predicts the served one instead of sitting a token
            # below it on the same dashboard.
            metrics[f"{prefix}/mean_acceptance_length"] = 1.0 + (
                sums.get(f"{prefix}/accepted_length_sum", 0.0) / scored_blocks
            )
        quality_tokens = sums.get(f"{prefix}/quality_token_count", 0.0)
        if quality_tokens > 0:
            metrics[f"{prefix}/top1_acc"] = (
                sums.get(f"{prefix}/top1_correct_count", 0.0) / quality_tokens
            )
            metrics[f"{prefix}/top5_acc"] = (
                sums.get(f"{prefix}/top5_correct_count", 0.0) / quality_tokens
            )
        simulated_accept_blocks = sums.get(
            f"{prefix}/simulated_accept_block_count", 0.0
        )
        if simulated_accept_blocks > 0:
            metrics[f"{prefix}/simulated_acc_len"] = (
                sums.get(f"{prefix}/simulated_accept_length_sum", 0.0)
                / simulated_accept_blocks
            )
        ce_tokens = sums.get(f"{prefix}/ce_weighted_token_count", 0.0)
        if ce_tokens > 0:
            metrics[f"{prefix}/ce_loss"] = (
                sums.get(f"{prefix}/ce_loss_sum", 0.0) / ce_tokens
            )
        l1_tokens = sums.get(f"{prefix}/l1_weighted_token_count", 0.0)
        if l1_tokens > 0:
            metrics[f"{prefix}/l1_loss"] = (
                sums.get(f"{prefix}/l1_loss_sum", 0.0) / l1_tokens
            )
        lk_tokens = sums.get(f"{prefix}/lk_weighted_token_count", 0.0)
        if lk_tokens > 0:
            metrics[f"{prefix}/lk_loss"] = (
                sums.get(f"{prefix}/lk_loss_sum", 0.0) / lk_tokens
            )
        lk_diagnostic_tokens = sums.get(f"{prefix}/lk_diagnostic_token_count", 0.0)
        if lk_diagnostic_tokens > 0:
            for metric_name in ("acceptance", "kl_weight", "forward_kl", "tv"):
                metrics[f"{prefix}/lk/{metric_name}"] = (
                    sums.get(f"{prefix}/lk_{metric_name}_sum", 0.0)
                    / lk_diagnostic_tokens
                )
        confidence_tokens = sums.get(f"{prefix}/confidence_weighted_token_count", 0.0)
        if confidence_tokens > 0:
            metrics[f"{prefix}/confidence_loss"] = (
                sums.get(f"{prefix}/confidence_loss_sum", 0.0) / confidence_tokens
            )
            metrics[f"{prefix}/confidence_accept_rate"] = (
                sums.get(f"{prefix}/confidence_accept_rate_sum", 0.0)
                / confidence_tokens
            )
            metrics[f"{prefix}/confidence_pred_mean"] = (
                sums.get(f"{prefix}/confidence_pred_mean_sum", 0.0) / confidence_tokens
            )
        for key in (
            f"{prefix}/valid_token_count",
            f"{prefix}/weighted_token_count",
            f"{prefix}/ce_weighted_token_count",
            f"{prefix}/l1_weighted_token_count",
            f"{prefix}/lk_weighted_token_count",
            f"{prefix}/lk_diagnostic_token_count",
            f"{prefix}/confidence_weighted_token_count",
            f"{prefix}/quality_token_count",
            f"{prefix}/accepted_length_sum",
            f"{prefix}/scored_block_count",
            f"{prefix}/sanitized_rows",
            f"{prefix}/masked_rows",
            f"{prefix}/sampled_vocab_size",
            f"{prefix}/loss_mode_id",
        ):
            if key in sums:
                metrics[key] = sums[key] / steps
        metrics[f"{prefix}/metric_steps"] = float(self._training_metric_steps)
        metrics["drafter/train_sample_draws"] = float(
            getattr(self, "_training_sample_draws", 0)
        )
        metrics["drafter/train_unique_samples"] = float(
            len(getattr(self, "_training_unique_sample_ids", ()))
        )
        if getattr(self, "dspark_history_window", 0):
            metrics["drafter/dspark_history_micro_batches"] = float(
                self._dspark_history_micro_batches
            )
            metrics["drafter/dspark_history_evicted_samples"] = float(
                getattr(self, "_dspark_history_evicted", 0)
            )
            history_counts = {
                "selected_samples": self._dspark_history_selected_samples,
                "prepared_samples": self._dspark_history_prepared_samples,
                "samples_without_head": self._dspark_history_samples_without_head,
                "capacity_evictions": self.data_buffer.capacity_evictions,
                "capacity_rejections": self.data_buffer.capacity_rejections,
            }
            metrics.update(
                {
                    f"drafter/dspark_history_{key}": float(value)
                    for key, value in history_counts.items()
                }
            )
            metrics["drafter/dspark_history_head_versions"] = float(
                len(self._target_lm_head_snapshots)
            )
            # Logical bytes referenced by this rank; shared snapshots can
            # appear in more than one rank's metrics.
            metrics["drafter/dspark_history_head_cpu_bytes"] = float(
                sum(
                    tensor.numel() * tensor.element_size()
                    for snapshot in self._target_lm_head_snapshots.values()
                    for tensor in (snapshot["weight"], snapshot["row_indices"])
                    if tensor is not None
                )
            )
            head = self._target_lm_head_module()
            if head is not None:
                metrics["drafter/dspark_history_head_device_bytes"] = float(
                    head.weight.numel() * head.weight.element_size()
                    if head.weight.device.type not in {"cpu", "meta"}
                    else 0
                )
        metrics["drafter/optimizer_steps_total"] = float(self.optimizer_steps_total)
        if self.optimizer is not None and self.optimizer.param_groups:
            metrics["drafter/current_lr"] = float(self.optimizer.param_groups[0]["lr"])

        count_prefix = f"{prefix}/count_per_position/"
        positions = sorted(
            int(key.removeprefix(count_prefix))
            for key in sums
            if key.startswith(count_prefix) and key.removeprefix(count_prefix).isdigit()
        )
        if not positions:
            positions = list(
                range(int(self._block_drafter_config_value("block_size", 16)))
            )
        for pos in positions:
            count_key = f"{prefix}/count_per_position/{pos}"
            count = sums.get(count_key, 0.0)
            if count <= 0:
                continue
            metrics[count_key] = count / steps
            loss_sum = sums.get(f"{prefix}/loss_sum_per_position/{pos}", 0.0)
            correct_sum = sums.get(f"{prefix}/correct_per_position/{pos}", 0.0)
            metrics[f"{prefix}/loss_per_position/{pos}"] = loss_sum / count
            metrics[f"{prefix}/accuracy_per_position/{pos}"] = correct_sum / count
        return metrics

    def record_training_timing(self, metric_name: str, elapsed_sec: float) -> None:
        if elapsed_sec < 0:
            return
        key = (
            metric_name
            if metric_name.startswith("timing_s/")
            else f"timing_s/{metric_name}"
        )
        self._training_metric_sums[key] = self._training_metric_sums.get(
            key, 0.0
        ) + float(elapsed_sec)

    def _reduce_training_metric(self, value: torch.Tensor) -> torch.Tensor:
        reduced = value.detach().float().clone()
        sp_group = self._get_sp_group()
        dp_group = self._get_dp_group()
        if sp_group is not None and self._get_sp_world_size() > 1:
            dist.all_reduce(reduced, group=sp_group)
            if dp_group is not None and self._get_dp_world_size() > 1:
                dist.all_reduce(reduced, group=dp_group)
        elif dp_group is not None and self._get_dp_world_size() > 1:
            dist.all_reduce(reduced, group=dp_group)
        elif (
            self.training_device_mesh is not None
            and self.training_device_mesh.size() > 1
        ):
            dist.all_reduce(reduced, group=self.training_device_mesh.get_group())
        return reduced

    def _pack_training_diagnostics(
        self, loss_dict: dict[str, Any]
    ) -> tuple[list[str], Optional[torch.Tensor]]:
        diagnostics = loss_dict.get("diagnostics")
        if not isinstance(diagnostics, dict):
            return [], None
        prefix = self._block_drafter_metric_prefix()
        scalar_keys = {
            "correct_count": f"{prefix}/correct_count",
            "eval_token_count": f"{prefix}/eval_token_count",
            "accepted_length_sum": f"{prefix}/accepted_length_sum",
            "scored_block_count": f"{prefix}/scored_block_count",
            "top1_correct_count": f"{prefix}/top1_correct_count",
            "top5_correct_count": f"{prefix}/top5_correct_count",
            "quality_token_count": f"{prefix}/quality_token_count",
            "valid_token_count": f"{prefix}/valid_token_count",
            "weighted_token_count": f"{prefix}/weighted_token_count",
            "simulated_accept_length_sum": f"{prefix}/simulated_accept_length_sum",
            "simulated_accept_block_count": f"{prefix}/simulated_accept_block_count",
            "ce_loss_sum": f"{prefix}/ce_loss_sum",
            "ce_weighted_token_count": f"{prefix}/ce_weighted_token_count",
            "l1_loss_sum": f"{prefix}/l1_loss_sum",
            "l1_weighted_token_count": f"{prefix}/l1_weighted_token_count",
            # DSpark confidence head.
            "confidence_loss_sum": f"{prefix}/confidence_loss_sum",
            "confidence_weighted_token_count": f"{prefix}/confidence_weighted_token_count",
            "confidence_accept_rate_sum": f"{prefix}/confidence_accept_rate_sum",
            "confidence_pred_mean_sum": f"{prefix}/confidence_pred_mean_sum",
            # DFlash2 candidate selector.
            "selector_loss": f"{prefix}/selector_loss",
            "selector_loss_sum": f"{prefix}/selector_loss_sum",
            "selector_weight_count": f"{prefix}/selector_weight_count",
            "selector_correct_count": f"{prefix}/selector_correct_count",
            "selector_base_correct_count": f"{prefix}/selector_base_correct_count",
            "selector_token_count": f"{prefix}/selector_token_count",
            "selector_coverage_count": f"{prefix}/selector_coverage_count",
            "selector_active_count": f"{prefix}/selector_active_count",
            "lk_loss_sum": f"{prefix}/lk_loss_sum",
            "lk_weighted_token_count": f"{prefix}/lk_weighted_token_count",
            "lk_diagnostic_token_count": f"{prefix}/lk_diagnostic_token_count",
            "lk_acceptance_sum": f"{prefix}/lk_acceptance_sum",
            "lk_kl_weight_sum": f"{prefix}/lk_kl_weight_sum",
            "lk_forward_kl_sum": f"{prefix}/lk_forward_kl_sum",
            "lk_tv_sum": f"{prefix}/lk_tv_sum",
            "sanitized_rows": f"{prefix}/sanitized_rows",
            "masked_rows": f"{prefix}/masked_rows",
            "sampled_vocab_size": f"{prefix}/sampled_vocab_size",
            "loss_mode_id": f"{prefix}/loss_mode_id",
            # LiLiCorr candidate-lattice head.
            "lilicorr_ce_sum": f"{prefix}/lilicorr_ce_sum",
            "lilicorr_ce_total": f"{prefix}/lilicorr_ce_total",
            "lilicorr_penalty_sum": f"{prefix}/lilicorr_penalty_sum",
            "lilicorr_penalty_total": f"{prefix}/lilicorr_penalty_total",
            "lilicorr_eal_sum": f"{prefix}/lilicorr_eal_sum",
            "lilicorr_eal_total": f"{prefix}/lilicorr_eal_total",
            "lilicorr_top1_eal_sum": f"{prefix}/lilicorr_top1_eal_sum",
            "lilicorr_top1_eal_total": f"{prefix}/lilicorr_top1_eal_total",
            "lilicorr_oracle_eal_sum": f"{prefix}/lilicorr_oracle_eal_sum",
            "lilicorr_oracle_eal_total": f"{prefix}/lilicorr_oracle_eal_total",
            "lilicorr_supervised_token_count": f"{prefix}/lilicorr_supervised_token_count",
        }
        for key in (*_VAT_METRIC_KEYS, "batch_count"):
            scalar_keys[f"vat/{key}"] = f"{prefix}/vat/{key}"
        for key in (*_OPD_METRIC_KEYS, "batch_count"):
            scalar_keys[f"opd/{key}"] = f"{prefix}/opd/{key}"
        vector_keys = {
            "loss_sum_per_position": f"{prefix}/loss_sum_per_position",
            "correct_per_position": f"{prefix}/correct_per_position",
            "count_per_position": f"{prefix}/count_per_position",
        }
        metric_keys: list[str] = []
        values: list[torch.Tensor] = []
        for source_key, metric_key in scalar_keys.items():
            value = diagnostics.get(source_key)
            if not isinstance(value, torch.Tensor):
                continue
            metric_keys.append(metric_key)
            values.append(value.detach().float().reshape(1))

        for source_key, metric_prefix in vector_keys.items():
            value = diagnostics.get(source_key)
            if not isinstance(value, torch.Tensor):
                continue
            metric_keys.extend(f"{metric_prefix}/{idx}" for idx in range(value.numel()))
            values.append(value.detach().float().reshape(-1))

        return metric_keys, torch.cat(values) if values else None

    def _accumulate_training_diagnostics(
        self, keys: list[str], values: list[float]
    ) -> None:
        for key, value in zip(keys, values, strict=True):
            self._training_metric_sums[key] = self._training_metric_sums.get(
                key, 0.0
            ) + float(value)

    def _summarize_step_metrics(
        self, keys: list[str], values: list[float]
    ) -> dict[str, Any]:
        prefix = self._block_drafter_metric_prefix()
        current = dict(zip(keys, values, strict=True))

        def scalar(name: str) -> float:
            return float(current.get(f"{prefix}/{name}", 0.0))

        def vector(name: str) -> list[float]:
            out: list[float] = []
            while f"{prefix}/{name}/{len(out)}" in current:
                out.append(float(current[f"{prefix}/{name}/{len(out)}"]))
            return out

        quality_tokens = scalar("quality_token_count")
        eval_tokens = scalar("eval_token_count")
        return {
            "accuracy": (
                scalar("correct_count") / eval_tokens
                if eval_tokens > 0
                else float("nan")
            ),
            "top1_acc": (
                scalar("top1_correct_count") / quality_tokens
                if quality_tokens > 0
                else float("nan")
            ),
            "top5_acc": (
                scalar("top5_correct_count") / quality_tokens
                if quality_tokens > 0
                else float("nan")
            ),
            "acc_per_position": [
                correct / count if count > 0 else float("nan")
                for correct, count in zip(
                    vector("correct_per_position"),
                    vector("count_per_position"),
                    strict=False,
                )
            ],
            "lilicorr_ce": scalar("lilicorr_ce_sum")
            / max(scalar("lilicorr_ce_total"), 1.0),
            "lilicorr_penalty": scalar("lilicorr_penalty_sum")
            / max(scalar("lilicorr_penalty_total"), 1.0),
            "lilicorr_eal": (
                scalar("lilicorr_eal_sum") / scalar("lilicorr_eal_total")
                if scalar("lilicorr_eal_total") > 0
                else float("nan")
            ),
            "lilicorr_top1_eal": (
                scalar("lilicorr_top1_eal_sum") / scalar("lilicorr_top1_eal_total")
                if scalar("lilicorr_top1_eal_total") > 0
                else float("nan")
            ),
            "lilicorr_oracle_eal": (
                scalar("lilicorr_oracle_eal_sum") / scalar("lilicorr_oracle_eal_total")
                if scalar("lilicorr_oracle_eal_total") > 0
                else float("nan")
            ),
            "lilicorr_supervised_tokens": scalar("lilicorr_supervised_token_count"),
        }

    def _record_dflash_training_metrics(
        self, loss_dict: dict[str, Any]
    ) -> dict[str, Any]:
        self._last_step_metrics = {}
        if not isinstance(loss_dict.get("diagnostics"), dict):
            return {}
        self._training_metric_steps += 1
        keys, values = self._pack_training_diagnostics(loss_dict)
        if values is None:
            return {}
        reduced = self._reduce_training_metric(values).cpu().tolist()
        self._accumulate_training_diagnostics(keys, reduced)
        self._last_step_metrics = self._summarize_step_metrics(keys, reduced)
        return self._last_step_metrics

    def _reduce_standalone_step_statistics(
        self, loss_dict: dict[str, Any], *, check_grad_graph: bool = False
    ):
        loss_values = [
            loss_dict[name].detach()
            for name in (
                "total_local_vloss",
                "total_local_ploss",
                "local_num_tokens",
            )
        ]
        if check_grad_graph:
            local_graph = (
                loss_dict["v_weight"] * loss_dict["total_local_vloss"]
                + loss_dict["p_weight"] * loss_dict["total_local_ploss"]
            )
            loss_values.append(
                loss_values[2].new_tensor(float(not local_graph.requires_grad))
            )
        loss_values = torch.stack(loss_values)
        keys, diagnostics = self._pack_training_diagnostics(loss_dict)
        if (
            diagnostics is None
            or diagnostics.dtype != loss_values.dtype
            or diagnostics.device != loss_values.device
        ):
            # Preserve the previous precision and behavior for uncommon dtypes.
            self._record_dflash_training_metrics(loss_dict)
            if not check_grad_graph:
                return self._reduce_loss_metrics(*loss_values.unbind())
            reduced, world_size = self._reduce_loss_statistics(loss_values)
        else:
            reduced, world_size = self._reduce_loss_statistics(
                torch.cat([loss_values, diagnostics])
            )
            self._training_metric_steps += 1
            diagnostic_values = reduced[len(loss_values) :].cpu().tolist()
            self._accumulate_training_diagnostics(keys, diagnostic_values)
            self._last_step_metrics = self._summarize_step_metrics(
                keys, diagnostic_values
            )
        if check_grad_graph:
            self._standalone_missing_grad_graph = bool(reduced[3].item())
        return reduced[0], reduced[1], reduced[2], world_size

    def _get_sp_group(self):
        if self._has_mesh_dim("sp"):
            return self.training_device_mesh["sp"].get_group()
        return self.training_process_group

    def _get_dp_group(self):
        if self._has_mesh_dim("dp"):
            return self.training_device_mesh["dp"].get_group()
        return self.data_parallel_process_group

    def _get_sp_world_size(self) -> int:
        if self._has_mesh_dim("sp"):
            return self.training_device_mesh["sp"].size()
        return self.training_group_world_size

    def _get_dp_world_size(self) -> int:
        if self._has_mesh_dim("dp"):
            return self.training_device_mesh["dp"].size()
        return self.dp_group_world_size

    def _get_sp_local_rank(self) -> int:
        if self._has_mesh_dim("sp"):
            return self.training_device_mesh["sp"].get_local_rank()
        return self.rank

    def _get_dp_local_rank(self) -> int:
        if self._has_mesh_dim("dp"):
            return self.training_device_mesh["dp"].get_local_rank()
        return self.dp_rank

    def _resolve_fsdp_config(self):
        # Primary source: actor fsdp config used across PPO training stacks.
        fsdp_config = None
        if hasattr(self.config, "actor"):
            fsdp_config = self.config.actor.get("fsdp_config")
        # Optional fallback for drafter-local overrides.
        if fsdp_config is None:
            fsdp_config = self.config.rollout.drafter.training.get("fsdp_config")
        if fsdp_config is None:
            # When the main model uses Megatron, the actor config has no
            # fsdp_config (it uses megatron.* instead). The drafter defaults to
            # FSDP, so provide a default config for it.
            actor_strategy = ""
            if hasattr(self.config, "actor"):
                actor_strategy = str(
                    getattr(self.config.actor, "strategy", "") or ""
                ).lower()
            if actor_strategy in {"megatron", "mindspeed_megatron"}:
                from verl.workers.config import FSDPEngineConfig

                fsdp_config = FSDPEngineConfig()
                logger.warning(
                    "SPECO drafter: actor strategy=%s has no fsdp_config; "
                    "using default FSDPEngineConfig for drafter training",
                    actor_strategy,
                )
        if fsdp_config is None:
            raise ValueError(
                "FSDP config is missing: expect actor_rollout_ref.actor.fsdp_config or drafter override"
            )
        return fsdp_config

    def _replica_local_bubble_fsdp_requires_orig_params(self) -> bool:
        """Whether the current FSDP1 wrap is the replica-local Bubble path.

        This path intentionally builds drafter FSDP over the rollout replica's
        local training process group instead of the full dp x sp mesh used by
        sync training.  DFlash/DSpark-style drafters can contain a mixed set of
        frozen target/auxiliary parameters and trainable draft parameters.  FSDP
        with ``use_orig_params=False`` rejects such mixed ``requires_grad``
        flatten groups before any training starts, so force original-parameter
        mode only for this narrow replica-local Bubble wrap.
        """

        return bool(
            getattr(self, "_bubble_time_enabled", False)
            and self.training_device_mesh is None
            and self.training_process_group is not None
            and self.training_group_world_size > 1
        )

    def _build_draft_model(self):
        """build draft model"""
        logger.debug(f"[Rank {self.rollout_dp_rank}] Building drafter model...")
        # A rebuilt backend owns a new target-head module and fresh draft
        # embeddings even if the selected logical version did not change, so
        # reset process-lifetime apply markers before optional checkpoint
        # state restoration below.  Only discard pending staged embeddings when
        # rebuilding an already-constructed model (self.model is not None);
        # during initial lazy construction (self.model is None), a prior
        # sync/preflight RPC legitimately staged weights awaiting first
        # activation.
        is_rebuild = self.model is not None
        self._applied_target_lm_head_weight_step = None
        self._reset_target_embedding_apply_markers(clear_pending=is_rebuild)
        # A. 实例化模型（委托给backend）
        pending_target_weight = self._pending_target_lm_head_weight
        if (
            getattr(self.backend, "model_type", None)
            in {
                "eagle3",
                "dflash",
                "dflash2",
                "dspark",
                "dsv4_dspark",
                "domino",
                "lilicorr",
            }
            and torch.is_tensor(pending_target_weight)
            and pending_target_weight.dim() == 2
        ):
            setattr(
                self.backend,
                "_initial_target_lm_head_shape",
                tuple(pending_target_weight.shape),
            )
        else:
            setattr(self.backend, "_initial_target_lm_head_shape", None)

        # DSV4 DSpark supports meta/skip loading and expert parallelism. Both
        # are no-ops for every other drafter backend.
        init_on_meta = bool(
            self.config.rollout.drafter.training.get("init_on_meta", False)
        )
        random_init = bool(
            self.config.rollout.drafter.training.get("dsv4_dspark_random_init", False)
        )
        ep_enabled = self._is_ep_active()
        if self._is_ep_enabled() and not ep_enabled:
            # EP was requested but degraded (single-rank / no process group):
            # make the fallback to the full expert set visible at the boundary.
            logger.warning(
                "DSV4 DSpark EP requested (dsv4_dspark_enable_ep=true) but the "
                "process group is uninitialized or has a single rank; training "
                "on the full expert set without expert parallelism."
            )
        # Under EP every rank must load its OWN released expert slice (the
        # pre-configured model is already sliced), so init_on_meta must not make
        # non-zero ranks skip loading. Short-circuit on the config flags first so
        # runs that opt out never touch process-group queries.
        use_skip_loading = (
            (random_init or init_on_meta)
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and (
                random_init
                or (init_on_meta and dist.get_rank() != 0 and not ep_enabled)
            )
        )
        if ep_enabled and self._drafter_strategy() != "fsdp2":
            raise ValueError(
                "DSV4 DSpark expert parallelism requires "
                "actor_rollout_ref.actor.strategy=fsdp2 (got "
                f"{self._drafter_strategy()!r}); DDP/FSDP1/VeOmni would "
                "all-reduce or mismatch rank-local expert parameters."
            )
        if ep_enabled:
            world_size = dist.get_world_size()
            from verl_speco.backends.dsv4_ep_utils import (
                ensure_ep_divisible,
                resolve_routed_expert_count,
            )
            from verl_speco.models.dsv4_dspark.backbone import moe_ep

            n_experts = resolve_routed_expert_count(self.config)
            experts_per_rank = ensure_ep_divisible(n_experts, world_size)
            moe_ep.configure(
                group=dist.group.WORLD,
                rank=dist.get_rank(),
                size=world_size,
                experts_per_rank=experts_per_rank,
            )
            moe_ep.enable()
        if use_skip_loading:
            self.backend._skip_weight_loading = True
        try:
            raw_model, drafter_model_config = self.backend.build_model()
        finally:
            if use_skip_loading:
                delattr(self.backend, "_skip_weight_loading")

        # FSDP2 loads the full state through fsdp2_load_full_state_dict(), which
        # places only rank 0 on the accelerator during the broadcast. Moving the
        # raw model first would materialize a full drafter replica on every rank
        # and can exhaust NPU memory during checkpoint resume. The EP paths move
        # the model to the device inside apply_ep_only/apply_ep_fsdp2 instead.
        use_fsdp2 = (
            self._drafter_strategy() != "ddp"
            and self.fsdp_device_mesh is not None
            and dist.is_initialized()
        )
        if not use_fsdp2:
            raw_model.to(self.runtime_device)

        # B. 获取全量状态用于 FSDP 初始化

        # C. 模型并行包装
        if (
            self._drafter_strategy() == "ddp"
            and self._full_training_group() is not None
            and self._full_training_world_size() > 1
            and dist.is_initialized()
        ):
            logger.info(
                "[drafter-ddp] wrapping drafter in DDP over %s ranks",
                self._full_training_world_size(),
            )
            self.model = torch.nn.parallel.DistributedDataParallel(
                raw_model,
                process_group=self._full_training_group(),
                find_unused_parameters=self._drafter_ddp_find_unused_parameters(),
                broadcast_buffers=False,
            )
        elif use_fsdp2:
            fsdp_config = self._resolve_fsdp_config()
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                cast_forward_inputs=True,
            )

            fsdp_kwargs = {
                "mesh": self.fsdp_device_mesh,
                "mp_policy": mp_policy,
                "offload_policy": None,
            }
            ep_no_fsdp = bool(
                self.config.rollout.drafter.training.get(
                    "dsv4_dspark_ep_no_fsdp", False
                )
            )
            if ep_enabled and ep_no_fsdp:
                logger.debug(
                    "Building DSV4 DSpark drafter with expert parallelism (no FSDP2)"
                )
                self._apply_ep_only(raw_model)
            elif ep_enabled:
                logger.debug("Building DSV4 DSpark drafter with EP + FSDP2")
                ep_mp_policy = MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16, reduce_dtype=torch.float32
                )
                self._apply_ep_fsdp2(
                    raw_model,
                    # ``apply_ep_fsdp2`` derives the FSDP2 mesh from the trainer's
                    # raw (dp, sp) training mesh itself; only the mp policy is read.
                    {"mp_policy": ep_mp_policy},
                    fsdp_config,
                )
            else:
                logger.debug("Building drafter model with its configured FSDP2 mesh")
                full_state = raw_model.state_dict()
                apply_fsdp2(raw_model, fsdp_kwargs, fsdp_config)

                # Load full state dict using the same mesh as used by drafter FSDP wrapping
                fsdp2_load_full_state_dict(
                    raw_model, full_state, self.fsdp_device_mesh, None
                )
                del full_state
            self.model = raw_model
        elif (
            self.training_process_group is not None
            and self.training_group_world_size > 1
            and dist.is_initialized()
        ):
            fsdp_config = self._resolve_fsdp_config()
            auto_wrap_policy = get_fsdp_wrap_policy(
                module=raw_model, config=fsdp_config.wrap_policy
            )
            mixed_precision = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            )
            sharding_strategy = ShardingStrategy.FULL_SHARD
            process_group = self.training_process_group
            if self.use_native_dp_sp:
                logger.debug(
                    "Building drafter model with native dp x sp hybrid-shard FSDP"
                )
                sharding_strategy = ShardingStrategy.HYBRID_SHARD
                process_group = (
                    self.training_process_group,
                    self.data_parallel_process_group,
                )
            else:
                logger.debug("Building drafter model with subgroup FSDP")
            configured_use_orig_params = bool(fsdp_config.use_orig_params)
            use_orig_params = configured_use_orig_params
            if self._replica_local_bubble_fsdp_requires_orig_params():
                use_orig_params = True
                if not configured_use_orig_params:
                    message = (
                        "[BubbleTime] replica_local_fsdp_callsite_override: "
                        f"rank={self.rank} rollout_dp_rank={self.rollout_dp_rank} "
                        "use_orig_params=False->True "
                        "reason=mixed_requires_grad_requires_use_orig_params"
                    )
                    logger.warning(message)
                    print(message, flush=True)
            self.model = FSDP(
                raw_model,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_device_id(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                process_group=process_group,
                use_orig_params=use_orig_params,
                forward_prefetch=fsdp_config.forward_prefetch,
                cpu_offload=None,
            )
            if self._use_replica_local_bubble_group():
                logger.warning(
                    "[BubbleTime] drafter_parallelism: rank=%s replica_rank=%s "
                    "configured_strategy=%s effective_strategy=fsdp1 "
                    "scope=replica_local group_size=%s",
                    self.rank,
                    self.rollout_dp_rank,
                    self._drafter_strategy(),
                    self.training_group_world_size,
                )
        else:
            logger.debug(
                "Building drafter model without FSDP (standalone/local trainer mode)"
            )
            self.model = raw_model

        # D. 构建优化器和调度器
        drafter_train_config = self._prepare_training_config(self.config.rollout)
        setattr(self.backend, "train_config", drafter_train_config)

        resume_metadata = {}
        resume_state = {}
        resume_setting = drafter_train_config.get(
            "resume_trainer_state_from_checkpoint", None
        )
        if resume_setting is None:
            resume_setting = drafter_train_config.get(
                "resume_lr_scheduler_from_checkpoint", True
            )
        resume_enabled = (
            False
            if resume_setting is None
            else parse_bool_setting(resume_setting, default=False)
        )
        spec_model_path = self.config.rollout.drafter.get("model_path")
        if resume_enabled:
            from verl_speco.trainer.checkpoint import (
                get_drafter_checkpoint_step,
                get_drafter_checkpoint_metadata,
                get_drafter_trainer_state,
            )

            resume_metadata = get_drafter_checkpoint_metadata(spec_model_path)
            resume_state = get_drafter_trainer_state(spec_model_path)
            if (
                not resume_state
                and get_drafter_checkpoint_step(spec_model_path) is not None
            ):
                logger.warning(
                    "[drafter resume] checkpoint=%s has no trainer_state; optimizer and LR scheduler start fresh",
                    spec_model_path,
                )

        resume_optimizer_steps = max(
            int(resume_state.get("optimizer_steps_total", 0) or 0), 0
        )
        resume_training_steps = max(
            int(resume_state.get("training_steps", resume_optimizer_steps) or 0), 0
        )
        with open_dict(drafter_train_config):
            drafter_train_config["_resume_optimizer_steps"] = resume_optimizer_steps

        self.optimizer = self.backend.setup_optimizer(self.model, drafter_train_config)
        restored_trainer_state = None
        restored_optimizer_lrs = None
        if resume_enabled and resume_metadata.get("optimizer") is not None:
            restored_trainer_state = self._load_optimizer_checkpoint(
                spec_model_path, resume_metadata
            )
            restored_optimizer_lrs = [
                float(param_group["lr"]) for param_group in self.optimizer.param_groups
            ]
        self.lr_scheduler = self.backend.setup_scheduler(
            self.optimizer, drafter_train_config
        )
        if restored_trainer_state is not None:
            scheduler_state = restored_trainer_state.get("lr_scheduler")
            if self.lr_scheduler is not None and isinstance(scheduler_state, dict):
                self.lr_scheduler.load_state_dict(scheduler_state)
                restored_optimizer_lrs = [
                    float(lr) for lr in self.lr_scheduler.get_last_lr()
                ]
            if restored_optimizer_lrs is not None:
                if len(restored_optimizer_lrs) != len(self.optimizer.param_groups):
                    raise RuntimeError(
                        "Drafter optimizer checkpoint parameter-group count does not match the current optimizer"
                    )
                for param_group, restored_lr in zip(
                    self.optimizer.param_groups,
                    restored_optimizer_lrs,
                    strict=True,
                ):
                    param_group["lr"] = restored_lr
            for key, expected in (
                ("optimizer_steps_total", resume_optimizer_steps),
                ("training_steps", resume_training_steps),
            ):
                restored_value = int(restored_trainer_state.get(key, expected) or 0)
                if restored_value != expected:
                    raise RuntimeError(
                        f"Drafter checkpoint trainer state mismatch for {key}: "
                        f"metadata={expected} optimizer_checkpoint={restored_value}"
                    )
        self.optimizer_steps_total = resume_optimizer_steps
        self.training_steps = resume_training_steps
        if resume_enabled:
            ckpt_embed_state = (
                restored_trainer_state
                if isinstance(restored_trainer_state, Mapping)
                and (
                    "applied_target_embedding_weight_step" in restored_trainer_state
                    or "has_ever_applied_target_embedding" in restored_trainer_state
                )
                else resume_state
            )
            embed_preserved = bool(
                getattr(
                    self.backend, "_embedding_loaded_from_checkpoint_preserved", False
                )
            )
            if embed_preserved:
                raw_resume_step = resume_metadata.get("step")
                resume_ckpt_step = (
                    int(raw_resume_step)
                    if raw_resume_step is not None
                    and not isinstance(raw_resume_step, bool)
                    else None
                )
                self._reset_target_embedding_apply_markers(
                    checkpoint_trainer_state=ckpt_embed_state,
                    checkpoint_step=resume_ckpt_step,
                )
            else:
                if isinstance(ckpt_embed_state, Mapping) and (
                    ckpt_embed_state.get("applied_target_embedding_weight_step")
                    is not None
                    or ckpt_embed_state.get("has_ever_applied_target_embedding")
                ):
                    logger.warning(
                        "[drafter resume] checkpoint=%s recorded synced embedding "
                        "metadata (%s), but the backend re-seeded embed_tokens from "
                        "the base target checkpoint; keeping apply markers reset "
                        "until a matching actor embedding snapshot is applied.",
                        spec_model_path,
                        ckpt_embed_state.get("applied_target_embedding_weight_step"),
                    )
                self._reset_target_embedding_apply_markers()
        buffer_state_file = (
            resume_metadata.get("buffer_state_file") if resume_enabled else None
        )
        if buffer_state_file:
            buffer_state_path = os.path.join(
                str(spec_model_path), str(buffer_state_file)
            )
            try:
                buffer_state = torch.load(
                    buffer_state_path, map_location="cpu", weights_only=False
                )
                if (
                    not isinstance(buffer_state, dict)
                    or int(buffer_state.get("version", 0)) != 1
                ):
                    raise RuntimeError("invalid buffer state")
                from verl_speco.trainer.checkpoint import (
                    validate_checkpoint_buffer_ownership,
                )

                validate_checkpoint_buffer_ownership(buffer_state)
                self.data_buffer.buffer.clear()
                self.data_buffer.buffer.extend(buffer_state.get("data_buffer", []))
                self.data_buffer._current_step = buffer_state.get("data_buffer_step")
                self.collected_data.clear()
                self.collected_data.extend(buffer_state.get("collected_data", []))
                self.buffer_version = int(buffer_state.get("buffer_version", 0))
                self.current_rl_step = int(buffer_state.get("current_rl_step", 0))
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to restore drafter buffer checkpoint from {buffer_state_path}: {exc}"
                ) from exc
        self.drafter_train_config = drafter_train_config
        self.model_config = drafter_model_config
        self.pad_token_id = int(
            getattr(drafter_model_config, "pad_token_id", self.pad_token_id)
            or self.pad_token_id
        )
        self._apply_pending_target_lm_head_weight()
        if resume_optimizer_steps > 0 or restored_trainer_state is not None:
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            logger.info(
                "[drafter resume] checkpoint=%s optimizer_steps_total=%s training_steps=%s "
                "scheduler_last_epoch=%s lr=%.3e optimizer_state=%s",
                spec_model_path,
                self.optimizer_steps_total,
                self.training_steps,
                getattr(self.lr_scheduler, "last_epoch", None),
                current_lr,
                "restored" if restored_trainer_state is not None else "fresh",
            )

    def _prepare_training_config(self, rollout_config):
        """
        Prepare the training configuration for drafter module.

        Args:
            rollout_config (dict): The rollout configuration.

        Returns:
            dict: The prepared training configuration.
        """
        drafter_train_config = rollout_config["drafter"]["training"].copy()

        # Open the dictionary for modification
        with open_dict(drafter_train_config):
            # Update the configuration with required values
            drafter_train_config.update(
                {
                    "speculative_algorithm": rollout_config["drafter"][
                        "speculative_algorithm"
                    ],
                    "model_path": rollout_config["drafter"]["model_path"],
                    # Preserve explicit drafter offload settings.  In particular,
                    # checkpoint resume may need CPU-resident state until the
                    # training window is activated.
                    "is_offload_optimizer": bool(
                        drafter_train_config.get("is_offload_optimizer", False)
                    ),
                    "is_offload_param": bool(
                        drafter_train_config.get("is_offload_param", False)
                    ),
                    "vloss_weight": 1.0,
                    "ploss_weight": 0.1,
                    "data_augment_std": 0.2,
                }
            )

        return drafter_train_config

    def _is_frozen_publish_param(self, name: str) -> bool:
        """Return whether a drafter state entry should be excluded from hot publish."""

        if "vat_objective.accept_head." in name:
            return True
        if name == "embed_tokens.weight" or name.endswith(".embed_tokens.weight"):
            # Only backends that actively fine-tune draft embeddings (P-EAGLE)
            # own embed_tokens for rollout hot-publish. When
            # sync_target_embeddings=True with frozen draft embeddings, the
            # rollout engine receives the latest post-update step N+1 embedding
            # directly via Actor weight sync before drafter hot-publish runs;
            # hot-publishing the drafter's pre-update step N copy would roll
            # back shared target embeddings (and tied lm_head) or lag unshared
            # copies behind step N+1. Offline checkpoints still persist it.
            return not getattr(self.backend, "trains_draft_embeddings", False)
        if any(frozen_name in name for frozen_name in self._frozen_param_names):
            return True
        if (
            getattr(self.backend, "model_type", None) == "dspark"
            and "confidence_head." in name
        ):
            # VAT can train this head with the ordinary confidence loss disabled.
            draft_model, _ = self._get_pretrained_export_model()
            return not any(
                param.requires_grad
                for param in draft_model.confidence_head.parameters()
            )
        return False

    def _get_full_model_state_dict(self) -> dict[str, torch.Tensor]:
        """Return an unsharded state dict for the wrapped drafter model.

        DDP holds a full replica on every rank, so its inner module state dict
        is already complete. Route it explicitly before the FSDP check: online
        DDP also has a non-null ``training_device_mesh``, and sending a DDP
        module through the FSDP2 state-dict API raises ``NotImplementedError``
        on weight publication and checkpoint export.
        """
        if self._is_ddp_wrapped():
            return self.model.module.state_dict()
        if isinstance(self.model, FSDP) or (
            self.training_device_mesh is not None and dist.is_initialized()
        ):
            return get_fsdp_full_state_dict(
                self.model, offload_to_cpu=True, rank0_only=True
            )
        if hasattr(self.model, "module"):
            return self.model.module.state_dict()
        return self.model.state_dict()

    def _get_trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Get floating state dict entries excluding weights shared with the target model."""
        if (
            isinstance(self.model, FSDP)
            and self._use_replica_local_bubble_group()
            and getattr(self.backend, "model_type", None) == "dspark"
        ):
            return self._get_bubble_fsdp1_publish_state()
        if (
            getattr(self, "_bubble_time_enabled", False)
            and self.training_device_mesh is not None
            and not isinstance(self.model, FSDP)
            and not self._is_ddp_wrapped()
        ):
            # FSDP2 allows gathering individual DTensors. Frozen embeddings
            # need no hot update, so avoid gathering them merely to discard them.
            result = {}
            for name, tensor in self.model.state_dict().items():
                if (
                    not torch.is_floating_point(tensor)
                    or self._is_frozen_publish_param(name)
                    or (
                        "lm_head.weight" in name
                        and not getattr(self.backend, "trains_draft_lm_head", False)
                    )
                ):
                    continue
                full_tensor = (
                    tensor.detach().full_tensor()
                    if callable(getattr(tensor, "full_tensor", None))
                    else tensor.detach()
                )
                if self.rank == 0:
                    result[name] = full_tensor.cpu().contiguous()
            return result
        full_state_dict = self._get_full_model_state_dict()
        if not full_state_dict:
            return {}
        trainable_state_dict = {}

        for name, param in full_state_dict.items():
            # EAGLE3 vocab mapping buffers are static and can break SGLang hot update device assumptions.
            if isinstance(param, torch.Tensor) and not torch.is_floating_point(param):
                logger.debug(
                    f"Skipping non-floating drafter state: {name}, dtype={param.dtype}"
                )
                continue
            # Backends whose draft owns an lm_head (EAGLE-3, P-EAGLE) publish it;
            # the block drafters read logits off the target head, so theirs stays out.
            if self._is_frozen_publish_param(name) or (
                "lm_head.weight" in name
                and not getattr(self.backend, "trains_draft_lm_head", False)
            ):
                logger.debug(f"Skipping frozen parameter: {name}")
                continue
            trainable_state_dict[name] = param

        return trainable_state_dict

    def _get_bubble_fsdp1_publish_state(self) -> dict[str, torch.Tensor]:
        """Copy only publishable weights while subgroup full params are exposed.

        FSDP1 still gathers its flat parameters, including frozen entries in
        the same flat buffer. Avoid copying those frozen entries to CPU merely
        to discard them, and cast before transfer rather than on the host.
        Checkpoint and Sync export retain their original state-dict paths.
        """
        from verl_speco.trainer.gpu_transfer import gpu_transfer_enabled

        config = self.config.rollout.drafter.training
        batch_copy = gpu_transfer_enabled(config, "gpu_publish_cast_before_copy")
        copy_budget_mib = config.get("gpu_publish_fsdp1_copy_budget_mib", 256)
        if type(copy_budget_mib) is not int or copy_budget_mib < 0:
            raise ValueError(
                "gpu_publish_fsdp1_copy_budget_mib must be a nonnegative integer"
            )
        copy_budget_bytes = copy_budget_mib * 1024 * 1024
        batch_copy = batch_copy and copy_budget_bytes > 0
        dtype = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }.get(config.get("publish_dtype"))
        patterns = config.get("publish_param_name_patterns")
        if isinstance(patterns, str):
            patterns = [patterns]
        result = {}
        copied_bytes = 0
        skipped_bytes = 0
        leader = self._is_checkpoint_leader()
        pending_bytes = 0
        pending_devices: set[torch.device] = set()
        cast_seconds = 0.0
        copy_seconds = 0.0
        wait_seconds = 0.0

        def finish_copies():
            nonlocal pending_bytes, wait_seconds
            if pending_devices:
                started = time.perf_counter()
                for device in pending_devices:
                    current_stream_sync(device)
                wait_seconds += time.perf_counter() - started
                pending_devices.clear()
                pending_bytes = 0

        def copy_entry(name, tensor):
            nonlocal copied_bytes, skipped_bytes, pending_bytes
            nonlocal cast_seconds, copy_seconds
            name = name.replace("_fsdp_wrapped_module.", "")
            skip = (
                not torch.is_floating_point(tensor)
                or self._is_frozen_publish_param(name)
                or (
                    "lm_head.weight" in name
                    and not getattr(self.backend, "trains_draft_lm_head", False)
                )
                or (
                    patterns
                    and not any(fnmatch.fnmatch(name, pattern) for pattern in patterns)
                )
            )
            if skip:
                skipped_bytes += tensor.numel() * tensor.element_size()
            elif leader:
                value = tensor.detach()
                started = time.perf_counter()
                if dtype is not None:
                    value = value.to(dtype=dtype)
                cast_seconds += time.perf_counter() - started
                size_bytes = value.numel() * value.element_size()
                non_blocking = (
                    batch_copy
                    and is_accelerator_device(value.device)
                    and value.is_contiguous()
                    and size_bytes <= copy_budget_bytes
                )
                if not non_blocking or pending_bytes + size_bytes > copy_budget_bytes:
                    finish_copies()
                if non_blocking:
                    pending_devices.add(value.device)
                    pending_bytes += size_bytes
                started = time.perf_counter()
                value = value.to(
                    device="cpu", copy=True, non_blocking=non_blocking
                ).contiguous()
                copy_seconds += time.perf_counter() - started
                result[name] = value
                copied_bytes += size_bytes

        started = time.perf_counter()
        with FSDP.summon_full_params(
            self.model,
            recurse=True,
            writeback=False,
            rank0_only=False,
            offload_to_cpu=False,
        ):
            gather_seconds = time.perf_counter() - started
            try:
                for name, tensor in self.model.named_parameters(remove_duplicate=False):
                    copy_entry(name, tensor)
                for prefix, module in self.model.named_modules(remove_duplicate=False):
                    for name, tensor in module._buffers.items():
                        if (
                            tensor is not None
                            and name not in module._non_persistent_buffers_set
                        ):
                            copy_entry(f"{prefix}.{name}" if prefix else name, tensor)
            finally:
                # Full parameter storage must survive every outstanding device copy.
                finish_copies()
            release_started = time.perf_counter()
        release_seconds = time.perf_counter() - release_started
        logger.warning(
            "[BubbleTime] publish_trainable_only_export: rank=%s leader=%s "
            "copied_bytes=%s skipped_bytes=%s entries=%s elapsed_s=%.4f "
            "gather_s=%.4f cast_submit_s=%.4f host_copy_s=%.4f "
            "copy_wait_s=%.4f release_s=%.4f",
            self.rank,
            leader,
            copied_bytes,
            skipped_bytes,
            len(result),
            time.perf_counter() - started,
            gather_seconds,
            cast_seconds,
            copy_seconds,
            wait_seconds,
            release_seconds,
        )
        return result

    def _get_full_export_state_dict(self) -> dict[str, torch.Tensor]:
        """Get a complete CPU state dict for offline drafter export.

        Unlike `_get_trainable_state_dict`, this keeps frozen parameters and
        persistent buffers such as vocab mappings. It is intentionally not used
        by hot publish.
        """
        full_state_dict = self._get_full_model_state_dict()
        if not full_state_dict:
            return {}
        return {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in full_state_dict.items()
            if isinstance(tensor, torch.Tensor)
        }

    def _get_pretrained_export_model(self):
        model = self.model.module if hasattr(self.model, "module") else self.model
        # Trainer wrappers (the DFlash family and P-EAGLE) keep the exportable
        # draft as ``draft_model``; the checkpoint must hold the draft itself, so
        # unwrap whenever a wrapper is present rather than per backend type.
        draft_model = getattr(model, "draft_model", None)
        if draft_model is not None:
            return draft_model, (
                "draft_model.",
                "module.draft_model.",
                "_orig_mod.draft_model.",
            )
        return model, ()

    def _get_pretrained_export_state_dict(self) -> dict[str, torch.Tensor]:
        full_state_dict = self._get_full_export_state_dict()
        if not full_state_dict:
            return {}

        _, strip_prefixes = self._get_pretrained_export_model()
        if not strip_prefixes:
            return full_state_dict

        stripped_state_dict = {}
        for name, tensor in full_state_dict.items():
            stripped_name = None
            for prefix in strip_prefixes:
                if name.startswith(prefix):
                    stripped_name = name[len(prefix) :]
                    break
            if stripped_name is not None:
                stripped_state_dict[stripped_name] = tensor

        return stripped_state_dict or full_state_dict

    def _is_checkpoint_leader(self) -> bool:
        if self._use_replica_local_bubble_group():
            return self._get_sp_local_rank() == 0
        return self.rollout_dp_rank == 0 and self._get_sp_local_rank() == 0

    def _use_replica_local_bubble_group(self) -> bool:
        return bool(
            getattr(self, "_bubble_time_enabled", False)
            and self.training_device_mesh is None
            and self.training_process_group is not None
        )

    def _infer_pretrained_save_kwargs(self) -> dict[str, Any]:
        # Save as HuggingFace-compatible PyTorch weights so SGLang and the
        # drafter trainer can load the checkpoint directory directly.
        save_kwargs: dict[str, Any] = {"safe_serialization": False}
        spec_model_path = self.config.rollout.drafter.model_path
        if not spec_model_path or not os.path.isdir(spec_model_path):
            return save_kwargs

        shard_files = []
        for index_path in sorted(
            glob.glob(os.path.join(spec_model_path, "*.index.json"))
        ):
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    index_json = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    "Failed to inspect drafter weight index %s: %s", index_path, exc
                )
                continue
            shard_files.extend(index_json.get("weight_map", {}).values())

        if shard_files:
            unique_shards = sorted(set(shard_files))
            shard_sizes = []
            for shard in unique_shards:
                shard_path = os.path.join(spec_model_path, shard)
                if os.path.exists(shard_path):
                    shard_sizes.append(os.path.getsize(shard_path))
            if len(unique_shards) > 1 and shard_sizes:
                save_kwargs["max_shard_size"] = max(shard_sizes)
        return save_kwargs

    def _copy_drafter_auxiliary_files(self, output_dir: str) -> None:
        spec_model_path = self.config.rollout.drafter.model_path
        if not spec_model_path or not os.path.isdir(spec_model_path):
            return
        for filename in ("generation_config.json",):
            src = os.path.join(spec_model_path, filename)
            dst = os.path.join(output_dir, filename)
            if os.path.exists(src) and not os.path.exists(dst):
                try:
                    shutil.copy2(src, dst)
                except OSError as exc:
                    logger.warning(
                        "Failed to copy drafter %s to full checkpoint: %s",
                        filename,
                        exc,
                    )

    def _clear_existing_pretrained_weight_files(self, output_dir: str) -> None:
        for pattern in (
            "model.safetensors",
            "model-*.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model-*.bin",
            "pytorch_model.bin.index.json",
            "model.pt",
        ):
            for path in glob.glob(os.path.join(output_dir, pattern)):
                try:
                    os.remove(path)
                except OSError as exc:
                    logger.warning(
                        "Failed to remove stale drafter checkpoint file %s: %s",
                        path,
                        exc,
                    )

    @staticmethod
    def _atomic_torch_save(payload: Any, output_path: str) -> None:
        temporary_path = f"{output_path}.tmp-{os.getpid()}"
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, output_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    @staticmethod
    def _atomic_json_dump(payload: dict[str, Any], output_path: str) -> None:
        temporary_path = f"{output_path}.tmp-{os.getpid()}"
        try:
            with open(temporary_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary_path, output_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    def _checkpoint_process_group(self):
        if not dist.is_initialized():
            return None
        if self._use_flattened_drafter_fsdp_mesh():
            return self.fsdp_device_mesh.get_group()
        group = self._get_sp_group()
        if group is None:
            raise RuntimeError(
                "Drafter checkpoint requires an explicit SP process group"
            )
        return group

    def _sync_checkpoint_phase_error(
        self, error: Optional[BaseException], phase: str
    ) -> None:
        group = self._checkpoint_process_group()
        if group is None:
            if error is not None:
                raise RuntimeError(
                    f"Drafter checkpoint {phase} failed: {error}"
                ) from error
            return

        failure = torch.tensor(
            [1 if error is not None else 0],
            dtype=torch.int32,
            device=self.runtime_device,
        )
        dist.all_reduce(failure, op=dist.ReduceOp.MAX, group=group)
        if int(failure.item()) != 0:
            if error is not None:
                raise RuntimeError(
                    f"Drafter checkpoint {phase} failed: {error}"
                ) from error
            raise RuntimeError(f"Drafter checkpoint {phase} failed on another SP rank")

    def _dump_ep_expert_slices_or_fail(self, checkpoint_path: str) -> None:
        """Dump this rank's EP expert slice, failing all ranks on any error.

        The leader's main checkpoint only contains its own expert slice, so
        every EP rank's ``ep_experts/rank_<r>.pt`` file is required to
        reconstruct the drafter. Capturing a local write failure and then
        all-reducing a failure flag over the checkpoint group guarantees that:

        * one rank's disk/permission/I/O error fails the whole checkpoint
          instead of silently producing an incomplete one; and
        * the failing rank does not raise before the other ranks enter the
          subsequent save collectives (which would hang them).

        Only a checkpoint that reaches the later save phases can be reported as
        successfully saved.
        """
        if not self._is_ep_active():
            return

        error: BaseException | None = None
        try:
            slice_path = self._dump_local_expert_slices(checkpoint_path)
            if not slice_path:
                error = RuntimeError(
                    "EP expert slice dump produced no file; the checkpoint "
                    "would not be reconstructable"
                )
            elif not os.path.exists(slice_path):
                error = RuntimeError(
                    f"EP expert slice disappeared after write: {slice_path}"
                )
        except Exception as exc:  # noqa: BLE001
            error = exc
        # Collective failure: every participating rank raises together, and the
        # original exception is preserved on the rank that observed it.
        self._sync_checkpoint_phase_error(error, "EP expert slice dump")

    def _save_optimizer_checkpoint(self, checkpoint_path: str) -> dict[str, Any]:
        if self.optimizer is None:
            raise RuntimeError("Cannot save drafter optimizer before it is initialized")

        optimizer_path = os.path.join(checkpoint_path, "optimizer")
        temporary_path = os.path.join(checkpoint_path, "optimizer.incomplete")
        metadata_path = os.path.join(checkpoint_path, "metadata.json")
        trainer_state_file = "trainer_state.pt"
        is_leader = self._is_checkpoint_leader()

        prepare_error = None
        if is_leader:
            try:
                os.makedirs(checkpoint_path, exist_ok=True)
                if os.path.exists(metadata_path):
                    os.remove(metadata_path)
                shutil.rmtree(temporary_path, ignore_errors=True)
                shutil.rmtree(optimizer_path, ignore_errors=True)
            except Exception as exc:  # noqa: BLE001
                prepare_error = exc
        self._sync_checkpoint_phase_error(prepare_error, "prepare")

        save_error = None
        try:
            import torch.distributed.checkpoint as dcp
            from verl_speco.trainer.auxiliary_state import DrafterAuxiliaryState

            auxiliary = DrafterAuxiliaryState(self.model)
            has_auxiliary = bool(auxiliary.state_dict())

            storage_writer = None
            if getattr(self, "_standalone_retention_keep_last", 0):
                from verl_speco.trainer.checkpoint import (
                    standalone_optimizer_storage_writer,
                )

                storage_writer = standalone_optimizer_storage_writer(temporary_path)
            dcp.save(
                {
                    **({"auxiliary_model": auxiliary} if has_auxiliary else {}),
                    "optimizer": _DrafterOptimizerState(
                        self.model,
                        self.optimizer,
                        self._checkpoint_process_group()
                        if self._use_replica_local_bubble_group()
                        else None,
                    ),
                },
                checkpoint_id=temporary_path,
                storage_writer=storage_writer,
                process_group=self._checkpoint_process_group(),
            )
        except Exception as exc:  # noqa: BLE001
            save_error = exc
        self._sync_checkpoint_phase_error(save_error, "optimizer save")

        finalize_error = None
        if is_leader:
            try:
                self._atomic_torch_save(
                    {
                        "version": 1,
                        "optimizer_steps_total": int(self.optimizer_steps_total),
                        "training_steps": int(self.training_steps),
                        "lr_scheduler": self.lr_scheduler.state_dict()
                        if self.lr_scheduler is not None
                        else None,
                    },
                    os.path.join(temporary_path, trainer_state_file),
                )
                os.replace(temporary_path, optimizer_path)
            except Exception as exc:  # noqa: BLE001
                finalize_error = exc
        self._sync_checkpoint_phase_error(finalize_error, "optimizer finalize")

        manifest = {
            "format": "torch_distributed_checkpoint",
            "path": "optimizer",
            "trainer_state_file": trainer_state_file,
            "save_sp_world_size": int(self._get_sp_world_size()),
            "save_dp_world_size": int(self._get_dp_world_size()),
            "save_fsdp_shard_world_size": int(
                self.fsdp_device_mesh.size() if self.fsdp_device_mesh is not None else 1
            ),
        }
        if has_auxiliary:
            manifest["auxiliary_model"] = True
        if is_leader:
            try:
                total_bytes = sum(
                    os.path.getsize(os.path.join(root, filename))
                    for root, _, filenames in os.walk(optimizer_path)
                    for filename in filenames
                )
                logger.info(
                    "[drafter checkpoint] optimizer saved path=%s size_gib=%.2f sp=%s dp=%s",
                    optimizer_path,
                    total_bytes / (1024**3),
                    self._get_sp_world_size(),
                    self._get_dp_world_size(),
                )
            except OSError as exc:
                logger.warning(
                    "Unable to measure drafter optimizer checkpoint size at %s: %s",
                    optimizer_path,
                    exc,
                )
        return manifest

    def _load_optimizer_checkpoint(
        self, checkpoint_path: str, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        from verl_speco.trainer.checkpoint import get_drafter_optimizer_checkpoint_path

        optimizer_path = get_drafter_optimizer_checkpoint_path(checkpoint_path)
        if optimizer_path is None:
            raise RuntimeError(
                f"Drafter checkpoint metadata declares no optimizer state: {checkpoint_path}"
            )

        try:
            import torch.distributed.checkpoint as dcp
            from verl_speco.trainer.auxiliary_state import DrafterAuxiliaryState

            auxiliary = DrafterAuxiliaryState(self.model)
            if auxiliary.state_dict():
                if not metadata["optimizer"].get("auxiliary_model", False):
                    raise ValueError(
                        "Checkpoint is missing VAT acceptance-head weights; "
                        "disable resume_trainer_state_from_checkpoint to start fresh"
                    )
                # Restore auxiliary parameters before applying their optimizer moments.
                dcp.load(
                    {"auxiliary_model": auxiliary},
                    checkpoint_id=optimizer_path,
                    process_group=self._checkpoint_process_group(),
                )

            dcp.load(
                {
                    "optimizer": _DrafterOptimizerState(
                        self.model,
                        self.optimizer,
                        self._checkpoint_process_group()
                        if self._use_replica_local_bubble_group()
                        else None,
                    )
                },
                checkpoint_id=optimizer_path,
                process_group=self._checkpoint_process_group(),
            )
            trainer_state_file = metadata["optimizer"]["trainer_state_file"]
            trainer_state_path = os.path.join(optimizer_path, trainer_state_file)
            try:
                trainer_state = torch.load(
                    trainer_state_path, map_location="cpu", weights_only=False
                )
            except TypeError:
                trainer_state = torch.load(trainer_state_path, map_location="cpu")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to restore drafter optimizer checkpoint from {optimizer_path}: {exc}"
            ) from exc

        if (
            not isinstance(trainer_state, dict)
            or int(trainer_state.get("version", 0) or 0) != 1
        ):
            raise RuntimeError(f"Invalid drafter trainer state in {trainer_state_path}")
        # Other DP replicas may still be reading the shared DCP files. Trim
        # only process-local staging here; file-cache eviction is save-only.
        release_checkpoint_host_memory()
        return trainer_state

    def _save_pretrained_checkpoint_async(
        self,
        checkpoint_path: str,
        step: int,
        optimizer_manifest: dict[str, Any],
        *,
        defer_completion: bool = False,
    ):
        if self._pending_full_checkpoint_future is not None:
            if not self._pending_full_checkpoint_future.done():
                logger.warning(
                    "[Rank %s] Previous drafter checkpoint save is still running; skip step=%s",
                    self.rank,
                    step,
                )
                return None
            try:
                self._pending_full_checkpoint_future.result()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "Previous full drafter checkpoint save failed"
                ) from exc
            self._pending_full_checkpoint_future = None

        export_started = time.perf_counter()
        export_model, _ = self._get_pretrained_export_model()
        model_state_dict = self._get_pretrained_export_state_dict()
        export_elapsed = time.perf_counter() - export_started
        if not self._is_checkpoint_leader() or not model_state_dict:
            return None
        if not hasattr(export_model, "save_pretrained"):
            raise TypeError(
                f"Drafter export model does not support save_pretrained: {type(export_model)}"
            )

        from verl_speco.trainer.checkpoint import format_checkpoint_memory_snapshot

        logger.warning(
            "[drafter checkpoint] step=%s phase=export elapsed=%.2fs tensors=%s %s",
            step,
            export_elapsed,
            len(model_state_dict),
            format_checkpoint_memory_snapshot(),
        )

        save_kwargs = self._infer_pretrained_save_kwargs()
        metadata_path = os.path.join(checkpoint_path, "metadata.json")
        buffer_state = self._speco_checkpoint_buffer_state()
        buffer_state_file = "buffer_state.pt" if buffer_state is not None else None
        trainer_state = {
            "version": 2,
            "optimizer_steps_total": int(self.optimizer_steps_total),
            "training_steps": int(self.training_steps),
            "lr_scheduler_last_epoch": (
                int(self.lr_scheduler.last_epoch)
                if self.lr_scheduler is not None
                else None
            ),
            "current_lr": (
                float(self.optimizer.param_groups[0]["lr"])
                if self.optimizer is not None and self.optimizer.param_groups
                else None
            ),
        }
        applied_embed_step = getattr(
            self, "_applied_target_embedding_weight_step", None
        )
        if (
            bool(getattr(self, "_has_ever_applied_target_embedding", False))
            or applied_embed_step is not None
        ):
            trainer_state["has_ever_applied_target_embedding"] = True
            if applied_embed_step is not None:
                trainer_state["applied_target_embedding_weight_step"] = int(
                    applied_embed_step
                )

        def _write_full_checkpoint():
            write_started = time.perf_counter()
            checkpoint_complete = False
            write_result = None
            try:
                os.makedirs(checkpoint_path, exist_ok=True)
                self._clear_existing_pretrained_weight_files(checkpoint_path)
                export_model.save_pretrained(
                    checkpoint_path, state_dict=model_state_dict, **save_kwargs
                )
                self._copy_drafter_auxiliary_files(checkpoint_path)
                if buffer_state_file is not None:
                    self._atomic_torch_save(
                        buffer_state, os.path.join(checkpoint_path, buffer_state_file)
                    )
                self._atomic_json_dump(
                    {
                        "step": step,
                        "format": "pretrained_drafter_checkpoint",
                        "serialization": "pytorch",
                        "complete": not defer_completion,
                        "trainer_state": trainer_state,
                        "optimizer": optimizer_manifest,
                        "buffer_state_file": buffer_state_file,
                    },
                    metadata_path,
                )
                checkpoint_complete = True
                write_elapsed = time.perf_counter() - write_started
                logger.warning(
                    "[drafter checkpoint] step=%s phase=write elapsed=%.2fs %s",
                    step,
                    write_elapsed,
                    format_checkpoint_memory_snapshot(),
                )
                write_result = {
                    "export_elapsed": export_elapsed,
                    "write_elapsed": write_elapsed,
                }
            finally:
                model_state_dict.clear()
                reclaim = release_checkpoint_host_memory(
                    checkpoint_path if checkpoint_complete else None,
                    drop_file_cache=checkpoint_complete,
                )
                logger.warning(
                    "[drafter checkpoint] step=%s phase=reclaim elapsed=%.2fs files=%s failed=%s %s",
                    step,
                    reclaim["elapsed_sec"],
                    reclaim["files_advised"],
                    reclaim["files_failed"],
                    format_checkpoint_memory_snapshot(),
                )
                if write_result is not None:
                    write_result["reclaim_elapsed"] = reclaim["elapsed_sec"]
            return write_result

        if self._full_checkpoint_executor is None:
            self._full_checkpoint_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="drafter-full-ckpt"
            )
        future = self._full_checkpoint_executor.submit(_write_full_checkpoint)
        self._pending_full_checkpoint_future = future
        logger.debug(
            "[Rank %s] Scheduled drafter checkpoint export to %s",
            self.rank,
            checkpoint_path,
        )
        return future

    def _save_checkpoint_async(
        self,
        step: int,
        optimizer_manifest: dict[str, Any],
        is_final: bool = False,
        *,
        defer_completion: bool = False,
    ):
        """Asynchronously save a directly loadable drafter checkpoint.

        Args:
            step: Current training step
            is_final: Whether this is the final checkpoint during cleanup
            defer_completion: Write metadata with ``complete=false`` so a caller
                can publish it after additional checkpoint finalization.

        Returns:
            Future object for the background save, or None on non-leader ranks
        """
        if not self.checkpoint_dir:
            return None

        checkpoint_path = os.path.join(self.checkpoint_dir, f"draft_step_{step}")
        return self._save_pretrained_checkpoint_async(
            checkpoint_path,
            step,
            optimizer_manifest,
            defer_completion=defer_completion,
        )

    def _speco_checkpoint_buffer_state(self) -> dict[str, Any] | None:
        if not self.use_data_buffer:
            return None
        state = {
            "version": 1,
            "buffer_version": int(self.buffer_version),
            "current_rl_step": int(self.current_rl_step),
            "data_buffer_step": self.data_buffer._current_step,
            "data_buffer": list(self.data_buffer.buffer),
            "collected_data": list(self.collected_data),
        }
        from verl_speco.trainer.checkpoint import validate_checkpoint_buffer_ownership

        validate_checkpoint_buffer_ownership(state)
        return state

    def save_checkpoint(
        self,
        step: int,
        wait: bool = True,
        *,
        defer_completion: bool = False,
    ) -> dict[str, Any]:
        if not self.checkpoint_dir:
            return {"saved": False, "reason": "missing_checkpoint_dir"}

        checkpoint_started = time.perf_counter()
        checkpoint_path = os.path.join(self.checkpoint_dir, f"draft_step_{int(step)}")
        # Expert-parallel ranks each hold a disjoint expert slice; dump every
        # rank's slice before the leader-only export so the drafter can be
        # reconstructed completely offline. A slice failure fails the checkpoint
        # collectively instead of silently saving an incomplete one.
        self._dump_ep_expert_slices_or_fail(checkpoint_path)
        if (
            self.rollout_dp_rank != 0
            and not self._use_flattened_drafter_fsdp_mesh()
            and not self._use_replica_local_bubble_group()
        ):
            return {
                "saved": False,
                "path": checkpoint_path,
                "reason": "not_checkpoint_replica",
            }
        if self._is_checkpoint_leader():
            from verl_speco.trainer.checkpoint import format_checkpoint_memory_snapshot

            logger.warning(
                "[drafter checkpoint] step=%s phase=start path=%s %s",
                step,
                checkpoint_path,
                format_checkpoint_memory_snapshot(),
            )
        pending_full_checkpoint = getattr(self, "_pending_full_checkpoint_future", None)
        previous_error = None
        if self._is_checkpoint_leader() and pending_full_checkpoint is not None:
            try:
                pending_full_checkpoint.result(
                    timeout=getattr(self, "_standalone_checkpoint_timeout", None)
                )
            except Exception as exc:  # noqa: BLE001
                previous_error = exc
            finally:
                if pending_full_checkpoint.done():
                    self._pending_full_checkpoint_future = None
        self._sync_checkpoint_phase_error(previous_error, "previous save wait")

        if self.model is None:
            self._build_draft_model()

        first_param = next(self.model.parameters(), None)
        was_on_device = (
            first_param is not None and first_param.device.type == device_name
        )
        is_fsdp_wrapped = (
            isinstance(self.model, FSDP) or self.training_device_mesh is not None
        )
        load_elapsed = 0.0
        if is_fsdp_wrapped and not was_on_device:
            load_started = time.perf_counter()
            load_fsdp_model_to_gpu(self.model)
            load_elapsed = time.perf_counter() - load_started

        future = None
        optimizer_manifest = None
        optimizer_elapsed = 0.0
        export_elapsed = 0.0
        write_elapsed = 0.0
        offload_elapsed = 0.0
        reclaim_elapsed = 0.0
        try:
            optimizer_started = time.perf_counter()
            optimizer_manifest = self._save_optimizer_checkpoint(checkpoint_path)
            optimizer_elapsed = time.perf_counter() - optimizer_started
            if self._is_checkpoint_leader():
                from verl_speco.trainer.checkpoint import (
                    format_checkpoint_memory_snapshot,
                )

                logger.warning(
                    "[drafter checkpoint] step=%s phase=optimizer elapsed=%.2fs %s",
                    step,
                    optimizer_elapsed,
                    format_checkpoint_memory_snapshot(),
                )
            future = self._save_checkpoint_async(
                int(step),
                optimizer_manifest,
                defer_completion=defer_completion,
            )
            if wait and future is not None:
                try:
                    write_result = future.result(
                        timeout=getattr(self, "_standalone_checkpoint_timeout", None)
                    )
                finally:
                    if future.done():
                        self._pending_full_checkpoint_future = None
                if isinstance(write_result, dict):
                    export_elapsed = float(
                        write_result.get("export_elapsed", 0.0) or 0.0
                    )
                    write_elapsed = float(write_result.get("write_elapsed", 0.0) or 0.0)
                    reclaim_elapsed = float(
                        write_result.get("reclaim_elapsed", 0.0) or 0.0
                    )
        finally:
            if is_fsdp_wrapped and not was_on_device:
                offload_started = time.perf_counter()
                offload_fsdp_model_to_cpu(self.model)
                offload_elapsed = time.perf_counter() - offload_started
            # The full-checkpoint writer already clears its state dict and
            # reclaims once. Ranks without a full-weight write still need one
            # local cleanup for optimizer/export staging.
            if future is None:
                reclaim = release_checkpoint_host_memory()
                reclaim_elapsed = reclaim["elapsed_sec"]

        if self._is_checkpoint_leader():
            from verl_speco.trainer.checkpoint import format_checkpoint_memory_snapshot

            logger.warning(
                "[drafter checkpoint] step=%s phase=complete total=%.2fs load=%.2fs "
                "optimizer=%.2fs export=%.2fs write=%.2fs offload=%.2fs reclaim=%.2fs %s",
                step,
                time.perf_counter() - checkpoint_started,
                load_elapsed,
                optimizer_elapsed,
                export_elapsed,
                write_elapsed,
                offload_elapsed,
                reclaim_elapsed,
                format_checkpoint_memory_snapshot(),
            )

        if future is None:
            reason = "optimizer_shard_saved"
        elif wait:
            reason = "saved"
        else:
            reason = "scheduled"
        return {
            "saved": optimizer_manifest is not None,
            "path": checkpoint_path,
            "reason": reason,
        }

    def wait_checkpoint(self) -> dict[str, Any]:
        pending_full_checkpoint = getattr(self, "_pending_full_checkpoint_future", None)
        if pending_full_checkpoint is None:
            return {
                "waited": False,
                "completed": True,
                "reason": "no_pending_checkpoint",
            }
        try:
            pending_full_checkpoint.result()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pending full drafter checkpoint save failed: %s", exc)
            return {
                "waited": True,
                "completed": False,
                "reason": "failed",
                "error": str(exc),
            }
        finally:
            self._pending_full_checkpoint_future = None
        return {"waited": True, "completed": True, "reason": "completed"}

    @contextmanager
    def _residency_stage(self, phase: str, stage: str):
        """Measure host wall time without adding device or distributed fences.

        Transfers may be asynchronous: their queued work can be charged to a
        later existing synchronization. These are diagnostic spans, not isolated
        device transfer durations, and must not change exception handling.
        """
        started = time.perf_counter()
        try:
            yield
        finally:
            timings = getattr(self, f"_last_{phase}_stage_timings")
            timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - started

    def _record_gpu_transfer(self, scope, stats):
        metrics = getattr(self, "_gpu_transfer_metrics", None)
        if metrics is None:
            metrics = self._gpu_transfer_metrics = {}
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                name = (
                    f"timing_s/drafter_gpu_{scope}_{key[:-2]}"
                    if key.endswith("_s")
                    else f"drafter/gpu_{scope}_{key}"
                )
                metrics[name] = value
        # Numeric step metrics above remain available without duplicating their
        # successful payloads in every rank's warning log. Keep fallbacks visible.
        fallback = stats.get("fallback_reason") not in (None, "none")
        level = logging.WARNING if fallback else logging.DEBUG
        if logger.isEnabledFor(level):
            logger.log(
                level,
                "[drafter gpu transfer] rank=%s step=%s scope=%s details=%s",
                self.rank,
                getattr(self, "current_rl_step", None),
                scope,
                json.dumps(stats, sort_keys=True),
            )

    async def activate_training_model(
        self, *, participating_worker_ids: Any = None
    ) -> bool:
        # 将模型和优化器状态从CPU加载到GPU，激活草稿模型进入训练状态
        start_ts = time.time()
        self.last_activation_error = None
        self._last_activation_stage_timings: dict[str, float] = {}
        self._gpu_transfer_metrics = {}
        activation_stage = "enter"

        def timed(stage, operation):
            started = time.perf_counter()
            try:
                return operation()
            finally:
                if getattr(self, "_bubble_time_enabled", False):
                    stage = {
                        "apply_active_head": "head_apply",
                        "apply_active_embeddings": "embeddings_apply",
                        "apply_host_head": "host_head_apply",
                        "build_model": "model_build",
                        "load_model": "model_restore",
                        "load_optimizer": "optimizer_restore",
                        "load_target_head": "head_move",
                        "apply_device_head": "head_apply",
                        "apply_device_embeddings": "embeddings_apply",
                    }.get(stage, stage)
                self._last_activation_stage_timings[stage] = (
                    time.perf_counter() - started
                )

        try:
            # Activation can fail after moving only part of the state. A later
            # boundary must still attempt to park those tensors.
            self._training_device_resident = True
            logger.debug(
                f"[Trainer rank {getattr(self, 'rank', -1)}] activate_training_model enter "
            )

            if self._training_active and self.model is not None:
                timed("apply_active_head", self._apply_pending_target_lm_head_weight)
                if getattr(self, "_pending_target_embedding_weight", None) is not None:
                    timed(
                        "apply_active_embeddings",
                        lambda: self._apply_pending_target_embedding_weight(
                            record_for_training_rpc=True,
                            participating_worker_ids=participating_worker_ids,
                        ),
                    )
                logger.debug(
                    f"[DrafterTrainer rank {getattr(self, 'rank', -1)}] activate_training_model reused active model "
                    f"elapsed={time.time() - start_ts:.2f}s"
                )
                return True

            # Target-head syncs are staged on CPU while the actor updates.
            # Apply them before loading drafter model/optimizer state to keep
            # accelerator memory peaks low during activation.
            activation_stage = "apply_pending_target_head_on_host"
            timed("apply_host_head", self._apply_pending_target_lm_head_weight)

            if self.model is None:
                logger.debug(
                    "Draft Model not initialized, calling build_draft_model during activation..."
                )
                activation_stage = "build_draft_model"
                timed("build_model", self._build_draft_model)

            # 只有当配置了 offload 或者当前模型不在 CUDA 上时执行加载
            first_param = next(self.model.parameters(), None)
            is_on_cuda = (
                first_param is not None and first_param.device.type == device_name
            )

            if self.is_offload_param or not is_on_cuda:
                # 调用工具将 FSDP 分片移动到 GPU
                activation_stage = "load_draft_model"

                def restore_model():
                    used_batched_load = False
                    if (
                        device_name == "cuda"
                        and getattr(self, "_gpu_model_offload_reuse", False)
                        and self._drafter_strategy() == "fsdp2"
                        and self.training_device_mesh is not None
                    ):
                        from verl_speco.trainer.gpu_transfer import load_model_from_host

                        used_batched_load, stats = load_model_from_host(
                            self.model,
                            self.runtime_device,
                            device_module=self.device_module,
                        )
                        self._record_gpu_transfer(
                            "model_load",
                            {"used_batched_load": int(used_batched_load), **stats},
                        )
                    if not used_batched_load:
                        load_fsdp_model_to_gpu(self.model)

                timed("load_model", restore_model)
                logger.debug("Loaded drafter model to GPU for training")

            if self.optimizer is not None and (
                self.is_offload_optimizer
                or not self._optimizer_state_on_runtime_device()
            ):
                # 获取 device_id,否则在多卡环境优化器状态可能全部挤在 cuda:0 导致 OOM
                current_dev_id = get_device_id()
                activation_stage = "load_draft_optimizer"

                def restore_optimizer():
                    diagnostic = (
                        device_name == "cuda"
                        and not self.__dict__.get("_bubble_time_enabled", False)
                        and logger.isEnabledFor(logging.DEBUG)
                    )
                    before = None
                    if diagnostic:
                        from verl_speco.trainer.performance_diagnostics import (
                            optimizer_state_metadata,
                        )

                        before = optimizer_state_metadata(self.optimizer)
                    started = time.perf_counter()
                    try:
                        return load_fsdp_optimizer(
                            optimizer=self.optimizer, device_id=current_dev_id
                        )
                    finally:
                        if before is not None:
                            logger.debug(
                                "[drafter optimizer transfer] action=load rank=%s step=%s "
                                "elapsed_s=%.6f before=%s after=%s timing_mode=host_wall_no_device_sync",
                                self.rank,
                                getattr(self, "current_rl_step", None),
                                time.perf_counter() - started,
                                before,
                                optimizer_state_metadata(self.optimizer),
                            )

                timed("load_optimizer", restore_optimizer)
                logger.debug("Loaded drafter optimizer to GPU for training")

            activation_stage = "load_target_lm_head"
            timed(
                "load_target_head",
                lambda: self._move_target_lm_head(self.runtime_device),
            )
            activation_stage = "apply_pending_target_head_on_device"
            timed("apply_device_head", self._apply_pending_target_lm_head_weight)
            if getattr(self, "_pending_target_embedding_weight", None) is not None:
                activation_stage = "apply_pending_target_embeddings"
                timed(
                    "apply_device_embeddings",
                    lambda: self._apply_pending_target_embedding_weight(
                        record_for_training_rpc=True,
                        participating_worker_ids=participating_worker_ids,
                    ),
                )

            # 先标记初始化完成，然后开启 active 开关，确保训练循环不会读到中间状态
            self._training_initialized = True
            self._training_active = True
            self._training_device_resident = True
            self._log_training_memory("activated")
            logger.debug(
                f"[DrafterTrainer rank {getattr(self, 'rank', -1)}] activate_training_model success "
                f"elapsed={time.time() - start_ts:.2f}s"
            )
            return True

        except Exception as e:
            self.last_activation_error = {"type": type(e).__name__, "message": str(e)}
            logger.error(
                f"[DrafterTrainer rank {getattr(self, 'rank', -1)}] "
                f"activate_training_model failed stage={activation_stage}: {e}"
            )
            self._training_active = False
            return False

    def sync_target_lm_head_weight(
        self,
        weight: torch.Tensor,
        global_step: Optional[int] = None,
        row_indices: Optional[torch.Tensor] = None,
        source_vocab_size: Optional[int] = None,
        defer_device_apply: bool = False,
        protected_target_versions: tuple[int, ...] | None = None,
        shared_snapshot: bool = False,
        source_target_version: int | None = None,
    ) -> dict[str, Any]:
        """Update the frozen target lm_head used by last-hidden drafter training."""
        if weight is None or not torch.is_tensor(weight):
            return {"accepted": False, "applied": False, "reason": "missing_weight"}

        versioned_rollout = getattr(self, "_rollout_versioned_heads", False)
        if versioned_rollout and global_step is not None:
            existing = self._target_lm_head_snapshots.get(int(global_step))
            if (
                existing is not None
                and existing.get("source_target_version") != source_target_version
            ):
                raise RuntimeError(
                    "Conflicting target source version for cached rollout head"
                )
            if existing is not None:
                incoming_rows = None
                if row_indices is not None:
                    incoming_rows = (
                        torch.as_tensor(row_indices).detach().cpu().long().reshape(-1)
                    )
                previous_rows = existing["row_indices"]
                same_rows = (previous_rows is None and incoming_rows is None) or (
                    previous_rows is not None
                    and incoming_rows is not None
                    and torch.equal(previous_rows, incoming_rows)
                )
                if (
                    not torch.equal(existing["weight"], weight.detach().cpu())
                    or not same_rows
                    or existing["source_vocab_size"]
                    != (
                        int(source_vocab_size)
                        if source_vocab_size is not None
                        else None
                    )
                ):
                    raise RuntimeError(
                        "Conflicting target LM heads for the same rollout version"
                    )
        weight_shape = tuple(weight.shape)
        self._pending_target_lm_head_weight = weight.detach().cpu().contiguous()
        if versioned_rollout:
            # CPU exports may alias reusable transport buffers. Own the bytes
            # before the actor can mutate or recycle the exported payload.
            self._pending_target_lm_head_weight = (
                self._pending_target_lm_head_weight.clone()
            )
        if row_indices is not None and torch.is_tensor(row_indices):
            self._pending_target_lm_head_row_indices = (
                row_indices.detach().cpu().long().reshape(-1).contiguous()
            )
        elif isinstance(row_indices, (list, tuple)):
            self._pending_target_lm_head_row_indices = (
                torch.tensor([int(idx) for idx in row_indices], dtype=torch.long)
                .reshape(-1)
                .contiguous()
            )
        else:
            self._pending_target_lm_head_row_indices = None
        if versioned_rollout and self._pending_target_lm_head_row_indices is not None:
            self._pending_target_lm_head_row_indices = (
                self._pending_target_lm_head_row_indices.clone()
            )
        self._pending_target_lm_head_source_vocab_size = (
            int(source_vocab_size) if source_vocab_size is not None else None
        )
        self._pending_target_lm_head_chunked_apply = bool(defer_device_apply)
        self._target_lm_head_weight_step = global_step
        # A newly received payload may replace an earlier snapshot with the
        # same logical step. Force one apply before that version can train.
        self._applied_target_lm_head_weight_step = None
        history = getattr(self, "dspark_history_window", 0)
        bubble = getattr(self, "_bubble_time_enabled", False)
        if global_step is not None and (history or bubble or versioned_rollout):
            version = int(global_step)
            self._target_lm_head_snapshots[version] = {
                "source_target_version": source_target_version,
                "weight": self._pending_target_lm_head_weight,
                "row_indices": self._pending_target_lm_head_row_indices,
                "source_vocab_size": self._pending_target_lm_head_source_vocab_size,
                "chunked_apply": self._pending_target_lm_head_chunked_apply,
                "shared": shared_snapshot,
            }
            if history:
                self._prune_dspark_history_heads(keep_version=version)
        if global_step is not None and (bubble or versioned_rollout):
            version = int(global_step)
            if protected_target_versions is not None:
                self._protected_target_lm_head_versions = {
                    int(item) for item in protected_target_versions
                }
            protected_versions = set(
                getattr(self, "_protected_target_lm_head_versions", ())
            )
            protected_versions.update(getattr(self, "_training_replay_sessions", {}))
            if versioned_rollout:
                # The snapshot count is a soft cache limit: live sample owners
                # take precedence. Recompute owners instead of pinning forever.
                retained_items = list(getattr(self, "collected_data", ()))
                if getattr(self, "use_data_buffer", False):
                    retained_items.extend(self.data_buffer.get_available_data())
                protected_versions.update(
                    int(item["target_version"])
                    for item in retained_items
                    if item.get("target_version") is not None
                )
            active_version = getattr(self, "_active_training_target_version", None)
            if active_version is not None:
                protected_versions.add(active_version)
            protected_versions.add(version)
            candidates = sorted(
                set(self._target_lm_head_snapshots) - protected_versions
            )
            while (
                len(self._target_lm_head_snapshots)
                > self._target_lm_head_snapshot_limit
                and candidates
            ):
                oldest_version = candidates.pop(0)
                self._target_lm_head_snapshots.pop(oldest_version, None)
        selected_rows = (
            int(self._pending_target_lm_head_row_indices.numel())
            if self._pending_target_lm_head_row_indices is not None
            else None
        )
        pending_source_vocab_size = self._pending_target_lm_head_source_vocab_size
        prepare_on_host = False
        if (
            defer_device_apply
            and versioned_rollout
            and getattr(self, "_bubble_time_enabled", False)
            and global_step is not None
            and getattr(self, "_active_training_target_version", None) is None
            and self._pending_target_lm_head_row_indices is None
            and (
                not protected_target_versions
                or int(global_step) in protected_target_versions
            )
        ):
            head = self._target_lm_head_module()
            prepare_on_host = (
                head is not None
                and head.weight.device.type == "cpu"
                and tuple(head.weight.shape) == weight_shape
            )
        # Prepare the dense CPU head during prefetch. Activation still moves
        # the head to the device after the training lease is acquired.
        applied = (
            self._apply_pending_target_lm_head_weight()
            if not defer_device_apply or prepare_on_host
            else False
        )
        return {
            "accepted": True,
            "applied": applied,
            "pending": not applied,
            "deferred": bool(defer_device_apply),
            "global_step": global_step,
            "shape": weight_shape,
            "selected_rows": selected_rows,
            "source_vocab_size": pending_source_vocab_size,
        }

    def _clear_pending_target_embedding(self, *, clear_selection: bool = True) -> None:
        self._pending_target_embedding_weight = None
        self._pending_target_embedding_weight_step = None
        self._pending_target_embedding_row_indices = None
        self._pending_target_embedding_source_vocab_size = None
        if clear_selection:
            self._target_embedding_weight_step = None
            self._selected_target_embedding_weight_step = None
            self._selected_target_embedding_required_version = None

    @staticmethod
    def _merge_same_step_embedding_payload(
        existing_weight: torch.Tensor,
        existing_rows: torch.Tensor | None,
        incoming_weight: torch.Tensor,
        incoming_rows: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Merge two embedding payloads for the same logical step without dropping rows."""
        if (
            existing_weight.dim() != 2
            or incoming_weight.dim() != 2
            or existing_weight.shape[1] != incoming_weight.shape[1]
            or existing_weight.dtype != incoming_weight.dtype
        ):
            return incoming_weight, incoming_rows
        if incoming_rows is None:
            return incoming_weight, None
        if existing_rows is None:
            # Existing payload covers the full vocabulary; patch only the incoming rows.
            if (
                int(incoming_rows.numel()) == 0
                or int(incoming_rows.max().item()) < existing_weight.shape[0]
            ):
                merged_full = existing_weight.clone()
                if int(incoming_rows.numel()) > 0:
                    merged_full.index_copy_(0, incoming_rows, incoming_weight)
                return merged_full, None
            return incoming_weight, incoming_rows
        # Both payloads are sparse row-restricted slices for the same step:
        # preserve earlier rows and let incoming rows override any overlap.
        union_rows = torch.unique(
            torch.cat([existing_rows, incoming_rows]), sorted=True
        ).contiguous()
        merged_sparse = torch.empty(
            (int(union_rows.numel()), existing_weight.shape[1]),
            dtype=existing_weight.dtype,
            device="cpu",
        )
        if int(existing_rows.numel()) > 0:
            existing_pos = torch.searchsorted(union_rows, existing_rows)
            merged_sparse.index_copy_(0, existing_pos, existing_weight)
        if int(incoming_rows.numel()) > 0:
            incoming_pos = torch.searchsorted(union_rows, incoming_rows)
            merged_sparse.index_copy_(0, incoming_pos, incoming_weight)
        return merged_sparse.contiguous(), union_rows

    @staticmethod
    def _embedding_rows_covered(
        applied_rows: torch.Tensor | None,
        required_rows: torch.Tensor | None,
    ) -> bool:
        """Return True iff ``applied_rows`` covers ``required_rows`` (``None`` = full vocab)."""
        if applied_rows is None:
            return True
        if required_rows is None:
            return False
        if int(required_rows.numel()) == 0:
            return True
        req = required_rows.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        app = applied_rows.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        return bool(torch.isin(req, app).all().item())

    def sync_target_embeddings_weight(
        self,
        weight: torch.Tensor,
        global_step: Optional[int] = None,
        defer_device_apply: bool = False,
        row_indices: Any = None,
        source_vocab_size: Optional[int] = None,
        protected_target_versions: Any = None,
        source_target_version: Optional[int] = None,
    ) -> dict[str, Any]:
        """Sync the Actor's input embedding weight into the frozen drafter."""
        from verl_speco.trainer.target_embedding_sync import (
            _normalize_row_indices,
            compute_embedding_snapshot_host_bytes,
            ensure_frozen_draft_embeddings,
            validate_embedding_weight,
        )

        trains_emb = bool(
            getattr(getattr(self, "backend", None), "trains_draft_embeddings", False)
        )
        ensure_frozen_draft_embeddings(trains_emb)
        if weight is None:
            return {"accepted": False, "applied": False, "reason": "missing_weight"}
        source = validate_embedding_weight(weight, label="source embedding")
        norm_rows = _normalize_row_indices(row_indices)
        src_target_ver = (
            int(source_target_version)
            if source_target_version is not None
            and not isinstance(source_target_version, bool)
            else None
        )
        versioned_rollout = bool(getattr(self, "_rollout_versioned_heads", False))
        snapshots = getattr(self, "_target_embedding_snapshots", None)
        if (
            versioned_rollout
            and global_step is not None
            and isinstance(snapshots, dict)
        ):
            existing_snap = snapshots.get(int(global_step))
            if (
                existing_snap is not None
                and existing_snap.get("source_target_version") != src_target_ver
            ):
                raise RuntimeError(
                    "Conflicting target source version for cached rollout embedding"
                )
        prev_pending = getattr(self, "_pending_target_embedding_weight", None)
        prev_step = getattr(self, "_pending_target_embedding_weight_step", None)
        prev_rows = getattr(self, "_pending_target_embedding_row_indices", None)
        if prev_step is None:
            prev_step = getattr(self, "_target_embedding_weight_step", None)
        if prev_pending is not None and prev_step != global_step:
            self._dropped_target_embedding_snapshots = (
                int(getattr(self, "_dropped_target_embedding_snapshots", 0)) + 1
            )
            logger.warning(
                "[drafter target embedding sync] overwriting unapplied pending "
                "embedding snapshot: dropped_step=%s new_step=%s dropped_total=%s",
                prev_step,
                global_step,
                self._dropped_target_embedding_snapshots,
            )
        cpu_weight = source.detach().to(device="cpu", copy=True).contiguous()
        if (
            isinstance(prev_pending, torch.Tensor)
            and global_step is not None
            and prev_step == global_step
            and norm_rows is not None
        ):
            prev_rows_tensor = (
                prev_rows if isinstance(prev_rows, torch.Tensor) else None
            )
            cpu_weight, norm_rows = self._merge_same_step_embedding_payload(
                prev_pending, prev_rows_tensor, cpu_weight, norm_rows
            )
        self._pending_target_embedding_weight = cpu_weight
        self._pending_target_embedding_weight_step = global_step
        self._pending_target_embedding_row_indices = norm_rows
        self._pending_target_embedding_source_vocab_size = (
            int(source_vocab_size) if source_vocab_size is not None else None
        )
        self._target_embedding_weight_step = global_step
        self._selected_target_embedding_weight_step = global_step
        self._selected_target_embedding_required_version = global_step
        self._target_embedding_seed_fallback_version = None
        # Only invalidate _applied_target_embedding_weight_step when a new
        # payload replaces the same logical version (or is unversioned);
        # staging a different deferred version does not mutate model weights.
        # For a same-step sparse update (norm_rows is not None), preserve
        # _applied_target_embedding_row_indices and record its step so
        # _apply_pending_target_embedding_weight can union prior + incoming
        # rows in both eager and deferred modes.
        prev_applied_step = getattr(self, "_applied_target_embedding_weight_step", None)
        if global_step is None or prev_applied_step == global_step:
            if (
                global_step is not None
                and prev_applied_step == global_step
                and norm_rows is not None
            ):
                self._applied_target_embedding_rows_step = int(global_step)
                self._applied_target_embedding_weight_step = None
            else:
                self._applied_target_embedding_weight_step = None
                self._applied_target_embedding_row_indices = None
                self._applied_target_embedding_rows_step = None

        if global_step is not None and (
            getattr(self, "_bubble_time_enabled", False) or versioned_rollout
        ):
            version = int(global_step)
            if protected_target_versions is not None:
                self._protected_target_embedding_versions = {
                    int(item) for item in protected_target_versions
                }
            if snapshots is None:
                snapshots = {}
                self._target_embedding_snapshots = snapshots
            snap_weight = cpu_weight
            snap_rows = norm_rows
            existing_snap = snapshots.get(version)
            if (
                existing_snap is not None
                and snap_rows is not None
                and isinstance(existing_snap.get("weight"), torch.Tensor)
            ):
                ex_rows = existing_snap.get("row_indices")
                ex_rows_tensor = ex_rows if isinstance(ex_rows, torch.Tensor) else None
                snap_weight, snap_rows = self._merge_same_step_embedding_payload(
                    existing_snap["weight"], ex_rows_tensor, snap_weight, snap_rows
                )
            snapshots[version] = {
                "source_target_version": src_target_ver,
                "weight": snap_weight,
                "row_indices": snap_rows,
                "source_vocab_size": (self._pending_target_embedding_source_vocab_size),
            }
            protected_versions = set(
                getattr(self, "_protected_target_embedding_versions", ())
            )
            protected_versions.update(
                getattr(self, "_protected_target_lm_head_versions", ())
            )
            protected_versions.update(getattr(self, "_training_replay_sessions", {}))
            if versioned_rollout:
                retained_items = list(getattr(self, "collected_data", ()))
                if getattr(self, "use_data_buffer", False):
                    data_buffer = getattr(self, "data_buffer", None)
                    if data_buffer is not None and hasattr(
                        data_buffer, "get_available_data"
                    ):
                        retained_items.extend(data_buffer.get_available_data())
                for item in retained_items:
                    if isinstance(item, Mapping):
                        tv = item.get("target_version")
                        if tv is not None and not isinstance(tv, bool):
                            protected_versions.add(int(tv))
            active_version = getattr(self, "_active_training_target_version", None)
            if active_version is not None:
                protected_versions.add(active_version)
            protected_versions.add(version)
            sync_cfg = getattr(self, "_target_embedding_sync_config", None)
            if int(getattr(sync_cfg, "interval", 1)) > 1:
                for pver in tuple(protected_versions):
                    if pver not in snapshots:
                        older = [s for s in snapshots if s <= pver]
                        if older:
                            protected_versions.add(max(older))
            snapshot_limit = int(
                getattr(
                    self,
                    "_target_embedding_snapshot_limit",
                    getattr(self, "_target_lm_head_snapshot_limit", 2),
                )
            )
            candidates = sorted(set(snapshots) - protected_versions)
            while len(snapshots) > snapshot_limit and candidates:
                oldest_version = candidates.pop(0)
                snapshots.pop(oldest_version, None)

        snapshot_host_bytes = compute_embedding_snapshot_host_bytes(snapshots)
        self._target_embedding_snapshot_host_bytes = snapshot_host_bytes

        first_param = (
            next(self.model.parameters(), None) if self.model is not None else None
        )
        first_param_is_cpu = False
        first_param_is_dtensor = False
        first_param_mesh_dev: str | None = None
        if first_param is not None:
            first_param_is_dtensor = callable(getattr(first_param, "to_local", None))
            if first_param_is_dtensor:
                local_first = first_param.to_local()
                first_param_is_cpu = bool(
                    first_param.device.type == "cpu"
                    or (
                        isinstance(local_first, torch.Tensor)
                        and local_first.device.type == "cpu"
                    )
                )
                first_mesh = getattr(first_param, "device_mesh", None)
                mesh_dev = getattr(first_mesh, "device_type", None)
                first_param_mesh_dev = str(mesh_dev) if mesh_dev is not None else None
            else:
                first_param_is_cpu = first_param.device.type == "cpu"
        fsdp1_offloaded = bool(
            self.model is not None
            and isinstance(self.model, FSDP)
            and first_param_is_cpu
        )
        fsdp2_offloaded = bool(
            self.model is not None
            and first_param_is_cpu
            and (
                (
                    first_param_is_dtensor
                    and (
                        first_param_mesh_dev not in (None, "cpu")
                        or getattr(self, "_training_device_resident", True) is False
                    )
                )
                or (
                    not first_param_is_dtensor
                    and getattr(self, "_training_device_resident", True) is False
                    and (
                        getattr(self, "training_device_mesh", None) is not None
                        or getattr(self, "fsdp_device_mesh", None) is not None
                    )
                    and dist.is_available()
                    and dist.is_initialized()
                )
            )
        )
        distributed_offloaded = fsdp1_offloaded or fsdp2_offloaded
        if defer_device_apply or self.model is None or distributed_offloaded:
            row_restricted = norm_rows is not None
            publish_stale_rows = 0
            if norm_rows is not None and source_vocab_size is not None:
                unique_sel = (
                    int(torch.unique(norm_rows).numel())
                    if int(norm_rows.numel()) > 0
                    else 0
                )
                publish_stale_rows = max(int(source_vocab_size) - unique_sel, 0)
            return {
                "accepted": True,
                "applied": False,
                "pending": True,
                "deferred": bool(defer_device_apply or distributed_offloaded),
                "global_step": global_step,
                "shape": tuple(int(d) for d in source.shape),
                "selected_rows": (
                    int(norm_rows.numel()) if norm_rows is not None else 0
                ),
                "row_restricted": row_restricted,
                "publish_stale_rows": publish_stale_rows,
                "snapshot_host_bytes": snapshot_host_bytes,
                "dropped_pending": int(
                    getattr(self, "_dropped_target_embedding_snapshots", 0)
                ),
            }
        applied = self._apply_pending_target_embedding_weight(
            record_for_training_rpc=False
        )
        assert applied is not None
        applied["snapshot_host_bytes"] = snapshot_host_bytes
        return applied

    def _reset_target_embedding_apply_markers(
        self,
        *,
        checkpoint_trainer_state: Mapping[str, Any] | None = None,
        checkpoint_step: int | None = None,
        clear_pending: bool = False,
    ) -> None:
        """Reset or synchronize process-lifetime target embedding apply markers.

        ``_has_ever_applied_target_embedding`` tracks whether the current
        ``self.model`` instance has received a target embedding sync in this
        process (or via a restored checkpoint that persisted its sync marker).
        Fresh model rebuilds and checkpoints without recorded sync metadata
        reset both markers so pre-sync fallbacks report ``seed_fallback``
        rather than ``last_applied_fallback``.  When ``clear_pending=True``
        (model rebuild), any previously staged pending embedding payload is
        also discarded so stale weights cannot be applied to the rebuilt model.
        """
        self._applied_target_embedding_weight_step = None
        self._applied_target_embedding_row_indices = None
        self._applied_target_embedding_rows_step = None
        self._has_ever_applied_target_embedding = False
        self._target_embedding_checkpoint_resume_step = None
        if clear_pending:
            self._clear_pending_target_embedding(clear_selection=True)
        if not isinstance(checkpoint_trainer_state, Mapping):
            return
        if checkpoint_step is not None and not isinstance(checkpoint_step, bool):
            self._target_embedding_checkpoint_resume_step = int(checkpoint_step)
        raw_step = checkpoint_trainer_state.get("applied_target_embedding_weight_step")
        if raw_step is not None and not isinstance(raw_step, bool):
            self._applied_target_embedding_weight_step = int(raw_step)
            self._has_ever_applied_target_embedding = True
            return
        if "has_ever_applied_target_embedding" in checkpoint_trainer_state:
            self._has_ever_applied_target_embedding = bool(
                checkpoint_trainer_state["has_ever_applied_target_embedding"]
            )

    def _resolve_embedding_participating_worker_ids(
        self, explicit_worker_ids: Any = None
    ) -> tuple[str, ...] | None:
        """Resolve participating worker IDs for collective embedding apply.

        In Bubble mode, world-wide fallback is intentionally omitted because
        replica-local plans may span a strict subset of global ranks; callers
        must supply ``_activation_participating_worker_ids`` or a valid
        ``training_device_mesh`` / ``fsdp_device_mesh`` / ``training_process_group``
        or collective apply will fail fast (recording
        ``drafter/embed_sync_participating_ids_missing``).
        """
        if explicit_worker_ids is not None:
            return tuple(str(w) for w in explicit_worker_ids)
        active_ids = getattr(self, "_activation_participating_worker_ids", None)
        if active_ids is not None:
            return tuple(str(w) for w in active_ids)
        for mesh_attr in ("training_device_mesh", "fsdp_device_mesh"):
            mesh = getattr(self, mesh_attr, None)
            mesh_tensor = getattr(mesh, "mesh", None) if mesh is not None else None
            if mesh_tensor is not None and torch.is_tensor(mesh_tensor):
                return tuple(str(int(r)) for r in mesh_tensor.reshape(-1).tolist())
        training_pg = getattr(self, "training_process_group", None)
        if training_pg is not None and dist.is_available() and dist.is_initialized():
            try:
                pg_ranks = dist.get_process_group_ranks(training_pg)
                if pg_ranks:
                    return tuple(str(int(r)) for r in pg_ranks)
            except Exception:  # noqa: BLE001
                pass
        if dist.is_available() and dist.is_initialized():
            world_size = int(dist.get_world_size())
            if world_size == 1:
                return (str(int(dist.get_rank())),)
            if (
                not getattr(self, "_bubble_time_enabled", False)
                and world_size > 1
                and int(getattr(self, "world_size", world_size) or world_size)
                == world_size
            ):
                return tuple(str(r) for r in range(world_size))
        return None

    def _apply_pending_target_embedding_weight(
        self,
        *,
        record_for_training_rpc: bool = True,
        participating_worker_ids: Any = None,
    ) -> dict[str, Any] | None:
        pending = getattr(self, "_pending_target_embedding_weight", None)
        if pending is None or self.model is None:
            return None
        from verl_speco.trainer.target_embedding_sync import (
            apply_target_embedding_weight,
            compute_embedding_snapshot_host_bytes,
            is_distributed_embedding_model,
        )

        trains_emb = bool(
            getattr(getattr(self, "backend", None), "trains_draft_embeddings", False)
        )
        step = getattr(self, "_pending_target_embedding_weight_step", None)
        if step is None:
            step = getattr(self, "_target_embedding_weight_step", None)
        required_version = getattr(
            self, "_selected_target_embedding_required_version", None
        )
        if required_version is None:
            required_version = step
        effective_workers = self._resolve_embedding_participating_worker_ids(
            participating_worker_ids
        )
        if effective_workers is None and is_distributed_embedding_model(self.model):
            missing_metrics = dict(
                getattr(self, "_last_target_embedding_sync_metrics", None) or {}
            )
            missing_metrics["drafter/embed_sync_participating_ids_missing"] = 1.0
            self._last_target_embedding_sync_metrics = missing_metrics
            logger.warning(
                "[drafter target embedding sync] participating_worker_ids unavailable "
                "for distributed embedding model (rank=%s step=%s bubble=%s); refusing "
                "collective apply",
                getattr(self, "rank", -1),
                step,
                bool(getattr(self, "_bubble_time_enabled", False)),
            )
        pending_rows = getattr(self, "_pending_target_embedding_row_indices", None)
        result = apply_target_embedding_weight(
            self.model,
            pending,
            trains_draft_embeddings=trains_emb,
            global_step=step,
            row_indices=pending_rows,
            source_vocab_size=getattr(
                self, "_pending_target_embedding_source_vocab_size", None
            ),
            participating_worker_ids=effective_workers,
            require_participating_workers=True,
        )
        prev_applied_step = getattr(self, "_applied_target_embedding_weight_step", None)
        if prev_applied_step is None:
            prev_applied_step = getattr(
                self, "_applied_target_embedding_rows_step", None
            )
        prev_applied_rows = getattr(self, "_applied_target_embedding_row_indices", None)
        if not isinstance(pending_rows, torch.Tensor):
            self._applied_target_embedding_row_indices = None
        else:
            applied_rows_cpu = torch.unique(
                pending_rows.detach().to(device="cpu", dtype=torch.long).reshape(-1),
                sorted=True,
            ).contiguous()
            if step is not None and prev_applied_step == step:
                if prev_applied_rows is None:
                    self._applied_target_embedding_row_indices = None
                elif isinstance(prev_applied_rows, torch.Tensor):
                    self._applied_target_embedding_row_indices = torch.unique(
                        torch.cat([prev_applied_rows, applied_rows_cpu]), sorted=True
                    ).contiguous()
                else:
                    self._applied_target_embedding_row_indices = applied_rows_cpu
            else:
                self._applied_target_embedding_row_indices = applied_rows_cpu
        self._applied_target_embedding_weight_step = step
        self._applied_target_embedding_rows_step = step
        self._has_ever_applied_target_embedding = True
        self._target_embedding_seed_fallback_version = None
        self._clear_pending_target_embedding(clear_selection=False)
        snapshot_host_bytes = compute_embedding_snapshot_host_bytes(
            getattr(self, "_target_embedding_snapshots", None)
        )
        self._target_embedding_snapshot_host_bytes = snapshot_host_bytes
        result["snapshot_host_bytes"] = snapshot_host_bytes
        if record_for_training_rpc:
            metrics: dict[str, float | int] = {
                "drafter/embed_applied": 1,
                "drafter/embed_synced": 1,
                "drafter/embed_sync_l2_diff": float(result["l2_diff"]),
                "drafter/embed_sync_max_abs_diff": float(result["max_abs_diff"]),
                "drafter/embed_sync_row_restricted": float(
                    1.0 if result.get("row_restricted") else 0.0
                ),
                "drafter/embed_sync_publish_stale_rows": int(
                    result.get("publish_stale_rows", 0)
                ),
                "drafter/embed_snapshot_host_bytes": int(snapshot_host_bytes),
            }
            if required_version is not None:
                metrics["drafter/embed_sync_required_version"] = int(required_version)
            if step is not None:
                metrics["drafter/embed_sync_applied_version"] = int(step)
            if result.get("padded_rows"):
                metrics["drafter/embed_sync_padded_rows"] = int(result["padded_rows"])
            stale = int(getattr(self, "_embed_sync_stale_versions", 0))
            if stale > 0:
                metrics["drafter/embed_sync_stale_versions"] = stale
            self._last_target_embedding_sync_metrics = metrics
        return result

    def pop_target_embedding_sync_metrics(
        self, *, plan_step: int | None = None
    ) -> dict[str, float | int]:
        """Return and clear deferred target embedding sync metrics once per RPC."""
        embed_sync_metrics = getattr(self, "_last_target_embedding_sync_metrics", None)
        if not embed_sync_metrics:
            return {}
        reported = dict(embed_sync_metrics)
        if (
            plan_step is not None
            and "drafter/embed_sync_required_version" not in reported
        ):
            reported["drafter/embed_sync_required_version"] = int(plan_step)
        self._last_target_embedding_sync_metrics = {}
        return reported

    def _preserve_pending_snapshot_if_different(self, selected_version: int) -> None:
        """Stash any pending payload for another version before clearing pending."""
        pending_weight = getattr(self, "_pending_target_embedding_weight", None)
        pending_step = getattr(self, "_pending_target_embedding_weight_step", None)
        if (
            isinstance(pending_weight, torch.Tensor)
            and pending_step is not None
            and not isinstance(pending_step, bool)
            and int(pending_step) != int(selected_version)
        ):
            snapshots = getattr(self, "_target_embedding_snapshots", None)
            if snapshots is None:
                snapshots = {}
                self._target_embedding_snapshots = snapshots
            pver = int(pending_step)
            if pver not in snapshots:
                snapshots[pver] = {
                    "source_target_version": None,
                    "weight": pending_weight,
                    "row_indices": getattr(
                        self, "_pending_target_embedding_row_indices", None
                    ),
                    "source_vocab_size": getattr(
                        self, "_pending_target_embedding_source_vocab_size", None
                    ),
                }
        self._clear_pending_target_embedding(clear_selection=False)

    def select_target_embedding_version(
        self, global_step: int, *, required_row_indices: Any = None
    ) -> bool:
        """Stage the cached actor embedding snapshot matching ``global_step``."""
        from verl_speco.trainer.target_embedding_sync import _normalize_row_indices

        version = int(global_step)
        req_rows = (
            _normalize_row_indices(required_row_indices)
            if required_row_indices is not None
            else None
        )
        snapshots = getattr(self, "_target_embedding_snapshots", None) or {}
        sync_cfg = getattr(self, "_target_embedding_sync_config", None)
        interval = max(int(getattr(sync_cfg, "interval", 1)), 1)
        applied_step = getattr(self, "_applied_target_embedding_weight_step", None)
        applied_rows_raw = getattr(self, "_applied_target_embedding_row_indices", None)
        applied_rows = (
            applied_rows_raw if isinstance(applied_rows_raw, torch.Tensor) else None
        )
        exact_snapshot = snapshots.get(version)
        exact_needed_rows = (
            req_rows
            if req_rows is not None
            else (
                exact_snapshot.get("row_indices")
                if isinstance(exact_snapshot, Mapping)
                else None
            )
        )
        if (
            applied_step is not None
            and int(applied_step) == version
            and self._embedding_rows_covered(applied_rows, exact_needed_rows)
        ):
            self._selected_target_embedding_weight_step = version
            self._selected_target_embedding_required_version = version
            self._target_embedding_weight_step = version
            self._target_embedding_seed_fallback_version = None
            self._preserve_pending_snapshot_if_different(version)
            return True

        selected_version = version
        snapshot = exact_snapshot
        latest_due = (version // interval) * interval if interval > 1 else version
        if snapshot is None and interval > 1 and version % interval != 0:
            # When interval > 1, intermediate steps intentionally skip sync;
            # reuse the most recent synced snapshot at or after the latest due
            # sync slot so a missed/evicted due slot always fails closed.
            eligible_older = [v for v in snapshots if latest_due <= v <= version]
            if eligible_older:
                selected_version = max(eligible_older)
                snapshot = snapshots[selected_version]
            elif (
                applied_step is not None
                and latest_due <= int(applied_step) <= version
                and self._embedding_rows_covered(applied_rows, req_rows)
            ):
                selected_version = int(applied_step)
                self._selected_target_embedding_weight_step = selected_version
                self._selected_target_embedding_required_version = version
                self._target_embedding_weight_step = selected_version
                self._target_embedding_seed_fallback_version = None
                self._preserve_pending_snapshot_if_different(selected_version)
                return True
        if snapshot is None:
            has_ever_applied = bool(
                getattr(self, "_has_ever_applied_target_embedding", False)
            )
            resume_step = getattr(
                self, "_target_embedding_checkpoint_resume_step", None
            )
            allow_pre_due_fallback = (
                interval > 1
                and version % interval != 0
                and not snapshots
                and applied_step is None
                and (
                    latest_due == 0
                    or (
                        has_ever_applied
                        and (resume_step is None or int(resume_step) >= latest_due)
                    )
                )
            )
            if allow_pre_due_fallback:
                self._clear_pending_target_embedding(clear_selection=True)
                self._selected_target_embedding_required_version = version
                self._target_embedding_seed_fallback_version = version
                fallback_metrics = dict(
                    getattr(self, "_last_target_embedding_sync_metrics", None) or {}
                )
                if has_ever_applied:
                    fallback_metrics["drafter/embed_sync_last_applied_fallback"] = 1
                    logger.info(
                        "[BubbleTime] target embedding last-applied fallback "
                        "(marker reset): rank=%s required_version=%s interval=%s",
                        getattr(self, "rank", -1),
                        version,
                        interval,
                    )
                else:
                    fallback_metrics["drafter/embed_sync_seed_fallback"] = 1
                    logger.info(
                        "[BubbleTime] target embedding seed fallback before first sync: "
                        "rank=%s required_version=%s interval=%s",
                        getattr(self, "rank", -1),
                        version,
                        interval,
                    )
                fallback_metrics["drafter/embed_sync_required_version"] = version
                self._last_target_embedding_sync_metrics = fallback_metrics
                return True
            # Clear all pending embedding fields on cache miss so a newer or
            # stale pending snapshot can never be applied for this plan.
            self._clear_pending_target_embedding(clear_selection=True)
            self._target_embedding_seed_fallback_version = None
            self._embed_sync_stale_versions = (
                int(getattr(self, "_embed_sync_stale_versions", 0)) + 1
            )
            logger.warning(
                "[BubbleTime] target embedding cache miss: rank=%s "
                "required_version=%s cached_versions=%s applied_version=%s stale_total=%s",
                getattr(self, "rank", -1),
                version,
                sorted(snapshots),
                applied_step,
                self._embed_sync_stale_versions,
            )
            return False
        snap_rows_raw = snapshot.get("row_indices")
        snap_rows = snap_rows_raw if isinstance(snap_rows_raw, torch.Tensor) else None
        if req_rows is not None and not self._embedding_rows_covered(
            snap_rows, req_rows
        ):
            # Requested rows are not covered by the cached sparse snapshot.
            self._clear_pending_target_embedding(clear_selection=True)
            self._target_embedding_seed_fallback_version = None
            self._embed_sync_stale_versions = (
                int(getattr(self, "_embed_sync_stale_versions", 0)) + 1
            )
            return False
        self._target_embedding_seed_fallback_version = None
        self._selected_target_embedding_weight_step = selected_version
        self._selected_target_embedding_required_version = version
        self._target_embedding_weight_step = selected_version
        needed_for_selected = req_rows if req_rows is not None else snap_rows
        if (
            applied_step is not None
            and int(applied_step) == selected_version
            and self._embedding_rows_covered(applied_rows, needed_for_selected)
        ):
            self._preserve_pending_snapshot_if_different(selected_version)
            return True
        self._pending_target_embedding_weight = snapshot["weight"]
        self._pending_target_embedding_weight_step = selected_version
        self._pending_target_embedding_row_indices = snap_rows
        self._pending_target_embedding_source_vocab_size = snapshot.get(
            "source_vocab_size"
        )
        logger.info(
            "[BubbleTime] selected cached target embedding: rank=%s "
            "target_version=%s selected_version=%s cached_versions=%s",
            getattr(self, "rank", -1),
            version,
            selected_version,
            sorted(snapshots),
        )
        return True

    def get_target_embedding_row_indices(
        self,
        *,
        target_version: Optional[int] = None,
        include_full_vocab: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Return unique valid ``input_ids`` from collected samples for sparse sync."""
        source_vocab_size = self._target_lm_head_vocab_size()
        if (source_vocab_size is None or source_vocab_size <= 0) and (
            self.model is not None
        ):
            from verl_speco.trainer.target_embedding_sync import (
                resolve_embedding_parameter,
            )

            try:
                _, emb_param = resolve_embedding_parameter(self.model)
                if emb_param.ndim == 2 and emb_param.shape[0] > 0:
                    source_vocab_size = int(emb_param.shape[0])
            except Exception:  # noqa: BLE001
                pass
        if (
            source_vocab_size is None or source_vocab_size <= 0
        ) and target_version is not None:
            emb_snaps = getattr(self, "_target_embedding_snapshots", None) or {}
            snap_for_ver = emb_snaps.get(int(target_version))
            if isinstance(snap_for_ver, Mapping):
                snap_vs = snap_for_ver.get("source_vocab_size")
                if snap_vs is not None and int(snap_vs) > 0:
                    source_vocab_size = int(snap_vs)
        if source_vocab_size is None or source_vocab_size <= 0:
            return None
        source_items: list[Any]
        if target_version is not None:
            ver = int(target_version)
            candidates: list[Any] = list(getattr(self, "collected_data", ()) or ())
            if getattr(self, "use_data_buffer", False):
                data_buffer = getattr(self, "data_buffer", None)
                if data_buffer is not None and hasattr(
                    data_buffer, "get_available_data"
                ):
                    candidates.extend(data_buffer.get_available_data())
            matching = [
                item
                for item in candidates
                if isinstance(item, Mapping)
                and item.get("target_version", item.get("step")) is not None
                and not isinstance(item.get("target_version", item.get("step")), bool)
                and int(item.get("target_version", item.get("step"))) == ver
            ]
            has_versioned_candidates = any(
                isinstance(item, Mapping)
                and item.get("target_version", item.get("step")) is not None
                for item in candidates
            )
            if matching:
                source_items = matching
            elif has_versioned_candidates:
                source_items = []
            else:
                source_items = [
                    item for item in candidates if isinstance(item, Mapping)
                ]
        else:
            source_items = self._dflash_target_lm_head_row_source_items()
        token_chunks = []
        for item in source_items:
            if not isinstance(item, Mapping):
                continue
            input_ids = item.get("input_ids")
            if input_ids is None or not torch.is_tensor(input_ids):
                continue
            flat_ids = input_ids.detach().reshape(-1).to(dtype=torch.long, device="cpu")
            valid = flat_ids[(flat_ids >= 0) & (flat_ids < int(source_vocab_size))]
            if int(valid.numel()) > 0:
                token_chunks.append(valid)
        if not token_chunks:
            return None
        row_indices = (
            torch.unique(torch.cat(token_chunks), sorted=True)
            .to(dtype=torch.long)
            .contiguous()
        )
        selected_rows = int(row_indices.numel())
        if selected_rows <= 0 or (
            not include_full_vocab and selected_rows >= int(source_vocab_size)
        ):
            return None
        return {
            "row_indices": row_indices,
            "source_vocab_size": int(source_vocab_size),
            "selected_rows": selected_rows,
        }

    def _prune_dspark_history_heads(self, keep_version: int | None = None) -> None:
        versions = {
            int(item["target_version"])
            for item in self.data_buffer.get_all_data()
            if item.get("target_version") is not None
        }
        if getattr(self, "_ascend_rollout_windows", False):
            current = int(
                self.current_rl_step if keep_version is None else keep_version
            )
            oldest = max(1, current - self.dspark_history_window)
            versions.update(
                v for v in self._target_lm_head_snapshots if oldest <= v <= current
            )
        # A Sync training RPC holds references until it returns.
        versions.update(getattr(self, "_dspark_training_versions", ()))
        applied = getattr(self, "_applied_target_lm_head_weight_step", None)
        if applied is not None:
            applied_snapshot = self._target_lm_head_snapshots.get(applied)
            # Retain the applied version only when its snapshot can serve a
            # later _park_target_lm_head() restore. A sparse snapshot cannot
            # park, so keeping it just pins extra host memory for nothing.
            # Snapshots without mapping access (test placeholders) stay kept.
            if (
                not isinstance(applied_snapshot, dict)
                or applied_snapshot.get("row_indices", None) is None
            ):
                versions.add(applied)
        if keep_version is not None:
            versions.add(keep_version)
        for version in self._target_lm_head_snapshots.keys() - versions:
            del self._target_lm_head_snapshots[version]
        if self._target_lm_head_weight_step not in versions:
            self._pending_target_lm_head_weight = None
            self._pending_target_lm_head_row_indices = None
            self._pending_target_lm_head_source_vocab_size = None
            self._pending_target_lm_head_chunked_apply = False

    def select_target_lm_head_version(self, global_step: int) -> bool:
        """Stage cached actor head and synced embedding required by samples."""

        version = int(global_step)
        self._last_target_version_miss_reason = None
        sync_cfg = getattr(self, "_target_embedding_sync_config", None)
        embed_sync_enabled = bool(getattr(sync_cfg, "enabled", False))
        snapshot = self._target_lm_head_snapshots.get(version)
        if snapshot is None:
            self._last_target_version_miss_reason = "head"
            if embed_sync_enabled:
                self._clear_pending_target_embedding(clear_selection=True)
            return False
        if embed_sync_enabled:
            required_emb_rows = None
            if bool(getattr(sync_cfg, "row_restricted", False)):
                row_getter = getattr(self, "get_target_embedding_row_indices", None)
                if callable(row_getter):
                    try:
                        req_row_info = row_getter(
                            target_version=version, include_full_vocab=True
                        )
                    except TypeError:
                        req_row_info = row_getter()
                    if (
                        isinstance(req_row_info, Mapping)
                        and req_row_info.get("row_indices") is not None
                    ):
                        required_emb_rows = req_row_info["row_indices"]
            if not self.select_target_embedding_version(
                version, required_row_indices=required_emb_rows
            ):
                self._last_target_version_miss_reason = "embedding"
                return False
            if bool(getattr(self, "_rollout_versioned_heads", False)):
                seed_fallback_ver = getattr(
                    self, "_target_embedding_seed_fallback_version", None
                )
                if seed_fallback_ver != version:
                    head_src_ver = snapshot.get("source_target_version")
                    emb_snapshots = (
                        getattr(self, "_target_embedding_snapshots", None) or {}
                    )
                    selected_emb_step = getattr(
                        self, "_selected_target_embedding_weight_step", None
                    )
                    emb_snap = (
                        emb_snapshots.get(int(selected_emb_step))
                        if selected_emb_step is not None
                        else None
                    )
                    emb_src_ver = (
                        emb_snap.get("source_target_version")
                        if isinstance(emb_snap, Mapping)
                        else None
                    )
                    emb_src_mismatch = False
                    if selected_emb_step is None:
                        emb_src_mismatch = head_src_ver is not None
                    elif int(selected_emb_step) == version:
                        if emb_snap is not None:
                            emb_src_mismatch = emb_src_ver != head_src_ver
                        elif (
                            getattr(self, "_applied_target_embedding_weight_step", None)
                            != version
                        ):
                            emb_src_mismatch = head_src_ver is not None
                    elif (
                        emb_snap is not None
                        and emb_src_ver is not None
                        and head_src_ver is not None
                    ):
                        # Interval > 1 legitimately reuses an older embedding
                        # snapshot; forbid only future embedding weights.
                        emb_src_mismatch = int(emb_src_ver) > int(head_src_ver)
                    if emb_src_mismatch:
                        self._clear_pending_target_embedding(clear_selection=True)
                        self._target_embedding_seed_fallback_version = None
                        self._embed_sync_stale_versions = (
                            int(getattr(self, "_embed_sync_stale_versions", 0)) + 1
                        )
                        self._last_target_version_miss_reason = "embedding"
                        logger.warning(
                            "[BubbleTime] target embedding source_target_version mismatch: "
                            "rank=%s version=%s selected_emb_step=%s head_source=%s embed_source=%s",
                            getattr(self, "rank", -1),
                            version,
                            selected_emb_step,
                            head_src_ver,
                            emb_src_ver,
                        )
                        return False
        if (
            self._applied_target_lm_head_weight_step == version
            and self._target_lm_head_module() is not None
        ):
            # Cleanup may have moved the already-correct head to CPU. The next
            # activation only needs the normal module device move; copying the
            # same cached tensor into it again adds no correctness value.
            self._pending_target_lm_head_weight = None
            self._pending_target_lm_head_row_indices = None
            self._pending_target_lm_head_source_vocab_size = None
            self._pending_target_lm_head_chunked_apply = False
            self._target_lm_head_weight_step = version
            logger.info(
                "[BubbleTime] reused applied target lm_head: rank=%s "
                "target_version=%s cached_versions=%s",
                self.rank,
                version,
                sorted(self._target_lm_head_snapshots),
            )
            return True
        self._pending_target_lm_head_weight = snapshot["weight"]
        self._pending_target_lm_head_row_indices = snapshot["row_indices"]
        self._pending_target_lm_head_source_vocab_size = snapshot["source_vocab_size"]
        self._pending_target_lm_head_chunked_apply = bool(snapshot["chunked_apply"])
        self._target_lm_head_weight_step = version
        logger.info(
            "[BubbleTime] selected cached target lm_head: rank=%s "
            "target_version=%s cached_versions=%s",
            self.rank,
            version,
            sorted(self._target_lm_head_snapshots),
        )
        return True

    def get_target_lm_head_row_indices(self) -> Optional[dict[str, Any]]:
        """Return target lm_head row indices needed by the current drafter loss."""
        if self._is_block_drafter_backend():
            return self._build_target_lm_head_row_indices_from_dflash_data()
        if getattr(self.backend, "model_type", None) != "eagle3":
            return None
        if self.model is not None:
            draft_model = (
                self.model.module if hasattr(self.model, "module") else self.model
            )
            t2d = getattr(draft_model, "t2d", None)
            row_info = self._build_target_lm_head_row_indices_from_t2d(t2d)
            if row_info is None:
                row_info = self._build_target_lm_head_row_indices_from_drafter_config()
            if row_info is not None:
                self._cached_target_lm_head_row_indices = row_info
            return row_info
        if self._cached_target_lm_head_row_indices is not None:
            return self._cached_target_lm_head_row_indices

        row_info = self._load_target_lm_head_row_indices_from_checkpoint()
        if row_info is not None:
            self._cached_target_lm_head_row_indices = row_info
            return row_info
        row_info = self._build_target_lm_head_row_indices_from_drafter_config()
        if row_info is not None:
            self._cached_target_lm_head_row_indices = row_info
        return row_info

    def _target_lm_head_vocab_size(self) -> Optional[int]:
        lm_head = self._target_lm_head_module()
        if lm_head is not None and getattr(lm_head, "out_features", None) is not None:
            return int(lm_head.out_features)
        model_config = getattr(self, "model_config", None)
        vocab_size = getattr(model_config, "vocab_size", None)
        if vocab_size is not None:
            return int(vocab_size)
        try:
            return int(self.config.actor_rollout_ref.model.get("vocab_size"))
        except Exception:  # noqa: BLE001
            return None

    def _dflash_target_lm_head_row_source_items(self) -> list[dict[str, Any]]:
        current_step = int(self.current_rl_step)
        if self.use_data_buffer and len(self.data_buffer) > 0:
            sample_last_n = int(
                self.config.rollout.drafter.training.get("sample_last_n_steps", 2)
            )
            items = self.data_buffer.get_data_from_last_n_steps(sample_last_n)
            if items:
                return items
        # Bubble Time can append old-logprob collected samples with an explicit
        # source ``step``/``target_version`` before the drafter worker's local
        # ``current_rl_step`` has been advanced to that PPO step.  Do not let
        # that transient bookkeeping skew disable row-restricted target-head
        # sync; use the newest homogeneous collected version for row discovery.
        versioned_items = [
            item
            for item in self.collected_data
            if item.get("target_version", item.get("step")) is not None
        ]
        if not versioned_items:
            return [
                item
                for item in self.collected_data
                if int(item.get("step", current_step)) == current_step
            ]
        newest_version = max(
            int(item.get("target_version", item.get("step", current_step)))
            for item in versioned_items
        )
        if newest_version <= current_step:
            current_items = [
                item
                for item in self.collected_data
                if int(item.get("step", current_step)) == current_step
            ]
            if current_items:
                return current_items
        return [
            item
            for item in versioned_items
            if int(item.get("target_version", item.get("step", current_step)))
            == newest_version
        ]

    def _build_target_lm_head_row_indices_from_dflash_data(
        self,
    ) -> Optional[dict[str, Any]]:
        """Return a conservative DFlash restricted-CE row set from collected tokens.

        DFlash restricted CE builds its vocab from the per-batch ``input_ids`` and
        active targets.  The active targets are gathered from the same sample
        windows, so syncing all valid token ids from candidate DFlash training
        samples preserves the original loss semantics while avoiding a full
        lm_head transfer.
        """
        loss_mode = str(self._block_drafter_config_value("loss_mode", "full_vocab"))
        if loss_mode != "restricted_ce":
            return None

        source_vocab_size = self._target_lm_head_vocab_size()
        if source_vocab_size is None or source_vocab_size <= 0:
            return None

        token_chunks = []
        for item in self._dflash_target_lm_head_row_source_items():
            input_ids = item.get("input_ids")
            if not torch.is_tensor(input_ids):
                continue
            input_ids = cast(torch.Tensor, input_ids)
            flat_ids = input_ids.detach().reshape(-1).to(dtype=torch.long, device="cpu")
            valid = flat_ids[(flat_ids >= 0) & (flat_ids < int(source_vocab_size))]
            if int(valid.numel()) > 0:
                token_chunks.append(valid)
        if not token_chunks:
            return None

        row_indices = (
            torch.unique(torch.cat(token_chunks), sorted=True)
            .to(dtype=torch.long)
            .contiguous()
        )
        selected_rows = int(row_indices.numel())
        if selected_rows <= 0 or selected_rows >= int(source_vocab_size):
            return None
        return {
            "row_indices": row_indices,
            "source_vocab_size": int(source_vocab_size),
            "selected_rows": selected_rows,
            "source": f"{self._block_drafter_metric_prefix()}_collected_tokens",
        }

    def _build_target_lm_head_row_indices_from_t2d(
        self, t2d: Optional[torch.Tensor]
    ) -> Optional[dict[str, Any]]:
        if t2d is None or not torch.is_tensor(t2d):
            return None

        t2d_cpu = t2d.detach().to(device="cpu", dtype=torch.bool).flatten()
        source_vocab_size = int(t2d_cpu.numel())
        row_indices = (
            torch.nonzero(t2d_cpu, as_tuple=False)
            .flatten()
            .to(dtype=torch.long)
            .contiguous()
        )
        selected_rows = int(row_indices.numel())
        if selected_rows <= 0 or selected_rows >= source_vocab_size:
            return None
        return {
            "row_indices": row_indices,
            "source_vocab_size": source_vocab_size,
            "selected_rows": selected_rows,
        }

    def _build_target_lm_head_row_indices_from_drafter_config(
        self,
    ) -> Optional[dict[str, Any]]:
        """Fallback for EAGLE3 checkpoints that use the default prefix draft vocab."""
        model_path = self.config.rollout.drafter.get("model_path")
        if not model_path:
            return None
        config_path = os.path.join(str(model_path), "config.json")
        try:
            with open(config_path, "r", encoding="utf-8") as config_file:
                drafter_config = json.load(config_file)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(drafter_config, dict):
            return None

        vocab_size = drafter_config.get("vocab_size")
        draft_vocab_size = drafter_config.get("draft_vocab_size", vocab_size)
        if vocab_size is None or draft_vocab_size is None:
            return None
        vocab_size = int(vocab_size)
        draft_vocab_size = int(draft_vocab_size)
        if draft_vocab_size <= 0 or draft_vocab_size >= vocab_size:
            return None

        row_indices = torch.arange(draft_vocab_size, dtype=torch.long).contiguous()
        logger.debug(
            "[drafter target lm_head rows] using prefix vocab from drafter config model_path=%s "
            "target_vocab=%s selected_rows=%s",
            model_path,
            vocab_size,
            draft_vocab_size,
        )
        return {
            "row_indices": row_indices,
            "source_vocab_size": vocab_size,
            "selected_rows": draft_vocab_size,
        }

    def _load_target_lm_head_row_indices_from_checkpoint(
        self,
    ) -> Optional[dict[str, Any]]:
        model_path = self.config.rollout.drafter.get("model_path")
        if not model_path or not os.path.isdir(model_path):
            return None
        try:
            t2d = self._load_checkpoint_tensor(model_path, "t2d")
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Failed to load EAGLE3 t2d from drafter checkpoint %s: %s",
                model_path,
                exc,
            )
            return None
        row_info = self._build_target_lm_head_row_indices_from_t2d(t2d)
        if row_info is not None:
            logger.debug(
                "[drafter target lm_head rows] loaded t2d from checkpoint model_path=%s "
                "target_vocab=%s selected_rows=%s",
                model_path,
                row_info["source_vocab_size"],
                row_info["selected_rows"],
            )
        return row_info

    def _load_checkpoint_tensor(
        self, model_path: str, logical_name: str
    ) -> torch.Tensor:
        index_paths = glob.glob(os.path.join(model_path, "*.index.json"))
        if len(index_paths) > 1:
            raise FileNotFoundError(f"Multiple index.json files found in {model_path}")
        if index_paths:
            with open(index_paths[0], "r") as f:
                index_json = json.load(f)
            weight_map = index_json.get("weight_map", {})
            selected_key = self._select_checkpoint_tensor_key(
                weight_map.keys(), logical_name
            )
            if selected_key is None:
                raise KeyError(
                    f"Cannot find {logical_name} in checkpoint index {index_paths[0]}"
                )
            ckpt_file = os.path.join(model_path, weight_map[selected_key])
            return self._load_tensor_from_checkpoint_file(ckpt_file, selected_key)

        for filename in ("model.safetensors", "pytorch_model.bin"):
            ckpt_file = os.path.join(model_path, filename)
            if os.path.exists(ckpt_file):
                return self._load_tensor_from_checkpoint_file(ckpt_file, logical_name)
        raise FileNotFoundError(
            f"No model index, model.safetensors or pytorch_model.bin found in {model_path}"
        )

    @staticmethod
    def _select_checkpoint_tensor_key(keys, logical_name: str) -> Optional[str]:
        keys = list(keys)
        if logical_name in keys:
            return logical_name
        suffix = f".{logical_name}"
        return next((key for key in keys if str(key).endswith(suffix)), None)

    def _load_tensor_from_checkpoint_file(
        self, ckpt_file: str, logical_name: str
    ) -> torch.Tensor:
        if ckpt_file.endswith(".safetensors"):
            from safetensors import safe_open

            with safe_open(ckpt_file, framework="pt", device="cpu") as f:
                selected_key = self._select_checkpoint_tensor_key(
                    f.keys(), logical_name
                )
                if selected_key is None:
                    raise KeyError(f"Cannot find {logical_name} in {ckpt_file}")
                return f.get_tensor(selected_key)

        try:
            state_dict = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(ckpt_file, map_location="cpu")
        if (
            isinstance(state_dict, dict)
            and "state_dict" in state_dict
            and isinstance(state_dict["state_dict"], dict)
        ):
            state_dict = state_dict["state_dict"]
        if not isinstance(state_dict, dict):
            raise TypeError(
                f"Unsupported checkpoint object type for {ckpt_file}: {type(state_dict)}"
            )
        selected_key = self._select_checkpoint_tensor_key(
            state_dict.keys(), logical_name
        )
        if selected_key is None:
            raise KeyError(f"Cannot find {logical_name} in {ckpt_file}")
        return state_dict[selected_key]

    def _target_lm_head_module(self):
        target_model = getattr(self.backend, "target_model", None)
        if target_model is not None and getattr(target_model, "fc", None) is not None:
            return target_model.fc
        target_lm_head = getattr(self.backend, "target_lm_head", None)
        if (
            target_lm_head is not None
            and getattr(target_lm_head, "fc", None) is not None
        ):
            return target_lm_head.fc
        return None

    @staticmethod
    def _copy_full_target_lm_head(
        target_weight: torch.Tensor, source_weight: torch.Tensor
    ) -> None:
        chunk_bytes = 256 * 1024 * 1024
        row_bytes = max(target_weight.shape[1] * target_weight.element_size(), 1)
        chunk_rows = max(1, chunk_bytes // row_bytes)
        for start in range(0, target_weight.shape[0], chunk_rows):
            end = min(start + chunk_rows, target_weight.shape[0])
            target_weight[start:end].copy_(source_weight[start:end], non_blocking=False)

    def _park_target_lm_head(self) -> bool:
        if (
            not self.dspark_history_window
            or getattr(self.backend, "target_model", None) is not None
        ):
            return False
        head = self._target_lm_head_module()
        version = self._applied_target_lm_head_weight_step
        snapshot = (
            self._target_lm_head_snapshots.get(version) if version is not None else None
        )
        if (
            type(head) is not torch.nn.Linear
            or head.bias is not None
            or head.weight.requires_grad
            or head.weight.dtype != torch.float32
            or head.weight.device.type != self.runtime_device.type
            or snapshot is None
            or snapshot["row_indices"] is not None
        ):
            return False
        source = snapshot["weight"]
        if (
            source.device.type != "cpu"
            or source.dtype != torch.bfloat16
            or source.shape != head.weight.shape
        ):
            return False

        if self.runtime_device.type == "npu":
            self.device_module.synchronize()
        # Retain the exact applied head even if history pruning drops this version.
        head.weight = torch.nn.Parameter(
            torch.empty_like(head.weight, device="meta"), requires_grad=False
        )
        self._parked_target_lm_head_source = source
        self._parked_target_lm_head_version = version
        self._parked_target_lm_head_shared = snapshot.get("shared", False)
        return True

    @torch.no_grad()
    def _restore_parked_target_lm_head(self, device: torch.device | str) -> None:
        head = self._target_lm_head_module()
        source = self._parked_target_lm_head_source
        if head is None or source is None:
            raise RuntimeError("Parked target head is missing its restore source")
        restored = torch.empty_like(head.weight, device=device)
        self._copy_full_target_lm_head(restored, source)
        # Make the weight visible only when every row has been restored.
        head.weight = torch.nn.Parameter(restored, requires_grad=False)
        self._parked_target_lm_head_source = None

    def _move_target_lm_head(self, device: torch.device | str) -> bool:
        """Move the backend's frozen target head to the requested device."""
        moving_to_cpu = device == "cpu" or getattr(device, "type", None) == "cpu"
        if getattr(self, "_parked_target_lm_head_source", None) is not None:
            if not moving_to_cpu:
                self._restore_parked_target_lm_head(device)
            return True
        if (
            moving_to_cpu
            and getattr(getattr(self, "runtime_device", None), "type", None) == "npu"
            and self._park_target_lm_head()
        ):
            return True
        for attribute in ("target_model", "target_lm_head"):
            target_head = getattr(self.backend, attribute, None)
            if target_head is None:
                continue
            cache_enabled = device_name == "cuda" and getattr(
                self, "_gpu_head_host_reuse", False
            )
            if cache_enabled:
                from verl_speco.trainer.gpu_transfer import FrozenHeadHostCache

                cache = getattr(self, "_gpu_head_host_cache", None)
                if cache is None:
                    cache = self._gpu_head_host_cache = FrozenHeadHostCache()
                head = self._target_lm_head_module()
                parameters = list(target_head.parameters())
                eligible = (
                    head is not None
                    and len(parameters) == 1
                    and parameters[0] is head.weight
                    and not head.weight.requires_grad
                    and not list(target_head.buffers())
                )
                version = self._target_lm_head_weight_step
                destination = torch.device(device)
                if eligible and destination.type == "cpu":
                    reused, reason, avoided = cache.restore(head.weight, version)
                    self._record_gpu_transfer(
                        "head_restore",
                        {
                            "cache_hit": int(reused),
                            "avoided_d2h_bytes": avoided,
                            "fallback_reason": reason,
                            "version": version,
                            "dtype": str(head.weight.dtype),
                        },
                    )
                    if reused:
                        return True
                elif eligible and destination.type == "cuda":
                    captured = cache.capture(head.weight, version)
                    target_head.to(device)
                    if captured:
                        cache.arm(head.weight)
                    self._record_gpu_transfer(
                        "head_capture",
                        {
                            "captured": int(captured),
                            "version": version,
                            "host_bytes": head.weight.numel()
                            * head.weight.element_size()
                            if captured
                            else 0,
                            "dtype": str(head.weight.dtype),
                        },
                    )
                    return True
                else:
                    cache.clear()
                    self._record_gpu_transfer(
                        "head_restore",
                        {
                            "cache_hit": 0,
                            "fallback_reason": "unsupported_or_trainable_head",
                        },
                    )
            target_head.to(device)
            logger.debug(
                "[Rank %s] Moved %s to %s",
                getattr(self, "rank", -1),
                attribute,
                device,
            )
            return True
        return False

    @torch.no_grad()
    def _apply_pending_target_lm_head_weight(self) -> bool:
        if self._pending_target_lm_head_weight is None:
            # Selecting the already-applied version does not stage new weights.
            if getattr(self, "_parked_target_lm_head_source", None) is not None:
                self._restore_parked_target_lm_head(self.runtime_device)
            return False

        lm_head = self._target_lm_head_module()
        if lm_head is None:
            return False

        if getattr(self, "_parked_target_lm_head_source", None) is not None:
            self._restore_parked_target_lm_head(self.runtime_device)
        target_weight = lm_head.weight
        source_weight = self._pending_target_lm_head_weight
        source_row_indices = self._pending_target_lm_head_row_indices
        source_vocab_size = self._pending_target_lm_head_source_vocab_size
        cache = getattr(self, "_gpu_head_host_cache", None)
        if cache is not None:
            cache.clear()
        if source_row_indices is not None:
            if source_weight.dim() != 2:
                raise ValueError(
                    "Sparse target lm_head sync expects a 2D weight tensor, "
                    f"got source={tuple(source_weight.shape)}"
                )
            if int(source_row_indices.numel()) != int(source_weight.shape[0]):
                raise ValueError(
                    "Sparse target lm_head sync row count mismatch: "
                    f"rows={int(source_row_indices.numel())}, weight_rows={int(source_weight.shape[0])}"
                )
            if source_vocab_size is not None and int(target_weight.shape[0]) != int(
                source_vocab_size
            ):
                lm_head = self._resize_target_lm_head_to_vocab_size(
                    lm_head, int(source_vocab_size)
                )
                target_weight = lm_head.weight
            if int(source_row_indices.numel()) <= 0:
                self._applied_target_lm_head_weight_step = (
                    self._target_lm_head_weight_step
                )
                self._pending_target_lm_head_weight = None
                self._pending_target_lm_head_row_indices = None
                self._pending_target_lm_head_source_vocab_size = None
                self._pending_target_lm_head_chunked_apply = False
                return True
            if (
                int(source_row_indices.max().item()) >= int(target_weight.shape[0])
                or int(source_row_indices.min().item()) < 0
            ):
                raise ValueError(
                    "Sparse target lm_head sync row index out of range: "
                    f"target_rows={int(target_weight.shape[0])}, "
                    f"min={int(source_row_indices.min().item())}, max={int(source_row_indices.max().item())}"
                )
            target_weight.index_copy_(
                0,
                source_row_indices.to(device=target_weight.device, dtype=torch.long),
                source_weight.to(
                    device=target_weight.device,
                    dtype=target_weight.dtype,
                    non_blocking=True,
                ),
            )
            lm_head.requires_grad_(False)
            logger.debug(
                "[drafter target lm_head sync] applied sparse global_step=%s rows=%s/%s dtype=%s device=%s",
                self._target_lm_head_weight_step,
                int(source_row_indices.numel()),
                int(target_weight.shape[0]),
                target_weight.dtype,
                target_weight.device,
            )
            self._applied_target_lm_head_weight_step = self._target_lm_head_weight_step
            self._pending_target_lm_head_weight = None
            self._pending_target_lm_head_row_indices = None
            self._pending_target_lm_head_source_vocab_size = None
            self._pending_target_lm_head_chunked_apply = False
            return True

        if tuple(source_weight.shape) != tuple(target_weight.shape):
            lm_head = self._resize_target_lm_head_to_weight(lm_head, source_weight)
            target_weight = lm_head.weight
            if tuple(source_weight.shape) != tuple(target_weight.shape):
                raise ValueError(
                    "Target lm_head weight shape mismatch for drafter training: "
                    f"source={tuple(source_weight.shape)}, target={tuple(target_weight.shape)}"
                )

        chunked_apply = bool(
            getattr(self, "_pending_target_lm_head_chunked_apply", False)
            and target_weight.device.type == "npu"
            and source_weight.dim() == 2
        )
        if chunked_apply:
            copy_started = time.perf_counter()
            self._copy_full_target_lm_head(target_weight, source_weight)
            if getattr(self, "rank", -1) == 0:
                logger.info(
                    "[drafter target lm_head sync] deferred_npu_apply shape=%s "
                    "dtype=%s chunk_mib=256 elapsed=%.2fs",
                    tuple(target_weight.shape),
                    target_weight.dtype,
                    time.perf_counter() - copy_started,
                )
        elif (
            device_name == "cuda"
            and getattr(self, "_gpu_head_host_reuse", False)
            and target_weight.device.type == "cpu"
            and source_weight.device.type == "cpu"
        ):
            copy_started = time.perf_counter()
            # copy_ performs the same dtype conversion without a full-size .to()
            # temporary, retaining ownership of the backend's CPU head storage.
            target_weight.copy_(source_weight)
            self._record_gpu_transfer(
                "head_apply",
                {
                    "elapsed_s": time.perf_counter() - copy_started,
                    "bytes": target_weight.numel() * target_weight.element_size(),
                    "direct_cpu_copy": 1,
                    "version": self._target_lm_head_weight_step,
                    "source_dtype": str(source_weight.dtype),
                    "target_dtype": str(target_weight.dtype),
                },
            )
        else:
            target_weight.copy_(
                source_weight.to(
                    device=target_weight.device,
                    dtype=target_weight.dtype,
                    non_blocking=True,
                )
            )
        lm_head.requires_grad_(False)
        if logger.isEnabledFor(logging.DEBUG):
            block = (
                target_weight[
                    : min(8, int(target_weight.size(0))),
                    : min(8, int(target_weight.size(1))),
                ]
                .detach()
                .float()
            )
            row0_norm = (
                target_weight[0].detach().float().norm()
                if int(target_weight.size(0)) > 0
                else None
            )
            row_last_norm = (
                target_weight[-1].detach().float().norm()
                if int(target_weight.size(0)) > 0
                else None
            )
            logger.debug(
                "[drafter target lm_head sync] applied global_step=%s shape=%s dtype=%s device=%s "
                "block_sum=%.6g row0_norm=%s row_last_norm=%s",
                self._target_lm_head_weight_step,
                tuple(target_weight.shape),
                target_weight.dtype,
                target_weight.device,
                float(block.sum().detach().cpu().item()),
                None
                if row0_norm is None
                else round(float(row0_norm.detach().cpu().item()), 6),
                None
                if row_last_norm is None
                else round(float(row_last_norm.detach().cpu().item()), 6),
            )
        if last_hidden_logprob_check_enabled() and int(target_weight.size(0)) > 0:
            probe_indices = sorted(
                {
                    0,
                    max(int(target_weight.size(0)) // 2 - 1, 0),
                    min(
                        int(target_weight.size(0)) // 2, int(target_weight.size(0)) - 1
                    ),
                    int(target_weight.size(0)) - 1,
                }
            )
            probe_norms = {}
            for row_idx in probe_indices:
                row_norm = target_weight[row_idx].detach().float().norm()
                probe_norms[f"row_{row_idx}_norm"] = round(
                    float(row_norm.detach().cpu().item()), 6
                )
            logger.debug(
                "[drafter target lm_head sync debug] global_step=%s probe_norms=%s",
                self._target_lm_head_weight_step,
                probe_norms,
            )
        self._applied_target_lm_head_weight_step = self._target_lm_head_weight_step
        self._pending_target_lm_head_weight = None
        self._pending_target_lm_head_row_indices = None
        self._pending_target_lm_head_source_vocab_size = None
        self._pending_target_lm_head_chunked_apply = False
        return True

    def _resize_target_lm_head_to_vocab_size(self, lm_head, vocab_size: int):
        if vocab_size <= 0 or int(lm_head.out_features) == int(vocab_size):
            return lm_head

        new_head = torch.nn.Linear(
            lm_head.in_features,
            int(vocab_size),
            bias=False,
            device=lm_head.weight.device,
            dtype=lm_head.weight.dtype,
        )
        new_head.requires_grad_(False)

        target_model = getattr(self.backend, "target_model", None)
        target_lm_head = getattr(self.backend, "target_lm_head", None)
        if target_model is not None and getattr(target_model, "fc", None) is lm_head:
            target_model.fc = new_head
            return target_model.fc
        if (
            target_lm_head is not None
            and getattr(target_lm_head, "fc", None) is lm_head
        ):
            target_lm_head.fc = new_head
            return target_lm_head.fc
        return lm_head

    def _resize_target_lm_head_to_weight(self, lm_head, source_weight: torch.Tensor):
        if source_weight.dim() != 2 or int(source_weight.shape[1]) != int(
            lm_head.in_features
        ):
            return lm_head
        new_vocab_size = int(source_weight.shape[0])
        if new_vocab_size == int(lm_head.out_features):
            return lm_head

        new_head = torch.nn.Linear(
            lm_head.in_features,
            new_vocab_size,
            bias=False,
            device=lm_head.weight.device,
            dtype=lm_head.weight.dtype,
        )
        new_head.requires_grad_(False)

        target_model = getattr(self.backend, "target_model", None)
        target_lm_head = getattr(self.backend, "target_lm_head", None)
        if target_model is not None and getattr(target_model, "fc", None) is lm_head:
            target_model.fc = new_head
            logger.debug(
                "[drafter target lm_head sync] resized target_model.fc from out_features=%s to out_features=%s",
                lm_head.out_features,
                new_vocab_size,
            )
            return target_model.fc
        if (
            target_lm_head is not None
            and getattr(target_lm_head, "fc", None) is lm_head
        ):
            target_lm_head.fc = new_head
            logger.debug(
                "[drafter target lm_head sync] resized target_lm_head.fc from out_features=%s to out_features=%s",
                lm_head.out_features,
                new_vocab_size,
            )
            return target_lm_head.fc
        return lm_head

    def collect_online_data(
        self,
        batch: dict,
        hidden_states: torch.Tensor,
        target_logprobs: torch.Tensor | None = None,
    ) -> bool:
        """Collect online data from inference for drafter training.

        This method stores hidden states in the cross-step DataBuffer only when
        use_data_buffer=True. Otherwise it keeps only the current-step samples.
        """
        input_ids = batch.get("input_ids")
        if input_ids is None:
            logger.debug(f"[Rank {self.rank}] Non-batched data in input_ids")
            return False

        # 1、异步拷贝，GPU在后台进行数据搬运，避免阻塞Rollout Stream
        use_logits = bool(self.config.rollout.drafter.training.get("use_logits", False))
        if not use_logits:
            # Phase 4: use_logits=False reconstructs supervision from the
            # synced target_lm_head(last_hidden_states). Do not keep stale
            # SGLang output_top_logprobs payloads in collected samples.
            target_logprobs = None
        elif target_logprobs is not None and not isinstance(
            target_logprobs, torch.Tensor
        ):
            logger.debug(
                f"[Rank {self.rank}] Unsupported target_logprobs type: {type(target_logprobs)}"
            )
            target_logprobs = None
        hidden_states_layout = batch.get("hidden_states_layout")
        if hidden_states_layout is None:
            hidden_states_layout = (
                "dflash_aux"
                if self._is_block_drafter_backend()
                else "eagle3_aux_plus_last"
            )

        source_tensors = [input_ids, hidden_states]
        hidden_positions = batch.get("hidden_positions")
        if isinstance(hidden_positions, torch.Tensor):
            source_tensors.append(hidden_positions)
        else:
            hidden_positions = None
        hidden_raw_target_logprobs = batch.get("hidden_raw_target_logprobs")
        if isinstance(hidden_raw_target_logprobs, torch.Tensor):
            source_tensors.append(hidden_raw_target_logprobs)
        else:
            hidden_raw_target_logprobs = None
        hidden_raw_target_logprobs_positions = batch.get(
            "hidden_raw_target_logprobs_positions"
        )
        if isinstance(hidden_raw_target_logprobs_positions, torch.Tensor):
            source_tensors.append(hidden_raw_target_logprobs_positions)
        else:
            hidden_raw_target_logprobs_positions = None
        target_logz = batch.get("target_logz")
        if isinstance(target_logz, torch.Tensor):
            source_tensors.append(target_logz)
        else:
            target_logz = None
        if target_logprobs is not None:
            source_tensors.append(target_logprobs)
        if "responses" in batch and batch["responses"] is not None:
            source_tensors.append(batch["responses"])
        if "prompts" in batch and batch["prompts"] is not None:
            source_tensors.append(batch["prompts"])

        use_copy_stream = self.copy_stream is not None and any(
            isinstance(t, torch.Tensor) and t.device.type == device_name
            for t in source_tensors
        )

        if use_copy_stream:
            with self.device_module.stream(self.copy_stream):
                cpu_input_ids = input_ids.to("cpu", non_blocking=True)
                cpu_h_states = hidden_states.to("cpu", non_blocking=True)
                cpu_target_logprobs = (
                    target_logprobs.to("cpu", non_blocking=True)
                    if target_logprobs is not None
                    else None
                )
                cpu_hidden_positions = (
                    hidden_positions.to("cpu", non_blocking=True)
                    if hidden_positions is not None
                    else None
                )
                cpu_hidden_raw_target_logprobs = (
                    hidden_raw_target_logprobs.to("cpu", non_blocking=True)
                    if hidden_raw_target_logprobs is not None
                    else None
                )
                cpu_hidden_raw_target_logprobs_positions = (
                    hidden_raw_target_logprobs_positions.to("cpu", non_blocking=True)
                    if hidden_raw_target_logprobs_positions is not None
                    else None
                )
                cpu_target_logz = (
                    target_logz.to("cpu", dtype=torch.float32, non_blocking=True)
                    if target_logz is not None
                    else None
                )
                cpu_responses = (
                    batch["responses"].to("cpu", non_blocking=True)
                    if batch.get("responses") is not None
                    else None
                )
                cpu_prompts = (
                    batch["prompts"].to("cpu", non_blocking=True)
                    if batch.get("prompts") is not None
                    else None
                )

            self.device_module.current_stream().wait_stream(self.copy_stream)
        else:
            cpu_input_ids = input_ids.to("cpu")
            cpu_h_states = hidden_states.to("cpu")
            cpu_target_logprobs = (
                target_logprobs.to("cpu") if target_logprobs is not None else None
            )
            cpu_hidden_positions = (
                hidden_positions.to("cpu") if hidden_positions is not None else None
            )
            cpu_hidden_raw_target_logprobs = (
                hidden_raw_target_logprobs.to("cpu")
                if hidden_raw_target_logprobs is not None
                else None
            )
            cpu_hidden_raw_target_logprobs_positions = (
                hidden_raw_target_logprobs_positions.to("cpu")
                if hidden_raw_target_logprobs_positions is not None
                else None
            )
            cpu_target_logz = (
                target_logz.to("cpu", dtype=torch.float32)
                if target_logz is not None
                else None
            )
            cpu_responses = (
                batch["responses"].to("cpu")
                if batch.get("responses") is not None
                else None
            )
            cpu_prompts = (
                batch["prompts"].to("cpu") if batch.get("prompts") is not None else None
            )

        if cpu_target_logz is not None:
            while cpu_target_logz.dim() > 2 and cpu_target_logz.size(-1) == 1:
                cpu_target_logz = cpu_target_logz.squeeze(-1)
            if cpu_target_logz.dim() == 1:
                cpu_target_logz = cpu_target_logz.unsqueeze(0)

        window_loss_mask = batch.get("speco_window_loss_mask")
        if window_loss_mask is not None:
            if (
                not torch.is_tensor(window_loss_mask)
                or window_loss_mask.dtype != torch.bool
                or window_loss_mask.shape != cpu_input_ids.shape
            ):
                raise ValueError(
                    "DSpark window loss mask must be boolean and aligned to input IDs"
                )
            window_loss_mask = window_loss_mask.detach().cpu()

        batch_size = cpu_input_ids.size(0)

        input_seq_length = cpu_input_ids.size(1)
        hidden_seq_length = cpu_h_states.size(1)
        if min(input_seq_length, hidden_seq_length) <= 0:
            return False

        model_config = getattr(self, "model_config", None)
        pad_id = int(
            getattr(model_config, "pad_token_id", self.pad_token_id)
            or self.pad_token_id
        )
        # Only DSpark carries its trailing label separately (``next_token_ids``),
        # so it alone keeps context tokens aligned one-to-one with hidden rows.
        # Every other drafter (including DFlash, DFlash2 and Domino) keeps the
        # trailing label row in ``input_ids`` (one row longer than the hidden
        # window), which the block-drafter batch builder exposes as label_ids.
        model_type = getattr(self.backend, "model_type", None)
        accepted_any = False
        input_tail_rows = self._online_input_tail_rows()
        # DSpark keeps context tokens aligned one-to-one with hidden rows, but
        # its labels are shifted by one token. Reserve the trailing token
        # separately instead of exposing it as an extra context row.
        shifted_block_labels = model_type == "dspark"
        required_trailing_rows = max(input_tail_rows, 1 if shifted_block_labels else 0)
        for i in range(batch_size):
            # Legacy samples without explicit positions were collected from a
            # next-token hidden-state stream and use ``input_len - 1`` as the
            # alignment frame for every backend.  Keep that start-position
            # inference stable; ``input_tail_rows`` only controls the emitted
            # window length once the start row is known.
            expected_hidden_rows = max(input_seq_length - 1, 0)
            raw_positions_item_for_alignment = None
            if (
                cpu_hidden_raw_target_logprobs is not None
                and cpu_hidden_raw_target_logprobs_positions is not None
            ):
                raw_rows_for_alignment = int(cpu_hidden_raw_target_logprobs[i].size(0))
                candidate_raw_positions = (
                    cpu_hidden_raw_target_logprobs_positions[i].reshape(-1).long()
                )
                if int(candidate_raw_positions.numel()) >= raw_rows_for_alignment:
                    raw_positions_item_for_alignment = candidate_raw_positions[
                        :raw_rows_for_alignment
                    ]
            hidden_positions_item = None
            if cpu_hidden_positions is not None:
                hidden_positions_item = (
                    cpu_hidden_positions[i].reshape(-1)[:hidden_seq_length].long()
                )
                if hidden_positions_item.numel() <= 0:
                    hidden_positions_item = None
            hidden_position_start = _batch_item_int(
                batch.get("hidden_position_start"), i
            )
            uses_hidden_positions = hidden_positions_item is not None
            require_rollout_positions = bool(
                (
                    self.config.rollout.drafter.training.get(
                        "collect_hidden_states_from_vllm", False
                    )
                    or self.config.rollout.drafter.training.get(
                        "collect_hidden_states_from_sgl", False
                    )
                )
            )
            if require_rollout_positions and (
                hidden_positions_item is None
                or int(hidden_positions_item.numel()) != hidden_seq_length
            ):
                logger.warning(
                    "[Rank %s] Drop drafter sample: missing or mismatched rollout hidden positions "
                    "sample=%s hidden_rows=%s positions=%s",
                    self.rank,
                    i,
                    hidden_seq_length,
                    int(hidden_positions_item.numel())
                    if hidden_positions_item is not None
                    else None,
                )
                continue
            if hidden_positions_item is not None:
                selected_hidden_row_end = int(hidden_positions_item.numel())
                contiguous_mask = (
                    hidden_positions_item[1:] == hidden_positions_item[:-1] + 1
                )
                if contiguous_mask.numel() > 0 and not bool(contiguous_mask.all()):
                    first_break = (
                        int(torch.nonzero(~contiguous_mask, as_tuple=False)[0].item())
                        + 1
                    )
                    selected_hidden_row_end = min(selected_hidden_row_end, first_break)
                    logger.warning(
                        "[Rank %s] Truncate drafter sample at first hidden-position break rows=%s/%s",
                        self.rank,
                        selected_hidden_row_end,
                        int(hidden_positions_item.numel()),
                    )

                if cpu_hidden_raw_target_logprobs is not None:
                    raw_rows = int(cpu_hidden_raw_target_logprobs[i].size(0))
                    if raw_positions_item_for_alignment is None:
                        logger.warning(
                            "[Rank %s] Drop logits sample with missing raw positions",
                            self.rank,
                        )
                        continue
                    common_rows = min(
                        selected_hidden_row_end,
                        raw_rows,
                        int(raw_positions_item_for_alignment.numel()),
                    )
                    raw_contiguous = (
                        raw_positions_item_for_alignment[1:common_rows]
                        == raw_positions_item_for_alignment[: max(common_rows - 1, 0)]
                        + 1
                    )
                    if raw_contiguous.numel() > 0 and not bool(raw_contiguous.all()):
                        raw_break = (
                            int(
                                torch.nonzero(~raw_contiguous, as_tuple=False)[0].item()
                            )
                            + 1
                        )
                        common_rows = min(common_rows, raw_break)
                    aligned = (
                        raw_positions_item_for_alignment[:common_rows]
                        == hidden_positions_item[:common_rows] + 1
                    )
                    if aligned.numel() > 0 and not bool(aligned.all()):
                        first_mismatch = int(
                            torch.nonzero(~aligned, as_tuple=False)[0].item()
                        )
                        common_rows = min(common_rows, first_mismatch)
                    selected_hidden_row_end = min(selected_hidden_row_end, common_rows)
                elif use_logits:
                    logger.warning(
                        "[Rank %s] Drop logits sample without raw top-k rows", self.rank
                    )
                    continue

                if selected_hidden_row_end <= 0:
                    logger.warning(
                        "[Rank %s] Drop sample with no aligned continuous prefix",
                        self.rank,
                    )
                    continue

                hidden_position_start = max(int(hidden_positions_item[0].item()), 0)
                # Explicit hidden_positions (SGLang or old-logprob capture) are
                # the source of truth. EAGLE keeps one look-ahead token; block
                # drafters use row-aligned inputs.
                max_hidden_rows = min(
                    selected_hidden_row_end,
                    hidden_seq_length,
                    max(
                        input_seq_length
                        - hidden_position_start
                        - required_trailing_rows,
                        0,
                    ),
                )
                hidden_start = 0
                hidden_feature_length = max_hidden_rows
                hidden_end = hidden_feature_length
                feature_start = hidden_position_start
                feature_end = min(
                    input_seq_length,
                    feature_start + hidden_feature_length + input_tail_rows,
                )
            else:
                if hidden_position_start is None:
                    hidden_position_start = max(
                        expected_hidden_rows - hidden_seq_length, 0
                    )
                # Legacy fallback for non-SGLang or older buffered samples.
                # New SGLang EAGLE3 samples should always carry hidden_positions.
                feature_start = min(max(hidden_position_start, 0), input_seq_length)
                hidden_start = 0
                hidden_feature_length = min(
                    hidden_seq_length,
                    max(
                        input_seq_length - feature_start - required_trailing_rows,
                        0,
                    ),
                )
                hidden_end = hidden_feature_length
                feature_end = min(
                    input_seq_length,
                    feature_start + hidden_feature_length + input_tail_rows,
                )

            target_logprobs_position_start = None
            target_logprobs_position_end = None
            if cpu_target_logprobs is not None:
                target_rows = int(cpu_target_logprobs.size(1))
                target_logprobs_position_start = _batch_item_int(
                    batch.get("target_logprobs_position_start"), i
                )
                target_logprobs_position_end = _batch_item_int(
                    batch.get("target_logprobs_position_end"), i
                )
                if target_logprobs_position_start is None:
                    target_logprobs_position_start = 0
                if target_logprobs_position_end is None:
                    target_logprobs_position_end = (
                        target_logprobs_position_start + target_rows
                    )
                target_logprobs_position_end = min(
                    max(target_logprobs_position_end, target_logprobs_position_start),
                    target_logprobs_position_start + target_rows,
                )

                # For EAGLE3, the loss target for hidden row p is the
                # target row at original position p + 1. A compact tensor may
                # therefore start one row after the hidden window without
                # requiring us to drop the corresponding hidden/input row.
                target_row_offset = (
                    1 if getattr(self.backend, "model_type", None) == "eagle3" else 0
                )
                required_target_start = feature_start + target_row_offset
                if target_logprobs_position_start > required_target_start:
                    hidden_shift = (
                        target_logprobs_position_start - required_target_start
                    )
                    hidden_start += hidden_shift
                    hidden_feature_length -= hidden_shift
                    feature_start += hidden_shift

                if hidden_feature_length <= 0:
                    hidden_feature_length = 0
                    hidden_end = hidden_start
                    feature_end = feature_start + input_tail_rows
                else:
                    hidden_end = hidden_start + hidden_feature_length
                    feature_end = min(
                        input_seq_length,
                        feature_start + hidden_feature_length + input_tail_rows,
                    )

            input_feature_length = feature_end - feature_start
            if input_feature_length <= 0 or hidden_feature_length <= 0:
                continue

            full_loss_mask = torch.zeros(input_seq_length, dtype=torch.float32)
            if cpu_prompts is not None and cpu_responses is not None:
                prompt_len = min(cpu_prompts[i].numel(), input_seq_length)
                response_len = min(
                    cpu_responses[i].numel(), max(0, input_seq_length - prompt_len)
                )
                if response_len > 0:
                    response_mask = (cpu_responses[i, :response_len] != pad_id).float()
                    full_loss_mask[prompt_len : prompt_len + response_len] = (
                        response_mask
                    )
            elif cpu_responses is not None:
                response_len = min(cpu_responses[i].numel(), input_seq_length)
                response_start = input_seq_length - response_len
                full_loss_mask[response_start:] = (
                    cpu_responses[i, :response_len] != pad_id
                ).float()
            else:
                full_loss_mask[:] = 1.0
            if window_loss_mask is not None:
                full_loss_mask.copy_(window_loss_mask[i])

            target_logprobs_item = None
            target_start = None
            target_end = None
            if cpu_target_logprobs is not None:
                # target_logprobs row p stores the next-token target for the
                # original position p. For shifted EAGLE3 training, the first
                # usable target row is feature_start + 1.
                target_base = target_logprobs_position_start or 0
                target_row_offset = (
                    1 if getattr(self.backend, "model_type", None) == "eagle3" else 0
                )
                target_limit = min(
                    cpu_target_logprobs.size(1),
                    max((target_logprobs_position_end or target_base) - target_base, 0),
                )
                target_start = min(
                    max(feature_start + target_row_offset - target_base, 0),
                    target_limit,
                )
                target_end = min(
                    max(feature_end - 1 - target_base, target_start), target_limit
                )
                target_logprobs_item = cpu_target_logprobs[
                    i, target_start:target_end, ...
                ]

            kept_hidden_positions = (
                hidden_positions_item[hidden_start:hidden_end]
                if hidden_positions_item is not None
                else None
            )
            hidden_raw_target_logprobs_item = None
            raw_target_logprobs_positions_item = None
            if cpu_hidden_raw_target_logprobs is not None:
                raw_target_logprobs_item = cpu_hidden_raw_target_logprobs[i]
                if hidden_positions_item is not None:
                    raw_target_logprobs_item = raw_target_logprobs_item[
                        :selected_hidden_row_end
                    ]
                raw_rows = int(raw_target_logprobs_item.size(0))
                if cpu_hidden_raw_target_logprobs_positions is not None:
                    candidate_raw_positions = (
                        cpu_hidden_raw_target_logprobs_positions[i].reshape(-1).long()
                    )
                    if int(candidate_raw_positions.numel()) >= raw_rows:
                        raw_target_logprobs_positions_item = candidate_raw_positions[
                            :raw_rows
                        ]
                raw_position_start = _batch_item_int(
                    batch.get("hidden_raw_target_logprobs_position_start"), i
                )
                raw_position_end = _batch_item_int(
                    batch.get("hidden_raw_target_logprobs_position_end"), i
                )
                if raw_position_start is None:
                    raw_position_start = hidden_position_start
                if raw_position_end is None:
                    raw_position_end = raw_position_start + raw_rows
                raw_position_end = min(
                    max(raw_position_end, raw_position_start),
                    raw_position_start + raw_rows,
                )
                if raw_target_logprobs_item.dim() == 3 and hidden_feature_length > 0:
                    hidden_raw_target_logprobs_item = torch.zeros(
                        hidden_feature_length,
                        raw_target_logprobs_item.size(1),
                        raw_target_logprobs_item.size(2),
                        dtype=raw_target_logprobs_item.dtype,
                    )
                    hidden_raw_target_logprobs_item[..., 0] = float("-inf")
                    if int(hidden_raw_target_logprobs_item.size(-1)) > 1:
                        hidden_raw_target_logprobs_item[..., 1] = -1
                    row_positions = (
                        kept_hidden_positions.long() + 1
                        if kept_hidden_positions is not None
                        else torch.arange(
                            feature_start + 1,
                            feature_start + 1 + hidden_feature_length,
                            dtype=torch.long,
                        )
                    )
                    if raw_target_logprobs_positions_item is not None:
                        raw_index_by_position = {
                            int(position): raw_index
                            for raw_index, position in enumerate(
                                raw_target_logprobs_positions_item.tolist()
                            )
                            if int(position) >= 0
                        }
                        local_rows = []
                        raw_indices = []
                        for local_row, position in enumerate(row_positions.tolist()):
                            raw_index = raw_index_by_position.get(int(position))
                            if raw_index is not None:
                                local_rows.append(local_row)
                                raw_indices.append(raw_index)
                        if local_rows:
                            hidden_raw_target_logprobs_item[
                                torch.tensor(local_rows, dtype=torch.long)
                            ] = raw_target_logprobs_item[
                                torch.tensor(raw_indices, dtype=torch.long)
                            ]
                    else:
                        # Legacy metadata has no explicit positions. Keep the
                        # compact row-order fallback for older rollout samples.
                        raw_slice_start = min(max(int(hidden_start), 0), raw_rows)
                        raw_slice_end = min(
                            max(int(hidden_end), raw_slice_start), raw_rows
                        )
                        copy_rows = min(
                            raw_slice_end - raw_slice_start, hidden_feature_length
                        )
                        if copy_rows > 0:
                            hidden_raw_target_logprobs_item[:copy_rows] = (
                                raw_target_logprobs_item[
                                    raw_slice_start : raw_slice_start + copy_rows
                                ]
                            )
            item_position_ids = (
                kept_hidden_positions + 1
                if kept_hidden_positions is not None
                else torch.arange(
                    feature_start + 1,
                    feature_start + 1 + hidden_feature_length,
                    dtype=torch.long,
                )
            )
            accept_len = _batch_item_float(batch.get("accept_lens"), i)
            if accept_len is None:
                num_correct = _batch_item_float(
                    batch.get("num_correct_drafts_per_req_cpu"), i
                )
                if num_correct is not None:
                    accept_len = max(num_correct + 1.0, 1.0)
            accept_rate = None
            if accept_len is not None:
                verify_tokens = int(
                    self.config.rollout.drafter.rollout.get("spec_verify_tokens", 0)
                    or 0
                )
                if verify_tokens > 0:
                    accept_rate = accept_len / float(verify_tokens)

            data_item = {
                "input_ids": cpu_input_ids[i, feature_start:feature_end],
                "hidden_states": cpu_h_states[i, hidden_start:hidden_end, :],
                "hidden_states_layout": hidden_states_layout,
                "hidden_positions": kept_hidden_positions,
                "loss_mask": full_loss_mask[feature_start:feature_end],
                "position_ids": item_position_ids,
                "target_logprobs": target_logprobs_item,
                "target_logz": (
                    cpu_target_logz[i, hidden_start:hidden_end].reshape(-1)
                    if cpu_target_logz is not None
                    else None
                ),
                "responses": cpu_responses[i] if cpu_responses is not None else None,
                "prompts": cpu_prompts[i] if cpu_prompts is not None else None,
                "_verl_feature_start": feature_start,
                "_verl_feature_end": feature_end,
                "_verl_hidden_start": hidden_start,
                "_verl_hidden_end": hidden_end,
                "_verl_hidden_position_start": hidden_position_start,
                "_verl_uses_hidden_positions": uses_hidden_positions,
                "_verl_hidden_positions": kept_hidden_positions,
                "_verl_target_start": target_start
                if cpu_target_logprobs is not None
                else None,
                "_verl_target_end": target_end
                if cpu_target_logprobs is not None
                else None,
                "_verl_target_position_start": (
                    (target_logprobs_position_start or 0) + target_start
                    if target_start is not None
                    else None
                ),
                "_verl_target_position_end": (
                    (target_logprobs_position_start or 0) + target_end
                    if target_end is not None
                    else None
                ),
                "_verl_target_tensor_position_start": target_logprobs_position_start,
                "_verl_target_tensor_position_end": target_logprobs_position_end,
                "_verl_hidden_raw_target_position_start": (
                    _batch_item_int(
                        batch.get("hidden_raw_target_logprobs_position_start"), i
                    )
                    if cpu_hidden_raw_target_logprobs is not None
                    else None
                ),
                "_verl_hidden_raw_target_position_end": (
                    _batch_item_int(
                        batch.get("hidden_raw_target_logprobs_position_end"), i
                    )
                    if cpu_hidden_raw_target_logprobs is not None
                    else None
                ),
                "_verl_prompt_len": prompt_len if cpu_prompts is not None else None,
                "_verl_response_len": response_len
                if cpu_responses is not None
                else None,
                "_verl_accept_len": accept_len,
                "_verl_accept_rate": accept_rate,
                "_verl_request_mean_accept_len": _batch_item_float(
                    batch.get("_verl_request_mean_accept_len"),
                    i,
                ),
                TRACE_KEY: _batch_item_value(batch.get(TRACE_KEY), i),
                "_speco_vllm_request_id": _batch_item_value(
                    batch.get("_speco_vllm_request_id"), i
                ),
                "_speco_vllm_request_elapsed_sec": _batch_item_float(
                    batch.get("_speco_vllm_request_elapsed_sec"),
                    i,
                ),
                "_verl_is_hard": bool(
                    _batch_item_int(batch.get("_verl_is_hard"), i) or 0
                ),
                "_verl_hard_score": _batch_item_float(batch.get("_verl_hard_score"), i),
                "_speco_vllm_request_completion_index": _batch_item_int(
                    batch.get("_speco_vllm_request_completion_index"),
                    i,
                ),
                "_verl_input_seq_length": input_seq_length,
                "hidden_lm_head_fingerprint": batch.get("hidden_lm_head_fingerprint"),
                "hidden_last_hidden_logprob_check": batch.get(
                    "hidden_last_hidden_logprob_check"
                ),
                "hidden_target_logprobs_source": batch.get(
                    "hidden_target_logprobs_source"
                ),
                "hidden_raw_topk_logprob_check": batch.get(
                    "hidden_raw_topk_logprob_check"
                ),
                "hidden_raw_target_logprobs": hidden_raw_target_logprobs_item,
                "hidden_raw_target_logprobs_positions": raw_target_logprobs_positions_item,
                "hidden_last_hidden_filter": batch.get("hidden_last_hidden_filter"),
                "hidden_last_hidden_select": batch.get("hidden_last_hidden_select"),
                "global_step": _batch_item_int(batch.get("global_step"), i),
                "target_logz_temperature": (
                    float(
                        self.config.rollout.drafter.training.get("lk_temperature", 1.0)
                    )
                    if cpu_target_logz is not None
                    else None
                ),
                "source_replica_rank": _batch_item_int(
                    batch.get("source_replica_rank"), i
                ),
                "_speco_global_sample_id": (
                    _batch_item_value(batch.get("_speco_global_sample_id"), i)
                    if batch.get("_speco_global_sample_id") is not None
                    else None
                ),
            }
            if data_item[TRACE_KEY] is not None:
                from verl_speco.integration.verify_trace import align_trace_to_prompt

                if cpu_prompts is None:
                    raise ValueError(
                        "Draft-OPD collection requires prompt token coordinates"
                    )
                data_item[TRACE_KEY] = align_trace_to_prompt(
                    data_item[TRACE_KEY], cpu_prompts[i].numel()
                )
                if batch.get("response_mask") is None:
                    raise ValueError(
                        "Draft-OPD collection requires the agent response_mask"
                    )
                response_mask = (
                    batch["response_mask"][i].detach().cpu().float()[:response_len]
                )
                full_loss_mask[prompt_len : prompt_len + response_len] = response_mask
                data_item["loss_mask"] = full_loss_mask[feature_start:feature_end]
            if shifted_block_labels:
                if not 0 <= feature_start < feature_end < input_seq_length:
                    raise ValueError(
                        "DSpark next-token labels require a trailing input row: "
                        f"feature_start={feature_start}, feature_end={feature_end}, "
                        f"input_seq_length={input_seq_length}"
                    )
                data_item["next_token_ids"] = cpu_input_ids[
                    i, feature_start + 1 : feature_end + 1
                ]
                data_item["next_token_loss_mask"] = full_loss_mask[
                    feature_start + 1 : feature_end + 1
                ]

            if alignment_debug_enabled():
                sample_index = self._alignment_debug_sample_index(
                    self.current_rl_step, "collect"
                )
                row_valid_count = None
                active_rows = None
                active_valid = None
                if target_logprobs_item is not None:
                    row_valid = _target_row_valid_mask(target_logprobs_item)
                    if row_valid is not None and row_valid.numel() > 0:
                        target_debug_offset = (
                            2
                            if getattr(self.backend, "model_type", None) == "eagle3"
                            else 1
                        )
                        active_mask = data_item["loss_mask"][
                            target_debug_offset : target_debug_offset
                            + row_valid.size(0)
                        ].bool()
                        row_valid_count = int(row_valid.detach().sum().cpu().item())
                        active_rows = int(active_mask.detach().sum().cpu().item())
                        active_valid = int(
                            (row_valid & active_mask).detach().sum().cpu().item()
                        )
                force_alignment_log = (
                    target_logprobs_item is not None
                    and active_valid is not None
                    and active_valid <= 0
                )
                if should_log_alignment(
                    self.current_rl_step,
                    self.rank,
                    sample_index,
                    force=force_alignment_log,
                ):
                    log_alignment_event(
                        logger,
                        {
                            "event": "drafter_align_collect",
                            "step": self.current_rl_step,
                            "rank": self.rank,
                            "sample": sample_index,
                            "input_len": input_seq_length,
                            "hidden_len": hidden_seq_length,
                            "hidden_raw_len": hidden_seq_length,
                            "hidden_kept_len": hidden_feature_length,
                            "feature_start": feature_start,
                            "feature_end": feature_end,
                            "hidden_start": hidden_start,
                            "hidden_end": hidden_end,
                            "hidden_position_start": hidden_position_start,
                            "target_start": target_start
                            if cpu_target_logprobs is not None
                            else None,
                            "target_end": target_end
                            if cpu_target_logprobs is not None
                            else None,
                            "target_position_start": data_item.get(
                                "_verl_target_position_start"
                            ),
                            "target_position_end": data_item.get(
                                "_verl_target_position_end"
                            ),
                            "target_tensor_position_start": target_logprobs_position_start,
                            "target_tensor_position_end": target_logprobs_position_end,
                            "hidden_lm_head_fingerprint": data_item.get(
                                "hidden_lm_head_fingerprint"
                            ),
                            "hidden_last_hidden_logprob_check": data_item.get(
                                "hidden_last_hidden_logprob_check"
                            ),
                            "hidden_target_logprobs_source": data_item.get(
                                "hidden_target_logprobs_source"
                            ),
                            "hidden_raw_topk_logprob_check": data_item.get(
                                "hidden_raw_topk_logprob_check"
                            ),
                            "hidden_raw_target_shape": _tensor_shape(
                                data_item.get("hidden_raw_target_logprobs")
                            ),
                            "hidden_raw_target_positions_shape": _tensor_shape(
                                data_item.get("hidden_raw_target_logprobs_positions")
                            ),
                            "hidden_raw_target_position_start": data_item.get(
                                "_verl_hidden_raw_target_position_start"
                            ),
                            "hidden_raw_target_position_end": data_item.get(
                                "_verl_hidden_raw_target_position_end"
                            ),
                            "hidden_last_hidden_filter": data_item.get(
                                "hidden_last_hidden_filter"
                            ),
                            "hidden_last_hidden_select": data_item.get(
                                "hidden_last_hidden_select"
                            ),
                            "item_global_step": data_item.get("global_step"),
                            "prompt_len": prompt_len
                            if cpu_prompts is not None
                            else None,
                            "response_len": response_len
                            if cpu_responses is not None
                            else None,
                            "loss_before": int(full_loss_mask.sum().item()),
                            "loss_after_slice": int(
                                data_item["loss_mask"].sum().item()
                            ),
                            "target_rows": int(target_logprobs_item.size(0))
                            if target_logprobs_item is not None
                            else None,
                            "row_valid": row_valid_count,
                            "active_rows": active_rows,
                            "active_valid": active_valid,
                            "target_shape": _tensor_shape(target_logprobs_item),
                        },
                    )
                    window_input_ids = data_item["input_ids"]
                    window_loss_mask = data_item["loss_mask"]
                    window_feature_start = feature_start
                    if getattr(self.backend, "model_type", None) == "eagle3":
                        window_input_ids = data_item["input_ids"][1:]
                        window_loss_mask = data_item["loss_mask"][1:]
                        window_feature_start = feature_start + 1
                    window_rows = _alignment_window_rows(
                        window_input_ids,
                        window_loss_mask,
                        target_logprobs_item,
                        feature_start=window_feature_start,
                        prompt_len=prompt_len if cpu_prompts is not None else None,
                        response_len=response_len
                        if cpu_responses is not None
                        else None,
                    )
                    if window_rows:
                        log_alignment_event(
                            logger,
                            {
                                "event": "drafter_align_window",
                                "stage": "collect",
                                "step": self.current_rl_step,
                                "rank": self.rank,
                                "sample": sample_index,
                                "rows": window_rows,
                            },
                        )

            # 同步 DataBuffer
            source_step = None
            if getattr(self, "_ascend_rollout_windows", False):
                source_step = _batch_item_int(batch.get("target_version"), i)
                oldest = max(1, self.current_rl_step - self.dspark_history_window)
                if (
                    source_step is None
                    or not oldest <= source_step <= self.current_rl_step
                ):
                    continue
            target_step = (
                int(self.current_rl_step) if source_step is None else source_step
            )
            data_item["step"] = target_step
            data_item["target_version"] = target_step
            if batch.get("hidden_source") == "vllm_rollout":
                # Keep source provenance distinct from the existing scheduler
                # target-head key. Never infer one version from the other.
                data_item["hidden_source"] = "vllm_rollout"
                data_item["source_target_version"] = _batch_item_int(
                    batch.get("target_version"), i
                )
                data_item["source_global_step"] = _batch_item_int(
                    batch.get("global_step"), i
                )
                data_item["_speco_sample_id"] = _batch_item_value(
                    batch.get("_speco_sample_id"), i
                )
                data_item["source_drafter_revision_min"] = _batch_item_int(
                    batch.get("_speco_drafter_revision_min"), i
                )
                data_item["source_drafter_revision_max"] = _batch_item_int(
                    batch.get("_speco_drafter_revision_max"), i
                )
            if self.use_data_buffer:
                added = self.data_buffer.add_batch(data_item, source_step=source_step)

            # 同步 collect_data (当前步训练直接使用)
            else:
                data_item["step"] = self.current_rl_step
                self.collected_data.append(data_item)
                added = True
            accepted_any = True
            if added:
                self._mark_buffer_changed()
        return accepted_any

    def _get_hidden_state_clip_value(self) -> Optional[float]:
        clip_value = self.config.rollout.drafter.training.get(
            "hidden_state_clip_value", 1.0e4
        )
        if clip_value is None:
            return None
        clip_value = float(clip_value)
        return clip_value if clip_value > 0 else None

    def _sanitize_sequence_tensor(
        self,
        tensor: torch.Tensor,
        name: str,
        clip_value: Optional[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tensor.dim() < 3:
            raise ValueError(
                f"{name} must have shape [batch, seq, ...], got {tuple(tensor.shape)}"
            )

        bad_rows = ~torch.isfinite(tensor).flatten(start_dim=2).all(dim=-1)
        safe_tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)

        if clip_value is not None:
            small_tensor_limit = 8 * 1024 * 1024
            small_feature_width_limit = 4096
            feature_width = 1
            for dimension in safe_tensor.shape[2:]:
                feature_width *= dimension
            if (
                safe_tensor.dtype not in (torch.bfloat16, torch.float16)
                or safe_tensor.numel() <= small_tensor_limit
                or feature_width < small_feature_width_limit
            ):
                # Retain the original implementation for all other dtypes, for
                # small tensors, and for long rows whose feature width is below
                # the measured gain region.
                row_abs_max = (
                    safe_tensor.detach().float().abs().flatten(start_dim=2).amax(dim=-1)
                )
                bad_rows = bad_rows | (row_abs_max > clip_value)
                safe_tensor = safe_tensor.clamp(min=-clip_value, max=clip_value)
            else:
                # Reduce in the input dtype so only per-row extrema are cast
                # to FP32. BF16/FP16 values are exactly representable in FP32,
                # so comparing the row extrema is equivalent to the legacy
                # full-sized FP32 absolute-max scan after invalid values are
                # replaced by nan_to_num.
                detached = safe_tensor.detach()
                reduce_dims = tuple(range(2, detached.dim()))
                if len(reduce_dims) == 1 or detached.is_contiguous():
                    row_min, row_max = torch.aminmax(
                        detached.flatten(start_dim=2), dim=-1
                    )
                else:
                    # Flattening can allocate a full-sized copy when the trailing
                    # dimensions cannot be represented as a single strided dimension.
                    row_min = torch.amin(detached, dim=reduce_dims)
                    row_max = torch.amax(detached, dim=reduce_dims)
                bad_rows |= (row_min.float() < -clip_value) | (
                    row_max.float() > clip_value
                )
                # nan_to_num allocated this buffer, so clipping cannot modify
                # the caller's data or an aliased reference payload.
                safe_tensor.clamp_(min=-clip_value, max=clip_value)

        if logger.isEnabledFor(logging.DEBUG):
            dropped_rows = int(bad_rows.detach().sum().cpu().item())
            if dropped_rows > 0:
                logger.debug(
                    f"[Rank {self.rank}] Sanitized {dropped_rows} drafter {name} rows with non-finite or clipped values"
                )

        return safe_tensor, bad_rows

    def _mask_loss_for_bad_inputs(
        self,
        loss_mask: torch.Tensor,
        bad_input_rows: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ttt_length = 1
        if getattr(self.backend, "model_type", None) == "eagle3":
            ttt_length = int(self.config.rollout.drafter.training.get("ttt_length", 1))
        ttt_length = max(1, ttt_length)

        bad_target_rows = torch.zeros_like(bad_input_rows, dtype=torch.bool)
        seq_len = bad_input_rows.size(1)
        for offset in range(min(ttt_length, seq_len)):
            if offset == 0:
                bad_target_rows |= bad_input_rows
            else:
                bad_target_rows[:, offset:] |= bad_input_rows[:, : seq_len - offset]

        if logger.isEnabledFor(logging.DEBUG):
            masked_tokens = int(
                ((loss_mask > 0) & bad_target_rows).detach().sum().cpu().item()
            )
            if masked_tokens > 0:
                logger.debug(
                    f"[Rank {self.rank}] Masked {masked_tokens} drafter targets due to bad input hidden rows"
                )

        loss_mask = loss_mask.masked_fill(bad_target_rows, 0.0)
        attention_mask = attention_mask.masked_fill(bad_input_rows, 0)
        return loss_mask, attention_mask

    def _sanitize_training_batch(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        clip_value = self._get_hidden_state_clip_value()

        # Capture per-sample context lengths before bad-input masking zeroes
        # rows in ``attention_mask``; label sequences may add one trailing row.
        label_context_lengths = (
            batch["attention_mask"].sum(dim=1).to(dtype=torch.long)
            if "label_mask" in batch
            else None
        )

        loss_mask = torch.nan_to_num(
            batch["loss_mask"].float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        batch["loss_mask"] = torch.where(
            loss_mask > 0, torch.ones_like(loss_mask), torch.zeros_like(loss_mask)
        )

        hidden_states, bad_input_rows = self._sanitize_sequence_tensor(
            batch["hidden_states"], "hidden_states", clip_value
        )
        batch["hidden_states"] = hidden_states
        batch["loss_mask"], batch["attention_mask"] = self._mask_loss_for_bad_inputs(
            batch["loss_mask"], bad_input_rows, batch["attention_mask"]
        )

        for target_key in ("target", "last_hidden_states", "target_last_hidden_states"):
            if target_key not in batch:
                continue
            target_tensor, bad_target_rows = self._sanitize_sequence_tensor(
                batch[target_key], target_key, clip_value
            )
            batch[target_key] = target_tensor
            if logger.isEnabledFor(logging.DEBUG):
                masked_tokens = int(
                    ((batch["loss_mask"] > 0) & bad_target_rows)
                    .detach()
                    .sum()
                    .cpu()
                    .item()
                )
                if masked_tokens > 0:
                    logger.debug(
                        f"[Rank {self.rank}] Masked {masked_tokens} drafter targets due to bad {target_key} rows"
                    )
            batch["loss_mask"] = batch["loss_mask"].masked_fill(bad_target_rows, 0.0)

        if "next_token_loss_mask" in batch:
            next_mask = torch.nan_to_num(
                batch["next_token_loss_mask"].float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            next_mask = torch.where(
                next_mask > 0, torch.ones_like(next_mask), torch.zeros_like(next_mask)
            )
            batch["next_token_loss_mask"] = next_mask * batch["loss_mask"]

        if "label_mask" in batch:
            # ``label_mask`` weights the drafter loss: gate context labels by
            # their own column and tail labels by the last context row.
            label_mask = torch.nan_to_num(
                batch["label_mask"].float(), nan=0.0, posinf=0.0, neginf=0.0
            )
            label_mask = torch.where(
                label_mask > 0,
                torch.ones_like(label_mask),
                torch.zeros_like(label_mask),
            )
            context_loss_mask = batch["loss_mask"]
            num_context_cols = int(context_loss_mask.size(1))
            label_len = int(label_mask.size(1))
            context_lengths = cast(torch.Tensor, label_context_lengths)
            for row in range(label_mask.size(0)):
                ctx_len = min(
                    int(context_lengths[row].item()), num_context_cols, label_len
                )
                label_mask[row, :ctx_len] = (
                    label_mask[row, :ctx_len] * context_loss_mask[row, :ctx_len]
                )
                if label_len > ctx_len:
                    label_mask[row, ctx_len:] = (
                        label_mask[row, ctx_len:] * context_loss_mask[row, ctx_len - 1]
                    )
            batch["label_mask"] = label_mask

        return batch

    def _alignment_debug_sample_index(self, step: int | None, stage: str) -> int:
        if self._alignment_debug_step != step:
            self._alignment_debug_step = step
            self._alignment_debug_counts = {}
        sample_index = int(self._alignment_debug_counts.get(stage, 0))
        self._alignment_debug_counts[stage] = sample_index + 1
        return sample_index

    @staticmethod
    def _item_float(item: dict[str, Any], keys: tuple[str, ...]) -> Optional[float]:
        for key in keys:
            value = item.get(key)
            if torch.is_tensor(value):
                value = cast(torch.Tensor, value)
                if value.numel() != 1:
                    continue
                value = value.detach().float().cpu().item()
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    def _dflash_hard_sample_score(self, item: dict[str, Any]) -> Optional[float]:
        """Return a larger-is-harder score for block-drafter sample selection."""
        explicit_score = self._item_float(
            item,
            (
                "_verl_hard_score",
                "_verl_dflash_hard_score",
                "dflash_hard_score",
                "_verl_sample_loss",
                "sample_loss",
            ),
        )
        if explicit_score is not None:
            return explicit_score

        accept_len = self._item_float(
            item,
            (
                "_verl_accept_len",
                "accept_len",
                "accepted_len",
                "num_correct_drafts",
                "num_correct_drafts_per_req",
            ),
        )
        if accept_len is not None:
            return -accept_len

        accept_rate = self._item_float(item, ("_verl_accept_rate", "accept_rate"))
        if accept_rate is not None:
            return -accept_rate

        return None

    def _sample_training_items(
        self,
        available_data: list[dict[str, Any]],
        batch_size: int,
        rng: random.Random,
        *,
        sample_index: int | None = None,
    ) -> list[dict[str, Any]]:
        if getattr(self, "_rollout_versioned_heads", False):
            head = (
                self._target_lm_head_snapshots.get(self._target_lm_head_weight_step, {})
                if self._target_lm_head_weight_step is not None
                else {}
            )
            source = head.get("source_target_version")
            if available_data and source is None:
                raise RuntimeError(
                    "Rollout training requires a cached LM head with an explicit source target version; "
                    "refusing to substitute the current head"
                )
            if source is not None:
                available_data = [
                    item
                    for item in available_data
                    if item.get("hidden_source") == "vllm_rollout"
                    and item.get("source_target_version") == source
                ]
        if len(available_data) <= batch_size:
            return list(available_data)

        hard_ratio = float(
            self._block_drafter_config_value("hard_sample_ratio", 0.0) or 0.0
        )
        if not self._is_block_drafter_backend() or hard_ratio <= 0:
            return rng.sample(available_data, batch_size)

        if self._block_drafter_metric_prefix() == "dspark":
            # Collection controls which requests reach each worker. Enforce the
            # same ratio again when building optimizer micro-batches so a small
            # buffer (10 items here) does not turn the configured ratio into a
            # noisy binomial draw. Fractional quotas are accumulated across
            # optimizer steps; e.g. ratio=.1 and batch=4 produces exactly eight
            # hard draws over twenty updates instead of rounding every batch to
            # zero. Either ratio being zero takes the baseline path above.
            optimizer_step = max(
                int(
                    getattr(self, "optimizer_steps_total", 0)
                    if sample_index is None
                    else sample_index
                ),
                0,
            )
            previous_target = int(optimizer_step * batch_size * hard_ratio + 0.5)
            next_target = int((optimizer_step + 1) * batch_size * hard_ratio + 0.5)
            hard_count = min(batch_size, max(0, next_target - previous_target))

            hard_pool = [
                item for item in available_data if item.get("_verl_is_hard") is True
            ]
            normal_pool = [
                item for item in available_data if item.get("_verl_is_hard") is not True
            ]
            if not hard_pool or not normal_pool:
                return rng.sample(available_data, batch_size)

            actual_hard = min(hard_count, len(hard_pool))
            actual_normal = min(batch_size - actual_hard, len(normal_pool))
            selected: list[dict[str, Any]] = rng.sample(hard_pool, actual_hard)
            selected.extend(rng.sample(normal_pool, actual_normal))
            if len(selected) < batch_size:
                selected_ids = {id(item) for item in selected}
                remainder = [
                    item for item in available_data if id(item) not in selected_ids
                ]
                selected.extend(rng.sample(remainder, batch_size - len(selected)))
            rng.shuffle(selected)
            return selected

        hard_count = min(batch_size, max(0, round(batch_size * hard_ratio)))
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for item in available_data:
            score = self._dflash_hard_sample_score(item)
            if score is not None:
                scored.append((score, rng.random(), item))

        selected = []
        if hard_count > 0 and scored:
            scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
            hard_pool_size = min(len(scored), max(hard_count, hard_count * 4))
            hard_pool = [entry[2] for entry in scored[:hard_pool_size]]
            selected.extend(rng.sample(hard_pool, min(hard_count, len(hard_pool))))

        selected_ids = {id(item) for item in selected}
        remaining = [item for item in available_data if id(item) not in selected_ids]
        random_count = batch_size - len(selected)
        if random_count > 0:
            selected.extend(rng.sample(remaining, min(random_count, len(remaining))))

        return selected

    def _sample_replay_items(self, available_data, batch_size):
        """Use the normal objective's sampler on the immutable quota snapshot."""
        cursor = int(getattr(self, "_active_training_replay_cursor", 0))
        version = int(self._active_training_target_version)
        rng = random.Random((version << 16) + cursor)
        items = self._sample_training_items(
            available_data,
            batch_size,
            rng,
            sample_index=(
                int(self.optimizer_steps_total)
                * int(getattr(self, "_sampling_accumulation_steps", 1))
                + int(getattr(self, "_sampling_micro_index", 0))
            ),
        )
        self._active_training_replay_cursor = cursor + len(items)
        return items

    def _pack_block_drafter_chunks(
        self,
        input_id_chunks: list[torch.Tensor],
        loss_mask_chunks: list[torch.Tensor],
        hidden_state_chunks: list[torch.Tensor],
        position_id_chunks: list[torch.Tensor],
        target_last_hidden_state_chunks: list[torch.Tensor],
        next_token_id_chunks: list[torch.Tensor] | None = None,
        next_token_loss_mask_chunks: list[torch.Tensor] | None = None,
        kept_indices: list[int] | None = None,
    ) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            int,
        ]
        | None
    ):
        """Concatenate per-sample chunks into one document-aware packed row.

        Each document is padded up to a ``block_size`` multiple so an anchor
        window never spans a document boundary. ``document_ids`` records the
        originating document; padded positions get ``-1`` (the P-EAGLE padding
        sentinel) so the attention mask excludes them.
        """
        packing_cfg = self.config.rollout.drafter.training.get("packing", {})
        block_size = int(self._block_drafter_config_value("block_size", 16))
        max_packed_len = int(packing_cfg.get("max_packed_len", 0) or 0)
        dev = hidden_state_chunks[0].device

        if target_last_hidden_state_chunks and len(
            target_last_hidden_state_chunks
        ) != len(input_id_chunks):
            logger.warning(
                "[dspark-trainer] dropping packed batch with partial "
                "target_last_hidden_states: target_rows=%s batch_rows=%s",
                len(target_last_hidden_state_chunks),
                len(input_id_chunks),
            )
            return None
        has_next_token_labels = bool(next_token_id_chunks)
        if has_next_token_labels and (
            next_token_loss_mask_chunks is None
            or len(next_token_id_chunks or []) != len(input_id_chunks)
            or len(next_token_loss_mask_chunks) != len(input_id_chunks)
        ):
            logger.warning(
                "[%s] dropping packed batch with partial next-token labels",
                self._block_drafter_metric_prefix(),
            )
            return None

        if getattr(self, "_standalone_preserve_packed_samples", False):
            from verl_speco.trainer.standalone_batch_prepare import _pack

            if not (
                len(input_id_chunks)
                == len(loss_mask_chunks)
                == len(hidden_state_chunks)
                == len(position_id_chunks)
            ):
                raise ValueError(
                    "Standalone packing requires aligned per-sample fields"
                )
            chunks = []
            for index, (ids, mask, hidden, position) in enumerate(
                zip(
                    input_id_chunks,
                    loss_mask_chunks,
                    hidden_state_chunks,
                    position_id_chunks,
                    strict=True,
                )
            ):
                chunk = {
                    "input_ids": ids,
                    "loss_mask": mask,
                    "hidden_states": hidden,
                    "position_ids": position,
                }
                if target_last_hidden_state_chunks:
                    chunk["target_last_hidden_states"] = (
                        target_last_hidden_state_chunks[index]
                    )
                if has_next_token_labels:
                    chunk["next_token_ids"] = cast(
                        list[torch.Tensor], next_token_id_chunks
                    )[index]
                    chunk["next_token_loss_mask"] = cast(
                        list[torch.Tensor], next_token_loss_mask_chunks
                    )[index]
                chunks.append(chunk)
            batch = _pack(
                chunks,
                block_size,
                max_packed_len,
                cast_hidden_bfloat=False,
                flatten_hidden=False,
            )
            if kept_indices is not None:
                kept_indices.extend(range(len(chunks)))
            return (
                batch["input_ids"],
                batch["loss_mask"],
                batch["hidden_states"],
                batch["position_ids"],
                batch["attention_mask"],
                batch["document_ids"],
                batch.get("target_last_hidden_states"),
                batch.get("next_token_ids"),
                batch.get("next_token_loss_mask"),
                len(chunks),
            )

        ids_out: list[torch.Tensor] = []
        mask_out: list[torch.Tensor] = []
        hidden_out: list[torch.Tensor] = []
        position_out: list[torch.Tensor] = []
        doc_out: list[torch.Tensor] = []
        target_hidden_out: list[torch.Tensor] = []
        next_ids_out: list[torch.Tensor] = []
        next_mask_out: list[torch.Tensor] = []
        total = 0
        skipped = 0
        for idx, (ids, mask, hidden, position) in enumerate(
            zip(
                input_id_chunks,
                loss_mask_chunks,
                hidden_state_chunks,
                position_id_chunks,
            )
        ):
            real_len = int(ids.size(0))
            pad = (-real_len) % block_size
            if max_packed_len and total + real_len + pad > max_packed_len:
                skipped += 1
                continue
            if kept_indices is not None:
                kept_indices.append(idx)
            if pad:
                ids = torch.cat([ids, torch.zeros(pad, dtype=ids.dtype, device=dev)])
                mask = torch.cat([mask, torch.zeros(pad, dtype=mask.dtype, device=dev)])
                position = torch.cat(
                    [position, torch.zeros(pad, dtype=position.dtype, device=dev)]
                )
                hidden = torch.cat(
                    [
                        hidden,
                        torch.zeros(
                            pad, hidden.size(-1), dtype=hidden.dtype, device=dev
                        ),
                    ]
                )
            if has_next_token_labels:
                next_ids = cast(list[torch.Tensor], next_token_id_chunks)[idx]
                next_mask = cast(list[torch.Tensor], next_token_loss_mask_chunks)[idx]
                if pad:
                    next_ids = torch.cat(
                        [next_ids, torch.zeros(pad, dtype=next_ids.dtype, device=dev)]
                    )
                    next_mask = torch.cat(
                        [next_mask, torch.zeros(pad, dtype=next_mask.dtype, device=dev)]
                    )
                next_ids_out.append(next_ids)
                next_mask_out.append(next_mask)
            ids_out.append(ids)
            mask_out.append(mask)
            hidden_out.append(hidden)
            position_out.append(position)
            doc_ids = torch.full(
                (ids.size(0),), len(doc_out), dtype=torch.long, device=dev
            )
            if pad:
                doc_ids[real_len:] = -1
            doc_out.append(doc_ids)
            if target_last_hidden_state_chunks:
                target_hidden = target_last_hidden_state_chunks[idx]
                if pad:
                    target_hidden = torch.cat(
                        [
                            target_hidden,
                            torch.zeros(
                                pad,
                                target_hidden.size(-1),
                                dtype=target_hidden.dtype,
                                device=dev,
                            ),
                        ]
                    )
                target_hidden_out.append(target_hidden)
            total += int(ids.size(0))
        if not ids_out:
            return None
        if skipped:
            logger.warning(
                "[%s] max_packed_len=%s skipped %s/%s packed samples",
                self._block_drafter_metric_prefix(),
                max_packed_len,
                skipped,
                len(input_id_chunks),
            )

        input_ids = torch.cat(ids_out).unsqueeze(0).contiguous()
        return (
            input_ids,
            torch.cat(mask_out).unsqueeze(0).contiguous(),
            torch.cat(hidden_out).unsqueeze(0).contiguous(),
            torch.cat(position_out).unsqueeze(0).contiguous(),
            torch.ones_like(input_ids, dtype=torch.long, device=dev),
            torch.cat(doc_out).unsqueeze(0).contiguous(),
            (
                torch.cat(target_hidden_out).unsqueeze(0).contiguous()
                if target_hidden_out
                else None
            ),
            (
                torch.cat(next_ids_out).unsqueeze(0).contiguous()
                if next_ids_out
                else None
            ),
            (
                torch.cat(next_mask_out).unsqueeze(0).contiguous()
                if next_mask_out
                else None
            ),
            len(ids_out),
        )

    @staticmethod
    def _extend_chunks_with_trailing_labels(
        input_id_chunks: list[torch.Tensor],
        loss_mask_chunks: list[torch.Tensor],
        hidden_state_chunks: list[torch.Tensor],
        position_id_chunks: list[torch.Tensor],
        target_last_hidden_state_chunks: list[torch.Tensor],
        label_id_chunks: list[torch.Tensor],
        label_mask_chunks: list[torch.Tensor],
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        """Append each sample's trailing label rows to its context chunks."""

        def zeros_like_rows(chunk: torch.Tensor, n: int) -> torch.Tensor:
            return torch.zeros(
                (n, *chunk.shape[1:]), dtype=chunk.dtype, device=chunk.device
            )

        ids_out, mask_out, hidden_out, pos_out, target_out = [], [], [], [], []
        for idx, ids in enumerate(input_id_chunks):
            ext = max(int(label_id_chunks[idx].size(0)) - int(ids.size(0)), 0)
            if ext == 0:
                ids_out.append(ids)
                mask_out.append(loss_mask_chunks[idx])
                hidden_out.append(hidden_state_chunks[idx])
                pos_out.append(position_id_chunks[idx])
                if target_last_hidden_state_chunks:
                    target_out.append(target_last_hidden_state_chunks[idx])
                continue
            real = int(ids.size(0))
            ids_out.append(torch.cat([ids, label_id_chunks[idx][real : real + ext]]))
            mask_out.append(
                torch.cat(
                    [loss_mask_chunks[idx], label_mask_chunks[idx][real : real + ext]]
                )
            )
            hidden = hidden_state_chunks[idx]
            hidden_out.append(torch.cat([hidden, zeros_like_rows(hidden, ext)]))
            pos = position_id_chunks[idx]
            pos_out.append(torch.cat([pos, zeros_like_rows(pos, ext)]))
            if target_last_hidden_state_chunks:
                target = target_last_hidden_state_chunks[idx]
                target_out.append(torch.cat([target, zeros_like_rows(target, ext)]))
        return ids_out, mask_out, hidden_out, pos_out, target_out

    def _pack_block_drafter_batch(
        self,
        input_id_chunks: list[torch.Tensor],
        loss_mask_chunks: list[torch.Tensor],
        hidden_state_chunks: list[torch.Tensor],
        position_id_chunks: list[torch.Tensor],
        target_last_hidden_state_chunks: list[torch.Tensor],
        next_token_id_chunks: list[torch.Tensor] | None = None,
        next_token_loss_mask_chunks: list[torch.Tensor] | None = None,
        kept_indices: list[int] | None = None,
    ) -> tuple[dict[str, torch.Tensor], int] | None:
        """Packing glue: pack the per-sample chunks into the training batch fields.

        Returns ``(fields, num_packed)`` or ``None`` when the batch cannot be
        packed. ``num_packed`` is the number of samples that survived the
        ``max_packed_len`` budget. Only called when :meth:`_packing_enabled` is
        true.
        """

        packed = self._pack_block_drafter_chunks(
            input_id_chunks,
            loss_mask_chunks,
            hidden_state_chunks,
            position_id_chunks,
            target_last_hidden_state_chunks,
            next_token_id_chunks,
            next_token_loss_mask_chunks,
            kept_indices=kept_indices,
        )
        if packed is None:
            return None
        (
            input_ids,
            loss_mask,
            base_h,
            position_ids,
            attn_mask,
            document_ids,
            target_last_hidden_states,
            next_token_ids,
            next_token_loss_mask,
            num_packed,
        ) = packed
        fields: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "hidden_states": base_h,
            "position_ids": position_ids,
            "attention_mask": attn_mask,
            "document_ids": document_ids,
        }
        if target_last_hidden_states is not None:
            fields["target_last_hidden_states"] = target_last_hidden_states
        if next_token_ids is not None:
            fields["next_token_ids"] = next_token_ids
            fields["next_token_loss_mask"] = cast(torch.Tensor, next_token_loss_mask)
        return fields, num_packed

    def _dspark_requires_target_head_revision(self) -> bool:
        if self.backend.model_type != "dspark":
            return False
        training = self.config.rollout.drafter.training
        if (
            training.get("mode", "online") == "offline"
            or bool(training.get("use_logits", False))
            or not (
                training.get("collect_hidden_states_from_old_logprob", False)
                or training.get("collect_hidden_states_from_sgl", False)
            )
        ):
            return False
        return (
            float(
                training.get(
                    "dspark_l1_loss_alpha",
                    getattr(self.model_config, "l1_loss_alpha", 0.9),
                )
                or 0.0
            )
            > 0
            or float(training.get("dspark_lk_loss_alpha", 0.0) or 0.0) > 0
            or float(training.get("dspark_confidence_loss_alpha", 0.0) or 0.0) > 0
            or str(training.get("ce_target_source", "labels") or "labels").lower()
            == "target_argmax"
        )

    def _sync_sgl_uses_single_head(self) -> bool:
        training = self.config.rollout.drafter.training
        return (
            self.use_data_buffer
            and not getattr(self, "_bubble_time_enabled", False)
            and not getattr(self, "dspark_history_window", 0)
            and bool(training.get("collect_hidden_states_from_sgl", False))
            and not training.get("collect_hidden_states_from_old_logprob", False)
            and self._dspark_requires_target_head_revision()
        )

    @staticmethod
    def _filter_samples_for_head(items, version):
        if version is None:
            return []
        return [
            item
            for item in items
            if item.get("target_version") is not None
            and int(item["target_version"]) == int(version)
        ]

    def _validate_dspark_target_head_revision(self, items) -> None:
        """Reject online teacher features that do not match the applied head."""
        if not self._dspark_requires_target_head_revision():
            return
        applied_version = getattr(self, "_applied_target_lm_head_weight_step", None)
        queued_version = getattr(self, "_target_lm_head_weight_step", None)
        if applied_version is None:
            raise RuntimeError(
                "DSpark teacher distribution requires an applied target LM-head revision; "
                f"applied=None queued={queued_version}. Queuing a head is not applying it."
            )
        for index, item in enumerate(items):
            item_version = item.get("target_version")
            if item_version is None or int(item_version) != int(applied_version):
                raise RuntimeError(
                    "DSpark teacher hidden/head revision mismatch: "
                    f"item_index={index} target_version={item_version} "
                    f"applied_head_version={applied_version} queued_head_version={queued_version}. "
                    "Refusing to reconstruct teacher logits with a different head revision."
                )

    def _prepare_training_batch(
        self,
        buffer_steps: int = 2,
        *,
        min_sample_step: Optional[int] = None,
        max_sample_step: Optional[int] = None,
        selected_items: list[dict[str, Any]] | None = None,
    ) -> Optional[dict[str, torch.Tensor]]:
        """Prepare a batch for training using Ulysses SP to remove padding.

        Args:
            buffer_steps: Number of recent RL steps to include data from (only used if use_buffer_data=True)

        Returns:
            Dictionary containing batch tensors for training
        """
        effective_batch_size = self.batch_size

        current_step = int(self.current_rl_step)
        sample_seed_step = int(self.training_steps)

        min_items_for_batch = 1

        use_logits = bool(self.config.rollout.drafter.training.get("use_logits", False))
        allow_cross_step_hidden = bool(
            self.config.rollout.drafter.training.get("allow_cross_step_hidden", False)
        )
        # eagle3 的 target_logprobs 在 rollout 时预计算，依赖当时的 actor 权重，
        # 需要同 step 限制（allow_cross_step_hidden=true 时显式放宽）。
        # DSpark 的版本一致限制仅在 SFT 路径显式传入样本范围，见 speco_train_drafter，
        # 不影响共享 base_trainer 上原有 PPO / 非 SFT 路径的最近 N 步采样行为。
        same_step_target_head_required = (
            self.backend.model_type == "eagle3"
            and not use_logits
            and not getattr(self, "_bubble_time_enabled", False)
            and not allow_cross_step_hidden
        )

        self._last_prepared_training_items = []

        # A Bubble Time plan owns an exact, version-homogeneous reservation.
        reservation_id = getattr(self, "_active_training_reservation_id", None)
        if selected_items is not None:
            items = selected_items
        elif reservation_id is not None:
            available_data = self.data_buffer.get_available_data(
                target_version=self._active_training_target_version,
                reservation_id=reservation_id,
            )
            available_data = [
                item
                for item in available_data
                if item.get("_drafter_reserved_by") == reservation_id
                and id(item)
                not in getattr(self, "_active_accumulation_item_ids", set())
            ]
            if not available_data:
                return None
            # Preserve hard-sample policy and deterministic cursor across short
            # plans without letting later appends change the reserved dataset.
            items = self._sample_replay_items(available_data, effective_batch_size)

        # last-hidden supervision can only be reconstructed with the exact target
        # head version that produced those hidden states, so older buffered Eagle3
        # samples are not valid for the actor head synced for this rollout step.
        elif self.use_data_buffer and len(self.data_buffer) > 0:
            if not getattr(self, "_bubble_time_enabled", False) and (
                min_sample_step is not None or max_sample_step is not None
            ):
                available_data = self._filter_training_data_by_step(
                    self.data_buffer.get_all_data(),
                    current_step=current_step,
                    min_sample_step=min_sample_step,
                    max_sample_step=max_sample_step,
                )
            elif same_step_target_head_required:
                buffer_steps = 0
                available_data = self.data_buffer.get_data_from_last_n_steps(
                    buffer_steps
                )
            else:
                # Use data from last N RL steps via DataBuffer
                buffer_steps = int(
                    self.config.rollout.drafter.training.get(
                        "sample_last_n_steps", buffer_steps
                    )
                )
                available_data = self.data_buffer.get_data_from_last_n_steps(
                    buffer_steps
                )
            if self._sync_sgl_uses_single_head():
                available_data = self._filter_samples_for_head(
                    available_data,
                    getattr(self, "_applied_target_lm_head_weight_step", None),
                )
            available_data = self._filter_opd_training_data(available_data)
            if len(available_data) < effective_batch_size:
                if len(available_data) >= min_items_for_batch:
                    items = available_data
                else:
                    return None
            else:
                # Randomly sample from available data to ensure diversity
                rng = random.Random(
                    (int(self.current_rl_step) << 16) + sample_seed_step
                )
                items = self._sample_training_items(
                    available_data,
                    min(len(available_data), effective_batch_size),
                    rng,
                )
        else:
            # Fall back to current step data only. collected_data can contain
            # older rollout steps when drafter training is triggered sparsely.
            current_step_data = self._filter_training_data_by_step(
                self.collected_data,
                current_step=current_step,
                min_sample_step=min_sample_step,
                max_sample_step=max_sample_step,
            )
            if self._sync_sgl_uses_single_head():
                current_step_data = self._filter_samples_for_head(
                    current_step_data,
                    getattr(self, "_applied_target_lm_head_weight_step", None),
                )
            current_step_data = self._filter_opd_training_data(current_step_data)
            if len(current_step_data) < effective_batch_size:
                if len(current_step_data) >= min_items_for_batch:
                    items = current_step_data
                else:
                    return None
            else:
                rng = random.Random((current_step << 16) + sample_seed_step)
                items = self._sample_training_items(
                    current_step_data, effective_batch_size, rng
                )

        # Filter out items without the tensors required by the selected loss path.
        items = [item for item in items if "hidden_states" in item]
        if self.backend.model_type == "eagle3" and use_logits:
            items = [item for item in items if item.get("target_logprobs") is not None]
        if len(items) == 0:
            logger.debug(
                f"[Rank {self.rank}] No items with hidden_states found, cannot prepare batch"
            )
            return None
        elif len(items) < min_items_for_batch:
            logger.debug(
                f"[Rank {self.rank}] Only {len(items)} items with hidden_states found "
                f"(need at least {min_items_for_batch}), cannot prepare batch"
            )
            return None

        self._validate_dspark_target_head_revision(items)
        self._last_prepared_training_items = list(items)

        dev = next(self.model.parameters()).device
        if self._is_block_drafter_backend() and self.use_ulysses_sp:
            raise NotImplementedError(
                f"{self.backend.model_type} drafter training does not support Ulysses sequence parallel yet"
            )

        preprocessed_lists = self.backend.preprocess_individual_items(
            items, dev, self.model_config
        )
        items_seen = len(items)
        items_used = 0
        used_sample_ids: list[str] = []
        items_dropped_short = 0
        items_dropped_missing_target = 0
        packed_tokens_before_shift = 0
        packed_loss_tokens = 0
        trailing_label_rows = 0
        packing_enabled = self._packing_enabled()
        if packing_enabled and "opd_trace" in preprocessed_lists:
            raise ValueError("Draft-OPD currently requires packing=false")

        # Build training chunks inside each sample before packing. EAGLE3-style
        # models use next-token chunks, while DFlash keeps same-position blocks
        # per sample so sampled anchors never cross sample boundaries.
        input_id_chunks = []
        loss_mask_chunks = []
        hidden_state_chunks = []
        position_id_chunks = []
        last_hidden_state_chunks = []
        target_logz_chunks = []
        target_logprob_chunks = []
        target_last_hidden_state_chunks = []
        next_token_id_chunks = []
        next_token_loss_mask_chunks = []
        label_id_chunks = []
        label_mask_chunks = []

        opd_trace_chunks = []
        ids_list = preprocessed_lists["ids"]
        hidden_list = preprocessed_lists["h_states"]
        mask_list = preprocessed_lists["masks"]
        position_list = preprocessed_lists.get("position_ids")
        target_last_h_list = preprocessed_lists.get("target_last_h_states")
        target_logz_list = preprocessed_lists.get("target_logz")
        next_token_ids_list = preprocessed_lists.get("next_token_ids")
        next_token_masks_list = preprocessed_lists.get("next_token_masks")
        eagle3_exact_lk_enabled = (
            self.backend.model_type == "eagle3"
            and not use_logits
            and float(
                self.config.rollout.drafter.training.get("eagle3_lk_loss_alpha", 0.0)
                or 0.0
            )
            > 0
        )
        eagle3_lk_temperature = float(
            self.config.rollout.drafter.training.get("lk_temperature", 1.0) or 1.0
        )
        block_distribution_loss_enabled = (
            self.backend.model_type in {"dspark", "dsv4_dspark", "dflash", "lilicorr"}
            and resolve_drafter_hidden_states_layout(
                self.backend.model_type.upper(), self.config.rollout.drafter.training
            )
            == "dflash_aux_plus_last"
        )
        if position_list is None:
            position_list = [
                torch.arange(ids.size(0), device=ids.device, dtype=torch.long)
                for ids in ids_list
            ]
        for item_idx, (ids, h_states, item_loss_mask, item_position_ids) in enumerate(
            zip(ids_list, hidden_list, mask_list, position_list)
        ):
            source_item = items[item_idx] if item_idx < len(items) else {}
            uses_shifted_eagle_inputs = self.backend.model_type == "eagle3"
            if eagle3_exact_lk_enabled:
                synced_step = getattr(self, "_target_lm_head_weight_step", None)
                sample_step = source_item.get("global_step", source_item.get("step"))
                if synced_step is None:
                    raise ValueError(
                        "EAGLE3 LK requires a synchronized target LM-head snapshot "
                        "before consuming target_logz"
                    )
                if sample_step is None:
                    raise ValueError(
                        "EAGLE3 LK sample is missing the target snapshot global_step"
                    )
                if int(sample_step) != int(synced_step):
                    raise ValueError(
                        "EAGLE3 LK target snapshot mismatch: "
                        f"sample_step={int(sample_step)} synced_step={int(synced_step)}"
                    )
                sample_temperature = source_item.get("target_logz_temperature")
                if sample_temperature is None:
                    raise ValueError(
                        "EAGLE3 LK sample is missing target_logz_temperature"
                    )
                sample_temperature = float(sample_temperature)
                if not math.isfinite(sample_temperature) or not math.isclose(
                    sample_temperature,
                    eagle3_lk_temperature,
                    rel_tol=1e-6,
                    abs_tol=1e-8,
                ):
                    raise ValueError(
                        "EAGLE3 LK target_logz temperature mismatch: "
                        f"sample={sample_temperature!r} configured={eagle3_lk_temperature!r}"
                    )
            target_last_h_states = (
                target_last_h_list[item_idx]
                if target_last_h_list is not None and item_idx < len(target_last_h_list)
                else None
            )
            target_logz_item = (
                target_logz_list[item_idx]
                if target_logz_list is not None and item_idx < len(target_logz_list)
                else None
            )
            next_token_ids_item = (
                next_token_ids_list[item_idx]
                if next_token_ids_list is not None
                and item_idx < len(next_token_ids_list)
                else None
            )
            next_token_mask_item = (
                next_token_masks_list[item_idx]
                if next_token_masks_list is not None
                and item_idx < len(next_token_masks_list)
                else None
            )
            seq_len_limits = [
                ids.size(0),
                h_states.size(0),
                item_loss_mask.size(0),
                item_position_ids.size(0),
            ]
            if torch.is_tensor(target_last_h_states):
                target_last_h_states = cast(torch.Tensor, target_last_h_states)
                seq_len_limits.append(target_last_h_states.size(0))
            if torch.is_tensor(next_token_ids_item) and torch.is_tensor(
                next_token_mask_item
            ):
                next_ids_tensor = cast(torch.Tensor, next_token_ids_item)
                next_mask_tensor = cast(torch.Tensor, next_token_mask_item)
                seq_len_limits.extend(
                    [next_ids_tensor.size(0), next_mask_tensor.size(0)]
                )
            seq_len = min(seq_len_limits)
            if seq_len < 1:
                items_dropped_short += 1
                continue
            if block_distribution_loss_enabled and not torch.is_tensor(
                target_last_h_states
            ):
                items_dropped_missing_target += 1
                continue

            target_logprobs_item: Any = None
            target_logprobs_train_start = 0
            if self.backend.model_type == "eagle3" and use_logits:
                target_logprobs_item = preprocessed_lists["target_logprobs"][item_idx]
                if target_logprobs_item is not None:
                    target_logprobs_train_start = _eagle_target_logprobs_train_start(
                        source_item
                    )
            if self.backend.model_type == "eagle3" and use_logits:
                train_seq_len = min(
                    max(ids.size(0) - 2, 0),
                    h_states.size(0),
                    max(item_loss_mask.size(0) - 2, 0),
                    item_position_ids.size(0),
                    max(target_logprobs_item.size(0) - target_logprobs_train_start, 0),
                )
            elif self.backend.model_type == "eagle3":
                last_h_states: Any = preprocessed_lists["last_h_states"][item_idx]
                train_seq_len_limits = [
                    max(ids.size(0) - 2, 0),
                    h_states.size(0),
                    max(item_loss_mask.size(0) - 2, 0),
                    item_position_ids.size(0),
                    max(last_h_states.size(0) - 1, 0),
                ]
                if torch.is_tensor(target_logz_item):
                    train_seq_len_limits.append(
                        max(cast(torch.Tensor, target_logz_item).size(0) - 1, 0)
                    )
                elif eagle3_exact_lk_enabled:
                    raise ValueError("EAGLE3 LK sample is missing target_logz")
                train_seq_len = min(train_seq_len_limits)
            elif self.backend.model_type == "peagle":
                # P-EAGLE mirrors the reference target-wrapper shift: row p pairs
                # aux f[p] with the NEXT token x[p+1], supervised against the
                # distribution of x[p+2] from last_hidden[p+1] and gated by
                # loss_mask[p+1]. Only aux stays unshifted.
                last_h_states = preprocessed_lists["last_h_states"][item_idx]
                train_seq_len = min(
                    max(ids.size(0) - 1, 0),
                    h_states.size(0),
                    max(item_loss_mask.size(0) - 1, 0),
                    item_position_ids.size(0),
                    max(last_h_states.size(0) - 1, 0),
                )
            elif self._is_block_drafter_backend():
                train_seq_len = seq_len
            else:
                train_seq_len = seq_len - 1

            if train_seq_len < 1:
                items_dropped_missing_target += 1
                continue

            items_used += 1
            used_sample_ids.append(_training_sample_uid(source_item))
            packed_tokens_before_shift += train_seq_len
            if self.backend.model_type == "peagle":
                packed_loss_tokens += int(
                    item_loss_mask[1 : 1 + train_seq_len]
                    .detach()
                    .float()
                    .sum()
                    .cpu()
                    .item()
                )
            elif self._is_block_drafter_backend():
                packed_loss_tokens += int(
                    item_loss_mask[:train_seq_len].detach().float().sum().cpu().item()
                )
            elif uses_shifted_eagle_inputs:
                packed_loss_tokens += int(
                    item_loss_mask[2 : 2 + train_seq_len]
                    .detach()
                    .float()
                    .sum()
                    .cpu()
                    .item()
                )
            else:
                packed_loss_tokens += int(
                    item_loss_mask[1 : 1 + train_seq_len]
                    .detach()
                    .float()
                    .sum()
                    .cpu()
                    .item()
                )

            if alignment_debug_enabled():
                sample_index = self._alignment_debug_sample_index(
                    current_step, "prepare_item"
                )
                train_target_logprobs = None
                if (
                    self.backend.model_type == "eagle3"
                    and use_logits
                    and target_logprobs_item is not None
                ):
                    train_target_logprobs = target_logprobs_item[
                        target_logprobs_train_start : target_logprobs_train_start
                        + train_seq_len
                    ]
                source_hidden_positions = source_item.get("hidden_positions")
                if source_hidden_positions is None:
                    source_hidden_positions = source_item.get("_verl_hidden_positions")
                if isinstance(source_hidden_positions, torch.Tensor):
                    source_hidden_positions = source_hidden_positions.reshape(-1)
                    train_hidden_positions = source_hidden_positions[:train_seq_len]
                    base_hidden_position_start = (
                        int(train_hidden_positions[0].item())
                        if int(train_hidden_positions.numel()) > 0
                        else None
                    )
                    base_hidden_position_end = (
                        int(train_hidden_positions[-1].item()) + 1
                        if int(train_hidden_positions.numel()) > 0
                        else None
                    )
                    last_hidden_position_start = (
                        int(source_hidden_positions[1].item())
                        if uses_shifted_eagle_inputs
                        and int(source_hidden_positions.numel()) > 1
                        else None
                    )
                    last_hidden_position_end = (
                        int(source_hidden_positions[train_seq_len].item()) + 1
                        if uses_shifted_eagle_inputs
                        and int(source_hidden_positions.numel()) > train_seq_len
                        else None
                    )
                else:
                    base_hidden_position_start = source_item.get("_verl_feature_start")
                    base_hidden_position_end = (
                        int(source_item.get("_verl_feature_start", 0) or 0)
                        + train_seq_len
                    )
                    last_hidden_position_start = (
                        (int(source_item.get("_verl_feature_start", 0) or 0) + 1)
                        if uses_shifted_eagle_inputs
                        else None
                    )
                    last_hidden_position_end = (
                        (
                            int(source_item.get("_verl_feature_start", 0) or 0)
                            + 1
                            + train_seq_len
                        )
                        if uses_shifted_eagle_inputs
                        else None
                    )
                effective_target_position_start = source_item.get(
                    "_verl_target_position_start"
                )
                effective_target_position_end = source_item.get(
                    "_verl_target_position_end"
                )
                if self.backend.model_type == "eagle3" and not use_logits:
                    effective_target_position_start = last_hidden_position_start
                    effective_target_position_end = last_hidden_position_end
                row_valid_count = None
                active_rows = None
                active_valid = None
                if train_target_logprobs is not None:
                    row_valid = _target_row_valid_mask(train_target_logprobs)
                    if row_valid is not None and row_valid.numel() > 0:
                        if uses_shifted_eagle_inputs:
                            active_mask = item_loss_mask[2 : 2 + train_seq_len].bool()
                        else:
                            active_mask = item_loss_mask[1 : 1 + train_seq_len].bool()
                        active_mask = active_mask[: row_valid.size(0)]
                        row_valid_count = int(row_valid.detach().sum().cpu().item())
                        active_rows = int(active_mask.detach().sum().cpu().item())
                        active_valid = int(
                            (row_valid & active_mask).detach().sum().cpu().item()
                        )
                force_alignment_log = (
                    train_target_logprobs is not None
                    and active_valid is not None
                    and active_valid <= 0
                )
                if should_log_alignment(
                    current_step, self.rank, sample_index, force=force_alignment_log
                ):
                    log_alignment_event(
                        logger,
                        {
                            "event": "drafter_align_prepare_item",
                            "step": current_step,
                            "rank": self.rank,
                            "sample": sample_index,
                            "item_idx": item_idx,
                            "seq_len": seq_len,
                            "train_seq_len": train_seq_len,
                            "input_len": int(ids.size(0)),
                            "hidden_len": int(h_states.size(0)),
                            "loss_len": int(item_loss_mask.size(0)),
                            "target_len": int(target_logprobs_item.size(0))
                            if target_logprobs_item is not None
                            else None,
                            "prompt_len": source_item.get("_verl_prompt_len"),
                            "response_len": source_item.get("_verl_response_len"),
                            "feature_start": source_item.get("_verl_feature_start"),
                            "feature_end": source_item.get("_verl_feature_end"),
                            "hidden_start": source_item.get("_verl_hidden_start"),
                            "hidden_end": source_item.get("_verl_hidden_end"),
                            "hidden_position_start": source_item.get(
                                "_verl_hidden_position_start"
                            ),
                            "uses_hidden_positions": source_item.get(
                                "_verl_uses_hidden_positions"
                            ),
                            "base_hidden_position_start": base_hidden_position_start,
                            "base_hidden_position_end": base_hidden_position_end,
                            "last_hidden_position_start": last_hidden_position_start,
                            "last_hidden_position_end": last_hidden_position_end,
                            "target_start": source_item.get("_verl_target_start"),
                            "target_end": source_item.get("_verl_target_end"),
                            "target_position_start": effective_target_position_start,
                            "target_position_end": effective_target_position_end,
                            "target_train_start": target_logprobs_train_start,
                            "target_train_position_start": (
                                int(
                                    source_item.get("_verl_target_position_start", 0)
                                    or 0
                                )
                                + int(target_logprobs_train_start)
                            )
                            if source_item.get("_verl_target_position_start")
                            is not None
                            else None,
                            "target_train_position_end": (
                                int(
                                    source_item.get("_verl_target_position_start", 0)
                                    or 0
                                )
                                + int(target_logprobs_train_start)
                                + train_seq_len
                            )
                            if source_item.get("_verl_target_position_start")
                            is not None
                            else None,
                            "target_tensor_position_start": source_item.get(
                                "_verl_target_tensor_position_start"
                            ),
                            "target_tensor_position_end": source_item.get(
                                "_verl_target_tensor_position_end"
                            ),
                            "item_global_step": source_item.get("global_step"),
                            "hidden_lm_head_fingerprint": source_item.get(
                                "hidden_lm_head_fingerprint"
                            ),
                            "hidden_last_hidden_logprob_check": source_item.get(
                                "hidden_last_hidden_logprob_check"
                            ),
                            "hidden_target_logprobs_source": source_item.get(
                                "hidden_target_logprobs_source"
                            ),
                            "hidden_raw_topk_logprob_check": source_item.get(
                                "hidden_raw_topk_logprob_check"
                            ),
                            "hidden_raw_target_shape": _tensor_shape(
                                source_item.get("hidden_raw_target_logprobs")
                            ),
                            "hidden_raw_target_positions_shape": _tensor_shape(
                                source_item.get("hidden_raw_target_logprobs_positions")
                            ),
                            "hidden_raw_target_position_start": source_item.get(
                                "_verl_hidden_raw_target_position_start"
                            ),
                            "hidden_raw_target_position_end": source_item.get(
                                "_verl_hidden_raw_target_position_end"
                            ),
                            "hidden_last_hidden_filter": source_item.get(
                                "hidden_last_hidden_filter"
                            ),
                            "hidden_last_hidden_select": source_item.get(
                                "hidden_last_hidden_select"
                            ),
                            "target_lm_head_weight_step": getattr(
                                self, "_target_lm_head_weight_step", None
                            ),
                            "loss_after_shift": int(
                                (
                                    item_loss_mask[2 : 2 + train_seq_len]
                                    if uses_shifted_eagle_inputs
                                    else item_loss_mask[1 : 1 + train_seq_len]
                                )
                                .detach()
                                .float()
                                .sum()
                                .cpu()
                                .item()
                            ),
                            "target_rows": int(train_target_logprobs.size(0))
                            if train_target_logprobs is not None
                            else None,
                            "row_valid": row_valid_count,
                            "active_rows": active_rows,
                            "active_valid": active_valid,
                            "target_shape": _tensor_shape(train_target_logprobs),
                        },
                    )
                    window_input_ids = ids
                    window_loss_mask = item_loss_mask
                    window_feature_start = int(
                        source_item.get("_verl_feature_start", 0) or 0
                    )
                    if uses_shifted_eagle_inputs:
                        window_input_ids = ids[1 : 2 + train_seq_len]
                        window_loss_mask = item_loss_mask[1 : 2 + train_seq_len]
                        window_feature_start += 1
                    window_rows = _alignment_window_rows(
                        window_input_ids,
                        window_loss_mask,
                        train_target_logprobs,
                        feature_start=window_feature_start,
                        prompt_len=source_item.get("_verl_prompt_len"),
                        response_len=source_item.get("_verl_response_len"),
                    )
                    if window_rows:
                        log_alignment_event(
                            logger,
                            {
                                "event": "drafter_align_window",
                                "stage": "prepare_item",
                                "step": current_step,
                                "rank": self.rank,
                                "sample": sample_index,
                                "item_idx": item_idx,
                                "rows": window_rows,
                            },
                        )

            if "opd_trace" in preprocessed_lists:
                opd_trace_chunks.append(
                    preprocessed_lists["opd_trace"][item_idx][:train_seq_len]
                )
            if uses_shifted_eagle_inputs or self.backend.model_type == "peagle":
                input_id_chunks.append(ids[1 : 1 + train_seq_len])
                hidden_state_chunks.append(h_states[:train_seq_len])
                position_id_chunks.append(item_position_ids[:train_seq_len])
            else:
                input_id_chunks.append(ids[:train_seq_len])
                hidden_state_chunks.append(h_states[:train_seq_len])
                position_id_chunks.append(item_position_ids[:train_seq_len])
            if self.backend.model_type == "peagle":
                loss_mask_chunks.append(item_loss_mask[1 : 1 + train_seq_len])
            elif self._is_block_drafter_backend():
                loss_mask_chunks.append(item_loss_mask[:train_seq_len])
                # Keep the trailing label token(s) that the context window
                # cannot represent, so the drafter can still supervise them.
                block_label_len = min(ids.size(0), item_loss_mask.size(0))
                if block_label_len > train_seq_len:
                    trailing_label_rows += 1
                label_id_chunks.append(ids[:block_label_len])
                label_mask_chunks.append(item_loss_mask[:block_label_len])
            elif uses_shifted_eagle_inputs:
                loss_mask_chunks.append(item_loss_mask[2 : 2 + train_seq_len])
            else:
                loss_mask_chunks.append(item_loss_mask[1 : 1 + train_seq_len])
            if torch.is_tensor(next_token_ids_item) and torch.is_tensor(
                next_token_mask_item
            ):
                next_token_id_chunks.append(
                    cast(torch.Tensor, next_token_ids_item)[:train_seq_len]
                )
                next_token_loss_mask_chunks.append(
                    cast(torch.Tensor, next_token_mask_item)[:train_seq_len]
                )

            if self.backend.model_type == "eagle3":
                if use_logits:
                    target_logprob_chunks.append(
                        target_logprobs_item[
                            target_logprobs_train_start : target_logprobs_train_start
                            + train_seq_len
                        ]
                    )
                else:
                    last_hidden_state_chunks.append(
                        last_h_states[1 : 1 + train_seq_len]
                    )
                    if torch.is_tensor(target_logz_item):
                        target_logz_chunks.append(
                            cast(torch.Tensor, target_logz_item)[1 : 1 + train_seq_len]
                        )
            elif self.backend.model_type == "peagle":
                # Reference-shifted: last_hidden[p+1] scores x[p+2], the token
                # after the drafted input token x[p+1] at row p.
                last_hidden_state_chunks.append(last_h_states[1 : 1 + train_seq_len])
            elif block_distribution_loss_enabled and torch.is_tensor(
                target_last_h_states
            ):
                target_last_h_states = cast(torch.Tensor, target_last_h_states)
                target_last_hidden_state_chunks.append(
                    target_last_h_states[:train_seq_len]
                )

        if not input_id_chunks:
            return None

        label_ids = None
        label_mask = None
        document_ids = None
        if packing_enabled:
            kept_indices: list[int] = []
            if trailing_label_rows:
                # Extend each document by its trailing label rows so they stay
                # inside the document (same document id). The packed input ids
                # and loss mask then double as label ids/mask; the extra rows
                # have zero hidden states and are never attended as context
                # (context keys precede the anchor).
                (
                    input_id_chunks,
                    loss_mask_chunks,
                    hidden_state_chunks,
                    position_id_chunks,
                    target_last_hidden_state_chunks,
                ) = self._extend_chunks_with_trailing_labels(
                    input_id_chunks,
                    loss_mask_chunks,
                    hidden_state_chunks,
                    position_id_chunks,
                    target_last_hidden_state_chunks,
                    label_id_chunks,
                    label_mask_chunks,
                )
            packed = self._pack_block_drafter_batch(
                input_id_chunks,
                loss_mask_chunks,
                hidden_state_chunks,
                position_id_chunks,
                target_last_hidden_state_chunks,
                next_token_id_chunks,
                next_token_loss_mask_chunks,
                kept_indices=kept_indices,
            )
            if packed is None:
                return None
            packed_fields, num_packed = packed
            input_ids = packed_fields["input_ids"]
            loss_mask = packed_fields["loss_mask"]
            base_h = packed_fields["hidden_states"]
            position_ids = packed_fields["position_ids"]
            attn_mask = packed_fields["attention_mask"]
            document_ids = packed_fields.get("document_ids")
            target_last_hidden_states = packed_fields.get("target_last_hidden_states")
            next_token_ids = packed_fields.get("next_token_ids")
            next_token_loss_mask = packed_fields.get("next_token_loss_mask")
            items_used = num_packed
            used_sample_ids = [used_sample_ids[index] for index in kept_indices]
        elif self._is_block_drafter_backend():
            max_train_len = max(chunk.size(0) for chunk in input_id_chunks)
            hidden_dim = hidden_state_chunks[0].size(-1)
            input_ids = torch.zeros(
                len(input_id_chunks),
                max_train_len,
                dtype=input_id_chunks[0].dtype,
                device=dev,
            )
            loss_mask = torch.zeros(
                len(loss_mask_chunks),
                max_train_len,
                dtype=loss_mask_chunks[0].dtype,
                device=dev,
            )
            base_h = torch.zeros(
                len(hidden_state_chunks),
                max_train_len,
                hidden_dim,
                dtype=hidden_state_chunks[0].dtype,
                device=dev,
            )
            position_ids = torch.zeros(
                len(position_id_chunks),
                max_train_len,
                dtype=position_id_chunks[0].dtype,
                device=dev,
            )
            max_label_len = max(chunk.size(0) for chunk in label_id_chunks)
            label_ids = torch.zeros(
                len(label_id_chunks),
                max_label_len,
                dtype=input_id_chunks[0].dtype,
                device=dev,
            )
            label_mask = torch.zeros(
                len(label_mask_chunks),
                max_label_len,
                dtype=loss_mask_chunks[0].dtype,
                device=dev,
            )
            for row_idx, (label_chunk, label_mask_chunk) in enumerate(
                zip(label_id_chunks, label_mask_chunks)
            ):
                row_len = label_chunk.size(0)
                label_ids[row_idx, :row_len] = label_chunk
                label_mask[row_idx, :row_len] = label_mask_chunk
            attn_mask = torch.zeros_like(input_ids, dtype=torch.long, device=dev)
            next_token_ids = None
            next_token_loss_mask = None
            if next_token_id_chunks:
                if len(next_token_id_chunks) != len(input_id_chunks):
                    raise ValueError(
                        "Block drafter batch has partial next-token label tensors"
                    )
                next_token_ids = torch.zeros_like(input_ids)
                next_token_loss_mask = torch.zeros_like(loss_mask)
            for row_idx, (ids_chunk, mask_chunk, h_chunk, pos_chunk) in enumerate(
                zip(
                    input_id_chunks,
                    loss_mask_chunks,
                    hidden_state_chunks,
                    position_id_chunks,
                )
            ):
                row_len = ids_chunk.size(0)
                input_ids[row_idx, :row_len] = ids_chunk
                loss_mask[row_idx, :row_len] = mask_chunk
                base_h[row_idx, :row_len] = h_chunk
                position_ids[row_idx, :row_len] = pos_chunk
                attn_mask[row_idx, :row_len] = 1
                if next_token_ids is not None and next_token_loss_mask is not None:
                    next_token_ids[row_idx, :row_len] = next_token_id_chunks[row_idx]
                    cast(torch.Tensor, next_token_loss_mask)[row_idx, :row_len] = (
                        next_token_loss_mask_chunks[row_idx]
                    )
            target_last_hidden_states = None
            if target_last_hidden_state_chunks:
                if len(target_last_hidden_state_chunks) != len(input_id_chunks):
                    logger.warning(
                        "[block-drafter] dropping batch with partial target_last_hidden_states: "
                        "target_rows=%s batch_rows=%s",
                        len(target_last_hidden_state_chunks),
                        len(input_id_chunks),
                    )
                    return None
                target_hidden_dim = target_last_hidden_state_chunks[0].size(-1)
                target_last_hidden_states = torch.zeros(
                    len(target_last_hidden_state_chunks),
                    max_train_len,
                    target_hidden_dim,
                    dtype=target_last_hidden_state_chunks[0].dtype,
                    device=dev,
                )
                for row_idx, target_h_chunk in enumerate(
                    target_last_hidden_state_chunks
                ):
                    target_last_hidden_states[row_idx, : target_h_chunk.size(0)] = (
                        target_h_chunk
                    )
        else:
            input_ids = torch.cat(input_id_chunks, dim=0).unsqueeze(0).contiguous()
            loss_mask = torch.cat(loss_mask_chunks, dim=0).unsqueeze(0).contiguous()
            base_h = torch.cat(hidden_state_chunks, dim=0).unsqueeze(0).contiguous()
            attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=dev)
            position_ids = (
                torch.cat(position_id_chunks, dim=0).unsqueeze(0).contiguous()
            )

        if self.backend.model_type == "eagle3":
            if use_logits:
                if not target_logprob_chunks:
                    return None
                target_logprobs = (
                    torch.cat(target_logprob_chunks, dim=0).unsqueeze(0).contiguous()
                )
            else:
                if not last_hidden_state_chunks:
                    return None
                last_hidden_states = (
                    torch.cat(last_hidden_state_chunks, dim=0).unsqueeze(0).contiguous()
                )
                target_logz = None
                if eagle3_exact_lk_enabled:
                    if len(target_logz_chunks) != len(last_hidden_state_chunks):
                        return None
                    target_logz = (
                        torch.cat(target_logz_chunks, dim=0)
                        .unsqueeze(0)
                        .float()
                        .contiguous()
                    )
        elif self.backend.model_type == "peagle":
            if not last_hidden_state_chunks:
                return None
            last_hidden_states = (
                torch.cat(last_hidden_state_chunks, dim=0).unsqueeze(0).contiguous()
            )

        batch = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "hidden_states": base_h,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
        }
        if self._is_block_drafter_backend() and next_token_ids is not None:
            batch["next_token_ids"] = next_token_ids
            batch["next_token_loss_mask"] = next_token_loss_mask
        if label_ids is not None:
            batch["label_ids"] = label_ids
            batch["label_mask"] = label_mask
        if self.backend.model_type == "eagle3":
            if use_logits:
                batch["target_logprobs"] = target_logprobs
            else:
                batch["last_hidden_states"] = last_hidden_states
                if target_logz is not None:
                    batch["target_logz"] = target_logz
        elif self.backend.model_type == "peagle":
            batch["last_hidden_states"] = last_hidden_states
            # Preserve the per-document chunk lengths so the P-EAGLE COD mask can
            # isolate documents. The flat batch concatenates every chunk into one
            # length-`sum` sequence with an all-ones attention_mask, so the mask
            # cannot recover document boundaries from attention_mask alone.
            batch["seq_lengths"] = torch.tensor(
                [chunk.size(0) for chunk in input_id_chunks],
                dtype=torch.long,
                device=dev,
            )
        elif (
            self.backend.model_type in {"dflash", "dspark", "dsv4_dspark", "lilicorr"}
            and target_last_hidden_state_chunks
        ):
            batch["target_last_hidden_states"] = target_last_hidden_states

        batch = self._sanitize_training_batch(batch)
        if label_ids is not None:
            label_ids = batch["label_ids"]
            label_mask = batch["label_mask"]
        input_ids = batch["input_ids"]
        attn_mask = batch["attention_mask"]
        base_h = batch["hidden_states"]
        loss_mask = batch["loss_mask"]
        position_ids = batch["position_ids"]
        if self._is_block_drafter_backend():
            next_token_ids = batch.get("next_token_ids")
            next_token_loss_mask = batch.get("next_token_loss_mask")
        if self.backend.model_type == "eagle3":
            if use_logits:
                target_logprobs = batch["target_logprobs"]
            else:
                last_hidden_states = batch["last_hidden_states"]
                target_logz = batch.get("target_logz")
        elif self.backend.model_type == "peagle":
            # Carry the sanitized P-EAGLE tensors across the batch rebuild below.
            # They are not padded/sliced here: the backend rejects Ulysses SP in
            # compute_loss (supports_ulysses_sp=False), so peagle batches must
            # reach it unsliced.
            peagle_last_hidden_states = batch["last_hidden_states"]
            peagle_seq_lengths = batch["seq_lengths"]
        elif (
            self.backend.model_type in {"dflash", "dspark", "dsv4_dspark", "lilicorr"}
            and "target_last_hidden_states" in batch
        ):
            target_last_hidden_states = batch["target_last_hidden_states"]

        # Use Ulysses SP to pad and slice if needed.
        pad_size_for_batch = 0
        if self.use_ulysses_sp:
            from verl.utils.ulysses import (
                slice_input_tensor,
                ulysses_pad_and_slice_inputs,
            )

            # Pad to be divisible by SP size and slice across ranks
            input_ids, position_ids, pad_size = ulysses_pad_and_slice_inputs(
                input_ids, position_ids, sp_size=self.ulysses_sequence_parallel_size
            )
            pad_size_for_batch = pad_size

            # Pad loss_mask and hidden_states to match
            if pad_size > 0:
                loss_mask = torch.nn.functional.pad(loss_mask, (0, pad_size), value=0.0)
                base_h = torch.nn.functional.pad(base_h, (0, 0, 0, pad_size), value=0.0)
                attn_mask = torch.nn.functional.pad(attn_mask, (0, pad_size), value=0)
                if self.backend.model_type == "eagle3":
                    if use_logits:
                        pad_shape = list(target_logprobs.shape)
                        pad_shape[1] = pad_size
                        target_logprobs_pad = torch.zeros(
                            pad_shape,
                            dtype=target_logprobs.dtype,
                            device=target_logprobs.device,
                        )
                        target_logprobs_pad[..., 0] = float("-inf")
                        target_logprobs_pad[..., 1] = -1.0
                        target_logprobs = torch.cat(
                            (target_logprobs, target_logprobs_pad), dim=1
                        )
                    else:
                        last_hidden_states = torch.nn.functional.pad(
                            last_hidden_states, (0, 0, 0, pad_size), value=0.0
                        )
                        if torch.is_tensor(target_logz):
                            target_logz = torch.nn.functional.pad(
                                target_logz, (0, pad_size), value=0.0
                            )
                elif (
                    self.backend.model_type
                    in {"dflash", "dspark", "dsv4_dspark", "lilicorr"}
                    and "target_last_hidden_states" in batch
                ):
                    target_last_hidden_states = torch.nn.functional.pad(
                        target_last_hidden_states, (0, 0, 0, pad_size), value=0.0
                    )

            # Slice for this rank
            loss_mask = slice_input_tensor(loss_mask, dim=1, padding=False)
            base_h = slice_input_tensor(base_h, dim=1, padding=False)
            attn_mask = slice_input_tensor(attn_mask, dim=1, padding=False)
            if self.backend.model_type == "eagle3":
                if use_logits:
                    target_logprobs = slice_input_tensor(
                        target_logprobs, dim=1, padding=False
                    )
                else:
                    last_hidden_states = slice_input_tensor(
                        last_hidden_states, dim=1, padding=False
                    )
                    if torch.is_tensor(target_logz):
                        target_logz = slice_input_tensor(
                            target_logz, dim=1, padding=False
                        )
            elif (
                self.backend.model_type
                in {"dflash", "dspark", "dsv4_dspark", "lilicorr"}
                and "target_last_hidden_states" in batch
            ):
                target_last_hidden_states = slice_input_tensor(
                    target_last_hidden_states, dim=1, padding=False
                )

            # Store pad_size for later gathering
            self._current_pad_size = pad_size_for_batch
        else:
            self._current_pad_size = 0

        batch = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "hidden_states": base_h,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
        }
        if self._is_block_drafter_backend() and next_token_ids is not None:
            batch["next_token_ids"] = next_token_ids
            batch["next_token_loss_mask"] = next_token_loss_mask
        if label_ids is not None:
            batch["label_ids"] = label_ids
            batch["label_mask"] = label_mask

        if self.backend.model_type == "eagle3":
            if use_logits:
                batch["target_logprobs"] = target_logprobs
            else:
                batch["last_hidden_states"] = last_hidden_states
                if torch.is_tensor(target_logz):
                    batch["target_logz"] = target_logz
        elif self.backend.model_type == "peagle":
            batch["last_hidden_states"] = peagle_last_hidden_states
            batch["seq_lengths"] = peagle_seq_lengths
        elif (
            self.backend.model_type in {"dflash", "dspark", "dsv4_dspark", "lilicorr"}
            and target_last_hidden_state_chunks
        ):
            batch["target_last_hidden_states"] = target_last_hidden_states
        if opd_trace_chunks:
            batch["opd_trace"] = torch.full(
                (*input_ids.shape, 3), -1, dtype=torch.long, device=dev
            )
            for row, trace in enumerate(opd_trace_chunks):
                batch["opd_trace"][row, : trace.size(0)] = trace
        if document_ids is not None:
            batch["document_ids"] = document_ids
        batch["_speco_pad_size"] = pad_size_for_batch
        batch["_speco_sample_count"] = items_used
        batch["_speco_sample_ids"] = tuple(used_sample_ids)

        if alignment_debug_enabled():
            final_target = None
            if self.backend.model_type == "eagle3" and use_logits:
                final_target = batch.get("target_logprobs")
            elif self.backend.model_type == "eagle3":
                final_target = batch.get("last_hidden_states")

            final_loss_mask = batch["loss_mask"]
            final_target_tensor = (
                cast(torch.Tensor, final_target)
                if torch.is_tensor(final_target)
                else None
            )
            final_target_rows = (
                int(final_target_tensor.size(1))
                if final_target_tensor is not None and final_target_tensor.dim() >= 2
                else None
            )
            final_row_valid = None
            final_active_rows = None
            final_active_valid = None
            if (
                final_target_tensor is not None
                and final_target_tensor.dim() >= 3
                and final_target_rows is not None
            ):
                if self.backend.model_type == "eagle3" and use_logits:
                    final_row_valid_mask = _target_row_valid_mask(
                        final_target_tensor.squeeze(0)
                    )
                    if (
                        final_row_valid_mask is not None
                        and final_row_valid_mask.numel() > 0
                    ):
                        final_loss_mask_slice = final_loss_mask.squeeze(0)[
                            : final_row_valid_mask.size(0)
                        ].bool()
                        final_row_valid = int(
                            final_row_valid_mask.detach().sum().cpu().item()
                        )
                        final_active_rows = int(
                            final_loss_mask_slice.detach().sum().cpu().item()
                        )
                        final_active_valid = int(
                            (final_row_valid_mask & final_loss_mask_slice)
                            .detach()
                            .sum()
                            .cpu()
                            .item()
                        )
            force_alignment_log = (
                final_active_valid is not None and final_active_valid <= 0
            )
            sample_index = self._alignment_debug_sample_index(
                current_step, "prepare_summary"
            )
            if should_log_alignment(
                current_step, self.rank, sample_index, force=force_alignment_log
            ):
                log_alignment_event(
                    logger,
                    {
                        "event": "drafter_align_prepare",
                        "step": current_step,
                        "rank": self.rank,
                        "items_seen": items_seen,
                        "items_used": items_used,
                        "items_dropped_short": items_dropped_short,
                        "items_dropped_missing_target": items_dropped_missing_target,
                        "source_global_steps": [
                            item.get("global_step") for item in items[:8]
                        ],
                        "source_hidden_lm_head_fingerprints": [
                            item.get("hidden_lm_head_fingerprint") for item in items[:2]
                        ],
                        "source_last_hidden_logprob_checks": [
                            item.get("hidden_last_hidden_logprob_check")
                            for item in items[:2]
                        ],
                        "source_target_logprobs_sources": [
                            item.get("hidden_target_logprobs_source")
                            for item in items[:2]
                        ],
                        "source_raw_topk_checks": [
                            item.get("hidden_raw_topk_logprob_check")
                            for item in items[:2]
                        ],
                        "source_last_hidden_filters": [
                            item.get("hidden_last_hidden_filter") for item in items[:2]
                        ],
                        "source_last_hidden_selects": [
                            item.get("hidden_last_hidden_select") for item in items[:2]
                        ],
                        "target_lm_head_weight_step": getattr(
                            self, "_target_lm_head_weight_step", None
                        ),
                        "packed_tokens_before_shift": packed_tokens_before_shift,
                        "packed_loss_tokens": packed_loss_tokens,
                        "input_shape": _tensor_shape(batch["input_ids"]),
                        "hidden_shape": _tensor_shape(batch["hidden_states"]),
                        "loss_shape": _tensor_shape(final_loss_mask),
                        "target_shape": _tensor_shape(final_target),
                        "target_rows": final_target_rows,
                        "row_valid": final_row_valid,
                        "active_rows": final_active_rows,
                        "active_valid": final_active_valid,
                        "loss_sum": int(
                            final_loss_mask.detach().float().sum().cpu().item()
                        ),
                    },
                )

        return batch

    def _sync_batch_readiness(self, has_local_batch: bool) -> bool:
        if getattr(self, "_bubble_time_enabled", False):
            group = self._full_training_group()
            world_size = self._full_training_world_size()
        else:
            group = self._get_dp_group()
            world_size = self._get_dp_world_size()
        if group is None or world_size <= 1:
            return has_local_batch

        started = (
            time.perf_counter() if getattr(self, "_bubble_time_enabled", False) else 0.0
        )
        readiness = torch.tensor(
            [1 if has_local_batch else 0],
            device=self.runtime_device,
            dtype=torch.int32,
        )
        dist.all_reduce(readiness, op=dist.ReduceOp.MIN, group=group)
        ready = bool(readiness.item())
        if getattr(self, "_bubble_time_enabled", False):
            self.record_training_timing(
                "timing_s/drafter_batch_readiness", time.perf_counter() - started
            )
        return ready

    @staticmethod
    def _filter_training_data_by_step(
        data: Any,
        *,
        current_step: int,
        min_sample_step: Optional[int] = None,
        max_sample_step: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        min_step = current_step if min_sample_step is None else int(min_sample_step)
        max_step = current_step if max_sample_step is None else int(max_sample_step)
        return [
            item
            for item in data
            if min_step <= int(item.get("step", current_step)) <= max_step
        ]

    def _filter_opd_training_data(self, items, *, record_counts=True):
        """Filter replay; count pool visits during batch preparation only.

        Repeated optimizer attempts can inspect the same item again. These are
        per-worker filter-visit counts, not unique or consumed sample counts.
        Status/preflight callers must pass record_counts=False.
        """
        revision = getattr(self, "opd_drafter_revision", None)
        if revision is None:
            return items
        from verl_speco.integration.verify_trace import TRACE_KEY, trace_staleness

        from verl_speco.trainer.speco_ray_trainer import _get_nested

        target = max(0, int(self.current_rl_step) - 1)
        opd = (
            _get_nested(
                self.config, ("rollout", "drafter", "training", "drafter_opd"), {}
            )
            or {}
        )
        eligible = []
        counts = (
            self.__dict__.setdefault("_opd_replay_filter_counts", {})
            if record_counts
            else {}
        )

        def count(key):
            if record_counts:
                counts[key] = counts.get(key, 0) + 1

        for item in items:
            count("replay_candidates")
            trace = item.get(TRACE_KEY)
            # A buffer restored from older code may lack version evidence.
            turns = trace.get("turns", [trace]) if trace else []
            if (
                not trace
                or "target_revision_min" not in trace
                or not turns
                or any(
                    "drafter_revision_min" not in turn
                    or "drafter_revision_max" not in turn
                    for turn in turns
                )
            ):
                count("replay_skipped_legacy")
                continue
            try:
                policy_lag, drafter_lag, _ = trace_staleness(
                    trace, target_version=target, drafter_revision=revision
                )
            except ValueError as exc:
                raise ValueError(
                    f"Draft-OPD replay trace invalid at step={self.current_rl_step}, "
                    f"request_id={item.get('request_id', item.get('_speco_vllm_request_id'))}: {exc}"
                ) from exc
            if policy_lag <= opd.get(
                "max_policy_staleness", 0
            ) and drafter_lag <= opd.get("max_drafter_staleness", 0):
                eligible.append(item)
                count("replay_eligible")
            else:
                count("replay_skipped_stale")
        return eligible

    def prepare_training_batch(
        self,
        *,
        min_sample_step: Optional[int] = None,
        max_sample_step: Optional[int] = None,
    ) -> Optional[dict[str, torch.Tensor]]:
        with self._ulysses_group_context():
            return self._prepare_training_batch(
                min_sample_step=min_sample_step,
                max_sample_step=max_sample_step,
            )

    def _prepare_training_batch_for_step(self, **sample_bounds):
        """Agree on batch readiness before any writer enters model collectives."""
        batch = None
        try:
            batch = self.prepare_training_batch(
                **{
                    key: value
                    for key, value in sample_bounds.items()
                    if value is not None
                }
            )
        except Exception as error:
            if not getattr(self, "_bubble_time_enabled", False):
                raise
            self.last_training_error = {
                "type": type(error).__name__,
                "message": str(error),
            }
            logger.exception(
                "Bubble batch preparation failed; stopping the writer group"
            )
        if not self._sync_batch_readiness(batch is not None):
            return None
        return batch

    def reserve_training_data(
        self,
        *,
        plan_id: str,
        target_version: int,
        max_batches: int,
        require_full_batch: bool = False,
        retain_replay_session: bool = False,
    ) -> dict[str, Any]:
        """Reserve a version-homogeneous quota-cycle replay session."""

        max_samples = max(int(max_batches), 0) * max(int(self.batch_size), 1)
        sessions = cast(
            dict[int, dict[str, Any]] | None,
            getattr(self, "_training_replay_sessions", None),
        )
        if sessions is None:
            sessions = {}
            setattr(self, "_training_replay_sessions", sessions)
        session = sessions.get(int(target_version))
        session_added_samples = 0
        if session is not None:
            rollout_cfg = getattr(getattr(self, "config", None), "rollout", None)
            training_cfg = getattr(
                getattr(rollout_cfg, "drafter", None), "training", {}
            )
            if (
                getattr(self, "_bubble_time_enabled", False)
                and (
                    str(getattr(rollout_cfg, "name", "")).lower() == "sglang"
                    or training_cfg.get("collect_hidden_states_from_vllm", False)
                )
                and not training_cfg.get(
                    "collect_hidden_states_from_old_logprob", False
                )
                and getattr(self, "_active_training_reservation_id", None) is None
            ):
                # Rollout engines can commit more same-version samples while another
                # replica is still generating. Expand only at a plan boundary;
                # never change an in-flight reservation or restart its sampler.
                known_items = {id(item) for item in session["items"]}
                new_items = [
                    item
                    for item in self.data_buffer.get_available_data(
                        target_version=int(target_version)
                    )
                    if id(item) not in known_items
                ]
                session["items"].extend(new_items)
                session_added_samples = len(new_items)
            reserved = self.data_buffer.reserve_samples(
                str(plan_id), list(session["items"])
            )
        else:
            # A retained cycle owns every currently available sample for this
            # target version. A short first Bubble window must not shrink the
            # whole cycle to one batch and overfit it in later windows.
            reserve_limit = (
                len(
                    self.data_buffer.get_available_data(
                        target_version=int(target_version)
                    )
                )
                if retain_replay_session
                else max_samples
            )
            reserved = self.data_buffer.reserve(
                str(plan_id),
                target_version=int(target_version),
                max_samples=reserve_limit,
            )
            if reserved:
                session = {
                    "items": list(reserved),
                    "cursor": 0,
                    "used_items": {},
                }
                sessions[int(target_version)] = session
        if require_full_batch and len(reserved) < max(int(self.batch_size), 1):
            self.data_buffer.release_reservation(str(plan_id))
            if session is not None:
                self.data_buffer.unpin_replay_samples(session["items"])
            sessions.pop(int(target_version), None)
            reserved = []
        if reserved and getattr(self, "_bubble_time_enabled", False):
            self.data_buffer.pin_replay_samples(reserved)
        self._active_training_reservation_id = str(plan_id) if reserved else None
        self._active_training_target_version = int(target_version) if reserved else None
        # Bubble Time owns a version-homogeneous snapshot for the whole plan.
        # Unlike the synchronous path (which re-samples its Buffer), deleting
        # items after every optimizer step artificially capped a Bubble plan at
        # the number of distinct micro-batches.  Keep the reservation stable
        # until the plan completes and consume each *unique* item once then.
        self._active_training_replay_cursor = int(
            session.get("cursor", 0) if session is not None else 0
        )
        self._active_training_replay_used_items = (
            session.get("used_items", {}) if session is not None else {}
        )
        logger.warning(
            "[BubbleTime] reserve training data: rank=%s plan_id=%s target_version=%s "
            "reserved_samples=%s max_samples=%s session_added_samples=%s",
            self.rank,
            plan_id,
            target_version,
            len(reserved),
            max_samples,
            session_added_samples,
        )
        return {"reserved_samples": len(reserved), "target_version": target_version}

    def finalize_training_data_reservation(
        self, plan_id: str, *, consume: bool = True
    ) -> int:
        """Persist or consume the replay session after a Bubble plan."""

        if self._active_training_reservation_id != str(plan_id):
            return 0
        target_version = self._active_training_target_version
        sessions = getattr(self, "_training_replay_sessions", {})
        session = sessions.get(target_version)
        if session is not None:
            session["cursor"] = int(self._active_training_replay_cursor)
            session["used_items"] = self._active_training_replay_used_items
        if not consume:
            return 0
        if session is not None:
            self.data_buffer.unpin_replay_samples(session["items"])
        used_items = list(self._active_training_replay_used_items.values())
        consumed = self.data_buffer.consume(str(plan_id), used_items)
        if target_version is not None:
            sessions.pop(target_version, None)
            getattr(self, "_protected_target_lm_head_versions", set[int]()).discard(
                target_version
            )
            getattr(self, "_protected_target_embedding_versions", set[int]()).discard(
                target_version
            )
        self._active_training_replay_used_items = {}
        self._active_training_replay_cursor = 0
        if consumed:
            logger.info(
                "[BubbleTime] finalized replay reservation: rank=%s plan_id=%s "
                "unique_samples=%s remaining=%s",
                self.rank,
                plan_id,
                consumed,
                len(self.data_buffer),
            )
        return consumed

    def release_training_data_reservation(self, plan_id: str) -> int:
        released = self.data_buffer.release_reservation(str(plan_id))
        if self._active_training_reservation_id == str(plan_id):
            self._active_training_reservation_id = None
            self._active_training_target_version = None
            self._last_prepared_training_items = []
            self._active_training_replay_used_items = {}
            self._active_training_replay_cursor = 0
        if released:
            logger.info(
                "[BubbleTime] released training reservation: rank=%s plan_id=%s samples=%s",
                self.rank,
                plan_id,
                released,
            )
        return released

    def _consume_last_training_batch(self) -> int:
        plan_id = self._active_training_reservation_id
        if plan_id is None or not self._last_prepared_training_items:
            return 0
        items = list(self._last_prepared_training_items)
        self._last_prepared_training_items = []
        # Keep Bubble reservations immutable for the complete plan even when
        # gradient_accumulation_steps == 1.  The accumulation path already
        # records used items without consuming them; doing the same here lets
        # a synchronous quota top-up replay a small, version-homogeneous
        # snapshot until it reaches its optimizer-step target.  Finalization
        # consumes every unique item exactly once.
        replay_used = getattr(self, "_active_training_replay_used_items", None)
        if replay_used is not None:
            replay_used.update({id(item): item for item in items})
            return 0
        consumed = self.data_buffer.consume(plan_id, items)
        if consumed:
            self._mark_buffer_changed()
            logger.info(
                "[BubbleTime] consumed training samples: rank=%s plan_id=%s samples=%s remaining=%s",
                self.rank,
                plan_id,
                consumed,
                len(self.data_buffer),
            )
        return consumed

    def _consume_training_items(self, items: list[dict[str, Any]]) -> int:
        plan_id = self._active_training_reservation_id
        if plan_id is None or not items:
            return 0
        # Bubble reservations intentionally replay their immutable plan-local
        # sample snapshot.  Actual consumption happens in
        # finalize_training_data_reservation once the worker stops.
        replay_used = getattr(self, "_active_training_replay_used_items", None)
        if replay_used is not None:
            replay_used.update({id(item): item for item in items})
            return 0
        consumed = self.data_buffer.consume(plan_id, items)
        if consumed:
            self._mark_buffer_changed()
        return consumed

    def get_training_data_status(
        self,
        *,
        sample_last_n_steps: int = 2,
        require_full_batch: bool = False,
        target_version: int | None = None,
        min_sample_step: Optional[int] = None,
        max_sample_step: Optional[int] = None,
    ) -> dict[str, Any]:
        """Return a non-mutating snapshot of data that can form training batches.

        ``target_version`` pins a Bubble plan to the version selected when the
        plan was created.  Newer samples may arrive before worker preflight;
        they must not make an otherwise valid, older plan look stale.
        """

        current_step = int(self.current_rl_step)
        use_logits = bool(self.config.rollout.drafter.training.get("use_logits", False))
        allow_cross_step_hidden = bool(
            self.config.rollout.drafter.training.get("allow_cross_step_hidden", False)
        )
        same_step_data_required = (
            self.backend.model_type == "eagle3"
            and not use_logits
            and not getattr(self, "_bubble_time_enabled", False)
            and not allow_cross_step_hidden
        )
        current_step_data = [
            item
            for item in self.collected_data
            if int(item.get("step", current_step)) == current_step
        ]
        bubble = getattr(self, "_bubble_time_enabled", False)
        buffer_data = (
            (
                self.data_buffer.get_available_data()
                if bubble
                else self.data_buffer.get_all_data()
            )
            if self.use_data_buffer
            else []
        )
        effective_min_sample_step = min_sample_step
        effective_max_sample_step = max_sample_step
        if not bubble:
            if self.use_data_buffer and buffer_data:
                if min_sample_step is not None or max_sample_step is not None:
                    trainable_data = self._filter_training_data_by_step(
                        buffer_data,
                        current_step=current_step,
                        min_sample_step=min_sample_step,
                        max_sample_step=max_sample_step,
                    )
                else:
                    recent_steps = (
                        0 if same_step_data_required else int(sample_last_n_steps)
                    )
                    trainable_data = self.data_buffer.get_data_from_last_n_steps(
                        recent_steps
                    )
                    effective_min_sample_step = max(0, current_step - recent_steps)
                    effective_max_sample_step = current_step
            else:
                trainable_data = self._filter_training_data_by_step(
                    self.collected_data,
                    current_step=current_step,
                    min_sample_step=min_sample_step,
                    max_sample_step=max_sample_step,
                )
                effective_min_sample_step = (
                    current_step if min_sample_step is None else min_sample_step
                )
                effective_max_sample_step = (
                    current_step if max_sample_step is None else max_sample_step
                )
            selected_target_version = getattr(self, "_target_lm_head_weight_step", None)
            if self._sync_sgl_uses_single_head():
                # Sync plans against the head that will be exported for this step.
                # The sampler checks the revision actually applied after activation.
                selected_target_version = current_step
                trainable_data = self._filter_samples_for_head(
                    trainable_data, selected_target_version
                )
            elif getattr(self, "dspark_history_window", 0):
                trainable_data = self._filter_dspark_history_samples(trainable_data)
        elif self.use_data_buffer and buffer_data:
            requested_target_version = (
                None if target_version is None else int(target_version)
            )
            recent_steps = 0 if same_step_data_required else int(sample_last_n_steps)
            # A quota cycle pins one target version until its optimizer-step
            # target is complete. Do not age that retained replay session out
            # through sample_last_n_steps while it is still being repaid.
            recent_data = (
                self.data_buffer.get_available_data(
                    target_version=requested_target_version
                )
                if requested_target_version is not None
                else self.data_buffer.get_data_from_last_n_steps(recent_steps)
            )
            target_versions = [
                int(item.get("target_version", item.get("step", current_step)))
                for item in recent_data
            ]
            if getattr(self, "_bubble_time_enabled", False) and not use_logits:
                cached_versions = set(self._target_lm_head_snapshots)
                target_versions = [
                    version for version in target_versions if version in cached_versions
                ]
            selected_target_version = (
                requested_target_version
                if requested_target_version in target_versions
                else (
                    max(target_versions)
                    if target_versions and target_version is None
                    else None
                )
            )
            trainable_data = [
                item
                for item in recent_data
                if selected_target_version is not None
                and int(item.get("target_version", item.get("step", current_step)))
                == selected_target_version
            ]
        else:
            requested_target_version = (
                None if target_version is None else int(target_version)
            )
            selected_target_version = (
                current_step
                if current_step_data
                and (
                    requested_target_version is None
                    or requested_target_version == current_step
                )
                else None
            )
            trainable_data = (
                current_step_data if selected_target_version is not None else []
            )

        if getattr(self, "_rollout_versioned_heads", False):
            selected_head = (
                self._target_lm_head_snapshots.get(selected_target_version, {})
                if selected_target_version is not None
                else {}
            )
            source_version = selected_head.get("source_target_version")
            trainable_data = [
                item
                for item in trainable_data
                if source_version is not None
                and item.get("hidden_source") == "vllm_rollout"
                and item.get("source_target_version") == source_version
            ]
            if not trainable_data:
                selected_target_version = None

        trainable_data = self._filter_opd_training_data(
            trainable_data, record_counts=False
        )
        batch_size = max(int(self.batch_size), 1)
        trainable_samples = len(trainable_data)
        full_batches, remainder = divmod(trainable_samples, batch_size)
        partial_batch_available = remainder > 0
        trainable_batches = full_batches
        if partial_batch_available and not require_full_batch:
            trainable_batches += 1

        sample_steps = [
            int(item.get("step", current_step))
            for item in trainable_data
            if item is not None
        ]
        data_version = max(sample_steps, default=None)
        if not bubble and getattr(self, "_ascend_rollout_windows", False):
            # Odd-step collection and even-step top-ups feed the same update.
            # The buffer version still identifies each worker's exact snapshot.
            collection_step = max(
                (
                    int(item["global_step"])
                    if item.get("global_step") is not None
                    else int(item.get("step", current_step))
                    for item in trainable_data
                ),
                default=None,
            )
            if collection_step is not None:
                data_version = collection_step + collection_step % 2
        trainable_valid_tokens = 0
        for item in trainable_data:
            loss_tokens = item.get("loss_tokens")
            if loss_tokens is not None:
                trainable_valid_tokens += max(int(loss_tokens), 0)
                continue
            loss_mask = item.get("loss_mask")
            if torch.is_tensor(loss_mask):
                loss_mask = cast(Any, loss_mask)
                trainable_valid_tokens += max(
                    int(loss_mask.detach().float().sum().item()), 0
                )
        return {
            "current_step": current_step,
            "current_step_samples": len(current_step_data),
            "buffer_samples": len(buffer_data),
            "trainable_samples": trainable_samples,
            "trainable_batches": trainable_batches,
            "batch_size_per_gpu": batch_size,
            "partial_batch_available": partial_batch_available,
            "oldest_sample_step": min(sample_steps) if sample_steps else None,
            "newest_sample_step": max(sample_steps) if sample_steps else None,
            "same_step_data_required": same_step_data_required,
            "target_version": selected_target_version,
            "buffer_version": self.buffer_version,
            "data_version": data_version,
            "trainable_valid_tokens": trainable_valid_tokens,
            "min_sample_step": (min(sample_steps) if sample_steps else None)
            if bubble
            else effective_min_sample_step,
            "max_sample_step": (max(sample_steps) if sample_steps else None)
            if bubble
            else effective_max_sample_step,
        }

    def _mark_buffer_changed(self) -> None:
        self.buffer_version += 1

    def get_training_data_stats(self) -> dict[str, Any]:
        """Describe the sample pool used by the next online training trigger."""
        sample_last_n_steps = int(
            self.config.rollout.drafter.training.get("sample_last_n_steps", 2)
        )
        if self.use_data_buffer:
            all_items = self.data_buffer.get_all_data()
            eligible_items = self.data_buffer.get_data_from_last_n_steps(
                sample_last_n_steps
            )
        else:
            all_items = list(self.collected_data)
            eligible_items = [
                item
                for item in all_items
                if int(item.get("step", self.current_rl_step))
                == int(self.current_rl_step)
            ]

        # Mirror get_training_data_status(): when the DSpark history window is
        # active, samples whose teacher-head snapshot is gone are not trainable,
        # and reporting them here would disagree with scheduler decisions.
        if getattr(self, "dspark_history_window", 0):
            eligible_items = self._filter_dspark_history_samples(eligible_items)
        eligible_items = self._filter_opd_training_data(
            eligible_items, record_counts=False
        )
        step_counts: dict[int, int] = {}
        for item in eligible_items:
            source_step = int(item.get("step", self.current_rl_step))
            step_counts[source_step] = step_counts.get(source_step, 0) + 1

        return {
            "buffer_total": len(all_items),
            "eligible_samples": len(eligible_items),
            "eligible_step_counts": step_counts,
            "sample_last_n_steps": sample_last_n_steps,
            "batch_size": int(self.batch_size),
        }

    def add_feature_sample(self, sample: DraftFeatureSample | dict[str, Any]) -> None:
        """Append a normalized standalone sample to the in-memory training buffer."""
        if isinstance(sample, DraftFeatureSample):
            item = sample.to_training_item()
        elif isinstance(sample, dict):
            item = DraftFeatureSample.from_dict(sample, strict=False).to_training_item()
        else:
            raise TypeError(f"Unsupported draft feature sample type: {type(sample)!r}")
        item["step"] = int(
            item.get("step", self.current_rl_step) or self.current_rl_step
        )
        item["target_version"] = int(item.get("target_version", item["step"]))
        if self.use_data_buffer:
            self.data_buffer.add_batch(item)
        else:
            self.collected_data.append(item)
        self._mark_buffer_changed()

    def prepare_training_batch_from_samples(
        self,
        samples: list[DraftFeatureSample | dict[str, Any]],
        *,
        step: Optional[int] = None,
    ) -> Optional[dict[str, torch.Tensor]]:
        """Prepare a training batch directly from standalone feature samples."""
        current_step = int(self.current_rl_step if step is None else step)
        previous_collected_data = self.collected_data
        previous_current_step = self.current_rl_step
        previous_use_data_buffer = self.use_data_buffer
        previous_reservation_id = getattr(self, "_active_training_reservation_id", None)
        previous_target_version = getattr(self, "_active_training_target_version", None)
        previous_prepared_items = getattr(self, "_last_prepared_training_items", [])
        maxlen = max(
            len(samples),
            int(self.config.rollout.drafter.training.get("current_max_samples", 2000)),
        )
        self.collected_data = deque(maxlen=maxlen)
        self.current_rl_step = current_step
        self.use_data_buffer = False
        self._active_training_reservation_id = None
        self._active_training_target_version = None
        try:
            for sample in samples:
                if isinstance(sample, DraftFeatureSample):
                    item = sample.to_training_item()
                elif isinstance(sample, dict):
                    item = DraftFeatureSample.from_dict(
                        sample, strict=False
                    ).to_training_item()
                else:
                    raise TypeError(
                        f"Unsupported draft feature sample type: {type(sample)!r}"
                    )
                item["step"] = current_step
                self.collected_data.append(item)
            with self._ulysses_group_context():
                return self._prepare_training_batch()
        finally:
            self.collected_data = previous_collected_data
            self.current_rl_step = previous_current_step
            self.use_data_buffer = previous_use_data_buffer
            self._active_training_reservation_id = previous_reservation_id
            self._active_training_target_version = previous_target_version
            self._last_prepared_training_items = previous_prepared_items

    async def training_specopd_group(self, group):
        """Consume exactly the CPU plan acknowledged by every training rank."""
        from verl_speco.backends.specopd_forward import (
            prepare_specopd_training_batches,
            partition_specopd_samples,
        )
        from verl_speco.integration.specopd_collectives import (
            warm_specopd_training_collectives,
        )

        step, _, feature_indices = group.key
        spec, group_sizes = group.spec, group.group_sizes
        warm_specopd_training_collectives(self, step=step)
        if group.positions < spec.min_scored_positions_per_update:
            return False
        self._specopd_group_metrics = {}
        activation_started = time.perf_counter()
        if not await self.activate_training_model():
            raise RuntimeError("SpecOPD drafter activation failed")
        self._specopd_group_metrics["timing_s/specopd_activation"] = (
            time.perf_counter() - activation_started
        )
        wrapper = self.model.module if hasattr(self.model, "module") else self.model
        layers = wrapper.draft_model.num_context_layers
        if len(feature_indices) != layers:
            raise ValueError(
                "SpecOPD auxiliary layer count differs from drafter checkpoint"
            )
        if float(getattr(wrapper.draft_model.config, "attention_dropout", 0.0)) != 0:
            raise ValueError(
                "SpecOPD fixed-history probability reconstruction requires zero draft dropout"
            )
        prepare_started = time.perf_counter()
        dp_rank = self._get_dp_local_rank()
        dp_size = self._get_dp_world_size()
        selected, real_slots = partition_specopd_samples(
            group.samples, dp_rank, dp_size
        )
        batches, cache_bytes = prepare_specopd_training_batches(
            selected,
            self.runtime_device,
            cache_bytes=spec.training_input_cache_mib * 1024**2,
            group_sizes=group_sizes,
            real_slots=real_slots,
        )
        self._specopd_group_metrics.update(
            {
                "timing_s/specopd_prepare": time.perf_counter() - prepare_started,
                "specopd/prepared_batches": len(batches),
                "specopd/train_microbatch_trajectories": max(group_sizes),
                "specopd/train_dp_size": dp_size,
                "specopd/input_cache_bytes": cache_bytes,
            }
        )
        optimizer_before = self.optimizer_steps_total
        train_started = time.perf_counter()
        batch_options = spec.batch_options
        for _ in range(spec.optimizer_updates_per_collection):
            for index, prepared in enumerate(batches):
                batch = {
                    key: value.to(self.runtime_device)
                    if torch.is_tensor(value)
                    else value
                    for key, value in prepared.items()
                }
                batch.update(batch_options)
                with torch.enable_grad():
                    ok = await self._training_step_on_batch(
                        batch,
                        step,
                        accumulation_steps=len(batches),
                        accumulation_index=index,
                    )
                # Backward has consumed this microbatch. Release uncached device
                # inputs before staging the next one, rather than retaining both
                # input sets while the next dict comprehension evaluates .to().
                del batch
                if not ok:
                    self.optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "SpecOPD update failed; this group must not be replayed"
                    )
        self._specopd_group_metrics["timing_s/specopd_train_loop"] = (
            time.perf_counter() - train_started
        )
        if (
            self.optimizer_steps_total
            != optimizer_before + spec.optimizer_updates_per_collection
        ):
            raise RuntimeError(
                "SpecOPD group optimizer update count differs from its configuration"
            )
        snapshot_started = time.perf_counter()
        self.prepare_model_state_dict_for_publish(step)
        self._specopd_group_metrics["timing_s/specopd_snapshot"] = (
            time.perf_counter() - snapshot_started
        )
        # Drop fixed input device tensors before the worker offloads its model.
        del batches, prepared
        return True

    async def training_step_from_batch(
        self,
        batch: dict[str, torch.Tensor],
        step: int,
        *,
        raise_on_error: bool = False,
        accumulation_steps: int = 1,
        accumulation_index: int = 0,
    ) -> bool:
        """Execute a standalone batch, optionally as part of one optimizer step."""
        self.last_standalone_training_error = None
        try:
            if (
                type(accumulation_steps) is not int
                or accumulation_steps < 1
                or type(accumulation_index) is not int
                or not 0 <= accumulation_index < accumulation_steps
            ):
                raise ValueError("Invalid standalone accumulation index or count")
            if batch.get("hidden_source") == "standalone_vllm_reference":
                if batch.get("_speco_reference_staged") is True:
                    batch = dict(batch)
                    del batch["_speco_reference_staged"]
                else:
                    batch = self._stage_standalone_cpu_batch(batch)
            with torch.enable_grad():
                if accumulation_steps == 1:
                    result = await self._training_step_on_batch(batch, step)
                else:
                    result = await self._training_step_on_batch(
                        batch,
                        step,
                        accumulation_steps=accumulation_steps,
                        accumulation_index=accumulation_index,
                    )
                if not result:
                    logger.warning(
                        f"[DrafterTrainer rank {getattr(self, 'rank', -1)}] "
                        f"training_step_from_batch returned False at step {step} "
                        f"(keys={sorted(batch.keys())[:8]})"
                    )
                return result
        except Exception as e:  # noqa: BLE001
            self.last_standalone_training_error = e
            logger.exception(f"Standalone training step {step} failed with error: {e}")
            if raise_on_error:
                raise
            return False

    def _stage_standalone_cpu_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Transfer prepared CPU data only; each algorithm owns its target norm."""
        training = self.config.rollout.drafter.training
        if training.get("mode") != "offline" or training.get("feature_store", {}).get(
            "type"
        ) not in {"tq", "ray_reference"}:
            raise ValueError(
                "File batches require standalone offline file-reference training"
            )
        result = {
            key: value.to(self.runtime_device, non_blocking=True)
            if torch.is_tensor(value)
            else value
            for key, value in batch.items()
        }
        # Raw targets must reach the algorithm unchanged. Sanitize them only
        # after that model applies its own verifier norm.
        targets = {}
        if result.get("last_hidden_state_norm") == "raw_target_residual":
            for key in ("last_hidden_states", "target_last_hidden_states"):
                if key in result:
                    targets[key] = result.pop(key)
        result = self._sanitize_training_batch(result)
        result.update(targets)
        return result

    async def training_step(
        self,
        step: int,
        *,
        min_sample_step: Optional[int] = None,
        max_sample_step: Optional[int] = None,
    ) -> bool:
        self._sampling_accumulation_steps = 1
        self._sampling_micro_index = 0
        self.last_training_error = None
        try:
            with torch.enable_grad():
                if getattr(self, "dspark_history_window", 0):
                    return await self._train_dspark_history_step(
                        step, min_sample_step, max_sample_step
                    )
                return await self._training_step_impl(
                    step,
                    min_sample_step=min_sample_step,
                    max_sample_step=max_sample_step,
                )
        except Exception as e:  # noqa: BLE001
            self.last_training_error = {
                "type": type(e).__name__,
                "message": str(e),
                "step": step,
            }
            logger.exception(f"Training step {step} failed with error: {e}")
            return False

    def _dspark_history_collective(self, value: int, op) -> int:
        if not dist.is_initialized() or self._full_training_world_size() <= 1:
            return value
        status = torch.tensor(value, device=self.runtime_device, dtype=torch.int32)
        dist.all_reduce(status, op=op, group=self._full_training_group())
        return int(status.item())

    def _require_dspark_history_ready(self, error, phase: str) -> None:
        if error is not None:
            logger.error(
                "[DSpark history] phase=%s rank=%s failed before readiness reduction",
                phase,
                self.rank,
                exc_info=(type(error), error, error.__traceback__),
            )
        failed = self._dspark_history_collective(
            int(error is not None), dist.ReduceOp.MAX
        )
        if failed:
            if error is not None:
                raise error
            raise RuntimeError(f"DSpark history {phase} failed on another rank")

    def _filter_dspark_history_samples(
        self, samples: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return [
            item
            for item in samples
            if item.get("target_version") in self._target_lm_head_snapshots
        ]

    async def _train_dspark_history_step(
        self, step: int, min_sample_step: int | None, max_sample_step: int | None
    ) -> bool:
        min_step = max(step - self.dspark_history_window, min_sample_step or 0)
        candidates = self._filter_training_data_by_step(
            self.data_buffer.get_available_data(),
            current_step=step,
            min_sample_step=min_step,
            max_sample_step=step if max_sample_step is None else max_sample_step,
        )
        groups: dict[int, list[dict[str, Any]]] = {}
        error = None
        try:
            eligible = self._filter_dspark_history_samples(candidates)
            self._dspark_history_samples_without_head += len(candidates) - len(eligible)
            eligible = self._filter_opd_training_data(eligible)
            selected = (
                self._sample_training_items(
                    eligible,
                    self.batch_size,
                    random.Random((step << 16) + int(self.training_steps)),
                )
                if eligible
                else []
            )
            self._dspark_history_selected_samples += len(selected)
            for item in selected:
                groups.setdefault(item["target_version"], []).append(item)
        except Exception as exc:
            error = exc
        self._require_dspark_history_ready(error, "teacher preflight")
        if not self._dspark_history_collective(int(bool(groups)), dist.ReduceOp.MIN):
            return False
        ordered_groups = sorted(groups.items())
        micro_batches = self._dspark_history_collective(
            len(ordered_groups), dist.ReduceOp.MAX
        )
        self._dspark_training_versions = set(groups)
        sample_ids: list[str] = []
        self.optimizer.zero_grad(set_to_none=True)
        try:
            for index in range(micro_batches):
                padding = index >= len(ordered_groups)
                version, items = ordered_groups[0 if padding else index]
                batch = None
                error = None
                try:
                    started = time.perf_counter()
                    self.select_target_lm_head_version(version)
                    self._apply_pending_target_lm_head_weight()
                    if self._applied_target_lm_head_weight_step != version:
                        raise DSparkHistoryVersionError(
                            f"DSpark history cannot apply teacher head version {version}"
                        )
                    self.record_training_timing(
                        "timing_s/drafter_history_head_switch",
                        time.perf_counter() - started,
                    )
                    started = time.perf_counter()
                    batch = self._prepare_training_batch(
                        selected_items=items[:1] if padding else items
                    )
                    if batch is None:
                        raise ValueError(
                            f"DSpark history preprocessing produced no batch for version {version}"
                        )
                    self.record_training_timing(
                        "timing_s/drafter_prepare_batch", time.perf_counter() - started
                    )
                except Exception as exc:
                    error = exc
                self._require_dspark_history_ready(error, "batch preparation")
                assert batch is not None
                if not padding:
                    self._dspark_history_prepared_samples += int(
                        batch.get("_speco_sample_count", 0)
                    )
                if not await self._training_step_on_batch(
                    batch,
                    step,
                    accumulation_steps=micro_batches,
                    accumulation_index=index,
                    history_sample_ids=sample_ids,
                    padding_batch=padding,
                ):
                    return False
                del batch
            self._dspark_history_micro_batches += len(ordered_groups)
            return True
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self._last_prepared_training_items = []
            self._dspark_training_versions.clear()
            self._prune_dspark_history_heads()

    async def training_accumulation_step(
        self,
        step: int,
        accumulation_steps: int,
        can_start_micro_batch: Callable[[int], bool] | None = None,
        *,
        min_sample_step: Optional[int] = None,
        max_sample_step: Optional[int] = None,
    ) -> bool:
        """Execute one Bubble optimizer step from reserved micro-batches."""

        self.last_training_error = None
        accumulation_steps = max(int(accumulation_steps), 1)
        self._sampling_accumulation_steps = accumulation_steps
        self._sampling_micro_index = 0
        if accumulation_steps == 1:
            return await self.training_step(
                step, min_sample_step=min_sample_step, max_sample_step=max_sample_step
            )
        batch_items: list[list[dict[str, Any]]] = []
        self._active_accumulation_item_ids: set[int] = set()
        self.optimizer.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                for micro_index in range(accumulation_steps):
                    if can_start_micro_batch is not None and not can_start_micro_batch(
                        micro_index
                    ):
                        self.optimizer.zero_grad(set_to_none=True)
                        self._last_prepared_training_items = []
                        return False
                    self._sampling_micro_index = micro_index
                    # Only this micro-batch resides on device. Replay sampling
                    # has its own deterministic RNG/cursor, independent of forward.
                    from verl_speco.trainer.performance_diagnostics import (
                        training_stage_clock,
                    )

                    prepare_started = training_stage_clock(self)
                    batch = self._prepare_training_batch_for_step(
                        min_sample_step=min_sample_step, max_sample_step=max_sample_step
                    )
                    self.record_training_timing(
                        "timing_s/drafter_prepare_batch",
                        training_stage_clock(self) - prepare_started,
                    )
                    if batch is None:
                        self.optimizer.zero_grad(set_to_none=True)
                        self._last_prepared_training_items = []
                        return False
                    items = list(self._last_prepared_training_items)
                    batch_items.append(items)
                    self._active_accumulation_item_ids.update(
                        id(item) for item in items
                    )
                    try:
                        if not await self._training_step_on_batch(
                            batch,
                            step,
                            accumulation_steps=accumulation_steps,
                            accumulation_index=micro_index,
                        ):
                            self.optimizer.zero_grad(set_to_none=True)
                            self._last_prepared_training_items = []
                            return False
                    finally:
                        del batch
        except Exception as e:  # noqa: BLE001
            self.last_training_error = {
                "type": type(e).__name__,
                "message": str(e),
                "step": step,
            }
            self.optimizer.zero_grad(set_to_none=True)
            self._last_prepared_training_items = []
            logger.exception(f"Accumulated training step {step} failed with error: {e}")
            return False
        finally:
            self._active_accumulation_item_ids = set()

        self._consume_training_items([item for items in batch_items for item in items])
        self._last_prepared_training_items = []
        return True

    @contextmanager
    def _ulysses_group_context(self):
        sp_group = self._get_sp_group()
        if not self.use_ulysses_sp or sp_group is None:
            with nullcontext():
                yield
            return

        prev_group = get_ulysses_sequence_parallel_group()
        set_ulysses_sequence_parallel_group(sp_group)
        try:
            yield
        finally:
            set_ulysses_sequence_parallel_group(prev_group)

    async def _training_step_impl(
        self,
        step: int,
        *,
        min_sample_step: Optional[int] = None,
        max_sample_step: Optional[int] = None,
    ) -> bool:
        """Execute a single training step."""
        if not self.model:
            logger.debug("No model available for training")
            return False

        # Skip training only when no hidden-state collection path is enabled.
        training_cfg = self.config.rollout.drafter.training
        collect_hidden_states_from_sgl = bool(
            training_cfg.get("collect_hidden_states_from_sgl", False)
        )
        collect_hidden_states_from_old_logprob = bool(
            training_cfg.get("collect_hidden_states_from_old_logprob", False)
        )
        if not (
            collect_hidden_states_from_sgl
            or collect_hidden_states_from_old_logprob
            or training_cfg.get("collect_hidden_states_from_vllm", False)
        ):
            logger.debug(
                f"[DrafterTrainer rank {self.rank}] Skipping training step {step} "
                "because hidden-state collection is disabled"
            )
            return False

        from verl_speco.trainer.performance_diagnostics import training_stage_clock

        prepare_ts = training_stage_clock(self)
        bubble = getattr(self, "_bubble_time_enabled", False)
        if bubble:
            batch = self._prepare_training_batch_for_step(
                min_sample_step=min_sample_step, max_sample_step=max_sample_step
            )
        else:
            # Keep Sync's original timing boundary: readiness is not part of
            # batch preparation, and no Bubble control helper is involved.
            batch = self.prepare_training_batch(
                min_sample_step=min_sample_step, max_sample_step=max_sample_step
            )
        self.record_training_timing(
            "timing_s/drafter_prepare_batch", training_stage_clock(self) - prepare_ts
        )
        if not bubble and not self._sync_batch_readiness(batch is not None):
            return False
        if batch is None:
            logger.debug(
                f"[DrafterTrainer rank {self.rank}] Not enough data at step {step} "
                f"(have={len(self.collected_data)} need>={self.batch_size})"
            )
            return False

        step_ok = await self._training_step_on_batch(batch, step)
        if step_ok:
            self._consume_last_training_batch()
        return step_ok

    def _reduce_loss_metrics(
        self,
        l_v: torch.Tensor,
        l_p: torch.Tensor,
        l_n: torch.Tensor,
        *,
        check_grad_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """All-reduce detached loss/token sums across the SP/DP groups.

        Returns the global sums plus the number of ranks that participated in
        the reduction. The all-reduce is detached, so the caller must scale its
        local loss by that world size to cancel FSDP's gradient averaging over
        the same ranks.
        """
        values = [l_v.detach(), l_p.detach(), l_n.detach()]
        if check_grad_graph:
            values.append(
                l_n.detach().new_tensor(
                    float(not (l_v.requires_grad or l_p.requires_grad))
                )
            )
        metrics, world_size = self._reduce_loss_statistics(torch.stack(values))
        if check_grad_graph:
            self._standalone_missing_grad_graph = bool(metrics[3].item())
        return metrics[0], metrics[1], metrics[2], world_size

    def _reduce_loss_statistics(
        self, metrics: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """Sum an already-detached statistics vector without changing its dtype."""
        reduce_world_size = 1
        sp_group = self._get_sp_group()
        dp_group = self._get_dp_group()
        if sp_group is not None and self._get_sp_world_size() > 1:
            dist.all_reduce(metrics, group=sp_group)
            reduce_world_size *= self._get_sp_world_size()
            if dp_group is not None and self._get_dp_world_size() > 1:
                dist.all_reduce(metrics, group=dp_group)
                reduce_world_size *= self._get_dp_world_size()
        elif dp_group is not None and self._get_dp_world_size() > 1:
            dist.all_reduce(metrics, group=dp_group)
            reduce_world_size *= self._get_dp_world_size()
        elif (
            self.training_device_mesh is not None
            and self.training_device_mesh.size() > 1
        ):
            dist.all_reduce(metrics, group=self.training_device_mesh.get_group())
            reduce_world_size *= self.training_device_mesh.size()
        return metrics, reduce_world_size

    def _normalize_lattice_loss(
        self, loss_sum: torch.Tensor, token_count: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        statistics, _ = self._reduce_loss_statistics(
            torch.stack((loss_sum.detach(), token_count.detach()))
        )
        global_sum, global_count = statistics.unbind()
        denominator = global_count.clamp_min(1.0)
        return loss_sum / denominator, global_sum / denominator

    def _clip_training_grad_norm(self):
        if (
            getattr(self, "_bubble_time_enabled", False)
            or getattr(self, "_standalone_validate_grad_graph", False)
        ) and isinstance(self.model, FSDP):
            # Original-parameter FSDP1 gradients are local shards. All writer
            # ranks must clip against the same full-model norm, not each shard.
            return self.model.clip_grad_norm_(max_norm=1.0)
        return torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

    async def _training_step_on_batch(
        self,
        batch: dict[str, torch.Tensor],
        step: int,
        *,
        accumulation_steps: int = 1,
        accumulation_index: int = 0,
        history_sample_ids: list[str] | None = None,
        padding_batch: bool = False,
    ) -> bool:
        history = history_sample_ids is not None
        self.model.train()
        accumulation_steps = max(int(accumulation_steps), 1)
        accumulation_index = max(int(accumulation_index), 0)
        if (
            getattr(self.backend, "model_type", None) == "lilicorr"
            and accumulation_steps != 1
        ):
            raise ValueError("LiLiCorr requires one optimizer step per scheduled batch")
        allow_zero_accumulation = batch.get("_speco_allow_zero_accumulation") is True
        if accumulation_index == 0:
            self.optimizer.zero_grad(set_to_none=True)
            self._current_accumulation_valid_tokens = 0.0
            self._current_accumulation_vloss_sum = 0.0
            self._current_accumulation_ploss_sum = 0.0
            if history and self._is_checkpoint_leader():
                self._history_optimizer_metric_start = self._training_metric_sums.copy()
        sample_count = int(batch.get("_speco_sample_count", 0) or 0)

        # Forward pass.
        from verl_speco.trainer.performance_diagnostics import training_stage_clock

        forward_ts = training_stage_clock(self)
        loss_dict = None
        error = None
        try:
            with self._ulysses_group_context():
                with torch.amp.autocast(device_type=device_name, dtype=torch.bfloat16):
                    pad_size = int(
                        batch.get(
                            "_speco_pad_size", getattr(self, "_current_pad_size", 0)
                        )
                        or 0
                    )
                    loss_batch = {
                        key: value
                        for key, value in batch.items()
                        if not key.startswith("_speco_")
                    }
                    if history and not padding_batch:
                        loss_batch["capture_sample_coverage"] = True
                    loss_dict = self.backend.compute_loss(
                        self.model, loss_batch, pad_size
                    )
            l_v = loss_dict["total_local_vloss"]
            l_p = loss_dict["total_local_ploss"]
            l_n = loss_dict["local_num_tokens"]
            if padding_batch:
                # Keep the backward graph on ranks with fewer teacher revisions.
                l_v, l_p, l_n = l_v * 0, l_p * 0, l_n * 0
            elif history_sample_ids is not None and float(l_n.detach().item()) > 0:
                ids = batch.get("_speco_sample_ids", ())
                indices = loss_dict["active_sample_indices"].tolist()
                if any(index < 0 or index >= len(ids) for index in indices):
                    raise IndexError(
                        "DSpark history sample coverage index out of range"
                    )
                history_sample_ids.extend(ids[index] for index in indices)
            if history:
                # Use a fixed schema so padding and real ranks reduce the same
                # tensors. Padding contributes neither hits nor denominators.
                diagnostics = loss_dict.get("diagnostics", {})
                zero = l_n.detach().new_zeros(())
                history_accuracy = {
                    "diagnostics": {
                        name: zero if padding_batch else diagnostics.get(name, zero)
                        for name in (
                            "correct_count",
                            "eval_token_count",
                            "top1_correct_count",
                            "top5_correct_count",
                            "quality_token_count",
                        )
                    }
                }
        except Exception as exc:
            if not history:
                raise
            error = exc
        if history:
            self._require_dspark_history_ready(error, "forward")
        assert loss_dict is not None
        step_accuracy: dict[str, Any] = {}
        if history:
            step_accuracy = self._record_dflash_training_metrics(history_accuracy) or {}
        elif not getattr(self, "combine_standalone_metrics", False):
            step_accuracy = self._record_dflash_training_metrics(loss_dict) or {}
        self.record_training_timing(
            "timing_s/drafter_forward_loss", training_stage_clock(self) - forward_ts
        )

        # Reduce scalar loss statistics once across SP/DP groups.
        reduce_ts = training_stage_clock(self)
        graph_options = (
            {"check_grad_graph": True}
            if getattr(self, "_standalone_validate_grad_graph", False)
            else {}
        )
        if getattr(self, "combine_standalone_metrics", False):
            statistics = self._reduce_standalone_step_statistics(
                loss_dict, **graph_options
            )
            step_accuracy = getattr(self, "_last_step_metrics", None) or {}
        else:
            statistics = self._reduce_loss_metrics(l_v, l_p, l_n, **graph_options)
        global_vloss, global_ploss, global_tokens, reduce_world_size = statistics
        self.record_training_timing(
            "timing_s/drafter_reduce_loss", training_stage_clock(self) - reduce_ts
        )

        if (
            getattr(self, "_standalone_validate_grad_graph", False)
            and getattr(self, "_standalone_missing_grad_graph", False)
            and (
                float(global_tokens.detach().float().item()) > 0
                or (accumulation_steps > 1 and allow_zero_accumulation)
            )
        ):
            raise RuntimeError(
                "A standalone rank has no loss gradient graph while the distributed "
                "batch requires backward; refusing distributed backward"
            )
        token_weight = float(global_tokens.detach().float().item())
        if (
            not history
            and token_weight <= 0
            and (accumulation_steps == 1 or not allow_zero_accumulation)
        ):
            logger.warning(
                f"[DrafterTrainer rank {self.rank}] Step {self.training_steps + 1}: "
                "no finite drafter target tokens, skipping optimizer step "
                f"(local_num_tokens={float(l_n.detach().float().item()) if torch.is_tensor(l_n) else l_n}, "
                f"local_vloss={float(l_v.detach().float().item()) if torch.is_tensor(l_v) else l_v}, "
                f"local_ploss={float(l_p.detach().float().item()) if torch.is_tensor(l_p) else l_p})"
            )
            return False
        self._current_accumulation_valid_tokens += token_weight
        self._current_accumulation_vloss_sum += float(
            global_vloss.detach().float().item()
        )
        self._current_accumulation_ploss_sum += float(
            global_ploss.detach().float().item()
        )

        denom = global_tokens.clamp(min=1e-6 if history else 1.0)
        vloss = global_vloss / denom
        ploss = global_ploss / denom

        # Global token-mean loss, identical on every rank; used for guards and logging.
        loss = loss_dict["v_weight"] * vloss + loss_dict["p_weight"] * ploss
        local_lattice_loss = None
        if "lattice_loss_sum" in loss_dict:
            local_lattice_loss, global_lattice_loss = self._normalize_lattice_loss(
                loss_dict["lattice_loss_sum"], loss_dict["lattice_token_count"]
            )
            loss = loss + global_lattice_loss
        if not torch.isfinite(loss):
            logger.error(
                f"Step {self.training_steps + 1}: non-finite drafter loss, "
                f"loss={float(loss.detach().float().item())}, "
                f"vloss={float(vloss.detach().float().item())}, "
                f"ploss={float(ploss.detach().float().item())}, "
                f"tokens={float(global_tokens.detach().float().item())}"
            )
            if history:
                raise FloatingPointError("DSpark history loss is non-finite")
            return False

        if (
            not history
            and self.backend.model_type
            in {
                "eagle3",
                "dflash",
                "dspark",
                "dsv4_dspark",
                "dflash2",
                "lilicorr",
            }
            and getattr(self.backend, "enable_standalone_training_metrics", False)
        ):
            # Log the actual globally reduced optimization objective, including
            # the backend's CE/L1 weights and token normalization.
            loss_key = f"{self.backend.model_type}/loss"
            self._training_metric_sums[loss_key] = self._training_metric_sums.get(
                loss_key, 0.0
            ) + float(loss.detach().float().item())

        # Backward on this rank's local loss sums: the metric all-reduce above is
        # outside the autograd graph, so each rank's backward carries only its own
        # contribution, and FSDP then averages gradients across the same
        # `reduce_world_size` ranks. Scaling by `reduce_world_size` cancels that
        # mean. A single
        # micro-batch divides here; accumulated loss-sum gradients divide once
        # by the combined valid-token count immediately before optimizer.step.
        local_loss_sum = loss_dict["v_weight"] * l_v + loss_dict["p_weight"] * l_p
        # DSpark already normalizes its component losses before producing the
        # rank-local objective. Preserve that objective and weight it by the
        # same CE token mass used by its ordinary single-version reduction.
        local_loss = local_loss_sum * float(reduce_world_size)
        if accumulation_steps == 1:
            local_loss = local_loss / denom
        if local_lattice_loss is not None:
            local_loss = local_loss + local_lattice_loss * float(reduce_world_size)
        backward_ts = training_stage_clock(self)
        local_loss.backward()
        if self._is_ep_active():
            # EP keeps each rank's experts local; non-expert params are
            # replicated and need a manual gradient all-reduce.
            self._sync_non_expert_grads()
            # Rank-local expert grads are never averaged, so they still carry
            # the ``reduce_world_size`` loss-scaling factor that replicated
            # params cancel through their gradient mean. Rescale them before
            # clipping so expert and shared gradients follow the same global
            # objective.
            self._scale_ep_expert_grads(1.0 / float(reduce_world_size))
        self.record_training_timing(
            "timing_s/drafter_backward", training_stage_clock(self) - backward_ts
        )

        # 更新权重
        if accumulation_index + 1 < accumulation_steps:
            return True

        optimizer_ts = training_stage_clock(self)
        if self._current_accumulation_valid_tokens <= 0:
            self.optimizer.zero_grad(set_to_none=True)
            logger.debug(
                "No finite drafter target tokens in the accumulated batch; skipping optimizer step"
            )
            return False
        if accumulation_steps > 1:
            accumulation_denom = float(
                self._current_accumulation_valid_tokens
                if history
                else max(self._current_accumulation_valid_tokens, 1)
            )
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(accumulation_denom)
        if self._is_ep_active():
            # Mixed DTensor placements / rank-local expert grads: use the
            # replication-corrected global norm so every rank clips identically.
            # In the EP+DDP mode the non-expert grads are plain tensors that
            # sync_non_expert_grads has already world-averaged -- count each
            # replicated contribution once instead of once per rank.
            ep_ddp_world_size = int(getattr(self, "_ep_ddp_world_size", 0) or 0)
            grad_norm = _clip_dtensor_grad_norm_(
                self.model.parameters(),
                max_norm=1.0,
                disjoint_plain_param_ids=getattr(self, "_ep_expert_param_ids", None),
                replicated_world_size=(
                    ep_ddp_world_size if ep_ddp_world_size > 1 else 1
                ),
            )
        else:
            grad_norm = self._clip_training_grad_norm()
        finite_grad_norm = bool(torch.isfinite(grad_norm))
        if history:
            finite_grad_norm = bool(
                self._dspark_history_collective(
                    int(finite_grad_norm), dist.ReduceOp.MIN
                )
            )
        if not finite_grad_norm:
            logger.error(
                f"Step {self.training_steps + 1}: non-finite drafter grad norm, "
                f"grad_norm={float(grad_norm.detach().float().item())}"
            )
            self.optimizer.zero_grad(set_to_none=True)
            if history:
                raise FloatingPointError("DSpark history gradient norm is non-finite")
            return False
        current_lr = float(self.optimizer.param_groups[0]["lr"])
        self.optimizer.step()
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        self.optimizer_steps_total += 1
        self._last_optimizer_valid_tokens = int(self._current_accumulation_valid_tokens)
        self.optimizer.zero_grad(set_to_none=True)
        self.record_training_timing(
            "timing_s/drafter_optimizer", training_stage_clock(self) - optimizer_ts
        )

        self.training_steps += 1
        successful_sample_ids = batch.get("_speco_sample_ids", ())
        if history_sample_ids is not None:
            successful_sample_ids = history_sample_ids
            sample_count = len(history_sample_ids)
            total_tokens = self._current_accumulation_valid_tokens
            ploss = self._current_accumulation_ploss_sum / total_tokens
            vloss = self._current_accumulation_vloss_sum / total_tokens
            loss = loss_dict["v_weight"] * vloss + loss_dict["p_weight"] * ploss
        self._training_sample_draws = (
            getattr(self, "_training_sample_draws", 0) + sample_count
        )
        if not hasattr(self, "_training_unique_sample_ids"):
            self._training_unique_sample_ids = set()
        self._training_unique_sample_ids.update(successful_sample_ids)
        if self._is_checkpoint_leader():
            if history:
                keys = list(self._training_metric_sums)
                step_accuracy = self._summarize_step_metrics(
                    keys,
                    [
                        self._training_metric_sums[key]
                        - self._history_optimizer_metric_start.get(key, 0.0)
                        for key in keys
                    ],
                )
            acc_per_position = ",".join(
                f"{idx}:{value:.4f}"
                for idx, value in enumerate(step_accuracy.get("acc_per_position", []))
            )
            logger.info(
                "[drafter loss] rl_step=%s drafter_step=%s optimizer_step_total=%s "
                "samples=%s loss_tokens=%s lr=%.3e loss=%.4f vloss=%.4f ploss=%.4f "
                "acc=%.4f top1_acc=%.4f top5_acc=%.4f acc_pos=[%s]",
                step,
                self.training_steps,
                self.optimizer_steps_total,
                sample_count,
                self._last_optimizer_valid_tokens,
                current_lr,
                float(loss),
                float(vloss),
                float(ploss),
                float(step_accuracy.get("accuracy", float("nan"))),
                float(step_accuracy.get("top1_acc", float("nan"))),
                float(step_accuracy.get("top5_acc", float("nan"))),
                acc_per_position,
            )
        return True

    def increment_rl_step(self, global_step: Optional[int] = None):
        """Increment the RL step counter in the data buffer.

        Should be called at the end of each RL training step to mark the boundary.
        """
        previous_step = self.current_rl_step
        if global_step is None:
            self.current_rl_step += 1
        else:
            self.current_rl_step = int(global_step)
        if not self.use_data_buffer and self.current_rl_step != previous_step:
            if self.collected_data:
                self.collected_data.clear()
                self._mark_buffer_changed()
        self.data_buffer.update_rl_step(self.current_rl_step)
        history_window = getattr(self, "dspark_history_window", 0)
        if history_window:
            evicted = self.data_buffer.discard_before_step(
                self.current_rl_step - history_window
            )
            if evicted:
                self._mark_buffer_changed()
            self._dspark_history_evicted = evicted
            self._prune_dspark_history_heads()
        logger.debug(
            f"[Rank {self.rank}] DataBuffer RL step incremented to {self.data_buffer.get_current_step()}, "
            f"total samples: {len(self.data_buffer)}"
        )

    def get_model_state_dict(self) -> Optional[dict[str, torch.Tensor]]:
        """Get trainable model state dict (excluding frozen layers)."""
        if not self.model:
            return None

        first_param = next(self.model.parameters(), None)
        was_on_device = (
            first_param is not None and first_param.device.type == device_name
        )
        is_fsdp_wrapped = (
            isinstance(self.model, FSDP) or self.training_device_mesh is not None
        )
        if is_fsdp_wrapped and not was_on_device:
            load_fsdp_model_to_gpu(self.model)

        try:
            training_cfg = self.config.rollout.drafter.training

            if (
                not getattr(self, "_bubble_time_enabled", False)
                and self.training_device_mesh is not None
                and not isinstance(self.model, FSDP)
                and not self._is_ddp_wrapped()
                and dist.is_initialized()
                and training_cfg.get("publish_trainable_only_export", True)
            ):
                from verl_speco.trainer.publish_state import export_fsdp2_publish_state

                dtype = {
                    "float32": torch.float32,
                    "fp32": torch.float32,
                    "float16": torch.float16,
                    "fp16": torch.float16,
                    "bfloat16": torch.bfloat16,
                    "bf16": torch.bfloat16,
                }.get(training_cfg.get("publish_dtype"))
                from verl_speco.trainer.gpu_transfer import gpu_transfer_enabled

                publish_stats: dict[str, Any] = {}
                snapshot = export_fsdp2_publish_state(
                    self.model,
                    is_frozen=self._is_frozen_publish_param,
                    trains_lm_head=getattr(self.backend, "trains_draft_lm_head", False),
                    patterns=training_cfg.get("publish_param_name_patterns"),
                    dtype=dtype,
                    cast_before_copy=gpu_transfer_enabled(
                        training_cfg, "gpu_publish_cast_before_copy"
                    ),
                    diagnostics=publish_stats,
                )
                if snapshot is not None:
                    self._record_gpu_transfer("publish_snapshot", publish_stats)
                    return snapshot or None
            trainable_state = self._get_trainable_state_dict()
            if not trainable_state:
                return None
            training_cfg = self.config.rollout.drafter.training
            patterns = training_cfg.get("publish_param_name_patterns", None)
            if isinstance(patterns, str):
                patterns = [patterns]
            if patterns:
                trainable_state = {
                    k: v
                    for k, v in trainable_state.items()
                    if any(fnmatch.fnmatch(k, pattern) for pattern in patterns)
                }
                if not trainable_state:
                    logger.debug(
                        "[Rank %s] No drafter parameters matched publish_param_name_patterns=%s",
                        self.rank,
                        patterns,
                    )
                    return None

            publish_dtype = training_cfg.get("publish_dtype", None)
            dtype = None
            if publish_dtype in {"float32", "fp32"}:
                dtype = torch.float32
            elif publish_dtype in {"float16", "fp16"}:
                dtype = torch.float16
            elif publish_dtype in {"bfloat16", "bf16"}:
                dtype = torch.bfloat16

            result = {
                k: (
                    v.detach().to(dtype=dtype, device="cpu").contiguous()
                    if dtype is not None
                    else v.detach().cpu().contiguous()
                )
                for k, v in trainable_state.items()
            }

            return result
        finally:
            if is_fsdp_wrapped and not was_on_device:
                offload_fsdp_model_to_cpu(self.model)

    def clear_pending_publish_state_dict(self) -> None:
        self._pending_publish_state_dict = None
        self._pending_publish_step = None
        self._pending_publish_ready = False

    def prepare_model_state_dict_for_publish(self, global_step: Optional[int]) -> bool:
        """Snapshot trainable drafter weights before cleanup/offload for fast publish."""
        step = int(global_step) if global_step is not None else None
        if self._pending_publish_ready and self._pending_publish_step == step:
            return bool(self._pending_publish_state_dict)
        self.clear_pending_publish_state_dict()
        state_dict = self.get_model_state_dict()
        self._pending_publish_state_dict = state_dict
        self._pending_publish_step = step
        self._pending_publish_ready = True
        return bool(state_dict)

    def pop_model_state_dict_for_publish(
        self,
        global_step: Optional[int],
    ) -> tuple[bool, Optional[dict[str, torch.Tensor]]]:
        if not self._pending_publish_ready:
            return False, None

        step = int(global_step) if global_step is not None else None
        if self._pending_publish_step != step:
            logger.debug(
                "[Rank %s] Drop stale drafter publish snapshot: snapshot_step=%s, requested_step=%s",
                self.rank,
                self._pending_publish_step,
                step,
            )
            self.clear_pending_publish_state_dict()
            return False, None

        state_dict = self._pending_publish_state_dict
        self.clear_pending_publish_state_dict()
        return True, state_dict

    def _log_training_memory(self, stage: str) -> None:
        """Opt-in local storage accounting; never gather FSDP shards."""
        if getattr(self, "_bubble_time_enabled", False):
            from verl_speco.integration.phase_timing import phase_timing_enabled

            if phase_timing_enabled():
                from verl_speco.integration.generation_diagnostics import (
                    allocator_snapshot,
                    emit_summary,
                )

                emit_summary(
                    "drafter_residency",
                    rank=getattr(self, "rank", None),
                    stage=stage,
                    device_resident=getattr(self, "_training_device_resident", None),
                    optimizer_steps=getattr(self, "optimizer_steps_total", None),
                    allocator=allocator_snapshot(getattr(self, "device_module", None)),
                )
        if not _env_flag_enabled("VERL_DRAFTER_MEMORY_DIAGNOSTICS"):
            return
        try:
            self._log_training_memory_impl(stage)
        except Exception as error:  # noqa: BLE001
            logger.warning("Drafter memory diagnostics failed: %s", error)

    def _log_training_memory_impl(self, stage: str) -> None:
        seen = set()

        def storage_bytes(value, depth=0):
            if depth > 8:
                return 0
            if torch.is_tensor(value):
                local = getattr(value, "_local_tensor", value)
                if local.device.type != self.runtime_device.type:
                    return 0
                storage = local.untyped_storage()
                key = (str(local.device), storage.data_ptr(), storage.nbytes())
                if key in seen:
                    return 0
                seen.add(key)
                return storage.nbytes()
            if isinstance(value, dict):
                return sum(storage_bytes(item, depth + 1) for item in value.values())
            if isinstance(value, (list, tuple, deque)):
                return sum(storage_bytes(item, depth + 1) for item in value)
            return 0

        model = getattr(self, "model", None)
        head = self._target_lm_head_module()
        optimizer = getattr(self, "optimizer", None)
        # Shared storage is counted once, under the first matching category.
        parts = {
            "target_head": storage_bytes(list(head.parameters()) if head else []),
            "model": storage_bytes(list(model.parameters()) if model else []),
            "buffers": storage_bytes(list(model.buffers()) if model else []),
            "gradients": storage_bytes(
                [param.grad for param in model.parameters()] if model else []
            ),
            "optimizer": storage_bytes(optimizer.state if optimizer else {}),
            "replay": storage_bytes(
                [
                    getattr(self, "collected_data", []),
                    getattr(getattr(self, "data_buffer", None), "buffer", []),
                    getattr(self, "_training_replay_sessions", {}),
                    getattr(self, "_last_prepared_training_items", []),
                    getattr(self, "_active_training_replay_used_items", {}),
                ]
            ),
            "publish": storage_bytes(
                getattr(self, "_pending_publish_state_dict", None)
            ),
        }
        # Inspect local, already materialized storage only. Never summon full
        # parameters, walk autograd graphs or free private FSDP tensors here.
        extra_storage = {}

        def account_attributes(owner, prefix):
            if owner is None or not hasattr(owner, "__dict__"):
                return 0
            total = 0
            for name, value in vars(owner).items():
                size = storage_bytes(value)
                if size:
                    extra_storage[f"{prefix}.{name}"] = size
                    total += size
            return total

        fsdp_bytes = 0
        if model is not None:
            for name, module in model.named_modules():
                prefix = f"model.{name or '<root>'}"
                fsdp_bytes += account_attributes(module, prefix)
                handles = list(getattr(module, "_handles", ()) or ())
                handle = getattr(module, "_handle", None)
                if handle is not None:
                    handles.append(handle)
                for index, handle in enumerate(handles):
                    fsdp_bytes += account_attributes(handle, f"{prefix}.handle{index}")
                    fsdp_bytes += account_attributes(
                        getattr(handle, "flat_param", None),
                        f"{prefix}.handle{index}.flat_param",
                    )
        parts["model_internal"] = fsdp_bytes
        parts["trainer_runtime"] = account_attributes(self, "trainer")
        parts["backend_runtime"] = account_attributes(
            getattr(self, "backend", None), "backend"
        )
        allocated = int(self.device_module.memory_allocated())
        reserved = int(self.device_module.memory_reserved())
        logger.warning(
            "[DrafterMemory] revision=3 source=%s rank=%s stage=%s device=%s bytes=%s "
            "allocated_bytes=%s reserved_bytes=%s cache_bytes=%s "
            "unattributed_allocated_bytes=%s peak_allocated_bytes=%s",
            __file__,
            self.rank,
            stage,
            self.runtime_device,
            parts,
            allocated,
            reserved,
            max(0, reserved - allocated),
            max(0, allocated - sum(parts.values())),
            int(self.device_module.max_memory_allocated()),
        )
        if extra_storage:
            logger.warning(
                "[DrafterMemory] extra_storage: rank=%s stage=%s largest_storage_bytes=%s",
                self.rank,
                stage,
                sorted(extra_storage.items(), key=lambda item: item[1], reverse=True)[
                    :20
                ],
            )
        if (
            self.runtime_device.type == "cuda"
            and stage in {"parked", "keep_hot_after_cache_trim"}
            and allocated - sum(parts.values()) >= 64 * 1024 * 1024
            and callable(getattr(self.device_module, "memory_snapshot", None))
        ):
            # Public allocator metadata, not a tensor/autograd graph walk.
            # Addresses and sizes distinguish live blocks from pending frees;
            # they do not identify an owner when allocation stacks are absent.
            known_addresses = {entry[1] for entry in seen}
            unexplained = []
            for segment in self.device_module.memory_snapshot():
                if segment.get("device") != self.runtime_device.index:
                    continue
                address = int(segment.get("address", 0))
                for block in segment.get("blocks", []):
                    block_address = int(block.get("address", address))
                    if (
                        str(block.get("state", "")).startswith("active")
                        and block_address not in known_addresses
                    ):
                        unexplained.append(
                            {
                                "address": block_address,
                                "size": block.get("size", 0),
                                "requested_size": block.get("requested_size", 0),
                                "state": block.get("state"),
                            }
                        )
                    address += int(block.get("size", 0))
            logger.warning(
                "[DrafterMemory] unattributed_allocator_blocks: rank=%s stage=%s largest=%s",
                self.rank,
                stage,
                sorted(unexplained, key=lambda item: int(item["size"]), reverse=True)[
                    :12
                ],
            )

    def _trim_keep_hot_cache(self) -> None:
        """Release only unused allocator blocks, preserving all live state."""
        self._last_keep_hot_cache_trim_elapsed_sec = 0.0
        if device_name == "cpu" or not hasattr(self.device_module, "empty_cache"):
            return
        reserved = getattr(self.device_module, "memory_reserved", lambda: 0)
        allocated = getattr(self.device_module, "memory_allocated", lambda: 0)
        reserved_before = int(reserved())
        allocated_before = int(allocated())
        started = time.perf_counter()
        self.device_module.empty_cache()
        self._last_keep_hot_cache_trim_elapsed_sec = time.perf_counter() - started
        logger.warning(
            "[DrafterMemory] keep_hot_cache_trim: rank=%s elapsed_s=%.4f "
            "freed_reserved_bytes=%s allocated_before_bytes=%s allocated_after_bytes=%s",
            self.rank,
            self._last_keep_hot_cache_trim_elapsed_sec,
            max(0, reserved_before - int(reserved())),
            allocated_before,
            int(allocated()),
        )

    async def cleanup_training(
        self,
        clear_data: bool = True,
        *,
        keep_hot: bool = False,
    ):
        # First set training as inactive to prevent further steps
        self._training_active = False
        self._last_cleanup_stage_timings: dict[str, float] = {}
        self._last_keep_hot_cache_trim_elapsed_sec = 0.0

        # Wait for any pending async checkpoint save to complete
        if self._pending_checkpoint_future is not None:
            logger.debug(
                f"[Rank {self.rank}] Waiting for pending checkpoint save to complete..."
            )
            try:
                # Run the blocking .result() call in executor to avoid blocking the event loop
                loop = asyncio.get_event_loop()
                with self._residency_stage("cleanup", "checkpoint_wait"):
                    await loop.run_in_executor(
                        None, self._pending_checkpoint_future.result
                    )
                logger.debug(f"[Rank {self.rank}] Pending checkpoint save completed")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Pending checkpoint save failed: {e}")
            self._pending_checkpoint_future = None
        if self._pending_full_checkpoint_future is not None:
            logger.debug(
                f"[Rank {self.rank}] Waiting for pending full drafter checkpoint save to complete..."
            )
            try:
                with self._residency_stage("cleanup", "full_checkpoint_wait"):
                    await asyncio.wrap_future(self._pending_full_checkpoint_future)
                logger.debug(
                    f"[Rank {self.rank}] Pending full drafter checkpoint save completed"
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Pending full drafter checkpoint save failed: {e}")
            self._pending_full_checkpoint_future = None
        if self.optimizer is not None:
            try:
                with self._residency_stage("cleanup", "zero_grad"):
                    self.optimizer.zero_grad(set_to_none=True)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"Failed to clear drafter gradients during cleanup: {e}")
        # Training and publish collectives have completed before cleanup. These
        # process groups stay alive across triggers, so barriers here only
        # serialize ranks and can add timeout windows without releasing memory.

        if keep_hot:
            # A Bubble writer that has actually advanced optimizer state will
            # be reused for the remaining quota. Keep that single canonical
            # state resident so the next idle lease does not spend most of its
            # budget reloading model and optimizer tensors.
            if clear_data:
                self.collected_data.clear()
                self.data_buffer.clear()
                self._mark_buffer_changed()
            if self._full_checkpoint_executor is not None:
                self._full_checkpoint_executor.shutdown(wait=False)
                self._full_checkpoint_executor = None
            self._training_initialized = True
            self._training_active = False
            self._log_training_memory("keep_hot_before_cache_trim")
            # Optional: return unused allocator blocks, not live optimizer/model
            # tensors. Keep disabled by default because cache reuse can be faster.
            if _env_flag_enabled("VERL_DRAFTER_KEEP_HOT_TRIM_CACHE"):
                self._trim_keep_hot_cache()
                self._log_training_memory("keep_hot_after_cache_trim")
            return

        if getattr(self, "_bubble_time_enabled", False):
            # Do not report a cold Bubble plan complete while training tensors
            # are still resident: releasing its lease would let serving reuse
            # the same device before the main-stage parking guard can run.
            await self.release_training_memory_after_activation(strict=True)
            if clear_data:
                self.collected_data.clear()
                self.data_buffer.clear()
                self._mark_buffer_changed()
            if self._full_checkpoint_executor is not None:
                self._full_checkpoint_executor.shutdown(wait=False)
                self._full_checkpoint_executor = None
            return

        if getattr(self, "skip_heavy_cleanup_after_drafter_training", False):
            # Preserve main's explicitly configured Sync cleanup behavior.
            if clear_data:
                self.collected_data.clear()
                self.data_buffer.clear()
                self._mark_buffer_changed()
            self._training_initialized = False
            self._training_active = False
            self._last_ckpt_step = -1
            self.training_steps = 0
            logger.debug("[Rank %s] Skipped heavy drafter cleanup", self.rank)
            return

        if self.model is not None:
            pooled_offload = False
            try:
                with self._residency_stage("cleanup", "offload_model"):
                    if (
                        device_name == "cuda"
                        and getattr(self, "_gpu_model_offload_reuse", False)
                        and self._drafter_strategy() == "fsdp2"
                        and self.training_device_mesh is not None
                    ):
                        from verl_speco.trainer.gpu_transfer import ModelHostBufferPool

                        pool = getattr(self, "_gpu_model_host_pool", None)
                        if pool is None:
                            pool = self._gpu_model_host_pool = ModelHostBufferPool(
                                self._gpu_offload_pool_max_bytes,
                                pinned=True,
                            )
                        pooled_offload = True
                        used_pool, stats = pool.offload(
                            self.model, device_module=self.device_module
                        )
                        self._record_gpu_transfer(
                            "model_offload", {"used_pool": int(used_pool), **stats}
                        )
                        if not used_pool:
                            pooled_offload = False
                            offload_fsdp_model_to_cpu(self.model, empty_cache=False)
                    elif device_name == "cuda":
                        # Reclaim once after all offloads and the existing
                        # synchronization, rather than inside the model helper.
                        offload_fsdp_model_to_cpu(self.model, empty_cache=False)
                    else:
                        offload_fsdp_model_to_cpu(self.model)
                logger.debug("Offloaded drafter model to CPU after training")
            except Exception as e:
                if pooled_offload:
                    raise RuntimeError(
                        "GPU pooled model offload failed; refusing partial residency state"
                    ) from e
                logger.debug(f"Failed to offload drafter model during cleanup: {e}")
        if self.optimizer is not None:
            try:
                with self._residency_stage("cleanup", "offload_optimizer"):
                    self._offload_optimizer_state_to_cpu()
                logger.debug("Offloaded drafter optimizer state to CPU after training")
            except Exception as e:  # noqa: BLE001
                if getattr(self.optimizer, "_speco_host_transition_failed", False):
                    raise RuntimeError(
                        "GPU optimizer offload did not complete; refusing unsafe cleanup"
                    ) from e
                if self._use_blocking_npu_optimizer_offload():
                    raise RuntimeError(
                        "NPU VeOmni drafter optimizer blocking offload failed during cleanup"
                    ) from e
                logger.debug(f"Failed to offload drafter optimizer during cleanup: {e}")
        try:
            with self._residency_stage("cleanup", "offload_target_head"):
                self._move_target_lm_head("cpu")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Failed to offload drafter target head during cleanup: {e}")
        if clear_data:
            with self._residency_stage("cleanup", "clear_data"):
                self.collected_data.clear()
                self.data_buffer.clear()  # Clear the cross-step data buffer
                self._mark_buffer_changed()
        if self._full_checkpoint_executor is not None:
            with self._residency_stage("cleanup", "executor_shutdown"):
                self._full_checkpoint_executor.shutdown(wait=False)
            self._full_checkpoint_executor = None
        if device_name != "cpu" and hasattr(self.device_module, "empty_cache"):
            allocator_stages = {}
            if device_name == "cuda":
                from verl_speco.trainer.performance_diagnostics import (
                    allocator_metadata,
                )

                allocator_stages["before_sync"] = allocator_metadata(self.device_module)
            if hasattr(self.device_module, "synchronize"):
                with self._residency_stage("cleanup", "device_synchronize"):
                    self.device_module.synchronize()
            if device_name == "cuda":
                allocator_stages["after_sync"] = allocator_metadata(self.device_module)
            with self._residency_stage("cleanup", "empty_cache"):
                self.device_module.empty_cache()
            if device_name == "cuda":
                allocator_stages["after_reclaim"] = allocator_metadata(
                    self.device_module
                )
                self._record_gpu_transfer(
                    "cleanup_allocator",
                    {
                        f"{stage}_{key}": value
                        for stage, values in allocator_stages.items()
                        for key, value in values.items()
                    },
                )
        with self._residency_stage("cleanup", "park_hccl"):
            self._park_idle_drafter_hccl()
        self._training_initialized = False
        self._training_active = False
        self._last_ckpt_step = -1
        self.training_steps = 0

    async def release_training_memory_after_activation(
        self, *, strict: bool = False, single_cache_reclaim: bool = False
    ):
        """Park training tensors on CPU, preserving optimizer and replay progress.

        Warmup retains best-effort cleanup. Bubble main-workload boundaries use
        strict mode so partial offload cannot be reported as successful parking.
        """

        self._training_active = False
        operations = []
        if self.optimizer is not None:
            operations.append(
                ("clear_gradients", lambda: self.optimizer.zero_grad(set_to_none=True))
            )

        pooled_model_transition = False

        def offload_model():
            nonlocal pooled_model_transition
            if (
                device_name == "cuda"
                and getattr(self, "_gpu_model_offload_reuse", False)
                and self._drafter_strategy() == "fsdp2"
                and self.training_device_mesh is not None
            ):
                from verl_speco.trainer.gpu_transfer import ModelHostBufferPool

                pool = getattr(self, "_gpu_model_host_pool", None)
                if pool is None:
                    pool = self._gpu_model_host_pool = ModelHostBufferPool(
                        self._gpu_offload_pool_max_bytes, pinned=True
                    )
                pooled_model_transition = True
                used, stats = pool.offload(self.model, device_module=self.device_module)
                pooled_model_transition = False
                self._record_gpu_transfer(
                    "model_offload", {"used_pool": int(used), **stats}
                )
                if used:
                    return
            # Reclaim once after model, optimizer and head transfers finish.
            # A pooled copy failure propagates; only a clean decline falls back.
            if device_name == "cuda" or single_cache_reclaim:
                offload_fsdp_model_to_cpu(self.model, empty_cache=False)
            else:
                offload_fsdp_model_to_cpu(self.model)

        if self.model is not None:
            operations.append(("offload_model", offload_model))
        if self.optimizer is not None:
            operations.append(
                ("offload_optimizer", lambda: self._offload_optimizer_state_to_cpu())
            )
        operations.append(
            ("offload_target_head", lambda: self._move_target_lm_head("cpu"))
        )
        if device_name != "cpu" and hasattr(self.device_module, "empty_cache"):
            if hasattr(self.device_module, "synchronize"):
                operations.append(
                    ("device_synchronize", self.device_module.synchronize)
                )
            operations.append(("empty_cache", self.device_module.empty_cache))
        operations.append(("park_hccl", self._park_idle_drafter_hccl))

        failures = []
        fatal_failure = False
        stage_timings = {}
        for stage, operation in operations:
            operation_started = time.perf_counter()
            try:
                operation()
            except Exception as error:  # noqa: BLE001
                failures.append((stage, error))
                # Preserve the existing fatal NPU optimizer and device/stream
                # errors even for best-effort warmup cleanup.
                fatal_failure |= (
                    stage
                    in {
                        "device_synchronize",
                        "empty_cache",
                        "park_hccl",
                    }
                    or (
                        stage == "offload_optimizer"
                        and (
                            self._use_blocking_npu_optimizer_offload()
                            or getattr(
                                self.optimizer, "_speco_host_transition_failed", False
                            )
                        )
                    )
                    or (stage == "offload_model" and pooled_model_transition)
                )
                logger.warning(
                    "Drafter parking failed: stage=%s strict=%s error=%s",
                    stage,
                    strict,
                    error,
                )
            finally:
                stage_timings[stage] = time.perf_counter() - operation_started
        self._last_memory_park_stage_timings = stage_timings
        if _env_flag_enabled("VERL_SPECO_PHASE_TIMING") or _env_flag_enabled(
            "VERL_DRAFTER_MEMORY_DIAGNOSTICS"
        ):
            logger.warning(
                "[BubbleTime] memory_park_breakdown: rank=%s stages_sec=%s failures=%s",
                self.rank,
                stage_timings,
                [stage for stage, _ in failures],
            )
        self._training_initialized = False
        self._training_device_resident = bool(failures)
        self._log_training_memory("parked" if not failures else "park_failed")
        if failures and (strict or fatal_failure):
            raise RuntimeError(
                "Failed to park drafter training state: "
                + ", ".join(stage for stage, _ in failures)
            ) from failures[0][1]
        return not failures

    @staticmethod
    def _writer_tensor_bytes(value, *, export=False):
        if torch.is_tensor(value):
            if export and value.device.type != "cpu":
                raise RuntimeError("Writer migration requires CPU training state")
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(
                DrafterBaseTrainer._writer_tensor_bytes(v, export=export)
                for v in value.values()
            )
        if isinstance(value, (list, tuple, deque)):
            return sum(
                DrafterBaseTrainer._writer_tensor_bytes(v, export=export) for v in value
            )
        return 0

    def prepare_writer_optimizer_size(self, version):
        if (
            self.optimizer is None
            or self._training_active
            or self._active_training_reservation_id
        ):
            return
        self._writer_optimizer_size = (
            (version, self.optimizer_steps_total, id(self.optimizer)),
            self._writer_tensor_bytes(self.optimizer.state_dict()),
        )

    def local_writer_state(
        self, *, export: bool = False, version=None, include_size=True
    ):
        """Portable CPU shards for an equal-topology quota-boundary handoff."""
        if (
            self.model is None
            or self.optimizer is None
            or self._training_active
            or (export and self._training_device_resident)
            or self._active_training_reservation_id
        ):
            return None
        parameters = dict(self.model.named_parameters())
        if any(
            (export and p.device.type != "cpu")
            or callable(getattr(p, "to_local", None))
            for p in parameters.values()
        ):
            return None
        if not export and not include_size:
            return {"device_resident": self._training_device_resident}
        parameter_names = {id(p): name for name, p in parameters.items()}
        groups = [
            [parameter_names[id(p)] for p in group["params"]]
            for group in self.optimizer.param_groups
        ]
        cache_key = (version, self.optimizer_steps_total, id(self.optimizer))
        cached_key, optimizer_bytes = getattr(self, "_writer_optimizer_size", (None, 0))
        if export or cached_key != cache_key:
            optimizer = self.optimizer.state_dict()
            optimizer_bytes = self._writer_tensor_bytes(optimizer, export=export)
        buffers = {
            f"{prefix}.{name}".lstrip("."): buffer
            for prefix, module in self.model.named_modules()
            for name, buffer in module._buffers.items()
            if buffer is not None and name not in module._non_persistent_buffers_set
        }
        snapshots = self._target_lm_head_snapshots
        embed_snapshots = getattr(self, "_target_embedding_snapshots", None) or {}
        pending_embed_weight = getattr(self, "_pending_target_embedding_weight", None)
        pending_embed_rows = getattr(
            self, "_pending_target_embedding_row_indices", None
        )
        applied_embed_rows = getattr(
            self, "_applied_target_embedding_row_indices", None
        )
        replay = {
            "buffer": self.data_buffer,
            "collected": self.collected_data,
            "sessions": getattr(self, "_training_replay_sessions", {}),
        }

        size = (
            self._writer_tensor_bytes(parameters, export=export)
            + self._writer_tensor_bytes(buffers, export=export)
            + optimizer_bytes
            + self._writer_tensor_bytes(snapshots, export=export)
            + self._writer_tensor_bytes(embed_snapshots, export=export)
            + self._writer_tensor_bytes(pending_embed_weight, export=export)
            + self._writer_tensor_bytes(pending_embed_rows, export=export)
            + self._writer_tensor_bytes(applied_embed_rows, export=export)
            + self._writer_tensor_bytes(self.data_buffer.get_all_data(), export=export)
        )
        if not export:
            return {
                "bytes": size,
                "optimizer_steps": self.optimizer_steps_total,
                "device_resident": self._training_device_resident,
            }
        return {
            "parameters": {name: p.detach().clone() for name, p in parameters.items()},
            "buffers": {
                name: buffer.detach().cpu().clone() for name, buffer in buffers.items()
            },
            "optimizer": deepcopy(optimizer),
            "optimizer_names": groups,
            "optimizer_type": type(self.optimizer).__qualname__,
            "scheduler_type": type(self.lr_scheduler).__qualname__,
            "lr_scheduler": deepcopy(self.lr_scheduler.state_dict())
            if self.lr_scheduler
            else None,
            "optimizer_steps": self.optimizer_steps_total,
            "training_steps": self.training_steps,
            "last_checkpoint_step": getattr(self, "_last_ckpt_step", -1),
            "replay": deepcopy(replay),
            "heads": deepcopy(snapshots),
            "embeddings": {
                "snapshots": deepcopy(embed_snapshots),
                "protected_versions": set(
                    getattr(self, "_protected_target_embedding_versions", ())
                ),
                "applied_step": getattr(
                    self, "_applied_target_embedding_weight_step", None
                ),
                "has_ever_applied": bool(
                    getattr(self, "_has_ever_applied_target_embedding", False)
                ),
                "applied_row_indices": (
                    applied_embed_rows.detach().cpu().clone()
                    if isinstance(applied_embed_rows, torch.Tensor)
                    else None
                ),
                "applied_rows_step": getattr(
                    self, "_applied_target_embedding_rows_step", None
                ),
                "weight_step": getattr(self, "_target_embedding_weight_step", None),
                "selected_step": getattr(
                    self, "_selected_target_embedding_weight_step", None
                ),
                "selected_required_version": getattr(
                    self, "_selected_target_embedding_required_version", None
                ),
                "seed_fallback_version": getattr(
                    self, "_target_embedding_seed_fallback_version", None
                ),
                "checkpoint_resume_step": getattr(
                    self, "_target_embedding_checkpoint_resume_step", None
                ),
                "pending_weight": (
                    pending_embed_weight.detach().cpu().clone()
                    if isinstance(pending_embed_weight, torch.Tensor)
                    else None
                ),
                "pending_step": getattr(
                    self, "_pending_target_embedding_weight_step", None
                ),
                "pending_row_indices": (
                    pending_embed_rows.detach().cpu().clone()
                    if isinstance(pending_embed_rows, torch.Tensor)
                    else None
                ),
                "pending_source_vocab_size": getattr(
                    self, "_pending_target_embedding_source_vocab_size", None
                ),
            },
            "buffer_version": self.buffer_version,
            "bytes": size,
        }

    def validate_writer_state(self, state) -> None:
        if (
            self._training_active
            or self._training_device_resident
            or self._active_training_reservation_id
        ):
            raise RuntimeError(
                "Destination writer must be parked with no active reservation"
            )
        parameters = dict(self.model.named_parameters())
        if parameters.keys() != state["parameters"].keys():
            raise RuntimeError("Writer parameter names differ")
        for name, p in parameters.items():
            source = state["parameters"][name]
            if (
                p.device.type != "cpu"
                or p.shape != source.shape
                or p.dtype != source.dtype
            ):
                raise RuntimeError(f"Writer shard layout differs: {name}")
        names = {id(p): name for name, p in parameters.items()}
        if [
            [names[id(p)] for p in group["params"]]
            for group in self.optimizer.param_groups
        ] != state["optimizer_names"]:
            raise RuntimeError("Writer optimizer parameter ordering differs")
        if (
            type(self.optimizer).__qualname__ != state["optimizer_type"]
            or type(self.lr_scheduler).__qualname__ != state["scheduler_type"]
        ):
            raise RuntimeError("Writer optimizer or scheduler types differ")
        buffers = dict(self.model.named_buffers())
        for name, source in state["buffers"].items():
            if (
                name not in buffers
                or buffers[name].shape != source.shape
                or buffers[name].dtype != source.dtype
            ):
                raise RuntimeError(f"Writer buffer layout differs: {name}")

    def load_writer_state(self, state) -> None:
        self.validate_writer_state(state)
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                p.copy_(state["parameters"][name])
            buffers = dict(self.model.named_buffers())
            for name, source in state["buffers"].items():
                buffers[name].copy_(source)
        self._writer_optimizer_size = None, 0
        self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        if self.lr_scheduler is not None and state["lr_scheduler"] is not None:
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self.optimizer_steps_total = int(state["optimizer_steps"])
        self.training_steps = int(state["training_steps"])
        self._last_ckpt_step = int(state.get("last_checkpoint_step", -1))
        # Detach long-lived replay tensors from the migration ObjectRef; a
        # small hidden-state view must not pin the entire optimizer payload.
        replay = deepcopy(state["replay"])
        self.data_buffer = replay["buffer"]
        self.collected_data = replay["collected"]
        self._training_replay_sessions = replay["sessions"]
        self._target_lm_head_snapshots = deepcopy(state["heads"])
        self._applied_target_lm_head_weight_step = None
        emb_state = state.get("embeddings")
        if isinstance(emb_state, Mapping):
            self._target_embedding_snapshots = deepcopy(
                emb_state.get("snapshots") or {}
            )
            self._protected_target_embedding_versions = set(
                emb_state.get("protected_versions") or ()
            )
            self._applied_target_embedding_weight_step = emb_state.get("applied_step")
            self._has_ever_applied_target_embedding = bool(
                emb_state.get("has_ever_applied", False)
            )
            raw_applied_rows = emb_state.get("applied_row_indices")
            self._applied_target_embedding_row_indices = (
                raw_applied_rows.detach().cpu().clone()
                if isinstance(raw_applied_rows, torch.Tensor)
                else None
            )
            self._applied_target_embedding_rows_step = emb_state.get(
                "applied_rows_step", self._applied_target_embedding_weight_step
            )
            self._target_embedding_weight_step = emb_state.get("weight_step")
            self._selected_target_embedding_weight_step = emb_state.get("selected_step")
            self._selected_target_embedding_required_version = emb_state.get(
                "selected_required_version"
            )
            self._target_embedding_seed_fallback_version = emb_state.get(
                "seed_fallback_version"
            )
            self._target_embedding_checkpoint_resume_step = emb_state.get(
                "checkpoint_resume_step"
            )
            raw_pending_w = emb_state.get("pending_weight")
            self._pending_target_embedding_weight = (
                raw_pending_w.detach().cpu().clone()
                if isinstance(raw_pending_w, torch.Tensor)
                else None
            )
            self._pending_target_embedding_weight_step = emb_state.get("pending_step")
            raw_pending_rows = emb_state.get("pending_row_indices")
            self._pending_target_embedding_row_indices = (
                raw_pending_rows.detach().cpu().clone()
                if isinstance(raw_pending_rows, torch.Tensor)
                else None
            )
            self._pending_target_embedding_source_vocab_size = emb_state.get(
                "pending_source_vocab_size"
            )
            from verl_speco.trainer.target_embedding_sync import (
                compute_embedding_snapshot_host_bytes,
            )

            self._target_embedding_snapshot_host_bytes = (
                compute_embedding_snapshot_host_bytes(self._target_embedding_snapshots)
            )
        else:
            self._target_embedding_snapshots = {}
            self._protected_target_embedding_versions = set()
            self._reset_target_embedding_apply_markers(clear_pending=True)
            self._target_embedding_snapshot_host_bytes = 0
        self.buffer_version = int(state["buffer_version"])
        self._mark_buffer_changed()
