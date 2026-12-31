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
"""Optional Target-to-Drafter embedding synchronization for online co-training.

Captures pre-update Actor input embeddings at ``global_step`` (``pi_old``) so
frozen drafter embeddings and offline checkpoints stay aligned with
``target_lm_head`` while keeping ``embed_tokens.weight`` frozen during training.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from verl_speco.trainer.data_buffer import dspark_history_window
from verl_speco.utils.embedding_keys import (
    CANONICAL_EMBEDDING_MODULE_NAMES,
    CANONICAL_EMBEDDING_PARAM_NAMES,
    is_embedding_module_name,
    is_embedding_param_name,
)

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES = 64 * 1024 * 1024
_NON_OWNING_SKIP_REASONS = frozenset(
    {"disabled", "not_in_training_group", "not_target_worker"}
)


@dataclass(frozen=True)
class TargetEmbeddingSyncConfig:
    """Validated config for optional synchronous Actor-to-Drafter embedding sync."""

    enabled: bool = False
    interval: int = 1

    def should_sync(self, global_step: int | None) -> bool:
        if not self.enabled:
            return False
        if global_step is None:
            return True
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            raise ValueError(  # noqa: TRY004
                f"global_step must be int or None, got {global_step!r}"
            )
        return global_step > 0 and global_step % self.interval == 0


@dataclass(frozen=True)
class EmbeddingSyncPlan:
    """Pure decision produced before launching any Actor/Drafter sync RPC."""

    should_run: bool
    reason: str
    metrics: dict[str, float | int]


def _cfg_get_nested(obj: Any, path: Sequence[str], default: Any = None) -> Any:
    cur = obj
    for key in path:
        if cur is None:
            return default
        getter = getattr(cur, "get", None)
        if callable(getter):
            try:
                cur = getter(key, None)
                continue
            except TypeError:
                pass
        cur = getattr(cur, key, None)
    return default if cur is None else cur


def parse_target_embedding_sync_config(
    training_cfg: Mapping[str, Any] | Any | None,
) -> TargetEmbeddingSyncConfig:
    """Parse and fail-fast validate ``sync_target_embeddings*`` config values."""
    if training_cfg is None:
        return TargetEmbeddingSyncConfig()
    raw_enabled = _cfg_get_nested(training_cfg, ("sync_target_embeddings",), False)
    raw_interval = _cfg_get_nested(
        training_cfg, ("sync_target_embeddings_interval",), 1
    )
    if not isinstance(raw_enabled, bool):
        raise ValueError(  # noqa: TRY004
            f"sync_target_embeddings must be bool, got {raw_enabled!r}"
        )
    if (
        isinstance(raw_interval, bool)
        or not isinstance(raw_interval, int)
        or raw_interval < 1
    ):
        raise ValueError(
            f"sync_target_embeddings_interval must be int >= 1, got {raw_interval!r}"
        )
    return TargetEmbeddingSyncConfig(enabled=raw_enabled, interval=raw_interval)


def _parse_strict_int(raw: Any, *, field_name: str, default: int = 0) -> int:
    """Parse an integer config value without silently coercing floats or garbage."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(f"{field_name} must be an integer, got bool {raw!r}")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise ValueError(f"{field_name} must be an integer, got {raw!r}")
        return int(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return default
        try:
            return int(stripped)
        except ValueError:
            try:
                parsed = float(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{field_name} must be an integer, got {raw!r}"
                ) from exc
            if not math.isfinite(parsed) or not parsed.is_integer():
                raise ValueError(f"{field_name} must be an integer, got {raw!r}")
            return int(parsed)
    raise ValueError(f"{field_name} must be an integer, got {raw!r}")


def _parse_non_bool_int(raw: Any, default: int = 0) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
        return int(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            try:
                parsed = float(raw.strip())
            except ValueError:
                return default
            if math.isfinite(parsed) and parsed.is_integer():
                return int(parsed)
            return default
    return default


def actor_uses_lora(config: Any) -> bool:
    """Return whether the actor configuration enables LoRA adapters."""
    for prefix in ((), ("actor_rollout_ref",)):
        for rank_path in (
            (*prefix, "model", "lora_rank"),
            (*prefix, "model", "lora", "rank"),
            (*prefix, "model", "lora", "lora_rank"),
        ):
            if _parse_non_bool_int(_cfg_get_nested(config, rank_path, 0)) > 0:
                return True
        for adapter_path_key in (
            (*prefix, "model", "lora_adapter_path"),
            (*prefix, "model", "lora", "adapter_path"),
            (*prefix, "model", "lora", "lora_adapter_path"),
        ):
            adapter_path = _cfg_get_nested(config, adapter_path_key, None)
            if (
                bool(adapter_path.strip())
                if isinstance(adapter_path, str)
                else bool(adapter_path)
            ):
                return True
    return False


def validate_sft_target_embedding_sync_config(config: Any) -> None:
    """Reject ``sync_target_embeddings=true`` on the unsupported SFT co-training path."""
    if config is None:
        return
    for path in (
        ("actor_rollout_ref", "rollout", "drafter", "training"),
        ("rollout", "drafter", "training"),
    ):
        training = _cfg_get_nested(config, path, None)
        if (
            training is not None
            and parse_target_embedding_sync_config(training).enabled
        ):
            raise ValueError(
                "sync_target_embeddings=true is not yet supported in SFT co-training; "
                "set sync_target_embeddings=false."
            )


def validate_target_embedding_sync_actor_compatibility(
    config: Any,
    *,
    sync_config: TargetEmbeddingSyncConfig | None = None,
    v1_local_updates: Any = None,
) -> None:
    """Fail-fast on actor or trainer modes unsupported by basic embedding sync."""
    drafter = _cfg_get_nested(
        config, ("actor_rollout_ref", "rollout", "drafter")
    ) or _cfg_get_nested(config, ("rollout", "drafter"))
    training = _cfg_get_nested(drafter, ("training",))
    cfg = sync_config or parse_target_embedding_sync_config(training)
    if not cfg.enabled:
        return
    speco_mode = (
        str(_cfg_get_nested(config, ("speco", "mode"), "ppo") or "ppo").strip().lower()
    )
    if speco_mode == "sft":
        raise ValueError(
            "sync_target_embeddings=true is not yet supported in SFT co-training; "
            "set sync_target_embeddings=false."
        )
    mode = (
        str(_cfg_get_nested(training, ("mode",), "online") or "online").strip().lower()
    )
    if mode != "online":
        raise ValueError(
            f"sync_target_embeddings requires online co-training mode='online', got mode={mode!r}"
        )
    if dspark_history_window(drafter):
        raise ValueError(
            "sync_target_embeddings is incompatible with DSpark history replay: "
            "set sample_last_n_steps=0 or disable sync_target_embeddings."
        )
    use_data_buffer = bool(_cfg_get_nested(training, ("use_data_buffer",), False))
    raw_last_n = _cfg_get_nested(training, ("sample_last_n_steps",), None)
    parsed_last_n = (
        _parse_strict_int(raw_last_n, field_name="sample_last_n_steps", default=0)
        if raw_last_n is not None
        else None
    )
    if bool(
        _cfg_get_nested(training, ("collect_hidden_states_from_vllm",), False)
    ) and (use_data_buffer or (parsed_last_n is not None and parsed_last_n > 0)):
        raise ValueError(
            "sync_target_embeddings is not yet supported with multi-version vLLM "
            "rollout replay (collect_hidden_states_from_vllm with buffering/history)"
        )
    if bool(_cfg_get_nested(training, ("collect_hidden_states_from_rollout",), False)):
        raise ValueError(
            "sync_target_embeddings is not yet supported with "
            "collect_hidden_states_from_rollout (multi-version rolling windows)"
        )
    if bool(_cfg_get_nested(training, ("allow_cross_step_hidden",), False)):
        raise ValueError(
            "sync_target_embeddings is incompatible with allow_cross_step_hidden=True "
            "(cross-step replay mixes multiple actor revisions)"
        )
    if use_data_buffer:
        # DrafterBaseTrainer defaults sample_last_n_steps to 2 when omitted.
        effective_last_n = 2 if parsed_last_n is None else parsed_last_n
        if effective_last_n != 0:
            raise ValueError(
                "sync_target_embeddings is incompatible with multi-step buffered "
                f"replay (use_data_buffer=True with sample_last_n_steps={effective_last_n}): "
                "set sample_last_n_steps=0 or use_data_buffer=false."
            )
    if actor_uses_lora(config):
        raise ValueError(
            "sync_target_embeddings is incompatible with LoRA actors "
            "(lora_rank / lora.rank / lora_adapter_path): "
            "LoRA adapter export omits embed_tokens.weight"
        )
    raw_strategy = _cfg_get_nested(
        training,
        ("scheduler", "execution", "strategy"),
        _cfg_get_nested(training, ("execution_strategy",), "sync"),
    )
    strategy = (
        str(getattr(raw_strategy, "value", raw_strategy) or "sync").strip().lower()
    )
    if strategy == "rollout_idle_worker":
        raise ValueError(
            "sync_target_embeddings is not yet supported with "
            "scheduler.execution.strategy='rollout_idle_worker' (Bubble async mode)"
        )
    if (
        bool(_cfg_get_nested(config, ("trainer", "use_v1"), False))
        or v1_local_updates is not None
    ):
        v1_mode = (
            str(
                _cfg_get_nested(config, ("trainer", "v1", "trainer_mode"), "sync")
                or "sync"
            )
            .strip()
            .lower()
        )
        if v1_mode in {"colocate_async", "separate_async"}:
            raise ValueError(
                f"sync_target_embeddings is not yet supported with V1 async trainer_mode={v1_mode!r}"
            )
        if v1_mode != "sync":
            raise ValueError(
                f"sync_target_embeddings requires V1 trainer_mode='sync', got {v1_mode!r}"
            )
        raw_param_sync = _cfg_get_nested(
            config, ("trainer", "v1", v1_mode, "parameter_sync_step"), None
        )
        param_sync = _parse_strict_int(
            raw_param_sync,
            field_name=f"trainer.v1.{v1_mode}.parameter_sync_step",
            default=1,
        )
        if param_sync != 1:
            raise ValueError(
                f"sync_target_embeddings requires V1 parameter_sync_step=1, got {param_sync}"
            )
        if v1_local_updates is not None:
            resolved_updates = _parse_strict_int(
                v1_local_updates,
                field_name="trainer.v1.parameter_sync_step",
                default=1,
            )
            if resolved_updates != 1:
                raise ValueError(
                    f"sync_target_embeddings requires V1 parameter_sync_step=1, got {resolved_updates}"
                )


def ensure_frozen_draft_embeddings(trains_draft_embeddings: bool) -> None:
    if trains_draft_embeddings:
        raise ValueError(
            "sync_target_embeddings is unsupported when trains_draft_embeddings=True"
        )


def make_skipped_embedding_sync_metrics(
    *,
    duplicate: bool = False,
    frozen: bool = False,
    elapsed_sec: float = 0.0,
) -> dict[str, float | int]:
    """Uniform metric schema for skipped sync steps."""
    metrics: dict[str, float | int] = {
        "drafter/embed_staged": 0,
        "drafter/embed_applied": 0,
        "drafter/embed_skipped": 1,
        "drafter/embed_synced": 0,
        "timing_s/drafter_sync_target_embeddings": float(elapsed_sec),
    }
    if duplicate:
        metrics["drafter/embed_sync_skipped_duplicate"] = 1
    if frozen:
        metrics["drafter/embed_sync_blocked_by_freeze"] = 1.0
    return metrics


def plan_embedding_sync(
    config: TargetEmbeddingSyncConfig,
    *,
    global_step: int | None,
    launch: bool = True,
    last_synced_step: int | None = None,
    drafter_frozen: bool = False,
) -> EmbeddingSyncPlan:
    """Pure decision helper for driver-side synchronous target embedding sync."""
    if not config.enabled:
        return EmbeddingSyncPlan(False, "disabled", {})
    if drafter_frozen:
        return EmbeddingSyncPlan(
            False, "frozen", make_skipped_embedding_sync_metrics(frozen=True)
        )
    if not launch:
        return EmbeddingSyncPlan(
            False, "not_launched", make_skipped_embedding_sync_metrics()
        )
    if global_step is not None and last_synced_step == global_step:
        return EmbeddingSyncPlan(
            False, "duplicate_step", make_skipped_embedding_sync_metrics(duplicate=True)
        )
    if not config.should_sync(global_step):
        return EmbeddingSyncPlan(
            False, "interval_gated", make_skipped_embedding_sync_metrics()
        )
    return EmbeddingSyncPlan(True, "ready", {})


def _normalize_module_path(name: str) -> str:
    parts = [
        p
        for p in str(name).split(".")
        if p and p not in {"_fsdp_wrapped_module", "_orig_mod"}
    ]
    while parts and parts[0] in {"module", "draft_model"}:
        parts.pop(0)
    return ".".join(parts)


def _unwrap_module_wrappers(mod: Any) -> Any:
    seen: set[int] = set()
    cur = mod
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        nxt = getattr(cur, "_fsdp_wrapped_module", None) or getattr(
            cur, "_orig_mod", None
        )
        if nxt is None:
            break
        cur = nxt
    return cur


def _iter_candidate_modules(module: Any) -> Iterator[Any]:
    seen: set[int] = set()
    for base in (module, _unwrap_module_wrappers(module)):
        for cand in (
            base,
            getattr(base, "module", None),
            getattr(base, "draft_model", None),
            getattr(getattr(base, "module", None), "draft_model", None),
            _unwrap_module_wrappers(getattr(base, "draft_model", None)),
        ):
            if cand is not None and id(cand) not in seen:
                seen.add(id(cand))
                yield cand


def is_fsdp1_module(module: Any) -> bool:
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:
        return False
    return isinstance(module, FSDP)


def requires_coordinated_embedding_apply(
    model: Any,
    *,
    has_distributed_group: bool = False,
) -> bool:
    """Return whether embedding application must be deferred to coordinated activation.

    Uses strictly rank-invariant structural checks (never local parameter device
    residency) so peers can never diverge between eager collective execution and
    staging after an asymmetric offload failure.
    """
    if has_distributed_group:
        return True
    if model is None:
        return False
    if is_fsdp1_module(model):
        return True
    ddp_cls = getattr(torch.nn.parallel, "DistributedDataParallel", None)
    if ddp_cls is not None and isinstance(model, ddp_cls):
        return True
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        return any(_is_dtensor(param) for param in parameters())
    return False


def _locate_input_embedding_module_with_name(
    module: Any,
) -> tuple[torch.nn.Module | None, str | None]:
    """Locate the exact text input embedding module and its normalized param name.

    Checks ``get_input_embeddings()`` first, then canonical ``embed_tokens``
    module paths (or a unique ``*.embed_tokens`` path)—never an arbitrary
    ``nn.Embedding`` such as a vision position embedding.
    """
    if not isinstance(module, torch.nn.Module):
        return None, None
    try:
        named_mods = list(module.named_modules(remove_duplicate=False))
    except TypeError:
        named_mods = list(module.named_modules())

    mod_name_by_id: dict[int, str] = {}
    canonical_hits: dict[str, tuple[torch.nn.Module, str]] = {}
    suffix_hits: list[tuple[torch.nn.Module, str]] = []
    seen_suffix_ids: set[int] = set()
    for raw_name, sub_mod in named_mods:
        norm = _normalize_module_path(raw_name) if raw_name else ""
        unwrapped = _unwrap_module_wrappers(sub_mod)
        if not isinstance(unwrapped, torch.nn.Module):
            continue
        mod_name_by_id.setdefault(id(sub_mod), norm)
        mod_name_by_id.setdefault(id(unwrapped), norm)
        if not norm:
            continue
        if norm in CANONICAL_EMBEDDING_MODULE_NAMES:
            canonical_hits.setdefault(norm, (unwrapped, f"{norm}.weight"))
        elif is_embedding_module_name(norm) and id(unwrapped) not in seen_suffix_ids:
            seen_suffix_ids.add(id(unwrapped))
            suffix_hits.append((unwrapped, f"{norm}.weight"))

    for root in _iter_candidate_modules(module):
        getter = getattr(root, "get_input_embeddings", None)
        if not callable(getter):
            continue
        try:
            emb_mod = getter()
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(emb_mod, torch.nn.Module):
            continue
        unwrapped_emb = _unwrap_module_wrappers(emb_mod)
        if id(emb_mod) in mod_name_by_id or id(unwrapped_emb) in mod_name_by_id:
            norm_path = (
                mod_name_by_id.get(id(emb_mod))
                or mod_name_by_id.get(id(unwrapped_emb))
                or ""
            )
            param_name = f"{norm_path}.weight" if norm_path else "embed_tokens.weight"
            return emb_mod, param_name

    for canonical in CANONICAL_EMBEDDING_MODULE_NAMES:
        if canonical in canonical_hits:
            return canonical_hits[canonical]
    if len(suffix_hits) == 1:
        return suffix_hits[0]
    return None, None


def _ensure_fsdp1_root_initialized(module: Any) -> None:
    """Initialize FSDP1 wrapper ownership lazily so scoped summon avoids recurse=True."""
    if getattr(module, "_is_root", None) is not None:
        return
    try:
        from torch.distributed.fsdp import _runtime_utils
    except ImportError:
        return
    lazy_init = getattr(_runtime_utils, "_lazy_init", None)
    if not callable(lazy_init):
        return
    try:
        lazy_init(module, module)
    except (ImportError, AttributeError):
        # Compatibility fallback when FSDP1 internal runtime attributes are absent.
        return


def _locate_embedding_fsdp1_target(
    module: Any,
) -> tuple[Any, bool, torch.nn.Module | None, str | None]:
    """Return ``(fsdp_unit, recurse, target_mod, target_param_name)`` for FSDP1."""
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:
        return module, True, None, None
    if not isinstance(module, FSDP):
        return module, True, None, None
    _ensure_fsdp1_root_initialized(module)
    target_mod, target_name = _locate_input_embedding_module_with_name(module)
    if not getattr(module, "_is_root", False) or target_mod is None:
        return module, True, target_mod, target_name

    unwrapped_target = _unwrap_module_wrappers(target_mod)
    target_ids = {id(target_mod), id(unwrapped_target)}

    def _find_enclosing(
        node: torch.nn.Module, current_fsdp: Any, visited: set[int]
    ) -> Any | None:
        if id(node) in visited:
            return None
        visited.add(id(node))
        next_fsdp = node if isinstance(node, FSDP) else current_fsdp
        if id(node) in target_ids:
            return next_fsdp
        for child in node.children():
            found = _find_enclosing(child, next_fsdp, visited)
            if found is not None:
                return found
        return None

    enclosing = _find_enclosing(module, module, set())
    if enclosing is not None and isinstance(enclosing, FSDP):
        is_valid_scope = (enclosing is module) or (
            getattr(enclosing, "_is_root", True) is False
        )
        if is_valid_scope:
            has_nested_fsdp = any(
                isinstance(sub, FSDP) and sub is not target_mod and sub is not enclosing
                for sub in unwrapped_target.modules()
            )
            return enclosing, has_nested_fsdp, target_mod, target_name
    return module, True, target_mod, target_name


def _find_embedding_fsdp1_wrapper(module: Any) -> tuple[Any, bool]:
    """Return ``(fsdp_unit, recurse)`` scoped as tightly as possible to text embeddings."""
    target_unit, recurse, _, _ = _locate_embedding_fsdp1_target(module)
    return target_unit, recurse


def _resolve_exact_embedding_module_weight(
    target_mod: torch.nn.Module, target_name: str | None
) -> tuple[str, torch.Tensor]:
    """Read the exact weight tensor from a previously selected embedding module."""
    unwrapped = _unwrap_module_wrappers(target_mod)
    resolved_name = target_name or "embed_tokens.weight"
    emb_weight = getattr(unwrapped, "weight", None)
    if isinstance(emb_weight, torch.Tensor):
        return resolved_name, validate_embedding_weight(emb_weight, label=resolved_name)
    return resolve_embedding_parameter(unwrapped)


def validate_embedding_weight(weight: Any, *, label: str = "embedding") -> torch.Tensor:
    if (
        not torch.is_tensor(weight)
        or weight.dim() != 2
        or not torch.is_floating_point(weight)
    ):
        shape = tuple(weight.shape) if torch.is_tensor(weight) else None
        raise ValueError(
            f"{label} must be a 2D floating tensor, got {type(weight).__name__} "
            f"shape={shape} dtype={getattr(weight, 'dtype', None)}"
        )
    return weight


def extract_embedding_from_named_tensors(
    named_tensors: Iterable[tuple[str, Any]],
) -> tuple[str, torch.Tensor]:
    """Select input ``embed_tokens.weight`` (never falling back to untied lm_head)."""
    canonical_hits: dict[str, tuple[str, torch.Tensor]] = {}
    suffix_hits: list[tuple[str, torch.Tensor]] = []
    seen_ids: set[int] = set()
    for raw_name, tensor in named_tensors:
        if not torch.is_tensor(tensor) or tensor.dim() != 2:
            continue
        name = str(raw_name)
        norm = _normalize_module_path(name)
        if norm in CANONICAL_EMBEDDING_PARAM_NAMES:
            canonical_hits.setdefault(norm, (name, tensor))
        elif is_embedding_param_name(norm) and id(tensor) not in seen_ids:
            seen_ids.add(id(tensor))
            suffix_hits.append((name, tensor))
    for canonical in CANONICAL_EMBEDDING_PARAM_NAMES:
        if canonical in canonical_hits:
            name, tensor = canonical_hits[canonical]
            return name, validate_embedding_weight(tensor, label=name)
    if len(suffix_hits) == 1:
        name, tensor = suffix_hits[0]
        return name, validate_embedding_weight(tensor, label=name)
    if len(suffix_hits) > 1:
        raise ValueError(
            f"Ambiguous embed_tokens parameters: {[k for k, _ in suffix_hits]}"
        )
    raise ValueError("Unable to locate input embedding parameter (embed_tokens.weight)")


def resolve_embedding_parameter(module: Any) -> tuple[str, torch.Tensor]:
    """Locate the 2D floating input embedding parameter on a model or wrapper.

    Matches ``_locate_input_embedding_module`` priority: direct ``nn.Embedding``,
    then ``get_input_embeddings()``, then canonical/unique ``embed_tokens.weight``.
    """
    if module is None:
        raise ValueError("Cannot resolve embed_tokens from a None module")
    for direct in (module, _unwrap_module_wrappers(module)):
        if isinstance(direct, torch.nn.Embedding):
            return "embed_tokens.weight", validate_embedding_weight(
                direct.weight, label="embed_tokens.weight"
            )
    named_parameters = getattr(module, "named_parameters", None)
    params: list[tuple[str, Any]] | None = None
    if callable(named_parameters):
        try:
            params = list(named_parameters(remove_duplicate=False))
        except TypeError:
            params = list(named_parameters())
    for cand in _iter_candidate_modules(module):
        getter = getattr(cand, "get_input_embeddings", None)
        if not callable(getter):
            continue
        try:
            emb_mod = getter()
        except Exception:  # noqa: BLE001
            continue
        emb_weight = getattr(_unwrap_module_wrappers(emb_mod), "weight", None)
        if isinstance(emb_weight, torch.Tensor) and emb_weight.dim() == 2:
            resolved_name = "embed_tokens.weight"
            if params is not None:
                for raw_name, param in params:
                    if param is emb_weight:
                        resolved_name = _normalize_module_path(str(raw_name)) or str(
                            raw_name
                        )
                        break
            return resolved_name, validate_embedding_weight(
                emb_weight, label=resolved_name
            )
    if params is not None:
        return extract_embedding_from_named_tensors(params)
    raise ValueError(
        f"{type(module).__name__} does not expose a 2D floating embed_tokens.weight"
    )


def _find_vocab_mapping_buffers(
    module: Any,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    d2t_found: torch.Tensor | None = None
    t2d_found: torch.Tensor | None = None
    for cand in _iter_candidate_modules(module):
        if d2t_found is None:
            d2t = getattr(cand, "d2t", None)
            if (
                isinstance(d2t, torch.Tensor)
                and d2t.dim() == 1
                and not torch.is_floating_point(d2t)
                and d2t.dtype != torch.bool
            ):
                d2t_found = d2t.detach().to(device="cpu", dtype=torch.long)
        if t2d_found is None:
            t2d = getattr(cand, "t2d", None)
            if (
                isinstance(t2d, torch.Tensor)
                and t2d.dim() == 1
                and t2d.dtype == torch.bool
            ):
                t2d_found = t2d.detach().to(device="cpu")
    return d2t_found, t2d_found


def _resolve_d2t_target_ids(
    d2t: torch.Tensor,
    t2d: torch.Tensor | None,
    *,
    src_rows: int,
    tgt_rows: int,
) -> torch.Tensor:
    """Resolve draft-id -> target-id indices under EAGLE-3 offset ``d2t`` contract."""
    if int(d2t.numel()) != tgt_rows:
        raise ValueError(
            f"Reduced draft vocabulary d2t length mismatch: len(d2t)={int(d2t.numel())}, target_rows={tgt_rows}"
        )
    target_ids = torch.arange(tgt_rows, dtype=torch.long) + d2t.to(dtype=torch.long)
    if tgt_rows > 0:
        min_id, max_id = int(target_ids.min().item()), int(target_ids.max().item())
        if min_id < 0 or max_id >= src_rows:
            raise ValueError(
                f"Reduced draft vocabulary d2t resolves out-of-range target ids for source_vocab={src_rows}: min={min_id}, max={max_id}"
            )
        if int(torch.unique(target_ids).numel()) != tgt_rows:
            raise ValueError(
                "Reduced draft vocabulary d2t resolves duplicate target token ids"
            )
    if t2d is not None:
        if int(t2d.numel()) != src_rows or int(t2d.sum().item()) != tgt_rows:
            raise ValueError(
                f"Reduced draft vocabulary t2d shape/count mismatch with source_vocab={src_rows}, target_rows={tgt_rows}"
            )
        if tgt_rows > 0 and not bool(t2d[target_ids].all().item()):
            raise ValueError(
                "Reduced draft vocabulary d2t offsets disagree with t2d mask"
            )
    return target_ids.contiguous()


def _extract_actor_embedding_snapshot_with_name(
    module: Any,
    *,
    rank: int | None = 0,
) -> tuple[str, dict[str, Any] | None]:
    """Gather a detached full-vocab CPU snapshot while retaining the resolved name."""

    def _finalize(name: str, full_weight: torch.Tensor) -> dict[str, Any] | None:
        if rank not in (None, 0):
            return None
        return {
            "name": name,
            "weight": full_weight.detach().to(device="cpu", copy=True).contiguous(),
            "source_vocab_size": int(full_weight.shape[0]),
        }

    if is_fsdp1_module(module):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        target_unit, recurse, target_mod, target_name = _locate_embedding_fsdp1_target(
            module
        )
        with FSDP.summon_full_params(target_unit, writeback=False, recurse=recurse):
            if target_mod is not None:
                name, weight = _resolve_exact_embedding_module_weight(
                    target_mod, target_name
                )
            else:
                name, weight = resolve_embedding_parameter(module)
            return name, _finalize(name, weight)

    name, weight = resolve_embedding_parameter(module)
    if callable(getattr(weight, "full_tensor", None)):
        tensor = weight.detach()
        mesh_dev = getattr(getattr(tensor, "device_mesh", None), "device_type", None)
        if (
            mesh_dev is not None
            and callable(getattr(tensor, "to_local", None))
            and tensor.to_local().device.type != mesh_dev
        ):
            tensor = tensor.to(device=torch.device(mesh_dev))
        return name, _finalize(name, tensor.full_tensor())
    return name, _finalize(name, weight)


def extract_actor_embedding_snapshot(
    module: Any,
    *,
    rank: int | None = 0,
) -> dict[str, Any] | None:
    """Gather a detached full-vocab CPU snapshot of actor input embeddings."""
    _, snap = _extract_actor_embedding_snapshot_with_name(module, rank=rank)
    return snap


def extract_actor_embedding_weight(
    module: Any,
    *,
    rank: int | None = 0,
) -> tuple[str, torch.Tensor | None]:
    """Gather a detached CPU tensor of the actor's input embedding weight."""
    name, snap = _extract_actor_embedding_snapshot_with_name(module, rank=rank)
    return name, (None if snap is None else snap["weight"])


def _is_dtensor(tensor: Any) -> bool:
    return (
        callable(getattr(tensor, "to_local", None))
        and getattr(tensor, "device_mesh", None) is not None
    )


def _dtensor_sharded_dims(placements: tuple[Any, ...]) -> list[int]:
    shard_cls = replicate_cls = None
    for mod_path in (
        "torch.distributed.tensor.placement_types",
        "torch.distributed._tensor.placement_types",
    ):
        try:
            mod = __import__(mod_path, fromlist=["Shard", "Replicate"])
            shard_cls, replicate_cls = mod.Shard, mod.Replicate
            break
        except ImportError:
            continue
    sharded: list[int] = []
    for dim_idx, p in enumerate(placements):
        if (shard_cls is not None and isinstance(p, shard_cls)) or (
            callable(getattr(p, "is_shard", None)) and bool(p.is_shard())
        ):
            sharded.append(dim_idx)
        elif not (
            (replicate_cls is not None and isinstance(p, replicate_cls))
            or (callable(getattr(p, "is_replicate", None)) and bool(p.is_replicate()))
        ):
            raise NotImplementedError(
                f"Unsupported DTensor placement: {type(p).__name__}"
            )
    return sharded


def _compute_dtensor_local_bounds(
    global_shape: tuple[int, ...],
    mesh: Any,
    placements: tuple[Any, ...],
    sharded_dims: list[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    try:
        from torch.distributed.tensor._utils import (
            compute_local_shape_and_global_offset,
        )

        local_shape, global_offset = compute_local_shape_and_global_offset(
            global_shape, mesh, placements
        )
        return tuple(int(v) for v in local_shape), tuple(int(v) for v in global_offset)
    except Exception:  # noqa: BLE001
        pass
    shape, offset = [int(v) for v in global_shape], [0] * len(global_shape)
    coords = tuple(int(c) for c in mesh.get_coordinate())
    for mesh_dim in sharded_dims:
        tdim = int(placements[mesh_dim].dim)
        chunks = int(mesh.size(mesh_dim))
        size = shape[tdim]
        chunk_size = (size + chunks - 1) // chunks
        start = min(coords[mesh_dim] * chunk_size, size)
        offset[tdim] += start
        shape[tdim] = min(start + chunk_size, size) - start
    return tuple(shape), tuple(offset)


def _chunked_copy_and_diff(
    target_tensor: torch.Tensor,
    source_tensor: torch.Tensor,
    *,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy ``source_tensor`` into ``target_tensor`` in bounded row chunks."""
    rows = int(source_tensor.shape[0])
    cols = int(source_tensor.shape[1]) if source_tensor.dim() == 2 else 1
    sq_sum, max_abs = 0.0, 0.0
    if rows == 0 or cols == 0:
        return torch.tensor(0.0, dtype=torch.float64), torch.tensor(
            0.0, dtype=torch.float64
        )
    chunk_rows = max(
        1, int(chunk_bytes) // max(cols * max(int(target_tensor.element_size()), 4), 1)
    )
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        src_chunk = source_tensor[start:end].to(
            device=target_tensor.device, dtype=target_tensor.dtype
        )
        tgt_chunk = target_tensor[start:end]
        diff = src_chunk.detach().float() - tgt_chunk.detach().float()
        sq_sum += float(diff.pow(2).sum().detach().cpu().item())
        max_abs = max(max_abs, float(diff.abs().max().detach().cpu().item()))
        del diff
        tgt_chunk.copy_(src_chunk, non_blocking=False)
        del src_chunk
    return torch.tensor(sq_sum, dtype=torch.float64), torch.tensor(
        max_abs, dtype=torch.float64
    )


def _copy_into_dtensor_embedding(
    target_weight: Any,
    source_weight: torch.Tensor,
    *,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
) -> tuple[float, float]:
    mesh = getattr(target_weight, "device_mesh", None)
    placements = tuple(getattr(target_weight, "placements", ()))
    if mesh is None or not placements:
        raise NotImplementedError("Target embedding DTensor lacks mesh or placements")
    sharded_dims = _dtensor_sharded_dims(placements)
    local_target = target_weight.to_local()
    local_shape, offset = _compute_dtensor_local_bounds(
        tuple(int(d) for d in target_weight.shape), mesh, placements, sharded_dims
    )
    if tuple(local_target.shape) != tuple(local_shape):
        raise RuntimeError(
            f"DTensor local shard shape mismatch: {tuple(local_target.shape)} != {tuple(local_shape)}"
        )
    r0, c0 = int(offset[0]), int(offset[1])
    r1, c1 = r0 + int(local_shape[0]), c0 + int(local_shape[1])
    ov0, ov1 = max(r0, 0), min(r1, int(source_weight.shape[0]))
    if ov1 > ov0 and c1 > c0:
        sq_diff, max_abs = _chunked_copy_and_diff(
            local_target[ov0 - r0 : ov1 - r0],
            source_weight[ov0:ov1, c0:c1],
            chunk_bytes=chunk_bytes,
        )
    else:
        sq_diff = torch.tensor(0.0, dtype=torch.float64)
        max_abs = torch.tensor(0.0, dtype=torch.float64)
    if target_weight.is_leaf:
        target_weight.requires_grad_(False)
    if dist.is_initialized() and sharded_dims:
        mesh_dev = getattr(mesh, "device_type", None)
        for dim_idx in sharded_dims:
            if int(mesh.size(dim_idx)) <= 1:
                continue
            group = mesh.get_group(dim_idx)
            try:
                backend = str(dist.get_backend(group)).lower()
            except Exception:  # noqa: BLE001
                backend = ""
            if backend == "gloo":
                rdev = torch.device("cpu")
            elif local_target.device.type != "cpu":
                rdev = local_target.device
            else:
                rdev = torch.device(mesh_dev) if mesh_dev else torch.device("cpu")
            rdtype = torch.float32 if rdev.type == "npu" else torch.float64
            sq_buf, max_buf = sq_diff.to(rdev, rdtype), max_abs.to(rdev, rdtype)
            dist.all_reduce(sq_buf, op=dist.ReduceOp.SUM, group=group)
            dist.all_reduce(max_buf, op=dist.ReduceOp.MAX, group=group)
            sq_diff, max_abs = (
                sq_buf.cpu().to(torch.float64),
                max_buf.cpu().to(torch.float64),
            )
    return float(sq_diff.sqrt().item()), float(max_abs.item())


def apply_target_embedding_weight(
    drafter_model: Any,
    source_weight: torch.Tensor,
    *,
    trains_draft_embeddings: bool = False,
    global_step: int | None = None,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
) -> dict[str, Any]:
    """Copy full-vocab actor input embeddings into a frozen drafter model."""
    ensure_frozen_draft_embeddings(trains_draft_embeddings)
    source = validate_embedding_weight(source_weight, label="source embedding")
    if is_fsdp1_module(drafter_model):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        target_unit, recurse, target_mod, target_name = _locate_embedding_fsdp1_target(
            drafter_model
        )
        with FSDP.summon_full_params(target_unit, writeback=True, recurse=recurse):
            resolved = (
                _resolve_exact_embedding_module_weight(target_mod, target_name)
                if target_mod is not None
                else resolve_embedding_parameter(drafter_model)
            )
            return _apply_resolved_embedding(
                drafter_model,
                source,
                global_step,
                chunk_bytes=chunk_bytes,
                resolved_target=resolved,
            )
    return _apply_resolved_embedding(
        drafter_model, source, global_step, chunk_bytes=chunk_bytes
    )


def _apply_resolved_embedding(
    drafter_model: Any,
    source_weight: torch.Tensor,
    global_step: int | None,
    *,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
    resolved_target: tuple[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    target_name, target_weight = (
        resolved_target
        if resolved_target is not None
        else resolve_embedding_parameter(drafter_model)
    )
    src_rows, src_cols = int(source_weight.shape[0]), int(source_weight.shape[1])
    tgt_rows, tgt_cols = int(target_weight.shape[0]), int(target_weight.shape[1])
    if src_cols != tgt_cols:
        raise ValueError(
            f"Target-to-drafter embedding shape mismatch: source={tuple(source_weight.shape)}, target={tuple(target_weight.shape)}"
        )

    padded_rows = 0
    effective_source = source_weight.detach()

    if src_rows < tgt_rows:
        padded_rows = tgt_rows - src_rows
    elif src_rows > tgt_rows:
        d2t, t2d = _find_vocab_mapping_buffers(drafter_model)
        if d2t is not None:
            target_ids = _resolve_d2t_target_ids(
                d2t, t2d, src_rows=src_rows, tgt_rows=tgt_rows
            )
            effective_source = effective_source.index_select(
                0, target_ids.to(device=effective_source.device)
            )
            src_rows = int(effective_source.shape[0])
        elif t2d is not None:
            raise ValueError(
                "Reduced draft vocabulary exposes t2d mask without d2t mapping buffer: "
                "requires d2t (target_id = draft_id + d2t[draft_id])"
            )
        else:
            raise ValueError(
                "Target-to-drafter embedding vocabulary expansion is unsupported "
                f"without a d2t mapping buffer: source={tuple(source_weight.shape)}, "
                f"target={tuple(target_weight.shape)}"
            )

    with torch.no_grad():
        if _is_dtensor(target_weight):
            l2_diff, max_abs_diff = _copy_into_dtensor_embedding(
                target_weight, effective_source, chunk_bytes=chunk_bytes
            )
        else:
            sq_diff, max_abs = _chunked_copy_and_diff(
                target_weight[:src_rows], effective_source, chunk_bytes=chunk_bytes
            )
            l2_diff, max_abs_diff = float(sq_diff.sqrt().item()), float(max_abs.item())
            if target_weight.is_leaf:
                target_weight.requires_grad_(False)

    return {
        "accepted": True,
        "applied": True,
        "pending": False,
        "deferred": False,
        "global_step": global_step,
        "name": target_name,
        "shape": tuple(int(d) for d in target_weight.shape),
        "padded_rows": padded_rows,
        "l2_diff": l2_diff,
        "max_abs_diff": max_abs_diff,
    }


def _flatten_records(results: Any) -> list[Any]:
    flat: list[Any] = []
    stack = [results]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
        elif item is not None:
            flat.append(item)
    return flat


def aggregate_embedding_sync_metrics(
    results: Any,
    *,
    elapsed_sec: float = 0.0,
    expected_workers: Sequence[str] | None = None,
) -> dict[str, float | int]:
    """Aggregate worker acknowledgements with strict all-owning-replica accounting."""
    expected_set = {str(w) for w in expected_workers} if expected_workers else None
    dedup: dict[str, dict[str, Any]] = {}
    anonymous: list[dict[str, Any]] = []
    malformed = 0

    for rec in _flatten_records(results):
        if not isinstance(rec, dict):
            malformed += 1
            continue
        wid = rec.get("worker_id")
        wstr = str(wid) if wid is not None else None
        if (
            not rec.get("accepted")
            and rec.get("reason") in _NON_OWNING_SKIP_REASONS
            and (expected_set is None or wstr not in expected_set)
        ):
            continue
        if wstr is None:
            anonymous.append(rec)
        elif wstr not in dedup or (
            bool(rec.get("accepted")),
            bool(rec.get("applied")),
        ) > (bool(dedup[wstr].get("accepted")), bool(dedup[wstr].get("applied"))):
            dedup[wstr] = rec

    acked_w: set[str] = set()
    applied_w: set[str] = set()
    applied_recs: list[dict[str, Any]] = []
    n_acked = n_applied = failed = 0
    for wstr, rec in [*dedup.items(), *((None, r) for r in anonymous)]:
        if rec.get("accepted"):
            n_acked += 1
            if wstr is not None:
                acked_w.add(wstr)
            if rec.get("applied"):
                n_applied += 1
                if wstr is not None:
                    applied_w.add(wstr)
                applied_recs.append(rec)
        else:
            failed += 1

    if expected_set is not None:
        n_expected = len(expected_set)
        n_acked = len(acked_w & expected_set)
        n_applied = len(applied_w & expected_set)
        n_failed = max(malformed + failed, len(expected_set - acked_w))
    else:
        n_expected = len(dedup) + len(anonymous) + malformed
        n_failed = malformed + failed

    all_staged = n_expected > 0 and n_failed == 0 and n_acked == n_expected
    all_applied = n_expected > 0 and n_failed == 0 and n_applied == n_expected
    if n_failed > 0:
        logger.warning(
            "[drafter target embedding sync] partial/failed ACK: acked=%s applied=%s expected=%s failed=%s",
            n_acked,
            n_applied,
            n_expected,
            n_failed,
        )

    metrics: dict[str, float | int] = {
        "drafter/embed_staged": int(all_staged),
        "drafter/embed_applied": int(all_applied),
        "drafter/embed_skipped": int(n_expected == 0),
        "drafter/embed_synced": int(all_applied),
        "drafter/embed_sync_n_acked": int(n_acked),
        "drafter/embed_sync_n_expected": int(n_expected),
        "drafter/embed_sync_n_failed": int(n_failed),
        "timing_s/drafter_sync_target_embeddings": float(elapsed_sec),
    }
    for src_key, dst_key, cast_fn in (
        ("l2_diff", "drafter/embed_sync_l2_diff", float),
        ("max_abs_diff", "drafter/embed_sync_max_abs_diff", float),
        ("padded_rows", "drafter/embed_sync_padded_rows", int),
        ("global_step", "drafter/embed_sync_applied_version", int),
    ):
        vals = [cast_fn(r[src_key]) for r in applied_recs if r.get(src_key) is not None]
        if vals:
            metrics[dst_key] = max(vals)
    return metrics
