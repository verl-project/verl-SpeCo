# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Trainer backend for the DSV4-Flash DSpark drafter.

Extends :class:`DSparkTrainerBackend` and swaps the DFlash transformer stack for
the DeepSeek-V4-Flash sparse backbone (latent attention + sink + MoE + mHC).
Independent (standalone / offline feature-store) training only; online
co-training is intentionally out of scope.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from copy import deepcopy

import torch

from verl_speco.backends.dspark_trainer_backend import (
    DSparkTrainerBackend,
    DSparkTrainingModel,
)
from verl.utils.device import get_device_name, get_torch_device

from verl_speco.models.dsv4_dspark import DSV4DSparkConfig, DSV4DSparkDraftModel
from verl_speco.models.dsv4_dspark.weights import (
    check_embedding_alias_conflict,
    is_released_drafter_key,
    map_released_key,
    scan_released_index_shards,
    select_confidence_head_stage,
    single_instance_key_rank,
    stage_of_released_key,
)
from verl_speco.standalone_layer_ids import (
    canonical_dsv4_variant,
    drafter_variant_from_config,
    flatten_released_config,
    resolve_checkpoint_layer_ids,
)
from verl_speco.trainer.checkpoint import log_drafter_checkpoint_step

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _training_variant(training_cfg) -> str | None:
    """Resolve/validate an explicit DSV4 variant from trainer config."""

    raw = training_cfg.get("dsv4_dspark_variant")
    if raw is None:
        return None
    token = str(raw).strip().lower()
    if not token or token == "auto":
        return None
    canonical = canonical_dsv4_variant(token)
    if canonical is None:
        raise ValueError(
            f"Unsupported dsv4_dspark_variant={raw!r}; expected 'auto', 'v4', or 'v41'."
        )
    return canonical


def _target_variant(target_hf_config) -> str | None:
    """Infer the DSV4 variant from a target HF config (including text_config)."""

    canonical = canonical_dsv4_variant(getattr(target_hf_config, "model_type", None))
    if canonical is not None:
        return canonical
    text_config = getattr(target_hf_config, "text_config", None)
    if text_config is not None and text_config is not target_hf_config:
        return canonical_dsv4_variant(getattr(text_config, "model_type", None))
    return None


_DRAFT_MODEL_KEY_PREFIXES = (
    "_orig_mod.draft_model.",
    "module.draft_model.",
    "draft_model.",
    "module.",
)


def _strip_draft_model_prefix(key: str) -> str:
    for prefix in _DRAFT_MODEL_KEY_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _is_non_mtp_topology_key(key: str) -> bool:
    """Return whether *key* is needed to infer a non-mtp drafter topology."""
    key = _strip_draft_model_prefix(key)
    return key in (
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "embed_tokens.weight",
    ) or key.startswith(("markov_head.", "confidence_head."))


@contextmanager
def _temporary_rng_seed():
    """Pin initialization RNG without polluting process/device RNG state."""
    cpu_state = torch.get_rng_state()
    torch_device = None
    device_states = None
    device_states_are_all = False
    if get_device_name() != "cpu":
        torch_device = get_torch_device()
        try:
            device_states = torch_device.get_rng_state_all()
            device_states_are_all = True
        except (AttributeError, RuntimeError):
            try:
                device_states = [torch_device.get_rng_state()]
            except (AttributeError, RuntimeError):
                device_states = None
    try:
        torch.manual_seed(0xD5A4)
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if torch_device is not None and device_states is not None:
            try:
                if device_states_are_all:
                    torch_device.set_rng_state_all(device_states)
                else:
                    torch_device.set_rng_state(device_states[0])
            except (AttributeError, RuntimeError):
                logger.warning(
                    "Failed to restore device RNG state after draft model initialization"
                )


class _DSV4TrainingCfgView:
    """Read ``dspark_*`` keys through their ``dsv4_dspark_*`` spelling.

    The shared DSpark confidence-head resolver in
    :class:`DSparkTrainerBackend` looks up ``dspark_confidence_*`` keys. DSV4
    stores the same knobs under ``dsv4_dspark_confidence_*``; this view lets the
    shared resolver run unchanged while reading the DSV4 keys when present.
    """

    def __init__(self, source):
        self._source = source

    def get(self, key, default=None):
        if isinstance(key, str) and key.startswith("dspark_"):
            dsv4_value = self._source.get("dsv4_" + key, None)
            if dsv4_value is not None:
                return dsv4_value
        return self._source.get(key, default)


_SAFETENSORS_DTYPE_TO_TORCH = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
    "F8_E5M2": getattr(torch, "float8_e5m2", None),
    "F8_E8M0": getattr(torch, "float8_e8m0fnu", None),
}


def _to_torch_dtype(dtype):
    """Map a safetensors dtype (string or already a torch dtype) to torch."""
    if isinstance(dtype, torch.dtype):
        return dtype
    return _SAFETENSORS_DTYPE_TO_TORCH.get(str(dtype), dtype)


class _TensorMeta:
    """Shape/dtype-only stand-in for a tensors read from a safetensors header.

    Supports the small surface the config-normalisation code touches
    (``shape``/``ndim``/``size``/``numel``) without materialising the tensor.
    """

    __slots__ = ("shape", "dtype")

    def __init__(self, shape, dtype) -> None:
        self.shape = tuple(int(dim) for dim in shape)
        self.dtype = dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def size(self, dim: int | None = None):
        return self.shape if dim is None else self.shape[dim]

    def numel(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count


class DSV4DSparkTrainerBackend(DSparkTrainerBackend):
    """DSV4-Flash DSpark sparse-backbone drafter backend."""

    @property
    def model_type(self):
        return "dsv4_dspark"

    def _released_load_ep_context(self, drafter_config):
        """Expert-parallel context for :func:`load_released_draft`.

        ``DrafterBaseTrainer`` configures ``moe_ep`` immediately before
        ``build_model``, so the ambient ``moe_ep._EP`` context is authoritative
        and fresh; this only validates the training config against the
        checkpoint's ``dsv4_n_routed_experts`` and cross-checks the ambient
        slice size before handing out the rank/slice pair.
        """
        from verl_speco.backends.dsv4_ep_utils import (
            ensure_ep_divisible,
            is_ep_active,
            resolve_routed_expert_count,
        )
        from verl_speco.models.dsv4_dspark.backbone import moe_ep

        if not is_ep_active(self.config):
            return None, None
        n_experts = resolve_routed_expert_count(self.config, drafter_config)
        ambient = moe_ep._EP
        if ambient is None or ambient.size <= 1:
            return None, None
        experts_per_rank = ensure_ep_divisible(n_experts, ambient.size)
        if ambient.experts_per_rank != experts_per_rank:
            raise ValueError(
                f"DSV4 DSpark ambient EP context (experts_per_rank="
                f"{ambient.experts_per_rank}) disagrees with the training config "
                f"(n_routed_experts={n_experts} over {ambient.size} ranks -> "
                f"{experts_per_rank})"
            )
        return ambient.rank, ambient.experts_per_rank

    def _scan_drafter_index_shards(
        self, model_path: str
    ) -> tuple[dict[str, str], set[str], list[str]] | None:
        """Scan every ``*.index.json`` for released drafter keys.

        Returns ``(key -> shard file, shards, index_paths)`` or ``None`` when
        the directory has no ``*.index.json`` at all (callers fall back to
        their single-file logic). Delegates to the shared released-loader
        implementation so metadata, state-dict, and released loading cannot
        drift apart.
        """
        return scan_released_index_shards(model_path)

    def _load_draft_state_dict(self, model_path: str) -> dict:
        """Load only the drafter (``mtp.*``) tensors, whatever the index layout.

        Quantized DSV4 checkpoints may ship a separate main-model index, or a
        single combined index holding all ~100k target tensors plus ~7k drafter
        tensors across 75 shards (only ~11 carry drafter keys). The base loader
        rejects multiple ``*.index.json`` and otherwise reads every shard, so we
        select only the shards that contain drafter keys and merge across every
        index that carries them.
        """
        scanned = self._scan_drafter_index_shards(model_path)
        if scanned is None:
            return super()._load_draft_state_dict(model_path)
        key_to_shard, drafter_shards, index_paths = scanned

        if not any(key.startswith("mtp.") for key in key_to_shard):
            # A non-mtp checkpoint may still index a top-level embed alias
            # (``embed_tokens.weight``); that alone must not bypass the base
            # loader and starve it down to one embedding shard.
            if len(index_paths) == 1:
                # Single index without drafter keys: defer to the base loader so
                # non-mtp checkpoints keep working; build_model then falls back to
                # the DFlash checkpoint path.
                return super()._load_draft_state_dict(model_path)
            import json

            index_keys: dict[str, str] = {}
            for path in index_paths:
                try:
                    with open(path, encoding="utf-8") as f:
                        weight_map = json.load(f).get("weight_map", {})
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(weight_map, dict):
                    continue
                for key, value in weight_map.items():
                    if not isinstance(key, str) or not isinstance(value, str):
                        continue
                    shard = os.path.normpath(value)
                    previous = index_keys.get(key)
                    if previous is not None and previous != shard:
                        raise ValueError(
                            "DSV4 DSpark non-mtp checkpoint has conflicting "
                            f"index entries for {key!r}: {previous!r} vs {shard!r}"
                        )
                    index_keys[key] = shard
            if not index_keys:
                raise FileNotFoundError(
                    f"No usable index.json entries found in {model_path}"
                )
            merged_state_dict: dict = {}
            for shard_file in sorted(set(index_keys.values())):
                shard_name = os.path.normpath(shard_file)
                loaded = self._load_state_file(os.path.join(model_path, shard_file))
                for key, tensor in loaded.items():
                    assigned = index_keys.get(key)
                    if assigned is not None and assigned != shard_name:
                        # Ignore shadowed duplicate copies in unassigned shards.
                        continue
                    merged_state_dict[key] = tensor
            return merged_state_dict

        state_dict: dict = {}
        for shard_file in sorted(drafter_shards):
            shard_name = os.path.normpath(shard_file)
            loaded = self._load_state_file(os.path.join(model_path, shard_file))
            for key, tensor in loaded.items():
                if not is_released_drafter_key(key):
                    # A combined shard may also hold target-model tensors; this
                    # method is explicitly drafter-only.
                    continue
                if key_to_shard.get(key) != shard_name:
                    # Index-assigned drafter tensors are authoritative only from
                    # their assigned shard; ignore shadowed duplicates elsewhere.
                    continue
                state_dict[key] = tensor
        return state_dict

    def _load_draft_state_metadata(self, model_path: str) -> dict:
        """Return ``{key: _TensorMeta}`` for drafter/topology keys (shapes only).

        Reads the safetensors headers instead of the tensors, so a combined
        released checkpoint with ~100k target tensors does not get materialised
        just to infer the drafter topology. Released checkpoints return their
        ``mtp.*``/top-level keys; non-mtp checkpoints also return canonical
        topology keys (``fc.weight``, ``confidence_head.*``, ...). Returns ``{}``
        when no checkpoint tensors exist, letting the caller fall back to a full
        load.
        """
        import json

        from safetensors import safe_open

        key_to_shard = None
        index_paths: list[str] = []
        scanned = self._scan_drafter_index_shards(model_path)
        if scanned is None:
            candidate = os.path.join(model_path, "model.safetensors")
            if not os.path.exists(candidate):
                candidate = os.path.join(model_path, "quant_model_weights.safetensors")
            if not os.path.exists(candidate):
                return {}
            shards = {os.path.basename(candidate)}
            base_dir = model_path
            released_mode = None
        else:
            key_to_shard, shards, index_paths = scanned
            released_mode = any(key.startswith("mtp.") for key in key_to_shard)
            if not released_mode:
                # Non-mtp checkpoint: include canonical topology keys from every
                # index shard so fc/confidence shapes are available to config
                # normalization even when the config.json omits them.
                topology_to_shard: dict[str, str] = {}
                for path in index_paths:
                    try:
                        with open(path, encoding="utf-8") as f:
                            weight_map = json.load(f).get("weight_map", {})
                    except (OSError, json.JSONDecodeError) as exc:
                        raise ValueError(
                            f"DSV4 DSpark checkpoint has unreadable index {path!r}: {exc}"
                        ) from exc
                    if not isinstance(weight_map, dict):
                        continue
                    for key in weight_map:
                        if not isinstance(key, str) or not (
                            is_released_drafter_key(key)
                            or _is_non_mtp_topology_key(key)
                        ):
                            continue
                        shard = os.path.normpath(weight_map[key])
                        previous = topology_to_shard.get(key)
                        if previous is not None and previous != shard:
                            raise ValueError(
                                "DSV4 DSpark checkpoint has conflicting index "
                                f"entries for {key!r}: {previous!r} vs {shard!r}"
                            )
                        topology_to_shard[key] = shard
                key_to_shard = topology_to_shard
                shards = set(key_to_shard.values())
            if not shards:
                return {}
            base_dir = model_path

        metadata: dict = {}
        for shard in sorted(shards):
            shard_name = os.path.normpath(shard)
            if not shard_name.lower().endswith(".safetensors"):
                continue
            shard_path = os.path.join(base_dir, shard)
            if not os.path.exists(shard_path):
                assigned_key = next(
                    (
                        key
                        for key, assigned in (key_to_shard or {}).items()
                        if assigned == shard_name
                    ),
                    None,
                )
                detail = f" for key {assigned_key!r}" if assigned_key else ""
                raise FileNotFoundError(
                    "DSV4 DSpark checkpoint index references missing shard "
                    f"{shard_path}{detail}"
                )
            with safe_open(shard_path, framework="pt") as f:
                keys = list(f.keys())
                use_slice = hasattr(f, "get_slice")
                file_has_mtp = any(key.startswith("mtp.") for key in keys)
                include_topology = released_mode is False or (
                    released_mode is None and not file_has_mtp
                )
                for key in keys:
                    relevant = is_released_drafter_key(key) or (
                        include_topology and _is_non_mtp_topology_key(key)
                    )
                    if not relevant:
                        continue
                    if key_to_shard is not None and key_to_shard.get(key) != shard_name:
                        # Only use metadata from the index-assigned shard.
                        continue
                    if use_slice:
                        sl = f.get_slice(key)
                        shape, dtype = sl.get_shape(), sl.get_dtype()
                    else:
                        tensor = f.get_tensor(key)
                        shape, dtype = tuple(tensor.shape), tensor.dtype
                    metadata[key] = _TensorMeta(shape, _to_torch_dtype(dtype))
        check_embedding_alias_conflict(metadata)
        return metadata

    def _normalize_dspark_confidence_config(
        self, drafter_config, normalized_state, spec_model_path, training_cfg
    ):
        # Released drafter keys live under ``mtp.*``; the shared resolver looks
        # for the bare ``confidence_head.proj.*`` names, so surface them by
        # suffix before delegating.
        state = dict(normalized_state) if normalized_state else {}
        n_draft_layers = int(getattr(drafter_config, "num_hidden_layers", 3))
        variant = (
            canonical_dsv4_variant(getattr(drafter_config, "dsv4_dspark_variant", None))
            or "v4"
        )
        selected_stage = select_confidence_head_stage(state, n_draft_layers, variant)
        confidence_suffixes = (
            "confidence_head.proj.weight",
            "confidence_head.proj.bias",
        )
        # Drop released confidence keys that cannot be mapped (for example an
        # out-of-range ``mtp.2`` stage) or that belong to a non-selected stage.
        for key in list(state):
            if not key.startswith("mtp."):
                continue
            mapped = map_released_key(key, n_draft_layers, variant)
            if mapped not in confidence_suffixes:
                continue
            if stage_of_released_key(key) != selected_stage:
                del state[key]
        for key, value in list(state.items()):
            mapped = map_released_key(key, n_draft_layers, variant)
            if mapped in confidence_suffixes and mapped not in state:
                state[mapped] = value
        # The released DSV4 DSpark confidence head carries only the weight (no
        # bias key). The shared resolver requires both to recognise the head, so
        # synthesize a zero bias here; ``load_released_draft`` then zeroes the
        # model's bias so it matches the bias-less checkpoint.
        if (
            "confidence_head.proj.weight" in state
            and "confidence_head.proj.bias" not in state
        ):
            state["confidence_head.proj.bias"] = torch.zeros(1)
        return super()._normalize_dspark_confidence_config(
            drafter_config,
            state,
            spec_model_path,
            _DSV4TrainingCfgView(training_cfg),
        )

    def _normalize_dflash_config(
        self, drafter_config, target_hf_config, normalized_state, spec_model_path
    ):
        training_cfg = self.config.rollout.drafter.training
        source_cfg = getattr(drafter_config, "_source_checkpoint_config", None) or {}
        # DeepSeek-V4.1 nests the draft fields under ``text_config``; look there
        # too so the checkpoint's noise token is recognised and the training
        # default does not silently override it.
        source_text_cfg = source_cfg.get("text_config")
        source_text_cfg = source_text_cfg if isinstance(source_text_cfg, dict) else {}
        checkpoint_provides_mask = any(
            source_cfg.get(key) is not None or source_text_cfg.get(key) is not None
            for key in (
                "mask_token_id",
                "dspark_noise_token_id",
                "dsv4_dspark_mask_token_id",
            )
        )
        mask_token_id_cfg = training_cfg.get("dsv4_dspark_mask_token_id", None)
        if mask_token_id_cfg is not None and not checkpoint_provides_mask:
            # Fill in the training default only when the checkpoint config does
            # not already carry a noise token; the checkpoint's value wins.
            drafter_config.mask_token_id = int(mask_token_id_cfg)

        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        target_depth_value = getattr(
            target_text_config,
            "num_hidden_layers",
            getattr(drafter_config, "target_num_hidden_layers", None),
        )
        target_depth = (
            int(target_depth_value) if target_depth_value is not None else None
        )
        target_layer_ids_cfg = training_cfg.get("dsv4_dspark_target_layer_ids", None)
        flattened_source_cfg = (
            flatten_released_config(source_cfg)
            if isinstance(source_cfg, dict)
            else source_cfg
        )
        resolved_variant = canonical_dsv4_variant(
            getattr(drafter_config, "dsv4_dspark_variant", None)
        ) or drafter_variant_from_config(flattened_source_cfg)
        resolved_source_layer_ids = resolve_checkpoint_layer_ids(
            flattened_source_cfg,
            num_hidden_layers=target_depth,
            variant=resolved_variant,
        )
        checkpoint_layer_ids: list[int] | None = None
        nested_checkpoint_key: str | None = None
        if resolved_source_layer_ids is not None:
            checkpoint_layer_ids = list(resolved_source_layer_ids.decoder_ids)
            if resolved_source_layer_ids.legacy_migrated:
                logger.warning(
                    "DSV4 DSpark: migrating legacy output-index "
                    "target_layer_ids=%s -> decoder IDs=%s.",
                    list(resolved_source_layer_ids.raw_ids),
                    checkpoint_layer_ids,
                )
            # The config loader may have lifted an output-indexed alias
            # verbatim; the shared parser's decoder IDs are authoritative.
            drafter_config.target_layer_ids = list(checkpoint_layer_ids)
        else:
            checkpoint_layer_ids = getattr(drafter_config, "target_layer_ids", None)
            if checkpoint_layer_ids is None:
                # Programmatically built configs may declare the selection in a
                # nested child without a raw source checkpoint config.
                for child_key in ("dflash_config", "dsv4_dspark_config"):
                    child = getattr(drafter_config, child_key, None)
                    if not isinstance(child, dict):
                        continue
                    nested_ids = child.get("target_layer_ids")
                    if nested_ids is None:
                        nested_ids = child.get("dspark_target_layer_ids")
                    if nested_ids is not None:
                        checkpoint_layer_ids = list(nested_ids)
                        nested_checkpoint_key = child_key
                        break
            if checkpoint_layer_ids is not None:
                checkpoint_layer_ids = [
                    int(layer_id) for layer_id in checkpoint_layer_ids
                ]
        if nested_checkpoint_key is not None and checkpoint_layer_ids is not None:
            # Lift the nested selection to the top-level field so the shared
            # DFlash normalizer (which only checks dflash_config) sees it.
            drafter_config.target_layer_ids = list(checkpoint_layer_ids)
            nested_child = getattr(drafter_config, nested_checkpoint_key, None)
            if isinstance(nested_child, dict):
                nested_child["target_layer_ids"] = list(checkpoint_layer_ids)
                if "dspark_target_layer_ids" in nested_child:
                    nested_child["dspark_target_layer_ids"] = list(checkpoint_layer_ids)
        if target_layer_ids_cfg is not None and checkpoint_layer_ids is None:
            # Only fill in the default selection when the checkpoint config does
            # not already carry one; a checkpoint's own selection wins. The
            # training default is always a decoder-index selection, so validate
            # it against the target depth before applying it.
            default_target_layer_ids = [
                int(layer_id) for layer_id in target_layer_ids_cfg
            ]
            target_text_config = getattr(
                target_hf_config, "text_config", target_hf_config
            )
            target_num_hidden_layers = getattr(
                target_text_config, "num_hidden_layers", None
            )
            if target_num_hidden_layers is not None and any(
                layer_id < 0 or layer_id >= int(target_num_hidden_layers)
                for layer_id in default_target_layer_ids
            ):
                raise ValueError(
                    f"DSV4 DSpark target_layer_ids={default_target_layer_ids} "
                    "(training default) is out of range for the "
                    f"{int(target_num_hidden_layers)}-layer target; set the "
                    "correct decoder-layer IDs instead of relying on the default."
                )
            drafter_config.target_layer_ids = default_target_layer_ids
        elif (
            target_layer_ids_cfg is not None
            and checkpoint_layer_ids is not None
            and list(target_layer_ids_cfg) != list(checkpoint_layer_ids)
        ):
            # A checkpoint-provided selection intentionally wins over the
            # training override; make that visible instead of letting a user
            # edit ``dsv4_dspark_target_layer_ids`` and wonder why nothing
            # changed.
            logger.warning(
                "DSV4 DSpark: checkpoint config provides target_layer_ids=%s; "
                "ignoring the training override dsv4_dspark_target_layer_ids=%s "
                "(the checkpoint selection wins).",
                list(checkpoint_layer_ids),
                list(target_layer_ids_cfg),
            )
        if (
            training_cfg.get("dsv4_dspark_num_target_layers", None) is not None
            and getattr(drafter_config, "num_context_layers", None) is None
        ):
            drafter_config.num_context_layers = int(
                training_cfg["dsv4_dspark_num_target_layers"]
            )
        if normalized_state:
            n_draft_layers = int(getattr(drafter_config, "num_hidden_layers", 3))
            fc_key = min(
                (
                    key
                    for key in normalized_state
                    if isinstance(key, str)
                    and map_released_key(key, n_draft_layers) == "fc.weight"
                ),
                key=lambda key: single_instance_key_rank(
                    key, "fc.weight", n_draft_layers
                ),
                default=None,
            )
            if fc_key and fc_key in normalized_state:
                fc_w = normalized_state[fc_key]
                if fc_w.ndim == 2 and fc_w.size(0) > 0:
                    target_hs = int(
                        getattr(
                            getattr(target_hf_config, "text_config", target_hf_config),
                            "hidden_size",
                            getattr(
                                drafter_config,
                                "target_hidden_size",
                                drafter_config.hidden_size,
                            ),
                        )
                    )
                    inferred = fc_w.size(1) // target_hs
                    if fc_w.size(1) % target_hs != 0:
                        raise ValueError(
                            f"DSV4 DSpark {fc_key} input dim "
                            f"{int(fc_w.size(1))} is not divisible by "
                            f"target_hidden_size={target_hs}; cannot infer "
                            "num_context_layers."
                        )
                    if inferred > 0 and inferred != getattr(
                        drafter_config, "num_context_layers", 0
                    ):
                        logger.info(
                            "DSV4 DSpark: inferring num_context_layers=%d from %s shape %s",
                            inferred,
                            fc_key,
                            tuple(fc_w.shape),
                        )
                        drafter_config.num_context_layers = inferred
        normalized = super()._normalize_dflash_config(
            drafter_config,
            target_hf_config,
            normalized_state,
            spec_model_path,
        )
        if target_layer_ids_cfg is None and checkpoint_layer_ids is None:
            target_depth = int(getattr(normalized, "target_num_hidden_layers", 0) or 0)
            num_context_layers = int(getattr(normalized, "num_context_layers", 0) or 0)
            default_target_layer_ids = list(
                range(target_depth - num_context_layers, target_depth)
            )
            if (
                target_depth <= 0
                or num_context_layers <= 0
                or any(
                    layer_id < 0 or layer_id >= target_depth
                    for layer_id in default_target_layer_ids
                )
            ):
                raise ValueError(
                    "DSV4 DSpark cannot derive default target_layer_ids for "
                    f"{num_context_layers} context layers from a {target_depth}-layer "
                    "target; set dsv4_dspark_target_layer_ids explicitly."
                )
            normalized.target_layer_ids = default_target_layer_ids
        return normalized

    def _resolve_draft_depth(self, training_cfg) -> int:
        """Resolve the number of draft layers.

        The released checkpoint config is the *target* config (``deepseek_v4``)
        plus a ``dspark_*`` draft section; its ``num_hidden_layers`` is the
        TARGET depth (e.g. 43), so it must never be used as the draft depth. The
        draft depth always comes from the training config.
        """
        return int(training_cfg.get("dsv4_dspark_num_hidden_layers", 3))

    def _build_fallback_config(self, target_hf_config):
        training_cfg = self.config.rollout.drafter.training
        target_text_config = getattr(target_hf_config, "text_config", target_hf_config)
        # Architecture variant for the random-init (no checkpoint config) path.
        # An explicit training override wins; otherwise infer from the target
        # config model_type so the fallback agrees with the launcher's
        # auto-detection. Unknown/undeclared targets keep the V4 default.
        variant = (
            _training_variant(training_cfg) or _target_variant(target_hf_config) or "v4"
        )
        is_v41 = variant == "v41"
        bb = {
            "q_lora_rank": 1280 if is_v41 else 1024,
            "o_lora_rank": 1024,
            # DeepSeek-V4.1's draft MoE is narrower than the target MoE.
            "n_routed_experts": 128 if is_v41 else 256,
            "n_activated_experts": 3 if is_v41 else 6,
            "moe_inter_dim": 2304 if is_v41 else 2048,
        }
        # DeepSeek-V4.1's draft layers are pure sliding-window (window 128) with
        # plain RoPE; DeepSeek-V4 keeps the sink-attention / YaRN defaults.
        extra: dict = (
            {"use_sliding_window": True, "sliding_window": 128} if is_v41 else {}
        )

        def _pick(key: str, default):
            """Variant default, unless the config sets the key explicitly.

            The shared ``speco_base.yaml`` leaves these variant-dependent dims
            ``null`` so a V4.1 run does not inherit the V4 defaults; a non-null
            value is treated as an explicit override.
            """
            value = training_cfg.get(key)
            return default if value is None else value

        hidden_size_cfg = training_cfg.get("dsv4_dspark_hidden_size", None)
        hidden_size = int(
            hidden_size_cfg
            if hidden_size_cfg is not None
            else target_text_config.hidden_size
        )
        num_context_layers = int(training_cfg.get("dsv4_dspark_num_target_layers", 3))
        target_num_hidden_layers = int(
            getattr(target_text_config, "num_hidden_layers", 43)
        )
        mask_token_id_cfg = training_cfg.get("dsv4_dspark_mask_token_id", None)
        if mask_token_id_cfg is None:
            # The released drafter uses a dedicated noise token (128799 for
            # DeepSeek-V4-Flash). Falling back to ``vocab_size - 1`` silently
            # produces the wrong noise embedding, so fail closed instead.
            raise ValueError(
                "dsv4_dspark_mask_token_id must be set (128799 for "
                "DeepSeek-V4-Flash DSpark); refusing to fall back to vocab_size-1."
            )
        mask_token_id = int(mask_token_id_cfg)
        target_layer_ids = training_cfg.get("dsv4_dspark_target_layer_ids", None)
        if target_layer_ids is None:
            # The released DSpark drafter taps the target's LAST
            # ``num_context_layers`` decoder layers; the DFlash uniform-spacing
            # convention would silently train on the wrong auxiliary layers.
            target_layer_ids = list(
                range(
                    target_num_hidden_layers - num_context_layers,
                    target_num_hidden_layers,
                )
            )
        target_layer_ids = [int(layer_id) for layer_id in target_layer_ids]
        # Fail closed on out-of-range decoder indices: e.g. the shared default
        # ``[40, 41, 42]`` is valid for a 43-layer DeepSeek-V4 target but points
        # past the end of a 40-layer target.
        if any(
            layer_id < 0 or layer_id >= target_num_hidden_layers
            for layer_id in target_layer_ids
        ):
            raise ValueError(
                f"dsv4_dspark_target_layer_ids={target_layer_ids} is out of "
                f"range for the {target_num_hidden_layers}-layer target "
                "(indices must be in "
                f"[0, {target_num_hidden_layers - 1}]); set the correct "
                "target-layer IDs explicitly."
            )
        if is_v41 and training_cfg.get("dsv4_dspark_backbone_rope_factor") is not None:
            logger.warning(
                "DSV4 DSpark: ignoring dsv4_dspark_backbone_rope_factor=%s for "
                "the v41 variant — its draft layers are pure sliding-window "
                "with PLAIN RoPE, so serving forces factor=1.0.",
                training_cfg.get("dsv4_dspark_backbone_rope_factor"),
            )
        return DSV4DSparkConfig(
            hidden_size=hidden_size,
            intermediate_size=int(
                getattr(target_text_config, "intermediate_size", hidden_size * 4)
            ),
            num_hidden_layers=int(training_cfg.get("dsv4_dspark_num_hidden_layers", 3)),
            num_attention_heads=int(target_text_config.num_attention_heads),
            num_key_value_heads=int(
                getattr(
                    target_text_config,
                    "num_key_value_heads",
                    target_text_config.num_attention_heads,
                )
            ),
            vocab_size=int(target_text_config.vocab_size),
            rms_norm_eps=float(getattr(target_text_config, "rms_norm_eps", 1e-6)),
            max_position_embeddings=int(
                getattr(target_text_config, "max_position_embeddings", 32768)
            ),
            rope_theta=float(getattr(target_text_config, "rope_theta", 10000.0)),
            num_target_layers=target_num_hidden_layers,
            num_context_layers=num_context_layers,
            target_hidden_size=int(target_text_config.hidden_size),
            target_num_hidden_layers=target_num_hidden_layers,
            target_layer_ids=target_layer_ids,
            mask_token_id=mask_token_id,
            block_size=int(training_cfg.get("dsv4_dspark_block_size", 6)),
            num_anchors=int(training_cfg.get("dsv4_dspark_num_anchors", 512)),
            markov_rank=int(training_cfg.get("dsv4_dspark_markov_rank", 256)),
            markov_head_type=str(
                training_cfg.get("dsv4_dspark_markov_head_type", "vanilla")
            ),
            confidence_head_alpha=float(
                training_cfg.get("dsv4_dspark_confidence_head_alpha", 0.0)
            ),
            confidence_head_with_markov=bool(
                training_cfg.get("dsv4_dspark_confidence_head_with_markov", True)
            ),
            ce_loss_alpha=float(training_cfg.get("dsv4_dspark_ce_loss_alpha", 0.1)),
            l1_loss_alpha=float(training_cfg.get("dsv4_dspark_l1_loss_alpha", 0.0)),
            loss_decay_gamma=float(
                training_cfg.get("dsv4_dspark_loss_decay_gamma", 7.0)
            ),
            dsv4_num_heads=int(training_cfg.get("dsv4_dspark_backbone_num_heads", 64)),
            dsv4_head_dim=int(training_cfg.get("dsv4_dspark_backbone_head_dim", 512)),
            dsv4_rope_head_dim=int(
                training_cfg.get("dsv4_dspark_backbone_rope_head_dim", 64)
            ),
            dsv4_q_lora_rank=int(
                _pick("dsv4_dspark_backbone_q_lora_rank", bb["q_lora_rank"])
            ),
            dsv4_o_lora_rank=int(
                _pick("dsv4_dspark_backbone_o_lora_rank", bb["o_lora_rank"])
            ),
            dsv4_o_groups=int(training_cfg.get("dsv4_dspark_backbone_o_groups", 8)),
            dsv4_rope_theta=float(
                training_cfg.get("dsv4_dspark_backbone_rope_theta", 10000.0)
            ),
            dsv4_rope_factor=(
                # The v41 draft layers are pure sliding-window with PLAIN RoPE
                # (serving forces factor=1.0), so an explicit YaRN override
                # cannot be honored — make the discard visible instead of
                # silently dropping it (the speco_base default is 16.0).
                1.0
                if is_v41
                else float(training_cfg.get("dsv4_dspark_backbone_rope_factor", 16.0))
            ),
            dsv4_original_seq_len=int(
                training_cfg.get("dsv4_dspark_backbone_original_seq_len", 65536)
            ),
            dsv4_beta_fast=float(
                training_cfg.get("dsv4_dspark_backbone_beta_fast", 32.0)
            ),
            dsv4_beta_slow=float(
                training_cfg.get("dsv4_dspark_backbone_beta_slow", 1.0)
            ),
            dsv4_n_routed_experts=int(
                _pick("dsv4_dspark_backbone_n_routed_experts", bb["n_routed_experts"])
            ),
            dsv4_n_shared_experts=int(
                training_cfg.get("dsv4_dspark_backbone_n_shared_experts", 1)
            ),
            dsv4_n_activated_experts=int(
                _pick(
                    "dsv4_dspark_backbone_n_activated_experts",
                    bb["n_activated_experts"],
                )
            ),
            dsv4_moe_inter_dim=int(
                _pick("dsv4_dspark_backbone_moe_inter_dim", bb["moe_inter_dim"])
            ),
            dsv4_score_func=str(
                training_cfg.get("dsv4_dspark_backbone_score_func", "sqrtsoftplus")
            ),
            dsv4_route_scale=float(
                training_cfg.get("dsv4_dspark_backbone_route_scale", 1.5)
            ),
            dsv4_swiglu_limit=float(
                training_cfg.get("dsv4_dspark_backbone_swiglu_limit", 10.0)
            ),
            dsv4_hc_mult=int(training_cfg.get("dsv4_dspark_backbone_hc_mult", 4)),
            dsv4_hc_sinkhorn_iters=int(
                training_cfg.get("dsv4_dspark_backbone_hc_sinkhorn_iters", 20)
            ),
            dsv4_hc_eps=float(training_cfg.get("dsv4_dspark_backbone_hc_eps", 1e-6)),
            dsv4_dspark_variant=variant,
            **extra,
        )

    def _confidence_head_policy(self, drafter_config, training_cfg):
        """Return (checkpoint declares head, training requests head)."""
        source_cfg = getattr(drafter_config, "_source_checkpoint_config", None) or {}
        if isinstance(source_cfg, dict):
            source_cfg = flatten_released_config(source_cfg)
        enable_value = source_cfg.get("enable_confidence_head")
        if enable_value is not None:
            checkpoint_declares_head = bool(enable_value)
        else:
            checkpoint_declares_head = (
                float(source_cfg.get("confidence_head_alpha") or 0.0) > 0
            )
        training_view = _DSV4TrainingCfgView(training_cfg)
        training_requests_head = (
            float(training_view.get("dspark_confidence_head_alpha", 0.0) or 0.0) > 0
            or float(training_view.get("dspark_confidence_loss_alpha", 0.0) or 0.0) > 0
        )
        return checkpoint_declares_head, training_requests_head

    def _validate_normalized_state(self, draft_model, normalized_state, model_path):
        training_cfg = self.config.rollout.drafter.training
        checkpoint_declares_head, training_requests_head = self._confidence_head_policy(
            draft_model.config, training_cfg
        )
        allow_fresh_confidence = training_requests_head and not checkpoint_declares_head
        missing = []
        mismatched = []
        for name, tensor in draft_model.state_dict().items():
            if name == "embed_tokens.weight":
                # The target embedding is loaded separately after draft loading.
                continue
            if (
                name.startswith("confidence_head.")
                and allow_fresh_confidence
                and name not in normalized_state
            ):
                continue
            if name not in normalized_state:
                missing.append(name)
                continue
            if tuple(normalized_state[name].shape) != tuple(tensor.shape):
                mismatched.append(
                    (name, tuple(normalized_state[name].shape), tuple(tensor.shape))
                )
        if missing or mismatched:
            details = []
            if missing:
                details.append(f"missing={missing[:5]}")
            if mismatched:
                details.append(f"mismatched={mismatched[:5]}")
            raise ValueError(
                "DSV4 DSpark non-mtp checkpoint did not populate all model "
                "parameters; refusing incomplete load: " + "; ".join(details)
            )

    def build_model(self):
        target_model_path = self.config.model.path
        spec_model_path = self.config.rollout.drafter.model_path
        # ``os.path.join("", "config.json")`` would resolve to a CWD-relative
        # path, so only look for a checkpoint config when a path is configured.
        config_path = (
            os.path.join(spec_model_path, "config.json") if spec_model_path else ""
        )
        target_hf_config = self._get_target_hf_config()
        training_cfg = self.config.rollout.drafter.training
        normalized_state = None
        skip_loading = getattr(self, "_skip_weight_loading", False)

        if config_path and os.path.exists(config_path):
            drafter_config = DSV4DSparkConfig.from_dsv4_dspark_pretrained(
                spec_model_path
            )
            drafter_config.num_hidden_layers = self._resolve_draft_depth(training_cfg)
            source_cfg = (
                getattr(drafter_config, "_source_checkpoint_config", None) or {}
            )
            logger.info(
                "DSV4 DSpark config: draft-source checkpoint keys=%s "
                "(remaining backbone params use DSV4DSparkConfig defaults)",
                sorted(
                    key
                    for key in source_cfg
                    if key.startswith(("dsv4_", "hc_", "dspark_"))
                ),
            )
            if not skip_loading and spec_model_path and os.path.exists(spec_model_path):
                log_drafter_checkpoint_step(
                    logger,
                    spec_model_path,
                    action="Loading DSV4 DSpark drafter weights",
                )
                # Only keys + shapes are needed here (for mtp detection and
                # num_context_layers/confidence inference); the released-weight
                # loader re-reads the tensors, so avoid materialising ~40GB.
                normalized_state = self._normalize_draft_state_dict(
                    self._load_draft_state_metadata(spec_model_path)
                )
        else:
            drafter_config = self._build_fallback_config(target_hf_config)

        if isinstance(drafter_config, DSV4DSparkConfig) and config_path:
            # The model variant comes from the checkpoint config while the aux
            # layer-ID convention (launcher/producer) comes from the YAML
            # override. An explicit override that disagrees with the loaded
            # checkpoint would train v4 math on v41 features (or vice versa)
            # silently — fail closed. "auto"/unset defers to the checkpoint.
            explicit_variant = _training_variant(training_cfg)
            checkpoint_variant = canonical_dsv4_variant(
                getattr(drafter_config, "dsv4_dspark_variant", None)
            )
            if (
                explicit_variant is not None
                and checkpoint_variant is not None
                and explicit_variant != checkpoint_variant
            ):
                raise ValueError(
                    f"DSV4 DSpark variant mismatch: training override "
                    f"dsv4_dspark_variant={explicit_variant!r} but the "
                    f"checkpoint config derives {checkpoint_variant!r} "
                    f"(model_type). The model math and the aux layer-ID "
                    "convention must agree; fix the override or point at the "
                    "matching checkpoint."
                )

        if not isinstance(drafter_config, DSV4DSparkConfig):
            raise TypeError(
                f"DSV4 DSpark config is not a DSV4DSparkConfig: {type(drafter_config)}"
            )
        drafter_config = self._normalize_dflash_config(
            drafter_config, target_hf_config, normalized_state, spec_model_path
        )

        used_released_weights = False
        if (
            not skip_loading
            and spec_model_path
            and os.path.exists(spec_model_path)
            and os.path.exists(config_path)
        ):
            state_keys = set(normalized_state.keys()) if normalized_state else set()
            uses_released_weights = any(k.startswith("mtp.") for k in state_keys)
            target_dtype = None
            if uses_released_weights:
                target_dtype_str = str(
                    training_cfg.get("dsv4_dspark_weight_dtype", "bfloat16")
                )
                dtype_map = {
                    "bfloat16": torch.bfloat16,
                    "bf16": torch.bfloat16,
                    "float16": torch.float16,
                    "fp16": torch.float16,
                    "float32": torch.float32,
                    "fp32": torch.float32,
                    # No int8: target_dtype is the POST-dequantization dtype, so
                    # int8 would re-quantize the dequantized values (and int8
                    # params cannot train).
                }
                if target_dtype_str not in dtype_map:
                    # A typo'd spelling must not silently fall back to bf16
                    # (e.g. "flop16" would silently train in bf16).
                    raise ValueError(
                        f"Unknown dsv4_dspark_weight_dtype={target_dtype_str!r}; "
                        f"expected one of {sorted(dtype_map)}."
                    )
                target_dtype = dtype_map[target_dtype_str]
            with _temporary_rng_seed():
                draft_model = DSV4DSparkDraftModel(deepcopy(drafter_config))
            if uses_released_weights:
                from verl_speco.models.dsv4_dspark.weights import load_released_draft

                n_layers = int(getattr(drafter_config, "num_hidden_layers", 3))
                ep_rank, experts_per_rank = self._released_load_ep_context(
                    drafter_config
                )
                # ``drafter_config.dsv4_dspark_variant`` is canonical (v4/v41).
                variant = str(
                    getattr(drafter_config, "dsv4_dspark_variant", "v4") or "v4"
                ).lower()
                checkpoint_declares_confidence_head, training_requests_head = (
                    self._confidence_head_policy(drafter_config, training_cfg)
                )
                allow_missing_confidence_head = (
                    training_requests_head and not checkpoint_declares_confidence_head
                )
                load_result = load_released_draft(
                    draft_model,
                    spec_model_path,
                    n_layers,
                    verbose=True,
                    target_dtype=target_dtype,
                    ep_rank=ep_rank,
                    experts_per_rank=experts_per_rank,
                    allow_missing_confidence_head=allow_missing_confidence_head,
                    variant=variant,
                )
                logger.info(
                    "DSV4 DSpark: released weight load coverage loaded=%d missing=%d "
                    "(ep_rank=%s experts_per_rank=%s)",
                    len(load_result.loaded),
                    len(load_result.missing),
                    ep_rank,
                    experts_per_rank,
                )
                used_released_weights = True
            else:
                # Non-mtp (DFlash-style) checkpoint: this path needs the actual
                # tensors, so load them here rather than relying on the metadata.
                normalized_state = self._normalize_draft_state_dict(
                    self._load_draft_state_dict(spec_model_path)
                )
                self._load_draft_checkpoint(
                    draft_model,
                    spec_model_path,
                    normalized_state=normalized_state,
                )
        else:
            # Every path into this branch constructs a randomly initialized
            # draft model (not only explicit skip_loading): random init must be
            # byte-identical on every rank. The EP paths never broadcast
            # non-expert params (fully_shard runs without sync_module_states;
            # EP+DDP all-reduces gradients only), and each rank's ambient RNG
            # state has already diverged by build time (sampling, dataloading),
            # so pin the RNG only for draft-model construction, then restore the
            # caller's process/device RNG state. GroupedExperts re-seeds itself
            # per rank for its (disjoint) expert slices.
            with _temporary_rng_seed():
                draft_model = DSV4DSparkDraftModel(deepcopy(drafter_config))
        if not skip_loading and not used_released_weights:
            draft_model.load_embedding(target_model_path)
        draft_model.freeze_embedding()

        if not skip_loading:
            self.target_lm_head = self._build_target_lm_head(
                target_model_path, target_hf_config
            )
        else:
            # skip_loading (random init) still needs a REAL target head whenever
            # the loss reads target logits (target-argmax CE / distribution TV /
            # greedy confidence target). An empty placeholder would make those
            # losses produce garbage; reuse the shared feature-layout predicate
            # so the head requirement can never drift from the preprocessing
            # requirement.
            needs_real_head = self._preprocess_requires_target_hidden(training_cfg)
            if needs_real_head:
                self.target_lm_head = self._build_target_lm_head(
                    target_model_path, target_hf_config
                )
            else:
                from verl_speco.models.target.target_head import TargetHead

                target_text_config = getattr(
                    target_hf_config, "text_config", target_hf_config
                )
                hidden_size = int(
                    getattr(
                        target_text_config, "hidden_size", drafter_config.hidden_size
                    )
                )
                vocab_size = int(
                    getattr(target_text_config, "vocab_size", drafter_config.vocab_size)
                )
                lm_head_weight = torch.empty(
                    vocab_size, hidden_size, dtype=torch.bfloat16
                )
                self.target_lm_head = TargetHead(lm_head_weight)

        tv_loss_alpha = float(training_cfg.get("dsv4_dspark_tv_loss_alpha", 0.0) or 0.0)
        if tv_loss_alpha > 0:
            # Make the folding visible: the training-model l1 loss weight below
            # carries 0.5 * tv_loss_alpha, so metric logs showing
            # "distribution/l1" actually report the TV-scaled term.
            logger.info(
                "DSV4 DSpark: folding dsv4_dspark_tv_loss_alpha=%g into the "
                "distribution (l1) loss weight as %g (L1 = 2 * TV).",
                tv_loss_alpha,
                0.5 * tv_loss_alpha,
            )
        return DSparkTrainingModel(
            draft_model=draft_model,
            block_size=int(
                training_cfg.get(
                    "dsv4_dspark_block_size",
                    getattr(drafter_config, "block_size", 6),
                )
            ),
            num_anchors=int(
                training_cfg.get(
                    "dsv4_dspark_num_anchors",
                    getattr(drafter_config, "num_anchors", 512),
                )
            ),
            loss_decay_gamma=float(
                training_cfg.get(
                    "dsv4_dspark_loss_decay_gamma",
                    getattr(drafter_config, "loss_decay_gamma", 7.0),
                )
            ),
            loss_mode=str(training_cfg.get("dsv4_dspark_loss_mode", "full_vocab")),
            sampled_ce_negatives=int(
                training_cfg.get("dsv4_dspark_sampled_ce_negatives", 0)
            ),
            ce_loss_alpha=float(
                training_cfg.get(
                    "dsv4_dspark_ce_loss_alpha",
                    getattr(drafter_config, "ce_loss_alpha", 0.1),
                )
            ),
            l1_loss_alpha=(
                float(
                    training_cfg.get(
                        "dsv4_dspark_l1_loss_alpha",
                        0.0,
                    )
                )
                # The DSpark distribution term is the L1 distance between draft
                # and target probabilities, which is 2 * total variation. The
                # DSV4 release names the coefficient in TV units, so fold it in
                # as 0.5 * tv_loss_alpha so ``l1 * alpha`` reproduces the TV loss.
                + 0.5 * float(training_cfg.get("dsv4_dspark_tv_loss_alpha", 0.0))
            ),
            confidence_head_alpha=float(
                training_cfg.get("dsv4_dspark_confidence_loss_alpha", 0.0) or 0.0
            ),
            l1_chunk_size=int(training_cfg.get("dsv4_dspark_l1_chunk_size", 0)),
            distribution_loss_impl=str(
                training_cfg.get("dsv4_dspark_distribution_loss_impl", "auto")
            ),
            # Without an explicit ``ce_target_source`` the training model defaults
            # to dataset labels, silently ignoring a configured target_argmax CE
            # even though the target head and aux-plus-last layout are set up.
            ce_target_source=str(training_cfg.get("ce_target_source", "labels")),
            confidence_target_mode=str(
                training_cfg.get(
                    "dsv4_dspark_confidence_target_mode",
                    training_cfg.get("dspark_confidence_target_mode", "greedy"),
                )
            ),
            debug_log=bool(training_cfg.get("dsv4_dspark_debug_log", False)),
            debug_log_first_n=int(training_cfg.get("dsv4_dspark_debug_log_first_n", 2)),
            debug_log_interval=int(
                training_cfg.get("dsv4_dspark_debug_log_interval", 100)
            ),
        ), drafter_config

    def _preprocess_label(self) -> str:
        return "DSV4 DSpark"

    def _preprocess_window_key(self) -> str:
        return "dsv4_dspark_max_window"

    def _preprocess_default_num_target_layers(self) -> int:
        return 3

    def _preprocess_requires_target_hidden(self, training_cfg) -> bool:
        # The l1/tv/confidence losses and target-argmax CE read the final target
        # hidden state, so aux-only feature items cannot serve them. As in the
        # base DSpark backend, only confidence_loss_alpha weights the BCE term
        # (confidence_head_alpha only enables the head topology).
        return (
            float(training_cfg.get("dsv4_dspark_l1_loss_alpha", 0.0) or 0.0) > 0
            or float(training_cfg.get("dsv4_dspark_tv_loss_alpha", 0.0) or 0.0) > 0
            or float(training_cfg.get("dsv4_dspark_confidence_loss_alpha", 0.0) or 0.0)
            > 0
            or str(training_cfg.get("ce_target_source", "labels") or "labels").lower()
            == "target_argmax"
        )
