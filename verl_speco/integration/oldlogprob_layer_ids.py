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
"""Layer-id selection for SPECO old-logprob hidden-state collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from verl_speco.rollout_feedback_config import resolve_rollout_feedback_config

# Drafters that consume the DFlash aux context layers instead of the EAGLE
# aux-plus-final layout. Domino and DFlash2 are DFlash variants, so they share
# the layout.
DFLASH_FAMILY_ALGORITHMS = frozenset(
    {"DFLASH", "DFLASH2", "DSPINE", "DSPARK", "DSV4_DSPARK", "DOMINO", "LILICORR"}
)


def _get_nested(config: Any, path: tuple[str, ...], default=None):
    current = config
    for key in path:
        if current is None:
            return default
        if hasattr(current, "get"):
            current = current.get(key, default)
        else:
            current = getattr(current, key, default)
    return current


def _normalize_layer_ids(layer_ids: Any) -> list[int] | None:
    if layer_ids is None:
        return None
    if isinstance(layer_ids, int):
        return [int(layer_ids)]
    if isinstance(layer_ids, str):
        raw = layer_ids.strip()
        if not raw:
            return None
        if raw.startswith("["):
            import json

            layer_ids = json.loads(raw)
        else:
            layer_ids = [part.strip() for part in raw.split(",") if part.strip()]
    return [int(layer_id) for layer_id in list(layer_ids)]


def _config_architectures(config: Any) -> list[str]:
    architectures = _get_nested(config, ("architectures",), []) or []
    if isinstance(architectures, str):
        return [architectures]
    return [str(architecture) for architecture in architectures]


def _drafter_algorithm(drafter_cfg: Any) -> str:
    return str(_get_nested(drafter_cfg, ("speculative_algorithm",), "") or "").upper()


def _is_dspark_config(config: Any) -> bool:
    algorithm = _drafter_algorithm(config)
    if algorithm in ("DSPARK", "DSV4_DSPARK"):
        return True
    return any(
        architecture in {"DSparkDraftModel", "Qwen3DSparkModel", "DSV4DSparkDraftModel"}
        for architecture in _config_architectures(config)
    )


def resolve_drafter_hidden_states_layout(
    algorithm: Any, training_cfg: Any, *, feedback=None
) -> str:
    """Return the hidden-state layout a drafter algorithm expects at training time.

    DFlash-family drafters (DFlash, DSpark, Domino) consume the raw aux context
    layers, while EAGLE-family drafters also need the final hidden state to
    rebuild the target distribution. DSpark additionally needs the final hidden
    for L1/LK losses, confidence acceptance targets, or target-argmax CE.
    DFlash also needs the final hidden state when LK loss is enabled.
    Domino does not support LK loss and rejects enabled LK settings.
    """

    algorithm = str(algorithm or "").strip().upper()
    if algorithm == "DSPINE":
        return "dflash_aux_plus_last"
    if algorithm == "DOMINO":
        for key in ("dflash_lk_loss_alpha", "dspark_lk_loss_alpha"):
            if float(_get_nested(training_cfg, (key,), 0.0) or 0.0) > 0:
                raise ValueError(
                    f"Domino does not support LK loss; set {key}=0 "
                    "or select the DFLASH/DSPARK training backend for LK."
                )
    if algorithm not in DFLASH_FAMILY_ALGORITHMS:
        return "eagle3_aux_plus_last"
    if (
        algorithm in {"DFLASH", "DSPARK"}
        and str(
            _get_nested(
                training_cfg,
                (f"{algorithm.lower()}_per_position_loss_weight",),
                "fixed_exp_decay",
            )
        ).lower()
        == "vat"
    ):
        return "dflash_aux_plus_last"
    if (
        algorithm in {"DFLASH", "DSPARK"}
        and (feedback or resolve_rollout_feedback_config(training_cfg)).mode == "opd"
    ):
        return "dflash_aux_plus_last"
    if algorithm in ("DSPARK", "DSV4_DSPARK"):
        loss_prefix = "dsv4_dspark" if algorithm == "DSV4_DSPARK" else "dspark"
        default_l1 = 0.0 if algorithm == "DSV4_DSPARK" else 0.9
        if (
            float(
                _get_nested(training_cfg, (f"{loss_prefix}_l1_loss_alpha",), default_l1)
                or 0.0
            )
            > 0
            or float(
                _get_nested(training_cfg, (f"{loss_prefix}_lk_loss_alpha",), 0.0) or 0.0
            )
            > 0
            or float(
                _get_nested(training_cfg, (f"{loss_prefix}_tv_loss_alpha",), 0.0) or 0.0
            )
            > 0
            or float(
                _get_nested(
                    training_cfg, (f"{loss_prefix}_confidence_loss_alpha",), 0.0
                )
                or 0.0
            )
            > 0
            or str(
                _get_nested(training_cfg, ("ce_target_source",), "labels") or "labels"
            ).lower()
            == "target_argmax"
        ):
            return "dflash_aux_plus_last"
    if (
        algorithm == "DFLASH"
        and float(_get_nested(training_cfg, ("dflash_lk_loss_alpha",), 0.0) or 0.0) > 0
    ):
        return "dflash_aux_plus_last"
    if algorithm == "LILICORR":
        # The lattice head reads the target logits' argmax for the ground truth
        # and the distractor cost, so it always needs the final hidden layer.
        return "dflash_aux_plus_last"
    return "dflash_aux"


def _is_dflash_config(drafter_cfg: Any, model_configs: tuple[Any, ...]) -> bool:
    algorithm = _drafter_algorithm(drafter_cfg)
    # A secondary checkpoint cannot change the explicitly selected backend.
    if algorithm.strip() == "EAGLE3":
        return False
    if algorithm in DFLASH_FAMILY_ALGORITHMS:
        return True
    return any(
        architecture
        in {
            "DFlashDraftModel",
            "DFlash2DraftModel",
            "Qwen3DFlash2Model",
            "DSparkDraftModel",
            "Qwen3DSparkModel",
            "DSV4DSparkDraftModel",
            "DominoDraftModel",
            "Qwen3DominoModel",
            "LiLiCorrDraftModel",
            "LiLiCorrSpeculator",
        }
        for config in model_configs
        for architecture in _config_architectures(config)
    )


def _generic_aux_layer_ids_from_config(config: Any) -> list[int] | None:
    candidates = (
        ("model", "eagle_config", "target_hidden_layer_ids"),
        ("model", "eagle_config", "eagle_aux_hidden_state_layer_ids"),
        ("eagle_config", "target_hidden_layer_ids"),
        ("eagle_config", "eagle_aux_hidden_state_layer_ids"),
        ("target_hidden_layer_ids",),
        ("eagle_aux_hidden_state_layer_ids",),
        ("target_layer_ids",),
    )
    for path in candidates:
        layer_ids = _normalize_layer_ids(_get_nested(config, path, None))
        if layer_ids is not None:
            return layer_ids
    return None


def eagle3_num_aux_hidden_states_from_config(config: Any) -> int | None:
    layer_ids = _generic_aux_layer_ids_from_config(config)
    return len(layer_ids) if layer_ids is not None else None


def _dflash_target_layer_ids_from_config(
    config: Any, *, algorithm: str = ""
) -> list[int] | None:
    lilicorr_nested = None
    if algorithm == "LILICORR":
        lilicorr_nested = _normalize_layer_ids(
            _get_nested(config, ("training", "lilicorr_target_layer_ids"), None)
        )
    top_level = _normalize_layer_ids(_get_nested(config, ("target_layer_ids",), None))
    nested = _normalize_layer_ids(
        _get_nested(config, ("dflash_config", "target_layer_ids"), None)
    )
    dspark_nested = _normalize_layer_ids(
        _get_nested(config, ("dspark_config", "target_layer_ids"), None)
    )
    if top_level is not None and nested is not None and top_level != nested:
        raise ValueError(
            f"DFlash target_layer_ids conflict with dflash_config.target_layer_ids: {top_level} != {nested}"
        )
    if (
        top_level is not None
        and dspark_nested is not None
        and top_level != dspark_nested
    ):
        raise ValueError(
            f"DSpark target_layer_ids conflict with dspark_config.target_layer_ids: {top_level} != {dspark_nested}"
        )
    if nested is not None and dspark_nested is not None and nested != dspark_nested:
        raise ValueError(
            f"DFlash target_layer_ids conflict with dspark_config.target_layer_ids: {nested} != {dspark_nested}"
        )
    if lilicorr_nested is not None:
        for label, other in (
            ("top-level target_layer_ids", top_level),
            ("dflash_config.target_layer_ids", nested),
            ("dspark_config.target_layer_ids", dspark_nested),
        ):
            if other is not None and other != lilicorr_nested:
                raise ValueError(
                    "training.lilicorr_target_layer_ids conflicts with "
                    f"{label}: {lilicorr_nested} != {other}"
                )
        return lilicorr_nested
    if top_level is not None:
        return top_level
    return nested if nested is not None else dspark_nested


def _build_dflash_target_layer_ids(
    num_context_layers: int, num_hidden_layers: int
) -> list[int]:
    num_context_layers = int(num_context_layers)
    num_hidden_layers = int(num_hidden_layers)
    if num_context_layers == 1:
        return [num_hidden_layers // 2]
    start = 1
    end = num_hidden_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_context_layers - 1)))
        for i in range(num_context_layers)
    ]


def _dflash_num_context_layers(
    drafter_cfg: Any,
    model_configs: tuple[Any, ...],
    *,
    is_dspark: bool = False,
    is_dflash2: bool = False,
    is_lilicorr: bool = False,
) -> int:
    training_cfg = _get_nested(drafter_cfg, ("training",), {}) or {}
    candidates = []
    if is_lilicorr:
        candidates.append(
            _get_nested(training_cfg, ("lilicorr_num_target_layers",), None)
        )
    if is_dspark:
        candidates.append(
            _get_nested(training_cfg, ("dspark_num_target_layers",), None)
        )
    # Variant-specific knobs must be gated on the running algorithm: the base
    # YAML defines every variant's *_num_target_layers unconditionally, so an
    # ungated entry would let one variant's default shadow another's.
    if is_dflash2:
        candidates.append(
            _get_nested(training_cfg, ("dflash2_num_target_layers",), None)
        )
    candidates.append(_get_nested(training_cfg, ("domino_num_target_layers",), None))
    candidates.extend(
        (
            _get_nested(training_cfg, ("dflash_num_target_layers",), None),
            _get_nested(drafter_cfg, ("num_context_layers",), None),
            _get_nested(drafter_cfg, ("dflash_config", "num_context_layers"), None),
        )
    )
    for config in model_configs:
        if is_dspark:
            candidates.append(
                _get_nested(config, ("dspark_config", "num_context_layers"), None)
            )
        candidates.extend(
            (
                _get_nested(config, ("num_context_layers",), None),
                _get_nested(config, ("dflash_config", "num_context_layers"), None),
            )
        )
    for value in candidates:
        if value is not None:
            return int(value)
    return 5


def _default_eagle3_aux_layer_ids(num_hidden_layers: int) -> list[int]:
    num_hidden_layers = int(num_hidden_layers)
    if num_hidden_layers <= 0:
        raise RuntimeError(
            f"SPECO cannot derive EAGLE3 aux hidden layers from num_hidden_layers={num_hidden_layers}"
        )
    return [2, num_hidden_layers // 2, num_hidden_layers - 3]


def assert_sglang_aux_last_layer_norm_safe(
    layer_ids: Any,
    num_hidden_layers: int | None,
    *,
    collect_from_sgl: bool,
    allow_prenorm_last: bool,
    eagle3: bool = False,
) -> None:
    """Fail closed when SGLang aux collection would capture the last layer pre-norm.

    SGLang's aux/context capture never applies the target's final norm, so a
    ``target_layer_id`` equal to the last layer (``num_hidden_layers - 1``) or the
    embedding id ``-1`` is captured with different semantics than the offline /
    old-logprob paths (post-norm for the last layer, embedding for ``-1``). Training
    a drafter offline (or via old-logprob) and then collecting/serving via SGLang
    would then feed the ``fc`` an inconsistent feature for that slot. This refuses
    the combination unless the user opts in (e.g. a self-consistent SGLang-only
    train+serve setup, where pre-norm on both sides is fine).
    """
    if not collect_from_sgl or not layer_ids:
        return
    # SGLang Llama captures an explicit EAGLE3 index i at entry to
    # decoder i + 1. There is no such slot after the last decoder, even
    # if the caller accepts pre-norm features.
    if eagle3 and list(layer_ids) != sorted(set(layer_ids)):
        raise ValueError("SGLang EAGLE3 requires distinct layer IDs in order.")
    if (
        eagle3
        and num_hidden_layers is not None
        and any(int(i) < 0 or int(i) >= num_hidden_layers - 1 for i in layer_ids)
    ):
        raise ValueError(
            f"SGLang EAGLE3 cannot capture layer IDs {list(layer_ids)}. "
            f"The last decoder index with a capture slot is {num_hidden_layers - 2}."
        )
    if allow_prenorm_last:
        return
    # ``-1`` (the embedding) is divergent regardless of target depth, so it is
    # rejected even when ``num_hidden_layers`` is unresolved; the last layer can
    # only be flagged once the depth is known.
    last = int(num_hidden_layers) - 1 if num_hidden_layers is not None else None
    offenders = sorted(
        {
            int(lid)
            for lid in layer_ids
            if int(lid) == -1 or (last is not None and int(lid) == last)
        }
    )
    if offenders:
        last_desc = f"the last layer {last}" if last is not None else "the last layer"
        raise ValueError(
            "SGLang hidden-state collection (collect_hidden_states_from_sgl=true) captures aux/context "
            f"features WITHOUT the target's final norm, but the resolved target_layer_ids {list(layer_ids)} "
            f"include layer(s) {offenders} whose semantics differ from the offline / old-logprob paths "
            f"({last_desc} is post-norm there, and -1 is the embedding). A drafter trained "
            "off-policy of this convention would see a mismatched feature for that slot. Either set "
            "collect_hidden_states_from_old_logprob=true, drop the last layer / -1 from target_layer_ids, "
            "or set actor_rollout_ref.rollout.drafter.training.allow_sglang_prenorm_last_layer=true if you "
            "train and serve entirely on SGLang (self-consistent pre-norm)."
        )


def _resolve_eagle3_capture(
    drafter_cfg: Any,
    model_configs: tuple[Any, ...],
    depth: int | None,
    capture_impl: str | None,
    rollout_engine: str | None,
) -> list[int] | None:
    """Resolve draft inputs first, then check them against the capture backend."""
    # SFT does not supply model_configs. A checkpoint owns its ordered
    # layer selection even when the scratch setting is still present.
    path = _get_nested(drafter_cfg, ("model_path",))
    saved = bool(path and (Path(path) / "config.json").is_file())
    if _get_nested(drafter_cfg, ("checkpoint_path",)) and (
        not saved or len(model_configs) == 1
    ):
        # Ray and replay skip unreadable configs. A single entry can be
        # the secondary checkpoint, so use only the actual draft below.
        model_configs = ()
    if saved and not model_configs:
        from verl_speco.models.draft_norm import _checkpoint_config

        model_configs = (_checkpoint_config(path),)
    from verl_speco.models.draft_norm import (
        eagle3_checkpoint_layer_ids,
        eagle3_target_layer_ids,
    )

    explicit = eagle3_checkpoint_layer_ids(drafter_cfg, drafter=True)
    # An implicit selection in model_path also owns the layout.
    layers = eagle3_checkpoint_layer_ids(model_configs[0]) if model_configs else None
    requested = _get_nested(drafter_cfg, ("training", "eagle3_target_layer_ids"))
    if not model_configs and requested is not None:
        layers = eagle3_target_layer_ids(requested)
    if explicit is not None and layers is not None and explicit != layers:
        raise ValueError(
            f"EAGLE3 capture layers {explicit} conflict with draft layers {layers}"
        )
    selected = layers if layers is not None else explicit
    old_logprob = _get_nested(
        drafter_cfg, ("training", "collect_hidden_states_from_old_logprob")
    )
    native_sgl = capture_impl == "sglang"
    paired_vllm = rollout_engine == "vllm" and old_logprob
    if depth is None:
        if native_sgl or paired_vllm:
            raise ValueError(
                "EAGLE3 rollout layer validation requires the target depth."
            )
        if selected is not None and any(i < 0 for i in selected):
            raise ValueError(
                "Negative EAGLE3 target_layer_ids require the target depth"
            )
        return selected
    if selected is None:
        default = _default_eagle3_aux_layer_ids(depth)
        if (old_logprob or native_sgl) and default != sorted(set(default)):
            raise ValueError(
                "EAGLE3 default layer IDs must select three distinct layers in order."
            )
        return default
    # Native SGLang uses decoder indices and checks slot availability separately.
    if native_sgl:
        return selected
    # Full HF outputs and vLLM file replay expose the embedding at output 0.
    impl = capture_impl or _get_nested(
        drafter_cfg, ("training", "old_logprob_hidden_capture_impl")
    )
    first = 0 if impl == "output_hidden_states" else 1
    # Megatron maps output IDs to local stages and cannot consume negative indices.
    outputs = [i if i >= 0 else depth + 1 + i for i in selected]
    if any(not first <= i <= depth for i in outputs):
        raise ValueError(
            f"EAGLE3 target_layer_ids {selected} must select layer outputs for a target with {depth} layers"
        )
    # The independent teacher block still uses the normalized last state.
    if paired_vllm and depth in outputs:
        raise ValueError(
            "EAGLE3 old-logprob and vLLM capture opposite sides of the final norm. "
            "Select intermediate auxiliary layers."
        )
    return outputs


def resolve_oldlogprob_aux_layer_ids(
    drafter_cfg: Any,
    *,
    target_num_hidden_layers: int | None,
    model_configs: list[Any] | tuple[Any, ...] = (),
    capture_impl: str | None = None,
    rollout_engine: str | None = None,
) -> list[int] | None:
    """Resolve target layer ids to capture during old-logprob hidden collection."""

    model_configs = tuple(config for config in model_configs if config is not None)
    if _is_dflash_config(drafter_cfg, model_configs):
        algorithm = _drafter_algorithm(drafter_cfg)
        is_dspark = algorithm in ("DSPARK", "DSV4_DSPARK") or (
            algorithm not in ("DFLASH", "DSPARK", "DSV4_DSPARK")
            and any(_is_dspark_config(config) for config in model_configs)
        )
        for config in (drafter_cfg, *model_configs):
            layer_ids = _dflash_target_layer_ids_from_config(
                config, algorithm=algorithm
            )
            if layer_ids is not None:
                return layer_ids
        if algorithm == "DSPINE":
            raise ValueError(
                "DSpine requires dflash_config.target_layer_ids from the draft config"
            )
        if target_num_hidden_layers is None:
            return None
        return _build_dflash_target_layer_ids(
            _dflash_num_context_layers(
                drafter_cfg,
                model_configs,
                is_dspark=is_dspark,
                is_dflash2=algorithm == "DFLASH2",
                is_lilicorr=algorithm == "LILICORR",
            ),
            int(target_num_hidden_layers),
        )

    # EAGLE-1/2 fuse a single (last) target hidden layer, unlike EAGLE-3's
    # low/mid/high triple. The last-layer feature is also what the frozen target
    # head distills from, so collect only the final layer as the single aux. This
    # is resolved before the generic multi-layer config lookup so a stray
    # eagle3-style eagle_aux_hidden_state_layer_ids cannot silently select the
    # wrong (multi-layer) set while the draft fixes num_aux_hidden_states=1.
    if _drafter_algorithm(drafter_cfg) in {"EAGLE1", "EAGLE2"}:
        if target_num_hidden_layers is None:
            return None
        return [int(target_num_hidden_layers) - 1]
    if (_drafter_algorithm(drafter_cfg).strip() or "EAGLE3") == "EAGLE3":
        return _resolve_eagle3_capture(
            drafter_cfg,
            model_configs,
            target_num_hidden_layers,
            capture_impl,
            rollout_engine,
        )
    for config in (drafter_cfg, *model_configs):
        layer_ids = _generic_aux_layer_ids_from_config(config)
        if layer_ids is not None:
            return layer_ids
    if target_num_hidden_layers is None:
        return None
    return _default_eagle3_aux_layer_ids(target_num_hidden_layers)
