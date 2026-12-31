# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Materialize one shared initial checkpoint before co-train creates rollout."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf, open_dict

logger = logging.getLogger(__name__)
SCRATCH_ALGORITHMS = {"DFLASH", "DSPARK", "DFLASH2", "DOMINO"}


def is_missing_drafter_path(value) -> bool:
    return (
        value is None
        or not str(value).strip()
        or str(value).strip().startswith("/path/to/")
    )


def prepare_initial_drafter(config) -> str | None:
    """Call after resume resolution and before constructing any rollout server.

    The output is a pretrained model, without optimizer state or a resume step.
    The coordinator alone calls this function. Workers receive the resolved path.
    """
    actor = config.actor_rollout_ref
    drafter = actor.rollout.get("drafter")
    if drafter is None:
        return None
    training = drafter.get("training", {})
    if training.get("mode") == "collect_only":
        return None
    if not (drafter.get("enable") and drafter.get("enable_drafter_training")):
        return None
    from verl_speco.backends.target_init import validate_inheritance_scope

    validate_inheritance_scope(
        training,
        standalone=False,
        prefixes=(str(drafter.speculative_algorithm).lower(), "dflash"),
    )
    if not is_missing_drafter_path(drafter.get("model_path")):
        return str(drafter.model_path)
    aliases = [
        (drafter.get("spec_model") or {}).get("path"),
        (drafter.get("model") or {}).get("path"),
        drafter.get("spec_model_path"),
    ]
    for path in aliases:
        if not is_missing_drafter_path(path):
            with open_dict(drafter):
                drafter.model_path = str(path)
            return str(path)
    algorithm = str(drafter.speculative_algorithm).strip().upper()
    if algorithm not in SCRATCH_ALGORITHMS:
        raise ValueError(
            f"Co-train initialization without model_path is unavailable for {algorithm}"
        )

    # Do not let an example placeholder reach backend checkpoint loading.
    scratch_actor = OmegaConf.create(OmegaConf.to_container(actor, resolve=True))
    with open_dict(scratch_actor.rollout.drafter):
        scratch_actor.rollout.drafter.model_path = None

    import torch
    from transformers import AutoConfig

    from verl_speco.backends.factory import build_trainer_backend
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    target = AutoConfig.from_pretrained(
        actor.model.path,
        trust_remote_code=bool(actor.model.get("trust_remote_code", False)),
    )
    backend = build_trainer_backend(scratch_actor, target)
    seed = training.get("seed")
    if seed is None:
        seed = config.get("trainer", {}).get("seed")
    seed = 42 if seed is None else int(seed)
    root = config.get("trainer", {}).get("default_local_dir")
    if not root:
        raise ValueError(
            "Co-train initialization requires trainer.default_local_dir shared by all workers"
        )
    parent = Path(root).expanduser().resolve() / "drafter_init"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / uuid.uuid4().hex
    # A temporary sibling is never visible as a usable checkpoint to workers.
    temporary = tempfile.mkdtemp(prefix=".initializing-", dir=parent)
    try:
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            model = backend.build_draft_model()
        state = model.state_dict()
        export = getattr(backend, "pretrained_export_weights", None)
        if export is not None:
            state = export(model.config, state)
        model.save_pretrained(temporary, state_dict=state)
        _rewrite_standalone_block_runtime_config(
            SimpleNamespace(backend=backend, config=scratch_actor), temporary
        )
        # Re-open through the training loader, including runtime alias mappings.
        with open_dict(scratch_actor.rollout.drafter):
            scratch_actor.rollout.drafter.model_path = temporary
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            reloaded = backend.build_draft_model()
        reloaded_state = reloaded.state_dict()
        for key, value in model.state_dict().items():
            if not torch.equal(value, reloaded_state[key]):
                raise ValueError(f"Initial drafter export changed parameter {key}")
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    with open_dict(drafter):
        drafter.model_path = str(destination)
    logger.info(
        "Initialized co-train drafter algorithm=%s attention=%s seed=%s path=%s",
        algorithm,
        model.config.draft_attn,
        seed,
        destination,
    )
    return str(destination)
