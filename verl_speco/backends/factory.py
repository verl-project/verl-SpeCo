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
"""Shared drafter trainer backend factory.

Online PPO training (``verl_speco.workers.speco_worker``) and standalone
feature-store training (``verl_speco.trainer.draft_training_loop``) build the
same backends from the same ``speculative_algorithm`` string, so the dispatch
lives here instead of being duplicated per entrypoint.

Backend modules are imported lazily so that resolving one algorithm never pulls
in the model code of the others.
"""

from __future__ import annotations

from typing import Any

SUPPORTED_DRAFTER_ALGORITHMS = (
    "EAGLE1",
    "EAGLE2",
    "EAGLE3",
    "DFLASH",
    "DFLASH2",
    "DSPINE",
    "DSPARK",
    "DSV4_DSPARK",
    "DOMINO",
    "PEAGLE",
    "LILICORR",
)


def build_trainer_backend(config, model_config) -> Any:
    """Build the drafter trainer backend selected by the drafter config.

    Args:
        config: The ``actor_rollout_ref`` config carrying
            ``rollout.drafter.speculative_algorithm``.
        model_config: The target model config passed to every backend.
    """

    raw_algorithm = config.rollout.drafter.speculative_algorithm
    algorithm = str(raw_algorithm).strip().upper()
    training = getattr(config.rollout.drafter, "training", None) or {}
    if (
        (training.get("target_init") or {}).get("enabled", False)
        and algorithm not in {"DFLASH", "DSPARK"}
    ):
        raise ValueError(
            f"target_init is unsupported for {algorithm}; "
            "supported backends are DFlash and DSpark (standalone only)"
        )

    if algorithm == "EAGLE3":
        from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend

        return Eagle3TrainerBackend(config, model_config)
    if algorithm in ("EAGLE1", "EAGLE2"):
        from verl_speco.backends.eagle1_trainer_backend import Eagle1TrainerBackend

        return Eagle1TrainerBackend(config, model_config)
    if algorithm == "DFLASH":
        from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend

        return DFlashTrainerBackend(config, model_config)
    if algorithm == "DFLASH2":
        from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend

        return DFlash2TrainerBackend(config, model_config)
    if algorithm == "DSPINE":
        from verl_speco.backends.dspine_trainer_backend import DSpineTrainerBackend

        return DSpineTrainerBackend(config, model_config)
    if algorithm == "DSPARK":
        from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend

        return DSparkTrainerBackend(config, model_config)
    if algorithm == "DSV4_DSPARK":
        from verl_speco.backends.dsv4_dspark_trainer_backend import (
            DSV4DSparkTrainerBackend,
        )

        return DSV4DSparkTrainerBackend(config, model_config)
    if algorithm == "DOMINO":
        from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend

        return DominoTrainerBackend(config, model_config)
    if algorithm == "PEAGLE":
        from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

        return PEagleTrainerBackend(config, model_config)
    if algorithm == "LILICORR":
        from verl_speco.backends.lilicorr_trainer_backend import (
            LiLiCorrTrainerBackend,
        )

        return LiLiCorrTrainerBackend(config, model_config)

    raise ValueError(
        f"Unsupported drafter algorithm {raw_algorithm!r}; supported algorithms are "
        f"{', '.join(SUPPORTED_DRAFTER_ALGORITHMS)}"
    )
