# SPDX-License-Identifier: Apache-2.0
import pytest
from omegaconf import OmegaConf

from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
from verl_speco.models.dflash.draft_attention import (
    get_draft_attention,
    select_draft_attention,
)
from test_cotrain_drafter_initialization import configuration
from verl_speco.trainer.drafter_initialization import prepare_initial_drafter


@pytest.mark.parametrize(
    "options",
    [
        {"dspark_draft_attn": "target"},
        {"dflash_draft_attn": "target"},
        {"dspark_target_aware_attn": "target"},
        {"dspark_target_aware_attn": "mla"},
        {"target_init": {"enabled": True}},
    ],
)
def test_cotrain_rejects_inheritance_before_loading(tmp_path, options):
    cfg = configuration(tmp_path)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.dspark_draft_attn = None
    training.update(options)
    with pytest.raises(ValueError, match="standalone"):
        prepare_initial_drafter(cfg)
    assert not (tmp_path / "output").exists()
    backend = DSparkTrainerBackend(cfg.actor_rollout_ref, None)
    with pytest.raises(ValueError, match="standalone"):
        backend.build_draft_model()
    backend.standalone_training = True
    backend._validate_inheritance_scope(training)


def test_explicit_cotrain_choice_overrides_legacy_target():
    b = DSparkTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "training": {
                            "dspark_draft_attn": "gqa",
                            "dflash_target_aware_attn": "target",
                        }
                    }
                }
            }
        ),
        None,
    )
    b._validate_inheritance_scope(b.config.rollout.drafter.training)


@pytest.mark.parametrize("kind", ["mamba2_block", "mamba_block"])
def test_removed_mamba_is_rejected(kind):
    with pytest.raises(ValueError, match="draft_attn"):
        get_draft_attention(kind)
    with pytest.raises(ValueError, match="draft_attn"):
        select_draft_attention(None, draft_model="dspark", draft_attn=kind)


def test_legacy_mamba_checkpoint_cannot_silently_become_gqa():
    from verl_speco.models.dspark import DSparkConfig

    with pytest.raises(ValueError, match="removed"):
        DSparkConfig(mamba_inner_size=64)
