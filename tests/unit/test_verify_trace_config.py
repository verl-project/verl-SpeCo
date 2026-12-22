# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Contracts for the shared ``training.verify_trace`` entry point."""

import warnings
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import verl_speco.verify_trace_config as vtc_module
from verl_speco.specopd_config import SpecOPDConfig, validate_specopd_config
from verl_speco.verify_trace_config import (
    VerifyTraceConfig,
    resolve_verify_trace_config,
    validate_verify_trace_config,
)

BASE = Path(vtc_module.__file__).parent / "config/speco_base.yaml"


@pytest.fixture(autouse=True)
def reset_legacy_warning(monkeypatch):
    monkeypatch.setattr(vtc_module, "_legacy_warned", False)


def resolve(**verify_trace):
    return resolve_verify_trace_config({"verify_trace": verify_trace})


def full_config(training, **drafter):
    return {
        "actor_rollout_ref": {
            "rollout": {
                "drafter": {
                    "enable": True,
                    "speculative_algorithm": "DSPARK",
                    "rollout": {"spec_verify_tokens": 7},
                    "training": training,
                    **drafter,
                }
            }
        },
        "trainer": {"device": "cuda"},
    }


def test_shipped_yaml_resolves_to_off_without_deprecation_warning():
    training = OmegaConf.load(BASE).actor_rollout_ref.rollout.drafter.training
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = resolve_verify_trace_config(training)
    assert config == VerifyTraceConfig()
    assert not config.enabled and not config.needs_trace and not config.capture


@pytest.mark.parametrize(
    "mode, planner, ratio", [("opd", "mixed", 0.25), ("rar", "trace", 0.0)]
)
def test_null_planner_and_ratio_follow_mode(mode, planner, ratio):
    config = resolve(
        mode=mode, capture=True, anchor_planner=None, random_anchor_ratio=None
    )
    assert (config.anchor_planner, config.random_anchor_ratio) == (planner, ratio)
    assert config.missing_trace_policy == "error"


def test_mode_off_parsed_as_boolean_false_is_off():
    assert resolve(mode=False).mode == "off"


def test_derived_flags():
    opd = resolve(mode="opd", capture=True)
    assert opd.needs_trace and opd.overrides_loss_mask and not opd.trace_optional
    assert opd.label == "Draft-OPD"
    rar = resolve(mode="rar", capture=True, missing_trace_policy="uniform")
    assert rar.needs_trace and rar.trace_optional and not rar.overrides_loss_mask
    assert not resolve(mode="rar", anchor_planner="random").needs_trace
    # opd=random still consumes the trace column for its batch contract.
    assert resolve(mode="opd", anchor_planner="random").needs_trace
    capture_only = resolve(mode="off", capture=True)
    assert capture_only.capture and not capture_only.needs_trace


def test_legacy_alias_maps_every_key_and_warns_once():
    legacy = {
        "enable": True,
        "capture_verify_trace": True,
        "anchor_planner": "trace",
        "random_anchor_ratio": 0.5,
        "max_policy_staleness": 1,
        "max_drafter_staleness": 2,
        "loss": "ce",
        "first_reject_weight": 3.0,
        "chunk_size": 64,
    }
    with pytest.warns(FutureWarning, match="drafter_opd is deprecated"):
        config = resolve_verify_trace_config({"drafter_opd": legacy})
    assert config == VerifyTraceConfig(
        mode="opd",
        capture=True,
        anchor_planner="trace",
        random_anchor_ratio=0.5,
        max_policy_staleness=1,
        max_drafter_staleness=2,
        opd_loss="ce",
        first_reject_weight=3.0,
        chunk_size=64,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve_verify_trace_config({"drafter_opd": legacy})


def test_legacy_alias_matches_new_keys_on_composed_yaml():
    base = OmegaConf.load(BASE)
    old = OmegaConf.merge(
        base,
        OmegaConf.from_dotlist(
            [
                "actor_rollout_ref.rollout.drafter.training.drafter_opd.enable=true",
                "actor_rollout_ref.rollout.drafter.training.drafter_opd.capture_verify_trace=true",
                "actor_rollout_ref.rollout.drafter.training.drafter_opd.loss=ce",
            ]
        ),
    )
    new = OmegaConf.merge(
        base,
        OmegaConf.from_dotlist(
            [
                "actor_rollout_ref.rollout.drafter.training.verify_trace.mode=opd",
                "actor_rollout_ref.rollout.drafter.training.verify_trace.capture=true",
                "actor_rollout_ref.rollout.drafter.training.verify_trace.opd.loss=ce",
            ]
        ),
    )
    with pytest.warns(FutureWarning):
        old_config = resolve_verify_trace_config(
            old.actor_rollout_ref.rollout.drafter.training
        )
    assert old_config == resolve_verify_trace_config(
        new.actor_rollout_ref.rollout.drafter.training
    )


def test_legacy_defaults_do_not_override_new_keys():
    training = {
        "verify_trace": {"mode": "rar", "capture": True},
        "drafter_opd": {"enable": False, "anchor_planner": "mixed"},
    }
    with pytest.warns(FutureWarning):
        config = resolve_verify_trace_config(training)
    assert (config.mode, config.anchor_planner) == ("rar", "trace")


@pytest.mark.parametrize(
    "new, legacy, message",
    [
        ({"mode": "rar"}, {"enable": True}, "drafter_opd.enable"),
        ({"opd": {"loss": "ce"}}, {"loss": "e2e_tv", "enable": True}, None),
        ({"opd": {"chunk_size": 8}}, {"chunk_size": 16}, "drafter_opd.chunk_size"),
    ],
)
def test_conflicting_legacy_and_new_keys_fail(new, legacy, message):
    training = {"verify_trace": new, "drafter_opd": legacy}
    if message is None:
        # A legacy default never conflicts with an explicit new value.
        with pytest.warns(FutureWarning):
            assert resolve_verify_trace_config(training).opd_loss == "ce"
        return
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match=message):
        resolve_verify_trace_config(training)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown verify_trace options"):
        resolve(mode="opd", capture=True, planner="trace")
    with pytest.raises(ValueError, match=r"opd\.lr"):
        resolve(mode="opd", capture=True, opd={"lr": 1})


@pytest.mark.parametrize(
    "new_key, explicit, legacy_key, legacy_value",
    [
        ("mode", "off", "enable", True),
        ("mode", False, "enable", True),
        ("capture", False, "capture_verify_trace", True),
        ("max_policy_staleness", 0, "max_policy_staleness", 1),
        ("max_drafter_staleness", 0, "max_drafter_staleness", 1),
        ("opd.loss", "e2e_tv", "loss", "ce"),
        ("opd.first_reject_weight", 2.0, "first_reject_weight", 3.0),
        ("opd.chunk_size", 1024, "chunk_size", 64),
    ],
)
def test_composed_yaml_preserves_explicit_defaults(
    new_key, explicit, legacy_key, legacy_value
):
    training = OmegaConf.load(BASE).actor_rollout_ref.rollout.drafter.training
    OmegaConf.update(training, f"drafter_opd.{legacy_key}", legacy_value)
    # An omitted new key accepts the legacy value.
    with pytest.warns(FutureWarning):
        resolve_verify_trace_config(training)
    vtc_module._legacy_warned = False
    OmegaConf.update(training, f"verify_trace.{new_key}", explicit)
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="Conflicting"):
        resolve_verify_trace_config(training)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"mode": "fast"}, "verify_trace.mode"),
        ({"mode": "opd", "anchor_planner": "invalid"}, "anchor_planner"),
        ({"mode": "opd", "random_anchor_ratio": 1.1}, "random_anchor_ratio"),
        ({"mode": "opd", "random_anchor_ratio": True}, "random_anchor_ratio"),
        ({"mode": "opd", "max_policy_staleness": -1}, "max_policy_staleness"),
        ({"mode": "opd", "opd": {"loss": "invalid"}}, "loss=ce"),
        (
            {"mode": "opd", "opd": {"first_reject_weight": float("nan")}},
            "first_reject_weight",
        ),
        ({"mode": "opd", "opd": {"chunk_size": 0}}, "chunk_size"),
        (
            {"mode": "opd", "missing_trace_policy": "uniform"},
            "missing_trace_policy=error",
        ),
        ({"mode": "rar", "missing_trace_policy": "drop"}, "missing_trace_policy"),
    ],
)
def test_invalid_values_fail_on_resolution(options, message):
    with pytest.raises(ValueError, match=message):
        resolve(**options)


def test_disabled_mode_skips_objective_value_checks():
    assert resolve(mode="off", opd={"chunk_size": 0}).chunk_size == 0


def test_startup_validation_accepts_opd_and_capture_only():
    validate_verify_trace_config(
        full_config({"verify_trace": {"mode": "opd", "capture": True}})
    )
    validate_verify_trace_config(full_config({"verify_trace": {"capture": True}}))


@pytest.mark.parametrize(
    "training, drafter, message",
    [
        ({"verify_trace": {"mode": "opd"}}, {}, "capture=true"),
        (
            {"verify_trace": {"mode": "opd", "capture": True}},
            {"enable": False},
            "drafter.enable",
        ),
        (
            {"verify_trace": {"mode": "opd", "capture": True}},
            {"speculative_algorithm": "EAGLE3"},
            "DFLASH and DSPARK",
        ),
        (
            {"verify_trace": {"mode": "opd", "capture": True}, "dspark_block_size": 5},
            {},
            "spec_verify_tokens",
        ),
        (
            {
                "verify_trace": {"mode": "opd", "capture": True},
                "packing": {"enable": True},
            },
            {},
            "packing.enable=false",
        ),
        (
            {
                "verify_trace": {"mode": "opd", "capture": True},
                "specopd": {"enable": True},
            },
            {},
            "only one of SpecOPD",
        ),
        ({"verify_trace": {"mode": "rar", "capture": True}}, {}, "not implemented"),
    ],
)
def test_startup_validation_failures(training, drafter, message):
    with pytest.raises(ValueError, match=message):
        validate_verify_trace_config(full_config(training, **drafter))


def test_startup_validation_rejects_unsupported_device():
    config = full_config({"verify_trace": {"mode": "opd", "capture": True}})
    config["trainer"]["device"] = "cpu"
    with pytest.raises(ValueError, match="CUDA or Ascend NPU"):
        validate_verify_trace_config(config)


def test_specopd_uses_shared_reject_weight_and_exclusion():
    training = {
        "verify_trace": {"opd": {"first_reject_weight": 3.0}},
        "specopd": {"enable": True},
    }
    spec = SpecOPDConfig.from_training(training, algorithm="dspark", verify_tokens=7)
    assert spec.first_reject_weight == 3.0
    config = full_config(
        {**training, "verify_trace": {"mode": "opd", "capture": True}},
    )
    with pytest.raises(ValueError, match="only one of SpecOPD and verify_trace"):
        validate_specopd_config(config)
