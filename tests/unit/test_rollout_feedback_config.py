# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Contracts for the shared ``training.rollout_feedback`` entry point."""

import warnings
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import verl_speco.rollout_feedback_config as vtc_module
from verl_speco.specopd_config import SpecOPDConfig, validate_specopd_config
from verl_speco.rollout_feedback_config import (
    RolloutFeedbackConfig,
    resolve_rollout_feedback_config,
    validate_rollout_feedback_config,
)

BASE = Path(vtc_module.__file__).parent / "config/speco_base.yaml"


@pytest.fixture(autouse=True)
def reset_legacy_warning(monkeypatch):
    monkeypatch.setattr(vtc_module, "_legacy_warned", False)
    monkeypatch.setattr(vtc_module, "_specopd_legacy_warned", False)


def resolve(**feedback):
    return resolve_rollout_feedback_config({"rollout_feedback": feedback})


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
        config = resolve_rollout_feedback_config(training)
    assert config == RolloutFeedbackConfig()
    assert not config.enabled and not config.needs_trace and not config.capture


@pytest.mark.parametrize("mode", ["off", "opd", "rar", "specopd"])
@pytest.mark.parametrize("capture", ["false", "0", 0, 1, [], {}])
def test_capture_rejects_non_booleans_in_every_mode(mode, capture):
    with pytest.raises(ValueError, match="capture to be a boolean"):
        resolve(mode=mode, capture=capture)


@pytest.mark.parametrize("mode", ["off", "opd", "rar", "specopd"])
@pytest.mark.parametrize("capture", [False, True])
def test_capture_booleans_round_trip_including_capture_only(mode, capture):
    assert resolve(mode=mode, capture=capture).capture is capture


@pytest.mark.parametrize("key", ["los", "capture_verify_trac", "anchor_plannner"])
def test_legacy_opd_rejects_unknown_options(key):
    with pytest.raises(ValueError, match="unknown drafter_opd options"):
        resolve_rollout_feedback_config({"drafter_opd": {key: "ce"}})
    assert resolve_rollout_feedback_config({"drafter_opd": {"loss": "ce"}}).opd_loss == "ce"


@pytest.mark.parametrize("mode,alias", [("opd", "drafter_opd"), ("specopd", "specopd")])
@pytest.mark.parametrize("old_weight", [2, 2.0])
def test_shipped_legacy_weight_does_not_conflict_with_explicit_weight(mode, alias, old_weight):
    training = {
        alias: {"enable": True, "first_reject_weight": old_weight},
        "rollout_feedback": {"mode": mode, "first_reject_weight": 3.0},
    }
    assert resolve_rollout_feedback_config(training).first_reject_weight == 3.0
    training[alias]["first_reject_weight"] = 3.0
    training["rollout_feedback"]["first_reject_weight"] = 4.0
    with pytest.raises(ValueError, match="Conflicting"):
        resolve_rollout_feedback_config(training)


@pytest.mark.parametrize("key,value", [
    ("max_policy_staleness", False), ("max_drafter_staleness", False),
    ("max_policy_staleness", 0.0), ("chunk_size", 1024.0),
])
@pytest.mark.parametrize("legacy", [False, True])
def test_opd_legacy_defaults_preserve_invalid_numeric_types(key, value, legacy):
    options = {"opd": {"chunk_size": value}} if key == "chunk_size" else {key: value}
    training = (
        {"drafter_opd": {"enable": True, key: value}}
        if legacy else {"rollout_feedback": {"mode": "opd", **options}}
    )
    with pytest.raises(ValueError, match=key):
        resolve_rollout_feedback_config(training)


@pytest.mark.parametrize("key,value", [
    ("anchor_count", False), ("microbatch_trajectories", True),
    ("scoring_token_budget", 9216.0),
])
@pytest.mark.parametrize("legacy", [False, True])
def test_specopd_legacy_defaults_preserve_invalid_numeric_types(key, value, legacy):
    training = (
        {"specopd": {"enable": True, key: value}}
        if legacy else {"rollout_feedback": {"mode": "specopd", "specopd": {key: value}}}
    )
    with pytest.raises(ValueError, match=key):
        SpecOPDConfig.from_training(training, algorithm="DSPARK")


def test_genuine_legacy_integer_defaults_still_work():
    result = resolve_rollout_feedback_config({"drafter_opd": {
        "enable": True, "max_policy_staleness": 0, "chunk_size": 1024,
    }})
    assert type(result.max_policy_staleness) is int and result.max_policy_staleness == 0
    spec = SpecOPDConfig.from_training({"specopd": {
        "enable": True, "anchor_count": 0, "microbatch_trajectories": 1,
    }}, algorithm="DSPARK")
    assert type(spec.anchor_count) is int and spec.anchor_count == 0


@pytest.mark.parametrize("alias,key,bad,default", [
    ("drafter_opd", "max_policy_staleness", False, 0),
    ("drafter_opd", "max_policy_staleness", 0.0, 0),
    ("specopd", "anchor_count", False, 0),
    ("specopd", "microbatch_trajectories", True, 1),
])
def test_explicit_new_defaults_cannot_hide_invalid_alias_types(alias, key, bad, default):
    mode = "opd" if alias == "drafter_opd" else "specopd"
    options = {key: default} if mode == "opd" else {"specopd": {key: default}}
    training = {alias: {"enable": True, key: bad},
                "rollout_feedback": {"mode": mode, **options}}
    with pytest.raises(ValueError, match=key):
        resolve_rollout_feedback_config(training)


@pytest.mark.parametrize("value", [False, True, 0, 1, "false"])
def test_invalid_legacy_capture_is_not_hidden_by_new_value(value):
    training = {"drafter_opd": {"capture_verify_trace": value},
                "rollout_feedback": {"mode": "off", "capture": False}}
    if type(value) is bool and value is False:
        assert resolve_rollout_feedback_config(training).capture is False
    else:
        with pytest.raises(ValueError, match="capture"):
            resolve_rollout_feedback_config(training)


@pytest.mark.parametrize("algorithm,capacity", [(" DSPARK ", 7), ("dflash ", 15)])
def test_startup_normalizes_algorithm_whitespace(algorithm, capacity):
    config = full_config(
        {"rollout_feedback": {"mode": "opd", "capture": True}},
        speculative_algorithm=algorithm, rollout={"spec_verify_tokens": capacity},
    )
    assert validate_rollout_feedback_config(config).mode == "opd"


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
        config = resolve_rollout_feedback_config({"drafter_opd": legacy})
    assert config == RolloutFeedbackConfig(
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
        resolve_rollout_feedback_config({"drafter_opd": legacy})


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
                "actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode=opd",
                "actor_rollout_ref.rollout.drafter.training.rollout_feedback.capture=true",
                "actor_rollout_ref.rollout.drafter.training.rollout_feedback.opd.loss=ce",
            ]
        ),
    )
    with pytest.warns(FutureWarning):
        old_config = resolve_rollout_feedback_config(
            old.actor_rollout_ref.rollout.drafter.training
        )
    assert old_config == resolve_rollout_feedback_config(
        new.actor_rollout_ref.rollout.drafter.training
    )


def test_legacy_defaults_do_not_override_new_keys():
    training = {
        "rollout_feedback": {"mode": "rar", "capture": True},
        "drafter_opd": {"enable": False, "anchor_planner": "mixed"},
    }
    with pytest.warns(FutureWarning):
        config = resolve_rollout_feedback_config(training)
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
    training = {"rollout_feedback": new, "drafter_opd": legacy}
    if message is None:
        # A legacy default never conflicts with an explicit new value.
        with pytest.warns(FutureWarning):
            assert resolve_rollout_feedback_config(training).opd_loss == "ce"
        return
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match=message):
        resolve_rollout_feedback_config(training)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown rollout_feedback options"):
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
        ("first_reject_weight", 2.0, "first_reject_weight", 3.0),
        ("opd.chunk_size", 1024, "chunk_size", 64),
    ],
)
def test_composed_yaml_preserves_explicit_defaults(
    new_key, explicit, legacy_key, legacy_value
):
    training = OmegaConf.load(BASE).actor_rollout_ref.rollout.drafter.training
    OmegaConf.update(training, f"drafter_opd.{legacy_key}", legacy_value)
    if legacy_key == "first_reject_weight":
        training.drafter_opd.enable = True
    # An omitted new key accepts the legacy value.
    with pytest.warns(FutureWarning):
        resolve_rollout_feedback_config(training)
    vtc_module._legacy_warned = False
    OmegaConf.update(training, f"rollout_feedback.{new_key}", explicit)
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="Conflicting"):
        resolve_rollout_feedback_config(training)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"mode": "fast"}, "rollout_feedback.mode"),
        ({"mode": "opd", "anchor_planner": "invalid"}, "anchor_planner"),
        ({"mode": "opd", "random_anchor_ratio": 1.1}, "random_anchor_ratio"),
        ({"mode": "opd", "random_anchor_ratio": True}, "random_anchor_ratio"),
        ({"mode": "opd", "max_policy_staleness": -1}, "max_policy_staleness"),
        ({"mode": "opd", "opd": {"loss": "invalid"}}, "loss=ce"),
        (
            {"mode": "opd", "first_reject_weight": float("nan")},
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
    validate_rollout_feedback_config(
        full_config({"rollout_feedback": {"mode": "opd", "capture": True}})
    )
    validate_rollout_feedback_config(
        full_config({"rollout_feedback": {"capture": True}})
    )


@pytest.mark.parametrize(
    "training, drafter, message",
    [
        ({"rollout_feedback": {"mode": "opd"}}, {}, "capture=true"),
        (
            {"rollout_feedback": {"mode": "opd", "capture": True}},
            {"enable": False},
            "drafter.enable",
        ),
        (
            {"rollout_feedback": {"mode": "opd", "capture": True}},
            {"speculative_algorithm": "EAGLE3"},
            "DFLASH and DSPARK",
        ),
        (
            {
                "rollout_feedback": {"mode": "opd", "capture": True},
                "dspark_block_size": 5,
            },
            {},
            "spec_verify_tokens",
        ),
        (
            {
                "rollout_feedback": {"mode": "opd", "capture": True},
                "packing": {"enable": True},
            },
            {},
            "packing.enable=false",
        ),
        (
            {
                "rollout_feedback": {"mode": "opd", "capture": True},
                "specopd": {"enable": True},
            },
            {},
            "Conflicting specopd.enable",
        ),
        ({"rollout_feedback": {"mode": "rar", "capture": True}}, {}, "not implemented"),
    ],
)
def test_startup_validation_failures(training, drafter, message):
    with pytest.raises(ValueError, match=message):
        validate_rollout_feedback_config(full_config(training, **drafter))


def test_startup_validation_rejects_unsupported_device():
    config = full_config({"rollout_feedback": {"mode": "opd", "capture": True}})
    config["trainer"]["device"] = "cpu"
    with pytest.raises(ValueError, match="CUDA or Ascend NPU"):
        validate_rollout_feedback_config(config)


def test_specopd_uses_shared_reject_weight_and_exclusion():
    training = {
        "rollout_feedback": {"first_reject_weight": 3.0},
        "specopd": {"enable": True},
    }
    spec = SpecOPDConfig.from_training(training, algorithm="dspark", verify_tokens=7)
    assert spec.first_reject_weight == 3.0
    config = full_config(
        {**training, "rollout_feedback": {"mode": "opd", "capture": True}},
    )
    with pytest.raises(ValueError, match="Conflicting specopd.enable"):
        validate_specopd_config(config)


@pytest.mark.parametrize("mode", ["off", "opd", "rar", "specopd"])
@pytest.mark.parametrize(
    "opd_weight,spec_weight", [(None, None), (1.5, None), (None, 3.0), (1.5, 3.0)]
)
def test_legacy_weights_resolve_after_mode(mode, opd_weight, spec_weight):
    training = {
        "rollout_feedback": {"mode": mode},
        "drafter_opd": {"first_reject_weight": opd_weight},
        "specopd": {"first_reject_weight": spec_weight},
    }
    result = resolve_rollout_feedback_config(training)
    expected = 2.0
    if mode == "opd":
        expected = opd_weight if opd_weight is not None else 2.0
    elif mode == "specopd":
        expected = (
            spec_weight
            if spec_weight is not None
            else opd_weight
            if opd_weight is not None
            else 2.0
        )
    assert result.first_reject_weight == expected


@pytest.mark.parametrize("mode", ["off", "opd", "rar", "specopd"])
@pytest.mark.parametrize("alias", ["drafter_opd", "specopd"])
def test_new_weight_conflicts_only_with_corresponding_alias(mode, alias):
    training = {
        "rollout_feedback": {"mode": mode, "first_reject_weight": 4.0},
        alias: {"first_reject_weight": 3.0},
    }
    corresponding = {"opd": "drafter_opd", "specopd": "specopd"}.get(mode)
    if alias == corresponding:
        with pytest.raises(
            ValueError, match=f"Conflicting {alias}.first_reject_weight"
        ):
            resolve_rollout_feedback_config(training)
    else:
        assert resolve_rollout_feedback_config(training).first_reject_weight == 4.0


@pytest.mark.parametrize("block", ["opd", "specopd"])
def test_nested_reject_weights_are_not_valid_entry_points(block):
    with pytest.raises(ValueError, match=f"{block}.first_reject_weight"):
        resolve(mode="specopd", **{block: {"first_reject_weight": 3.0}})


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "anchors,expected", [(0, 0), (32, 32), (64, 64), (None, 0), ("auto", 64)]
)
def test_specopd_anchor_aliases_on_composed_yaml(legacy, anchors, expected):
    training = OmegaConf.load(BASE).actor_rollout_ref.rollout.drafter.training
    training.dspark_num_anchors = 64
    if legacy:
        training.specopd.enable = True
        training.specopd.anchor_count = anchors
        if anchors is None:
            expected = 64
    else:
        training.rollout_feedback.mode = "specopd"
        training.rollout_feedback.specopd.anchor_count = anchors
    result = SpecOPDConfig.from_training(training, algorithm="dspark", verify_tokens=7)
    assert result.enable and result.anchor_count == expected
    if expected:
        assert result.random_anchor_count == expected // 4
        assert result.max_branches_per_request == expected * 3 // 4


def test_specopd_enabled_without_capture_skips_all_l1_startup_checks():
    training = {
        "rollout_feedback": {
            "mode": "specopd",
            "capture": False,
            "anchor_planner": "unused",
            "random_anchor_ratio": -1,
            "max_policy_staleness": -1,
        },
        "packing": {"enable": True},
    }
    feedback = validate_rollout_feedback_config(
        full_config(training, speculative_algorithm="unused")
    )
    assert feedback.enabled and not feedback.uses_verify_trace
    assert not feedback.needs_trace and not feedback.overrides_loss_mask


def test_two_legacy_enables_fail_before_objective_startup():
    with pytest.raises(ValueError, match="only one of SpecOPD and Draft-OPD"):
        resolve_rollout_feedback_config(
            {"drafter_opd": {"enable": True}, "specopd": {"enable": True}}
        )


@pytest.mark.parametrize("mode", ["off", "opd", "rar", "specopd"])
def test_conflicting_legacy_enable_and_explicit_mode(mode):
    for alias, legacy_mode in [("drafter_opd", "opd"), ("specopd", "specopd")]:
        training = {"rollout_feedback": {"mode": mode}, alias: {"enable": True}}
        if mode != legacy_mode:
            with pytest.raises(ValueError, match="Conflicting"):
                resolve_rollout_feedback_config(training)
        else:
            assert resolve_rollout_feedback_config(training).mode == mode


def test_specopd_alias_warns_once_and_defaults_do_not_override_new_keys():
    training = OmegaConf.load(BASE).actor_rollout_ref.rollout.drafter.training
    training.rollout_feedback.mode = "specopd"
    training.rollout_feedback.specopd.anchor_count = "auto"
    training.rollout_feedback.specopd.objective = "tv"
    training.dspark_num_anchors = 32
    training.specopd.scoring_token_budget = 8192
    with pytest.warns(FutureWarning, match="specopd is deprecated"):
        result = SpecOPDConfig.from_training(
            training, algorithm="dspark", verify_tokens=7
        )
    assert result.anchor_count == 32 and result.objective == "tv"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SpecOPDConfig.from_training(training, algorithm="dspark", verify_tokens=7)
    training.rollout_feedback.specopd.scoring_token_budget = 4096
    with pytest.raises(ValueError, match="Conflicting specopd.scoring_token_budget"):
        SpecOPDConfig.from_training(training, algorithm="dspark", verify_tokens=7)
