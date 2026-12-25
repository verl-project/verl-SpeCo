# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from packaging.version import InvalidVersion, Version

from .types import DrafterProfile, SpeculationCapabilities, Support


ASYNC_MODES = frozenset({"colocate_async", "separate_async"})


def resolve_capabilities(profile: DrafterProfile) -> SpeculationCapabilities:
    """Only enable automatic policies for known execution contracts."""
    from dataclasses import replace

    capabilities = _automatic_policy(profile)
    if profile.engine == "vllm" and profile.config_fields is not None:
        if "num_speculative_tokens_per_batch_size" not in profile.config_fields:
            capabilities = replace(
                capabilities,
                automatic_k=Support.NO,
                reason="vLLM lacks the Dynamic K field",
            )
        if "enable_adaptive_verification" not in profile.config_fields:
            capabilities = replace(
                capabilities,
                adaptive_verification=Support.NO,
                joint_execution=Support.NO,
            )
    return capabilities


def _automatic_policy(profile):
    if profile.engine != "vllm":
        return SpeculationCapabilities(
            Support.UNKNOWN, "no automatic K adapter for " + profile.engine
        )
    if (
        profile.algorithm not in ("DSPARK", "DSV4_DSPARK")
        or profile.method != "dspark"
        or not profile.runner_v2
    ):
        return SpeculationCapabilities(Support.UNKNOWN, "requires native MRV2 DSpark")
    try:
        version = Version(profile.version)
    except InvalidVersion:
        return SpeculationCapabilities(Support.UNKNOWN, "cannot determine vLLM version")
    if version < Version("0.30.0"):
        return SpeculationCapabilities(Support.NO, "requires vLLM >= 0.30.0")
    asynchronous = profile.trainer_mode in ASYNC_MODES
    if not asynchronous and (not profile.synchronous or profile.trainer_mode != "sync"):
        return SpeculationCapabilities(Support.NO, "unknown trainer mode")
    if profile.ascend and (
        profile.config_fields is None
        or "num_speculative_tokens_per_batch_size" not in profile.config_fields
    ):
        return SpeculationCapabilities(
            Support.UNKNOWN, "Ascend MRV2 lacks a confirmed Dynamic K schema"
        )
    if profile.specopd:
        return SpeculationCapabilities(
            Support.NO, "requires MRV2 DSpark without SpecOPD"
        )
    if not profile.single_tp_engine and not (asynchronous and profile.tp_replicas > 1):
        return SpeculationCapabilities(
            Support.NO, "expected one TP engine with DP=PP=1", Support.YES
        )
    return SpeculationCapabilities(
        Support.YES,
        "eligible",
        Support.YES,
        hot_update=Support.UNKNOWN,
    )
