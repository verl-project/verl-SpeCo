# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from dataclasses import dataclass
from enum import Enum


class Support(str, Enum):
    YES = "supported"
    NO = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DrafterProfile:
    algorithm: str
    method: str
    engine: str
    version: str
    runner_v2: bool
    ascend: bool
    synchronous: bool
    single_tp_engine: bool
    specopd: bool = False
    config_fields: frozenset[str] | None = None
    trainer_mode: str = "sync"
    tp_replicas: int = 0


@dataclass(frozen=True)
class SpeculationCapabilities:
    automatic_k: Support
    reason: str
    verification_metrics: Support = Support.UNKNOWN
    adaptive_verification: Support = Support.UNKNOWN
    joint_execution: Support = Support.UNKNOWN
    hot_update: Support = Support.UNKNOWN


@dataclass(frozen=True)
class SpeculationPlan:
    mode: str
    reason: str
    schedule: tuple[tuple[int, int, int], ...] = ()
    version: int = 0
