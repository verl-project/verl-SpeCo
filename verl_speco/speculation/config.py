# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerConfig:
    enabled: bool = False
    mode: str = "auto"
    publication: str = "recommend"
    save_json: bool = False
    allow_probes: bool = True
    trial_steps: int = 3
    cooldown_steps: int = 5
    max_regression: float = 0.05
    history_windows: int = 32
    min_samples: int = 256
    min_timed_rounds: int = 8
    verification_quantile: float = 0.95
    output_retention: float = 0.98
    cap_hit_threshold: float = 0.8
    min_improvement: float = 0.03

    def __post_init__(self):
        if self.mode not in (
            "auto",
            "av_guided",
            "empirical",
        ) or self.publication not in ("recommend", "online"):
            raise ValueError(
                "optimizer requires auto, av_guided or empirical mode and recommend or online publication"
            )
        for name in (
            "history_windows",
            "min_samples",
            "min_timed_rounds",
            "trial_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"optimizer.{name} must be a positive integer")
        for name in ("verification_quantile", "output_retention", "cap_hit_threshold"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"optimizer.{name} must be in (0,1]")
        if not 0 <= self.min_improvement < 1:
            raise ValueError("optimizer.min_improvement must be in [0,1)")
        if type(self.cooldown_steps) is not int or self.cooldown_steps < 0:
            raise ValueError("optimizer.cooldown_steps must be a nonnegative integer")
        if not 0 < self.max_regression < 1:
            raise ValueError("optimizer.max_regression must be in (0,1)")
        for name in ("enabled", "save_json", "allow_probes"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"optimizer.{name} must be boolean")


@dataclass(frozen=True)
class WorkloadConfig:
    enabled: bool = False
    dynamic_k: bool = True
    adaptive_verification: bool = False
    metrics_interval: int = 128
    profile_interval: int = 16
    capture_all_k: bool = True
    optimizer: OptimizerConfig = OptimizerConfig()

    @classmethod
    def from_drafter(cls, drafter):
        values = drafter.get("workload_aware") or {}
        if not values.get("enabled"):
            return cls()
        options = cls(
            True,
            values.get("dynamic_k", True),
            values.get("adaptive_verification", False),
            int(values.get("metrics_interval", 128)),
            int(values.get("profile_interval", 16)),
            values.get("capture_all_k", True),
            OptimizerConfig(**(values.get("optimizer") or {})),
        )
        if min(options.metrics_interval, options.profile_interval) < 0:
            raise ValueError("workload_aware intervals must be nonnegative")
        if options.optimizer.enabled and not options.metrics_interval:
            raise ValueError("workload_aware.optimizer requires metrics_interval > 0")
        if options.optimizer.enabled and options.optimizer.publication == "online":
            if not options.dynamic_k or not options.profile_interval:
                raise ValueError(
                    "online publication requires dynamic_k and profile_interval > 0"
                )
        return options
