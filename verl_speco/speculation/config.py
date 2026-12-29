# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class OptimizerConfig:
    enabled: bool = False
    mode: str = "auto"
    publication: str = "recommend"
    save_json: bool = False
    allow_probes: bool = True
    warmup_steps: int = 0
    trial_steps: int = 3
    cooldown_steps: int = 5
    short_run_steps: int = 20
    short_cooldown_steps: int = 2
    max_trial_extension: int = 2
    failure_backoff_steps: int = 4
    robust_cost: bool = True
    min_cost_windows: int = 5
    min_control_groups: int = 3
    max_cost_dispersion: float = 0.25
    outlier_threshold: float = 3.5
    max_regression: float = 0.05
    history_windows: int = 32
    min_samples: int = 256
    min_timed_rounds: int = 8
    verification_quantile: float = 0.95
    output_retention: float = 0.98
    cap_hit_threshold: float = 0.8
    max_advance_loss: float = 0.02
    min_verification_saving: float = 0.05
    zero_verify_warning: float = 0.30
    min_improvement: float = 0.03
    adaptive_intervals: bool = False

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
            "min_cost_windows",
            "min_control_groups",
            "history_windows",
            "min_samples",
            "min_timed_rounds",
            "trial_steps",
            "failure_backoff_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"optimizer.{name} must be a positive integer")
        for name in ("verification_quantile", "output_retention", "cap_hit_threshold"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"optimizer.{name} must be in (0,1]")
        for name in (
            "max_advance_loss",
            "min_verification_saving",
            "zero_verify_warning",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"optimizer.{name} must be in [0,1]")
        if not 0 <= self.min_improvement < 1:
            raise ValueError("optimizer.min_improvement must be in [0,1)")
        if type(self.max_trial_extension) is not int or self.max_trial_extension < 0:
            raise ValueError(
                "optimizer.max_trial_extension must be a nonnegative integer"
            )
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("optimizer.warmup_steps must be a nonnegative integer")
        for name in ("short_run_steps", "short_cooldown_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"optimizer.{name} must be a nonnegative integer")
        if type(self.cooldown_steps) is not int or self.cooldown_steps < 0:
            raise ValueError("optimizer.cooldown_steps must be a nonnegative integer")
        if not 0 < self.max_regression < 1:
            raise ValueError("optimizer.max_regression must be in (0,1)")
        if (
            not 0 < self.max_cost_dispersion < 1
            or not 0 < self.outlier_threshold < float("inf")
        ):
            raise ValueError("Invalid robust cost thresholds")
        for name in ("enabled", "save_json", "allow_probes", "robust_cost"):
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
    matrix: tuple = ()
    detailed_metrics: bool = False

    def schedule(self, capacity, maximum):
        if not capacity or not maximum:
            raise ValueError(
                "matrix requires positive max_num_seqs and num_speculative_tokens"
            )
        end = 0
        for lo, hi, k in self.matrix:
            if lo != end + 1 or hi < lo or not 0 <= k <= maximum:
                raise ValueError(
                    "matrix must be contiguous from BS=1 with K in [0,Kmax]"
                )
            end = hi
        if end != capacity:
            raise ValueError("matrix must cover exactly max_num_seqs")
        return [list(row) for row in self.matrix]

    @classmethod
    def from_drafter(cls, drafter):
        values = drafter.get("workload_aware") or {}
        if not values.get("enabled"):
            return cls()
        strategy = values.get("strategy")
        settings = dict(values.get("optimizer") or {})
        # Older serialized configurations may contain retired probe limits.
        settings.pop("probe_window_steps", None)
        settings.pop("max_probes", None)
        opt = OptimizerConfig(**settings)
        if strategy is not None:
            if strategy not in ("static", "observe", "recommend", "auto"):
                raise ValueError("invalid workload_aware.strategy")
            opt = replace(
                opt,
                enabled=strategy in ("recommend", "auto"),
                publication="online" if strategy == "auto" else "recommend",
                adaptive_intervals=True,
                robust_cost=True,
            )
        matrix = values.get("matrix")
        if matrix is not None:
            from collections.abc import Sequence

            if (
                not values.get("dynamic_k", True)
                or not isinstance(matrix, Sequence)
                or not matrix
                or any(
                    not isinstance(row, Sequence)
                    or len(row) != 3
                    or any(type(v) is not int for v in row)
                    for row in matrix
                )
            ):
                raise ValueError("matrix requires dynamic_k and rows of three integers")
        interval = values.get("profile_interval")
        if interval is None:
            interval = 8 if strategy else 16
        if type(values.get("detailed_metrics", False)) is not bool:
            raise ValueError("workload_aware.detailed_metrics must be boolean")
        options = cls(
            True,
            values.get("dynamic_k", True),
            values.get("adaptive_verification", False),
            0 if strategy == "static" else int(values.get("metrics_interval", 128)),
            0 if strategy == "static" else int(interval),
            values.get("capture_all_k", True),
            opt,
            tuple(tuple(row) for row in matrix or ()),
            detailed_metrics=values.get("detailed_metrics", False),
        )
        if min(options.metrics_interval, options.profile_interval) < 0:
            raise ValueError("workload_aware intervals must be nonnegative")
        if strategy in ("auto", "recommend") and not options.profile_interval:
            raise ValueError("interval optimization requires timing")
        if options.optimizer.enabled and not options.metrics_interval:
            raise ValueError("workload_aware.optimizer requires metrics_interval > 0")
        if (
            options.optimizer.enabled
            and options.optimizer.publication == "online"
            and (not options.dynamic_k or not options.profile_interval)
        ):
            raise ValueError(
                "online publication requires dynamic_k and profile_interval > 0"
            )
        return options
