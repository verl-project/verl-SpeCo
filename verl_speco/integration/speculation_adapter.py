# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Runtime boundary for automatic K planning and worker feedback."""

from typing import Protocol

from verl_speco.speculation.types import DrafterProfile, SpeculationPlan


class SpeculationRuntimeAdapter(Protocol):
    def apply_startup(self, spec: dict, plan: SpeculationPlan) -> None: ...
    def snapshots(self, servers, cursors) -> list[dict]: ...


class VLLMSpeculationAdapter:
    schedule_field = "num_speculative_tokens_per_batch_size"

    @staticmethod
    def profile(**runtime) -> DrafterProfile:
        import sys
        from importlib.metadata import PackageNotFoundError, version

        try:
            release = version("vllm")
        except PackageNotFoundError:
            release = "unknown"
        # Never initialize an accelerator on a CPU-only trainer to probe fields.
        native = getattr(
            sys.modules.get("vllm.config.speculative"), "SpeculativeConfig", None
        )
        fields = getattr(native, "__dataclass_fields__", None)
        return DrafterProfile(
            engine="vllm",
            version=release,
            config_fields=frozenset(fields) if fields else None,
            **runtime,
        )

    def apply_startup(self, spec, plan):
        if plan.schedule:
            spec.setdefault(self.schedule_field, [list(row) for row in plan.schedule])

    def snapshots(self, servers, cursors):
        import ray

        refs = [
            server.speco_verification_snapshots.remote(cursors) for server in servers
        ]
        replies = ray.get(refs, timeout=10)
        return [
            item
            for replica in replies
            for worker in replica
            if worker
            for item in worker
        ]
