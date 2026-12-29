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
        if native is None and runtime.get("ascend") and runtime.get("runner_v2"):
            try:
                from vllm.config.speculative import SpeculativeConfig

                native = SpeculativeConfig
            except ImportError:
                pass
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
        return self.read_snapshots(self.request_snapshots(servers, cursors))

    @staticmethod
    def request_snapshots(servers, cursors):
        return [
            server.speco_verification_snapshots.remote(cursors) for server in servers
        ]

    @staticmethod
    def _preview(value, limit=240):
        text = repr(value)
        return text if len(text) <= limit else text[: limit - 3] + "..."

    @classmethod
    def read_snapshots(cls, refs, routes=None):
        import ray

        replies = ray.get(refs, timeout=10)
        if not isinstance(replies, (list, tuple)):
            raise TypeError(
                "Expected list/tuple of replica replies from ray.get, got "
                f"{type(replies).__name__}: {cls._preview(replies)}"
            )
        windows = []
        for index, replica in enumerate(replies):
            if not isinstance(replica, (list, tuple)):
                raise TypeError(
                    f"Expected worker reply list for replica {index}, got "
                    f"{type(replica).__name__}: {cls._preview(replica)}"
                )
            for worker_index, worker in enumerate(replica):
                if not worker:
                    continue
                if not isinstance(worker, (list, tuple)):
                    raise TypeError(
                        f"Expected snapshot list for replica {index} worker "
                        f"{worker_index}, got {type(worker).__name__}: "
                        f"{cls._preview(worker)}"
                    )
                for item_index, item in enumerate(worker):
                    if (
                        not isinstance(item, dict)
                        or "worker" not in item
                        or "sequence" not in item
                        or "rows" not in item
                    ):
                        raise TypeError(
                            f"Expected snapshot dict for replica {index} worker "
                            f"{worker_index} item {item_index}, got "
                            f"{type(item).__name__}: {cls._preview(item)}"
                        )
                    if routes is not None:
                        if routes.setdefault(item["worker"], index) != index:
                            raise ValueError(
                                "Duplicate speculation worker across replicas"
                            )
                    windows.append(item)
        return windows
