# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Regression contracts for PR 159 lifecycle review."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from verl_speco.integration.vllm_runtime import _SpecoVLLMHttpServerMixin
from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin


@pytest.mark.parametrize("abort", [False, True])
def test_drain_timeout_reports_active_requests_and_bounds_abort(abort):
    class Server(_SpecoVLLMHttpServerMixin):
        async def abort_all_requests(self, **kwargs):
            await asyncio.Event().wait()

    async def scenario():
        server = Server()
        admission = server._speco_rollout_admission()
        async with admission.request():
            admission.close()
            with pytest.raises(RuntimeError, match="active_requests=1"):
                await server.speco_wait_rollout_idle(abort, timeout_s=0.08)
        await server.speco_wait_rollout_idle(abort, timeout_s=0.08)

    asyncio.run(scenario())


@pytest.mark.parametrize("opd", [False, True])
def test_separate_admission_routes_without_changing_non_opd(monkeypatch, opd):
    calls = []
    def server(name):
        return SimpleNamespace(close=SimpleNamespace(remote=lambda: calls.append(name)))
    trainer = SpecoV1Mixin()
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(v1={"trainer_mode": "separate_async"}))
    trainer._speco_v1_opd_config = lambda: opd
    trainer._speco_v1_probe_servers = lambda: [server("hybrid")]
    trainer.standalone_server_manager = SimpleNamespace(server_handles=[server("standalone")])
    import ray
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    trainer._speco_rollout_admission_rpc("close")
    assert calls == (["standalone"] if opd else ["hybrid"])


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
def test_dflash_async_cli_produces_paired_commands(tmp_path, mode):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([
        sys.executable, str(root / "tools/compare_v1_cotrain_draft_opd.py"),
        "--backend", "dflash", "--mode", mode, "--model", "target",
        "--drafter", "draft", "--train-file", "train", "--val-file", "val",
        "--output", str(tmp_path), "--dry-run",
    ], capture_output=True, text=True, check=True)
    baseline, treatment = json.loads(result.stdout).values()
    assert Path(baseline[1]).is_file()
    assert baseline[1] == treatment[1]
    assert "dflash" in baseline[1] and mode in baseline[1]
    assert any(arg.endswith("rollout_feedback.mode=off") for arg in baseline)
    assert any(arg.endswith("rollout_feedback.mode=opd") for arg in treatment)
    assert not list(tmp_path.iterdir())


def test_natural_drain_has_no_default_deadline(monkeypatch):
    async def scenario():
        server = _SpecoVLLMHttpServerMixin()
        gate = server._speco_rollout_admission()
        entered = asyncio.Event()
        release = asyncio.Event()
        async def request():
            async with gate.request():
                entered.set()
                await release.wait()
        task = asyncio.create_task(request())
        await entered.wait()
        gate.close()
        drain = asyncio.create_task(server.speco_wait_rollout_idle())
        for _ in range(3):
            await asyncio.sleep(0)
        assert not drain.done()
        release.set()
        await task
        await drain
    async def forbidden_timeout(*args, **kwargs):
        pytest.fail("natural non-OPD/Bubble drain must not use wait_for")
    monkeypatch.setattr(asyncio, "wait_for", forbidden_timeout)
    asyncio.run(scenario())
