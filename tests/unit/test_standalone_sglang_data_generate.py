# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Unit tests for standalone SGLang DFlash2 rollout-and-capture generation."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
from omegaconf import OmegaConf

from verl_speco import inspect_feature_store
from verl_speco import standalone_data_generate as generation
from verl_speco.integration import dflash2_contract
from verl_speco.producer import input_reader
from verl_speco.producer import sglang_feature_client as sglang_client
from verl_speco.trainer import feature_store as feature_store_mod
from verl_speco.trainer.feature_store import DraftFeatureSample, TorchShardFeatureStore


def _write_trace_segment(
    folder: Path,
    start: int,
    phase: str,
    ids: list[int],
    *,
    width: int = 4,
    rs_filter: str = "split_rows",
    dtype: torch.dtype = torch.bfloat16,
    filename: str | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    name = filename if filename is not None else f"{start:010d}.pt"
    path = folder / name
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "phase": phase,
            "rs_filter": rs_filter,
            "start": start,
            "token_ids": torch.tensor(ids, dtype=torch.int64),
            "hidden_states": torch.tensor(ids, dtype=dtype)[:, None].repeat(1, width),
        },
        tmp,
    )
    tmp.replace(path)


def _extract_capture_id(payload: dict[str, Any], delivery: str = "custom_params") -> str:
    if delivery == "custom_params":
        return str(
            payload["sampling_params"]["custom_params"][sglang_client.TRACE_ID_PARAM]
        )
    return str(payload["rid"])


def _maybe_handle_startup_probe(
    payload: dict[str, Any],
    trace_dir: Path,
    *,
    delivery: str = "custom_params",
    rs_filter: str = "split_rows",
    width: int = 4,
    probe_sink: list[str] | None = None,
) -> httpx.Response | None:
    """Handle the minimal startup probe (`input_ids == [1]`) with prefill + verify."""
    if payload.get("input_ids") != [1]:
        return None
    cid = _extract_capture_id(payload, delivery)
    if probe_sink is not None:
        probe_sink.append(cid)
    max_new = int(payload["sampling_params"]["max_new_tokens"])
    output_ids = [100 + i for i in range(max_new)]
    folder = trace_dir / cid
    _write_trace_segment(folder, 0, "prefill", [1], width=width, rs_filter=rs_filter)
    _write_trace_segment(
        folder,
        1,
        "verify",
        output_ids[: min(4, max_new)],
        width=width,
        rs_filter=rs_filter,
    )
    return httpx.Response(
        200,
        json={
            "output_ids": output_ids,
            "meta_info": {
                "spec_verify_ct": 1,
                "spec_num_correct_drafts": min(3, max_new - 1),
                "spec_num_proposed_drafts": 3,
            },
        },
    )


def _make_sglang_config(tmp_path: Path, *, num_rows: int = 8) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.to_container(
        OmegaConf.load(
            Path(__file__).parents[2]
            / "verl_speco/config/standalone_data_generation.yaml"
        )
    )["standalone_data_generation"]
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    trace_dir = tmp_path / "traces"
    target_dir.mkdir()
    draft_dir.mkdir()
    trace_dir.mkdir()

    (target_dir / "config.json").write_text(
        json.dumps({"text_config": {"hidden_size": 2}}), encoding="utf-8"
    )
    (draft_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": {
                    "target_layer_ids": [0, 8],
                    "block_size": 4,
                    "conv_kernel_size": 4,
                    "conv_group_size": 8,
                    "selector_rank": 16,
                    "selector_top_k": 4,
                },
            }
        ),
        encoding="utf-8",
    )

    input_path = tmp_path / "train_prompt_ids.jsonl"
    input_path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt_id": f"p-{i}",
                    "prompt": f"prompt-{i}",
                    "prompt_ids": [10 + i, 20 + i],
                }
            )
            + "\n"
            for i in range(num_rows)
        ),
        encoding="utf-8",
    )

    cfg.update(
        task="sglang_rollout_hidden",
        input_path=str(input_path),
        output_path=str(tmp_path / "feature_store"),
        resume=True,
        on_error="raise",
        max_samples=0,
    )
    cfg["sglang"].update(
        endpoints=["http://sgl-a:19811", "http://sgl-b:19811"],
        concurrency=8,
        per_endpoint_concurrency=4,
        endpoint_cooldown=0,
        trace_dir=str(trace_dir),
        trace_ready_timeout=0.5,
        probe_capture_on_start=True,
        target_model_path=str(target_dir),
        draft_model_path=str(draft_dir),
        expected_rs_filter="split_rows",
        output_format="torch_shard",
        max_samples_per_shard=4,
        file_concurrency=2,
        validate_outputs=True,
        max_sequence_length=32,
        sampling={
            "max_new_tokens": 5,
            "temperature": 0.8,
            "top_k": 20,
            "top_p": 0.9,
            "ignore_eos": True,
        },
    )
    return cfg


def _server_info_payload(cfg: dict) -> dict:
    return {
        "model_path": cfg["sglang"]["target_model_path"],
        "speculative_draft_model_path": cfg["sglang"]["draft_model_path"],
        "speculative_algorithm": "DFLASH",
        "speculative_num_draft_tokens": 4,
        "disable_radix_cache": True,
        "disable_overlap_schedule": True,
        "speculative_use_rejection_sampling": True,
    }


def _make_dummy_sample(sample_id: str) -> DraftFeatureSample:
    return DraftFeatureSample(
        input_ids=torch.tensor([10, 20, 30, 40], dtype=torch.long),
        loss_mask=torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32),
        hidden_states=torch.ones((4, 4), dtype=torch.bfloat16),
        algorithm="DFLASH2",
        metadata={
            "sample_id": sample_id,
            "hidden_states_layout": "dflash_aux",
            "target_layer_ids": [0, 8],
        },
    )


def _read_all_manifest_sample_ids(store_dir: Path) -> list[str]:
    """Read every sample_id physically stored across all shards in manifest.jsonl."""
    manifest = store_dir / "manifest.jsonl"
    if not manifest.exists():
        return []
    ids: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        shard_path = store_dir / json.loads(line)["path"]
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        for sample in shard["samples"]:
            ids.append(str(sample["metadata"]["sample_id"]))
    return ids


def test_sglang_multi_endpoint_concurrent_capture_resume_and_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=8)
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    calls: list[tuple[str, str]] = []
    probe_hosts: list[str] = []
    inflight = {"sgl-a": 0, "sgl-b": 0}
    peak = {"sgl-a": 0, "sgl-b": 0}
    both_busy = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        host = str(request.url.host)
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        assert request.url.path == "/generate"
        payload = json.loads(request.content)
        probe_resp = _maybe_handle_startup_probe(payload, trace_dir)
        if probe_resp is not None:
            probe_hosts.append(host)
            return probe_resp
        inflight[host] += 1
        peak[host] = max(peak[host], inflight[host])
        capture_id = _extract_capture_id(payload)
        calls.append((host, capture_id))
        if len(calls) >= 2:
            both_busy.set()
        await asyncio.wait_for(both_busy.wait(), timeout=5)
        prompt_ids = payload["input_ids"]
        base = prompt_ids[0] * 10
        output_ids = [base + 1, base + 2, base + 3, base + 4, base + 5]
        # Prefill + 2 verify blocks, with a 1-token terminal overhang clipped cleanly.
        folder = trace_dir / capture_id
        _write_trace_segment(folder, 0, "prefill", prompt_ids)
        _write_trace_segment(folder, 2, "verify", output_ids[:3])
        _write_trace_segment(folder, 5, "verify", output_ids[3:] + [9999])
        inflight[host] -= 1
        return httpx.Response(
            200,
            json={
                "output_ids": output_ids,
                "meta_info": {
                    "spec_verify_ct": 2,
                    "spec_num_correct_drafts": 3,
                    "spec_num_proposed_drafts": 6,
                },
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    # First run: write 4 samples (1 shard). Startup probe exercised both endpoints and cleaned up.
    cfg["max_samples"] = 4
    first = asyncio.run(generation.generate(cfg))
    assert first == {"written": 4, "failed": 0, "filtered": 0, "resumed": 0}
    assert set(probe_hosts) == {"sgl-a", "sgl-b"}
    assert not any(trace_dir.iterdir())

    # Second run with resume=True: write remaining 4 samples (2nd shard).
    both_busy.clear()
    second = asyncio.run(generation.generate(cfg))
    assert second == {"written": 4, "failed": 0, "filtered": 0, "resumed": 4}
    assert {host for host, _ in calls} == {"sgl-a", "sgl-b"}
    assert sum(peak.values()) > 1

    # Third run: all 8 already committed, zero new work.
    third = asyncio.run(generation.generate(cfg))
    assert third == {"written": 0, "failed": 0, "filtered": 0, "resumed": 8}

    # Verify Feature Store metadata, sample tensors, and inspect_feature_store contract.
    store = TorchShardFeatureStore(cfg["output_path"], read_only=True)
    meta = store.get_metadata()
    assert "sglang_capture_version" not in meta
    assert meta["num_samples"] == 8
    assert meta["num_shards"] == 2
    assert meta["rs_filter"] == "split_rows"
    assert meta["request_concurrency"] == 8
    assert meta["block_size"] == 4 and meta["target_hidden_size"] == 2

    seen_ids = set()
    for key in store.iter_keys():
        sample = store.read(key)
        assert sample.to_training_item()["sglang_capture_version"] == 2
        assert sample.algorithm == "DFLASH2"
        assert sample.input_ids.tolist() == sample.hidden_states[:, 0].long().tolist()
        assert sample.loss_mask.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        assert sample.hidden_states.dtype == torch.bfloat16
        assert sample.hidden_states.shape == (7, 4)
        assert sample.metadata["rs_filter"] == "split_rows"
        assert sample.metadata["block_size"] == 4
        assert sample.metadata["target_hidden_size"] == 2
        assert sample.metadata["hidden_states_layout"] == "dflash_aux"
        assert sample.metadata["hidden_dtype"] == "bfloat16"
        assert sample.metadata["target_layer_ids"] == [0, 8]
        assert sample.metadata["spec_verify_ct"] == 2
        assert sample.metadata["spec_num_proposed_drafts"] == 6
        seen_ids.add(sample.metadata["sample_id"])
    assert len(seen_ids) == 8

    # Built-in inspector reports zero issues on every stored sample.
    manifest = Path(cfg["output_path"]) / "manifest.jsonl"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        shard_path = Path(cfg["output_path"]) / json.loads(line)["path"]
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        for item in shard["samples"]:
            assert inspect_feature_store._sample_issues(item) == []


def test_sglang_preflight_and_init_failures_allow_inplace_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=1)
    cfg["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    output = Path(cfg["output_path"])
    state_path = Path(cfg["output_path"] + ".generation.json")
    errors_path = Path(cfg["output_path"] + ".errors.jsonl")

    # 1. Invalid local scalar configs must fail before touching output or state.
    invalid_cases = [
        ("capture_mode", "bogus", "capture_mode"),
        ("trace_id_delivery", "bogus", "trace_id_delivery"),
        ("min_verify_rounds", -1, "min_verify_rounds"),
        ("max_samples_per_shard", 0, "max_samples_per_shard"),
        ("concurrency", True, "concurrency"),
        ("concurrency", 1.5, "concurrency"),
        ("request_timeout", 0, "concurrency/timeout"),
        ("request_timeout", float("nan"), "request_timeout"),
        ("request_timeout", float("inf"), "request_timeout"),
        ("request_timeout", 10**400, "request_timeout"),
        ("endpoint_cooldown", float("nan"), "endpoint_cooldown"),
        ("endpoint_cooldown", float("inf"), "endpoint_cooldown"),
        ("endpoint_cooldown", 10**400, "endpoint_cooldown"),
        ("trace_ready_timeout", -0.5, "trace_ready_timeout"),
        ("trace_ready_timeout", float("nan"), "trace_ready_timeout"),
        ("trace_ready_timeout", 10**400, "trace_ready_timeout"),
        ("endpoints", "http://127.0.0.1:19811", "endpoints"),
        ("sampling", [], "sampling"),
        ("probe_capture_on_start", "false", "probe_capture_on_start"),
        ("keep_failed_traces", "false", "keep_failed_traces"),
        ("verify_server_paths", "false", "verify_server_paths"),
        ("validate_outputs", "false", "validate_outputs"),
        ("trust_remote_code", "false", "trust_remote_code"),
    ]
    for field, bad_value, pattern in invalid_cases:
        bad_cfg = json.loads(json.dumps(cfg))
        bad_cfg["sglang"][field] = bad_value
        with pytest.raises(ValueError, match=pattern):
            asyncio.run(generation.generate(bad_cfg))
        assert not state_path.exists()
        assert not output.exists()
        assert not errors_path.exists()

    for bad_sglang in ([], "bad"):
        bad_cfg = json.loads(json.dumps(cfg))
        bad_cfg["sglang"] = bad_sglang
        with pytest.raises(ValueError, match="sglang config must be a mapping"):
            asyncio.run(generation.generate(bad_cfg))
        assert not state_path.exists() and not output.exists()

    for key, value in (("temperature", 10**400), ("top_p", 10**400), ("ignore_eos", "false")):
        bad_cfg = json.loads(json.dumps(cfg))
        bad_cfg["sglang"]["sampling"][key] = value
        with pytest.raises(ValueError, match=key):
            asyncio.run(generation.generate(bad_cfg))
        assert not state_path.exists() and not output.exists()

    # Greedy sampling and invalid top_p rejected up front too.
    bad_greedy = json.loads(json.dumps(cfg))
    bad_greedy["sglang"]["sampling"]["temperature"] = 0.0
    with pytest.raises(ValueError, match="non-greedy"):
        asyncio.run(generation.generate(bad_greedy))
    assert not state_path.exists()

    bad_filter = json.loads(json.dumps(cfg))
    bad_filter["sglang"]["sampling"]["top_p"] = 1.0
    with pytest.raises(ValueError, match="top_k > 1"):
        asyncio.run(generation.generate(bad_filter))
    assert not state_path.exists()

    # 2. Incompatible /server_info leaves zero files so fixing config works in-place.
    bad_server = _server_info_payload(cfg)
    bad_server["disable_overlap_schedule"] = False

    async def bad_server_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=bad_server)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(bad_server_handler)
        ),
    )
    with pytest.raises(ValueError, match="disable_overlap_schedule"):
        asyncio.run(generation.generate(cfg))
    assert not state_path.exists()
    assert not output.exists()
    assert not errors_path.exists()

    # 3. Healthy server, but TorchShardResumeWriter.__init__ fails after creating output/metadata.
    # Because .generation.json was written atomically first, rerunning on the same path works!
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)

    async def healthy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        probe_resp = _maybe_handle_startup_probe(payload, trace_dir)
        if probe_resp is not None:
            return probe_resp
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(trace_dir / cid, 2, "verify", output_ids[:4])
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(healthy_handler)
        ),
    )
    real_writer_init = sglang_client.TorchShardResumeWriter.__init__
    writer_failed_once = {"done": False}

    def flaky_writer_init(self, path, *args, **kwargs):
        real_writer_init(self, path, *args, **kwargs)
        if not writer_failed_once["done"]:
            writer_failed_once["done"] = True
            raise OSError("simulated disk error after metadata.json write")

    monkeypatch.setattr(
        sglang_client.TorchShardResumeWriter, "__init__", flaky_writer_init
    )
    with pytest.raises(OSError, match="simulated disk error"):
        asyncio.run(generation.generate(cfg))
    assert state_path.is_file()
    assert (output / "metadata.json").is_file()

    # Rerun on the exact same output_path with no manual cleanup -> succeeds cleanly!
    monkeypatch.setattr(
        sglang_client.TorchShardResumeWriter, "__init__", real_writer_init
    )
    res = asyncio.run(generation.generate(cfg))
    assert res == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}

    # 4. Existing checkpoint survives a failed restart and resumes cleanly once fixed.
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(bad_server_handler)
        ),
    )
    with pytest.raises(ValueError, match="disable_overlap_schedule"):
        asyncio.run(generation.generate(cfg))

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(healthy_handler)
        ),
    )
    resumed = asyncio.run(generation.generate(cfg))
    assert resumed == {"written": 0, "failed": 0, "filtered": 0, "resumed": 1}


def test_sglang_startup_probe_failure_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=1)
    cfg["sglang"]["trace_ready_timeout"] = 0.05
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    state_path = Path(cfg["output_path"] + ".generation.json")
    original = httpx.AsyncClient

    # 1. /server_info explicitly sets dflash2_feature_capture=false -> fail fast, 0 /generate calls.
    gen_calls = 0

    async def cap_false_handler(request: httpx.Request) -> httpx.Response:
        nonlocal gen_calls
        if request.url.path == "/server_info":
            info = _server_info_payload(cfg)
            info["dflash2_feature_capture"] = False
            return httpx.Response(200, json=info)
        gen_calls += 1
        return httpx.Response(500)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(cap_false_handler)
        ),
    )
    with pytest.raises(ValueError, match="dflash2_feature_capture=false"):
        asyncio.run(generation.generate(cfg))
    assert gen_calls == 0
    assert not state_path.exists()

    # 2. /server_info claims true, but trace_dir mount is mismatched (no files appear).
    async def missing_mount_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            info = _server_info_payload(cfg)
            info["dflash2_feature_capture"] = True
            return httpx.Response(200, json=info)
        return httpx.Response(
            200, json={"output_ids": [10, 11, 12, 13, 14], "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(missing_mount_handler)
        ),
    )
    with pytest.raises(RuntimeError, match="Startup capture probe failed.*trace_dir="):
        asyncio.run(generation.generate(cfg))
    assert not state_path.exists()

    # 3. Server only writes prefill segment (missing verify hook) -> probe catches it!
    async def prefill_only_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=_server_info_payload(cfg))
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        _write_trace_segment(trace_dir / cid, 0, "prefill", payload["input_ids"])
        return httpx.Response(
            200, json={"output_ids": [10, 11, 12, 13, 14], "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(prefill_only_handler)
        ),
    )
    with pytest.raises(RuntimeError, match="Startup capture probe failed"):
        asyncio.run(generation.generate(cfg))
    assert not any(trace_dir.iterdir())
    assert not state_path.exists()

    # 4. Multi-endpoint: sgl-a healthy, sgl-b broken -> fail fast naming sgl-b!
    async def one_bad_endpoint_handler(request: httpx.Request) -> httpx.Response:
        host = str(request.url.host)
        if request.url.path == "/server_info":
            return httpx.Response(200, json=_server_info_payload(cfg))
        payload = json.loads(request.content)
        if host == "sgl-a":
            probe_resp = _maybe_handle_startup_probe(payload, trace_dir)
            assert probe_resp is not None
            return probe_resp
        return httpx.Response(
            200, json={"output_ids": [10, 11, 12, 13, 14], "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(one_bad_endpoint_handler)
        ),
    )
    with pytest.raises(RuntimeError, match="sgl-b:19811"):
        asyncio.run(generation.generate(cfg))
    assert not any(trace_dir.iterdir())
    assert not state_path.exists()


def test_sglang_tokenization_matches_input_reader_and_preserves_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=0)
    cfg["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg["sglang"]["probe_capture_on_start"] = False
    trace_dir = Path(cfg["sglang"]["trace_dir"])

    tools_def = [
        {
            "type": "function",
            "function": {"name": "calc", "parameters": {"type": "object"}},
        }
    ]
    input_path = Path(cfg["input_path"])
    rows = [
        {"sample_id": "str-row", "prompt": "hello world"},
        {
            "sample_id": "tool-chat-row",
            "conversations": [{"from": "human", "value": "compute 1+1"}],
            "tools": tools_def,
        },
        {
            "sample_id": "pretok-row",
            "prompt": "ignored-when-pretokenized",
            "prompt_ids": [77, 88, 99],
        },
    ]
    input_path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    class _FakeTokenizer:
        def __call__(self, text: str, *, add_special_tokens: bool = True):
            base = [ord(ch) for ch in text[:3]]
            if add_special_tokens:
                return {"input_ids": [999, *base]}
            return {"input_ids": base}

        def encode(self, text: str, *, add_special_tokens: bool = True):
            return self(text, add_special_tokens=add_special_tokens)["input_ids"]

        def apply_chat_template(
            self,
            messages,
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = True,
            tools=None,
        ):
            assert tokenize and add_generation_prompt
            ids = [500, len(messages)]
            if tools is not None:
                ids.append(600 + len(tools))
            return ids

    fake_tok = _FakeTokenizer()
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: fake_tok),
    )

    sent_inputs: dict[str, list[int]] = {}
    info = _server_info_payload(cfg)

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        rid = str(payload["rid"])
        sample_id = rid.rsplit("-", 1)[0]
        prompt_ids = list(payload["input_ids"])
        sent_inputs[sample_id] = prompt_ids
        cid = _extract_capture_id(payload)
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(trace_dir / cid, len(prompt_ids), "verify", output_ids[:4])
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    res = asyncio.run(generation.generate(cfg))
    assert res == {"written": 3, "failed": 0, "filtered": 0, "resumed": 0}
    # String prompt: NO BOS (999) added; matches input_reader.tokenize_prompt_ids.
    assert sent_inputs["str-row"] == input_reader.tokenize_prompt_ids(
        "hello world", fake_tok
    )
    assert 999 not in sent_inputs["str-row"]
    # Tool chat prompt: tools forwarded; matches input_reader.tokenize_prompt_ids.
    expected_chat = input_reader.tokenize_prompt_ids(
        ({"role": "user", "content": "compute 1+1"},), fake_tok, tools=tools_def
    )
    assert sent_inputs["tool-chat-row"] == expected_chat
    assert 601 in sent_inputs["tool-chat-row"]
    # Pre-tokenized prompt_ids: passed through verbatim.
    assert sent_inputs["pretok-row"] == [77, 88, 99]


def test_sglang_bad_tokenizer_path_leaves_no_state_and_pure_pretok_skips_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Pure pre-tokenized input with tokenizer_path=None must NOT load AutoTokenizer.
    cfg_pretok = _make_sglang_config(tmp_path / "pretok", num_rows=1)
    cfg_pretok["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_pretok["sglang"]["probe_capture_on_start"] = False
    trace_dir_pretok = Path(cfg_pretok["sglang"]["trace_dir"])
    info_pretok = _server_info_payload(cfg_pretok)

    import transformers

    tok_calls: list[str] = []

    def fail_if_loaded(cls, path, *args, **kwargs):
        tok_calls.append(str(path))
        raise OSError(f"Tokenizer not found at {path}")

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(fail_if_loaded),
    )

    async def pretok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info_pretok)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir_pretok / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(
            trace_dir_pretok / cid, len(prompt_ids), "verify", output_ids[:4]
        )
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(pretok_handler)
        ),
    )
    res_pretok = asyncio.run(generation.generate(cfg_pretok))
    assert res_pretok == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}
    assert tok_calls == []

    # 2. Bad sglang.tokenizer_path on a text prompt MUST fail BEFORE writing .generation.json,
    # so fixing tokenizer_path and rerunning on the exact same output_path succeeds.
    cfg_text = _make_sglang_config(tmp_path / "text", num_rows=0)
    cfg_text["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_text["sglang"]["probe_capture_on_start"] = True
    cfg_text["sglang"]["tokenizer_path"] = str(tmp_path / "nonexistent_tokenizer")
    Path(cfg_text["input_path"]).write_text(
        json.dumps({"sample_id": "t-0", "prompt": "hello world"}) + "\n",
        encoding="utf-8",
    )
    trace_dir_text = Path(cfg_text["sglang"]["trace_dir"])
    info_text = _server_info_payload(cfg_text)
    state_path = Path(cfg_text["output_path"] + ".generation.json")
    good_tok_dir = tmp_path / "good_tokenizer"
    good_tok_dir.mkdir()

    class _SimpleTok:
        def __call__(self, text: str, *, add_special_tokens: bool = True):
            return {"input_ids": [10, 20]}

    def load_only_good(cls, path, *args, **kwargs):
        if str(path) != str(good_tok_dir):
            raise OSError(f"Invalid tokenizer path: {path}")
        return _SimpleTok()

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(load_only_good),
    )

    async def text_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info_text)
        payload = json.loads(request.content)
        probe_resp = _maybe_handle_startup_probe(payload, trace_dir_text)
        if probe_resp is not None:
            return probe_resp
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir_text / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(
            trace_dir_text / cid, len(prompt_ids), "verify", output_ids[:4]
        )
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(text_handler)
        ),
    )

    with pytest.raises(OSError, match="Invalid tokenizer path"):
        asyncio.run(generation.generate(cfg_text))
    assert not state_path.exists()
    assert not Path(cfg_text["output_path"]).exists()

    # Fixing tokenizer_path and rerunning on the exact same output_path succeeds!
    cfg_text["sglang"]["tokenizer_path"] = str(good_tok_dir)
    res_text = asyncio.run(generation.generate(cfg_text))
    assert res_text == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}
    assert state_path.is_file()

    # 3. Mixed input (20 pre-tokenized rows followed by a late text row) with
    # tokenizer_path=None (falling back to broken target_model_path) must ALSO
    # fail BEFORE writing .generation.json, and succeed in-place once fixed.
    cfg_mixed = _make_sglang_config(tmp_path / "mixed_late_text", num_rows=0)
    cfg_mixed["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_mixed["sglang"]["probe_capture_on_start"] = False
    cfg_mixed["sglang"]["tokenizer_path"] = None
    mixed_rows = [
        {"sample_id": f"pre-{i}", "prompt": f"p-{i}", "prompt_ids": [10, 20]}
        for i in range(20)
    ] + [{"sample_id": "late-text", "prompt": "needs tokenizer"}]
    Path(cfg_mixed["input_path"]).write_text(
        "".join(json.dumps(r) + "\n" for r in mixed_rows), encoding="utf-8"
    )
    mixed_state = Path(cfg_mixed["output_path"] + ".generation.json")
    trace_dir_mixed = Path(cfg_mixed["sglang"]["trace_dir"])
    info_mixed = _server_info_payload(cfg_mixed)

    async def mixed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info_mixed)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir_mixed / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(
            trace_dir_mixed / cid, len(prompt_ids), "verify", output_ids[:4]
        )
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(mixed_handler)
        ),
    )

    with pytest.raises(OSError, match="Invalid tokenizer path"):
        asyncio.run(generation.generate(cfg_mixed))
    assert not mixed_state.exists()
    assert not Path(cfg_mixed["output_path"]).exists()

    cfg_mixed["sglang"]["tokenizer_path"] = str(good_tok_dir)
    cfg_mixed["max_samples"] = 2
    res_mixed = asyncio.run(generation.generate(cfg_mixed))
    assert res_mixed == {"written": 2, "failed": 0, "filtered": 0, "resumed": 0}
    assert mixed_state.is_file()

    # 4. Selection-aware preflight:
    # (a) Row 0 has prompt_ids, row 1 is text, max_samples=1 -> MUST NOT load tokenizer.
    cfg_slice = _make_sglang_config(tmp_path / "slice_pretok", num_rows=0)
    cfg_slice["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_slice["sglang"]["probe_capture_on_start"] = False
    cfg_slice["sglang"]["tokenizer_path"] = None
    cfg_slice["max_samples"] = 1
    Path(cfg_slice["input_path"]).write_text(
        json.dumps({"sample_id": "s-pre", "prompt": "p0", "prompt_ids": [10, 20]})
        + "\n"
        + json.dumps({"sample_id": "s-txt", "prompt": "needs tokenizer"})
        + "\n",
        encoding="utf-8",
    )
    trace_dir_slice = Path(cfg_slice["sglang"]["trace_dir"])
    info_slice = _server_info_payload(cfg_slice)

    async def slice_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info_slice)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir_slice / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(
            trace_dir_slice / cid, len(prompt_ids), "verify", output_ids[:4]
        )
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(slice_handler)
        ),
    )
    slice_tok_calls: list[str] = []

    def fail_slice_tok(cls, path, *args, **kwargs):
        slice_tok_calls.append(str(path))
        raise OSError(f"Tokenizer unavailable: {path}")

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(fail_slice_tok),
    )
    res_slice = asyncio.run(generation.generate(cfg_slice))
    assert res_slice == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}
    assert slice_tok_calls == []

    # (b) Committed row 0 is text, remaining row 1 has prompt_ids -> resume MUST NOT load tokenizer.
    cfg_resume = _make_sglang_config(tmp_path / "resume_pretok_only", num_rows=0)
    cfg_resume["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_resume["sglang"]["probe_capture_on_start"] = False
    cfg_resume["sglang"]["tokenizer_path"] = None
    Path(cfg_resume["input_path"]).write_text(
        json.dumps({"sample_id": "r-txt", "prompt": "first text"})
        + "\n"
        + json.dumps({"sample_id": "r-pre", "prompt": "p1", "prompt_ids": [10, 20]})
        + "\n",
        encoding="utf-8",
    )
    trace_dir_resume = Path(cfg_resume["sglang"]["trace_dir"])
    info_resume = _server_info_payload(cfg_resume)

    async def resume_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info_resume)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir_resume / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(
            trace_dir_resume / cid, len(prompt_ids), "verify", output_ids[:4]
        )
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(resume_handler)
        ),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, path, *a, **k: _SimpleTok()),
    )
    cfg_resume["max_samples"] = 1
    assert asyncio.run(generation.generate(cfg_resume)) == {
        "written": 1,
        "failed": 0,
        "filtered": 0,
        "resumed": 0,
    }

    # Now make tokenizer unavailable and resume remaining pre-tokenized sample -> succeeds!
    resume_tok_calls: list[str] = []

    def fail_resume_tok(cls, path, *args, **kwargs):
        resume_tok_calls.append(str(path))
        raise OSError(f"Tokenizer unavailable on resume: {path}")

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(fail_resume_tok),
    )
    cfg_resume["max_samples"] = 0
    assert asyncio.run(generation.generate(cfg_resume)) == {
        "written": 1,
        "failed": 0,
        "filtered": 0,
        "resumed": 1,
    }
    assert resume_tok_calls == []


def test_torch_shard_resume_writer_exactly_once_under_fault_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Shard save failure -> close -> reopen -> write A, B -> exactly 2 samples once each.
    dir_save_fail = tmp_path / "save_fail"
    real_atomic_save = feature_store_mod._atomic_torch_save
    save_fail_flag = {"fail": True}

    def flaky_save(payload, path):
        if save_fail_flag["fail"]:
            save_fail_flag["fail"] = False
            raise OSError("simulated shard write failure")
        return real_atomic_save(payload, path)

    monkeypatch.setattr(feature_store_mod, "_atomic_torch_save", flaky_save)
    writer = sglang_client.TorchShardResumeWriter(
        dir_save_fail, max_samples_per_shard=2
    )
    writer.commit(_make_dummy_sample("A"), "A")
    with pytest.raises(OSError, match="simulated shard write failure"):
        writer.commit(_make_dummy_sample("B"), "B")
    writer.close()
    assert _read_all_manifest_sample_ids(dir_save_fail) == []
    assert sglang_client.load_torch_shard_committed_ids(dir_save_fail) == set()

    writer2 = sglang_client.TorchShardResumeWriter(
        dir_save_fail, max_samples_per_shard=2
    )
    writer2.commit(_make_dummy_sample("A"), "A")
    writer2.commit(_make_dummy_sample("B"), "B")
    writer2.close()
    assert _read_all_manifest_sample_ids(dir_save_fail) == ["A", "B"]

    # 2. Manifest append failure after shard save -> close MUST NOT double-write [A, B, A] + [B]!
    dir_manifest_fail = tmp_path / "manifest_fail"
    real_path_open = Path.open
    manifest_fail_flag = {"fail": True}

    def flaky_open(self, mode="r", *args, **kwargs):
        if (
            self == dir_manifest_fail / "manifest.jsonl"
            and "a" in mode
            and manifest_fail_flag["fail"]
        ):
            manifest_fail_flag["fail"] = False
            raise OSError("simulated manifest append failure")
        return real_path_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)
    writer_m = sglang_client.TorchShardResumeWriter(
        dir_manifest_fail, max_samples_per_shard=2
    )
    writer_m.commit(_make_dummy_sample("A"), "A")
    with pytest.raises(OSError, match="simulated manifest append failure"):
        writer_m.commit(_make_dummy_sample("B"), "B")
    # Stack unwind close() must be a no-op because writer entered failed state.
    writer_m.close()
    monkeypatch.setattr(Path, "open", real_path_open)

    assert _read_all_manifest_sample_ids(dir_manifest_fail) == []
    assert sglang_client.load_torch_shard_committed_ids(dir_manifest_fail) == set()

    writer_m2 = sglang_client.TorchShardResumeWriter(
        dir_manifest_fail, max_samples_per_shard=2
    )
    writer_m2.commit(_make_dummy_sample("A"), "A")
    writer_m2.commit(_make_dummy_sample("B"), "B")
    writer_m2.close()
    assert _read_all_manifest_sample_ids(dir_manifest_fail) == ["A", "B"]
    sidecar_rows = [
        json.loads(line)
        for line in Path(str(dir_manifest_fail) + ".committed.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(sidecar_rows) == 1
    assert sidecar_rows[0]["sample_ids"] == ["A", "B"]

    # 3. Manifest append succeeds, sidecar append fails -> resume recovers {A, B} from shard!
    dir_sidecar_fail = tmp_path / "sidecar_fail"
    sidecar_path = Path(str(dir_sidecar_fail) + ".committed.jsonl")
    sidecar_fail_flag = {"fail": True}

    def flaky_sidecar_open(self, mode="r", *args, **kwargs):
        if self == sidecar_path and "a" in mode and sidecar_fail_flag["fail"]:
            sidecar_fail_flag["fail"] = False
            raise OSError("simulated sidecar append failure")
        return real_path_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_sidecar_open)
    writer_s = sglang_client.TorchShardResumeWriter(
        dir_sidecar_fail, max_samples_per_shard=2
    )
    writer_s.commit(_make_dummy_sample("A"), "A")
    with pytest.raises(OSError, match="simulated sidecar append failure"):
        writer_s.commit(_make_dummy_sample("B"), "B")
    writer_s.close()
    monkeypatch.setattr(Path, "open", real_path_open)

    assert _read_all_manifest_sample_ids(dir_sidecar_fail) == ["A", "B"]
    assert sglang_client.load_torch_shard_committed_ids(dir_sidecar_fail) == {"A", "B"}

    # 4. Missing sidecar fallback (loaded with weights_only=True), truncated sidecar tail,
    # truncated manifest tail repair, and missing shard detection EVEN when sidecar matches.
    sidecar_path.unlink(missing_ok=True)
    assert sglang_client.load_torch_shard_committed_ids(dir_sidecar_fail) == {"A", "B"}

    # Truncated trailing line in sidecar.
    sidecar_path.write_text(
        json.dumps({"path": "shard_000000.pt", "sample_ids": ["A", "B"]})
        + '\n{"path": "shard_000001.pt", "sample_',
        encoding="utf-8",
    )
    assert sglang_client.load_torch_shard_committed_ids(dir_sidecar_fail) == {"A", "B"}

    # Truncated trailing line in manifest.jsonl repaired before TorchShardResumeWriter loads it.
    manifest_file = dir_sidecar_fail / "manifest.jsonl"
    manifest_file.write_text(
        manifest_file.read_text(encoding="utf-8") + '{"path": "shard_000001.pt"',
        encoding="utf-8",
    )
    assert sglang_client.load_torch_shard_committed_ids(dir_sidecar_fail) == {"A", "B"}
    reopened = sglang_client.TorchShardResumeWriter(
        dir_sidecar_fail, max_samples_per_shard=2
    )
    reopened.close()

    # Sidecar hit MUST NOT mask a missing shard .pt file referenced by manifest.jsonl.
    shard_file = dir_sidecar_fail / "shard_000000.pt"
    moved_shard = tmp_path / "moved_shard_000000.pt"
    shard_file.rename(moved_shard)
    try:
        with pytest.raises(FileNotFoundError, match="missing during resume"):
            sglang_client.load_torch_shard_committed_ids(dir_sidecar_fail)
    finally:
        moved_shard.rename(shard_file)


def test_sglang_concurrent_writers_on_same_output_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_a = _make_sglang_config(tmp_path / "run_a", num_rows=1)
    cfg_b = _make_sglang_config(tmp_path / "run_b", num_rows=1)
    shared_output = str(tmp_path / "shared_store")
    cfg_a["output_path"] = shared_output
    cfg_b["output_path"] = shared_output
    cfg_a["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_b["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_a["sglang"]["probe_capture_on_start"] = False
    cfg_b["sglang"]["probe_capture_on_start"] = False
    cfg_b["sglang"]["trace_dir"] = cfg_a["sglang"]["trace_dir"]
    trace_dir = Path(cfg_a["sglang"]["trace_dir"])
    info = _server_info_payload(cfg_a)

    # Give each run a distinct sample_id so we can verify no silent overwrite occurs.
    Path(cfg_a["input_path"]).write_text(
        json.dumps({"sample_id": "A", "prompt": "pA", "prompt_ids": [10, 20]}) + "\n",
        encoding="utf-8",
    )
    Path(cfg_b["input_path"]).write_text(
        json.dumps({"sample_id": "B", "prompt": "pB", "prompt_ids": [11, 21]}) + "\n",
        encoding="utf-8",
    )

    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        first_entered.set()
        await asyncio.wait_for(release_first.wait(), timeout=5)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(trace_dir / cid, 2, "verify", output_ids[:4])
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    async def run_both():
        task_a = asyncio.create_task(generation.generate(cfg_a))
        await asyncio.wait_for(first_entered.wait(), timeout=5)
        with pytest.raises(RuntimeError, match="already active|already holds"):
            await generation.generate(cfg_b)
        release_first.set()
        return await task_a

    res_a = asyncio.run(run_both())
    assert res_a == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}
    manifest_lines = [
        line
        for line in (Path(shared_output) / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(manifest_lines) == 1
    assert _read_all_manifest_sample_ids(Path(shared_output)) == ["A"]

    # Cross-process flock contention: holding an OS flock on <output>.lock blocks generate().
    fcntl = pytest.importorskip("fcntl")

    lock_path = Path(str(Path(shared_output).resolve()) + ".lock")
    with lock_path.open("a+", encoding="utf-8") as ext_lock:
        fcntl.flock(ext_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(RuntimeError, match="already holds"):
                asyncio.run(generation.generate(cfg_a))
        finally:
            fcntl.flock(ext_lock.fileno(), fcntl.LOCK_UN)


def test_cross_task_output_lock_blocks_responses_during_sglang_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_sglang = _make_sglang_config(tmp_path / "sgl", num_rows=1)
    shared_output = str(tmp_path / "cross_task_out")
    cfg_sglang["output_path"] = shared_output
    cfg_sglang["sglang"]["endpoints"] = ["http://sgl-a:19811"]
    cfg_sglang["sglang"]["probe_capture_on_start"] = True
    trace_dir = Path(cfg_sglang["sglang"]["trace_dir"])
    info = _server_info_payload(cfg_sglang)
    Path(cfg_sglang["input_path"]).write_text(
        json.dumps({"sample_id": "A", "prompt": "pA", "prompt_ids": [10, 20]}) + "\n",
        encoding="utf-8",
    )

    cfg_responses = json.loads(json.dumps(cfg_sglang))
    cfg_responses["task"] = "responses"
    cfg_responses["vllm"]["endpoints"] = ["http://vllm-a:8000/v1"]
    cfg_responses["vllm"]["model"] = "test-model"
    cfg_responses["vllm"]["concurrency"] = 1
    cfg_responses["vllm"]["per_endpoint_concurrency"] = 1
    cfg_responses["vllm"]["max_retries"] = 0
    cfg_responses["vllm"]["endpoint_cooldown"] = 0

    probe_entered = asyncio.Event()
    release_probe = asyncio.Event()
    responses_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal responses_calls
        if request.url.path == "/v1/chat/completions":
            responses_calls += 1
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": "hi"}}
                    ]
                },
            )
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        if payload.get("input_ids") == [1]:
            probe_entered.set()
            await asyncio.wait_for(release_probe.wait(), timeout=5)
            probe_resp = _maybe_handle_startup_probe(payload, trace_dir)
            assert probe_resp is not None
            return probe_resp
        cid = _extract_capture_id(payload)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(trace_dir / cid, 2, "verify", output_ids[:4])
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    async def run_cross_task():
        sglang_task = asyncio.create_task(generation.generate(cfg_sglang))
        await asyncio.wait_for(probe_entered.wait(), timeout=5)
        with pytest.raises(RuntimeError, match="already active|already holds"):
            await generation.generate(cfg_responses)
        release_probe.set()
        return await sglang_task

    res = asyncio.run(run_cross_task())
    assert responses_calls == 0
    assert res == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}
    assert Path(shared_output).is_dir()
    assert _read_all_manifest_sample_ids(Path(shared_output)) == ["A"]


def test_read_and_validate_trace_delayed_segments_and_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    contract = sglang_client.SGLangDFlash2Contract(
        target_layer_ids=(0, 8),
        block_size=4,
        target_hidden_size=2,
        target_model_path="/target",
        draft_model_path="/draft",
    )

    def _call(
        capture_id: str,
        prompt_ids: list[int],
        output_ids: list[int],
        *,
        verify_ct: int,
        timeout: float = 1.0,
        meta_extra: dict[str, Any] | None = None,
    ):
        meta: dict[str, Any] = {"spec_verify_ct": verify_ct}
        if meta_extra:
            meta.update(meta_extra)
        resp = sglang_client.SGLangRolloutResponse(
            capture_id=capture_id,
            endpoint_url="http://sgl-a:19811",
            prompt_ids=prompt_ids,
            output_ids=output_ids,
            meta_info=meta,
            timings={},
        )
        timings: dict[str, Any] = {}
        return sglang_client.read_and_validate_trace(
            trace_dir=trace_dir,
            response=resp,
            contract=contract,
            expected_rs_filter="split_rows",
            min_supervised_tokens=1,
            validate_outputs=True,
            keep_failed_traces=False,
            sample_id="s-1",
            sequence_no=0,
            source_metadata={},
            sampling_params={"max_new_tokens": len(output_ids)},
            request_concurrency=1,
            timings=timings,
            trace_ready_timeout=timeout,
            trace_poll_interval=0.01,
        )

    # 1. Delayed middle segment (gap start > offset) -> waits and succeeds.
    cid_mid = "speco-feature-" + "a" * 32
    _write_trace_segment(trace_dir / cid_mid, 0, "prefill", [10, 20])
    _write_trace_segment(trace_dir / cid_mid, 5, "verify", [4, 5])

    loads = []
    original_load = torch.load

    def count_load(path, **kwargs):
        loads.append(path)
        return original_load(path, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(torch, "load", count_load)
        m.setattr(sglang_client, "sleep", lambda _: _write_trace_segment(
            trace_dir / cid_mid, 2, "verify", [1, 2, 3]
        ))
        sample_mid = _call(cid_mid, [10, 20], [1, 2, 3, 4, 5], verify_ct=2)
    assert len(loads) == len(set(loads)) == 3
    assert sample_mid.input_ids.tolist() == [10, 20, 1, 2, 3, 4, 5]

    # 2. Boundary late final segment: verify #1 already covers len(served) - 1 (6 rows),
    # but response reports spec_verify_ct=2 and verify #2 arrives late -> reader MUST wait!
    cid_last = "speco-feature-" + "b" * 32
    _write_trace_segment(trace_dir / cid_last, 0, "prefill", [10, 20])
    _write_trace_segment(trace_dir / cid_last, 2, "verify", [1, 2, 3, 4])

    with monkeypatch.context() as m:
        m.setattr(sglang_client, "sleep", lambda _: _write_trace_segment(
            trace_dir / cid_last, 6, "verify", [5]
        ))
        sample_last = _call(cid_last, [10, 20], [1, 2, 3, 4, 5], verify_ct=2)

    # Chunked prefill can arrive out of order, but cannot omit hidden rows.
    folder = trace_dir / "chunked"
    _write_trace_segment(folder, 1, "prefill", [20])
    _write_trace_segment(folder, 2, "verify", [1, 2])
    with pytest.raises(ValueError, match="prefix"):
        _call("chunked", [10, 20], [1, 2, 3], verify_ct=1, timeout=0)
    # Failed traces were removed, so publish the late-first-segment case afresh.
    _write_trace_segment(folder, 1, "prefill", [20])
    _write_trace_segment(folder, 2, "verify", [1, 2])
    with monkeypatch.context() as m:
        m.setattr(sglang_client, "sleep", lambda _: _write_trace_segment(folder, 0, "prefill", [10]))
        chunked = _call("chunked", [10, 20], [1, 2, 3], verify_ct=1)
    assert chunked.input_ids.tolist() == [10, 20, 1, 2]
    # Must include all 7 tokens (did not return early with 6 rows and delete folder!).
    assert sample_last.input_ids.tolist() == [10, 20, 1, 2, 3, 4, 5]

    # An explicit hook failure wins even if a valid-looking segment is visible.
    folder = trace_dir / "unsupported"
    _write_trace_segment(folder, 1, "prefill", [20])
    (folder / "capture_error.json").write_text(
        json.dumps({"code": "nonzero_first_prefix", "prefix_len": 1})
    )
    with monkeypatch.context() as m:
        m.setattr(sglang_client, "sleep", lambda _: pytest.fail("unexpected poll"))
        with pytest.raises(RuntimeError, match="prefix_len=1") as rejected:
            _call("unsupported", [10, 20], [1, 2, 3], verify_ct=1)
        assert isinstance(rejected.value, sglang_client.SGLangCaptureError)

    # 3. Timeout when late segment never arrives.
    cid_timeout = "speco-feature-" + "c" * 32
    _write_trace_segment(trace_dir / cid_timeout, 0, "prefill", [10, 20])
    with pytest.raises(ValueError, match="Incomplete DFlash2 trace"):
        _call(cid_timeout, [10, 20], [1, 2, 3, 4, 5], verify_ct=1, timeout=0.05)

    # 4. Deterministic overlap (first verify starting at len(prompt) - 1) fails immediately!
    cid_overlap = "speco-feature-" + "d" * 32
    _write_trace_segment(trace_dir / cid_overlap, 0, "prefill", [10, 20])
    _write_trace_segment(trace_dir / cid_overlap, 1, "verify", [20, 1, 2, 3])
    monkeypatch.setattr(sglang_client, "sleep", lambda _: pytest.fail("unexpected poll"))
    with pytest.raises(ValueError, match="Overlapping segment start"):
        _call(cid_overlap, [10, 20], [1, 2, 3, 4], verify_ct=1, timeout=2.0)


    # 5. Verify span boundary: block_size (4) accepted; block_size + 1 (5) rejected!
    cid_exact_b = "speco-feature-" + "e" * 32
    _write_trace_segment(trace_dir / cid_exact_b, 0, "prefill", [10, 20])
    _write_trace_segment(trace_dir / cid_exact_b, 2, "verify", [1, 2, 3, 4])
    ok_b = _call(cid_exact_b, [10, 20], [1, 2, 3, 4, 5], verify_ct=1)
    assert ok_b.input_ids.tolist() == [10, 20, 1, 2, 3, 4]

    cid_b_plus_1 = "speco-feature-" + "f" * 32
    _write_trace_segment(trace_dir / cid_b_plus_1, 0, "prefill", [10, 20])
    _write_trace_segment(trace_dir / cid_b_plus_1, 2, "verify", [1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="Invalid verify span"):
        _call(cid_b_plus_1, [10, 20], [1, 2, 3, 4, 5], verify_ct=1)

    # 6. Non-zero-padded numeric filenames (0.pt, 2.pt, 6.pt, 10.pt) sort numerically!
    cid_num = "speco-feature-" + "1" * 32
    _write_trace_segment(trace_dir / cid_num, 0, "prefill", [10, 20], filename="0.pt")
    _write_trace_segment(trace_dir / cid_num, 2, "verify", [1, 2, 3, 4], filename="2.pt")
    _write_trace_segment(trace_dir / cid_num, 6, "verify", [5, 6, 7, 8], filename="6.pt")
    _write_trace_segment(trace_dir / cid_num, 10, "verify", [9, 10], filename="10.pt")
    sample_num = _call(
        cid_num, [10, 20], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], verify_ct=3
    )
    assert sample_num.input_ids.tolist() == [10, 20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    # 7. float16 and float32 accepted; mixed bf16 + fp16 rejected.
    for idx, (dtype, expected_name) in enumerate(
        ((torch.float16, "float16"), (torch.float32, "float32")), start=2
    ):
        cid_dt = "speco-feature-" + f"{idx:032d}"
        _write_trace_segment(
            trace_dir / cid_dt, 0, "prefill", [10, 20], dtype=dtype
        )
        _write_trace_segment(
            trace_dir / cid_dt, 2, "verify", [1, 2, 3, 4], dtype=dtype
        )
        sample_dt = _call(cid_dt, [10, 20], [1, 2, 3, 4, 5], verify_ct=1)
        assert sample_dt.hidden_states.dtype == dtype
        assert sample_dt.metadata["hidden_dtype"] == expected_name

    cid_mixed = "speco-feature-" + "9" * 32
    _write_trace_segment(
        trace_dir / cid_mixed, 0, "prefill", [10, 20], dtype=torch.bfloat16
    )
    _write_trace_segment(
        trace_dir / cid_mixed, 2, "verify", [1, 2, 3, 4], dtype=torch.float16
    )
    with pytest.raises(ValueError, match="Conflicting hidden_states dtypes"):
        _call(cid_mixed, [10, 20], [1, 2, 3, 4, 5], verify_ct=1)

    # Check the last row of one scan chunk, the next chunk and its short tail.
    for index, value in [(255, float("nan")), (256, float("inf")), (258, -float("inf"))]:
        folder = trace_dir / "nonfinite"
        _write_trace_segment(folder, 0, "prefill", [10] * 257)
        _write_trace_segment(folder, 257, "verify", [1, 2])
        path = folder / ("0000000000.pt" if index < 257 else "0000000257.pt")
        part = torch.load(path, weights_only=True)
        part["hidden_states"][index - part["start"], 0] = value
        torch.save(part, path)
        with pytest.raises(ValueError, match="Non-finite"):
            _call("nonfinite", [10] * 257, [1, 2, 3], verify_ct=1)

    # 8. spec_num_proposed_drafts omitted when absent, preserved when 0.
    cid_zero = "speco-feature-" + "4" * 32
    _write_trace_segment(trace_dir / cid_zero, 0, "prefill", [10, 20])
    _write_trace_segment(trace_dir / cid_zero, 2, "verify", [1, 2, 3, 4])
    sample_zero = _call(
        cid_zero,
        [10, 20],
        [1, 2, 3, 4, 5],
        verify_ct=1,
        meta_extra={"spec_num_proposed_drafts": 0},
    )
    assert sample_zero.metadata["spec_num_proposed_drafts"] == 0

    cid_absent = "speco-feature-" + "5" * 32
    _write_trace_segment(trace_dir / cid_absent, 0, "prefill", [10, 20])
    _write_trace_segment(trace_dir / cid_absent, 2, "verify", [1, 2, 3, 4])
    sample_absent = _call(cid_absent, [10, 20], [1, 2, 3, 4, 5], verify_ct=1)
    assert "spec_num_proposed_drafts" not in sample_absent.metadata


def test_sglang_retry_failover_cleans_orphan_trace_and_short_output_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=1)
    cfg["sglang"]["probe_capture_on_start"] = False
    cfg["sglang"]["max_retries"] = 2
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    attempts: list[tuple[str, str]] = []

    async def failover_handler(request: httpx.Request) -> httpx.Response:
        host = str(request.url.host)
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        attempts.append((host, cid))
        if len(attempts) == 1:
            # First endpoint writes partial prefill trace then fails 500.
            _write_trace_segment(trace_dir / cid, 0, "prefill", payload["input_ids"])
            return httpx.Response(500, json={"error": "transient"})
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir / cid, 0, "prefill", payload["input_ids"])
        _write_trace_segment(trace_dir / cid, 2, "verify", output_ids[:4])
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(failover_handler)
        ),
    )

    res = asyncio.run(generation.generate(cfg))
    assert res == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}
    assert len(attempts) == 2
    assert attempts[0][0] != attempts[1][0]
    assert attempts[0][1] != attempts[1][1]
    # Both orphan trace from failed attempt 0 and consumed trace from attempt 1 are cleaned!
    assert not (trace_dir / attempts[0][1]).exists()
    assert not any(trace_dir.iterdir())
    assert len(_read_all_manifest_sample_ids(Path(cfg["output_path"]))) == 1

    # Short output (verify_rounds < min_verify_rounds) MUST NOT trigger HTTP retries.
    cfg_short = _make_sglang_config(tmp_path / "short", num_rows=1)
    cfg_short["on_error"] = "skip"
    cfg_short["sglang"]["probe_capture_on_start"] = False
    cfg_short["sglang"]["sampling"]["ignore_eos"] = False
    cfg_short["sglang"]["min_verify_rounds"] = 1
    cfg_short["sglang"]["max_retries"] = 3
    cfg_short["sglang"]["keep_failed_traces"] = False
    short_trace_dir = Path(cfg_short["sglang"]["trace_dir"])
    short_calls = 0

    async def short_handler(request: httpx.Request) -> httpx.Response:
        nonlocal short_calls
        if request.url.path == "/server_info":
            return httpx.Response(200, json=_server_info_payload(cfg_short))
        short_calls += 1
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        _write_trace_segment(short_trace_dir / cid, 0, "prefill", payload["input_ids"])
        return httpx.Response(
            200, json={"output_ids": [99], "meta_info": {"spec_verify_ct": 0}}
        )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(
            **kwargs, transport=httpx.MockTransport(short_handler)
        ),
    )
    short_res = asyncio.run(generation.generate(cfg_short))
    assert short_calls == 1
    assert short_res == {"written": 0, "failed": 0, "filtered": 1, "resumed": 0}
    assert not any(short_trace_dir.iterdir())


def _prefill_termination(tmp_path, monkeypatch, meta, *, rows=1, marker=None):
    cfg = _make_sglang_config(tmp_path, num_rows=rows)
    cfg["on_error"] = "skip"
    cfg["sglang"].update(probe_capture_on_start=False, max_retries=2)
    cfg["sglang"]["sampling"]["ignore_eos"] = False
    calls = []

    async def handler(request):
        if request.url.path == "/server_info":
            return httpx.Response(200, json=_server_info_payload(cfg))
        body = json.loads(request.content)
        folder = tmp_path / "traces" / _extract_capture_id(body)
        calls.append(folder)
        _write_trace_segment(folder, 0, "prefill", body["input_ids"])
        if body["input_ids"][0] == 11:
            import gzip

            _write_trace_segment(folder, 2, "verify", [1, 2, 3, 4])
            healthy = {
                "output_ids": [1, 2, 3, 4, 5],
                "meta_info": {"spec_verify_ct": 1},
            }
            return httpx.Response(
                200,
                headers={"Content-Encoding": "gzip"},
                content=gzip.compress(json.dumps(healthy).encode()),
            )
        if marker is not None:
            (folder / "capture_error.json").write_text(marker)
        output = [1, 2, 3, 4, 5] if meta.get("spec_verify_ct") == 1 else [99]
        return httpx.Response(200, json={"output_ids": output, "meta_info": meta})

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(**kw, transport=httpx.MockTransport(handler)),
    )
    return cfg, calls


@pytest.mark.parametrize("counter", [{}, {"spec_verify_ct": 0}])
def test_prefill_termination_mixed_batch(tmp_path, monkeypatch, counter):
    # SGLang omits speculative statistics when the first token ends generation.
    meta = {
        "completion_tokens": 1,
        "finish_reason": {"type": "stop", "matched": 99},
        **counter,
    }
    cfg, calls = _prefill_termination(tmp_path, monkeypatch, meta, rows=2)
    assert asyncio.run(generation.generate(cfg)) == dict(
        written=1, filtered=1, failed=0, resumed=0
    )
    assert len(calls) == 2
    assert _read_all_manifest_sample_ids(Path(cfg["output_path"])) == ["train-000001"]


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_prefill_termination_raise(tmp_path, monkeypatch, reason):
    meta = {"completion_tokens": 1, "finish_reason": {"type": reason}}
    cfg, calls = _prefill_termination(tmp_path, monkeypatch, meta)
    cfg["on_error"] = "raise"
    if reason == "length":
        cfg["sglang"]["expected_rs_filter"] = None
        cfg["sglang"]["sampling"].update(max_new_tokens=1, ignore_eos=True)
    with pytest.raises(input_reader.SampleFilteredError, match="0 verify rounds"):
        asyncio.run(generation.generate(cfg))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "override",
    [{"spec_verify_ct": value} for value in (None, False, -1, 0.0, "0")]
    + [
        {"completion_tokens": True},
        {"completion_tokens": 2},
        {"finish_reason": "stop"},
        {"finish_reason": {"type": "abort"}},
        {"finish_reason": {"type": "length"}},
    ],
)
def test_prefill_termination_invalid_metadata(tmp_path, monkeypatch, override):
    meta = {"completion_tokens": 1, "finish_reason": {"type": "stop"}, **override}
    cfg, calls = _prefill_termination(tmp_path, monkeypatch, meta)
    with pytest.raises(sglang_client.SGLangCaptureError, match="spec_verify_ct"):
        asyncio.run(generation.generate(cfg))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "counter,keep,malformed",
    [
        ({}, True, False),
        ({"spec_verify_ct": 0}, False, False),
        ({"spec_verify_ct": 1}, True, False),
        ({}, False, True),
    ],
)
def test_prefill_termination_marker_precedes_filter(
    tmp_path, monkeypatch, counter, keep, malformed
):
    meta = counter or {"completion_tokens": 1, "finish_reason": {"type": "stop"}}
    marker = json.dumps({"code": "nonzero_first_prefix", "prefix_len": 7})
    cfg, calls = _prefill_termination(
        tmp_path, monkeypatch, meta, marker="{" if malformed else marker
    )
    cfg["sglang"].update(
        keep_failed_traces=keep, min_verify_rounds=counter.get("spec_verify_ct", 0) + 1
    )
    reason = "Invalid .*capture_error.json" if malformed else "prefix_len=7"
    with pytest.raises(
        sglang_client.SGLangCaptureError,
        match=f"endpoint=.*sample_id=.*capture_id=.*{reason}",
    ):
        asyncio.run(generation.generate(cfg))
    assert len(calls) == 1
    assert (calls[0] / "capture_error.json").exists() is keep


@pytest.mark.parametrize(
    "meta",
    [
        {"spec_verify_ct": 0},
        {"completion_tokens": 1, "finish_reason": {"type": "stop"}},
    ],
)
def test_sglang_rejects_zero_supervised_response_and_preserves_failed_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, meta
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=1)
    cfg["sglang"]["sampling"]["ignore_eos"] = False
    cfg["sglang"]["min_verify_rounds"] = 0
    cfg["sglang"]["keep_failed_traces"] = True
    cfg["sglang"]["probe_capture_on_start"] = False
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    captured_ids: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload)
        captured_ids.append(cid)
        # 1-token immediate EOS: only prefill rows exist -> 0 supervised response tokens.
        _write_trace_segment(trace_dir / cid, 0, "prefill", payload["input_ids"])
        return httpx.Response(200, json={"output_ids": [99], "meta_info": meta})

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ValueError, match="supervised response tokens"):
        asyncio.run(generation.generate(cfg))
    assert captured_ids and (trace_dir / captured_ids[0]).is_dir()


def test_sglang_legacy_rid_delivery_and_transport_knobs_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=2)
    cfg["sglang"]["trace_id_delivery"] = "rid"
    cfg["sglang"]["max_samples_per_shard"] = 2
    cfg["sglang"]["verify_server_paths"] = False
    trace_dir_1 = Path(cfg["sglang"]["trace_dir"])
    trace_dir_2 = tmp_path / "traces_rotated"
    trace_dir_2.mkdir()
    info = _server_info_payload(cfg)
    # Differing server container paths must be accepted when verify_server_paths=false.
    info["model_path"] = "/container/models/target"
    info["speculative_draft_model_path"] = "/container/models/draft"
    active_trace_dir = {"path": trace_dir_1, "delivery": "rid"}
    seen_rids: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        delivery = str(active_trace_dir["delivery"])
        tdir = Path(active_trace_dir["path"])
        probe_resp = _maybe_handle_startup_probe(payload, tdir, delivery=delivery)
        if probe_resp is not None:
            return probe_resp
        cid = _extract_capture_id(payload, delivery)
        seen_rids.append(cid)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(tdir / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(tdir / cid, 2, "verify", output_ids[:4])
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )
    cfg["max_samples"] = 1
    assert asyncio.run(generation.generate(cfg))["written"] == 1
    assert all(rid.startswith("speco-feature-") for rid in seen_rids)

    # Rotating trace_dir and switching trace_id_delivery / probe / timeout keeps resume valid.
    cfg["sglang"]["concurrency"] = 4
    cfg["sglang"]["validate_outputs"] = False
    cfg["sglang"]["trace_dir"] = str(trace_dir_2)
    cfg["sglang"]["trace_id_delivery"] = "custom_params"
    cfg["sglang"]["trace_ready_timeout"] = 3.0
    cfg["sglang"]["probe_capture_on_start"] = False
    active_trace_dir["path"] = trace_dir_2
    active_trace_dir["delivery"] = "custom_params"
    cfg["max_samples"] = 1
    assert asyncio.run(generation.generate(cfg)) == {
        "written": 1,
        "failed": 0,
        "filtered": 0,
        "resumed": 1,
    }

    # Changing sampling params still invalidates resume.
    bad_resume = json.loads(json.dumps(cfg))
    bad_resume["sglang"]["sampling"]["temperature"] = 0.5
    with pytest.raises(ValueError, match="Resume input/config differs"):
        asyncio.run(generation.generate(bad_resume))


def test_shared_dflash2_contract_validation(tmp_path: Path) -> None:
    from verl_speco.integration import sglang_runtime

    # Training config overrides checkpoint block_size.
    ckpt_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "target_layer_ids": [0, 8],
            "block_size": 8,
            "conv_kernel_size": 4,
            "conv_group_size": 8,
            "selector_rank": 16,
            "selector_top_k": 4,
        },
    }
    assert dflash2_contract.resolve_dflash2_block_size({}, ckpt_cfg) == 8
    assert (
        dflash2_contract.resolve_dflash2_block_size(
            {"training": {"dflash2_block_size": 4}}, ckpt_cfg
        )
        == 4
    )

    # Top-level checkpoint fields take precedence over nested dflash_config across
    # shared contract, online SGLang and (when importable) vLLM loaders;
    # explicit training config still wins.
    top_wins_cfg = json.loads(json.dumps(ckpt_cfg))
    top_wins_cfg["block_size"] = 16
    assert dflash2_contract.resolve_dflash2_block_size({}, top_wins_cfg) == 16
    sglang_runtime._validate_sglang_dflash2_block_size({}, 16, config=top_wins_cfg)
    try:
        from verl_speco.integration import vllm_runtime
    except ModuleNotFoundError as exc:
        if exc.name != "vllm":
            raise
    else:
        assert vllm_runtime._resolve_dflash2_block_size({}, top_wins_cfg) == 16
    assert (
        dflash2_contract.resolve_dflash2_block_size(
            {"training": {"dflash2_block_size": 4}}, top_wins_cfg
        )
        == 4
    )

    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    target_dir.mkdir()
    draft_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps({"hidden_size": 2}), encoding="utf-8"
    )
    (draft_dir / "config.json").write_text(json.dumps(top_wins_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="block_size"):
        sglang_client.load_dflash2_contract(target_dir, draft_dir)
    top_wins_cfg["dflash_config"]["block_size"] = 16
    (draft_dir / "config.json").write_text(json.dumps(top_wins_cfg), encoding="utf-8")
    standalone_contract = sglang_client.load_dflash2_contract(target_dir, draft_dir)
    assert standalone_contract.block_size == 16

    # Bare string architectures must be rejected (no substring match).
    str_arch_cfg = json.loads(json.dumps(ckpt_cfg))
    str_arch_cfg["architectures"] = "DFlash2DraftModel"
    with pytest.raises(ValueError, match="DFlash2 drafter checkpoint"):
        dflash2_contract.validate_dflash2_drafter_config(
            tmp_path, config=str_arch_cfg, engine="SGLang"
        )

    # Standalone contract errors must reference sglang.draft_model_path, not online rollout config.
    bad_draft_dir = tmp_path / "bad_draft"
    bad_draft_dir.mkdir()
    (bad_draft_dir / "config.json").write_text(
        json.dumps(str_arch_cfg), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="sglang\\.draft_model_path") as exc_info:
        sglang_client.load_dflash2_contract(target_dir, bad_draft_dir)
    assert "actor_rollout_ref.rollout.drafter.model_path" not in str(exc_info.value)


def test_responses_allow_length_truncation_opt_in_and_http_body_stripping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    choice = {"finish_reason": "length", "message": {"content": "partial answer"}}
    with pytest.raises(ValueError, match="finish_reason='length'"):
        generation.normalize_response(choice)
    assert (
        generation.normalize_response(choice, allow_length_truncation=True)
        == "partial answer"
    )

    sent_payloads: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "length", "message": {"content": "truncated ok"}}
                ]
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    async def run() -> None:
        client = generation.ResponseClient(
            {
                "endpoints": ["http://vllm-a:8000/v1"],
                "model": "test-model",
                "api_key": "EMPTY",
                "per_endpoint_concurrency": 1,
                "request_timeout": 10,
                "max_retries": 0,
                "endpoint_cooldown": 0,
            }
        )
        await client.start()
        try:
            rec = input_reader.InputRecord(
                sequence_no=0,
                sample_id="r-0",
                prompt="hi",
                response=None,
                source_metadata={},
            )
            result = await client.generate(
                rec,
                {
                    "max_tokens": 16,
                    "temperature": 0.7,
                    "allow_length_truncation": True,
                },
            )
            assert result.value["conversations"][-1]["value"] == "truncated ok"
        finally:
            await client.close()

    asyncio.run(run())
    assert len(sent_payloads) == 1
    assert "allow_length_truncation" not in sent_payloads[0]
    assert sent_payloads[0]["max_tokens"] == 16


@pytest.mark.parametrize("unsupported", sorted(generation._FLOCK_UNSUPPORTED_ERRNOS))
def test_output_lock_flock_oserror_falls_back_to_in_process_guard(
    unsupported,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fcntl = pytest.importorskip("fcntl")

    def _fail_flock(_fd: int, _op: int) -> None:
        raise OSError(unsupported, "No locks available")

    monkeypatch.setattr(fcntl, "flock", _fail_flock)

    cfg = OmegaConf.to_container(
        OmegaConf.load(
            Path(__file__).parents[2]
            / "verl_speco/config/standalone_data_generation.yaml"
        )
    )["standalone_data_generation"]
    input_path = tmp_path / "prompts.jsonl"
    input_path.write_text(
        json.dumps({"prompt_id": "p-0", "prompt": "hello"}) + "\n", encoding="utf-8"
    )
    output_path = tmp_path / "responses.jsonl"
    cfg.update(
        task="responses",
        input_path=str(input_path),
        output_path=str(output_path),
        resume=True,
        on_error="raise",
        max_samples=1,
    )
    cfg["vllm"]["model"] = "test-model"
    cfg["vllm"]["endpoints"] = ["http://vllm-a:8000/v1"]

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "world"}}]
            },
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    with caplog.at_level(logging.WARNING, logger=generation.__name__):
        stats = asyncio.run(generation.generate(cfg))
    assert stats == {"written": 1, "failed": 0, "filtered": 0, "resumed": 0}
    assert any("falling back to in-process output lock" in r.message for r in caplog.records)

    # Even without flock, the in-process guard still blocks concurrent writers.
    with generation._acquire_output_lock(output_path):
        with pytest.raises(RuntimeError, match="already active"):
            with generation._acquire_output_lock(output_path):
                pass

    # Unexpected OSError (e.g. EIO) must still propagate instead of silently writing.
    def _fail_flock_eio(_fd: int, _op: int) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(fcntl, "flock", _fail_flock_eio)
    with pytest.raises(OSError) as exc_info:
        with generation._acquire_output_lock(output_path):
            pass
    assert exc_info.value.errno == errno.EIO


def test_verify_boundary_absent_and_overhang_only_segments(tmp_path: Path) -> None:
    contract = sglang_client.SGLangDFlash2Contract(
        target_layer_ids=(0, 8),
        block_size=4,
        target_hidden_size=2,
        target_model_path=str(tmp_path / "target"),
        draft_model_path=str(tmp_path / "draft"),
    )
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()

    # Case 1: max_new_tokens ends on the bonus token right at a verify boundary
    # (no second verify segment written; offset == len(served) - 1, spec_verify_ct == 1).
    cid_absent = "speco-feature-" + "a" * 32
    prompt_ids = [10, 11]
    output_ids = [20, 21, 22, 23]
    _write_trace_segment(trace_dir / cid_absent, 0, "prefill", prompt_ids)
    _write_trace_segment(trace_dir / cid_absent, 2, "verify", [20, 21, 22])
    resp_absent = sglang_client.SGLangRolloutResponse(
        capture_id=cid_absent,
        endpoint_url="http://sglang-a:19811",
        prompt_ids=prompt_ids,
        output_ids=output_ids,
        meta_info={"spec_verify_ct": 1, "spec_num_correct_drafts": 2},
        timings={},
    )
    timings_absent: dict[str, float | int] = {}
    sample_absent = sglang_client.read_and_validate_trace(
        trace_dir=trace_dir,
        response=resp_absent,
        contract=contract,
        expected_rs_filter="split_rows",
        min_supervised_tokens=1,
        validate_outputs=True,
        keep_failed_traces=False,
        sample_id="s-boundary-absent",
        sequence_no=0,
        source_metadata={},
        sampling_params={"max_new_tokens": 4},
        request_concurrency=1,
        timings=timings_absent,
        trace_ready_timeout=0.5,
    )
    assert sample_absent.input_ids.tolist() == [10, 11, 20, 21, 22]
    assert sample_absent.hidden_states.shape == (5, 4)
    assert timings_absent["trace_wait"] == 0.0

    # Case 2: trailing overhang-only verify segment starting at offset == len(served)
    # (keep == 0, spec_verify_ct == 2) clips cleanly without error or timeout.
    cid_overhang = "speco-feature-" + "b" * 32
    _write_trace_segment(trace_dir / cid_overhang, 0, "prefill", prompt_ids)
    _write_trace_segment(trace_dir / cid_overhang, 2, "verify", [20, 21, 22, 23])
    _write_trace_segment(trace_dir / cid_overhang, 6, "verify", [99, 100])
    resp_overhang = sglang_client.SGLangRolloutResponse(
        capture_id=cid_overhang,
        endpoint_url="http://sglang-a:19811",
        prompt_ids=prompt_ids,
        output_ids=output_ids,
        meta_info={"spec_verify_ct": 2, "spec_num_correct_drafts": 3},
        timings={},
    )
    timings_overhang: dict[str, float | int] = {}
    sample_overhang = sglang_client.read_and_validate_trace(
        trace_dir=trace_dir,
        response=resp_overhang,
        contract=contract,
        expected_rs_filter="split_rows",
        min_supervised_tokens=1,
        validate_outputs=True,
        keep_failed_traces=False,
        sample_id="s-boundary-overhang",
        sequence_no=1,
        source_metadata={},
        sampling_params={"max_new_tokens": 4},
        request_concurrency=1,
        timings=timings_overhang,
        trace_ready_timeout=0.5,
    )
    assert sample_overhang.input_ids.tolist() == [10, 11, 20, 21, 22, 23]
    assert sample_overhang.hidden_states.shape == (6, 4)
    assert timings_overhang["trace_wait"] == 0.0

    # Case 3: under the capture hook protocol, every verify round flushes one segment.
    # Even when served tokens are already covered, a missing second verify segment
    # (spec_verify_ct == 2 with only 1 verify file on disk) must time out as incomplete.
    cid_missing_verify = "speco-feature-" + "c" * 32
    _write_trace_segment(trace_dir / cid_missing_verify, 0, "prefill", prompt_ids)
    _write_trace_segment(
        trace_dir / cid_missing_verify, 2, "verify", [20, 21, 22, 23]
    )
    resp_missing_verify = sglang_client.SGLangRolloutResponse(
        capture_id=cid_missing_verify,
        endpoint_url="http://sglang-a:19811",
        prompt_ids=prompt_ids,
        output_ids=output_ids,
        meta_info={"spec_verify_ct": 2, "spec_num_correct_drafts": 3},
        timings={},
    )
    with pytest.raises(ValueError, match="Incomplete DFlash2 verify segments"):
        sglang_client.read_and_validate_trace(
            trace_dir=trace_dir,
            response=resp_missing_verify,
            contract=contract,
            expected_rs_filter="split_rows",
            min_supervised_tokens=1,
            validate_outputs=True,
            keep_failed_traces=False,
            sample_id="s-boundary-missing-verify",
            sequence_no=2,
            source_metadata={},
            sampling_params={"max_new_tokens": 4},
            request_concurrency=1,
            timings={},
            trace_ready_timeout=0.05,
            trace_poll_interval=0.01,
        )


def test_custom_probe_prompt_ids_and_resume_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=2)
    state_path = Path(str(cfg["output_path"]) + ".generation.json")

    # Invalid probe_prompt_ids fails preflight without leaving .generation.json.
    for bad_probe in ([], [-1], ["1"], [True]):
        bad_cfg = json.loads(json.dumps(cfg))
        bad_cfg["sglang"]["probe_prompt_ids"] = bad_probe
        with pytest.raises(ValueError, match="sglang.probe_prompt_ids"):
            asyncio.run(generation.generate(bad_cfg))
        assert not state_path.exists()

    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    seen_probe_inputs: list[list[int]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload, "custom_params")
        prompt_ids = list(payload["input_ids"])
        if payload.get("rid", "").startswith("startup-probe-"):
            seen_probe_inputs.append(prompt_ids)
        max_new = int(payload["sampling_params"]["max_new_tokens"])
        output_ids = [100 + i for i in range(max_new)]
        _write_trace_segment(trace_dir / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(
            trace_dir / cid, len(prompt_ids), "verify", output_ids[: min(4, max_new)]
        )
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    endpoint_count = len(cfg["sglang"]["endpoints"])
    assert endpoint_count == 2
    cfg["max_samples"] = 1
    cfg["sglang"]["probe_prompt_ids"] = [42, 43]
    assert asyncio.run(generation.generate(cfg))["written"] == 1
    assert seen_probe_inputs == [[42, 43]] * endpoint_count

    # Changing probe_prompt_ids on resume must not invalidate the fingerprint.
    cfg["sglang"]["probe_prompt_ids"] = [99]
    cfg["max_samples"] = 1
    assert asyncio.run(generation.generate(cfg)) == {
        "written": 1,
        "failed": 0,
        "filtered": 0,
        "resumed": 1,
    }
    assert seen_probe_inputs == (
        [[42, 43]] * endpoint_count + [[99]] * endpoint_count
    )


def _mock_resume_capture(tmp_path, monkeypatch):
    cfg = _make_sglang_config(tmp_path, num_rows=2)
    cfg["sglang"]["max_samples_per_shard"] = 1
    cfg["sglang"]["probe_capture_on_start"] = False
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    run_phase = {"output_tokens": [10, 11, 12, 13, 14]}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        cid = _extract_capture_id(payload, "custom_params")
        prompt_ids = list(payload["input_ids"])
        output_ids = list(run_phase["output_tokens"])
        _write_trace_segment(trace_dir / cid, 0, "prefill", prompt_ids)
        _write_trace_segment(
            trace_dir / cid, len(prompt_ids), "verify", output_ids[:4]
        )
        return httpx.Response(
            200, json={"output_ids": output_ids, "meta_info": {"spec_verify_ct": 1}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )

    cfg["max_samples"] = 1
    return cfg, run_phase


@pytest.mark.parametrize("stage", ["fingerprint", "recovery"])
@pytest.mark.parametrize("cancellations", [1, 2])
def test_resume_cancellation_holds_output_lock(
    tmp_path, monkeypatch, stage, cancellations
):
    import threading

    cfg, _ = _mock_resume_capture(tmp_path, monkeypatch)
    output = Path(cfg["output_path"])
    owner, name = generation, "_write_state_file_atomic"
    if stage == "recovery":
        assert asyncio.run(generation.generate(cfg))["written"] == 1
        owner, name = sglang_client, "load_torch_shard_committed_ids"
    original = getattr(owner, name)
    release = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def delayed(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, delayed)
        task = asyncio.create_task(generation.generate(cfg))
        try:
            await asyncio.wait_for(started.wait(), 5)
            for _ in range(cancellations):
                task.cancel()
                await asyncio.sleep(0)
            # Allow async client shutdown to finish if cancellation escaped early.
            done, _ = await asyncio.wait({task}, timeout=0.1)
            assert not done
            with pytest.raises(RuntimeError, match="already active"):
                with generation._acquire_output_lock(output):
                    pass
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    monkeypatch.setattr(owner, name, original)
    cfg["sglang"]["sampling"]["temperature"] = 0.6
    with pytest.raises(ValueError, match="Resume input/config"):
        asyncio.run(generation.generate(cfg))
    cfg["sglang"]["sampling"]["temperature"] = 0.8
    assert asyncio.run(generation.generate(cfg))["written"] == 1


@pytest.mark.parametrize(
    "damage", ["count", "missing", "empty", "numeric", "duplicate"]
)
def test_resume_unindexed_shard_identity(tmp_path, monkeypatch, damage):
    cfg, _ = _mock_resume_capture(tmp_path, monkeypatch)
    cfg["max_samples"] = 2
    assert asyncio.run(generation.generate(cfg))["written"] == 2
    output = Path(cfg["output_path"])
    Path(str(output) + ".committed.jsonl").unlink()
    result = asyncio.run(generation.generate(cfg))
    store = TorchShardFeatureStore(output, read_only=True)
    ids = [store.read(key).metadata["sample_id"] for key in store.iter_keys()]
    assert result["written"] == 0
    assert result["resumed"] == len(set(ids)) == len(ids) == 2

    manifest = output / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    if damage == "count":
        del rows[1]["num_samples"]
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        error = "num_samples.*manifest.jsonl:2"
    else:
        shard = output / rows[1]["path"]
        payload = torch.load(shard, map_location="cpu", weights_only=True)
        metadata = payload["samples"][0]["metadata"]
        if damage == "missing":
            del metadata["sample_id"]
        else:
            metadata["sample_id"] = {"empty": "", "numeric": 1, "duplicate": ids[0]}[
                damage
            ]
        torch.save(payload, shard)
        error = (
            "Duplicate sample ID"
            if damage == "duplicate"
            else "sample_id.*shard_000001.pt:0"
        )

    before = {p: p.read_bytes() for p in output.iterdir()}
    cfg["sglang"]["probe_capture_on_start"] = True
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: pytest.fail("unexpected network")
    )
    with pytest.raises(ValueError, match=error):
        asyncio.run(generation.generate(cfg))
    assert {p: p.read_bytes() for p in output.iterdir()} == before
    assert not Path(str(output) + ".committed.jsonl").exists()


def test_resume_aborts_when_manifest_missing_committed_sidecar_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, run_phase = _mock_resume_capture(tmp_path, monkeypatch)
    assert asyncio.run(generation.generate(cfg))["written"] == 1
    output_dir = Path(cfg["output_path"])
    shard0 = output_dir / "shard_000000.pt"
    manifest = output_dir / "manifest.jsonl"
    assert shard0.is_file()
    assert manifest.is_file()
    before_bytes = shard0.read_bytes()

    def no_network(**kwargs):
        pytest.fail("resume validation must precede client creation")

    monkeypatch.setattr(httpx, "AsyncClient", no_network)
    cfg["sglang"]["probe_capture_on_start"] = True
    old_metadata = (output_dir / "metadata.json").read_bytes()
    for name, key, value in [
        ("draft", "target_layer_ids", [8, 0]),
        ("draft", "block_size", 3),
        ("target", "hidden_size", 3),
    ]:
        path = tmp_path / name / "config.json"
        original_config = path.read_bytes()
        raw = json.loads(original_config)
        raw["text_config" if name == "target" else "dflash_config"][key] = value
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="Resume input/config"):
            asyncio.run(generation.generate(cfg))
        path.write_bytes(original_config)
        assert (output_dir / "metadata.json").read_bytes() == old_metadata
        assert shard0.read_bytes() == before_bytes
    (output_dir / "metadata.json").write_text(json.dumps({"block_size": 9}))
    with pytest.raises(ValueError, match="metadata"):
        asyncio.run(generation.generate(cfg))
    (output_dir / "metadata.json").write_bytes(old_metadata)

    # Removing manifest.jsonl while .committed.jsonl still records shard_000000.pt
    # must abort resume instead of restarting at shard 0 and overwriting shard_000000.pt.
    manifest.unlink()
    run_phase["output_tokens"] = [30, 31, 32, 33, 34]
    with pytest.raises(RuntimeError, match="missing from.*manifest\\.jsonl"):
        asyncio.run(generation.generate(cfg))
    assert shard0.read_bytes() == before_bytes

    # Partial manifest truncation (missing a later shard recorded in sidecar) must also abort.
    manifest.write_text(
        json.dumps({"path": "shard_000000.pt", "num_samples": 1}) + "\n",
        encoding="utf-8",
    )
    sidecar = Path(str(output_dir) + ".committed.jsonl")
    with sidecar.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps({"path": "shard_000001.pt", "sample_ids": ["p-1"]}) + "\n"
        )
    with pytest.raises(RuntimeError, match="shard_000001\\.pt"):
        sglang_client.load_torch_shard_committed_ids(output_dir)

    # Starting a fresh run after deleting output_dir and .generation.json while
    # leaving a stale .committed.jsonl behind must fail closed without creating state.
    import shutil

    state_path = Path(str(output_dir) + ".generation.json")
    shutil.rmtree(output_dir)
    state_path.unlink()
    assert sidecar.is_file()
    with pytest.raises(FileExistsError, match="leftover committed sidecar"):
        asyncio.run(generation.generate(cfg))
    assert not state_path.exists()
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "key,value",
    [
        ("top_p", 2.0),
        ("top_p", float("nan")),
        ("top_k", -5),
        ("top_k", "1"),
        ("top_k", 2.9),
        ("temperature", True),
        ("temperature", float("inf")),
        ("temperature", 10**400),
        ("top_p", 10**400),
        ("ignore_eos", "false"),
        ("ignore_eos", None),
        ("ignore_eos", 0),
        ("ignore_eos", 1),
    ],
)
def test_invalid_sampling_even_with_filter_off(key, value):
    with pytest.raises(ValueError, match=key):
        sglang_client.validate_sglang_sampling(
            {"temperature": 0.8, "max_new_tokens": 5, key: value},
            block_size=4,
            expected_rs_filter="off",
        )


@pytest.mark.parametrize("key", dflash2_contract.DFLASH2_RUNTIME_KEYS)
def test_runtime_key_conflicts_fail_preflight(tmp_path, key, monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: pytest.fail("unexpected HTTP"))
    cfg = _make_sglang_config(tmp_path)
    path = tmp_path / "draft/config.json"
    raw = json.loads(path.read_text())
    value = raw["dflash_config"][key]
    for conflict in (value + 1, float(value), True):
        path.write_text(json.dumps({**raw, key: conflict}))
        with pytest.raises(ValueError, match=key):
            asyncio.run(generation.generate(cfg))
        assert not Path(cfg["output_path"] + ".generation.json").exists()
    path.write_text(json.dumps({**raw, key: value}))
    generation._validate_sglang_rollout_config(cfg["sglang"])


def test_capture_schema_boundaries(tmp_path):
    cfg = _make_sglang_config(tmp_path)["sglang"]
    target = tmp_path / "target/config.json"
    draft = tmp_path / "draft/config.json"
    with pytest.raises(TypeError, match="mapping"):
        dflash2_contract.dflash2_config_value({"dflash_config": []}, "selector_rank")
    target.write_text("[]")
    with pytest.raises(ValueError, match="object"):
        generation._validate_sglang_rollout_config(cfg)
    target.write_text(json.dumps({"hidden_size": 2, "num_hidden_layers": 9}))
    raw = json.loads(draft.read_text())
    for override in (
        {"dflash_config": []},
        {"dflash_config": None},
        {"target_layer_ids": [8, 0]},
        {"block_size": 4.1},
        {"selector_top_k": 0},
        {"conv_group_size": 0},
    ):
        draft.write_text(json.dumps({**raw, **override}))
        with pytest.raises(ValueError, match=next(iter(override))):
            generation._validate_sglang_rollout_config(cfg)
    for layers in ([0, 0], [0, 9]):
        draft.write_text(
            json.dumps(
                {
                    **raw,
                    "dflash_config": {
                        **raw["dflash_config"],
                        "target_layer_ids": layers,
                    },
                }
            )
        )
        with pytest.raises(ValueError, match="target_layer_ids"):
            generation._validate_sglang_rollout_config(cfg)
    draft.write_text(json.dumps(raw))
    cfg["probe_prompt_ids"] = [1] * 28
    with pytest.raises(ValueError, match="probe_prompt_ids"):
        generation._validate_sglang_rollout_config(cfg)
    assert dflash2_contract._positive_int_or_none(float("inf")) is None
    assert dflash2_contract._positive_int_or_none(3.5) is None
    (tmp_path / "5.pt").mkdir()
    with pytest.raises(ValueError, match="5.pt"):
        sglang_client._sorted_trace_segments(tmp_path)
    (tmp_path / "out.committed.jsonl").write_text("[]\n")
    with pytest.raises(ValueError, match="committed.jsonl"):
        sglang_client.load_torch_shard_committed_ids(tmp_path / "out")


def test_probe_failure_drains_sibling_before_close(tmp_path, monkeypatch):
    cfg = _make_sglang_config(tmp_path)
    events = []
    started = asyncio.Event()

    async def get(client, path):
        if client.base_url.host == "sgl-a":
            await asyncio.wait_for(started.wait(), timeout=2)
            raise RuntimeError("server_info failed")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append("drained")

    original_close = httpx.AsyncClient.aclose

    async def close(client):
        events.append("closed")
        await original_close(client)

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(httpx.AsyncClient, "aclose", close)
    with pytest.raises(RuntimeError, match="server_info failed"):
        asyncio.run(generation.generate(cfg))
    assert events == ["drained", "closed", "closed"]


def test_output_lock_without_fcntl(tmp_path, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "fcntl", None)
    with generation._acquire_output_lock(tmp_path / "output"):
        assert "fcntl not available" in caplog.text
        with pytest.raises(RuntimeError):
            with generation._acquire_output_lock(tmp_path / "output"):
                pytest.fail("in-process lock bypassed")


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "prefill",
        "mixed",
        "token",
        "marker",
        "protocol",
        "503",
        "timeout",
        "400",
        "input",
        "307",
        "gzip",
        "json",
    ],
)
def test_capture_failure_policy(tmp_path, monkeypatch, failure):
    cfg = _make_sglang_config(tmp_path, num_rows=2 if failure == "mixed" else 1)
    cfg["sglang"].update(probe_capture_on_start=False, trace_ready_timeout=0, max_retries=1)
    cfg["on_error"] = "skip"
    attempts = []
    both_started = asyncio.Event()

    async def handler(request):
        if request.url.path == "/server_info":
            return httpx.Response(200, json=_server_info_payload(cfg))
        body = json.loads(request.content)
        attempts.append(request.url.host)
        if failure == "mixed":
            if len(attempts) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=5)
        if failure == "timeout":
            raise httpx.ReadTimeout("service timeout")
        if failure == "gzip":
            return httpx.Response(
                200, headers={"Content-Encoding": "gzip"}, content=b"broken"
            )
        if failure == "json":
            return httpx.Response(200, content=b"{")
        if failure in ("400", "503", "307"):
            return httpx.Response(int(failure))
        folder = Path(cfg["sglang"]["trace_dir"]) / _extract_capture_id(body)
        if failure == "prefill" or (failure == "mixed" and body["input_ids"][0] == 10):
            _write_trace_segment(folder, 0, "prefill", body["input_ids"])
        if failure == "token":
            _write_trace_segment(folder, 0, "prefill", [0, 0])
        if failure == "marker":
            folder.mkdir()
            (folder / "capture_error.json").write_text(
                json.dumps({"code": "nonzero_first_prefix", "prefix_len": 3})
            )
        meta = {"spec_verify_ct": 1}
        if failure == "protocol":
            # A stop claim cannot justify a missing counter for multiple tokens.
            meta = {"completion_tokens": 1, "finish_reason": {"type": "stop"}}
        return httpx.Response(200, json={"output_ids": [1, 2, 3, 4, 5], "meta_info": meta})

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **kw: original(**kw, transport=httpx.MockTransport(handler)),
    )
    if failure == "protocol":
        cfg["sglang"]["sampling"]["ignore_eos"] = False
    if failure in ("400", "input"):
        if failure == "input":
            path = Path(cfg["input_path"])
            row = json.loads(path.read_text())
            path.write_text(json.dumps({**row, "prompt_ids": [-1]}) + "\n")
        assert asyncio.run(generation.generate(cfg))["failed"] == 1
        assert len(attempts) == (1 if failure == "400" else 0)
        return
    with pytest.raises(RuntimeError, match="endpoint=.*sample_id=.*capture_id=") as caught:
        asyncio.run(generation.generate(cfg))
    assert isinstance(caught.value, sglang_client.SGLangCaptureError)
    if failure == "missing":
        assert isinstance(caught.value, sglang_client.MissingCaptureError)
    if failure == "marker":
        assert "prefix_len=3" in str(caught.value)
    if failure in ("timeout", "503"):
        assert attempts == ["sgl-a", "sgl-b"]
    else:
        assert len(attempts) == (2 if failure == "mixed" else 1)


@pytest.mark.parametrize("probe", [False, True])
def test_missing_capture_cannot_silently_skip_entire_run(tmp_path, monkeypatch, caplog, probe):
    import threading

    cfg = _make_sglang_config(tmp_path, num_rows=2)
    cfg["sglang"].update(probe_capture_on_start=probe, trace_ready_timeout=0)
    cfg["on_error"] = "skip"
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    both_started = asyncio.Event()
    buffered = threading.Event()
    commit = sglang_client.TorchShardResumeWriter.commit
    healthy = False
    hosts = set()

    def signal(writer, sample, sample_id):
        commit(writer, sample, sample_id)
        buffered.set()

    async def handler(request):
        if request.url.path == "/server_info":
            return httpx.Response(200, json=_server_info_payload(cfg))
        body = json.loads(request.content)
        probe = _maybe_handle_startup_probe(body, trace_dir)
        if probe is not None:
            return probe
        hosts.add(request.url.host)
        if len(hosts) == 2:
            both_started.set()
        if not healthy:
            await asyncio.wait_for(both_started.wait(), timeout=5)
        if healthy or body["input_ids"][0] == 10:
            folder = trace_dir / _extract_capture_id(body)
            _write_trace_segment(folder, 0, "prefill", body["input_ids"])
            _write_trace_segment(folder, 2, "verify", [1, 2, 3, 4])
        else:
            assert await asyncio.to_thread(buffered.wait, 5)
        return httpx.Response(
            200, json={"output_ids": [1, 2, 3, 4, 5], "meta_info": {"spec_verify_ct": 1}},
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(sglang_client.TorchShardResumeWriter, "commit", signal)
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **kw: original(**kw, transport=httpx.MockTransport(handler)),
    )
    with caplog.at_level(logging.INFO), pytest.raises(sglang_client.MissingCaptureError):
        asyncio.run(generation.generate(cfg))
    assert ("capability unverified" in caplog.text) == (not probe)
    assert "final committed=1 resumed=0" in caplog.text
    error = json.loads(Path(cfg["output_path"] + ".errors.jsonl").read_text())
    assert error["kind"] == "failed" and "capture_id=" in error["error"]
    assert len(hosts) == 2
    assert len(_read_all_manifest_sample_ids(Path(cfg["output_path"]))) == 1
    healthy = True
    cfg["sglang"]["probe_capture_on_start"] = True
    stats = asyncio.run(generation.generate(cfg))
    assert stats == {"written": 1, "failed": 0, "filtered": 0, "resumed": 1}


def test_recovery_never_retries_without_safe_loading(tmp_path, monkeypatch):
    (tmp_path / "manifest.jsonl").write_text('{"path":"s.pt"}\n')
    (tmp_path / "s.pt").touch()

    def unsupported(*args, **kwargs):
        assert kwargs["weights_only"] is True
        raise TypeError("unsupported keyword")

    monkeypatch.setattr(torch, "load", unsupported)
    with pytest.raises(RuntimeError, match="weights_only=True"):
        sglang_client.load_torch_shard_committed_ids(tmp_path)


def test_sglang_worker_disk_error_aborts_under_skip(tmp_path, monkeypatch):
    cfg = _make_sglang_config(tmp_path, num_rows=1)
    cfg["on_error"] = "skip"

    async def components(*args, **kwargs):
        async def process(record):
            raise OSError("disk full")

        return process, None, set()

    monkeypatch.setattr(generation, "_sglang_rollout_hidden_components", components)
    with pytest.raises(OSError, match="disk full"):
        asyncio.run(generation.generate(cfg))


def test_probe_respects_advertised_context(tmp_path, monkeypatch):
    cfg = _make_sglang_config(tmp_path)

    async def handler(request):
        assert request.url.path == "/server_info"
        return httpx.Response(
            200, json={**_server_info_payload(cfg), "context_length": 5}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ValueError, match="context_length"):
        asyncio.run(generation.generate(cfg))


@pytest.mark.parametrize(
    "key", ["block_size", "target_layer_ids", *dflash2_contract.DFLASH2_RUNTIME_KEYS]
)
@pytest.mark.parametrize("nested_null", [False, True])
def test_capture_rejects_explicit_null_with_field_path(tmp_path, key, nested_null):
    cfg = _make_sglang_config(tmp_path)["sglang"]
    path = tmp_path / "draft/config.json"
    raw = json.loads(path.read_text())
    raw[key] = raw["dflash_config"][key]
    owner = raw["dflash_config"] if nested_null else raw
    field = f"dflash_config.{key}" if nested_null else key
    owner[key] = None
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=rf"{field} is null.*{path}"):
        generation._validate_sglang_rollout_config(cfg)
    del owner[key]
    path.write_text(json.dumps(raw))
    generation._validate_sglang_rollout_config(cfg)


@pytest.mark.parametrize("ids", [["A"], ["A", "A"], ["A", "B", "C"]])
def test_resume_rejects_inconsistent_sidecar_ids(tmp_path, ids):
    store = tmp_path / "store"
    writer = sglang_client.TorchShardResumeWriter(store, max_samples_per_shard=2)
    for sample_id in ("A", "B"):
        writer.commit(_make_dummy_sample(sample_id), sample_id)
    writer.close()
    sidecar = tmp_path / "store.committed.jsonl"
    row = json.loads(sidecar.read_text())
    row["sample_ids"] = ids
    sidecar.write_text(json.dumps(row) + "\n")
    before = {p: p.read_bytes() for p in [sidecar, *store.iterdir()]}
    with pytest.raises(ValueError, match="committed IDs.*shard_000000.pt"):
        sglang_client.load_torch_shard_committed_ids(store)
    assert all(p.read_bytes() == data for p, data in before.items())
    sidecar.unlink()
    assert sglang_client.load_torch_shard_committed_ids(store) == {"A", "B"}


@pytest.mark.parametrize("case", ["path", "indexed", "mixed", "fallback"])
def test_resume_rejects_duplicate_shard_or_sample(tmp_path, case):
    store = tmp_path / "store"
    writer = sglang_client.TorchShardResumeWriter(store, max_samples_per_shard=1)
    for key in ("A", "A" if case == "fallback" else "B"):
        writer.commit(_make_dummy_sample(key), key)
    writer.close()
    sidecar = tmp_path / "store.committed.jsonl"
    first, second = map(json.loads, sidecar.read_text().splitlines())
    if case == "fallback":
        sidecar.unlink()
    else:
        rows = {
            "path": [first, second, dict(second, sample_ids=["C"])],
            "indexed": [first, dict(second, sample_ids=["A"])],
            "mixed": [dict(first, sample_ids=["B"])],
        }[case]
        sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="Duplicate.*shard_000001.pt"):
        sglang_client.load_torch_shard_committed_ids(store)
    assert all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize(
    "entry",
    [[], {}, {"path": 1}, {"path": ""}, {"num_samples": True}, {"num_samples": 1.0}],
)
def test_resume_reports_invalid_manifest_entry(tmp_path, entry):
    store = tmp_path / "store"
    writer = sglang_client.TorchShardResumeWriter(store, max_samples_per_shard=1)
    writer.commit(_make_dummy_sample("A"), "A")
    writer.close()
    manifest = store / "manifest.jsonl"
    if "num_samples" in entry:
        entry = {**json.loads(manifest.read_text()), **entry}
    manifest.write_text("\n" + json.dumps(entry) + "\n")
    with pytest.raises(ValueError, match="manifest.jsonl:2"):
        sglang_client.load_torch_shard_committed_ids(store)


@pytest.mark.parametrize("state", [[], {}, {"fingerprint": None}, {"fingerprint": ""}])
def test_resume_reports_invalid_generation_state(tmp_path, state):
    cfg = _make_sglang_config(tmp_path)
    path = Path(cfg["output_path"] + ".generation.json")
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="generation.json"):
        generation._check_resume_identity(cfg, Path(cfg["output_path"]))
    assert json.loads(path.read_text()) == state


@pytest.mark.parametrize("cancellations", [1, 2])
def test_probe_cancellation_waits_for_trace_reader(
    tmp_path, monkeypatch, cancellations
):
    import threading

    cfg = _make_sglang_config(tmp_path)
    contract = generation._validate_sglang_rollout_config(cfg["sglang"])["contract"]
    pool = sglang_client.SGLangFeatureClientPool(
        ["http://sgl-a"],
        contract=contract,
        max_inflight_requests=1,
        per_endpoint_concurrency=1,
        trace_dir=tmp_path,
    )
    release = threading.Event()
    events = []

    async def request(client, method, url, **kwargs):
        body = (
            _server_info_payload(cfg)
            if method == "GET"
            else {"output_ids": [1, 2], "meta_info": {"spec_verify_ct": 1}}
        )
        return httpx.Response(200, json=body, request=httpx.Request(method, url))

    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def read(*, folder, **kwargs):
            folder.mkdir()
            loop.call_soon_threadsafe(started.set)
            if release.wait(5) and folder.is_dir():
                events.append("read")

        cleanup = pool._cleanup_trace_folder

        def record_cleanup(capture_id):
            events.append("cleanup")
            cleanup(capture_id)

        monkeypatch.setattr(httpx.AsyncClient, "request", request)
        monkeypatch.setattr(sglang_client, "_load_segments_with_wait", read)
        monkeypatch.setattr(pool, "_cleanup_trace_folder", record_cleanup)
        task = asyncio.create_task(pool.start())
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            for _ in range(cancellations):
                task.cancel()
                # Deliver each cancellation in a separate event-loop turn.
                await asyncio.sleep(0)
            done, _ = await asyncio.wait({task}, timeout=0.1)
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3)
        assert not done
        assert events == ["read", "cleanup"]
        assert not pool.clients

    asyncio.run(run())


def test_probe_startup_cancel_during_client_close(tmp_path, monkeypatch):
    cfg = _make_sglang_config(tmp_path)
    contract = generation._validate_sglang_rollout_config(cfg["sglang"])["contract"]
    pool = sglang_client.SGLangFeatureClientPool(
        ["http://sgl-a"],
        contract=contract,
        max_inflight_requests=1,
        per_endpoint_concurrency=1,
        trace_dir=tmp_path,
    )

    async def fail(client, path):
        raise RuntimeError("server_info failed")

    async def run():
        closing, release = asyncio.Event(), asyncio.Event()
        close = httpx.AsyncClient.aclose

        async def delayed_close(client):
            closing.set()
            await release.wait()
            await close(client)

        monkeypatch.setattr(httpx.AsyncClient, "get", fail)
        monkeypatch.setattr(httpx.AsyncClient, "aclose", delayed_close)
        task = asyncio.create_task(pool.start())
        await asyncio.wait_for(closing.wait(), timeout=3)
        client = pool.clients[0]
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        assert client.is_closed and not pool.clients

    asyncio.run(run())


def test_resume_legacy_manifest_fallback_and_invalid_counts(tmp_path):
    store = tmp_path / "store"
    writer = sglang_client.TorchShardResumeWriter(store, max_samples_per_shard=1)
    writer.commit(_make_dummy_sample("A"), "A")
    writer.close()
    manifest = store / "manifest.jsonl"
    row = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Duplicate shard.*manifest.jsonl:2"):
        sglang_client.load_torch_shard_committed_ids(store)
    manifest.write_text(json.dumps({"path": row["path"]}) + "\n")
    with pytest.raises(ValueError, match="num_samples.*manifest.jsonl:1"):
        sglang_client.load_torch_shard_committed_ids(store)
    (tmp_path / "store.committed.jsonl").unlink()
    assert sglang_client.load_torch_shard_committed_ids(store) == {"A"}
    manifest.write_text(json.dumps(dict(row, num_samples=2)) + "\n")
    with pytest.raises(ValueError, match="sample count"):
        sglang_client.load_torch_shard_committed_ids(store)


@pytest.mark.parametrize(
    "meta_info",
    [None, [], {}, {"spec_verify_ct": "1"}, {"spec_verify_ct": True}, {"spec_verify_ct": 1.0}],
)
def test_probe_rejects_invalid_spec_verify_ct_before_writing_state(
    tmp_path, monkeypatch, meta_info
):
    cfg = _make_sglang_config(tmp_path, num_rows=1)
    cfg["sglang"]["probe_capture_on_start"] = True
    state_path = Path(cfg["output_path"] + ".generation.json")

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=_server_info_payload(cfg))
        return httpx.Response(
            200,
            json={"output_ids": [1, 2, 3, 4, 5], "meta_info": meta_info},
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original(**kw, transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(sglang_client.SGLangCaptureError, match="spec_verify_ct"):
        asyncio.run(generation.generate(cfg))
    assert not state_path.exists()
    assert not Path(cfg["output_path"]).exists()
