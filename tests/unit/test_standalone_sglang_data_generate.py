# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Unit tests for standalone SGLang DFlash2 rollout-and-capture generation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import torch
from omegaconf import OmegaConf

from verl_speco import inspect_feature_store
from verl_speco import standalone_data_generate as generation
from verl_speco.producer import sglang_feature_client as sglang_client
from verl_speco.trainer.feature_store import TorchShardFeatureStore


def _write_trace_segment(
    folder: Path,
    start: int,
    phase: str,
    ids: list[int],
    *,
    width: int = 4,
    rs_filter: str = "split_rows",
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "phase": phase,
            "rs_filter": rs_filter,
            "start": start,
            "token_ids": torch.tensor(ids, dtype=torch.int64),
            "hidden_states": torch.tensor(ids, dtype=torch.bfloat16)[:, None].repeat(
                1, width
            ),
        },
        folder / f"{start:010d}.pt",
    )


def _make_sglang_config(tmp_path: Path, *, num_rows: int = 8) -> dict:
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


def test_sglang_multi_endpoint_concurrent_capture_resume_and_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=8)
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    calls: list[tuple[str, str]] = []
    inflight = {"sgl-a": 0, "sgl-b": 0}
    peak = {"sgl-a": 0, "sgl-b": 0}
    both_busy = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        host = str(request.url.host)
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        assert request.url.path == "/generate"
        inflight[host] += 1
        peak[host] = max(peak[host], inflight[host])
        payload = json.loads(request.content)
        capture_id = payload["sampling_params"]["custom_params"][
            sglang_client.TRACE_ID_PARAM
        ]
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

    # First run: write 4 samples (1 shard).
    cfg["max_samples"] = 4
    first = asyncio.run(generation.generate(cfg))
    assert first == {"written": 4, "failed": 0, "resumed": 0}
    assert not any(trace_dir.iterdir())

    # Second run with resume=True: write remaining 4 samples (2nd shard).
    both_busy.clear()
    second = asyncio.run(generation.generate(cfg))
    assert second == {"written": 4, "failed": 0, "resumed": 4}
    assert {host for host, _ in calls} == {"sgl-a", "sgl-b"}
    assert sum(peak.values()) > 1

    # Third run: all 8 already committed, zero new work.
    third = asyncio.run(generation.generate(cfg))
    assert third == {"written": 0, "failed": 0, "resumed": 8}

    # Verify Feature Store metadata, sample tensors, and inspect_feature_store contract.
    store = TorchShardFeatureStore(cfg["output_path"], read_only=True)
    meta = store.get_metadata()
    assert meta["num_samples"] == 8
    assert meta["num_shards"] == 2
    assert meta["rs_filter"] == "split_rows"
    assert meta["request_concurrency"] == 8

    seen_ids = set()
    for key in store.iter_keys():
        sample = store.read(key)
        assert sample.algorithm == "DFLASH2"
        assert sample.input_ids.tolist() == sample.hidden_states[:, 0].long().tolist()
        assert sample.loss_mask.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        assert sample.hidden_states.dtype == torch.bfloat16
        assert sample.hidden_states.shape == (7, 4)
        assert sample.metadata["rs_filter"] == "split_rows"
        assert sample.metadata["hidden_states_layout"] == "dflash_aux"
        assert sample.metadata["target_layer_ids"] == [0, 8]
        assert sample.metadata["spec_verify_ct"] == 2
        seen_ids.add(sample.metadata["sample_id"])
    assert len(seen_ids) == 8

    # Built-in inspector reports zero issues on every stored sample.
    manifest = Path(cfg["output_path"]) / "manifest.jsonl"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        shard_path = Path(cfg["output_path"]) / json.loads(line)["path"]
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        for item in shard["samples"]:
            assert inspect_feature_store._sample_issues(item) == []


def test_sglang_preflight_validation_rejects_bad_sampling_and_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=1)

    # Greedy sampling rejected up front before touching output state or server.
    bad_greedy = json.loads(json.dumps(cfg))
    bad_greedy["sglang"]["sampling"]["temperature"] = 0.0
    with pytest.raises(ValueError, match="non-greedy"):
        asyncio.run(generation.generate(bad_greedy))
    assert not Path(cfg["output_path"] + ".generation.json").exists()

    # split_rows requires nontrivial top_k > 1 and 0 < top_p < 1.
    bad_filter = json.loads(json.dumps(cfg))
    bad_filter["sglang"]["sampling"]["top_p"] = 1.0
    with pytest.raises(ValueError, match="top_k > 1"):
        asyncio.run(generation.generate(bad_filter))
    assert not Path(cfg["output_path"] + ".generation.json").exists()

    # Incompatible /server_info rejected during pool.start().
    bad_server = _server_info_payload(cfg)
    bad_server["disable_overlap_schedule"] = False

    async def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=bad_server)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(bad_handler)),
    )
    with pytest.raises(ValueError, match="disable_overlap_schedule"):
        asyncio.run(generation.generate(cfg))


def test_sglang_rejects_zero_supervised_response_and_preserves_failed_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=1)
    cfg["sglang"]["sampling"]["ignore_eos"] = False
    cfg["sglang"]["min_verify_rounds"] = 0
    cfg["sglang"]["keep_failed_traces"] = True
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    captured_ids: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        cid = payload["sampling_params"]["custom_params"][sglang_client.TRACE_ID_PARAM]
        captured_ids.append(cid)
        # 1-token immediate EOS: only prefill rows exist -> 0 supervised response tokens.
        _write_trace_segment(trace_dir / cid, 0, "prefill", payload["input_ids"])
        return httpx.Response(
            200, json={"output_ids": [99], "meta_info": {"spec_verify_ct": 0}}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ValueError, match="supervised response tokens"):
        asyncio.run(generation.generate(cfg))
    assert captured_ids and (trace_dir / captured_ids[0]).is_dir()


def test_sglang_legacy_rid_delivery_and_runtime_knob_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_sglang_config(tmp_path, num_rows=2)
    cfg["sglang"]["trace_id_delivery"] = "rid"
    cfg["sglang"]["max_samples_per_shard"] = 2
    trace_dir = Path(cfg["sglang"]["trace_dir"])
    info = _server_info_payload(cfg)
    seen_rids: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            return httpx.Response(200, json=info)
        payload = json.loads(request.content)
        rid = payload["rid"]
        seen_rids.append(rid)
        prompt_ids = payload["input_ids"]
        output_ids = [1, 2, 3, 4, 5]
        _write_trace_segment(trace_dir / rid, 0, "prefill", prompt_ids)
        _write_trace_segment(trace_dir / rid, 2, "verify", output_ids[:4])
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

    # Changing runtime-only knobs (concurrency/endpoints/validate_outputs) keeps resume valid.
    cfg["sglang"]["concurrency"] = 4
    cfg["sglang"]["validate_outputs"] = False
    cfg["max_samples"] = 1
    assert asyncio.run(generation.generate(cfg)) == {
        "written": 1,
        "failed": 0,
        "resumed": 1,
    }


def test_responses_allow_length_truncation_opt_in() -> None:
    choice = {"finish_reason": "length", "message": {"content": "partial answer"}}
    with pytest.raises(ValueError, match="finish_reason='length'"):
        generation.normalize_response(choice)
    assert (
        generation.normalize_response(choice, allow_length_truncation=True)
        == "partial answer"
    )
