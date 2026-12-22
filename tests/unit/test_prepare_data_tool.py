# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Metadata indexing must not materialize or mutate hidden-state payloads."""

import json
import subprocess
import sys

import pytest

from verl_speco.data import prepare as tool

CLI = str(
    __import__("pathlib").Path(__file__).resolve().parents[2]
    / "tools"
    / "prepare_data.py"
)


@pytest.mark.parametrize("algorithm,flag,expected", [
    ("EAGLE3", [], False),
    ("EAGLE3", ["--preserve-prompt-context"], True),
    ("DSPARK", [], True),
])
def test_cli_uses_algorithm_prompt_default(monkeypatch, tmp_path, algorithm, flag, expected):
    from verl_speco.data import prepare_cli

    seen = {}
    def capture(*args, **kwargs):
        seen.update(kwargs["token_config"])
        return {"num_samples": 1, "context_tokens": 1}

    monkeypatch.setattr(prepare_cli, "prepare_data", capture)
    prepare_cli.main([str(tmp_path), "--output", str(tmp_path / "out"), "--mode",
                      "saved_hidden", "--algorithm", algorithm, *flag])
    assert seen["preserve_prompt_context"] is expected


@pytest.fixture
def dataset(tmp_path):
    marker = {"format": "standalone_raw_hidden", "schema_version": 1}
    (tmp_path / "metadata.json").write_text(json.dumps(marker))
    # Deliberately not a valid tensor file: indexing must never open its payload.
    (tmp_path / "hs_000000.safetensors").write_bytes(b"opaque hidden payload")
    row = {
        **marker,
        "sample_id": "sample-1",
        "path": "hs_000000.safetensors",
        "sequence_length": 3,
        "num_tokens": 2,
        "feature_contract": {
            "contract_type": "raw_capture",
            "target_model_revision": "abc",
        },
        "request": {
            "input_ids": [10, 11, 12, 13],
            "loss_mask": [0, 0, 1, 1],
            "feature_positions": [1, 2, 3],
            "position_ids": [0, 1, 2, 3],
        },
    }
    (tmp_path / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    return tmp_path, row


def test_lengths_reuse_does_not_depend_on_hidden_file_mtime(dataset):
    import os

    root, _ = dataset
    output = root / "prepared"
    index = tool.prepare_data(root, output)
    assert index["context_tokens"] == 3
    assert index["supervised_tokens"] == 2
    assert tool.prepare_data(root, output, check=True) == index
    hidden = root / "hs_000000.safetensors"
    stat = hidden.stat()
    os.utime(hidden, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert tool.prepare_data(root, output, check=True) == index


def test_check_legacy_prepared_data_after_mtime_change(dataset):
    import os

    root, _ = dataset
    output = root / "prepared"
    metadata = tool.prepare_data(root, output)
    sample = json.loads((output / "samples.jsonl").read_text(encoding="utf-8"))
    sample["request_sha256"] = tool._digest(sample["request"])
    hidden = root / sample["path"]
    stat = hidden.stat()
    sample.update(feature_size=stat.st_size, feature_mtime_ns=stat.st_mtime_ns)
    writer = tool._SampleWriter(output)
    writer.append(sample)
    writer.close()
    for name in ("samples.jsonl", "index.jsonl"):
        metadata["files"][name] = {"sha256": writer.hashes[name].hexdigest(), "bytes": (output / name).stat().st_size}
    metadata["source_fingerprint"] = tool._digest({
        "metadata": tool._file_digest(root / "metadata.json"),
        "manifest": tool._file_digest(root / "manifest.jsonl"),
        "files": [[sample["path"], stat.st_size, stat.st_mtime_ns]],
        "token_config": metadata["preprocessing"]["token_config"],
    })
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    os.utime(hidden, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert tool.prepare_data(root, output, check=True) == metadata


@pytest.mark.parametrize("change", ["duplicate", "positions", "path", "counts"])
def test_rejects_invalid_manifest(dataset, change):
    root, row = dataset
    if change == "positions":
        row["request"]["feature_positions"] = [1, 1, 3]
    elif change == "path":
        row["path"] = "../outside.safetensors"
    elif change == "counts":
        row["sequence_length"] = 100
    text = json.dumps(row) + "\n"
    (root / "manifest.jsonl").write_text(text * (2 if change == "duplicate" else 1))
    with pytest.raises(ValueError):
        tool.build_index(root)


def test_source_manifest_is_not_overwritten(dataset):
    root, _ = dataset
    original = (root / "metadata.json").read_bytes()
    with pytest.raises(ValueError, match="separate"):
        tool.prepare_data(root, root / "metadata.json")
    assert (root / "metadata.json").read_bytes() == original


class CharacterTokenizer:
    """Deterministic tokenizer exercising the real Producer input path."""

    chat_template = None

    def __init__(self):
        self.special_tokens_map = {}

    def get_vocab(self):
        return {"character": 1}

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) for char in text]}


def test_online_prepare_and_config_identity(tmp_path):
    source = tmp_path / "responses.jsonl"
    source.write_text(
        json.dumps({"sample_id": "a", "prompt": "abc", "response": "defgh"}) + "\n"
    )
    output = tmp_path / "prepared"
    tokenizer = CharacterTokenizer()
    index = tool.prepare_data(source, output, mode="online", tokenizer=tokenizer)
    assert index["context_tokens"] == 8
    assert index["supervised_tokens"] == 5
    sample = json.loads(
        (output / "samples.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert "request_sha256" not in sample
    assert sample["request"]["input_ids"] == list(map(ord, "abcdefgh"))
    assert (
        tool.prepare_data(
            source, output, mode="online", tokenizer=tokenizer, check=True
        )
        == index
    )
    with pytest.raises(ValueError, match="stale"):
        tool.prepare_data(
            source,
            output,
            mode="online",
            tokenizer=tokenizer,
            check=True,
            token_config={"max_feature_length": 4},
        )


def test_check_legacy_online_prepared_data_with_request_hash(tmp_path):
    source = tmp_path / "responses.jsonl"
    source.write_text(json.dumps({"sample_id": "a", "prompt": "abc", "response": "defgh"}) + "\n")
    output = tmp_path / "prepared"
    tokenizer = CharacterTokenizer()
    metadata = tool.prepare_data(source, output, mode="online", tokenizer=tokenizer)
    sample = json.loads((output / "samples.jsonl").read_text(encoding="utf-8"))
    sample["request_sha256"] = tool._digest(sample["request"])
    writer = tool._SampleWriter(output)
    writer.append(sample)
    writer.close()
    for name in ("samples.jsonl", "index.jsonl"):
        metadata["files"][name] = {"sha256": writer.hashes[name].hexdigest(), "bytes": (output / name).stat().st_size}
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert tool.prepare_data(source, output, mode="online", tokenizer=tokenizer, check=True) == metadata


def test_online_prompt_only_is_not_an_exact_length(tmp_path):
    source = tmp_path / "prompts.jsonl"
    source.write_text(json.dumps({"prompt": "abc"}) + "\n")
    with pytest.raises(ValueError, match="Generate responses first"):
        tool.prepare_data(
            source,
            tmp_path / "prepared",
            mode="online",
            tokenizer=CharacterTokenizer(),
        )
    assert not (tmp_path / "prepared").exists()


def test_parallel_cli_matches_serial_and_preserves_order(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(
        WordLevel({"[UNK]": 0, "hello": 1, "answer": 2}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer_dir = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]"
    ).save_pretrained(tokenizer_dir)
    source = tmp_path / "responses.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "sample_id": str(i),
                    "prompt": "hello ",
                    "response": "answer " * (i % 5 + 2),
                }
            )
            + "\n"
            for i in range(70)
        )
    )
    outputs = []
    for workers in (1, 2):
        output = tmp_path / f"prepared-{workers}"
        result = subprocess.run(
            [
                sys.executable,
                CLI,
                str(source),
                "--mode",
                "online",
                "--tokenizer",
                str(tokenizer_dir),
                "--num-workers",
                str(workers),
                "--output",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert "70/70" in result.stderr
        assert "100%|" in result.stderr
        assert "#" * 30 in result.stderr
        outputs.append(
            {
                name: (output / name).read_bytes()
                for name in ("metadata.json", "samples.jsonl", "index.jsonl")
            }
        )
    assert outputs[0] == outputs[1]
    assert [
        s["sequence_no"]
        for s in [json.loads(line) for line in outputs[1]["samples.jsonl"].splitlines()]
    ] == list(range(70))


@pytest.mark.parametrize("workers", [0, -1])
def test_invalid_worker_count_is_rejected(tmp_path, workers):
    with pytest.raises(ValueError, match="positive integer"):
        tool.build_online_index(
            tmp_path / "absent.jsonl",
            tokenizer=CharacterTokenizer(),
            num_workers=workers,
        )


def test_public_reader_and_planner_use_only_prepared_data(tmp_path):
    from verl_speco.data.epoch_batching import EpochBatchConfig, EpochBatchPlanner
    from verl_speco.data.prepared_dataset import PreparedDataset

    source = tmp_path / "responses.jsonl"
    source.write_text(
        "".join(
            json.dumps({"prompt": "abc", "response": "d" * i}) + "\n"
            for i in range(1, 5)
        )
    )
    output = tmp_path / "prepared"
    tool.prepare_data(source, output, mode="online", tokenizer=CharacterTokenizer())
    dataset = PreparedDataset(output, verify_payload=True)
    assert dataset.lengths == (4, 5, 6, 7)
    assert dataset[2]["request"]["input_ids"] == list(map(ord, "abcddd"))
    planner = EpochBatchPlanner(
        dataset.lengths,
        EpochBatchConfig(2, 16),
        num_replicas=2,
        dataset_fingerprint=dataset.fingerprint,
    )
    assert planner.total_optimizer_steps() > 0
    # The reader does not need the source text or tokenizer to access requests.
    source.unlink()
    assert PreparedDataset(output)[0]["context_length"] == 4
    with pytest.raises(ValueError, match="preprocessing"):
        PreparedDataset(output, expected_preprocessing={"changed": True})


def test_saved_window_uses_producer_rules_and_exact_lengths(dataset):
    from verl_speco.data.prepared_dataset import PreparedDataset

    root, _ = dataset
    output = root / "prepared-window"
    config = {"max_feature_length": 2}
    metadata = tool.prepare_data(root, output, token_config=config)
    assert metadata["context_tokens"] == 2
    assert metadata["supervised_tokens"] == 1
    request = PreparedDataset(output)[0]["request"]
    assert request["feature_positions"] == [1, 2]
    assert request["draft_position_ids"] == [2, 3]
    with pytest.raises(ValueError, match="not covered"):
        tool.prepare_data(
            root, root / "uncovered", token_config={"preserve_prompt_context": True}
        )


def test_directory_offsets_and_corruption_detection(dataset):
    root, row = dataset
    row["sample_id"] = "样本一"
    (root / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    output = root / "prepared"
    metadata = tool.prepare_data(root, output)
    assert {p.name for p in output.iterdir()} == {
        "metadata.json",
        "samples.jsonl",
        "index.jsonl",
    }
    assert metadata["schema_version"] == 2
    import hashlib
    for name in ("samples.jsonl", "index.jsonl"):
        assert metadata["files"][name]["sha256"] == hashlib.sha256((output / name).read_bytes()).hexdigest()
    assert "samples" not in metadata
    entry = json.loads((output / "index.jsonl").read_text(encoding="utf-8"))
    with (output / "samples.jsonl").open("rb") as stream:
        stream.seek(entry["offset"])
        sample = json.loads(stream.read(entry["size"]))
    assert sample["sample_id"] == "样本一"
    assert "request_sha256" not in sample
    assert entry["context_length"] == sample["context_length"]
    (output / "index.jsonl").write_text("corrupt")
    with pytest.raises(ValueError, match="stale"):
        tool.prepare_data(root, output, check=True)


def test_online_source_scan_counts_and_hashes_in_one_pass(tmp_path):
    import hashlib

    path = tmp_path / "samples.jsonl"
    payload = '{"text":"中文"}\n\n{"text":"last"}'.encode()
    path.write_bytes(payload)
    digest, count = tool._scan_online_source(path)
    assert digest == hashlib.sha256(payload).hexdigest()
    assert count == 2


def test_reader_detects_same_size_payload_change_before_decoding(dataset):
    from verl_speco.data.prepared_dataset import PreparedDataset

    root, _ = dataset
    output = root / "prepared"
    tool.prepare_data(root, output)
    reader = PreparedDataset(output)
    path = output / "samples.jsonl"
    payload = path.read_bytes()
    assert b"sample-1" in payload
    path.write_bytes(payload.replace(b"sample-1", b"sample-2"))
    with pytest.raises(ValueError, match="checksum"):
        reader[0]


def test_prepare_failure_does_not_publish_directory(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text(json.dumps({"prompt": "missing response"}) + "\n")
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="Generate responses"):
        tool.prepare_data(source, output, mode="online", tokenizer=CharacterTokenizer())
    assert not output.exists()
    assert not list(tmp_path.glob("prepared.prepare-*"))


def test_prepare_right_truncates_and_filters_supervision(tmp_path):
    source = tmp_path / "samples.jsonl"
    source.write_text(
        "\n".join(
            json.dumps({"sample_id": name, "prompt": prompt, "response": response})
            for name, prompt, response in [
                ("long-prompt", "abcdefgh", "xyz"),
                ("short-answer", "abcde", "xyz"),
                ("kept", "abc", "defghijk"),
            ]
        )
        + "\n"
    )
    index = tool.build_online_index(
        source,
        tokenizer=CharacterTokenizer(),
        token_config={"max_sequence_length": 6, "min_supervised_tokens": 2},
    )
    assert [s["sample_id"] for s in index["samples"]] == ["kept"]
    sample = index["samples"][0]
    assert len(sample["request"]["vllm_prompt_token_ids"]) == 6
    assert sample["context_length"] == 6
    assert sample["supervised_tokens"] == 3


def test_saved_prepare_right_truncates_without_changing_payload(dataset):
    root, _row = dataset
    index = tool.build_index(
        root, token_config={"max_sequence_length": 3, "preserve_prompt_context": False}
    )
    assert index["samples"][0]["request"]["feature_positions"] == [1, 2]


@pytest.mark.parametrize("limit, minimum", [(2, 1), (3, 2)])
def test_saved_prepare_filters_insufficient_prefix_supervision(dataset, limit, minimum):
    root, _row = dataset
    with pytest.raises(ValueError, match="no committed samples"):
        tool.build_index(
            root,
            token_config={
                "max_sequence_length": limit,
                "min_supervised_tokens": minimum,
                "preserve_prompt_context": False,
            },
        )


def test_cli_environment_and_flag_precedence(dataset, monkeypatch):
    from verl_speco.data import prepare_cli

    root, _row = dataset
    output = root / "env-prepared"
    monkeypatch.setenv("TRAIN_FILE", str(root))
    monkeypatch.setenv("PREPARED_OUTPUT", str(output))
    monkeypatch.setenv("DATA_SOURCE", "saved_hidden")
    monkeypatch.setenv("MODEL_PATH", "unused-offline-tokenizer")
    monkeypatch.setenv("PRODUCER_MAX_SEQUENCE_LENGTH", "3")
    monkeypatch.setenv("PRODUCER_MIN_SUPERVISED_TOKENS", "1")
    prepare_cli.main(["--max-sequence-length", "4"])
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["preprocessing"]["token_config"]["max_sequence_length"] == 4


def test_shared_prepare_filters_online_and_offline_identically(tmp_path):
    from verl_speco.data.prepare_cli import run_preparation
    from verl_speco.data.prepared_dataset import PreparedDataset

    source = tmp_path / "rows.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"sample_id": "short", "prompt": "abc", "response": "d"},
                {"sample_id": "kept", "prompt": "abc", "response": "de"},
                {"sample_id": "long-prompt", "prompt": "abcdef", "response": "ghij"},
            ]
        )
        + "\n"
    )
    raw = tool.build_online_index(source, tokenizer=CharacterTokenizer())
    saved = tmp_path / "saved"
    saved.mkdir()
    marker = {"format": "standalone_raw_hidden", "schema_version": 1}
    (saved / "metadata.json").write_text(json.dumps(marker))
    rows = []
    for index, sample in enumerate(raw["samples"]):
        name = f"hs_{index}.safetensors"
        (saved / name).write_bytes(b"opaque payload: prepare must not read this")
        rows.append(
            {
                **marker,
                "sample_id": sample["sample_id"],
                "path": name,
                "sequence_length": sample["context_length"],
                "num_tokens": sample["supervised_tokens"],
                "feature_contract": {"contract_type": "raw_capture"},
                "request": sample["request"],
            }
        )
    (saved / "manifest.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n"
    )
    results = []
    for mode, input_path in [("online", source), ("saved_hidden", saved)]:
        output = tmp_path / (mode + "_prepared")
        run_preparation(
            input_path,
            output,
            mode=mode,
            tokenizer=CharacterTokenizer() if mode == "online" else None,
            token_config={"max_sequence_length": 6, "min_supervised_tokens": 1},
        )
        dataset = PreparedDataset(output)
        results.append(
            [
                (
                    dataset[i]["sample_id"],
                    dataset[i]["context_length"],
                    dataset[i]["supervised_tokens"],
                )
                for i in range(len(dataset))
            ]
        )
    assert results == [[("kept", 5, 2)], [("kept", 5, 2)]]


def test_offline_manual_output_reused_by_auto_prepare(dataset, monkeypatch):
    from omegaconf import OmegaConf

    from verl_speco.data.prepare_cli import run_preparation
    from verl_speco.trainer.epoch_preparation import ensure_prepared

    root, _row = dataset
    output = root / "manual"
    run_preparation(
        root, output, mode="saved_hidden", token_config={"max_sequence_length": 4}
    )
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": "unused"},
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DSPARK",
                        "training": {
                            "feature_store": {"path": str(root)},
                            "prepared_cache_dir": str(output),
                            "prepare_token_config": {"max_sequence_length": 4},
                        },
                    }
                },
            }
        }
    )
    monkeypatch.setattr(
        "verl_speco.trainer.epoch_preparation.prepare_data",
        lambda *a, **kw: pytest.fail("regenerated manual offline directory"),
    )
    assert ensure_prepared(config, rank=0) == str(output)


def test_saved_filter_counts_real_discontinuous_mask(dataset):
    from verl_speco.data.prepare_cli import run_preparation

    root, row = dataset
    row["request"]["loss_mask"] = [0, 1, 0, 1]
    row["request"]["feature_positions"] = [0, 1, 2, 3]
    row["sequence_length"] = 4
    (root / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="no committed samples"):
        run_preparation(
            root,
            root / "prepared",
            mode="saved_hidden",
            token_config={"max_sequence_length": 0, "min_supervised_tokens": 3},
        )


def test_offline_cli_ignores_online_worker_environment(dataset, monkeypatch):
    from verl_speco.data.prepare_cli import main

    root, _ = dataset
    monkeypatch.setenv("PREPARE_NUM_WORKERS", "8")
    main([str(root), "--mode", "saved_hidden", "--output", str(root / "offline-cli")])
    assert (root / "offline-cli" / "metadata.json").is_file()


def test_cli_default_does_not_override_token_config(dataset, monkeypatch):
    from verl_speco.data.prepare_cli import main

    root, _ = dataset
    monkeypatch.delenv("PRODUCER_MAX_SEQUENCE_LENGTH", raising=False)
    config = root / "options.json"
    config.write_text(json.dumps({"max_sequence_length": 4}))
    output = root / "configured-cli"
    main([str(root), "--mode", "saved_hidden", "--token-config", str(config),
          "--output", str(output), "--num-workers", "1"])
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["preprocessing"]["token_config"]["max_sequence_length"] == 4
