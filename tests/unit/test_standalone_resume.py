# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
import json

from standalone_test_utils import collect_gloo_workers, gloo_process_group

import pytest

torch = pytest.importorskip("torch")

from verl_speco.trainer.standalone_resume import (
    build_input_fingerprint,
    input_content_identity,
    load_standalone_resume,
    save_standalone_resume,
)


def test_resume_binds_persistent_lease_snapshot_without_granting_training_credit(tmp_path, monkeypatch):
    import hashlib
    from verl_speco.standalone_ray_runtime import _ReferenceLeaseJournal
    from verl_speco.trainer.standalone_resume import validate_reference_lease_snapshot

    source = tmp_path / "train.jsonl"
    source.write_text('{"prompt":"q","response":"a"}\n', encoding="utf-8")
    journal = _ReferenceLeaseJournal(tmp_path / "leases.sqlite", "run", "incarnation")
    journal.admit([{"key": "future-sample", "tag": {"sequence_no": 1}}])
    identity = {"receipt": "receipt", "keys": ["future-sample"], "owner_count": 2, "native_sources": {}}
    journal.transition(0, "DISPATCH_INTENT", identity)
    journal.transition(0, "LEASED", identity)
    journal.acknowledge(0, 0)
    snapshot = validate_reference_lease_snapshot(journal.snapshot())
    journal.close()
    checkpoint = tmp_path / "draft_step_1"
    checkpoint.mkdir()
    snapshot_file = checkpoint / "reference_leases.json"
    snapshot_file.write_text(json.dumps(snapshot), encoding="utf-8")
    save_standalone_resume(checkpoint, [0], optimizer_step=1, input_path=source,
                           lease_snapshot_sha256=snapshot["sha256"])
    consumed, metadata = load_standalone_resume(checkpoint, input_path=source)
    assert consumed == {0} and metadata["reference_lease_snapshot_sha256"] == snapshot["sha256"]
    # A file growing after stat must still be read with a hard allocation bound.
    from io import BytesIO
    from verl_speco.trainer.standalone_resume import _load_reference_lease_snapshot

    class GrowingSnapshot(BytesIO):
        def read(self, size=-1):
            assert size == 64 * 1024**2 + 1
            return super().read(size)

    original_open = Path.open
    def bounded_open(path, *args, **kwargs):
        if path == snapshot_file and args == ("rb",):
            return GrowingSnapshot(json.dumps(snapshot).encode())
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", bounded_open)
        assert _load_reference_lease_snapshot(checkpoint, snapshot["sha256"]) == snapshot
    snapshot_file.unlink()
    with pytest.raises(ValueError, match="snapshot is missing"):
        load_standalone_resume(checkpoint)
    malformed = dict(snapshot, leases=[[0, "MATERIALIZED", snapshot["leases"][0][2]]])
    malformed.pop("sha256")
    malformed["sha256"] = hashlib.sha256(json.dumps(malformed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError, match="missing owner acknowledgements"):
        validate_reference_lease_snapshot(malformed)
    missing_payload = dict(snapshot, payloads=[])
    missing_payload.pop("sha256")
    missing_payload["sha256"] = hashlib.sha256(json.dumps(missing_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError, match="payload dependencies"):
        validate_reference_lease_snapshot(missing_payload)
    snapshot_file.write_text(json.dumps(dict(snapshot, incarnation="changed")), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_standalone_resume(checkpoint)


@pytest.mark.parametrize("producer_only", [False, True])
def test_standalone_resume_round_trip_and_input_validation(tmp_path: Path, producer_only: bool) -> None:
    input_path = tmp_path / "train.jsonl"
    input_path.write_text('{"prompt":"q","response":"a"}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_7"

    def fingerprint():
        return build_input_fingerprint(input_path, include_content_hash=True)

    def resume():
        if producer_only:
            return load_standalone_resume(checkpoint_path, input_fingerprint=fingerprint())
        return load_standalone_resume(checkpoint_path, input_path=input_path)

    save_standalone_resume(
        checkpoint_path,
        [5, 1, 5, 3],
        optimizer_step=7,
        input_path=tmp_path / "unmounted.jsonl" if producer_only else input_path,
        input_fingerprint_provider=fingerprint if producer_only else None,
        expected_input_identity=input_content_identity(fingerprint()) if producer_only else None,
    )

    consumed, metadata = resume()
    assert consumed == {1, 3, 5}
    assert metadata is not None
    assert metadata["optimizer_step"] == 7
    assert metadata["consumed_count"] == 3

    input_path.write_text('{"prompt":"changed","response":"a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="input file changed"):
        resume()


def test_missing_standalone_resume_is_not_a_resume_checkpoint(
    tmp_path: Path,
) -> None:
    consumed, metadata = load_standalone_resume(tmp_path / "pretrained")
    assert consumed == set()
    assert metadata is None


def test_resume_rejects_replaced_tensor_even_when_count_matches(tmp_path):
    import torch

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1, 2], optimizer_step=1, input_path=source)
    metadata_path = checkpoint / "standalone_resume.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    progress = checkpoint / metadata["consumed_sequence_file"]
    torch.save(torch.tensor([3, 4], dtype=torch.int64), progress)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_standalone_resume(checkpoint)
    # Existing schema-v1 checkpoints without a checksum remain readable.
    progress.replace(checkpoint / "consumed_sequence_nos.pt")
    metadata["schema_version"] = 1
    metadata["consumed_sequence_file"] = "consumed_sequence_nos.pt"
    metadata.pop("storage_format")
    del metadata["consumed_sequence_sha256"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_standalone_resume(checkpoint)[0] == {3, 4}


def test_resume_detects_same_size_input_replacement_with_restored_mtime(tmp_path):
    import os

    source = tmp_path / "input.jsonl"
    source.write_bytes(b'{"prompt":"old"}\n')
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source)
    original = source.stat()
    source.write_bytes(b'{"prompt":"new"}\n')
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
    with pytest.raises(ValueError, match="input file changed"):
        load_standalone_resume(checkpoint, input_path=source)


def test_checkpoint_rejects_input_changed_after_training_started(tmp_path):
    from verl_speco.trainer.standalone_resume import build_input_fingerprint, input_content_identity
    source = tmp_path / "input.jsonl"
    source.write_bytes(b"original\n")
    original_stat = source.stat()
    baseline = input_content_identity(build_input_fingerprint(source, include_content_hash=True))
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [0], optimizer_step=1, input_path=source,
                           expected_input_identity=baseline)
    metadata = (checkpoint / "standalone_resume.json").read_bytes()
    progress_path = checkpoint / json.loads(metadata)["consumed_sequence_file"]
    progress = progress_path.read_bytes()
    source.write_bytes(b"modified\n")  # Same size and restored mtime must still be detected.
    import os
    os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    with pytest.raises(ValueError, match="changed since training began"):
        save_standalone_resume(checkpoint, [0, 1], optimizer_step=2, input_path=source,
                               expected_input_identity=baseline)
    assert (checkpoint / "standalone_resume.json").read_bytes() == metadata
    assert progress_path.read_bytes() == progress


@pytest.mark.parametrize("storage_format", ["tensor", "gzip"])
def test_interrupted_resume_publish_preserves_old_checkpoint(tmp_path, monkeypatch, storage_format):
    import os

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source,
                           storage_format=storage_format)
    metadata_path = checkpoint / "standalone_resume.json"
    old_metadata = metadata_path.read_bytes()
    old_progress = checkpoint / json.loads(old_metadata)["consumed_sequence_file"]
    original_replace = os.replace

    def fail_metadata_replace(src, dst):
        if Path(dst) == metadata_path:
            raise OSError("injected metadata publish failure")
        return original_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_metadata_replace)
    with pytest.raises(OSError, match="injected metadata"):
        save_standalone_resume(checkpoint, [1, 2], optimizer_step=2, input_path=source,
                               storage_format=storage_format)
    assert metadata_path.read_bytes() == old_metadata
    assert old_progress.exists()
    assert load_standalone_resume(checkpoint, input_path=source)[0] == {1}
    assert not list(checkpoint.glob("*.incomplete"))


@pytest.mark.parametrize("storage_format", ["tensor", "gzip"])
def test_resume_input_check_failure_preserves_previous_progress(tmp_path, monkeypatch, storage_format):
    import verl_speco.trainer.standalone_resume as resume

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source,
                           storage_format=storage_format)
    def fail_fingerprint(*args, **kwargs):
        raise OSError("injected fingerprint failure")
    monkeypatch.setattr(resume, "build_input_fingerprint", fail_fingerprint)
    with pytest.raises(OSError, match="injected fingerprint"):
        save_standalone_resume(checkpoint, [1, 2], optimizer_step=2, input_path=source,
                               storage_format=storage_format)
    assert load_standalone_resume(checkpoint)[0] == {1}


def test_legacy_gzip_resume_remains_readable(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1, 4], optimizer_step=1, input_path=source,
                           storage_format="gzip")
    metadata_path = checkpoint / "standalone_resume.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    (checkpoint / metadata["consumed_sequence_file"]).replace(checkpoint / "consumed_sequence_nos.i64.gz")
    metadata.update(schema_version=2, consumed_sequence_file="consumed_sequence_nos.i64.gz")
    metadata.pop("storage_format")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_standalone_resume(checkpoint, input_path=source)[0] == {1, 4}


@pytest.mark.parametrize("storage_format", ["tensor", "gzip"])
def test_resume_reader_sees_old_or_new_progress_during_publish(tmp_path, monkeypatch, storage_format):
    import os

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source,
                           storage_format=storage_format)
    old_metadata = json.loads((checkpoint / "standalone_resume.json").read_text(encoding="utf-8"))
    original_replace = os.replace

    def observe_replace(src, dst):
        if Path(dst).name == "standalone_resume.json":
            assert load_standalone_resume(checkpoint)[0] == {1}
            original_replace(src, dst)
            assert load_standalone_resume(checkpoint)[0] == {1, 2}
        else:
            original_replace(src, dst)

    monkeypatch.setattr(os, "replace", observe_replace)
    save_standalone_resume(checkpoint, [1, 2], optimizer_step=2, input_path=source,
                           storage_format=storage_format)
    assert (checkpoint / old_metadata["consumed_sequence_file"]).exists()


def test_content_identity_allows_different_paths_with_identical_bytes(tmp_path):
    from verl_speco.trainer.standalone_resume import build_input_fingerprint, input_content_identity
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"same content")
    second.write_bytes(b"same content")
    identity = input_content_identity(build_input_fingerprint(first, include_content_hash=True))
    assert identity == input_content_identity(build_input_fingerprint(second, include_content_hash=True))
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [0], optimizer_step=1, input_path=first, expected_input_identity=identity)
    assert load_standalone_resume(checkpoint, input_path=second)[0] == {0}
    metadata_path = checkpoint / "standalone_resume.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["input_content_identity"]["sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicts with its fingerprint"):
        load_standalone_resume(checkpoint, input_path=second)
    with pytest.raises(ValueError, match="conflicts with its fingerprint"):
        load_standalone_resume(checkpoint)


@pytest.mark.parametrize("schema", [1, 2, 3])
def test_legacy_resume_fingerprint_without_content_hash_still_loads(tmp_path, schema):
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source, storage_format="gzip" if schema == 2 else "tensor")
    path = checkpoint / "standalone_resume.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if schema < 3:
        name = "consumed_sequence_nos.i64.gz" if schema == 2 else "consumed_sequence_nos.pt"
        (checkpoint / metadata["consumed_sequence_file"]).rename(checkpoint / name)
        metadata["consumed_sequence_file"] = name
        metadata["schema_version"] = schema
    del metadata["input_fingerprint"]["sha256"]
    path.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_standalone_resume(checkpoint, input_path=source)[0] == {1}
    from verl_speco.trainer.standalone_resume import build_input_fingerprint, validate_resume_input_fingerprint
    changed_path = build_input_fingerprint(source, include_content_hash=True)
    changed_path["path"] = str(tmp_path / "producer" / "input.jsonl")
    with pytest.raises(ValueError, match="Legacy checkpoint.*Consumer-local"):
        validate_resume_input_fingerprint(metadata, changed_path)


def _sealed_checkpoint(
    root,
    step,
    run_id,
    *,
    input_path=None,
    input_identity=None,
    epoch=None,
    feature_store_type=None,
):
    import torch.distributed.checkpoint as dcp
    from verl_speco.trainer.checkpoint import standalone_optimizer_storage_writer, write_standalone_integrity_manifest

    checkpoint = root / (f"epoch{epoch}" if epoch is not None else f"draft_step_{step}")
    optimizer = checkpoint / "optimizer"
    optimizer.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "pytorch_model.bin").write_bytes(f"weights-{step}".encode())
    dcp.save({"state": torch.tensor([step])}, storage_writer=standalone_optimizer_storage_writer(optimizer))
    (optimizer / "trainer_state.pt").write_bytes(b"state")
    metadata = {"step": step, "complete": False, "optimizer": {
        "format": "torch_distributed_checkpoint", "path": "optimizer",
        "trainer_state_file": "trainer_state.pt",
    }}
    if epoch is not None:
        metadata["epoch"] = epoch
    path = checkpoint / "metadata.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    if input_path is not None:
        fingerprint = (
            build_input_fingerprint(
                input_path, feature_store_type=feature_store_type
            )
            if feature_store_type is not None
            else None
        )
        save_standalone_resume(checkpoint, list(range(step)), optimizer_step=step, input_path=input_path,
                               expected_input_identity=input_identity,
                               input_fingerprint=fingerprint)
    write_standalone_integrity_manifest(checkpoint, run_id=run_id, require_resume=input_path is not None)
    metadata["complete"] = True
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return checkpoint


def test_optimizer_save_records_layout_for_retention(tmp_path):
    from types import SimpleNamespace
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer
    from verl_speco.trainer.checkpoint import write_standalone_integrity_manifest, verify_standalone_checkpoint_integrity

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    def sync(error, _phase):
        if error is not None:
            raise error
    trainer = SimpleNamespace(optimizer=optimizer, model=model, optimizer_steps_total=1, training_steps=1,
                              lr_scheduler=None, fsdp_device_mesh=None, _standalone_retention_keep_last=2,
                              _is_checkpoint_leader=lambda: True, _sync_checkpoint_phase_error=sync,
                              _use_replica_local_bubble_group=lambda: False, _checkpoint_process_group=lambda: None,
                              _atomic_torch_save=lambda data, path: torch.save(data, path),
                              _get_sp_world_size=lambda: 1, _get_dp_world_size=lambda: 1)
    checkpoint = tmp_path / "draft_step_1"
    optimizer_manifest = DrafterBaseTrainer._save_optimizer_checkpoint(trainer, str(checkpoint))
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "pytorch_model.bin").write_bytes(b"weights")
    metadata = {"step": 1, "complete": False, "optimizer": optimizer_manifest}
    (checkpoint / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    write_standalone_integrity_manifest(checkpoint, run_id="a" * 32)
    metadata["complete"] = True
    (checkpoint / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert verify_standalone_checkpoint_integrity(checkpoint, require_optimizer_layout=True)


def test_ddp_fresh_optimizer_restores_lazy_adamw_state(tmp_path, monkeypatch):
    from verl_speco.trainer import base_trainer

    # Exercise the plain DDP checkpoint path without starting a process group.
    monkeypatch.setattr(base_trainer, "is_ddp_wrapped", lambda model: True)

    def make_trainer():
        trainer = object.__new__(base_trainer.DrafterBaseTrainer)
        trainer.model = torch.nn.Linear(2, 2)
        trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=0.01)
        trainer.lr_scheduler = trainer.fsdp_device_mesh = None
        trainer._is_checkpoint_leader = lambda: True
        trainer._get_sp_world_size = trainer._get_dp_world_size = lambda: 1
        return trainer

    # Only parameter ID 1 has gradients at the checkpoint.
    source = make_trainer()
    source.model.bias.sum().backward()
    source.optimizer.step()
    source.optimizer_steps_total = source.training_steps = 1
    metadata = {"optimizer": source._save_optimizer_checkpoint(str(tmp_path))}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    resumed = make_trainer()
    resumed.model.load_state_dict(source.model.state_dict())
    assert not resumed.optimizer.state
    resumed._load_optimizer_checkpoint(str(tmp_path), metadata)
    assert set(resumed.optimizer.state) == {resumed.model.bias}
    for name in ("step", "exp_avg", "exp_avg_sq"):
        assert torch.equal(
            source.optimizer.state[source.model.bias][name],
            resumed.optimizer.state[resumed.model.bias][name],
        )

    for trainer in (source, resumed):
        trainer.optimizer.zero_grad(set_to_none=True)
        (-trainer.model(torch.ones(1, 2)).sum()).backward()
        trainer.optimizer.step()
    assert resumed.optimizer.state[resumed.model.bias]["step"].item() == 2
    assert resumed.optimizer.state[resumed.model.weight]["step"].item() == 1
    torch.testing.assert_close(source.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("damage", ["missing", "truncated", "metadata"])
def test_optimizer_dependencies_are_required_for_new_integrity_seals(tmp_path, damage):
    from verl_speco.trainer.checkpoint import (retire_standalone_checkpoints,
        verify_standalone_checkpoint_integrity, write_standalone_integrity_manifest)

    checkpoint = _sealed_checkpoint(tmp_path, 1, "a" * 32)
    manifest_path = checkpoint / "standalone_integrity.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    legacy = {**original, "schema_version": 1}
    manifest_path.write_text(json.dumps(legacy), encoding="utf-8")
    assert verify_standalone_checkpoint_integrity(checkpoint)
    assert not verify_standalone_checkpoint_integrity(checkpoint, require_optimizer_layout=True)
    with pytest.raises(ValueError, match="Current checkpoint"):
        retire_standalone_checkpoints(tmp_path, current_step=1, keep_last=2, delete=True)
    manifest_path.write_text(json.dumps(original), encoding="utf-8")
    metadata_path = checkpoint / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    shard = next((checkpoint / "optimizer").glob("*.distcp"))
    if damage == "missing":
        shard.unlink()
    elif damage == "truncated":
        shard.write_bytes(b"")
    else:
        (checkpoint / "optimizer" / ".metadata").write_bytes(b"changed")
    with pytest.raises(ValueError, match="dependency is missing or truncated|dependency metadata differs"):
        write_standalone_integrity_manifest(checkpoint, run_id="a" * 32)


def test_rollback_accepts_bound_input_on_an_equivalent_mount(tmp_path):
    from verl_speco.trainer.checkpoint import resolve_verified_standalone_checkpoint
    from verl_speco.trainer.standalone_resume import build_input_fingerprint, input_content_identity
    source, alternate = tmp_path / "source.jsonl", tmp_path / "copy.jsonl"
    source.write_bytes(b"same rows\n")
    alternate.write_bytes(source.read_bytes())
    identity = input_content_identity(build_input_fingerprint(source, include_content_hash=True))
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 1, "a" * 32, input_path=source, input_identity=identity)
    second = _sealed_checkpoint(root, 2, "a" * 32, input_path=source, input_identity=identity)
    (second / "pytorch_model.bin").write_bytes(b"corrupt")
    assert Path(resolve_verified_standalone_checkpoint(second, input_path=alternate)) == first
    alternate.write_bytes(b"other rows\n")
    with pytest.raises(ValueError, match="No verified compatible checkpoint"):
        resolve_verified_standalone_checkpoint(second, input_path=alternate)


def test_rollback_accepts_legacy_jsonl_sidecar_fingerprint(tmp_path):
    from verl_speco.trainer.checkpoint import (
        resolve_verified_standalone_checkpoint,
        write_standalone_integrity_manifest,
    )

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8")
    sidecar = data_dir / "samples.jsonl.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 1, "a" * 32, input_path=data_dir)
    second = _sealed_checkpoint(root, 2, "a" * 32, input_path=data_dir)
    (second / "pytorch_model.bin").write_bytes(b"corrupt")

    metadata_path = first / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    resume_path = first / "standalone_resume.json"
    resume = json.loads(resume_path.read_text(encoding="utf-8"))
    resume["input_fingerprint"]["files"][sidecar.name] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    resume_path.write_text(json.dumps(resume), encoding="utf-8")
    write_standalone_integrity_manifest(first, run_id="a" * 32, require_resume=True)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    assert (
        Path(resolve_verified_standalone_checkpoint(second, input_path=data_dir))
        == first
    )

    shard.write_text('{"input_ids": [1, 3], "loss_mask": [0, 1]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="No verified compatible checkpoint"):
        resolve_verified_standalone_checkpoint(second, input_path=data_dir)


def test_rollback_accepts_legacy_generic_directory_sidecar_fingerprint(
    tmp_path,
):
    from verl_speco.trainer.checkpoint import (
        resolve_verified_standalone_checkpoint,
        write_standalone_integrity_manifest,
    )

    data_dir = tmp_path / "data"
    nested = data_dir / "nested"
    nested.mkdir(parents=True)
    part = nested / "part.parquet"
    part.write_bytes(b"parquet")
    sidecar = nested / "samples.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 1, "a" * 32, input_path=data_dir)
    second = _sealed_checkpoint(root, 2, "a" * 32, input_path=data_dir)
    (second / "pytorch_model.bin").write_bytes(b"corrupt")

    metadata_path = first / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    resume_path = first / "standalone_resume.json"
    resume = json.loads(resume_path.read_text(encoding="utf-8"))
    resume["input_fingerprint"]["files"][f"nested/{sidecar.name}"] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    resume_path.write_text(json.dumps(resume), encoding="utf-8")
    write_standalone_integrity_manifest(first, run_id="a" * 32, require_resume=True)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    assert (
        Path(resolve_verified_standalone_checkpoint(second, input_path=data_dir))
        == first
    )

    part.write_bytes(b"changed")
    with pytest.raises(ValueError, match="No verified compatible checkpoint"):
        resolve_verified_standalone_checkpoint(second, input_path=data_dir)


def test_rollback_skips_legacy_sidecar_file_store_cursor(tmp_path):
    from verl_speco.trainer.checkpoint import (
        resolve_verified_standalone_checkpoint,
        write_standalone_integrity_manifest,
    )

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8")
    sidecar = data_dir / "samples.jsonl.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 0, "a" * 32, input_path=data_dir)
    second = _sealed_checkpoint(root, 1, "a" * 32, input_path=data_dir)
    requested = _sealed_checkpoint(root, 2, "a" * 32, input_path=data_dir)
    (requested / "pytorch_model.bin").write_bytes(b"corrupt")

    metadata_path = second / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    resume_path = second / "standalone_resume.json"
    resume = json.loads(resume_path.read_text(encoding="utf-8"))
    resume["input_fingerprint"]["files"][sidecar.name] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    resume["data_progress"] = {"epoch": 0, "batch_index": 1}
    resume_path.write_text(json.dumps(resume), encoding="utf-8")
    write_standalone_integrity_manifest(second, run_id="a" * 32, require_resume=True)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    assert (
        Path(resolve_verified_standalone_checkpoint(requested, input_path=data_dir))
        == first
    )
    with pytest.raises(ValueError, match="old cursor cannot be verified"):
        load_standalone_resume(second, input_path=data_dir)


def test_rollback_without_input_skips_legacy_sidecar_cursor_without_loading_progress(
    tmp_path, monkeypatch
):
    from verl_speco.trainer import standalone_resume
    from verl_speco.trainer.checkpoint import (
        resolve_verified_standalone_checkpoint,
        write_standalone_integrity_manifest,
    )

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    (data_dir / "samples.jsonl").write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    sidecar = data_dir / "samples.jsonl.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 0, "a" * 32)
    second = _sealed_checkpoint(root, 1, "a" * 32, input_path=data_dir)
    requested = _sealed_checkpoint(root, 2, "a" * 32)
    (requested / "pytorch_model.bin").write_bytes(b"corrupt")

    metadata_path = second / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    resume_path = second / "standalone_resume.json"
    resume = json.loads(resume_path.read_text(encoding="utf-8"))
    resume["input_fingerprint"]["files"][sidecar.name] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    resume["data_progress"] = {"epoch": 0, "batch_index": 1}
    resume_path.write_text(json.dumps(resume), encoding="utf-8")
    write_standalone_integrity_manifest(second, run_id="a" * 32, require_resume=False)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    def fail_progress_load(*args, **kwargs):
        raise AssertionError("rollback metadata check must not load progress tensors")

    monkeypatch.setattr(standalone_resume.torch, "load", fail_progress_load)
    assert Path(resolve_verified_standalone_checkpoint(requested)) == first


@pytest.mark.parametrize("damage", ["schema", "missing_progress", "bad_json"])
def test_rollback_without_input_continues_past_invalid_resume_metadata(
    tmp_path, damage
):
    from verl_speco.trainer.checkpoint import (
        resolve_verified_standalone_checkpoint,
        write_standalone_integrity_manifest,
    )

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    (data_dir / "samples.jsonl").write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 0, "a" * 32)
    second = _sealed_checkpoint(root, 1, "a" * 32, input_path=data_dir)
    requested = _sealed_checkpoint(root, 2, "a" * 32)
    (requested / "pytorch_model.bin").write_bytes(b"corrupt")

    metadata_path = second / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    resume_path = second / "standalone_resume.json"
    if damage == "schema":
        resume = json.loads(resume_path.read_text(encoding="utf-8"))
        resume["schema_version"] = 999
        resume_path.write_text(json.dumps(resume), encoding="utf-8")
    elif damage == "missing_progress":
        resume = json.loads(resume_path.read_text(encoding="utf-8"))
        (second / resume["consumed_sequence_file"]).unlink()
    else:
        resume_path.write_text("{invalid", encoding="utf-8")
    write_standalone_integrity_manifest(second, run_id="a" * 32, require_resume=False)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    assert Path(resolve_verified_standalone_checkpoint(requested)) == first


@pytest.mark.parametrize("with_input", [False, True])
def test_rollback_skips_legacy_sidecar_cursor_with_resume_required(
    tmp_path: Path, with_input: bool
) -> None:
    from verl_speco.trainer.checkpoint import (
        resolve_verified_standalone_checkpoint,
        write_standalone_integrity_manifest,
    )

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    (data_dir / "samples.jsonl").write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    sidecar = data_dir / "samples.jsonl.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 0, "a" * 32, input_path=data_dir)
    second = _sealed_checkpoint(root, 1, "a" * 32, input_path=data_dir)
    requested = _sealed_checkpoint(root, 2, "a" * 32, input_path=data_dir)
    (requested / "pytorch_model.bin").write_bytes(b"corrupt")

    metadata_path = second / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    resume_path = second / "standalone_resume.json"
    resume = json.loads(resume_path.read_text(encoding="utf-8"))
    resume["input_fingerprint"]["files"][sidecar.name] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    resume["data_progress"] = {"epoch": 0, "batch_index": 1}
    resume_path.write_text(json.dumps(resume), encoding="utf-8")
    write_standalone_integrity_manifest(second, run_id="a" * 32, require_resume=True)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    kwargs = {"input_path": data_dir} if with_input else {}
    assert Path(resolve_verified_standalone_checkpoint(requested, **kwargs)) == first


@pytest.mark.parametrize("with_input", [False, True])
@pytest.mark.parametrize("bad_format", [[], {}])
def test_rollback_skips_invalid_resume_fingerprint_format(
    tmp_path: Path, with_input: bool, bad_format: object
) -> None:
    from verl_speco.trainer.checkpoint import (
        resolve_verified_standalone_checkpoint,
        write_standalone_integrity_manifest,
    )

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    (data_dir / "samples.jsonl").write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 0, "a" * 32, input_path=data_dir)
    second = _sealed_checkpoint(root, 1, "a" * 32, input_path=data_dir)
    requested = _sealed_checkpoint(root, 2, "a" * 32, input_path=data_dir)
    (requested / "pytorch_model.bin").write_bytes(b"corrupt")

    metadata_path = second / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    resume_path = second / "standalone_resume.json"
    resume = json.loads(resume_path.read_text(encoding="utf-8"))
    resume["input_fingerprint"]["format"] = bad_format
    resume_path.write_text(json.dumps(resume), encoding="utf-8")
    write_standalone_integrity_manifest(second, run_id="a" * 32, require_resume=False)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    kwargs = {"input_path": data_dir} if with_input else {}
    assert Path(resolve_verified_standalone_checkpoint(requested, **kwargs)) == first


def test_checkpoint_retention_plans_and_deletes_only_verified_owned_checkpoints(tmp_path):
    from verl_speco.trainer.checkpoint import retire_standalone_checkpoints, verify_standalone_checkpoint_integrity

    run_id = "a" * 32
    checkpoints = [_sealed_checkpoint(tmp_path, step, run_id) for step in range(1, 6)]
    foreign = _sealed_checkpoint(tmp_path, 6, "b" * 32)
    assert all(verify_standalone_checkpoint_integrity(path) for path in checkpoints)
    options = dict(current_step=5, keep_last=2, protected_paths=(str(checkpoints[1]),))
    planned = retire_standalone_checkpoints(tmp_path, **options)
    assert planned == [str(checkpoints[0]), str(checkpoints[2])]
    assert all(path.exists() for path in checkpoints)
    assert retire_standalone_checkpoints(tmp_path, delete=True, **options) == planned
    assert not checkpoints[0].exists() and not checkpoints[2].exists()
    assert checkpoints[1].exists() and checkpoints[3].exists() and checkpoints[4].exists() and foreign.exists()


def test_checkpoint_retention_inherits_only_latest_verified_same_directory_resume(tmp_path):
    from verl_speco.trainer.checkpoint import standalone_retention_resume_identity, retire_standalone_checkpoints
    source = tmp_path / "input.jsonl"
    source.write_text("sample\n", encoding="utf-8")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 1, "a" * 32, input_path=source)
    resume = _sealed_checkpoint(root, 2, "a" * 32, input_path=source)
    identity = standalone_retention_resume_identity(root, resume, optimizer_step=2)
    assert identity == "a" * 32
    with pytest.raises(ValueError, match="owned directory"):
        standalone_retention_resume_identity(tmp_path, resume, optimizer_step=2)
    with pytest.raises(ValueError, match="owned directory"):
        standalone_retention_resume_identity(root, resume, optimizer_step=1)
    later = _sealed_checkpoint(root, 3, identity, input_path=source)
    with pytest.raises(ValueError, match="later checkpoint"):
        standalone_retention_resume_identity(root, resume, optimizer_step=2)
    _sealed_checkpoint(root, 4, identity, input_path=source)
    assert retire_standalone_checkpoints(root, current_step=4, keep_last=2,
                                         protected_paths=(str(resume),), delete=True) == [str(first)]
    assert not first.exists() and resume.exists() and later.exists()
    (resume / "pytorch_model.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="verified checkpoint"):
        standalone_retention_resume_identity(root, resume, optimizer_step=2)


def test_checkpoint_retention_inheritance_requires_sealed_resume(tmp_path):
    from verl_speco.trainer.checkpoint import standalone_retention_resume_identity
    resume = _sealed_checkpoint(tmp_path, 2, "b" * 32)
    with pytest.raises(ValueError, match="sealed replay progress"):
        standalone_retention_resume_identity(tmp_path, resume, optimizer_step=2)


def test_checkpoint_retention_stops_if_lease_is_lost_during_removal(tmp_path):
    from verl_speco.trainer.checkpoint import retire_standalone_checkpoints, verify_standalone_checkpoint_integrity
    paths = [_sealed_checkpoint(tmp_path, step, "a" * 32) for step in range(1, 4)]
    checks = []
    def ownership_check():
        checks.append(True)
        if len(checks) == 2:
            raise RuntimeError("directory ownership lost")
    with pytest.raises(RuntimeError, match="ownership lost"):
        retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2,
                                      delete=True, ownership_check=ownership_check)
    assert paths[0].exists() and not verify_standalone_checkpoint_integrity(paths[0])
    assert all(verify_standalone_checkpoint_integrity(path) for path in paths[1:])


def test_checkpoint_directory_owner_persists_after_process_exit_and_rejects_conflict(tmp_path):
    import subprocess
    import sys
    from verl_speco.trainer.checkpoint import StandaloneCheckpointDirectoryLease

    code = ("from verl_speco.trainer.checkpoint import StandaloneCheckpointDirectoryLease as L; "
            "import sys; L(sys.argv[1], 'a'*32).acquire()")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
    owner = StandaloneCheckpointDirectoryLease(tmp_path, "a" * 32)
    owner.verify()
    with pytest.raises(RuntimeError, match="already has an owner"):
        StandaloneCheckpointDirectoryLease(tmp_path, "b" * 32).acquire()
    with pytest.raises(RuntimeError, match="token differs"):
        StandaloneCheckpointDirectoryLease(tmp_path, "b" * 32).release()
    owner.release()
    successor = StandaloneCheckpointDirectoryLease(tmp_path, "b" * 32)
    successor.acquire()
    successor.release()


def test_interrupted_retention_invalidates_checkpoint_before_removal(tmp_path, monkeypatch):
    from verl_speco.trainer import checkpoint as module
    checkpoints = [_sealed_checkpoint(tmp_path, step, "a" * 32) for step in range(1, 4)]
    removed = []
    def interrupted(path):
        removed.append(Path(path))
        metadata = module.get_drafter_checkpoint_metadata(path)
        assert metadata["complete"] is False
        (Path(path) / "optimizer" / ".metadata").unlink()
        raise OSError("injected deletion interruption")
    monkeypatch.setattr(module.shutil, "rmtree", interrupted)
    with pytest.raises(OSError, match="deletion interruption"):
        module.retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2, delete=True)
    assert removed == [checkpoints[0]] and all(path.exists() for path in checkpoints)
    assert not module.is_pretrained_drafter_checkpoint(checkpoints[0])
    assert not module.verify_standalone_checkpoint_integrity(checkpoints[0])
    assert module.verify_standalone_checkpoint_integrity(checkpoints[1])
    assert module.retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2) == []


def test_retention_rechecks_run_identity_after_invalidation(tmp_path, monkeypatch):
    from verl_speco.trainer import checkpoint as module
    checkpoints = [_sealed_checkpoint(tmp_path, step, "a" * 32) for step in range(1, 4)]
    original = module.atomic_write_json
    removed = []
    def replace_identity(path, metadata):
        result = original(path, metadata)
        manifest_path = Path(path).parent / "standalone_integrity.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["run_id"] = "b" * 32
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return result
    monkeypatch.setattr(module, "atomic_write_json", replace_identity)
    monkeypatch.setattr(module.shutil, "rmtree", removed.append)
    with pytest.raises(RuntimeError, match="identity changed after invalidation"):
        module.retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2, delete=True)
    assert not removed and all(path.exists() for path in checkpoints)
    assert module.get_drafter_checkpoint_metadata(checkpoints[0])["complete"] is False


def test_retention_invalidation_failure_preserves_complete_checkpoint(tmp_path, monkeypatch):
    from verl_speco.trainer import checkpoint as module
    checkpoints = [_sealed_checkpoint(tmp_path, step, "a" * 32) for step in range(1, 4)]
    def fail_write(*args, **kwargs):
        raise OSError("injected metadata write failure")
    monkeypatch.setattr(module, "atomic_write_json", fail_write)
    with pytest.raises(OSError, match="metadata write failure"):
        module.retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2, delete=True)
    assert all(module.verify_standalone_checkpoint_integrity(path) for path in checkpoints)


@pytest.mark.parametrize("value", [1, "true", None])
def test_retention_requires_explicit_boolean_delete(tmp_path, value):
    from verl_speco.trainer.checkpoint import retire_standalone_checkpoints
    with pytest.raises(ValueError, match="boolean delete"):
        retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2, delete=value)


def test_checkpoint_retention_rejects_corruption_and_incomplete_current(tmp_path):
    from verl_speco.trainer.checkpoint import retire_standalone_checkpoints, verify_standalone_checkpoint_integrity

    run_id = "c" * 32
    checkpoints = [_sealed_checkpoint(tmp_path, step, run_id) for step in range(1, 4)]
    (checkpoints[2] / "pytorch_model.bin").write_bytes(b"corrupt")
    assert not verify_standalone_checkpoint_integrity(checkpoints[2])
    with pytest.raises(ValueError, match="Current checkpoint"):
        retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2, delete=True)
    assert all(path.exists() for path in checkpoints)


def test_checkpoint_retention_revalidates_successors_before_deleting(tmp_path, monkeypatch):
    from verl_speco.trainer import checkpoint as checkpoint_module

    checkpoints = [_sealed_checkpoint(tmp_path, step, "e" * 32) for step in range(1, 4)]
    original = checkpoint_module.verify_standalone_checkpoint_integrity
    seen = 0
    def verify(path, **kwargs):
        nonlocal seen
        if Path(path).name == "draft_step_2":
            seen += 1
            if seen == 2:
                (Path(path) / "pytorch_model.bin").write_bytes(b"changed")
        return original(path, **kwargs)
    monkeypatch.setattr(checkpoint_module, "verify_standalone_checkpoint_integrity", verify)
    with pytest.raises(RuntimeError, match="revalidation failed"):
        checkpoint_module.retire_standalone_checkpoints(tmp_path, current_step=3, keep_last=2, delete=True)
    assert checkpoints[0].exists() and checkpoints[1].exists() and checkpoints[2].exists()


def test_checkpoint_integrity_requires_matching_replay_progress_when_declared(tmp_path):
    from verl_speco.trainer.checkpoint import write_standalone_integrity_manifest, verify_standalone_checkpoint_integrity

    checkpoint = _sealed_checkpoint(tmp_path, 1, "f" * 32)
    metadata_path = checkpoint / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="matching replay progress"):
        write_standalone_integrity_manifest(checkpoint, run_id="f" * 32, require_resume=True)
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source)
    write_standalone_integrity_manifest(checkpoint, run_id="f" * 32, require_resume=True)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert verify_standalone_checkpoint_integrity(checkpoint)
    (checkpoint / "standalone_resume.json").unlink()
    assert not verify_standalone_checkpoint_integrity(checkpoint)


def test_checkpoint_rollback_uses_same_run_and_updates_launcher_before_producer(tmp_path, monkeypatch):
    from verl_speco.trainer.checkpoint import resolve_verified_standalone_checkpoint
    from verl_speco.standalone_tq_training_launcher import _resolve_checkpoint_rollback, _find_override, _strip_quotes

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(root, 1, "a" * 32, input_path=source)
    second = _sealed_checkpoint(root, 2, "a" * 32, input_path=source)
    requested = _sealed_checkpoint(root, 3, "a" * 32, input_path=source)
    _sealed_checkpoint(root, 4, "b" * 32, input_path=source)
    (requested / "pytorch_model.bin").write_bytes(b"corrupt")
    assert Path(resolve_verified_standalone_checkpoint(requested, input_path=source)) == second
    args = [f"data.train_files={source}", f"actor_rollout_ref.rollout.drafter.model_path={requested}",
            "actor_rollout_ref.rollout.drafter.training.checkpoint_auto_rollback=true"]
    result = _resolve_checkpoint_rollback(args)
    selected = _strip_quotes(_find_override(result, "actor_rollout_ref.rollout.drafter.model_path"))
    assert Path(selected) == second and first.exists()
    source.write_text('{"changed": true}\n', encoding="utf-8")
    from verl_speco.trainer import standalone_resume
    original_fingerprint = standalone_resume.build_input_fingerprint
    calls = []
    def fingerprint(*args, **kwargs):
        calls.append(args[0])
        return original_fingerprint(*args, **kwargs)
    monkeypatch.setattr(standalone_resume, "build_input_fingerprint", fingerprint)
    with pytest.raises(ValueError, match="No verified compatible checkpoint"):
        resolve_verified_standalone_checkpoint(requested, input_path=source)
    assert len(calls) == 1


def test_checkpoint_retention_never_follows_symlinks(tmp_path):
    from verl_speco.trainer.checkpoint import verify_standalone_checkpoint_integrity

    checkpoint = _sealed_checkpoint(tmp_path, 1, "d" * 32)
    outside = tmp_path / "external"
    outside.write_text("keep", encoding="utf-8")
    try:
        (checkpoint / "link").symlink_to(outside)
    except OSError:
        pytest.skip("Creating symlinks is unavailable on this host")
    assert not verify_standalone_checkpoint_integrity(checkpoint)
    assert outside.read_text(encoding="utf-8") == "keep"


def test_ray_reference_checkpoint_preserves_upstream_shuffle_resume_settings(tmp_path):
    """Both checkpoint call sites must retain main's shuffle metadata for ray_reference."""
    import ast
    from typing import Any, Callable

    import torch

    from verl_speco.standalone_tq_producer import _assert_resume_shuffle_alignment

    source = Path(__file__).resolve().parents[2] / "verl_speco/trainer/draft_training_loop.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in {"_standalone_producer_shuffle", "_save_resume_sidecar"}]
    from verl_speco.trainer.standalone_resume import producer_data_recipe
    namespace = {"Any": Any, "Callable": Callable, "torch": torch, "save_standalone_resume": save_standalone_resume,
                 "producer_data_recipe": producer_data_recipe}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    settings = namespace["_standalone_producer_shuffle"]({
        "speco": {"standalone_tq_producer": {"shuffle": True, "shuffle_seed": 73, "source_proportional_field": "source"}},
    })
    loop = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                and node.name == "_run_standalone_draft_training_async")
    calls = [node for node in ast.walk(loop) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "_save_standalone_checkpoint_across_ranks"]
    assert len(calls) == 2
    for call in calls:
        expression = next(keyword.value for keyword in call.keywords if keyword.arg == "producer_shuffle")
        assert eval(compile(ast.Expression(expression), str(source), "eval"), {
            "feature_store_type": "ray_reference", "standalone_producer_shuffle": settings,
        }) == settings
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"prompt":"q","response":"a"}\n', encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    namespace["_save_resume_sidecar"](str(checkpoint), torch.tensor([1, 5]), step=7,
                                       input_path=str(input_path), producer_shuffle=settings)
    consumed, metadata = load_standalone_resume(checkpoint, input_path=input_path)
    assert metadata["producer_shuffle"] == settings
    _assert_resume_shuffle_alignment(metadata, shuffle=True, shuffle_seed=73,
                                     consumed_sequence_nos=consumed, source_proportional_field="source",
                                     data_recipe=settings["data_recipe"])


def test_producer_data_recipe_ignores_runtime_capacity_and_keeps_legacy_compatibility():
    from verl_speco.standalone_tq_producer import _assert_resume_shuffle_alignment
    from verl_speco.trainer.standalone_resume import producer_data_recipe
    first = {"max_feature_length": 256, "max_inflight_requests": 2, "publish_workers": 1}
    second = {**first, "max_inflight_requests": 64, "publish_workers": 4}
    assert producer_data_recipe(first) == producer_data_recipe(second)
    legacy = {"producer_shuffle": {"shuffle": False, "shuffle_seed": 42}}
    _assert_resume_shuffle_alignment(legacy, shuffle=False, shuffle_seed=42,
                                     consumed_sequence_nos={1}, data_recipe=producer_data_recipe(second))


def test_resume_requires_same_implicit_source_identity_setting():
    from verl_speco.standalone_tq_producer import _assert_resume_shuffle_alignment
    from verl_speco.trainer.standalone_resume import producer_data_recipe
    legacy = producer_data_recipe({})
    assert legacy == producer_data_recipe({"stable_source_ids": False})
    stable = producer_data_recipe({"stable_source_ids": True})
    metadata = {"producer_shuffle": {"shuffle": True, "shuffle_seed": 42, "data_recipe": stable}}
    _assert_resume_shuffle_alignment(metadata, shuffle=True, shuffle_seed=42,
                                     consumed_sequence_nos={1}, data_recipe=stable)
    with pytest.raises(ValueError, match="recipe"):
        _assert_resume_shuffle_alignment(metadata, shuffle=True, shuffle_seed=42,
                                         consumed_sequence_nos={1}, data_recipe=legacy)


def test_resume_binds_optimizer_step_and_training_plan(tmp_path):
    from verl_speco.trainer.draft_training_loop import _validate_resume_optimizer_step, _validate_resume_training_plan
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    plan = {"world_size": 2, "batch_size_per_gpu": 4, "seed": 42,
            "deterministic_step_rng": True, "rng_device_type": "cpu"}
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [0], optimizer_step=3, input_path=source, training_plan=plan)
    _, metadata = load_standalone_resume(checkpoint, input_path=source)
    _validate_resume_optimizer_step(metadata, 3, require_sidecar=True)
    _validate_resume_training_plan(metadata, plan)
    with pytest.raises(ValueError, match="optimizer step"):
        _validate_resume_optimizer_step(metadata, 2, require_sidecar=True)
    with pytest.raises(ValueError, match="has no standalone_resume.json"):
        _validate_resume_optimizer_step(None, 3, require_sidecar=True)
    _validate_resume_optimizer_step(None, 0, require_sidecar=True)
    _validate_resume_optimizer_step(None, 3, require_sidecar=False)
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(metadata, {**plan, "world_size": 4})
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(metadata, {**plan, "rng_device_type": "cuda"})
    del metadata["training_plan"]
    _validate_resume_training_plan(metadata, plan)  # legacy sidecar


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_switch_can_change_after_saving_checkpoint(tmp_path, legacy):
    import hashlib
    from verl_speco.trainer.draft_training_loop import (
        _load_resume_across_ranks, _standalone_recipe, _validate_resume_optimizer_step,
    )
    from verl_speco.trainer.checkpoint import (
        read_standalone_trainable_snapshot, write_standalone_trainable_snapshot,
    )

    initial = {"lr": 0.01, "resume_trainer_state_from_checkpoint": False}
    current = {**initial, "resume_trainer_state_from_checkpoint": True}
    saved = _standalone_recipe(initial, None)
    recipe = _standalone_recipe(current, None)
    assert saved == recipe
    if legacy:
        settings = {**saved["settings"], "resume_trainer_state_from_checkpoint": False}
        encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        saved = {**saved, "settings": settings, "sha256": hashlib.sha256(encoded).hexdigest()}

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    progress = {"epoch": 1, "batch_index": 5, "read_errors_exact": True}
    plan = {"world_size": 1, "recipe": recipe}
    saved_plan = {**plan, "recipe": saved}
    save_standalone_resume(checkpoint, [1, 2], optimizer_step=3, input_path=source,
                           training_plan=saved_plan, data_progress=progress)
    consumed, metadata = _load_resume_across_ranks(checkpoint, source, plan, 1)
    assert consumed == {1, 2}
    assert metadata["data_progress"] == progress
    _validate_resume_optimizer_step(metadata, 3, require_sidecar=True)
    with pytest.raises(ValueError, match="training plan changed"):
        _load_resume_across_ranks(checkpoint, source, {**plan, "recipe": _standalone_recipe({**current, "lr": 0.02}, None)}, 1)

    snapshot = write_standalone_trainable_snapshot(tmp_path / "snapshot", step=3,
                                                   tensors={"weight": torch.ones(1)}, training_plan=saved_plan)
    read_standalone_trainable_snapshot(snapshot, expected_training_plan=plan)
    if legacy:
        # A corrupted historical hash must not be made valid by normalization.
        from verl_speco.trainer.draft_training_loop import _validate_resume_training_plan
        invalid_plan = {**saved_plan, "recipe": {**saved, "sha256": "0" * 64}}
        with pytest.raises(ValueError, match="training plan changed"):
            _validate_resume_training_plan({"optimizer_step": 3, "training_plan": invalid_plan}, plan)


@pytest.mark.parametrize("setting", [
    False, "", "null", "none",
    {"resume_lr_scheduler_from_checkpoint": False},
    {"resume_lr_scheduler_from_checkpoint": "null"},
    {"resume_lr_scheduler_from_checkpoint": None},
])
def test_resume_switch_must_agree_across_ranks(monkeypatch, setting):
    import verl_speco.trainer.draft_training_loop as loop

    training = setting if isinstance(setting, dict) else {"resume_trainer_state_from_checkpoint": setting}
    monkeypatch.setattr(loop.dist, "is_initialized", lambda: True)
    def gather(out, local):
        assert local["resume_enabled"] is False
        out[:] = [local, {**local, "resume_enabled": True}]
    monkeypatch.setattr(loop.dist, "all_gather_object", gather)
    with pytest.raises(ValueError, match="recipe differs or failed across ranks"):
        loop._standalone_recipe_across_ranks(training, None, 2)


def test_resume_requires_same_deterministic_publication_mode(tmp_path):
    from verl_speco.standalone_tq_producer import _assert_resume_shuffle_alignment
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source,
                           producer_shuffle={"shuffle": False, "shuffle_seed": 42, "deterministic_publication": True})
    consumed, metadata = load_standalone_resume(checkpoint, input_path=source)
    assert metadata["producer_shuffle"]["deterministic_publication"] is True
    _assert_resume_shuffle_alignment(metadata, shuffle=False, shuffle_seed=42,
                                     consumed_sequence_nos=consumed, deterministic_publication=True)
    with pytest.raises(ValueError, match="deterministic publication setting changed"):
        _assert_resume_shuffle_alignment(metadata, shuffle=False, shuffle_seed=42,
                                         consumed_sequence_nos=consumed, deterministic_publication=False)


def test_legacy_training_plan_implies_drop_tail_policy():
    from verl_speco.trainer.draft_training_loop import _validate_resume_training_plan
    old_plan = {"world_size": 2}
    metadata = {"optimizer_step": 3, "training_plan": old_plan}
    _validate_resume_training_plan(metadata, {**old_plan, "tail_policy": "drop"})
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(metadata, {**old_plan, "tail_policy": "partial"})

@pytest.mark.parametrize("values", [[], [0], [5, 1, 5, 3], [0, 1, 2**63 - 1]])
def test_compressed_resume_round_trip(tmp_path, monkeypatch, values):
    import verl_speco.trainer.standalone_resume as resume

    monkeypatch.setattr(resume, "_CHUNK_ENTRIES", 2)
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, values, optimizer_step=3, input_path=source, storage_format="gzip")
    consumed, metadata = load_standalone_resume(checkpoint, input_path=source)
    assert consumed == set(values)
    assert metadata["schema_version"] == 3


@pytest.mark.parametrize("payload", [b"\x00" * 16, b"\xff" * 8, b"\x01" * 9])
def test_compressed_resume_rejects_invalid_decoded_data(tmp_path, payload):
    import gzip
    import hashlib

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1, 2], optimizer_step=1, input_path=source, storage_format="gzip")
    meta_path = checkpoint / "standalone_resume.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data_path = checkpoint / meta["consumed_sequence_file"]
    data_path.write_bytes(gzip.compress(payload))
    meta["consumed_sequence_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
    meta["consumed_sequence_decoded_sha256"] = hashlib.sha256(payload).hexdigest()
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        load_standalone_resume(checkpoint)


def test_compressed_resume_rejects_size_and_checksum_corruption(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source, storage_format="gzip")
    meta_path = checkpoint / "standalone_resume.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data_path = checkpoint / meta["consumed_sequence_file"]
    original = data_path.read_bytes()
    data_path.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_standalone_resume(checkpoint)
    data_path.write_bytes(b"x" * 5000)
    with pytest.raises(ValueError, match="byte limit"):
        load_standalone_resume(checkpoint)
    data_path.write_bytes(original)
    meta["consumed_count"] = 100_000_001
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="descriptor"):
        load_standalone_resume(checkpoint)


def test_compressed_resume_integrates_with_checkpoint_integrity(tmp_path):
    from verl_speco.trainer.checkpoint import write_standalone_integrity_manifest, verify_standalone_checkpoint_integrity

    checkpoint = _sealed_checkpoint(tmp_path, 1, "f" * 32)
    metadata_path = checkpoint / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["complete"] = False
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source, storage_format="gzip")
    write_standalone_integrity_manifest(checkpoint, run_id="f" * 32, require_resume=True)
    metadata["complete"] = True
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert verify_standalone_checkpoint_integrity(checkpoint)
    resume = json.loads((checkpoint / "standalone_resume.json").read_text(encoding="utf-8"))
    (checkpoint / resume["consumed_sequence_file"]).write_bytes(b"corrupt")
    assert not verify_standalone_checkpoint_integrity(checkpoint)


def test_resume_recipe_binds_training_semantics_but_allows_operational_changes():
    from copy import deepcopy
    from verl_speco.trainer.draft_training_loop import _standalone_recipe, _validate_resume_training_plan

    config = {
        "lr": 1e-5, "optimizer": "adamw", "adamw_betas": [0.9, 0.95],
        "packing": {"enable": True, "max_packed_len": 2048},
        "dspark_num_anchors": 128, "dspark_max_window": 512,
        "feature_store": {"type": "ray_reference", "max_seq_len": 4096},
        "transfer_queue": {"run_id": "run-a", "expected_feature": {"target_revision": "rev-1"}},
        "save_interval_steps": 100, "reference_streaming_prepare": False,
    }
    recipe = _standalone_recipe(config, "/logical-target")
    metadata = {"optimizer_step": 7, "training_plan": {"world_size": 2, "recipe": recipe}}
    changed = deepcopy(config)
    changed["save_interval_steps"] = 20
    changed["reference_streaming_prepare"] = True
    changed["transfer_queue"]["run_id"] = "new-run"
    assert _standalone_recipe(changed, "/logical-target") == recipe
    for mutate in (
        lambda c: c.update(lr=2e-5),
        lambda c: c["packing"].update(max_packed_len=1024),
        lambda c: c.update(dspark_num_anchors=256),
        lambda c: c["feature_store"].update(max_seq_len=1024),
        lambda c: c["transfer_queue"]["expected_feature"].update(target_revision="rev-2"),
    ):
        changed = deepcopy(config)
        mutate(changed)
        with pytest.raises(ValueError, match="training plan changed"):
            _validate_resume_training_plan(metadata, {"world_size": 2, "recipe": _standalone_recipe(changed, "/logical-target")})
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(metadata, {"world_size": 2, "recipe": _standalone_recipe(config, "/different-target")})
    _validate_resume_training_plan({"optimizer_step": 7, "training_plan": {"world_size": 2}}, {"world_size": 2, "recipe": recipe})


@pytest.mark.parametrize("algorithm", ["EAGLE3", "PEAGLE", "DFLASH", "DSPARK"])
def test_resume_ignores_only_unset_draft_norm_defaults(tmp_path, algorithm):
    from omegaconf import OmegaConf

    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _validate_resume_training_plan,
    )

    base_path = Path(__file__).resolve().parents[2] / "verl_speco/config/speco_base.yaml"
    defaults = OmegaConf.load(base_path).actor_rollout_ref.rollout.drafter.training
    keys = ("eagle3_norm_before_fc", "eagle3_norm_output", "peagle_norm_output")
    legacy = {"eagle3_fc_norm": None}
    current = {**legacy, **{key: defaults[key] for key in keys}}

    def plan(config, **kwargs):
        return {"recipe": _standalone_recipe(config, None, algorithm=algorithm, **kwargs)}

    saved = {"optimizer_step": 7, "training_plan": plan(legacy)}
    _validate_resume_training_plan(saved, plan(current))
    assert "eagle3_fc_norm" in plan(current)["recipe"]["settings"]
    if algorithm in ("EAGLE3", "PEAGLE"):
        key = algorithm.lower() + "_norm_output"
        for flag in (True, False):
            with pytest.raises(ValueError, match="training plan changed"):
                _validate_resume_training_plan(saved, plan({**current, key: flag}))
        # An old trainer ignored norm_output. Enabling it via the checkpoint
        # changes the next prediction even with no explicit override.
        (tmp_path / "config.json").write_text('{"norm_output": true}', encoding="utf-8")
        inherited = plan(current, draft_model_path=str(tmp_path))
        assert inherited["recipe"]["settings"][key] is True
        with pytest.raises(ValueError, match="training plan changed"):
            _validate_resume_training_plan(saved, inherited)
        _validate_resume_training_plan(
            {"optimizer_step": 7, "training_plan": inherited}, inherited
        )


@pytest.mark.parametrize("algorithm", ["DSPARK", "DFLASH"])
def test_legacy_resume_ignores_shared_lilicorr_defaults(tmp_path, algorithm):
    from omegaconf import OmegaConf

    from verl_speco.trainer.draft_training_loop import (
        _load_resume_across_ranks,
        _standalone_recipe,
        _standalone_recipe_across_ranks,
        _validate_resume_optimizer_step,
    )

    base_path = Path(__file__).resolve().parents[2] / "verl_speco/config/speco_base.yaml"
    defaults = OmegaConf.load(base_path).actor_rollout_ref.rollout.drafter.training
    config = {f"{algorithm.lower()}_block_size": 7}
    shared_defaults = {
        key: defaults[key] for key in defaults if key.startswith("lilicorr_")
    }
    assert "lilicorr_w_pen" in shared_defaults
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    saved_plan = {"algorithm": algorithm, "recipe": _standalone_recipe(config, None)}
    save_standalone_resume(
        checkpoint, [0], optimizer_step=1, input_path=source, training_plan=saved_plan
    )

    current_plan = {
        "algorithm": algorithm,
        "recipe": _standalone_recipe_across_ranks(
            {**config, **shared_defaults}, None, 1, algorithm=algorithm
        ),
    }
    consumed, metadata = _load_resume_across_ranks(checkpoint, source, current_plan, 1)
    _validate_resume_optimizer_step(metadata, 1, require_sidecar=True)
    assert consumed == {0}


def test_resume_recipe_tracks_lilicorr_training_semantics():
    from copy import deepcopy

    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _validate_resume_optimizer_step,
        _validate_resume_training_plan,
    )

    config = {
        "lilicorr_w_ce": 0.25,
        "lilicorr_w_pen": 0.25,
        "lilicorr_block_size": 16,
    }
    recipe = _standalone_recipe(config, "/logical-target", algorithm=" LiLiCorr ")
    assert recipe["settings"]["lilicorr_w_ce"] == 0.25
    assert recipe["settings"]["lilicorr_w_pen"] == 0.25
    plan = {"recipe": recipe}
    metadata = {"optimizer_step": 3, "training_plan": plan}
    _validate_resume_optimizer_step(metadata, 3, require_sidecar=True)
    _validate_resume_training_plan(metadata, plan)

    for key in ("lilicorr_w_ce", "lilicorr_w_pen"):
        changed = deepcopy(config)
        changed[key] = 0.5
        with pytest.raises(ValueError, match="training plan changed"):
            _validate_resume_training_plan(
                metadata,
                {
                    "recipe": _standalone_recipe(
                        changed, "/logical-target", algorithm="LILICORR"
                    )
                },
            )


def test_resume_recipe_resolves_omegaconf_values():
    from omegaconf import OmegaConf
    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    config = OmegaConf.create({"base_lr": 0.002, "lr": "${base_lr}",
                               "adamw_betas": [0.9, 0.95], "unrelated_missing": "???"})
    recipe = _standalone_recipe(config, "target")
    assert recipe["settings"]["lr"] == 0.002
    assert recipe["settings"]["adamw_betas"] == [0.9, 0.95]


def test_resume_recipe_detects_changed_target_config(tmp_path):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe, _validate_resume_training_plan

    config_file = tmp_path / "config.json"
    config_file.write_text('{"hidden_size": 4}', encoding="utf-8")
    before = _standalone_recipe({}, str(tmp_path))
    metadata = {"optimizer_step": 2, "training_plan": {"recipe": before}}
    config_file.write_text('{"hidden_size": 8}', encoding="utf-8")
    after = _standalone_recipe({}, str(tmp_path))
    assert before["settings"]["target_config_sha256"] != after["settings"]["target_config_sha256"]
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(metadata, {"recipe": after})


@pytest.mark.parametrize("kind", ["model", "saved_hidden"])
def test_content_fingerprints_explain_symlink_restriction(tmp_path, kind):
    from verl_speco.trainer.standalone_resume import model_cache_content_sha256
    root, blobs = tmp_path / "snapshot", tmp_path / "blobs"
    root.mkdir()
    blobs.mkdir()
    (root / "config.json").write_text("{}")
    target = blobs / "weights"
    target.write_bytes(b"weights")
    name = "weights.safetensors" if kind == "model" else "metadata.json"
    try:
        (root / name).symlink_to(target)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ValueError, match="symlinks.*expanded"):
        if kind == "model":
            model_cache_content_sha256(root)
        else:
            build_input_fingerprint(root, include_content_hash=True)


def test_verified_model_cache_identity_is_path_independent_and_content_bound(tmp_path):
    import os
    import shutil
    from verl_speco.trainer.draft_training_loop import _standalone_recipe, _validate_resume_training_plan

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    (first / "config.json").write_text('{"hidden_size":4}', encoding="utf-8")
    (first / "weights.safetensors").write_bytes(b"original-weights")
    shutil.copytree(first, second)
    cfg = {"target_model_cache_content_identity": True, "target_model_logical_id": "model@revision"}
    original = _standalone_recipe(cfg, str(first))
    copied = _standalone_recipe(cfg, str(second))
    assert original == copied
    assert original["settings"]["target_model_path"] == "model@revision"
    plan = {"recipe": original}
    _validate_resume_training_plan({"optimizer_step": 1, "training_plan": plan}, {"recipe": copied})
    weights = second / "weights.safetensors"
    stat = weights.stat()
    weights.write_bytes(b"modified-weights")  # Same size, restored mtime.
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    changed = _standalone_recipe(cfg, str(second))
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan({"optimizer_step": 1, "training_plan": plan}, {"recipe": changed})


def test_verified_model_cache_normalizes_expected_local_target_path(tmp_path):
    import shutil
    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    (first / "config.json").write_text("{}", encoding="utf-8")
    (first / "weights.bin").write_bytes(b"weights")
    shutil.copytree(first, second)
    def cfg(path):
        return {"target_model_cache_content_identity": True, "target_model_logical_id": "model@revision",
                "transfer_queue": {"expected_feature": {"target_model_path": str(path)}}}
    assert _standalone_recipe(cfg(first), str(first)) == _standalone_recipe(cfg(second), str(second))


def test_model_cache_rejects_config_change_during_hash(tmp_path, monkeypatch):
    import verl_speco.trainer.draft_training_loop as loop

    config_file = tmp_path / "config.json"
    config_file.write_text('{"v":1}', encoding="utf-8")
    (tmp_path / "weights.bin").write_bytes(b"weights")
    original = loop.model_cache_content_sha256
    def fingerprint(path):
        result = original(path)
        config_file.write_text('{"v":2}', encoding="utf-8")
        return result
    monkeypatch.setattr(loop, "model_cache_content_sha256", fingerprint)
    with pytest.raises(ValueError, match="changed while fingerprinting"):
        loop._standalone_recipe({"target_model_cache_content_identity": True,
                                 "target_model_logical_id": "model"}, str(tmp_path))


@pytest.mark.parametrize("config,path", [
    ({"target_model_cache_content_identity": "true"}, "missing"),
    ({"target_model_cache_content_identity": True}, "missing"),
    ({"target_model_cache_content_identity": True, "target_model_logical_id": "model"}, "missing"),
])
def test_verified_model_cache_rejects_invalid_configuration(config, path):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe
    with pytest.raises(ValueError):
        _standalone_recipe(config, path)


def _run_two_rank(worker, *args):
    return collect_gloo_workers(worker, lambda rank, port, results: (rank, port, *args, results), timeout=55)


def _step_rng_resume_worker(rank, port, directory, results):
    import random
    import numpy as np
    import torch.distributed as dist
    from verl_speco.trainer.draft_training_loop import _seed_standalone_step
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        torch.manual_seed(123)
        model = torch.nn.Linear(4, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        def step(model, optimizer, index):
            _seed_standalone_step(17, index, rank)
            scale = random.random() + float(np.random.random())
            loss = (model(torch.rand(3, 4)) * scale).square().mean()
            optimizer.zero_grad()
            loss.backward()
            for parameter in model.parameters():
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(2)
            optimizer.step()
        for index in range(2):
            step(model, optimizer, index)
        checkpoint = Path(directory) / f"rng-rank-{rank}.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
        for index in range(2, 4):
            step(model, optimizer, index)
        expected = [parameter.detach().clone() for parameter in model.parameters()]
        torch.rand(23)  # Restart-time random work must not change the next step.
        resumed = torch.nn.Linear(4, 1)
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.01)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        resumed.load_state_dict(state["model"])
        resumed_optimizer.load_state_dict(state["optimizer"])
        for index in range(2, 4):
            step(resumed, resumed_optimizer, index)
        results.put((rank, all(torch.equal(actual, wanted) for actual, wanted in zip(resumed.parameters(), expected, strict=True))))


def test_two_rank_step_rng_matches_training_after_checkpoint_resume(tmp_path):
    assert all(equal for _, equal in _run_two_rank(_step_rng_resume_worker, str(tmp_path)))


def _model_cache_recipe_worker(rank, port, paths, mode, results):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe_across_ranks

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        try:
            recipe = _standalone_recipe_across_ranks(
                {"target_model_cache_content_identity": True, "target_model_logical_id": "target@rev",
                 "trainable_snapshot_interval_steps": 1 if mode == "interval" and rank else 0,
                 "trainable_snapshot_max_bytes": 1024 if mode == "budget" and rank else 0},
                paths[rank], 2)
            results.put((rank, recipe["sha256"]))
        except ValueError as exc:
            results.put((rank, str(exc)))


@pytest.mark.parametrize("case", ["matching", "mismatch", "missing", "interval", "budget"])
def test_model_cache_identity_checked_on_every_rank(tmp_path, case):
    import shutil

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    (first / "config.json").write_text("{}", encoding="utf-8")
    (first / "weights.bin").write_bytes(b"weights-a")
    shutil.copytree(first, second)
    if case == "mismatch":
        (second / "weights.bin").write_bytes(b"weights-b")
    if case == "missing":
        second = tmp_path / "missing"
    outputs = _run_two_rank(_model_cache_recipe_worker, [str(first), str(second)], case)
    if case == "matching":
        assert outputs[0][1] == outputs[1][1] and len(outputs[0][1]) == 64
    else:
        assert all("recipe differs or failed" in value for _, value in outputs)


def test_trainable_snapshot_excludes_frozen_parameters_and_checks_integrity(tmp_path):
    from types import SimpleNamespace
    import torch
    from verl_speco.trainer.checkpoint import read_standalone_trainable_snapshot
    from verl_speco.trainer.draft_training_loop import _save_trainable_snapshot_across_ranks

    model = torch.nn.Linear(2, 1)
    model.bias.requires_grad_(False)
    trainer = SimpleNamespace(model=model, checkpoint_dir=str(tmp_path),
                              _standalone_training_plan={"recipe": "target@rev"})
    path = Path(_save_trainable_snapshot_across_ranks(trainer, 7, device=torch.device("cpu")))
    weights, manifest = read_standalone_trainable_snapshot(path, expected_training_plan=trainer._standalone_training_plan)
    assert set(weights) == {"weight"}
    torch.testing.assert_close(weights["weight"], model.weight)
    assert manifest["optimizer_step"] == 7 and manifest["kind"] == "trainable_parameters_only"
    assert not (path / "optimizer").exists()
    with pytest.raises(ValueError, match="identity differs"):
        read_standalone_trainable_snapshot(path, expected_training_plan={"recipe": "different"})
    with (path / "trainable.safetensors").open("ab") as file:
        file.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        read_standalone_trainable_snapshot(path)


def test_trainable_snapshot_rejects_conflicting_tied_weights_before_copy(tmp_path):
    from types import SimpleNamespace
    import torch
    from verl_speco.trainer.checkpoint import write_standalone_trainable_snapshot
    from verl_speco.trainer.draft_training_loop import _load_trainable_snapshot_across_ranks

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.tensor(0.0))
            self.second = self.first
    model = Model()
    trainer = SimpleNamespace(model=model, _standalone_training_plan={"recipe": "same"})
    path = write_standalone_trainable_snapshot(tmp_path / "snapshot", step=1,
        tensors={"first": torch.tensor(1.0), "second": torch.tensor(2.0)},
        training_plan=trainer._standalone_training_plan)
    with pytest.raises(RuntimeError, match="initialization failed"):
        _load_trainable_snapshot_across_ranks(trainer, path, device=torch.device("cpu"))
    assert model.first.item() == 0.0 and model.first is model.second


def test_trainable_snapshot_byte_limit_applies_before_gather_and_copy(tmp_path):
    from types import SimpleNamespace
    import torch
    from verl_speco.trainer.draft_training_loop import (
        _load_trainable_snapshot_across_ranks, _save_trainable_snapshot_across_ranks,
    )

    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
    trainer = SimpleNamespace(model=model, checkpoint_dir=str(tmp_path), _standalone_training_plan={})
    with pytest.raises(RuntimeError, match="collection failed"):
        _save_trainable_snapshot_across_ranks(trainer, 1, device=torch.device("cpu"), max_bytes=11)
    assert not list(tmp_path.iterdir())
    path = _save_trainable_snapshot_across_ranks(trainer, 1, device=torch.device("cpu"), max_bytes=12)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    with pytest.raises(RuntimeError, match="initialization failed"):
        _load_trainable_snapshot_across_ranks(trainer, path, device=torch.device("cpu"), max_bytes=11)
    assert torch.count_nonzero(model.weight).item() == 0 and torch.count_nonzero(model.bias).item() == 0
    _load_trainable_snapshot_across_ranks(trainer, path, device=torch.device("cpu"), max_bytes=12)
    assert torch.count_nonzero(model.weight).item() > 0


def _trainable_snapshot_initialize_worker(rank, port, paths, mismatch, results):
    from types import SimpleNamespace
    import torch
    from verl_speco.trainer.draft_training_loop import _load_trainable_snapshot_across_ranks

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        torch.manual_seed(7)
        model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
        if rank == 1 and mismatch:
            model.module.bias.requires_grad_(False)
        before = {name: parameter.detach().clone() for name, parameter in model.module.named_parameters()}
        trainer = SimpleNamespace(model=model, _standalone_training_plan={"recipe": "same"})
        try:
            metadata = _load_trainable_snapshot_across_ranks(trainer, paths[rank], device=torch.device("cpu"))
            results.put((rank, "loaded", model.module.weight.detach().tolist(), metadata["optimizer_step"]))
        except RuntimeError as exc:
            unchanged = all(torch.equal(before[name], parameter) for name, parameter in model.module.named_parameters())
            results.put((rank, str(exc), unchanged, None))


@pytest.mark.parametrize("case", ["valid", "mismatch", "different_payload"])
def test_trainable_snapshot_initialization_validates_all_ranks_before_copy(tmp_path, case):
    import torch
    from verl_speco.trainer.checkpoint import write_standalone_trainable_snapshot

    plan = {"recipe": "same"}
    weights = {"weight": torch.full((1, 2), 3.0), "bias": torch.full((1,), 4.0)}
    first = write_standalone_trainable_snapshot(tmp_path / "first", step=5, tensors=weights, training_plan=plan)
    paths = [first, first]
    if case == "different_payload":
        paths[1] = write_standalone_trainable_snapshot(tmp_path / "second", step=5,
            tensors={"weight": torch.full((1, 2), 9.0), "bias": weights["bias"]}, training_plan=plan)
    output = _run_two_rank(_trainable_snapshot_initialize_worker, paths, case == "mismatch")
    if case == "valid":
        assert all(item[1:] == ("loaded", [[3.0, 3.0]], 5) for item in output)
    else:
        assert all("initialization failed" in item[1] and item[2] for item in output)


def _trainable_snapshot_worker(rank, port, directory, mismatch, results):
    from types import SimpleNamespace
    import torch
    from verl_speco.trainer.draft_training_loop import _save_trainable_snapshot_across_ranks

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        torch.manual_seed(123)
        model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
        if rank == 1 and mismatch:
            model.module.bias.requires_grad_(False)
        trainer = SimpleNamespace(model=model, checkpoint_dir=directory,
                                  _standalone_training_plan={"recipe": "same"})
        try:
            result = _save_trainable_snapshot_across_ranks(trainer, 5, device=torch.device("cpu"))
            results.put((rank, result))
        except RuntimeError as exc:
            results.put((rank, str(exc)))


@pytest.mark.parametrize("case", ["valid", "mismatch", "write_failure"])
def test_trainable_snapshot_gloo_writer_and_schema_agreement(tmp_path, case):
    from verl_speco.trainer.checkpoint import read_standalone_trainable_snapshot

    directory = tmp_path
    if case == "write_failure":
        directory = tmp_path / "not_a_directory"
        directory.write_text("x", encoding="utf-8")
    output = _run_two_rank(_trainable_snapshot_worker, str(directory), case == "mismatch")
    if case == "mismatch":
        assert all("collection failed" in value for _, value in output)
        assert not list(tmp_path.glob("trainable_step_*"))
    elif case == "write_failure":
        assert all("publication failed" in value for _, value in output)
    else:
        assert output[0][1] == output[1][1]
        weights, manifest = read_standalone_trainable_snapshot(output[0][1])
        assert set(weights) == {"weight", "bias"} and manifest["optimizer_step"] == 5
        assert len(list(tmp_path.glob("trainable_step_*"))) == 1


def _trainable_dtensor_worker(rank, port, directory, shard_dim, rows, results):
    from types import SimpleNamespace
    import torch
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor
    from verl_speco.trainer.draft_training_loop import (
        _load_trainable_snapshot_across_ranks, _save_trainable_snapshot_across_ranks,
    )

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=35):
        mesh = init_device_mesh("cpu", (2,))
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weights = torch.nn.Parameter(distribute_tensor(torch.arange(float(rows * 3)).reshape(rows, 3), mesh, [Shard(shard_dim)]))
                self.replicated = torch.nn.Parameter(distribute_tensor(torch.tensor([42.0]), mesh, [Replicate()]))
        model = Model()
        trainer = SimpleNamespace(model=model, checkpoint_dir=directory,
                                  _standalone_training_plan={"world_size": 2, "recipe": "same"})
        expected = {name: value.to_local().detach().clone() for name, value in model.named_parameters()}
        budget = rows * 3 * 4 + 4
        path = _save_trainable_snapshot_across_ranks(trainer, 2, device=torch.device("cpu"), max_bytes=budget)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.to_local().zero_()
        try:
            _load_trainable_snapshot_across_ranks(trainer, path, device=torch.device("cpu"), max_bytes=budget)
            matched = all(torch.equal(value.to_local(), expected[name]) for name, value in model.named_parameters())
            results.put((rank, "loaded", matched, path))
        except RuntimeError as exc:
            unchanged = all(not torch.count_nonzero(value.to_local()).item() for value in model.parameters())
            results.put((rank, str(exc), unchanged, path))


@pytest.mark.parametrize("shard_dim,rows", [(0, 5), (0, 1), (1, 5)])
def test_trainable_snapshot_real_cpu_dtensor_shards(tmp_path, shard_dim, rows):
    from verl_speco.trainer.checkpoint import read_standalone_trainable_snapshot

    output = _run_two_rank(_trainable_dtensor_worker, str(tmp_path), shard_dim, rows)
    assert output[0][3] == output[1][3]
    if shard_dim == 0:
        assert all(item[1] == "loaded" and item[2] for item in output)
        weights, _ = read_standalone_trainable_snapshot(output[0][3])
        assert weights["weights"].tolist() == [[float(i * 3 + j) for j in range(3)] for i in range(rows)]
    else:
        assert all("initialization failed" in item[1] and item[2] for item in output)


def _trainable_fsdp_worker(rank, port, directory, version, results):
    from types import SimpleNamespace
    import torch
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, fully_shard
    from verl_speco.trainer.draft_training_loop import (
        _load_trainable_snapshot_across_ranks, _save_trainable_snapshot_across_ranks,
    )

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=35):
        try:
            torch.manual_seed(11)
            base = torch.nn.Linear(2, 3)
            base.bias.requires_grad_(False)
            if version == 1:
                expected_weight, expected_bias = base.weight.detach().clone(), base.bias.detach().clone()
                model = FSDP(base, device_id=torch.device("cpu"), use_orig_params=True)
            else:
                model = base
                fully_shard(model, mesh=init_device_mesh("cpu", (2,)))
                expected_weight = model.weight.to_local().detach().clone()
                expected_bias = model.bias.to_local().detach().clone()
            trainer = SimpleNamespace(model=model, checkpoint_dir=directory,
                                      _standalone_training_plan={"world_size": 2, "recipe": "same"})
            path = _save_trainable_snapshot_across_ranks(trainer, 2, device=torch.device("cpu"), max_bytes=24)
            if version == 1:
                with FSDP.summon_full_params(model, recurse=True, writeback=True, rank0_only=False):
                    with torch.no_grad():
                        model.module.weight.zero_()
            else:
                with torch.no_grad():
                    model.weight.to_local().zero_()
            _load_trainable_snapshot_across_ranks(trainer, path, device=torch.device("cpu"), max_bytes=24)
            if version == 1:
                with FSDP.summon_full_params(model, recurse=True, writeback=False, rank0_only=False):
                    good = torch.equal(model.module.weight, expected_weight) and torch.equal(model.module.bias, expected_bias)
            else:
                good = torch.equal(model.weight.to_local(), expected_weight) and torch.equal(model.bias.to_local(), expected_bias)
            results.put((rank, good, path))
        except Exception as exc:
            results.put((rank, f"{type(exc).__name__}: {exc}", None))


@pytest.mark.parametrize("version", [1, 2])
def test_trainable_snapshot_real_cpu_fsdp(tmp_path, version):
    from verl_speco.trainer.checkpoint import read_standalone_trainable_snapshot

    output = _run_two_rank(_trainable_fsdp_worker, str(tmp_path), version)
    assert all(item[1] is True for item in output), output
    assert output[0][2] == output[1][2]
    weights, _ = read_standalone_trainable_snapshot(output[0][2])
    assert set(weights) == {"weight"}


def _gloo_recipe_resume_worker(rank, port, checkpoint, source, mismatch, results):
    from verl_speco.trainer.draft_training_loop import _load_resume_across_ranks, _standalone_recipe

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        config = {"lr": 0.02 if mismatch and rank == 1 else 0.01,
                  "packing": {"enable": True}, "dspark_num_anchors": 16}
        plan = {"world_size": 2, "recipe": _standalone_recipe(config, None)}
        try:
            consumed, _ = _load_resume_across_ranks(checkpoint, source, plan, 2)
            results.put((rank, sorted(consumed)))
        except ValueError as exc:
            results.put((rank, str(exc)))


def _gloo_retention_resume_worker(rank, port, root, checkpoint, mismatch, results):
    from verl_speco.trainer.draft_training_loop import _retention_resume_identity_across_ranks
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        metadata = None if mismatch and rank == 1 else {"optimizer_step": 2}
        try:
            results.put((rank, _retention_resume_identity_across_ranks(root, checkpoint, 2, metadata, 2)))
        except ValueError as exc:
            results.put((rank, str(exc)))


def _gloo_shared_file_probe_worker(rank, port, root, other_root, mode, results):
    import asyncio
    import sys
    from types import SimpleNamespace
    from verl_speco.producer.hidden_states_store import FileHiddenStatesStore
    from verl_speco.standalone_ray_runtime import StandaloneProducerActor
    from verl_speco.trainer.draft_training_loop import _verify_shared_file_root_across_ranks
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        selected_root = other_root if mode == "root_mismatch" and rank == 1 else root
        hidden = FileHiddenStatesStore(selected_root)
        if mode == "not_visible" and rank == 1:
            def missing(reference):
                raise FileNotFoundError("injected nonshared mount")
            hidden.validate_reference = missing
        config = {"speco": {"standalone_tq_producer": {"hidden_states_store": {"file_root": root}}}}
        actor = StandaloneProducerActor(config)
        handle = SimpleNamespace(
            create_shared_file_probe=SimpleNamespace(remote=lambda: asyncio.run(actor.create_shared_file_probe())),
            remove_shared_file_probe=SimpleNamespace(remote=lambda path, token: asyncio.run(actor.remove_shared_file_probe(path, token))),
        )
        sys.modules["ray"] = SimpleNamespace(get=lambda value, timeout: value)
        try:
            _verify_shared_file_root_across_ranks(SimpleNamespace(hidden_states_store=hidden), handle,
                                                  rank=rank, device=torch.device("cpu"), timeout=5)
            results.put((rank, "ok"))
        except RuntimeError as exc:
            results.put((rank, str(exc)))


@pytest.mark.parametrize("mode", ["shared", "not_visible", "root_mismatch"])
def test_real_two_rank_shared_file_witness(tmp_path, mode):
    root, other = tmp_path / "shared", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    outputs = _run_two_rank(_gloo_shared_file_probe_worker, str(root), str(other), mode)
    assert all((result == "ok") if mode == "shared" else ("Shared file root" in result) for _, result in outputs)
    assert not list(root.glob(".speco-shared-probe-*"))


@pytest.mark.parametrize("mismatch", [False, True])
def test_real_two_rank_retention_resume_identity(tmp_path, mismatch):
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    root = tmp_path / "checkpoints"
    checkpoint = _sealed_checkpoint(root, 2, "c" * 32, input_path=source)
    outputs = _run_two_rank(_gloo_retention_resume_worker, str(root), str(checkpoint), mismatch)
    if mismatch:
        assert all("inheritance failed across ranks" in value for _, value in outputs)
    else:
        assert all(value == "c" * 32 for _, value in outputs)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize("mismatch", [False, True])
def test_real_two_rank_resume_checks_recipe_consensus(tmp_path, mismatch):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    config = {"lr": 0.01, "packing": {"enable": True}, "dspark_num_anchors": 16}
    save_standalone_resume(checkpoint, [0, 3], optimizer_step=1, input_path=source,
                           training_plan={"world_size": 2, "recipe": _standalone_recipe(config, None)})
    outputs = _run_two_rank(_gloo_recipe_resume_worker, str(checkpoint), str(source), mismatch)
    if mismatch:
        assert all("differs or failed across ranks" in value for _, value in outputs)
    else:
        assert all(value == [0, 3] for _, value in outputs)


def test_resume_hash_and_load_use_the_same_snapshot(tmp_path, monkeypatch):
    import torch
    import verl_speco.trainer.standalone_resume as resume
    source = tmp_path / "input"
    source.write_bytes(b"row")
    checkpoint = tmp_path / "checkpoint"
    resume.save_standalone_resume(checkpoint, [1], optimizer_step=1, input_path=source)
    metadata = json.loads((checkpoint / resume.RESUME_METADATA_NAME).read_text())
    progress = checkpoint / metadata["consumed_sequence_file"]
    load = torch.load
    def replace_before_load(stream, *args, **kwargs):
        torch.save(torch.tensor([99], dtype=torch.int64), progress)
        return load(stream, *args, **kwargs)
    monkeypatch.setattr(torch, "load", replace_before_load)
    assert resume.load_standalone_resume(checkpoint, input_path=source)[0] == {1}


def test_hashed_resume_without_bound_identity_accepts_relocated_input(tmp_path):
    from verl_speco.trainer.standalone_resume import build_input_fingerprint, validate_resume_input_fingerprint
    source = tmp_path / "input"
    source.write_bytes(b"row")
    saved = build_input_fingerprint(source, include_content_hash=True)
    relocated = dict(saved, path="/producer/input", mtime_ns=saved["mtime_ns"] + 1)
    validate_resume_input_fingerprint({"input_fingerprint": saved}, relocated)
    with pytest.raises(ValueError, match="input file changed"):
        validate_resume_input_fingerprint({"input_fingerprint": saved}, dict(relocated, sha256="0" * 64))


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_rejects_relocated_input_using_a_different_parser(tmp_path, legacy):
    from verl_speco.trainer.standalone_resume import validate_resume_input_fingerprint
    source = tmp_path / "data.json"
    source.write_text('[\n{"sample_id":"a","prompt":"x","response":"y"},\n{"sample_id":"b","prompt":"x","response":"y"}\n]')
    saved = build_input_fingerprint(source, include_content_hash=True)
    if legacy:
        saved.pop("parser_format")
    moved = tmp_path / "moved"
    moved.mkdir()
    same, different = moved / "data.JSON", moved / "data.jsonl"
    same.write_bytes(source.read_bytes())
    different.write_bytes(source.read_bytes())
    metadata = {"input_fingerprint": saved, "input_content_identity": input_content_identity(saved)}
    validate_resume_input_fingerprint(metadata, build_input_fingerprint(same, include_content_hash=True))
    with pytest.raises(ValueError, match="parser format changed"):
        validate_resume_input_fingerprint(metadata, build_input_fingerprint(different, include_content_hash=True))


@pytest.mark.parametrize("key,value", [("step", 200), ("num_cycles", 1.0)])
def test_resume_recipe_tracks_effective_cosine_parameters(key, value):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe, _validate_resume_training_plan
    cfg = {"lr_scheduler_type": "cosine", "step": 100}
    recipe = _standalone_recipe(cfg, None)
    assert recipe == _standalone_recipe({**cfg, "num_cycles": None}, None)
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan({"optimizer_step": 1, "training_plan": {"recipe": recipe}}, {"recipe": _standalone_recipe({**cfg, key: value}, None)})






from verl_speco.trainer.standalone_resume import parse_bool_setting, validate_standalone_loader_config


def test_standalone_resume_round_trips_file_store_data_progress(tmp_path: Path) -> None:
    input_path = tmp_path / "manifest.jsonl"
    input_path.write_text('{"num_samples": 10}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_4"

    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=4,
        input_path=input_path,
        data_progress={"epoch": 2, "batch_index": 5},
    )

    consumed, metadata = load_standalone_resume(
        checkpoint_path, input_path=input_path
    )
    assert consumed == set()
    assert metadata is not None
    assert metadata["data_progress"] == {"epoch": 2, "batch_index": 5}

    with pytest.raises(ValueError, match="data_progress must be non-negative"):
        save_standalone_resume(
            tmp_path / "bad",
            [],
            optimizer_step=1,
            input_path=input_path,
            data_progress={"epoch": -1, "batch_index": 0},
        )


def test_standalone_resume_persists_loader_config_and_read_error_state(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "manifest.jsonl"
    input_path.write_text('{"num_samples": 10}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_6"
    loader_config = {
        "batch_size": 2,
        "world_size": 2,
        "shuffle": True,
        "seed": 7,
        "min_supervised_tokens": 1,
    }

    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=6,
        input_path=input_path,
        data_progress={
            "epoch": 0,
            "batch_index": 4,
            "read_errors": 0,
            "read_errors_exact": True,
        },
        loader_config=loader_config,
    )

    _, metadata = load_standalone_resume(checkpoint_path, input_path=input_path)
    assert metadata is not None
    assert metadata["data_loader"] == loader_config
    assert metadata["data_progress"] == {
        "epoch": 0,
        "batch_index": 4,
        "read_errors": 0,
        "read_errors_exact": True,
    }


def test_loader_config_validation_rejects_changed_settings() -> None:
    saved = {"batch_size": 2, "world_size": 1, "seed": 0, "shuffle": True}
    validate_standalone_loader_config(saved, dict(saved))
    validate_standalone_loader_config(None, {"batch_size": 4})

    with pytest.raises(ValueError, match="loader configuration changed"):
        validate_standalone_loader_config(saved, {**saved, "batch_size": 4})

    with pytest.raises(ValueError, match="loader configuration changed"):
        validate_standalone_loader_config(saved, {k: v for k, v in saved.items() if k != "seed"})


def test_build_input_fingerprint_handles_plain_jsonl_directory(tmp_path: Path) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    (data_dir / "a.jsonl").write_text('{"input_ids": [1, 2]}\n', encoding="utf-8")
    (data_dir / "b.jsonl").write_text('{"input_ids": [3, 4]}\n', encoding="utf-8")

    fingerprint = build_input_fingerprint(data_dir)
    assert fingerprint["format"] == "jsonl_token_replay"
    assert set(fingerprint["files"]) == {"a.jsonl", "b.jsonl"}
    assert "sha256" in fingerprint["files"]["a.jsonl"]
    assert "mtime_ns" not in fingerprint["files"]["a.jsonl"]

    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=1,
        input_path=data_dir,
        data_progress={"epoch": 0, "batch_index": 1},
        loader_config={"batch_size": 2},
    )
    _, metadata = load_standalone_resume(checkpoint_path, input_path=data_dir)
    assert metadata is not None
    assert metadata["input_fingerprint"] == fingerprint


def test_resume_ignores_jsonl_sidecar_changes(tmp_path: Path) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8")
    sidecars = [
        data_dir / f"samples.jsonl.{kind}.jsonl"
        for kind in ("errors", "discarded", "committed")
    ]
    for path in sidecars:
        path.write_text("{}\n", encoding="utf-8")

    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(checkpoint_path, [], optimizer_step=1, input_path=data_dir)
    fingerprint = build_input_fingerprint(data_dir)
    assert set(fingerprint["files"]) == {shard.name}

    with sidecars[0].open("a", encoding="utf-8") as stream:
        stream.write('{"error": "retry failed"}\n')
    sidecars[1].unlink()
    sidecars[2].write_text('{"sample_id": "new"}\n', encoding="utf-8")

    assert build_input_fingerprint(data_dir) == fingerprint
    _, metadata = load_standalone_resume(checkpoint_path, input_path=data_dir)
    assert metadata["input_fingerprint"] == fingerprint

    shard.write_text('{"input_ids": [1, 3], "loss_mask": [0, 1]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="input file changed"):
        load_standalone_resume(checkpoint_path, input_path=data_dir)


def test_legacy_resume_fingerprint_with_jsonl_sidecars_still_resumes(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8")
    sidecar = data_dir / "samples.jsonl.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(checkpoint_path, [], optimizer_step=1, input_path=data_dir)

    metadata_path = checkpoint_path / "standalone_resume.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    fingerprint = metadata["input_fingerprint"]
    fingerprint["files"][sidecar.name] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    consumed, loaded = load_standalone_resume(checkpoint_path, input_path=data_dir)
    assert consumed == set()
    assert loaded is not None
    assert set(loaded["input_fingerprint"]["files"]) == {
        shard.name,
        sidecar.name,
    }


def test_legacy_sidecar_file_store_cursor_fails_closed(tmp_path: Path) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8")
    sidecar = data_dir / "samples.jsonl.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=1,
        input_path=data_dir,
        data_progress={"epoch": 0, "batch_index": 1},
        loader_config={"world_size": 2},
    )

    metadata_path = checkpoint_path / "standalone_resume.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["input_fingerprint"]["files"][sidecar.name] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="old cursor cannot be verified"):
        load_standalone_resume(checkpoint_path, input_path=data_dir)


def test_validate_resume_input_fingerprint_rejects_legacy_sidecar_cursor(
    tmp_path: Path,
) -> None:
    from verl_speco.trainer.standalone_resume import validate_resume_input_fingerprint

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8")
    sidecar = data_dir / "samples.jsonl.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    saved = build_input_fingerprint(data_dir)
    saved["files"][sidecar.name] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    metadata = {
        "input_fingerprint": saved,
        "data_progress": {"epoch": 0, "batch_index": 1},
    }

    with pytest.raises(ValueError, match="old cursor cannot be verified"):
        validate_resume_input_fingerprint(metadata, build_input_fingerprint(data_dir))


def test_has_unverifiable_legacy_sidecar_cursor_ignores_non_string_format() -> None:
    from verl_speco.trainer.standalone_resume import (
        has_unverifiable_legacy_sidecar_cursor,
    )

    assert (
        has_unverifiable_legacy_sidecar_cursor({"input_fingerprint": {"format": []}})
        is False
    )
    assert (
        has_unverifiable_legacy_sidecar_cursor({"input_fingerprint": {"format": {}}})
        is False
    )


@pytest.mark.parametrize("bad_format", [[], {}])
def test_resume_metadata_rejects_non_string_fingerprint_format(
    tmp_path: Path, bad_format: object
) -> None:
    from verl_speco.trainer.standalone_resume import load_standalone_resume_metadata

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    (data_dir / "samples.jsonl").write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(checkpoint_path, [], optimizer_step=1, input_path=data_dir)
    metadata_path = checkpoint_path / "standalone_resume.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["input_fingerprint"]["format"] = bad_format
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="input fingerprint format"):
        load_standalone_resume_metadata(checkpoint_path)


def test_build_input_fingerprint_jsonl_store_uses_all_shards_in_mixed_directory(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "mixed"
    data_dir.mkdir()
    (data_dir / "metadata.json").write_text('{"format": "torch_shard"}\n', encoding="utf-8")
    (data_dir / "manifest.jsonl").write_text(
        '{"path": "shard_000000.pt", "num_samples": 1}\n', encoding="utf-8"
    )
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2]}\n', encoding="utf-8")
    (data_dir / "shard_000000.pt").write_bytes(b"abc")

    fingerprint = build_input_fingerprint(
        data_dir, feature_store_type="jsonl_token_replay"
    )
    assert fingerprint["format"] == "jsonl_token_replay"
    assert set(fingerprint["files"]) == {"manifest.jsonl", "samples.jsonl"}

    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=1,
        input_path=data_dir,
        input_fingerprint=fingerprint,
        data_progress={"epoch": 0, "batch_index": 1},
    )
    shard.write_text('{"input_ids": [1, 3]}\n', encoding="utf-8")
    changed = build_input_fingerprint(
        data_dir, feature_store_type="jsonl_token_replay"
    )
    assert changed != fingerprint
    with pytest.raises(ValueError, match="input file changed"):
        load_standalone_resume(
            checkpoint_path,
            input_path=data_dir,
            current_fingerprint=changed,
        )


@pytest.mark.parametrize("feature_store_type", [None, "jsonl_token_replay", "jsonl"])
def test_load_standalone_resume_infers_jsonl_store_type_for_mixed_directory(
    tmp_path: Path, feature_store_type: str | None
) -> None:
    data_dir = tmp_path / "mixed"
    data_dir.mkdir()
    (data_dir / "metadata.json").write_text(
        '{"format": "torch_shard"}\n', encoding="utf-8"
    )
    (data_dir / "manifest.jsonl").write_text(
        '{"path": "shard_000000.pt", "num_samples": 1}\n', encoding="utf-8"
    )
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2]}\n', encoding="utf-8")
    (data_dir / "shard_000000.pt").write_bytes(b"abc")
    fingerprint = build_input_fingerprint(
        data_dir, feature_store_type="jsonl_token_replay"
    )
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path,
        [0],
        optimizer_step=1,
        input_path=data_dir,
        input_fingerprint=fingerprint,
    )

    consumed, loaded = load_standalone_resume(
        checkpoint_path, input_path=data_dir, feature_store_type=feature_store_type
    )
    assert consumed == {0}
    assert loaded is not None
    assert set(loaded["input_fingerprint"]["files"]) == {
        "manifest.jsonl",
        "samples.jsonl",
    }

    shard.write_text('{"input_ids": [1, 3]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="input file changed"):
        load_standalone_resume(
            checkpoint_path, input_path=data_dir, feature_store_type=feature_store_type
        )


@pytest.mark.parametrize("feature_store_type", [None, "jsonl_token_replay", "jsonl"])
def test_load_standalone_resume_rejects_legacy_manifest_only_jsonl_fingerprint(
    tmp_path: Path, feature_store_type: str | None
) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    manifest = data_dir / "manifest.jsonl"
    manifest.write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path,
        [0],
        optimizer_step=1,
        input_path=manifest,
        data_progress={
            "epoch": 0,
            "batch_index": 1,
            "read_errors": 0,
            "read_errors_exact": True,
        },
    )
    saved = json.loads(
        (checkpoint_path / "standalone_resume.json").read_text(encoding="utf-8")
    )
    assert saved["input_fingerprint"]["parser_format"] == "jsonl"
    assert "format" not in saved["input_fingerprint"]

    with pytest.raises(
        ValueError,
        match="Legacy checkpoint fingerprint recorded only manifest.jsonl",
    ):
        load_standalone_resume(
            checkpoint_path, input_path=data_dir, feature_store_type=feature_store_type
        )


def test_load_standalone_resume_rejects_legacy_manifest_only_jsonl_with_extra_shards(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    manifest = data_dir / "manifest.jsonl"
    manifest.write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    (data_dir / "samples.jsonl").write_text(
        '{"input_ids": [3, 4], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path, [0], optimizer_step=1, input_path=manifest
    )

    with pytest.raises(
        ValueError,
        match="Legacy checkpoint fingerprint recorded only manifest.jsonl",
    ):
        load_standalone_resume(
            checkpoint_path,
            input_path=data_dir,
            feature_store_type="jsonl_token_replay",
        )


@pytest.mark.parametrize(
    "rollback_kwargs", [{}, {"feature_store_type": "jsonl_token_replay"}]
)
def test_rollback_rejects_or_skips_legacy_manifest_only_jsonl_fingerprint(
    tmp_path: Path, rollback_kwargs: dict
) -> None:
    from verl_speco.trainer.checkpoint import resolve_verified_standalone_checkpoint

    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    manifest = data_dir / "manifest.jsonl"
    manifest.write_text(
        '{"input_ids": [1, 2], "loss_mask": [0, 1]}\n', encoding="utf-8"
    )
    root = tmp_path / "checkpoints"
    legacy_only = _sealed_checkpoint(root, 1, "a" * 32, input_path=manifest)
    with pytest.raises(ValueError, match="No verified compatible checkpoint"):
        resolve_verified_standalone_checkpoint(
            legacy_only, input_path=data_dir, **rollback_kwargs
        )

    compatible = _sealed_checkpoint(
        root, 2, "a" * 32, input_path=data_dir, feature_store_type="jsonl_token_replay"
    )
    latest_legacy = _sealed_checkpoint(root, 3, "a" * 32, input_path=manifest)
    assert (
        Path(
            resolve_verified_standalone_checkpoint(
                latest_legacy, input_path=data_dir, **rollback_kwargs
            )
        )
        == compatible
    )


@pytest.mark.parametrize(
    "rollback_kwargs", [{}, {"feature_store_type": "jsonl_token_replay"}]
)
def test_rollback_infers_jsonl_store_type_for_mixed_directory(
    tmp_path: Path, rollback_kwargs: dict
) -> None:
    from verl_speco.trainer.checkpoint import resolve_verified_standalone_checkpoint

    data_dir = tmp_path / "mixed"
    data_dir.mkdir()
    (data_dir / "metadata.json").write_text(
        '{"format": "torch_shard"}\n', encoding="utf-8"
    )
    (data_dir / "manifest.jsonl").write_text(
        '{"path": "shard_000000.pt", "num_samples": 1}\n', encoding="utf-8"
    )
    shard = data_dir / "samples.jsonl"
    shard.write_text('{"input_ids": [1, 2]}\n', encoding="utf-8")
    (data_dir / "shard_000000.pt").write_bytes(b"abc")
    root = tmp_path / "checkpoints"
    first = _sealed_checkpoint(
        root, 1, "a" * 32, input_path=data_dir, feature_store_type="jsonl_token_replay"
    )
    second = _sealed_checkpoint(
        root, 2, "a" * 32, input_path=data_dir, feature_store_type="jsonl_token_replay"
    )
    (second / "pytorch_model.bin").write_bytes(b"corrupt")

    assert (
        Path(
            resolve_verified_standalone_checkpoint(
                second, input_path=data_dir, **rollback_kwargs
            )
        )
        == first
    )

    shard.write_text('{"input_ids": [1, 3]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="No verified compatible checkpoint"):
        resolve_verified_standalone_checkpoint(
            second, input_path=data_dir, **rollback_kwargs
        )


def test_build_input_fingerprint_jsonl_store_rejects_sidecar_only_directory(
    tmp_path: Path,
) -> None:
    (tmp_path / "samples.errors.jsonl").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="only producer/consumer sidecars"):
        build_input_fingerprint(tmp_path, feature_store_type="jsonl_token_replay")


@pytest.mark.parametrize("feature_store_type", ["jsonl_token_replay", "jsonl"])
@pytest.mark.parametrize(
    "suffix", [".errors.jsonl", ".discarded.jsonl", ".committed.jsonl"]
)
def test_build_input_fingerprint_jsonl_store_rejects_explicit_sidecar_file(
    tmp_path: Path, feature_store_type: str, suffix: str
) -> None:
    sidecar = tmp_path / f"samples{suffix}"
    sidecar.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="producer/consumer sidecar cannot be used"):
        build_input_fingerprint(sidecar, feature_store_type=feature_store_type)
    assert build_input_fingerprint(sidecar)["parser_format"] == "jsonl"


def test_load_standalone_resume_rejects_hashless_legacy_manifest_only_jsonl_fingerprint(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    manifest = data_dir / "manifest.jsonl"
    manifest.write_text('{"input_ids": [1, 2]}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path, [0], optimizer_step=1, input_path=manifest
    )
    metadata_path = checkpoint_path / "standalone_resume.json"
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    saved["input_fingerprint"].pop("sha256", None)
    metadata_path.write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Legacy checkpoint fingerprint recorded only manifest.jsonl",
    ):
        load_standalone_resume(
            checkpoint_path,
            input_path=data_dir,
            feature_store_type="jsonl_token_replay",
        )


@pytest.mark.parametrize("include_shards", [True, False])
def test_resume_and_rollback_reject_legacy_raw_hidden_fingerprint_for_mixed_jsonl_store(
    tmp_path: Path, include_shards: bool
) -> None:
    from verl_speco.trainer.checkpoint import resolve_verified_standalone_checkpoint

    data_dir = tmp_path / "mixed"
    data_dir.mkdir()
    (data_dir / "metadata.json").write_text(
        '{"format": "torch_shard"}\n', encoding="utf-8"
    )
    (data_dir / "manifest.jsonl").write_text(
        '{"path": "shard_000000.pt", "num_samples": 1}\n', encoding="utf-8"
    )
    (data_dir / "samples.jsonl").write_text(
        '{"input_ids": [1, 2]}\n', encoding="utf-8"
    )
    (data_dir / "shard_000000.pt").write_bytes(b"abc")

    checkpoint_path = tmp_path / "legacy_step_1"
    save_standalone_resume(
        checkpoint_path, [0], optimizer_step=1, input_path=data_dir
    )
    if not include_shards:
        metadata_path = checkpoint_path / "standalone_resume.json"
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        saved["input_fingerprint"].pop("shards", None)
        metadata_path.write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="cannot verify JSONL replay shards for 'jsonl_token_replay'",
    ):
        load_standalone_resume(
            checkpoint_path,
            input_path=data_dir,
            feature_store_type="jsonl_token_replay",
        )

    root = tmp_path / "checkpoints"
    compatible = _sealed_checkpoint(
        root, 1, "a" * 32, input_path=data_dir, feature_store_type="jsonl_token_replay"
    )
    legacy_latest = _sealed_checkpoint(root, 2, "a" * 32, input_path=data_dir)
    assert (
        Path(
            resolve_verified_standalone_checkpoint(
                legacy_latest,
                input_path=data_dir,
                feature_store_type="jsonl_token_replay",
            )
        )
        == compatible
    )


def test_legacy_resume_fingerprint_with_generic_directory_sidecars_still_resumes(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    nested = data_dir / "nested"
    nested.mkdir(parents=True)
    (nested / "part.parquet").write_bytes(b"parquet")
    sidecar = nested / "samples.errors.jsonl"
    sidecar.write_text('{"error": "request failed"}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(checkpoint_path, [], optimizer_step=1, input_path=data_dir)

    metadata_path = checkpoint_path / "standalone_resume.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    fingerprint = metadata["input_fingerprint"]
    assert fingerprint["format"] == "directory"
    assert set(fingerprint["files"]) == {"nested/part.parquet"}
    fingerprint["files"][f"nested/{sidecar.name}"] = {
        "size_bytes": sidecar.stat().st_size,
        "sha256": "0" * 64,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    consumed, loaded = load_standalone_resume(checkpoint_path, input_path=data_dir)
    assert consumed == set()
    assert loaded is not None
    assert set(loaded["input_fingerprint"]["files"]) == {
        "nested/part.parquet",
        f"nested/{sidecar.name}",
    }

    (nested / "part.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="input file changed"):
        load_standalone_resume(checkpoint_path, input_path=data_dir)


def test_input_fingerprint_ignores_directory_named_like_jsonl(tmp_path: Path) -> None:
    data_dir = tmp_path / "jsonl"
    data_dir.mkdir()
    (data_dir / "samples.jsonl").write_text('{"input_ids": [1, 2]}\n', encoding="utf-8")
    (data_dir / "nested.jsonl").mkdir()
    (data_dir / "nested.jsonl" / "part.parquet").write_bytes(b"parquet")

    fingerprint = build_input_fingerprint(data_dir)
    assert fingerprint["format"] == "jsonl_token_replay"
    assert set(fingerprint["files"]) == {"samples.jsonl"}


def test_input_fingerprint_reports_jsonl_directory_with_only_sidecars(tmp_path: Path) -> None:
    sidecar = tmp_path / "samples.errors.jsonl"
    sidecar.write_text("{}\n", encoding="utf-8")

    fingerprint = build_input_fingerprint(tmp_path)
    assert fingerprint["format"] == "directory"
    assert fingerprint["files"] == {}

    assert build_input_fingerprint(sidecar)["parser_format"] == "jsonl"


def test_input_fingerprint_generic_directory_ignores_sidecars_in_subdirs(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    nested = data_dir / "nested"
    nested.mkdir(parents=True)
    (nested / "part.parquet").write_bytes(b"parquet")
    sidecar = data_dir / "samples.errors.jsonl"
    sidecar.write_text("{}\n", encoding="utf-8")

    fingerprint = build_input_fingerprint(data_dir)
    assert fingerprint["format"] == "directory"
    assert set(fingerprint["files"]) == {"nested/part.parquet"}

    sidecar.write_text('{"error": "changed"}\n', encoding="utf-8")
    assert build_input_fingerprint(data_dir) == fingerprint


def test_build_input_fingerprint_handles_generic_directory(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "shard.bin").write_bytes(b"abc")
    (data_dir / "nested").mkdir()
    (data_dir / "nested" / "index.json").write_text("{}", encoding="utf-8")

    fingerprint = build_input_fingerprint(data_dir)
    assert fingerprint["format"] == "directory"
    assert set(fingerprint["files"]) == {"shard.bin", "nested/index.json"}
    assert "sha256" in fingerprint["files"]["shard.bin"]


def test_input_fingerprint_comparison_ignores_mount_path(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "data.jsonl").write_text('{"input_ids": [1]}\n', encoding="utf-8")
    (dir_b / "data.jsonl").write_text('{"input_ids": [1]}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_1"

    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=1,
        input_path=dir_a,
    )
    _, metadata = load_standalone_resume(checkpoint_path, input_path=dir_b)
    assert metadata is not None

    (dir_b / "data.jsonl").write_text('{"input_ids": [2]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="input file changed"):
        load_standalone_resume(checkpoint_path, input_path=dir_b)


def test_save_standalone_resume_accepts_precomputed_fingerprint(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "manifest.jsonl"
    input_path.write_text('{"num_samples": 1}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_1"
    fingerprint = {"path": "/node/a", "format": "test", "files": {}}

    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=1,
        input_path=input_path,
        input_fingerprint=fingerprint,
    )
    _, metadata = load_standalone_resume(
        checkpoint_path, current_fingerprint=fingerprint
    )
    assert metadata is not None
    assert metadata["input_fingerprint"] == fingerprint

    with pytest.raises(ValueError, match="input file changed"):
        load_standalone_resume(
            checkpoint_path,
            current_fingerprint={**fingerprint, "format": "other"},
        )


def test_load_standalone_resume_accepts_precomputed_current_fingerprint(
    monkeypatch, tmp_path: Path
) -> None:
    input_path = tmp_path / "manifest.jsonl"
    input_path.write_text('{"num_samples": 1}\n', encoding="utf-8")
    checkpoint_path = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint_path,
        [],
        optimizer_step=1,
        input_path=input_path,
    )
    fingerprint = build_input_fingerprint(input_path)

    def fail_recompute(*args, **kwargs):
        raise AssertionError("build_input_fingerprint should not be called")

    monkeypatch.setattr(
        "verl_speco.trainer.standalone_resume.build_input_fingerprint",
        fail_recompute,
    )
    _, metadata = load_standalone_resume(
        checkpoint_path, current_fingerprint=fingerprint
    )
    assert metadata is not None


def test_large_file_fingerprint_detects_head_and_tail_changes(
    monkeypatch, tmp_path: Path
) -> None:
    import verl_speco.trainer.standalone_resume as resume

    monkeypatch.setattr(resume, "_HASH_FULL_LIMIT_BYTES", 16)
    monkeypatch.setattr(resume, "_HASH_CHUNK_BYTES", 4)
    monkeypatch.setattr(resume, "_HASH_SAMPLE_COUNT", 3)
    path = tmp_path / "big.jsonl"
    path.write_bytes(b"0123456789abcdefghij")
    original = build_input_fingerprint(path)

    path.write_bytes(b"X123456789abcdefghij")
    assert build_input_fingerprint(path) != original

    path.write_bytes(b"0123456789abcdefghiX")
    assert build_input_fingerprint(path) != original


def test_build_input_fingerprint_includes_raw_hidden_shard_sizes(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    metadata_path = data_dir / "metadata.json"
    metadata_path.write_text('{"format": "torch_shard"}\n', encoding="utf-8")
    shard_path = data_dir / "shard_000000.pt"
    shard_path.write_bytes(b"abc")
    (data_dir / "manifest.jsonl").write_text(
        '{"path": "shard_000000.pt", "num_samples": 1}\n', encoding="utf-8"
    )

    fingerprint = build_input_fingerprint(data_dir)
    assert fingerprint["format"] == "standalone_raw_hidden"
    assert fingerprint["shards"]["shard_000000.pt"]["size_bytes"] == 3

    metadata_path.write_text('{"format": "other"}\n', encoding="utf-8")
    assert build_input_fingerprint(data_dir) != fingerprint

    metadata_path.write_text('{"format": "torch_shard"}\n', encoding="utf-8")
    shard_path.write_bytes(b"abcdef")
    assert build_input_fingerprint(data_dir) != fingerprint


def test_parse_bool_setting_handles_strings_and_numbers() -> None:
    assert parse_bool_setting(True, default=False) is True
    assert parse_bool_setting("false", default=True) is False
    assert parse_bool_setting("true", default=False) is True
    assert parse_bool_setting("0", default=True) is False
    assert parse_bool_setting("on", default=False) is True
    assert parse_bool_setting("", default=True) is True
    assert parse_bool_setting(None, default=True) is True
    with pytest.raises(ValueError, match="boolean setting"):
        parse_bool_setting("nope", default=False)


@pytest.mark.parametrize("algorithm", ["DFLASH", "DSPARK", "EAGLE3"])
@pytest.mark.parametrize("store", ["tq", "ray_reference"])
def test_dspine_defaults_preserve_preexisting_streaming_recipe(algorithm, store):
    from omegaconf import OmegaConf
    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    config = OmegaConf.load(
        Path(__file__).parents[2] / "verl_speco/config/speco_base.yaml"
    )
    training = config.actor_rollout_ref.rollout.drafter.training
    training.feature_store.type = store
    without_dspine = {
        key: value for key, value in training.items() if not key.startswith("dspine_")
    }
    assert _standalone_recipe(training, None, algorithm=algorithm) == _standalone_recipe(
        without_dspine, None, algorithm=algorithm
    )


def test_pre_dspine_checkpoint_resumes_with_same_training_settings(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _load_resume_across_ranks,
        _standalone_recipe_across_ranks,
    )

    training = {
        "lr": 0.001,
        "dflash_num_anchors": 97,
        "feature_store": {"type": "tq"},
    }
    saved = _standalone_recipe_across_ranks(training, None, 1, algorithm="DFLASH")
    # Fingerprint produced by bad93cf86 for the fixed DFlash configuration above.
    assert saved["sha256"] == (
        "e5d93cf481563eba6b3ed315415831c01a30228f7908aa4fb520fa5f4beaa86e"
    )
    source = tmp_path / "samples.jsonl"
    source.write_text("{}\n")
    checkpoint = tmp_path / "draft_step_1"
    save_standalone_resume(
        checkpoint,
        [0],
        optimizer_step=1,
        input_path=source,
        training_plan={"algorithm": "DFLASH", "recipe": saved},
    )
    training.update(dspine_schedule_steps=None, dspine_projection_chunk_size=32)
    actual = _standalone_recipe_across_ranks(training, None, 1, algorithm="DFLASH")
    consumed, _ = _load_resume_across_ranks(
        checkpoint, source, {"algorithm": "DFLASH", "recipe": actual}, 1
    )
    assert consumed == {0}
    training["lr"] *= 2
    changed = _standalone_recipe_across_ranks(training, None, 1, algorithm="DFLASH")
    with pytest.raises(ValueError, match="training plan changed"):
        _load_resume_across_ranks(
            checkpoint, source, {"algorithm": "DFLASH", "recipe": changed}, 1
        )


def test_dspine_resume_binds_target_weights_without_relying_on_paths(tmp_path):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe, _validate_resume_training_plan

    def plan(path):
        cfg = {"transfer_queue": {"expected_feature": {"target_model_path": str(path)}}}
        return {"recipe": _standalone_recipe(cfg, str(path), algorithm="DSPINE")}

    root = tmp_path / "mount"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"target-a")
    metadata = {"optimizer_step": 1, "training_plan": plan(root)}
    root = root.rename(tmp_path / "new-mount")
    _validate_resume_training_plan(metadata, plan(root))
    (root / "model.safetensors").write_bytes(b"target-b")
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(metadata, plan(root))
    with pytest.raises(ValueError, match="dspine_allow_legacy_features"):
        _standalone_recipe({"dspine_allow_legacy_features": "false"}, str(root), algorithm="DSPINE")


def test_dspine_rechecks_shared_digest_after_shard_replacement(tmp_path):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe
    from verl_speco.trainer.target_feature_replay import (
        dspine_local_target_identity, dspine_target_content_sha256,
    )

    (tmp_path / "config.json").write_text("{}")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"old")
    identity = dspine_local_target_identity(tmp_path)
    previous = dspine_target_content_sha256(tmp_path)
    replacement = tmp_path / "new"
    replacement.write_bytes(b"new")
    replacement.replace(weights)
    recipe = _standalone_recipe(
        {}, str(tmp_path), algorithm="DSPINE", shared_target=(identity or "", previous)
    )
    current = recipe["settings"]["target_model_cache_sha256"]
    assert current == dspine_target_content_sha256(tmp_path) != previous


def _dspine_shared_target_worker(rank, port, paths, results):
    from unittest.mock import patch

    from verl_speco.trainer import target_feature_replay as replay
    from verl_speco.trainer.draft_training_loop import _standalone_recipe_across_ranks

    def recipe(path):
        return _standalone_recipe_across_ranks({}, path, 2, algorithm="DSPINE")["sha256"]

    original = replay.dspine_target_content_sha256
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        with patch.object(replay, "dspine_target_content_sha256", wraps=original) as read:
            digest = recipe(paths[0])
            shared_reads = read.call_count
            read.reset_mock()
            with pytest.raises(ValueError, match="recipe differs or failed"):
                recipe(paths[rank])
            local_reads = read.call_count
        with patch.object(replay, "dspine_target_content_sha256", side_effect=OSError("read failed")):
            with pytest.raises(ValueError, match="read failed"):
                recipe(paths[0])
        results.put((rank, digest, shared_reads, local_reads))


def test_dspine_shared_target_hashed_once_and_different_files_checked(tmp_path):
    from verl_speco.trainer.target_feature_replay import dspine_local_target_identity

    paths = [tmp_path / "first", tmp_path / "second"]
    for i, path in enumerate(paths):
        path.mkdir()
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(bytes([i]))
    shared = dspine_local_target_identity(paths[0]) is not None
    rows = _run_two_rank(_dspine_shared_target_worker, list(map(str, paths)))
    assert rows[0][1] == rows[1][1]
    assert [row[2] for row in rows] == ([1, 0] if shared else [1, 1])
    assert [row[3] for row in rows] == [1, 1]


def test_dspine_default_anchor_chunk_preserves_existing_recipe():
    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    def recipe(**training):
        return _standalone_recipe(training, None, algorithm="DSPINE")["sha256"]

    assert recipe() == recipe(dspine_anchor_chunk=None)
    assert recipe() != recipe(dspine_anchor_chunk=0)
    assert recipe(dspine_anchor_chunk=8) != recipe(dspine_anchor_chunk=0)


def test_dspine_file_resume_schedule_and_optimizer_step(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _load_resume_across_ranks,
        _validate_resume_step_across_ranks,
    )

    def plan(limit, horizon):
        cfg = {
            "max_steps": limit,
            "dspine_schedule_steps": horizon,
            "feature_store": {"type": "vllm_safetensors"},
        }
        return {
            "algorithm": "DSPINE",
            "recipe": _standalone_recipe(cfg, None, algorithm="DSPINE"),
        }

    assert plan(100, None) == plan(200, 100)
    assert plan(100, None) != plan(200, None)
    source = tmp_path / "manifest.jsonl"
    source.write_text("{}\n")
    ckpt = tmp_path / "draft_step_1"
    loader = {"batch_size": 2}
    save_standalone_resume(
        ckpt,
        [],
        optimizer_step=1,
        input_path=source,
        training_plan=plan(1, 100),
        loader_config=loader,
        data_progress={"epoch": 0, "batch_index": 2, "read_errors_exact": True},
    )
    _, sidecar = _load_resume_across_ranks(
        ckpt,
        source,
        plan(2, 100),
        1,
        feature_store_type="vllm_safetensors",
        file_loader_config=loader,
    )
    _validate_resume_step_across_ranks(sidecar, 1, 1, require_sidecar=False)
    assert sidecar["data_progress"]["batch_index"] == 2
    with pytest.raises(ValueError, match="training plan changed"):
        _load_resume_across_ranks(
            ckpt,
            source,
            plan(2, 200),
            1,
            feature_store_type="vllm_safetensors",
            file_loader_config=loader,
        )
    with pytest.raises(ValueError, match="restored optimizer step"):
        _validate_resume_step_across_ranks(sidecar, 2, 1, require_sidecar=False)
    with pytest.raises(ValueError, match="loader configuration changed"):
        _load_resume_across_ranks(
            ckpt,
            source,
            plan(2, 100),
            1,
            feature_store_type="vllm_safetensors",
            file_loader_config={"batch_size": 4},
        )


@pytest.mark.parametrize("store", ["tq", "ray_reference", "vllm_safetensors"])
def test_resume_requires_loader_only_for_file_stores(tmp_path, store):
    from verl_speco.trainer.draft_training_loop import _load_resume_across_ranks

    streaming = store in {"tq", "ray_reference"}
    with pytest.raises(ValueError, match="file_loader_config"):
        _load_resume_across_ranks(
            tmp_path,
            None,
            {},
            1,
            feature_store_type=store,
            file_loader_config={} if streaming else None,
        )
    # An empty dictionary is still a supplied loader, and a fresh run has no sidecar.
    assert _load_resume_across_ranks(
        tmp_path,
        None,
        {},
        1,
        feature_store_type=store,
        file_loader_config=None if streaming else {},
    ) == (set(), None)


def test_preexisting_file_resume_keeps_cursor_contract(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _load_resume_across_ranks,
        _standalone_loader_config,
    )

    source = tmp_path / "data.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    ckpt = tmp_path / "checkpoint"
    store = "vllm_safetensors"
    loader = _standalone_loader_config({}, {}, world_size=1, feature_store_type=store)
    save_standalone_resume(
        ckpt,
        [],
        optimizer_step=3,
        input_path=source,
        training_plan={"algorithm": "DFLASH", "recipe": {"lr": 0.01}},
        data_progress={"epoch": 0, "batch_index": 2, "read_errors_exact": True},
        loader_config=loader,
    )
    plan = {"algorithm": "DFLASH", "recipe": {"lr": 0.01}}
    _, metadata = _load_resume_across_ranks(
        ckpt, source, plan, 1, feature_store_type=store, file_loader_config=loader
    )
    assert metadata["data_progress"]["batch_index"] == 2
    with pytest.raises(ValueError, match="training plan changed"):
        _load_resume_across_ranks(
            ckpt, source, {**plan, "recipe": {"lr": 0.02}}, 1,
            feature_store_type=store, file_loader_config=loader,
        )
    with pytest.raises(ValueError, match="loader configuration changed"):
        _load_resume_across_ranks(
            ckpt,
            source,
            plan,
            1,
            feature_store_type=store,
            file_loader_config={**loader, "batch_size": 8},
        )


def _resume_sidecar_worker(rank, port, root, store, cases, results):
    from verl_speco.trainer.draft_training_loop import (
        _load_resume_across_ranks,
        _resolve_input_fingerprint,
        _validate_resume_step_across_ranks,
    )

    source = root / "data.jsonl"
    outcomes = {}
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        for case in cases:
            checkpoint = root / "ok"
            if case == "missing" or (
                rank == 1 and case in {"invalid", "inexact", "absent_one"}
            ):
                checkpoint = root / case
            kwargs = {}
            if store == "vllm_safetensors":
                kwargs["file_loader_config"] = {
                    "batch_size": 4 if rank == 1 and case == "loader" else 2
                }
                kwargs["input_fingerprint"] = _resolve_input_fingerprint(
                    str(source), rank=rank
                )
            try:
                consumed, metadata = _load_resume_across_ranks(
                    checkpoint,
                    source,
                    {"world_size": 2},
                    2,
                    feature_store_type=store,
                    **kwargs,
                )
                _validate_resume_step_across_ranks(
                    metadata, 1, 2, require_sidecar=store in {"tq", "ray_reference"}
                )
            except ValueError as exc:
                outcomes[case] = str(exc)
            else:
                outcomes[case] = (
                    sorted(consumed),
                    (metadata or {}).get("data_progress"),
                )
    results.put((rank, outcomes))


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is unavailable"
)
@pytest.mark.parametrize("store", ["tq", "ray_reference", "vllm_safetensors"])
def test_two_rank_resume_sidecar(tmp_path, store):
    source = tmp_path / "data.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    (tmp_path / "invalid").mkdir()
    (tmp_path / "invalid" / "standalone_resume.json").write_text("{", encoding="utf-8")
    file_store = store == "vllm_safetensors"
    progress = {"epoch": 0, "batch_index": 2, "read_errors_exact": True}
    for name in ("ok", "inexact") if file_store else ("ok",):
        save_standalone_resume(
            tmp_path / name,
            [] if file_store else [0, 3],
            optimizer_step=1,
            input_path=source,
            training_plan={"world_size": 2},
            loader_config={"batch_size": 2} if file_store else None,
            data_progress={**progress, "read_errors_exact": name == "ok"}
            if file_store
            else None,
        )
    expected = {
        "missing": ([], None) if file_store else "has no standalone_resume.json",
        "invalid": "JSONDecodeError",
    }
    if file_store:
        expected.update(
            absent_one="has_sidecar",
            loader="loader configuration changed",
            inexact="resume cursor is not exact",
        )
    # A final good load verifies both ranks can still enter the next collective.
    expected["ok"] = ([], progress) if file_store else ([0, 3], None)
    outputs = _run_two_rank(_resume_sidecar_worker, tmp_path, store, list(expected))
    assert outputs[0][1] == outputs[1][1]
    for case, value in expected.items():
        result = outputs[0][1][case]
        if isinstance(value, str):
            assert "differs or failed across ranks" in result
            assert value in result
        else:
            assert result == value


def test_prepared_epoch_recipe_ignores_unused_producer_preprocessing():
    from verl_speco.trainer.standalone_resume import producer_data_recipe

    first = {"_prepared_epoch_identity": "same-plan", "max_sequence_length": 8192,
             "max_feature_length": 512, "min_supervised_tokens": 2}
    second = {**first, "max_sequence_length": 1, "max_feature_length": 0,
              "min_supervised_tokens": 999}
    assert producer_data_recipe(first) == producer_data_recipe(second)
    assert producer_data_recipe(first) != producer_data_recipe({**first, "_prepared_epoch_identity": "other-plan"})


@pytest.mark.parametrize("saved_version", [1, 2])
def test_epoch_resume_accepts_changed_unused_settings_and_migrates_old_recipe(saved_version):
    from verl_speco.standalone_tq_producer import _assert_resume_shuffle_alignment
    from verl_speco.trainer.standalone_resume import producer_data_recipe

    current = producer_data_recipe({"_prepared_epoch_identity": "plan", "max_sequence_length": 1})
    saved = producer_data_recipe({"max_sequence_length": 8192}) if saved_version == 1 else current
    metadata = {"training_plan": {"epoch_pipeline_identity": "plan"},
                "producer_shuffle": {"shuffle": False, "shuffle_seed": 42, "data_recipe": saved}}
    _assert_resume_shuffle_alignment(metadata, shuffle=False, shuffle_seed=42,
                                    consumed_sequence_nos={0}, data_recipe=current)
    metadata["training_plan"]["epoch_pipeline_identity"] = "changed"
    with pytest.raises(ValueError, match="different dataset or schedule"):
        _assert_resume_shuffle_alignment(metadata, shuffle=False, shuffle_seed=42,
                                        consumed_sequence_nos={0}, data_recipe=current)


def test_epoch_checkpoint_integrity_retention_and_corrupted_latest_rollback(tmp_path):
    from verl_speco.trainer.checkpoint import (
        retire_standalone_checkpoints, resolve_verified_standalone_checkpoint,
        standalone_retention_resume_identity, verify_standalone_checkpoint_integrity,
    )
    source = tmp_path / "data.jsonl"
    source.write_text("sample\n")
    root = tmp_path / "checkpoints"
    run_id = "e" * 32
    paths = [_sealed_checkpoint(root, epoch * 4, run_id, input_path=source, epoch=epoch)
             for epoch in (1, 2, 3)]
    assert all(verify_standalone_checkpoint_integrity(path) for path in paths)
    consumed, resume = load_standalone_resume(paths[1])
    assert resume["optimizer_step"] == 8 and consumed == set(range(8))
    assert standalone_retention_resume_identity(root, paths[2], optimizer_step=12) == run_id
    assert retire_standalone_checkpoints(root, current_step=12, current_path=paths[2],
        keep_last=2) == [str(paths[0])]
    (paths[2] / "metadata.json").write_text("broken")
    assert resolve_verified_standalone_checkpoint(paths[2]) == str(paths[1])


def test_epoch_async_writer_captures_named_path_and_step_mode_is_unchanged(tmp_path):
    import ast
    import os
    from types import SimpleNamespace
    from typing import Any
    source = Path(__file__).resolve().parents[2] / "verl_speco/trainer/base_trainer.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                  and node.name == "_save_checkpoint_async")
    namespace = {"os": os, "Any": Any}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    trainer = SimpleNamespace(checkpoint_dir=str(tmp_path), _standalone_checkpoint_epoch=2,
        _save_pretrained_checkpoint_async=lambda path, step, manifest, **kw: (path, step))
    assert namespace["_save_checkpoint_async"](trainer, 12, {}) == (str(tmp_path / "epoch2"), 12)
    trainer._standalone_checkpoint_epoch = None
    assert namespace["_save_checkpoint_async"](trainer, 12, {}) == (str(tmp_path / "draft_step_12"), 12)


def test_resume_eagle3_equivalent_ttt_length():
    import hashlib
    import json
    from verl_speco.trainer.draft_training_loop import _standalone_recipe, _validate_resume_training_plan

    def plan(value):
        return {"algorithm": "EAGLE3", "recipe": _standalone_recipe(
            {"ttt_length": value}, None, algorithm="EAGLE3")}

    assert plan("2") == plan(2) == plan("02")
    legacy = plan(2)
    recipe = legacy["recipe"]
    recipe["settings"]["ttt_length"] = "2"
    encoded = json.dumps(recipe["settings"], sort_keys=True, separators=(",", ":")).encode()
    recipe["sha256"] = hashlib.sha256(encoded).hexdigest()
    saved = {"optimizer_step": 1, "training_plan": legacy}
    _validate_resume_training_plan(saved, plan(2))
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(saved, plan(3))
    recipe["sha256"] = "invalid"
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(saved, plan(2))
