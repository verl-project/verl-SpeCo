# Copyright 2026 The verl-SpeCo contributors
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
"""DSpine file-store regression with two or four DDP ranks and unequal chunk counts.

Run manually from the checkout (no weights or network needed):
python tests/integration/test_dspine_dual_resume.py --backend gloo
--out /tmp/dspine-check. Use --backend hccl on two visible Ascend devices
or add --world-size 4 for four workers, each with its own Ascend device.
The fast pytest cases cover device selection, the fixture and comparison guards.
"""

import argparse
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
from contextlib import closing, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 743
ROWS_PER_RANK = 5  # Step two ends strictly inside an epoch.
WIDTHS = (128, 64, 128, 64)
CHUNK = 64
GAS = 2
TERMS = ("dspine/base_loss", "dspine/alignment_loss", "dspine/refinement_loss")


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _supervision(index, world_size):
    # VllmSafetensorsFeatureStore stores one sample per shard. File loading
    # shuffles before splitting the key list into contiguous rank slices.
    order = list(range(ROWS_PER_RANK * world_size))
    random.Random(SEED).shuffle(order)
    return WIDTHS[order.index(index) // ROWS_PER_RANK] + 1


def _inputs(root, world_size):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel
    from verl_speco.models.dspine.checkpoint import dspine_runtime_state
    from verl_speco.trainer.feature_store import (
        DraftReplaySample,
        VllmSafetensorsFeatureStore,
    )
    from verl_speco.trainer.target_feature_replay import (
        FeatureContract,
        dspine_target_content_sha256,
        dspine_target_fingerprint,
        feature_from_vllm_payload,
    )

    torch.manual_seed(SEED)
    dims = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=512,
    )
    target = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=5, **dims)).eval()
    target.save_pretrained(root / "target")
    config = DSpineConfig(
        num_hidden_layers=2,
        num_target_layers=5,
        block_size=4,
        **dims,
        dflash_config={
            "draft_block_causal": True,
            "selected_prefix_feature_writes": True,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_terminal": False,
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_code_bridge": {"code_size": 32, "rank": 16, "eps": 1e-6},
            "selected_prefix_last_write_refine": {
                "kind": "exact_sender",
                "head_topk": 16,
                "weight": 1.0,
            },
            "selected_prefix_feature_teacher_schedule": {
                "kind": "block_bernoulli",
                "hold_fraction": 0.2,
                "zero_fraction": 0.8,
                "peak_probability": 0.5,
            },
            "selected_prefix_feature_teacher_layers": [1, 2],
            "selected_prefix_feature_gt_training": True,
            "target_layer_ids": [1, 3],
            "mask_token_id": 127,
        },
    )
    draft = DSpineDraftModel(config)
    with torch.no_grad():
        bridge = draft.selected_prefix_bridge
        bridge.codebook.copy_(torch.nn.functional.normalize(torch.randn_like(bridge.codebook), dim=-1))
        bridge.feature_write_weights.normal_(std=0.2)
    draft.save_pretrained(root / "initial", state_dict=dspine_runtime_state(draft.state_dict()))
    contract = FeatureContract(
        "DSPINE",
        [1, 3],
        "dflash_aux_plus_last",
        torch.bfloat16,
        str(root / "target"),
        None,
        "tiny-qwen3",
        target_config_sha256=dspine_target_fingerprint(root / "target"),
        target_model_cache_sha256=dspine_target_content_sha256(root / "target"),
        target_num_hidden_layers=5,
        vllm_aux_hidden_state_layer_ids=[2, 4],
    )

    # Capture the last residual *before* the target's final normalization.
    residuals = []

    def capture(_module, _args, output):
        residuals.append(output[0] if isinstance(output, tuple) else output)

    with (
        closing(VllmSafetensorsFeatureStore(root / "features")) as store,
        target.model.layers[-1].register_forward_hook(capture),
        torch.no_grad(),
    ):
        for index in range(ROWS_PER_RANK * world_size):
            n = _supervision(index, world_size)
            ids = torch.randint(0, 127, (n + 7 + index,))
            pos = torch.arange(len(ids))
            request = DraftReplaySample(
                input_ids=ids,
                loss_mask=(pos >= len(ids) - n).float(),
                attention_mask=torch.ones_like(ids),
                position_ids=pos,
                feature_positions=pos,
                draft_position_ids=pos,
                algorithm="DSPINE",
                metadata={"sample_id": str(index)},
            )
            states = target.model(ids[None], output_hidden_states=True, use_cache=False).hidden_states
            hidden = torch.stack([states[2][0], states[4][0], residuals.pop()[0]], dim=1)
            store.write_many(
                [
                    feature_from_vllm_payload(
                        {"token_ids": ids, "hidden_states": hidden},
                        request,
                        contract,
                        final_norm=target.model.norm,
                    )
                ]
            )


def _config(root, phase, world_size):
    from hydra import compose, initialize_config_dir

    draft = "actor_rollout_ref.rollout.drafter"
    train = f"{draft}.training"
    model = root / ("restart/draft_step_1" if phase == "resume" else "initial")
    output = root / ("continuous" if phase == "continuous" else "restart")
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "verl_speco/config")):
        return compose(
            config_name="draft_trainer",
            overrides=[
                f"speco.draft_training.nproc_per_node={world_size}",
                "trainer.logger=[]",
                f"actor_rollout_ref.model.path={root / 'target'}",
                f"{draft}.model_path={model}",
                f"{draft}.checkpoint_path={output}",
                f"{draft}.speculative_algorithm=DSPINE",
                f"{train}.strategy=ddp",
                f"{train}.ddp_find_unused_parameters=true",
                f"{train}.dflash_block_size=4",
                f"{train}.dflash_num_anchors={max(WIDTHS)}",
                f"{train}.dspine_anchor_chunk={CHUNK}",
                f"{train}.dspine_schedule_steps=100",
                f"{train}.seed={SEED}",
                f"{train}.deterministic_step_rng=true",
                f"{train}.gradient_accumulation_steps={GAS}",
                f"{train}.batch_size_per_gpu=1",
                f"{train}.lr=0.0001",
                f"{train}.max_steps={1 if phase == 'prefix' else 2}",
                f"{train}.save_interval_steps=1",
                f"{train}.feature_store.type=vllm_safetensors",
                f"{train}.feature_store.path={root / 'features'}",
                f"{train}.feature_store.shuffle=true",
                f"{train}.feature_store.on_error=raise",
                f"{train}.feature_store.strict_token_alignment=strict",
            ],
        )


def _worker_device(backend):
    if backend != "gloo":
        return nullcontext()

    import torch
    from unittest.mock import patch

    # Pin only this test subprocess before SpeCo imports and caches verl's
    # device helpers. Keep the real process group, DDP and trainer unchanged.
    return patch.multiple(
        "verl.utils.device",
        get_device_name=lambda: "cpu",
        get_torch_device=lambda: torch.cpu,
        get_device_id=lambda: 0,
    )


def _worker(root, backend, phase, world_size):
    import torch

    rank = int(os.environ["RANK"])
    if backend == "hccl":
        import torch_npu

        torch_npu.npu.set_device(rank)
    from verl_speco.backends import dspine_trainer_backend as model
    from verl_speco.trainer import draft_training_loop as loop

    torch.manual_seed(SEED)
    widths, groups, updates = [], [], []
    prepare, mask, metrics = (
        model.prepare_blocks,
        model.causal_block_visibility,
        loop._standalone_step_metrics,
    )

    def observe_blocks(*args, **kwargs):
        blocks = prepare(*args, **kwargs)
        _require(blocks.keep.shape == (1, WIDTHS[rank]), f"Wrong batch/anchor shape {blocks.keep.shape}")
        widths.append(int(blocks.keep.sum().item()))
        return blocks

    def observe_groups(anchors, *args, **kwargs):
        groups.append(anchors.shape[1])
        return mask(anchors, *args, **kwargs)

    def observe_update(trainer, *args, **kwargs):
        values = metrics(trainer, *args, **kwargs)
        _require(
            isinstance(trainer.model, torch.nn.parallel.DistributedDataParallel),
            "DDP required",
        )
        _require(torch.distributed.get_backend() == backend, "Unexpected process group")
        _require(torch.distributed.get_world_size() == world_size, "Unexpected process group size")
        device = trainer.runtime_device
        _require(
            device.type == ("npu" if backend == "hccl" else "cpu"),
            f"Unexpected device {device}",
        )
        if backend == "hccl":
            _require(torch.npu.current_device() == rank, "Unexpected NPU assignment")
        updates.append(
            dict(
                step=int(trainer.optimizer_steps_total),
                loss=float(values["dspine/loss"]),
                device=str(device),
                anchors=widths.copy(),
                groups=groups.copy(),
                components={k: float(values[k]) for k in TERMS},
            )
        )
        widths.clear()
        groups.clear()
        return values

    model.prepare_blocks = observe_blocks
    model.causal_block_visibility = observe_groups
    loop._standalone_step_metrics = observe_update
    result = loop.run_standalone_draft_training(_config(root, phase, world_size))
    _require((result["rank"], result["world_size"]) == (rank, world_size), "Invalid rank topology")
    _require(
        result["initial_optimizer_step"] == int(phase == "resume"),
        "Wrong resume source",
    )
    _require(
        result["optimizer_steps_total"] == (1 if phase == "prefix" else 2),
        "Wrong step count",
    )
    (root / f"{phase}-{rank}.json").write_text(json.dumps(updates, allow_nan=False))


def _check_updates(direct, restarted, rank):
    expected = WIDTHS[rank]
    for path in (direct, restarted):
        _require([u["step"] for u in path] == [1, 2], "Expected optimizer steps 1 and 2")
        for update in path:
            # Each microbatch is prepared twice, for CE statistics and for training.
            _require(
                update["anchors"] == [expected] * (GAS * 2),
                f"Rank {rank} anchors: {update}",
            )
            _require(
                len(update["groups"]) >= GAS * 2 * (expected // CHUNK) and set(update["groups"]) == {CHUNK},
                f"Rank {rank} chunks: {update}",
            )
            _require(math.isfinite(update["loss"]), f"Rank {rank} nonfinite loss")
            terms = update["components"]
            _require(
                set(terms) == set(TERMS)
                and all(math.isfinite(v) for v in terms.values())
                and math.isclose(sum(terms.values()), update["loss"], rel_tol=2e-6, abs_tol=1e-7),
                f"Rank {rank} invalid objective breakdown: {update}",
            )
    for left, right in zip(direct, restarted, strict=True):
        _require(
            math.isclose(left["loss"], right["loss"], rel_tol=1e-6, abs_tol=1e-7)
            and all(
                math.isclose(left["components"][k], right["components"][k], rel_tol=1e-6, abs_tol=1e-7)
                for k in TERMS
            ),
            f"Rank {rank} loss mismatch: {left} vs {right}",
        )


def _adam_slots(path):
    """Read the tiny checkpoint independently of the trainer's resume adapter."""
    from io import BytesIO

    import torch
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    with BytesIO() as buffer:
        dcp_to_torch_save(path / "optimizer", buffer)
        buffer.seek(0)
        optimizer = torch.load(buffer, map_location="cpu", weights_only=True)["optimizer"]
    slots = optimizer.get("state", {})
    steps = {float(slot["step"]) for slot in slots.values()}
    _require(steps == {2.0}, f"{path}: expected AdamW step 2, got {steps}")
    for key, slot in slots.items():
        for name in ("exp_avg", "exp_avg_sq"):
            _require(
                name in slot and torch.isfinite(slot[name]).all().item(),
                f"{path}: invalid AdamW {name} for parameter {key}",
            )
    return set(slots)


def _compare(root, backend, world_size):
    import torch
    from safetensors.torch import load_file
    from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel
    from verl_speco.models.dspine.checkpoint import (
        export_dspine_checkpoint,
        load_dspine_checkpoint,
    )

    ranks = []
    for rank in range(world_size):
        direct, prefix, resumed = [
            json.loads((root / f"{phase}-{rank}.json").read_text())
            for phase in ("continuous", "prefix", "resume")
        ]
        _require(len(prefix) == len(resumed) == 1, "Expected a single resumed update")
        _check_updates(direct, prefix + resumed, rank)
        ranks.append(dict(rank=rank, continuous=direct[-1], resumed=resumed[-1]))
    paths = [root / run / "draft_step_2" for run in ("continuous", "restart")]
    sidecars = [json.loads((p / "standalone_resume.json").read_text()) for p in paths]
    cursors = [s["data_progress"] for s in sidecars]
    _require(cursors[0] == cursors[1] and cursors[0]["batch_index"] == 4, "Wrong data cursor")
    _require(all(s["optimizer_step"] == 2 for s in sidecars), "Wrong saved optimizer step")
    direct_slots, resumed_slots = map(_adam_slots, paths)
    _require(direct_slots == resumed_slots, "AdamW parameter IDs differ after resume")
    weights = []
    for path in paths:
        exported = path.parent / "bf16"
        export_dspine_checkpoint(path, exported)
        fresh = DSpineDraftModel(DSpineConfig.from_pretrained(exported))
        load_dspine_checkpoint(fresh, exported)
        weights.append(load_file(exported / "model.safetensors"))
    left, right = weights
    initial = load_file(root / "initial/model.safetensors")
    _require(left and left.keys() == right.keys() == initial.keys(), "Exported tensor keys differ")
    _require(
        all(t.dtype == torch.bfloat16 for t in left.values() if t.is_floating_point()),
        "Expected BF16 floating-point export",
    )
    _require(
        any(not torch.equal(t, initial[k].to(t.dtype)) for k, t in left.items() if t.is_floating_point()),
        "No trainable tensor changed after two updates",
    )
    changed = {
        k: float((left[k].float() - right[k].float()).abs().max())
        for k in left
        if not torch.equal(left[k], right[k]) or left[k].dtype != right[k].dtype
    }
    if changed:
        raise AssertionError(f"BF16 export mismatch: {changed}")
    summary = dict(
        status="ok",
        backend=backend,
        world_size=world_size,
        batch_per_rank=1,
        accumulation=GAS,
        chunk=CHUNK,
        optimizer_step=2,
        adam_step=2,
        adam_slots=len(direct_slots),
        batch_index=4,
        ranks=ranks,
        tensors=len(left),
        different_tensors=len(changed),
        max_abs_diff=max(changed.values(), default=0.0),
    )
    name = "dual" if world_size == 2 else "quad"
    scratch = root / f"{name}.json.tmp"
    scratch.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    scratch.replace(root / f"{name}.json")
    widths = "/".join(map(str, WIDTHS[:world_size]))
    print(
        f"{name.upper()}_OK backend={backend} anchors={widths} chunk={CHUNK} GAS={GAS} step=2 cursor=4 "
        f"adam_step=2 adam_slots={len(direct_slots)} "
        f"continuous_loss={ranks[0]['continuous']['loss']:.8f} "
        f"resumed_loss={ranks[0]['resumed']['loss']:.8f} "
        f"equal_tensors={len(left)}/{len(left)} max_abs_diff=0",
        flush=True,
    )


def _launch(root, backend, phase, timeout, world_size):
    port = os.environ.get("MASTER_PORT")
    if not port:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
    print(f"{phase}: launching {world_size} {backend} workers on port {port}", flush=True)
    children = []
    deadline = time.monotonic() + timeout
    try:
        for rank in range(world_size):
            env = dict(
                os.environ,
                WORLD_SIZE=str(world_size),
                LOCAL_WORLD_SIZE=str(world_size),
                RANK=str(rank),
                LOCAL_RANK=str(rank),
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=port,
            )
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "--backend",
                        backend,
                        "--world-size",
                        str(world_size),
                        "--out",
                        str(root),
                        "--phase",
                        phase,
                    ],
                    cwd=ROOT,
                    env=env,
                )
            )
        while True:
            codes = [child.poll() for child in children]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"{phase} workers failed: {codes}")
            if all(code == 0 for code in codes):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{phase} workers exceeded {timeout}s")
            time.sleep(0.5)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gloo", "hccl"], required=True)
    parser.add_argument("--world-size", type=int, choices=(2, 4), default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=420, help="Seconds per phase")
    parser.add_argument("--phase", choices=["continuous", "prefix", "resume"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    sys.path.insert(0, str(ROOT))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.backend == "gloo":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    root = args.out.resolve()
    if args.phase:
        with _worker_device(args.backend):
            _worker(root, args.backend, args.phase, args.world_size)
        return

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    root.mkdir(exist_ok=True, parents=True)
    if any(p.name != "run.log" for p in root.iterdir()):
        parser.error("Use a fresh output directory")
    _inputs(root, args.world_size)
    for phase in ("continuous", "prefix", "resume"):
        _launch(root, args.backend, phase, args.timeout, args.world_size)
    _compare(root, args.backend, args.world_size)


def test_gloo_pins_cpu_even_when_verl_detects_npu(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    device = pytest.importorskip("verl.utils.device")
    monkeypatch.setattr(device, "get_device_name", lambda: "npu")
    with _worker_device("gloo"):
        assert device.get_device_name() == "cpu"
        assert device.get_torch_device() is torch.cpu
        assert device.get_device_id() == 0
    with _worker_device("hccl"):
        assert device.get_device_name() == "npu"


def test_shuffled_anchor_widths():
    import pytest

    torch = pytest.importorskip("torch")
    from verl_speco.backends.dspine_objective import prepare_blocks

    for world_size in (2, 4):
        order = list(range(ROWS_PER_RANK * world_size))
        random.Random(SEED).shuffle(order)
        for rank, expected in enumerate(WIDTHS[:world_size]):
            start = rank * ROWS_PER_RANK
            for index in order[start : start + ROWS_PER_RANK]:
                ids = torch.zeros((1, _supervision(index, world_size)), dtype=torch.long)
                mask = torch.ones_like(ids)
                blocks = prepare_blocks(ids, mask, mask, max(WIDTHS), 4, 127)
                assert blocks.keep.sum().item() == expected


def test_resume_evidence_mismatch():
    import pytest

    terms = dict(zip(TERMS, (0.1, 0.5, 0.4), strict=True))
    both = [dict(step=s, loss=1.0, anchors=[128] * 4, groups=[64] * 8, components=terms) for s in (1, 2)]
    _check_updates(both, both, 0)
    for key, value in [
        ("anchors", [64] * 4),
        ("step", 1),
        ("loss", 1.1),
        ("loss", float("nan")),
        ("components", {}),
        ("components", {**terms, TERMS[0]: 0.2}),
    ]:
        with pytest.raises(AssertionError):
            _check_updates(both, [both[0], {**both[1], key: value}], 0)


if __name__ == "__main__":
    main()
