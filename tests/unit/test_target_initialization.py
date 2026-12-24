# SPDX-License-Identifier: Apache-2.0
"""Cold-start inheritance, isolation and real CPU/Gloo training checks."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from standalone_test_utils import collect_gloo_workers, gloo_process_group
from test_cotrain_drafter_initialization import configuration
from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.factory import build_trainer_backend
from verl_speco.backends.target_init import initialize_from_target


def make_config(tmp_path, algorithm="DSPARK", sharded=False):
    cfg = configuration(tmp_path, algorithm)
    path = Path(cfg.actor_rollout_ref.model.path)
    torch.manual_seed(17)
    teacher = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=8,
            vocab_size=64,
            max_position_embeddings=128,
        )
    )
    teacher.save_pretrained(path, max_shard_size="8KB" if sharded else "5GB")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.target_init = {
        "enabled": True,
        "modules": ["attention"],
        "layer_map": "top",
    }
    training.update(
        {
            "lr": 1e-3,
            "optimizer": "adamw",
            "lr_scheduler_type": "constant",
            f"{algorithm.lower()}_block_size": 2,
            f"{algorithm.lower()}_num_anchors": 2,
            "dspark_markov_rank": 4,
            "dspark_distribution_loss_impl": "eager",
        }
    )
    return cfg, teacher


def build(cfg):
    actor = cfg.actor_rollout_ref
    backend = build_trainer_backend(
        actor, Qwen3Config.from_pretrained(actor.model.path)
    )
    return backend, backend.build_draft_model()


@pytest.fixture(autouse=True)
def cpu_probe(monkeypatch):
    # Only the engine capability probe is replaced. Loading and math are real.
    monkeypatch.setattr(
        DFlashTrainerBackend, "_check_draft_runtime", lambda *args: None
    )


@pytest.mark.parametrize("algorithm", ["DSPARK", "DFLASH"])
@pytest.mark.parametrize("sharded", [False, True])
def test_copy_and_checkpoint_precedence(tmp_path, algorithm, sharded):
    cfg, teacher = make_config(tmp_path, algorithm, sharded)
    torch.manual_seed(12)
    _, draft = build(cfg)
    manifest = draft.config.target_init_manifest
    assert manifest["layer_map"] == [7]
    assert len(manifest["tensors"]) == 6
    for name, value in draft.layers[0].self_attn.named_parameters():
        expected = teacher.model.layers[7].self_attn.state_dict()[name]
        assert torch.equal(value, expected)
        assert value.data_ptr() != expected.data_ptr()
    cfg.actor_rollout_ref.rollout.drafter.training.target_init.enabled = False
    torch.manual_seed(12)
    _, random_draft = build(cfg)
    for name, value in draft.state_dict().items():
        if ".self_attn." not in name:
            assert torch.equal(value, random_draft.state_dict()[name]), name
    with torch.no_grad():
        draft.layers[0].self_attn.q_proj.weight.add_(1)
    output = tmp_path / "draft"
    draft.save_pretrained(output)
    cfg.actor_rollout_ref.rollout.drafter.model_path = str(output)
    cfg.actor_rollout_ref.rollout.drafter.training.target_init = {
        "enabled": True,
        "layer_map": [999],
        "modules": ["attention"],
    }
    _, reloaded = build(cfg)
    for key, value in draft.state_dict().items():
        assert torch.equal(value, reloaded.state_dict()[key]), key
    assert reloaded.config.target_init_manifest == manifest


@pytest.mark.parametrize("groups", [["qo"], ["kv"], ["attention", "layer_norm", "mlp"]])
def test_selected_modules_and_dtype(tmp_path, groups):
    cfg, teacher = make_config(tmp_path)
    cfg.actor_rollout_ref.rollout.drafter.training.target_init.enabled = False
    _, draft = build(cfg)
    draft = draft.to(torch.bfloat16)
    before = {key: value.clone() for key, value in draft.state_dict().items()}
    rng = torch.random.get_rng_state().clone()
    report = initialize_from_target(
        draft,
        teacher.config,
        cfg.actor_rollout_ref.model.path,
        {"enabled": True, "modules": groups, "layer_map": [6]},
    )
    selected = {row["destination"] for row in report["tensors"]}
    assert selected
    for name, value in draft.state_dict().items():
        if name in selected:
            source = name.replace("layers.0.", "model.layers.6.")
            assert torch.equal(value, teacher.state_dict()[source].to(value.dtype))
        else:
            assert torch.equal(value, before[name]), name
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "fault", ["missing", "shape", "map", "heads", "rope", "module", "lr"]
)
def test_preflight_is_atomic(tmp_path, fault):
    cfg, teacher = make_config(tmp_path)
    cfg.actor_rollout_ref.rollout.drafter.training.target_init.enabled = False
    _, draft = build(cfg)
    before = {key: value.clone() for key, value in draft.state_dict().items()}
    options = {"enabled": True}
    if fault in {"missing", "shape"}:
        state = teacher.state_dict()
        key = "model.layers.7.self_attn.k_proj.weight"
        if fault == "missing":
            del state[key]
        else:
            state[key] = state[key][:1].clone()
        save_file(state, Path(cfg.actor_rollout_ref.model.path) / "model.safetensors")
    elif fault == "map":
        options["layer_map"] = [99]
    elif fault == "heads":
        teacher.config.num_key_value_heads = 1
    elif fault == "rope":
        teacher.config.rope_parameters["rope_type"] = "yarn"
    elif fault == "module":
        options["modules"] = ["oops"]
    else:
        options["lr_scale"] = -0.1
    with pytest.raises(ValueError, match="target_init"):
        initialize_from_target(
            draft, teacher.config, cfg.actor_rollout_ref.model.path, options
        )
    for key, value in draft.state_dict().items():
        assert torch.equal(value, before[key]), key


def digest(model):
    result = hashlib.sha256()
    for value in model.state_dict().values():
        result.update(value.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


@pytest.mark.parametrize("mapping", [[4, 7], [7, 7], [7, 4], [7]])
def test_multi_layer_mapping(tmp_path, mapping):
    cfg, teacher = make_config(tmp_path)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.dspark_num_hidden_layers = 2
    training.target_init.layer_map = mapping
    if mapping != [4, 7]:
        with pytest.raises(ValueError, match="layer_map"):
            build(cfg)
    else:
        _, draft = build(cfg)
        for i, source in enumerate(mapping):
            for name, value in draft.layers[i].self_attn.named_parameters():
                assert torch.equal(
                    value, teacher.model.layers[source].self_attn.state_dict()[name]
                )


@pytest.mark.parametrize("algorithm", ["DFLASH", "DSPARK"])
def test_coordinator_materializes_inherited_weights(tmp_path, algorithm):
    from verl_speco.trainer.drafter_initialization import prepare_initial_drafter

    cfg, teacher = make_config(tmp_path, algorithm)
    path = Path(prepare_initial_drafter(cfg))
    _, reloaded = build(cfg)
    for name, value in reloaded.layers[0].self_attn.named_parameters():
        assert torch.equal(value, teacher.model.layers[7].self_attn.state_dict()[name])
    assert prepare_initial_drafter(cfg) == str(path)
    assert len(list(path.parent.iterdir())) == 1


def test_disabled_and_invalid_checkpoint_path(tmp_path):
    cfg, teacher = make_config(tmp_path)
    cfg.actor_rollout_ref.rollout.drafter.training.target_init.enabled = False
    _, draft = build(cfg)
    # A disabled feature must not need any source files.
    assert (
        initialize_from_target(
            draft, teacher.config, tmp_path / "missing", {"enabled": False}
        )
        is None
    )
    cfg.actor_rollout_ref.rollout.drafter.training.target_init.enabled = True
    cfg.actor_rollout_ref.rollout.drafter.model_path = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="model_path=null"):
        build(cfg)


def inputs(teacher, ids):
    with torch.no_grad():
        out = teacher(ids, output_hidden_states=True, use_cache=False)
    return dict(
        input_ids=ids,
        hidden_states_list=[out.hidden_states[i + 1] for i in (1, 6)],
        target_last_hidden_states=out.hidden_states[-1],
        loss_mask=torch.ones_like(ids, dtype=torch.float32),
        lm_head_weight=teacher.lm_head.weight.detach(),
    )


def update(model, optimizer, batch, seed, bf16):
    torch.manual_seed(seed)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        loss = model(**batch)[0]
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    optimizer.step()
    return float(loss.detach())


def gloo_worker(rank, port, results, raw_cfg, bf16, directory):
    from test_cotrain_gloo_lifecycle import _optimizer_trainer
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    torch.set_num_threads(1)
    cfg = OmegaConf.create(raw_cfg)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=120):
        with patch.object(
            DFlashTrainerBackend, "_check_draft_runtime", lambda *args: None
        ):
            torch.manual_seed(23)
            backend, initial = build(cfg)
            initial_sha = digest(initial)
            checksums = [None, None]
            dist.all_gather_object(checksums, initial_sha)
            assert checksums[0] == checksums[1]
            model = torch.nn.parallel.DistributedDataParallel(backend.build_model()[0])
            teacher = Qwen3ForCausalLM.from_pretrained(
                cfg.actor_rollout_ref.model.path
            ).eval()
            teacher.requires_grad_(False)
            teacher_sha = digest(teacher)
            batch = inputs(teacher, (torch.arange(12)[None] + rank * 7 + 1) % 63)
            batches = [None, None]
            dist.all_gather_object(batches, batch)
            training = cfg.actor_rollout_ref.rollout.drafter.training
            optimizer = backend.setup_optimizer(model, training)
            scheduler = backend.setup_scheduler(optimizer, training)
            reference = deepcopy(model.module)
            reference_optimizer = backend.setup_optimizer(reference, training)
            reference_scheduler = backend.setup_scheduler(reference_optimizer, training)
            reference_optimizer.zero_grad(set_to_none=True)
            for r, source in enumerate(batches):
                torch.manual_seed(100 + r)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    (reference(**source)[0] / 2).backward()
            reference_optimizer.step()
            reference_scheduler.step()
            losses = [update(model, optimizer, batch, 100 + rank, bf16)]
            scheduler.step()
            for key, value in model.module.state_dict().items():
                torch.testing.assert_close(
                    value, reference.state_dict()[key], atol=1e-6, rtol=1e-5
                )
            for step in range(1, 5):
                losses.append(
                    update(model, optimizer, batch, 100 + rank + step * 2, bf16)
                )
                scheduler.step()
            saved_sha = digest(model.module)
            dist.all_gather_object(checksums, saved_sha)
            assert checksums[0] == checksums[1]
            checkpoint = Path(directory) / "resume.pt"
            dcp_path = Path(directory) / "optimizer_dcp"
            harness = _optimizer_trainer(model, optimizer, dist.group.WORLD, rank)
            harness._get_sp_world_size = lambda: 1
            harness.lr_scheduler = scheduler
            manifest = DrafterBaseTrainer._save_optimizer_checkpoint(harness, str(dcp_path))
            if rank == 0:
                (dcp_path / "metadata.json").write_text(
                    json.dumps({"step": 5, "complete": True, "optimizer": manifest})
                )
                torch.save(
                    {
                        "model": model.module.state_dict(),
                    },
                    checkpoint,
                )
                model.module.draft_model.save_pretrained(Path(directory) / "draft")
            dist.barrier()
            state = torch.load(checkpoint, weights_only=True)
            restored = backend.build_model()[0]
            restored.load_state_dict(state["model"])
            restored = torch.nn.parallel.DistributedDataParallel(restored)
            restored_optimizer = backend.setup_optimizer(restored, training)
            assert not restored_optimizer.state
            restored_harness = _optimizer_trainer(
                restored, restored_optimizer, dist.group.WORLD, rank
            )
            restored_harness._get_sp_world_size = lambda: 1
            restored_state = DrafterBaseTrainer._load_optimizer_checkpoint(
                restored_harness, str(dcp_path), {"optimizer": manifest}
            )
            restored_scheduler = backend.setup_scheduler(restored_optimizer, training)
            restored_scheduler.load_state_dict(restored_state["lr_scheduler"])
            for group, lr in zip(
                restored_optimizer.param_groups,
                restored_scheduler.get_last_lr(),
                strict=True,
            ):
                group["lr"] = lr
            losses.append(update(model, optimizer, batch, 500 + rank, bf16))
            scheduler.step()
            update(restored, restored_optimizer, batch, 500 + rank, bf16)
            restored_scheduler.step()
            assert scheduler.get_last_lr() == restored_scheduler.get_last_lr()
            scale = training.target_init.get("lr_scale", 1.0)
            if scale != 1:
                assert len(optimizer.param_groups) == 2
                assert optimizer.param_groups[1]["lr"] == pytest.approx(
                    optimizer.param_groups[0]["lr"] * scale
                )
            assert digest(model.module) == digest(restored.module)
            for key, value in optimizer.state_dict()["state"].items():
                for name, tensor in value.items():
                    assert torch.equal(
                        tensor, restored_optimizer.state_dict()["state"][key][name]
                    )
            cfg.actor_rollout_ref.rollout.drafter.model_path = str(
                Path(directory) / "draft"
            )
            _, loaded = build(cfg)
            for key, value in loaded.state_dict().items():
                assert torch.equal(value, state["model"]["draft_model." + key])
            assert digest(teacher) == teacher_sha
            assert saved_sha != digest(model.module)
            assert all(parameter.grad is None for parameter in teacher.parameters())
            dist.all_gather_object(checksums, digest(model.module))
            assert checksums[0] == checksums[1]
            results.put(
                (
                    rank,
                    {
                        "initial_sha256": initial_sha,
                        "final_sha256": checksums[0],
                        "losses": losses,
                        "resume_equal": True,
                        "ddp_reference_equal": True,
                        "learning_rates": scheduler.get_last_lr(),
                        "lr_scale": scale,
                        "production_dcp_resume": True,
                    },
                )
            )


@pytest.mark.parametrize("algorithm", ["DSPARK", "DFLASH"])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("lr_scale", [1.0, 0.1])
def test_target_init_two_rank_gloo(tmp_path, algorithm, bf16, lr_scale):
    cfg, _ = make_config(tmp_path, algorithm)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.target_init.lr_scale = lr_scale
    training.lr_scheduler_type = "global_cosine"
    training.lr_warmup_steps = 2
    training.lr_decay_steps = 10
    rows = collect_gloo_workers(
        gloo_worker,
        lambda r, p, q: (
            r,
            p,
            q,
            OmegaConf.to_container(cfg, resolve=True),
            bf16,
            str(tmp_path),
        ),
        timeout=180,
        join_timeout=20,
    )
    assert len({row[1]["initial_sha256"] for row in rows}) == 1
    (tmp_path / "target_init_gloo_result.json").write_text(
        json.dumps(
            {
                "algorithm": algorithm,
                "bf16_autocast": bf16,
                "world_size": 2,
                "rows": rows,
                "engine": "native_cpu_model",
                "steps_before_resume": 5,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
