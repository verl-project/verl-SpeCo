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
"""Exercise the overrides used by the DSpine GRPO recipe."""

from pathlib import Path
import runpy

import pytest

from verl_speco.dspine_config import validate_dspine_grpo

omegaconf = pytest.importorskip("omegaconf")
OmegaConf = omegaconf.OmegaConf
ROOT = Path(__file__).resolve().parents[2]
RECIPE = runpy.run_path(str(ROOT / "examples/dspine/grpo.py"))
DRAFT = "actor_rollout_ref.rollout.drafter"


def arguments(arm, steps=20):
    return RECIPE["arguments"](
        arm,
        steps=steps,
        model="/qwen",
        draft="/dflash" if arm == "dflash" else "/dspine",
        train="/data/train.parquet",
        test="/data/test.parquet",
        output="/output/" + arm,
    )


def config(arm, steps=20):
    common, specific = arguments(arm, steps)
    cfg = OmegaConf.load(ROOT / "verl_speco/config/speco_base.yaml")
    return OmegaConf.merge(
        cfg, OmegaConf.from_dotlist([a.lstrip("+") for a in common + specific])
    )


@pytest.mark.parametrize("steps", [2, 100])
def test_online_schedule_independent_of_rl_horizon(steps):
    cfg = config("cotrain", steps)
    validate_dspine_grpo(cfg)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    assert cfg.trainer.total_training_steps == steps
    assert training.step == 1
    assert training.dspine_schedule_steps == 200
    assert cfg.trainer.resume_mode == "disable"
    assert training.resume_trainer_state_from_checkpoint is False
    base = OmegaConf.load(ROOT / "verl_speco/config/speco_base.yaml")
    assert (
        base.actor_rollout_ref.rollout.drafter.training.resume_trainer_state_from_checkpoint
        is True
    )


def test_same_sampling_and_actor_budget():
    for arm in ("target", "fixed", "cotrain", "dflash"):
        shared, _ = arguments(arm)
        assert shared == arguments("target")[0]
        cfg = config(arm)
        r = cfg.actor_rollout_ref.rollout
        assert cfg.data.train_batch_size == 32 and r.n == 4
        assert cfg.trainer.total_training_steps == 20
        assert cfg.trainer.n_gpus_per_node == 4 and r.tensor_model_parallel_size == 1
        assert (
            cfg.data.max_prompt_length == 1024 and cfg.data.max_response_length == 4096
        )
        if arm == "cotrain":
            assert r.drafter.training.dspine_schedule_steps == 200
            assert not r.drafter.training.dspine_bridge_only
        assert r.drafter.enable == (arm != "target")
        assert r.drafter.enable_drafter_training == (arm in ("cotrain", "dflash"))
        if arm in ("fixed", "cotrain"):
            validate_dspine_grpo(cfg)
            assert r.drafter.model_path == "/dspine"
        if arm == "dflash":
            assert r.drafter.speculative_algorithm == "DFLASH"
            assert not r.drafter.training.dspine_bridge_only


@pytest.mark.parametrize("anchors,chunk", [(2, None), (8, 0), (32, 32), (64, None)])
def test_single_forward_anchor_counts(anchors, chunk):
    cfg = config("cotrain")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.dflash_num_anchors = anchors
    training.dspine_anchor_chunk = chunk
    validate_dspine_grpo(cfg)


@pytest.mark.parametrize("batch,updates,interval", [(1, 1, 1), (4, 20, 1), (4, 20, 5)])
def test_train_only_on_current_collection_step(batch, updates, interval):
    cfg = config("cotrain")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.batch_size_per_gpu = batch
    training.step = updates
    training.collect_interval_steps = training.training_interval_steps = interval
    validate_dspine_grpo(cfg)
    training.collect_interval_steps += 1
    with pytest.raises(ValueError, match="collect_interval_steps"):
        validate_dspine_grpo(cfg)


@pytest.mark.parametrize(
    "key,value",
    [
        ("trainer.use_v1", True),
        ("trainer.nnodes", 2),
        ("trainer.nnodes", True),
        ("speco.runtime.weight_update_mode", "native"),
        ("speco.runtime.weight_update_mode", "auto"),
        ("actor_rollout_ref.rollout.tensor_model_parallel_size", 2),
        ("actor_rollout_ref.rollout.enforce_eager", False),
        (f"{DRAFT}.training.dspine_bridge_only", True),
        (f"{DRAFT}.training.hidden_state_window_tokens_per_sample", 0),
        (f"{DRAFT}.training.hidden_state_window_tokens_per_sample", True),
        (f"{DRAFT}.training.hidden_state_window_tokens_per_sample", 1.5),
        (f"{DRAFT}.training.dflash_num_anchors", 0),
        (f"{DRAFT}.training.dflash_num_anchors", True),
        (f"{DRAFT}.training.dflash_num_anchors", 1.0),
        (f"{DRAFT}.training.dspine_anchor_chunk", False),
        (f"{DRAFT}.training.dspine_anchor_chunk", 1),
        (f"{DRAFT}.training.dspine_anchor_chunk", -1),
        (f"{DRAFT}.training.fsdp_shard_size", 1),
        (f"{DRAFT}.training.batch_size_per_gpu", 0),
        (f"{DRAFT}.training.step", 0),
        (f"{DRAFT}.training.collect_interval_steps", True),
        (f"{DRAFT}.training.training_interval_steps", True),
        (f"{DRAFT}.training.training_interval_steps", 0),
        (f"{DRAFT}.training.publish_interval_steps", 5),
        (f"{DRAFT}.training.step", True),
        (f"{DRAFT}.training.step", 1.0),
        (f"{DRAFT}.training.publish_async", 0),
        (f"{DRAFT}.training.batch_size_per_gpu", 1.0),
        (f"{DRAFT}.training.dflash_block_size", 16.0),
        (f"{DRAFT}.training.gradient_accumulation_steps", True),
        (f"{DRAFT}.training.dspine_schedule_steps", None),
        (f"{DRAFT}.training.dspine_schedule_steps", 0),
        (f"{DRAFT}.training.dspine_schedule_steps", True),
        (f"{DRAFT}.training.dspine_schedule_steps", 2.5),
        (f"{DRAFT}.training.gradient_accumulation_steps", 2),
        (f"{DRAFT}.training.adaptive_schedule.enable", True),
        (f"{DRAFT}.training.publish_param_name_patterns", ["bridge"]),
        (f"{DRAFT}.training.publish_dtype", "fp32"),
        (f"{DRAFT}.training.dflash_loss_mode", "restricted_ce"),
        ("algorithm.adv_estimator", "gae"),
        ("actor_rollout_ref.model.lora.rank", 4),
        ("actor_rollout_ref.actor.strategy", "fsdp"),
        ("actor_rollout_ref.rollout.name", "sglang"),
        (f"{DRAFT}.training.publish_async", True),
        (f"{DRAFT}.training.collect_hidden_states_from_old_logprob", False),
        (f"{DRAFT}.training.scheduler.execution.strategy", "rollout_idle_worker"),
        (f"{DRAFT}.training.draft_update_flush_before", False),
        (f"{DRAFT}.training.target_lm_head_row_restricted_sync", True),
        (f"{DRAFT}.training.use_data_buffer", True),
        (f"{DRAFT}.training.drafter_opd.enable", True),
        (f"{DRAFT}.training.publish_trainable_only_export", True),
    ],
)
def test_reject_incompatible_run_before_ray(key, value):
    cfg = config("cotrain")
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match="DSpine"):
        validate_dspine_grpo(cfg)


@pytest.mark.parametrize(
    "path",
    [
        "actor_rollout_ref",
        "actor_rollout_ref.rollout",
        DRAFT,
        f"{DRAFT}.rollout",
        "trainer",
        "algorithm",
        "actor_rollout_ref.model",
        "actor_rollout_ref.actor",
        "speco.runtime",
        f"{DRAFT}.training",
    ],
)
def test_missing_section_reports_full_path(path):
    cfg = config("cotrain")
    parent, _, key = path.rpartition(".")
    section = OmegaConf.select(cfg, parent) if parent else cfg
    del section[key]
    with pytest.raises(ValueError, match="DSpine requires") as exc:
        validate_dspine_grpo(cfg)
    assert path in str(exc.value)


@pytest.mark.parametrize("invalid", [None, "???", 1, []])
def test_invalid_drafter_section_reports_full_path(invalid):
    cfg = config("cotrain")
    cfg.actor_rollout_ref.rollout.drafter = invalid
    with pytest.raises(ValueError, match="DSpine requires") as exc:
        validate_dspine_grpo(cfg)
    assert DRAFT in str(exc.value)


def test_missing_drafter_in_plain_dict():
    with pytest.raises(ValueError, match="DSpine requires") as exc:
        validate_dspine_grpo({"actor_rollout_ref": {"rollout": {}}})
    assert DRAFT in str(exc.value)


def test_fixed_does_not_require_training_but_rejects_v1_only():
    cfg = config("fixed")
    del cfg.actor_rollout_ref.rollout.drafter.training
    del cfg.actor_rollout_ref.actor
    validate_dspine_grpo(cfg)
    with pytest.raises(ValueError, match="legacy"):
        validate_dspine_grpo(cfg, v1_only=True)


@pytest.mark.parametrize("arm", ["fixed", "cotrain"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("actor_rollout_ref.rollout.tensor_model_parallel_size", True),
        ("actor_rollout_ref.rollout.enforce_eager", "false"),
        ("actor_rollout_ref.model.lora_rank", 4),
        (f"{DRAFT}.enable_drafter_training", 0),
        (f"{DRAFT}.rollout.spec_verify_tokens", 15.0),
        (f"{DRAFT}.rollout.spec_steps", 2),
    ],
)
def test_both_paths_reject_incompatible_rollout(arm, key, value):
    cfg = config(arm)
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match="DSpine"):
        validate_dspine_grpo(cfg)


def test_long_context_cli_dry_run(monkeypatch, capsys):
    import shlex
    import sys

    args = [
        "grpo.py",
        "cotrain",
        "--model",
        "/actor",
        "--draft",
        "/draft",
        "--train",
        "/train",
        "--test",
        "/test",
        "--output",
        "/out",
        "--steps",
        "100",
        "--prompt-length",
        "512",
        "--response-length",
        "8192",
        "--dry-run",
    ]
    monkeypatch.setattr(sys, "argv", args)
    RECIPE["main"]()
    command = shlex.split(capsys.readouterr().out)
    assert "data.max_prompt_length=512" in command
    assert "data.max_response_length=8192" in command
    assert "actor_rollout_ref.rollout.max_model_len=8704" in command
    assert "actor_rollout_ref.rollout.max_num_batched_tokens=8704" in command
    assert "trainer.total_training_steps=100" in command


@pytest.mark.parametrize(
    "profile,steps,window,anchors,interval",
    [
        ("smoke128", 2, 128, 8, 1),
        ("smoke512", 2, 512, 32, 1),
        ("long", 100, 512, 32, 5),
        ("week20-smoke128", 2, 128, 8, 1),
        ("week20-smoke512", 2, 512, 32, 1),
        ("week20", 20, 512, 32, 5),
    ],
)
def test_long_profiles_match_controls(profile, steps, window, anchors, interval):
    shared = None
    for arm in ("cotrain", "fixed", "target"):
        common, extra = RECIPE["arguments"](
            arm,
            profile=profile,
            model="actor",
            draft="draft",
            train="train",
            test="test",
            output=arm,
        )
        if shared is not None:
            assert shared == common
        shared = common
        overrides = [arg.lstrip("+") for arg in common + extra]
        assert len({arg.split("=", 1)[0] for arg in overrides}) == len(overrides)
        cfg = OmegaConf.merge(
            OmegaConf.load(ROOT / "verl_speco/config/speco_base.yaml"),
            OmegaConf.from_dotlist(overrides),
        )
        actor = cfg.actor_rollout_ref.actor
        rollout = cfg.actor_rollout_ref.rollout
        assert (cfg.data.train_batch_size, rollout.n) == (
            32,
            5,
        )
        assert (
            cfg.data.max_prompt_length,
            cfg.data.max_response_length,
            rollout.max_model_len,
        ) == (512, 8192, 8704)
        assert actor.optim.lr == 1e-6 and actor.ppo_mini_batch_size == 16
        assert actor.use_kl_loss and actor.kl_loss_coef == 0.001
        assert cfg.trainer.total_training_steps == steps
        assert (cfg.trainer.save_freq, cfg.trainer.test_freq) == {
            100: (20, 20),
            20: (20, 5),
            2: (-1, -1),
        }[steps]
        assert not cfg.trainer.val_before_train
        assert rollout.val_kwargs.n == 1 and not rollout.val_kwargs.do_sample
        assert rollout.val_kwargs.temperature == 0.0
        if arm != "target":
            validate_dspine_grpo(cfg)
        assert rollout.drafter.enable_drafter_training == (arm == "cotrain")
        if arm == "cotrain":
            t = rollout.drafter.training
            assert t.lr == 1e-5 and t.lr_warmup_steps == 0
            assert t.dflash_num_anchors == anchors and t.dspine_anchor_chunk == 0
            assert (
                t.dflash_max_window
                == t.hidden_state_window_tokens_per_sample
                == t.hidden_state_window_min_rows
                == window
            )
            assert t.training_interval_steps == t.collect_interval_steps == interval
            assert t.step == 20 and t.batch_size_per_gpu == 4
            assert t.dspine_schedule_steps == (
                80 if profile.startswith("week20") else 400
            )
            assert not t.publish_async and not t.use_data_buffer


@pytest.mark.parametrize(
    "conflict",
    [
        {"steps": 20},
        {"prompts": 64},
        {"samples": 4},
        {"prompt_length": 1024},
        {"response_length": 4096},
    ],
)
def test_reject_conflicting_long_budget(conflict):
    with pytest.raises(ValueError, match="Conflicting budget"):
        RECIPE["arguments"](
            "cotrain",
            profile="long",
            model="actor",
            draft="draft",
            train="train",
            test="test",
            output="output",
            **conflict,
        )
