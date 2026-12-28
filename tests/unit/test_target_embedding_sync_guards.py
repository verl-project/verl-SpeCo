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
"""Focused unit tests for basic Target-to-Drafter embedding synchronization."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from verl_speco.integration.rollout_publish import export_actor_embedding_weight
from verl_speco.specopd_config import validate_specopd_config
from verl_speco.trainer.base_trainer import DrafterBaseTrainer
from verl_speco.trainer.scheduler.drafter_runtime_state import DrafterRuntimeState
from verl_speco.trainer.scheduler.execution_strategy import (
    RolloutIdleWorkerExecutionStrategy,
    SyncExecutionStrategy,
)
from verl_speco.trainer.scheduler.schedule_types import (
    DrafterExecutionStrategy,
    TrainingPlan,
)
from verl_speco.trainer.scheduler.training_outcome import TrainingOutcome
from verl_speco.trainer.scheduler.worker_executor import CallbackDrafterWorkerExecutor
from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
from verl_speco.trainer.target_embedding_sync import (
    TargetEmbeddingSyncConfig,
    _find_embedding_fsdp1_wrapper,
    actor_uses_lora,
    aggregate_embedding_sync_metrics,
    apply_target_embedding_weight,
    extract_actor_embedding_weight,
    parse_target_embedding_sync_config,
    plan_embedding_sync,
    requires_coordinated_embedding_apply,
    validate_sft_target_embedding_sync_config,
    validate_target_embedding_sync_actor_compatibility,
)
from verl_speco.utils.embedding_keys import (
    has_synced_target_embedding_metadata,
    initialize_draft_embeddings,
    is_speco_drafter_checkpoint_metadata,
    loaded_embedding_from_loading_info,
    resolve_checkpoint_embedding_policy,
    should_preserve_checkpoint_embedding,
)
from verl_speco.workers.speco_worker import SpecoWorker


class _ToyDrafter(nn.Module):
    def __init__(self, vocab: int = 8, dim: int = 4, *, with_d2t: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.embed_tokens.weight.requires_grad_(False)
        self.proj = nn.Linear(dim, dim, bias=False)
        if with_d2t:
            self.register_buffer("d2t", torch.zeros(vocab, dtype=torch.long))
            self.register_buffer("t2d", torch.zeros(vocab, dtype=torch.bool))


def test_config_planning_and_compatibility_guards():
    default = parse_target_embedding_sync_config({})
    assert default == TargetEmbeddingSyncConfig(enabled=False, interval=1)
    assert not default.should_sync(1)

    cfg = parse_target_embedding_sync_config(
        {"sync_target_embeddings": True, "sync_target_embeddings_interval": 3}
    )
    assert cfg.should_sync(None)
    assert not cfg.should_sync(0)
    assert not cfg.should_sync(2)
    assert cfg.should_sync(3)

    with pytest.raises(ValueError, match="sync_target_embeddings must be bool"):
        parse_target_embedding_sync_config({"sync_target_embeddings": "true"})
    with pytest.raises(ValueError, match="sync_target_embeddings_interval"):
        parse_target_embedding_sync_config({"sync_target_embeddings_interval": 0})
    with pytest.raises(ValueError, match="sync_target_embeddings_interval"):
        parse_target_embedding_sync_config({"sync_target_embeddings_interval": True})

    # Planning gates: disabled / frozen / not_launched / duplicate / interval / ready
    assert plan_embedding_sync(default, global_step=1).reason == "disabled"
    assert (
        plan_embedding_sync(cfg, global_step=3, drafter_frozen=True).reason == "frozen"
    )
    assert (
        plan_embedding_sync(cfg, global_step=3, launch=False).reason == "not_launched"
    )
    assert (
        plan_embedding_sync(cfg, global_step=3, last_synced_step=3).reason
        == "duplicate_step"
    )
    assert plan_embedding_sync(cfg, global_step=2).reason == "interval_gated"
    ready = plan_embedding_sync(cfg, global_step=3)
    assert ready.should_run and ready.reason == "ready"

    # LoRA detection (flat FSDP + nested Megatron model.lora.*, rejecting bool/empty)
    assert actor_uses_lora({"model": {"lora_rank": 8}})
    assert actor_uses_lora({"actor_rollout_ref": {"model": {"lora_rank": "16"}}})
    assert actor_uses_lora({"model": {"lora_adapter_path": "/tmp/adapter"}})
    assert actor_uses_lora({"model": {"lora": {"rank": 8}}})
    assert actor_uses_lora({"actor_rollout_ref": {"model": {"lora": {"rank": "16"}}}})
    assert actor_uses_lora(
        {"actor_rollout_ref": {"model": {"lora": {"rank": 8, "merge": False}}}}
    )
    assert actor_uses_lora(
        {"actor_rollout_ref": {"model": {"lora": {"lora_rank": 4}}}}
    )
    assert actor_uses_lora(
        {"actor_rollout_ref": {"model": {"lora": {"adapter_path": "/tmp/adapter"}}}}
    )
    assert not actor_uses_lora({"model": {"lora_rank": False}})
    assert not actor_uses_lora({"model": {"lora": {"rank": 0}}})
    assert not actor_uses_lora({"model": {"lora": {"rank": False}}})
    assert not actor_uses_lora({"model": {"lora": {"adapter_path": "   "}}})
    assert not actor_uses_lora({"model": {"lora": None}})

    def _base_cfg(**overrides):
        base = {
            "trainer": {"use_v1": False},
            "actor_rollout_ref": {
                "model": {"lora_rank": 0, "lora_adapter_path": None},
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "sample_last_n_steps": 0,
                            "scheduler": {"execution": {"strategy": "sync"}},
                        }
                    }
                },
            },
        }
        return OmegaConf.merge(OmegaConf.create(base), OmegaConf.create(overrides))

    validate_target_embedding_sync_actor_compatibility(_base_cfg())

    with pytest.raises(ValueError, match="LoRA"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(actor_rollout_ref={"model": {"lora_rank": 8}})
        )
    with pytest.raises(ValueError, match="LoRA"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={"model": {"lora": {"rank": 8, "merge": False}}}
            )
        )
    with pytest.raises(ValueError, match="DSpark history replay"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {
                        "drafter": {
                            "speculative_algorithm": "DSPARK",
                            "training": {
                                "mode": "online",
                                "use_data_buffer": True,
                                "collect_hidden_states_from_old_logprob": True,
                                "sample_last_n_steps": 2,
                            },
                        }
                    }
                }
            )
        )
    with pytest.raises(ValueError, match="rollout_idle_worker"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {
                        "drafter": {
                            "training": {
                                "scheduler": {
                                    "execution": {"strategy": "rollout_idle_worker"}
                                }
                            }
                        }
                    }
                }
            )
        )
    # Legacy execution_strategy alias + offline mode + vLLM replay + string parameter_sync_step
    legacy_bubble_cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "execution_strategy": "rollout_idle_worker",
                        }
                    }
                }
            }
        }
    )
    with pytest.raises(ValueError, match="rollout_idle_worker"):
        validate_target_embedding_sync_actor_compatibility(legacy_bubble_cfg)
    with pytest.raises(ValueError, match="mode='online'"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {"drafter": {"training": {"mode": "offline"}}}
                }
            )
        )
    with pytest.raises(ValueError, match="multi-version vLLM rollout replay"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {
                        "drafter": {
                            "training": {
                                "collect_hidden_states_from_vllm": True,
                                "use_data_buffer": True,
                            }
                        }
                    }
                }
            )
        )
    # P1-03: SGLang / old-logprob / rollout / allow_cross_step_hidden multi-version replay
    for bad_training in (
        {
            "collect_hidden_states_from_sgl": True,
            "use_data_buffer": True,
            "sample_last_n_steps": 2,
        },
        {
            "collect_hidden_states_from_sgl": True,
            "use_data_buffer": True,
            "sample_last_n_steps": 2.0,
        },
        {
            "collect_hidden_states_from_old_logprob": True,
            "use_data_buffer": True,
            "sample_last_n_steps": 1,
        },
        {"allow_cross_step_hidden": True},
        {"collect_hidden_states_from_rollout": True},
    ):
        with pytest.raises(ValueError, match="sync_target_embeddings"):
            validate_target_embedding_sync_actor_compatibility(
                _base_cfg(
                    actor_rollout_ref={
                        "rollout": {
                            "drafter": {
                                "speculative_algorithm": "DFLASH",
                                "training": bad_training,
                            }
                        }
                    }
                )
            )
    # Omitting sample_last_n_steps with use_data_buffer=True defaults to 2 -> rejected
    omitted_last_n_cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DFLASH",
                        "training": {
                            "sync_target_embeddings": True,
                            "collect_hidden_states_from_sgl": True,
                            "use_data_buffer": True,
                        },
                    }
                }
            }
        }
    )
    with pytest.raises(ValueError, match="multi-step buffered replay"):
        validate_target_embedding_sync_actor_compatibility(omitted_last_n_cfg)
    # Explicit sample_last_n_steps=0 with SGLang buffer (single-step sync) is allowed
    validate_target_embedding_sync_actor_compatibility(
        _base_cfg(
            actor_rollout_ref={
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DFLASH",
                        "training": {
                            "collect_hidden_states_from_sgl": True,
                            "use_data_buffer": True,
                            "sample_last_n_steps": 0,
                        },
                    }
                }
            }
        )
    )
    # P1-09: SFT co-training rejects sync_target_embeddings=True across all entry points
    with pytest.raises(ValueError, match="SFT"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(speco={"mode": "sft"})
        )
    with pytest.raises(ValueError, match="SFT"):
        validate_sft_target_embedding_sync_config(_base_cfg())
    from verl_speco.trainer.speco_sft_trainer import SpecoRaySFTRayTrainer

    with pytest.raises(ValueError, match="SFT"):
        SpecoRaySFTRayTrainer(config=_base_cfg())

    # P1-10: V1 async modes and float/string/invalid parameter_sync_step rejected
    with pytest.raises(ValueError, match="V1 async"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                trainer={"use_v1": True, "v1": {"trainer_mode": "separate_async"}}
            )
        )
    for bad_sync_step in ("2", 2.0, "2.0", 1.5, True, "bad"):
        with pytest.raises(ValueError, match="parameter_sync_step"):
            validate_target_embedding_sync_actor_compatibility(
                _base_cfg(
                    trainer={
                        "use_v1": True,
                        "v1": {
                            "trainer_mode": "sync",
                            "sync": {"parameter_sync_step": bad_sync_step},
                        },
                    }
                )
            )
    # V1 entry-point validator rejects both int 2 and float 2.0 fail-fast
    from verl_speco.trainer.v1.training_config import validate_v1_training_config

    for bad_v1_step in (2, 2.0):
        v1_bad_cfg = OmegaConf.create(
            {
                "trainer": {
                    "use_v1": True,
                    "v1": {
                        "trainer_mode": "sync",
                        "sync": {"parameter_sync_step": bad_v1_step},
                    },
                },
                "algorithm": {"rollout_correction": {"bypass_mode": False}},
                "actor_rollout_ref": {
                    "model": {"lora_rank": 0, "lora_adapter_path": None},
                    "rollout": {
                        "name": "vllm",
                        "drafter": {
                            "enable": True,
                            "enable_drafter_training": True,
                            "training": {
                                "sync_target_embeddings": True,
                                "collect_hidden_states_from_old_logprob": True,
                                "collect_hidden_states_from_sgl": False,
                            },
                        },
                    },
                },
            }
        )
        with pytest.raises(ValueError, match="parameter_sync_step"):
            validate_v1_training_config(v1_bad_cfg)
    # SpecOPD rejects sync_target_embeddings=True
    specopd_cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"lora_rank": 0, "lora_adapter_path": None},
                "rollout": {
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "speculative_algorithm": "DSPARK",
                        "training": {
                            "specopd": {"enable": True},
                            "sync_target_embeddings": True,
                            "target_lm_head_row_restricted_sync": False,
                            "collect_hidden_states_from_sgl": False,
                            "collect_hidden_states_from_old_logprob": False,
                        },
                    }
                },
            }
        }
    )
    with pytest.raises(ValueError, match="sync_target_embeddings"):
        validate_specopd_config(specopd_cfg)


def test_disabled_default_is_strict_zero_overhead_noop(monkeypatch):
    parse_calls = 0
    actor_calls = 0
    worker_calls = 0
    orig_parse = parse_target_embedding_sync_config

    def counted_parse(cfg):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(cfg)

    monkeypatch.setattr(
        "verl_speco.trainer.target_embedding_sync.parse_target_embedding_sync_config",
        counted_parse,
    )

    driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    driver.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"drafter": {"training": {"sync_target_embeddings": False}}}
            }
        }
    )
    driver.global_steps = 1
    driver._speco_drafter_training_config = (
        lambda: driver.config.actor_rollout_ref.rollout.drafter.training
    )

    def fail_actor(_name):
        nonlocal actor_calls
        actor_calls += 1
        raise AssertionError("actor export must not be called when disabled")

    def fail_worker(*_a, **_kw):
        nonlocal worker_calls
        worker_calls += 1
        raise AssertionError("worker RPC must not be called when disabled")

    driver._speco_actor_rollout_method = fail_actor
    driver.speco_sync_target_embeddings_weight = fail_worker

    for _ in range(5):
        assert driver._speco_target_embedding_sync_enabled() is False
        assert driver._speco_sync_target_embeddings_weight() == {}

    assert parse_calls == 1
    assert actor_calls == 0
    assert worker_calls == 0

    # Trainer-side apply is also a pure no-op when nothing is staged.
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.model = _ToyDrafter()
    trainer._pending_target_embedding_weight = None
    assert trainer._apply_pending_target_embedding_weight() is None
    assert trainer.pop_target_embedding_sync_metrics() == {}


def test_fsdp1_multimodal_never_selects_non_text_embedding(monkeypatch):
    """Regression for P2-3: FSDP1 wrapper discovery must select text embed_tokens,
    never an earlier vision/positional nn.Embedding."""
    summoned: list[tuple[object, bool]] = []

    class _FakeFSDP(nn.Module):
        def __init__(self, inner: nn.Module, *, is_root: bool):
            super().__init__()
            self._fsdp_wrapped_module = inner
            self._is_root = is_root

        @classmethod
        @contextmanager
        def summon_full_params(cls, module, writeback=False, recurse=True):
            summoned.append((module, recurse))
            yield

    monkeypatch.setattr(torch.distributed.fsdp, "FullyShardedDataParallel", _FakeFSDP)

    class _TextBackbone(nn.Module):
        def __init__(self, embed_mod: nn.Module):
            super().__init__()
            self.embed_tokens = embed_mod

    class _MultimodalModel(nn.Module):
        def __init__(self, *, expose_getter: bool, wrap_text_embed: bool):
            super().__init__()
            self.vision_pos_embed = _FakeFSDP(nn.Embedding(16, 4), is_root=False)
            with torch.no_grad():
                self.vision_pos_embed._fsdp_wrapped_module.weight.fill_(99.0)
            text_emb = nn.Embedding(12, 4)
            with torch.no_grad():
                text_emb.weight.copy_(torch.arange(48, dtype=torch.float32).view(12, 4))
            self._text_emb_wrapped = (
                _FakeFSDP(text_emb, is_root=False) if wrap_text_embed else text_emb
            )
            self.model = _TextBackbone(self._text_emb_wrapped)
            self._expose_getter = expose_getter

        def get_input_embeddings(self):
            if not self._expose_getter:
                raise NotImplementedError
            return self.model.embed_tokens

    # 1) With get_input_embeddings() AND front-loaded vision_pos_embed FSDP unit
    vlm_getter = _MultimodalModel(expose_getter=True, wrap_text_embed=True)
    root_getter = _FakeFSDP(vlm_getter, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_getter)
    assert unit is vlm_getter.model.embed_tokens
    assert unit is not vlm_getter.vision_pos_embed
    assert recurse is False
    summoned.clear()
    _, extracted = extract_actor_embedding_weight(root_getter, rank=0)
    assert summoned == [(vlm_getter.model.embed_tokens, False)]
    torch.testing.assert_close(
        extracted, torch.arange(48, dtype=torch.float32).view(12, 4)
    )

    # 2) Without get_input_embeddings() — canonical path still skips vision_pos_embed
    vlm_path = _MultimodalModel(expose_getter=False, wrap_text_embed=True)
    root_path = _FakeFSDP(vlm_path, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_path)
    assert unit is vlm_path.model.embed_tokens
    assert unit is not vlm_path.vision_pos_embed
    assert recurse is False

    # 3) Text embed_tokens owned directly by root (unwrapped), vision_pos_embed wrapped:
    #    must select (root, False) to avoid materializing child transformer FSDP units,
    #    and NEVER select vision_pos_embed!
    vlm_root_owned = _MultimodalModel(expose_getter=True, wrap_text_embed=False)
    root_owned = _FakeFSDP(vlm_root_owned, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_owned)
    assert unit is root_owned and recurse is False

    # 4) Custom text embedding name (wte) + decoy aux.embed_tokens: get_input_embeddings() wins
    class _CustomGPTVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_pos_embed = _FakeFSDP(nn.Embedding(16, 4), is_root=False)
            self.aux = nn.Module()
            self.aux.embed_tokens = nn.Embedding(16, 4)
            self.wte = _FakeFSDP(nn.Embedding(10, 4), is_root=False)
            with torch.no_grad():
                self.wte._fsdp_wrapped_module.weight.fill_(3.5)

        def get_input_embeddings(self):
            return self.wte

    gpt_vlm = _CustomGPTVLM()
    root_gpt = _FakeFSDP(gpt_vlm, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_gpt)
    assert unit is gpt_vlm.wte and recurse is False
    _, extracted_wte = extract_actor_embedding_weight(root_gpt, rank=0)
    torch.testing.assert_close(extracted_wte, torch.full((10, 4), 3.5))
    # Unwrapped multimodal with TWO *.embed_tokens + get_input_embeddings(): must resolve unambiguously
    gpt_plain = _CustomGPTVLM()
    gpt_plain.wte = nn.Embedding(10, 4)
    with torch.no_grad():
        gpt_plain.wte.weight.fill_(4.25)
    resolved_name, resolved_w = extract_actor_embedding_weight(gpt_plain, rank=0)
    assert resolved_name == "wte.weight"
    torch.testing.assert_close(resolved_w, torch.full((10, 4), 4.25))

    # 5) Vision-only module (no text embed_tokens, no get_input_embeddings): must fail loudly
    class _VisionOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_pos_embed = _FakeFSDP(nn.Embedding(16, 4), is_root=False)

    root_vision = _FakeFSDP(_VisionOnly(), is_root=True)
    assert _find_embedding_fsdp1_wrapper(root_vision) == (root_vision, True)
    with pytest.raises(ValueError, match="embed_tokens.weight"):
        extract_actor_embedding_weight(root_vision, rank=0)

    # 6) Explicitly non-root child wrapper (_is_root=False): falls back to (wrapper, True)
    non_root = _FakeFSDP(vlm_getter, is_root=False)
    assert _find_embedding_fsdp1_wrapper(non_root) == (non_root, True)

    # 7) P1-02: Nested FSDP child wrapper containing BOTH root-selected wte (1.0) and
    #    auxiliary embed_tokens (9.0) must NEVER re-resolve onto aux.embed_tokens.
    class _NestedInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(8, 4)
            self.aux = nn.Module()
            self.aux.embed_tokens = nn.Embedding(8, 4)
            with torch.no_grad():
                self.wte.weight.fill_(1.0)
                self.aux.embed_tokens.weight.fill_(9.0)

    class _NestedOuter(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = _FakeFSDP(_NestedInner(), is_root=False)

        def get_input_embeddings(self):
            return self.inner._fsdp_wrapped_module.wte

    nested_outer = _NestedOuter()
    nested_root = _FakeFSDP(nested_outer, is_root=True)
    summoned.clear()
    ext_name, ext_w = extract_actor_embedding_weight(nested_root, rank=0)
    assert summoned == [(nested_outer.inner, False)]
    assert ext_name == "inner.wte.weight"
    assert ext_w is not None and float(ext_w.mean().item()) == pytest.approx(1.0)

    summoned.clear()
    apply_res = apply_target_embedding_weight(
        nested_root, torch.full((8, 4), 5.0), global_step=1
    )
    assert apply_res["applied"] is True and apply_res["name"] == "inner.wte.weight"
    assert summoned == [(nested_outer.inner, False)]
    assert float(
        nested_outer.inner._fsdp_wrapped_module.wte.weight.mean().item()
    ) == pytest.approx(5.0)
    assert float(
        nested_outer.inner._fsdp_wrapped_module.aux.embed_tokens.weight.mean().item()
    ) == pytest.approx(9.0)

    # 8) P2-03: Uninitialized FSDP1 root (_is_root=None) initializes root ownership lazily
    #    and discovers the scoped child unit (recurse=False) instead of full-model recurse=True.
    lazy_init_calls: list[object] = []

    def fake_lazy_init(state, root_mod):
        lazy_init_calls.append((state, root_mod))
        state._is_root = True
        for sub in root_mod.modules():
            if isinstance(sub, _FakeFSDP) and sub is not root_mod:
                sub._is_root = False

    monkeypatch.setattr(
        "torch.distributed.fsdp._runtime_utils._lazy_init", fake_lazy_init
    )
    vlm_uninit = _MultimodalModel(expose_getter=True, wrap_text_embed=True)
    vlm_uninit.model.embed_tokens._is_root = None
    uninit_fsdp_root = _FakeFSDP(vlm_uninit, is_root=None)
    unit_lazy, recurse_lazy = _find_embedding_fsdp1_wrapper(uninit_fsdp_root)
    assert len(lazy_init_calls) == 1
    assert unit_lazy is vlm_uninit.model.embed_tokens and recurse_lazy is False

    # R2-P2-01: Genuine _lazy_init failures propagate instead of being swallowed;
    # only unavailable compatibility APIs (AttributeError/ImportError) fall back.
    def fail_lazy_init(_state, _root_mod):
        raise RuntimeError("fsdp lazy init failure")

    monkeypatch.setattr(
        "torch.distributed.fsdp._runtime_utils._lazy_init", fail_lazy_init
    )
    broken_uninit = _FakeFSDP(vlm_uninit, is_root=None)
    with pytest.raises(RuntimeError, match="fsdp lazy init failure"):
        _find_embedding_fsdp1_wrapper(broken_uninit)

    def compat_missing_lazy_init(_state, _root_mod):
        raise AttributeError("legacy fsdp attribute absent")

    monkeypatch.setattr(
        "torch.distributed.fsdp._runtime_utils._lazy_init", compat_missing_lazy_init
    )
    assert _find_embedding_fsdp1_wrapper(broken_uninit) == (broken_uninit, True)

    # 9) P2-04: Nonzero-rank extract_actor_embedding_weight retains resolved name inside
    #    summon_full_params and never re-resolves a 1D sharded parameter after exit.
    class _ShardingFakeFSDP(_FakeFSDP):
        @classmethod
        @contextmanager
        def summon_full_params(cls, module, writeback=False, recurse=True):
            emb = module._fsdp_wrapped_module
            orig = emb.weight
            emb.weight = nn.Parameter(orig.detach().view(8, 4), requires_grad=False)
            try:
                yield
            finally:
                emb.weight = orig

    monkeypatch.setattr(
        torch.distributed.fsdp, "FullyShardedDataParallel", _ShardingFakeFSDP
    )

    class _ShardedEmb(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(32), requires_grad=False)

    sharded_holder = _TextBackbone(_ShardingFakeFSDP(_ShardedEmb(), is_root=False))
    sharded_root = _ShardingFakeFSDP(sharded_holder, is_root=True)
    r1_name, r1_w = extract_actor_embedding_weight(sharded_root, rank=1)
    assert r1_name == "embed_tokens.weight" and r1_w is None
    assert sharded_holder.embed_tokens._fsdp_wrapped_module.weight.dim() == 1


def test_full_vocab_padded_d2t_reduced_vocab_and_resize_contracts():
    # 1) Full vocab exact sync + frozen guarantee
    drafter = _ToyDrafter(vocab=8, dim=4)
    src_full = torch.arange(32, dtype=torch.float32).view(8, 4)
    res = apply_target_embedding_weight(drafter, src_full, global_step=1)
    assert res["applied"] is True and res["padded_rows"] == 0
    assert drafter.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(drafter.embed_tokens.weight, src_full)

    # 2) Trainable-embedding backend rejected fail-fast
    with pytest.raises(ValueError, match="trains_draft_embeddings"):
        apply_target_embedding_weight(drafter, src_full, trains_draft_embeddings=True)

    # 3) TP-padded drafter vocab preserves trailing padding rows
    padded = _ToyDrafter(vocab=10, dim=4)
    with torch.no_grad():
        padded.embed_tokens.weight[8:].fill_(-5.0)
    res_pad = apply_target_embedding_weight(padded, src_full, global_step=2)
    assert res_pad["padded_rows"] == 2
    torch.testing.assert_close(padded.embed_tokens.weight[:8], src_full)
    torch.testing.assert_close(padded.embed_tokens.weight[8:], torch.full((2, 4), -5.0))

    # 4) Reduced draft vocab with non-monotonic d2t permutation + t2d consistency
    reduced = _ToyDrafter(vocab=4, dim=4)
    target_ids = torch.tensor([7, 2, 5, 0], dtype=torch.long)
    d2t = target_ids - torch.arange(4, dtype=torch.long)
    t2d = torch.zeros(8, dtype=torch.bool)
    t2d[target_ids] = True
    reduced.register_buffer("d2t", d2t)
    reduced.register_buffer("t2d", t2d)
    apply_target_embedding_weight(reduced, src_full, global_step=3)
    torch.testing.assert_close(reduced.embed_tokens.weight, src_full[target_ids])
    assert reduced.embed_tokens.weight.requires_grad is False

    # 5) t2d-only without d2t fails fast
    t2d_only = _ToyDrafter(vocab=4, dim=4)
    t2d_only.register_buffer("t2d", t2d)
    with pytest.raises(ValueError, match="without d2t"):
        apply_target_embedding_weight(t2d_only, src_full)

    # 6) Duplicate / out-of-range d2t fails fast
    bad_d2t = _ToyDrafter(vocab=4, dim=4)
    bad_d2t.register_buffer("d2t", torch.tensor([1, 0, -1, 0], dtype=torch.long))
    with pytest.raises(ValueError, match="duplicate"):
        apply_target_embedding_weight(bad_d2t, src_full)

    # 7) P1-08: Unsupported vocabulary expansion (no d2t) fails fast without mutating weights
    small = _ToyDrafter(vocab=4, dim=4)
    orig_small_w = small.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError, match="vocabulary expansion is unsupported"):
        apply_target_embedding_weight(small, src_full, global_step=4)
    assert tuple(small.embed_tokens.weight.shape) == (4, 4)
    torch.testing.assert_close(small.embed_tokens.weight, orig_small_w)

    small_6 = _ToyDrafter(vocab=6, dim=4)
    with pytest.raises(ValueError, match="vocabulary expansion is unsupported"):
        apply_target_embedding_weight(small_6, src_full, global_step=4)
    assert tuple(small_6.embed_tokens.weight.shape) == (6, 4)


def test_unified_backend_embedding_helper_and_checkpoint_preservation(tmp_path: Path):
    assert loaded_embedding_from_loading_info({"missing_keys": ["fc.weight"]}) is True
    assert (
        loaded_embedding_from_loading_info({"missing_keys": ["embed_tokens.weight"]})
        is False
    )
    assert (
        loaded_embedding_from_loading_info(
            {"mismatched_keys": [("model.embed_tokens.weight", (8, 4), (10, 4))]}
        )
        is False
    )

    ext_dir = tmp_path / "external_ckpt"
    ext_dir.mkdir()
    third_party_dir = tmp_path / "third_party_ckpt"
    third_party_dir.mkdir()
    (third_party_dir / "metadata.json").write_text(
        json.dumps({"producer": "third_party"}), encoding="utf-8"
    )
    incomplete_dir = tmp_path / "incomplete_speco"
    incomplete_dir.mkdir()
    (incomplete_dir / "metadata.json").write_text(
        json.dumps(
            {
                "step": 3,
                "format": "pretrained_drafter_checkpoint",
                "complete": False,
            }
        ),
        encoding="utf-8",
    )
    speco_unsynced_dir = tmp_path / "speco_ckpt_unsynced"
    speco_unsynced_dir.mkdir()
    (speco_unsynced_dir / "metadata.json").write_text(
        json.dumps(
            {
                "step": 3,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {"training_steps": 12},
            }
        ),
        encoding="utf-8",
    )
    speco_synced_flag_dir = tmp_path / "speco_ckpt_synced_flag"
    speco_synced_flag_dir.mkdir()
    (speco_synced_flag_dir / "metadata.json").write_text(
        json.dumps(
            {
                "step": 3,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {"has_ever_applied_target_embedding": True},
            }
        ),
        encoding="utf-8",
    )
    speco_synced_step_dir = tmp_path / "speco_ckpt_synced_step"
    speco_synced_step_dir.mkdir()
    (speco_synced_step_dir / "metadata.json").write_text(
        json.dumps(
            {
                "step": 3,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {"applied_target_embedding_weight_step": 3},
            }
        ),
        encoding="utf-8",
    )
    speco_false_flag_dir = tmp_path / "speco_ckpt_false_flag"
    speco_false_flag_dir.mkdir()
    (speco_false_flag_dir / "metadata.json").write_text(
        json.dumps(
            {
                "step": 3,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {
                    "has_ever_applied_target_embedding": False,
                    "applied_target_embedding_weight_step": 3,
                },
            }
        ),
        encoding="utf-8",
    )
    legacy_dir = tmp_path / "draft_step_12"
    legacy_dir.mkdir()
    (legacy_dir / "metadata.json").write_text(
        json.dumps({"step": 12}), encoding="utf-8"
    )
    mismatched_legacy = tmp_path / "draft_step_15"
    mismatched_legacy.mkdir()
    (mismatched_legacy / "metadata.json").write_text(
        json.dumps({"step": 14}), encoding="utf-8"
    )

    # Provenance & synced-embedding metadata helpers
    assert is_speco_drafter_checkpoint_metadata(
        str(ext_dir), {"trainer_state": {"applied_target_embedding_weight_step": 4}}
    )
    assert is_speco_drafter_checkpoint_metadata(
        str(ext_dir), {"trainer_state": {"has_ever_applied_target_embedding": True}}
    )
    assert is_speco_drafter_checkpoint_metadata(
        str(tmp_path / "epoch1"),
        {
            "step": 10,
            "epoch": 1,
            "format": "pretrained_drafter_checkpoint",
            "complete": True,
        },
    )
    assert not is_speco_drafter_checkpoint_metadata(
        str(legacy_dir), {"step": 12, "producer": "third_party"}
    )
    assert not has_synced_target_embedding_metadata(None)
    assert not has_synced_target_embedding_metadata(
        {"format": "pretrained_drafter_checkpoint", "complete": True}
    )
    assert not has_synced_target_embedding_metadata(
        {
            "trainer_state": {
                "has_ever_applied_target_embedding": False,
                "applied_target_embedding_weight_step": 4,
            }
        }
    )
    assert not has_synced_target_embedding_metadata(
        {"trainer_state": {"applied_target_embedding_weight_step": -1}}
    )
    assert not has_synced_target_embedding_metadata(
        {"trainer_state": {"applied_target_embedding_weight_step": True}}
    )
    assert has_synced_target_embedding_metadata(
        {"trainer_state": {"has_ever_applied_target_embedding": True}}
    )
    assert has_synced_target_embedding_metadata(
        {"trainer_state": {"applied_target_embedding_weight_step": 0}}
    )

    # Policy resolution across OmegaConf (incl. struct), dict, SimpleNamespace, and legacy fallback
    struct_cfg = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "training": {
                        "sync_target_embeddings": True,
                        "resume_trainer_state_from_checkpoint": False,
                    }
                }
            }
        }
    )
    OmegaConf.set_struct(struct_cfg, True)
    assert resolve_checkpoint_embedding_policy(SimpleNamespace(config=struct_cfg)) == (
        True,
        False,
    )
    assert resolve_checkpoint_embedding_policy(
        SimpleNamespace(
            train_config={
                "sync_target_embeddings": "true",
                "resume_trainer_state_from_checkpoint": None,
                "resume_lr_scheduler_from_checkpoint": "false",
            }
        )
    ) == (True, False)
    assert resolve_checkpoint_embedding_policy(
        SimpleNamespace(
            train_config={
                "sync_target_embeddings": True,
                "resume_trainer_state_from_checkpoint": None,
                "resume_lr_scheduler_from_checkpoint": None,
            }
        )
    ) == (True, False)
    assert resolve_checkpoint_embedding_policy(
        SimpleNamespace(
            config=SimpleNamespace(
                rollout=SimpleNamespace(
                    drafter=SimpleNamespace(
                        training=SimpleNamespace(sync_target_embeddings=True)
                    )
                )
            )
        )
    ) == (True, True)
    assert resolve_checkpoint_embedding_policy(SimpleNamespace()) == (False, True)
    # Partial train_config falls back per-key to backend.config training subtree
    assert resolve_checkpoint_embedding_policy(
        SimpleNamespace(
            train_config={"lr": 1e-4},
            config=struct_cfg,
        )
    ) == (True, False)
    assert resolve_checkpoint_embedding_policy(
        SimpleNamespace(
            train_config={"sync_target_embeddings": False},
            config=struct_cfg,
        )
    ) == (False, False)

    # Strict 4-condition gate on should_preserve_checkpoint_embedding
    assert not should_preserve_checkpoint_embedding(
        str(ext_dir),
        loaded_from_checkpoint=True,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    assert not should_preserve_checkpoint_embedding(
        str(third_party_dir),
        loaded_from_checkpoint=True,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    assert not should_preserve_checkpoint_embedding(
        str(incomplete_dir),
        loaded_from_checkpoint=True,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    assert not should_preserve_checkpoint_embedding(
        str(mismatched_legacy),
        loaded_from_checkpoint=True,
        sync_target_embeddings=True,
        resume_trainer_state=True,
    )
    # Ordinary/legacy/false-flag SpeCo checkpoints without synced embedding markers re-seed from target
    for unsynced_dir in (speco_unsynced_dir, speco_false_flag_dir, legacy_dir):
        assert not should_preserve_checkpoint_embedding(
            str(unsynced_dir),
            loaded_from_checkpoint=True,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        ), unsynced_dir.name
    # Synced SpeCo checkpoints preserve ONLY when BOTH sync=True AND resume=True
    for synced_dir in (speco_synced_flag_dir, speco_synced_step_dir):
        assert should_preserve_checkpoint_embedding(
            str(synced_dir),
            loaded_from_checkpoint=True,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        ), synced_dir.name
        assert not should_preserve_checkpoint_embedding(
            str(synced_dir),
            loaded_from_checkpoint=True,
            sync_target_embeddings=False,
            resume_trainer_state=True,
        ), synced_dir.name
        assert not should_preserve_checkpoint_embedding(
            str(synced_dir),
            loaded_from_checkpoint=True,
            sync_target_embeddings=True,
            resume_trainer_state=False,
        ), synced_dir.name
        assert not should_preserve_checkpoint_embedding(
            str(synced_dir),
            loaded_from_checkpoint=True,
            sync_target_embeddings=False,
            resume_trainer_state=False,
        ), synced_dir.name
        assert not should_preserve_checkpoint_embedding(
            str(synced_dir),
            loaded_from_checkpoint=False,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        ), synced_dir.name
        # Explicit string booleans parse via parse_bool_setting (never bool("false") -> True)
        assert not should_preserve_checkpoint_embedding(
            str(synced_dir),
            loaded_from_checkpoint=True,
            sync_target_embeddings="false",
            resume_trainer_state="true",
        ), synced_dir.name
        assert not should_preserve_checkpoint_embedding(
            str(synced_dir),
            loaded_from_checkpoint=True,
            sync_target_embeddings="true",
            resume_trainer_state="false",
        ), synced_dir.name

    # External / forged / null-format counterexamples must NOT preserve even under (sync=True, resume=True)
    external_counterexamples = (
        ("ext_producer", {"producer": "external"}),
        (
            "ext_other_format",
            {"format": "other", "trainer_state": {"training_steps": 100}},
        ),
        (
            "ext_other_format_true_flag",
            {
                "format": "other",
                "trainer_state": {"has_ever_applied_target_embedding": True},
            },
        ),
        (
            "ext_null_format_true_flag",
            {
                "format": None,
                "trainer_state": {"has_ever_applied_target_embedding": True},
            },
        ),
        (
            "ext_false_flag",
            {"trainer_state": {"has_ever_applied_target_embedding": False}},
        ),
        (
            "ext_false_flag_with_step",
            {
                "trainer_state": {
                    "has_ever_applied_target_embedding": False,
                    "applied_target_embedding_weight_step": 4,
                }
            },
        ),
        (
            "ext_generic_dcp_opt",
            {"optimizer": {"format": "torch_distributed_checkpoint"}},
        ),
        ("ext_generic_steps", {"trainer_state": {"training_steps": 100}}),
    )

    class _MockDraft:
        def __init__(self):
            self.loaded_paths: list[str] = []
            self.frozen = False

        def load_embedding(self, path: str):
            self.loaded_paths.append(path)

        def freeze_embedding(self):
            self.frozen = True

    def _make_backend_cfg(
        *,
        sync_target_embeddings: bool,
        resume_trainer_state: bool,
        trains_draft_embeddings: bool = False,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            trains_draft_embeddings=trains_draft_embeddings,
            config=OmegaConf.create(
                {
                    "rollout": {
                        "drafter": {
                            "training": {
                                "sync_target_embeddings": sync_target_embeddings,
                                "resume_trainer_state_from_checkpoint": resume_trainer_state,
                            }
                        }
                    }
                }
            ),
        )

    for dirname, meta_payload in external_counterexamples:
        cdir = tmp_path / dirname
        cdir.mkdir()
        (cdir / "metadata.json").write_text(json.dumps(meta_payload), encoding="utf-8")
        assert not should_preserve_checkpoint_embedding(
            str(cdir),
            loaded_from_checkpoint=True,
            sync_target_embeddings=True,
            resume_trainer_state=True,
        ), dirname
        b_cnt = _make_backend_cfg(
            sync_target_embeddings=True, resume_trainer_state=True
        )
        m_cnt = _MockDraft()
        assert (
            initialize_draft_embeddings(
                b_cnt,
                m_cnt,
                target_model_path="/target_B",
                spec_model_path=str(cdir),
                loaded_from_checkpoint=True,
            )
            is False
        ), dirname
        assert m_cnt.loaded_paths == ["/target_B"] and m_cnt.frozen is True

    # Full initialization regression matrix (Target A synced ckpt -> Target B / resume)
    matrix_cases = (
        # (ckpt_dir, sync, resume, expected_preserve)
        (speco_synced_flag_dir, False, False, False),
        (speco_synced_flag_dir, False, True, False),
        (speco_synced_flag_dir, True, False, False),
        (speco_unsynced_dir, True, True, False),
        (speco_false_flag_dir, True, True, False),
        (legacy_dir, True, True, False),
        (speco_synced_flag_dir, True, True, True),
        (speco_synced_step_dir, True, True, True),
    )
    for ckpt_dir, sync_flag, resume_flag, expected_preserve in matrix_cases:
        b_mat = _make_backend_cfg(
            sync_target_embeddings=sync_flag, resume_trainer_state=resume_flag
        )
        m_mat = _MockDraft()
        preserved = initialize_draft_embeddings(
            b_mat,
            m_mat,
            target_model_path="/target_B",
            spec_model_path=str(ckpt_dir),
            loaded_from_checkpoint=True,
        )
        assert preserved is expected_preserve, (
            ckpt_dir.name,
            sync_flag,
            resume_flag,
        )
        assert b_mat._embedding_loaded_from_checkpoint_preserved is expected_preserve
        assert m_mat.loaded_paths == ([] if expected_preserve else ["/target_B"])
        assert m_mat.frozen is True

    # Resume apply-marker restoration aligns with preserved flag in DrafterBaseTrainer
    tr_resume = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    tr_resume._reset_target_embedding_apply_markers(
        checkpoint_trainer_state={
            "has_ever_applied_target_embedding": True,
            "applied_target_embedding_weight_step": 3,
        }
    )
    assert tr_resume._has_ever_applied_target_embedding is True
    assert tr_resume._applied_target_embedding_weight_step == 3
    tr_resume._reset_target_embedding_apply_markers()
    assert tr_resume._has_ever_applied_target_embedding is False
    assert tr_resume._applied_target_embedding_weight_step is None

    # Frozen backend loading external checkpoint re-seeds from target & freezes
    b_ext = _make_backend_cfg(sync_target_embeddings=True, resume_trainer_state=True)
    m_ext = _MockDraft()
    assert (
        initialize_draft_embeddings(
            b_ext,
            m_ext,
            target_model_path="/target",
            spec_model_path=str(ext_dir),
            loaded_from_checkpoint=True,
        )
        is False
    )
    assert m_ext.loaded_paths == ["/target"] and m_ext.frozen is True

    # Trainable backend (P-EAGLE) and released weights preserve even with (sync=False, resume=False)
    b_peagle = _make_backend_cfg(
        sync_target_embeddings=False,
        resume_trainer_state=False,
        trains_draft_embeddings=True,
    )
    m_peagle = _MockDraft()
    assert (
        initialize_draft_embeddings(
            b_peagle,
            m_peagle,
            target_model_path="/target_B",
            spec_model_path=str(ext_dir),
            loaded_from_checkpoint=True,
        )
        is True
    )
    assert m_peagle.loaded_paths == [] and m_peagle.frozen is False

    b_released = _make_backend_cfg(
        sync_target_embeddings=False,
        resume_trainer_state=False,
        trains_draft_embeddings=False,
    )
    m_released = _MockDraft()
    assert (
        initialize_draft_embeddings(
            b_released,
            m_released,
            target_model_path="/target_B",
            spec_model_path=str(ext_dir),
            loaded_from_checkpoint=True,
            used_released_weights=True,
        )
        is True
    )
    assert m_released.loaded_paths == [] and m_released.frozen is True

    # P2-01: _is_frozen_publish_param preserves origin/main behavior for frozen & P-EAGLE
    tr_frozen = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    tr_frozen.backend = SimpleNamespace(
        trains_draft_embeddings=False, model_type="dflash"
    )
    tr_frozen._frozen_param_names = {"model.embed_tokens.weight"}
    assert tr_frozen._is_frozen_publish_param("embed_tokens.weight") is True
    assert tr_frozen._is_frozen_publish_param("model.embed_tokens.weight") is True
    assert tr_frozen._is_frozen_publish_param("fc.weight") is False

    tr_peagle = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    tr_peagle.backend = SimpleNamespace(
        trains_draft_embeddings=True, model_type="peagle"
    )
    tr_peagle._frozen_param_names = {"model.embed_tokens.weight"}
    assert tr_peagle._is_frozen_publish_param("embed_tokens.weight") is False
    assert tr_peagle._is_frozen_publish_param("model.embed_tokens.weight") is True


def test_worker_rpc_driver_sync_dedup_cold_start_and_metrics():
    # Aggregation deduplicates per worker_id, ignores non-owning skips, counts failures
    agg = aggregate_embedding_sync_metrics(
        [
            {
                "worker_id": "0",
                "accepted": True,
                "applied": True,
                "l2_diff": 2.0,
                "max_abs_diff": 0.5,
                "global_step": 4,
            },
            {"worker_id": "0", "accepted": False, "applied": False, "reason": "stale"},
            {
                "worker_id": "1",
                "accepted": False,
                "applied": False,
                "reason": "not_in_training_group",
            },
        ],
        expected_workers=("0",),
    )
    assert agg["drafter/embed_synced"] == 1
    assert agg["drafter/embed_sync_n_acked"] == 1
    assert agg["drafter/embed_sync_n_failed"] == 0
    assert agg["drafter/embed_sync_applied_version"] == 4

    partial = aggregate_embedding_sync_metrics(
        [{"worker_id": "0", "accepted": True, "applied": True}],
        expected_workers=("0", "1"),
    )
    assert partial["drafter/embed_synced"] == 0
    assert partial["drafter/embed_sync_n_failed"] == 1

    # Cold-start staging (model is None) -> apply on activation -> pop metrics once
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.backend = SimpleNamespace(trains_draft_embeddings=False)
    trainer.model = None
    trainer._pending_target_embedding_weight = None
    trainer._pending_target_embedding_weight_step = None
    trainer._applied_target_embedding_weight_step = None
    trainer._has_ever_applied_target_embedding = False
    trainer._last_target_embedding_sync_metrics = {}

    w1 = torch.ones((6, 4), dtype=torch.float32) * 2.0
    stage_res = trainer.sync_target_embeddings_weight(w1, global_step=2)
    assert stage_res["accepted"] is True and stage_res["pending"] is True

    # Cold-start build keeps pending (clear_pending=False); rebuild clears pending
    trainer._reset_target_embedding_apply_markers(clear_pending=False)
    assert trainer._pending_target_embedding_weight is not None
    trainer.model = _ToyDrafter(vocab=6, dim=4)
    apply_res = trainer._apply_pending_target_embedding_weight(
        record_for_training_rpc=True
    )
    assert apply_res is not None and apply_res["applied"] is True
    assert trainer._applied_target_embedding_weight_step == 2
    torch.testing.assert_close(trainer.model.embed_tokens.weight, w1)
    popped = trainer.pop_target_embedding_sync_metrics()
    assert popped["drafter/embed_applied"] == 1
    assert popped["drafter/embed_sync_applied_version"] == 2
    assert trainer.pop_target_embedding_sync_metrics() == {}

    # Checkpoint trainer_state restoration
    trainer._reset_target_embedding_apply_markers(
        checkpoint_trainer_state={"applied_target_embedding_weight_step": 7},
        clear_pending=True,
    )
    assert trainer._applied_target_embedding_weight_step == 7
    assert trainer._has_ever_applied_target_embedding is True

    # Worker RPC routes payload and respects target_worker_ids
    worker = SpecoWorker.__new__(SpecoWorker)
    worker._rank = 0
    worker.replica_rank = 0
    worker.enable_drafter = True
    worker.in_drafter_train_group = True
    worker.is_drafter_group_leader = True
    worker.trainer = trainer
    skip_ack = worker.sync_target_embeddings_weight(
        {"weight": w1, "target_worker_ids": ("1",)}, global_step=3
    )
    assert skip_ack["reason"] == "not_target_worker"
    ok_ack = worker.sync_target_embeddings_weight(
        {"weight": w1 * 3.0, "name": "model.embed_tokens.weight"}, global_step=3
    )
    assert ok_ack["accepted"] is True and ok_ack["applied"] is True
    torch.testing.assert_close(trainer.model.embed_tokens.weight, w1 * 3.0)

    # Driver synchronous dedup + interval=2
    driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    driver.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "sync_target_embeddings_interval": 2,
                        }
                    }
                }
            }
        }
    )
    driver._speco_drafter_training_config = (
        lambda: driver.config.actor_rollout_ref.rollout.drafter.training
    )
    driver._ray_get_if_needed = lambda x: x
    driver._first_non_null = lambda seq: next((i for i in seq if i is not None), None)
    export_calls = 0

    def fake_export():
        nonlocal export_calls
        export_calls += 1
        return [{"name": "model.embed_tokens.weight", "weight": w1 * 4.0}]

    driver._speco_actor_rollout_method = lambda _name: fake_export
    driver.speco_sync_target_embeddings_weight = lambda payload, global_step=None: [
        worker.sync_target_embeddings_weight(payload, global_step=global_step)
    ]
    driver.global_steps = 1
    assert driver._speco_sync_target_embeddings_weight()["drafter/embed_skipped"] == 1
    driver.global_steps = 2
    assert driver._speco_sync_target_embeddings_weight()["drafter/embed_synced"] == 1
    # Same step dedup: no second export
    dup = driver._speco_sync_target_embeddings_weight()
    assert dup["drafter/embed_sync_skipped_duplicate"] == 1
    assert export_calls == 1
    # Replay of older target version fails closed
    driver.global_steps = 4
    old_plan = SimpleNamespace(
        launch=True, target_worker_ids=None, required_target_version=2
    )
    with pytest.raises(ValueError, match="replaying older target versions"):
        driver._speco_sync_target_embeddings_weight(old_plan)
    # P1-04: Empty actor export and partial worker ACK fail closed (raise RuntimeError)
    driver._speco_actor_rollout_method = lambda _name: lambda: [None]
    with pytest.raises(RuntimeError, match="empty payload"):
        driver._speco_sync_target_embeddings_weight()

    driver._speco_actor_rollout_method = lambda _name: fake_export
    partial_plan = SimpleNamespace(
        launch=True, target_worker_ids=("0", "1"), required_target_version=None
    )
    with pytest.raises(RuntimeError, match="incomplete worker acknowledgements"):
        driver._speco_sync_target_embeddings_weight(partial_plan)

    # R2-P1-01: Ordinary synchronous plan with EMPTY target_worker_ids must still
    # derive expected ACK membership from worker_snapshots and fail closed before
    # advancing _speco_last_embedding_sync_step.
    driver._speco_last_embedding_sync_step = 2
    driver.global_steps = 4
    sync_snapshot_plan = SimpleNamespace(
        launch=True,
        target_worker_ids=(),
        worker_snapshots={"0": {"data_version": 4}, "1": {"data_version": 4}},
        required_target_version=None,
    )
    with pytest.raises(RuntimeError, match="incomplete worker acknowledgements"):
        driver._speco_sync_target_embeddings_weight(sync_snapshot_plan)
    assert driver._speco_last_embedding_sync_step == 2

    # P1-01: Distributed trainers ALWAYS stage uniformly regardless of local residency
    dist_trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    dist_trainer.backend = SimpleNamespace(trains_draft_embeddings=False)
    dist_trainer.model = _ToyDrafter(vocab=6, dim=4)
    dist_trainer.training_device_mesh = object()
    dist_trainer._training_device_resident = True
    dist_trainer._pending_target_embedding_weight = None
    dist_trainer._pending_target_embedding_weight_step = None
    dist_trainer._applied_target_embedding_weight_step = None
    dist_trainer._has_ever_applied_target_embedding = False
    assert (
        requires_coordinated_embedding_apply(
            dist_trainer.model, has_distributed_group=True
        )
        is True
    )
    dist_stage = dist_trainer.sync_target_embeddings_weight(w1 * 5.0, global_step=4)
    assert dist_stage["accepted"] is True and dist_stage["applied"] is False
    assert dist_stage["pending"] is True and dist_stage["deferred"] is True
    # Model weight is untouched until coordinated activation applies it
    assert not torch.allclose(dist_trainer.model.embed_tokens.weight, w1 * 5.0)
    dist_trainer._apply_pending_target_embedding_weight(record_for_training_rpc=True)
    torch.testing.assert_close(dist_trainer.model.embed_tokens.weight, w1 * 5.0)


def test_preflight_enforces_embedding_version_and_deferred_apply_failure():
    """P1-04: Worker preflight blocks training on missing embedding version or apply failure."""

    async def _run():
        def _make_worker(trainer):
            worker = SpecoWorker.__new__(SpecoWorker)
            worker._rank = 0
            worker.replica_rank = 0
            worker.enable_drafter = True
            worker.in_drafter_train_group = True
            worker.is_drafter_group_leader = True
            worker.worker_incarnation = "inc-1"
            worker.last_global_step = 2
            worker._active_drafter_training_plan_id = None
            worker._prepared_training_plan_id = None
            worker.device_name = "cpu"
            worker._reclaim_control_lock = lambda: _NullCtx()
            worker._bubble_cost_clock = SimpleNamespace(now=lambda: 0.0)
            worker.trainer = trainer
            return worker

        class _NullCtx:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        plan = {
            "launch": True,
            "plan_id": "p-1",
            "execution_strategy": "sync",
            "source_global_step": 2,
            "required_target_version": 2,
            "data_version": 2,
            "min_batches": 1,
            "worker_snapshots": {
                "0": {
                    "worker_incarnation": "inc-1",
                    "buffer_version": 1,
                    "data_version": 2,
                }
            },
        }

        def _make_trainer():
            tr = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
            tr.backend = SimpleNamespace(trains_draft_embeddings=False)
            tr.model = _ToyDrafter(vocab=6, dim=4)
            tr.buffer_version = 1
            tr._target_lm_head_weight_step = 2
            tr._target_embedding_sync_config = TargetEmbeddingSyncConfig(
                enabled=True, interval=1
            )
            tr._pending_target_embedding_weight = None
            tr._pending_target_embedding_weight_step = None
            tr._applied_target_embedding_weight_step = None
            tr._training_active = False
            tr._training_device_resident = False
            tr.get_training_data_status = lambda **_kw: {
                "data_version": 2,
                "trainable_batches": 1,
                "trainable_samples": 1,
            }
            tr.release_training_data_reservation = lambda _pid: None

            async def _noop_cleanup(**_kw):
                return None

            tr.cleanup_training = _noop_cleanup
            return tr

        # 1) Missing staged/applied embedding for due step 2 -> preflight rejects before activation
        tr_missing = _make_trainer()
        w_missing = _make_worker(tr_missing)
        res_missing = await w_missing.preflight_drafter_training(plan)
        assert res_missing["ready"] is False
        assert res_missing["reason"] == "target_embedding_version_mismatch"

        # 2) Staged embedding with incompatible shape -> deferred apply fails activation & clears plan
        tr_bad = _make_trainer()
        tr_bad._pending_target_embedding_weight = torch.ones((10, 4))
        tr_bad._pending_target_embedding_weight_step = 2

        async def fail_activate():
            try:
                tr_bad._apply_pending_target_embedding_weight(
                    record_for_training_rpc=True
                )
            except Exception as exc:  # noqa: BLE001
                tr_bad.last_activation_error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
                return False
            return True

        tr_bad.activate_training_model = fail_activate
        w_bad = _make_worker(tr_bad)
        res_bad = await w_bad.preflight_drafter_training(plan)
        assert res_bad["ready"] is False and res_bad["activated"] is False
        assert res_bad["reason"] == "activation_failed"

        # 3) Activation returning True without applying pending -> target_embedding_not_applied
        tr_noop = _make_trainer()
        tr_noop._pending_target_embedding_weight = torch.full((6, 4), 6.0)
        tr_noop._pending_target_embedding_weight_step = 2

        async def noop_activate():
            return True

        tr_noop.activate_training_model = noop_activate
        w_noop = _make_worker(tr_noop)
        res_noop = await w_noop.preflight_drafter_training(plan)
        assert res_noop["ready"] is False and res_noop["activated"] is False
        assert res_noop["reason"] == "target_embedding_not_applied"
        assert w_noop._prepared_training_plan_id is None

        # 4) Valid staged embedding -> activation applies it and preflight succeeds
        tr_ok = _make_trainer()
        expected_w = torch.full((6, 4), 6.0)
        tr_ok._pending_target_embedding_weight = expected_w
        tr_ok._pending_target_embedding_weight_step = 2

        async def ok_activate():
            tr_ok._apply_pending_target_embedding_weight(record_for_training_rpc=True)
            return True

        tr_ok.activate_training_model = ok_activate
        w_ok = _make_worker(tr_ok)
        res_ok = await w_ok.preflight_drafter_training(plan)
        assert res_ok["ready"] is True and res_ok["activated"] is True
        torch.testing.assert_close(tr_ok.model.embed_tokens.weight, expected_w)

        # 5) P1-01 / NEW-01: Distributed preflight NEVER enters embedding collectives;
        #    coordinated apply runs inside train_drafter only after all ranks pass preflight.
        tr_dist = _make_trainer()
        tr_dist.training_device_mesh = object()
        tr_dist.optimizer_steps_total = 0
        tr_dist._last_activation_stage_timings = {}
        tr_dist._last_cleanup_stage_timings = {}
        tr_dist._gpu_transfer_metrics = {}
        tr_dist._last_target_embedding_sync_metrics = {}
        tr_dist.clear_pending_publish_state_dict = lambda: None
        tr_dist.reset_training_metrics = lambda: None
        tr_dist.get_training_metrics = lambda: {}
        tr_dist.get_training_data_stats = lambda: None
        tr_dist.finalize_training_data_reservation = lambda _pid, consume=False: 0
        cleanup_calls: list[bool] = []

        async def fake_cleanup(**_kw):
            cleanup_calls.append(True)

        tr_dist.cleanup_training = fake_cleanup
        dist_w = torch.full((6, 4), 8.0)
        stage_ack = tr_dist.sync_target_embeddings_weight(dist_w, global_step=2)
        assert stage_ack["pending"] is True and stage_ack["applied"] is False

        activate_flags: list[bool] = []

        async def dist_activate(*, apply_pending_embeddings: bool = True):
            activate_flags.append(apply_pending_embeddings)
            if apply_pending_embeddings:
                tr_dist._apply_pending_target_embedding_weight(
                    record_for_training_rpc=True
                )
            return True

        tr_dist.activate_training_model = dist_activate
        w_dist = _make_worker(tr_dist)
        w_dist.is_global_publish_leader = True
        w_dist._speco_rl_insight_labels = lambda: {}
        w_dist._speco_emit_rl_insight_worker_metrics = lambda _r, _l: None
        w_dist._should_keep_drafter_training_hot = lambda *_a, **_kw: False
        dist_plan = {
            **plan,
            "max_batches": 0,
            "worker_snapshots": {
                "0": {
                    "worker_incarnation": "inc-1",
                    "buffer_version": 1,
                    "data_version": 2,
                    "trainable_samples": 1,
                }
            },
        }
        res_dist_pre = await w_dist.preflight_drafter_training(dist_plan)
        assert res_dist_pre["ready"] is True
        assert activate_flags == [False]
        assert tr_dist._pending_target_embedding_weight is not None
        assert not torch.allclose(tr_dist.model.embed_tokens.weight, dist_w)

        train_res = await w_dist.train_drafter(dist_plan)
        assert tr_dist._pending_target_embedding_weight is None
        assert tr_dist._applied_target_embedding_weight_step == 2
        torch.testing.assert_close(tr_dist.model.embed_tokens.weight, dist_w)
        assert train_res["drafter/embed_applied"] == 1
        assert cleanup_calls == [True]

        # Incompatible staged embedding inside distributed train_drafter aborts before any step
        tr_dist._pending_target_embedding_weight = torch.ones((10, 4))
        tr_dist._pending_target_embedding_weight_step = 2
        tr_dist._applied_target_embedding_weight_step = None
        w_dist._prepared_training_plan_id = "p-1"
        w_dist._prepared_training_data_version = 2
        w_dist._prepared_training_target_version = 2
        w_dist._prepared_training_activation_elapsed_sec = 0.0
        w_dist._prepared_training_preflight_elapsed_sec = 0.0
        w_dist._prepared_training_ready_ts = 0.0
        step_called = False

        async def fail_if_trained(*_a, **_kw):
            nonlocal step_called
            step_called = True
            return True

        tr_dist.training_step = fail_if_trained
        with pytest.raises(ValueError, match="vocabulary expansion is unsupported"):
            await w_dist.train_drafter({**dist_plan, "max_batches": 1})
        assert step_called is False

        # 6) R2-P1-01 two-step asymmetric regression (interval=2):
        #    Step 2 rejects rank 1 on preflight -> abort clears pending symmetrically to
        #    [False, False] -> Step 3 runs cleanly with symmetric [False, False].
        #    Even without abort, non-due Step 3 rejects leftover pending fail-closed.
        tr_r0 = _make_trainer()
        tr_r1 = _make_trainer()
        for tr_r in (tr_r0, tr_r1):
            tr_r.training_device_mesh = object()
            tr_r._target_embedding_sync_config = TargetEmbeddingSyncConfig(
                enabled=True, interval=2
            )
            tr_r.optimizer_steps_total = 0
            tr_r._last_activation_stage_timings = {}
            tr_r._last_cleanup_stage_timings = {}
            tr_r._gpu_transfer_metrics = {}
            tr_r._last_target_embedding_sync_metrics = {}
            tr_r.clear_pending_publish_state_dict = lambda: None
            tr_r.reset_training_metrics = lambda: None
            tr_r.get_training_metrics = lambda: {}
            tr_r.get_training_data_stats = lambda: None
            tr_r.finalize_training_data_reservation = lambda _pid, consume=False: 0

            async def _act(*, apply_pending_embeddings: bool = True):
                assert apply_pending_embeddings is False
                return True

            tr_r.activate_training_model = _act

        # Inject asymmetric pending state at step 2: [True, False]
        tr_r0._pending_target_embedding_weight = torch.full((6, 4), 7.0)
        tr_r0._pending_target_embedding_weight_step = 2
        tr_r1._pending_target_embedding_weight = None
        tr_r1._pending_target_embedding_weight_step = None

        w_r0 = _make_worker(tr_r0)
        w_r0._rank = 0
        w_r0.is_global_publish_leader = True
        w_r0._speco_rl_insight_labels = lambda: {}
        w_r0._speco_emit_rl_insight_worker_metrics = lambda _r, _l: None
        w_r0._should_keep_drafter_training_hot = lambda *_a, **_kw: False
        w_r1 = _make_worker(tr_r1)
        w_r1._rank = 1
        w_r1.is_global_publish_leader = False
        w_r1._speco_rl_insight_labels = lambda: {}
        w_r1._speco_emit_rl_insight_worker_metrics = lambda _r, _l: None
        w_r1._should_keep_drafter_training_hot = lambda *_a, **_kw: False

        plan_s2 = {
            "launch": True,
            "plan_id": "p-step2",
            "execution_strategy": "sync",
            "source_global_step": 2,
            "required_target_version": 2,
            "data_version": 2,
            "min_batches": 1,
            "max_batches": 0,
            "worker_snapshots": {
                "0": {
                    "worker_incarnation": "inc-1",
                    "buffer_version": 1,
                    "data_version": 2,
                    "trainable_samples": 1,
                },
                "1": {
                    "worker_incarnation": "inc-1",
                    "buffer_version": 1,
                    "data_version": 2,
                    "trainable_samples": 1,
                },
            },
        }
        pre2_r0 = await w_r0.preflight_drafter_training(plan_s2)
        pre2_r1 = await w_r1.preflight_drafter_training(plan_s2)
        assert pre2_r0["ready"] is True
        assert (
            pre2_r1["ready"] is False
            and pre2_r1["reason"] == "target_embedding_version_mismatch"
        )

        # Defensive check: BEFORE abort, non-due Step 3 still rejects rank 0 fail-closed
        w_r0.last_global_step = 3
        w_r1.last_global_step = 3
        tr_r0._target_lm_head_weight_step = 3
        tr_r1._target_lm_head_weight_step = 3
        tr_r0.get_training_data_status = lambda **_kw: {
            "data_version": 3,
            "trainable_batches": 1,
            "trainable_samples": 1,
        }
        tr_r1.get_training_data_status = lambda **_kw: {
            "data_version": 3,
            "trainable_batches": 1,
            "trainable_samples": 1,
        }
        plan_s3 = {
            **plan_s2,
            "plan_id": "p-step3",
            "source_global_step": 3,
            "required_target_version": 3,
            "data_version": 3,
            "worker_snapshots": {
                "0": {
                    "worker_incarnation": "inc-1",
                    "buffer_version": 1,
                    "data_version": 3,
                    "trainable_samples": 1,
                },
                "1": {
                    "worker_incarnation": "inc-1",
                    "buffer_version": 1,
                    "data_version": 3,
                    "trainable_samples": 1,
                },
            },
        }
        pre3_unaborted = await w_r0.preflight_drafter_training(plan_s3)
        assert (
            pre3_unaborted["ready"] is False
            and pre3_unaborted["reason"] == "unexpected_pending_target_embedding"
        )

        # Normal path: aborting step 2 clears pending symmetrically to [False, False]
        await w_r0.abort_drafter_training_preflight("p-step2")
        await w_r1.abort_drafter_training_preflight("p-step2")
        assert [
            tr_r0._pending_target_embedding_weight is not None,
            tr_r1._pending_target_embedding_weight is not None,
        ] == [False, False]

        # Step 3 now passes preflight and enters train_drafter symmetrically ([False, False])
        assert (await w_r0.preflight_drafter_training(plan_s3))["ready"] is True
        assert (await w_r1.preflight_drafter_training(plan_s3))["ready"] is True
        await w_r0.train_drafter(plan_s3)
        await w_r1.train_drafter(plan_s3)

    asyncio.run(_run())


def test_checkpoint_resume_equivalence_and_no_preadmission_stage(tmp_path: Path):
    """P1-05: No pre-admission embedding staging; pending embeddings materialize on checkpoint."""
    # 1) _speco_on_before_actor_update does not sync embeddings before scheduler admission
    driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    driver.config = OmegaConf.create(
        {
            "trainer": {
                "v1": {"trainer_mode": "sync", "sync": {"parameter_sync_step": 1}}
            },
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "sync_target_embeddings_interval": 2,
                            "collect_hidden_states_from_vllm": True,
                        }
                    }
                }
            },
        }
    )
    driver.global_steps = 2
    driver._speco_rollout_collected_target = (2, 2)
    driver._speco_rollout_idle_worker_enabled = lambda: False
    driver._speco_drafter_training_config = (
        lambda: driver.config.actor_rollout_ref.rollout.drafter.training
    )
    driver._speco_drafter_schedule_config = lambda: SimpleNamespace()
    driver._speco_drafter_schedule_context = lambda: SimpleNamespace()
    driver._speco_start_target_lm_head_weight_sync = lambda _plan: (
        {"drafter/target_lm_head_synced": 1},
        None,
    )
    embed_sync_calls = 0

    def fail_preadmission_sync(_plan=None):
        nonlocal embed_sync_calls
        embed_sync_calls += 1
        raise AssertionError("embedding sync must not run before scheduler admission")

    @dataclass(frozen=True)
    class _FakeEvent:
        training_plan: object
        metrics: dict

    driver._speco_sync_target_embeddings_weight = fail_preadmission_sync
    fake_scheduler = SimpleNamespace(
        on_before_actor_update=lambda _ctx: _FakeEvent(
            training_plan=SimpleNamespace(launch=False), metrics={}
        )
    )
    driver._speco_get_drafter_scheduler = lambda: fake_scheduler
    driver._speco_on_before_actor_update()
    assert embed_sync_calls == 0

    # 2) save_checkpoint materializes any pending embedding so uninterrupted == resumed
    tr = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    tr.backend = SimpleNamespace(trains_draft_embeddings=False)
    tr.model = _ToyDrafter(vocab=6, dim=4)
    with torch.no_grad():
        tr.model.embed_tokens.weight.fill_(1.0)
    tr.checkpoint_dir = str(tmp_path)
    tr.rollout_dp_rank = 0
    tr.training_device_mesh = None
    tr._training_device_resident = True
    tr._pending_target_embedding_weight = torch.full((6, 4), 4.0)
    tr._pending_target_embedding_weight_step = 2
    tr._applied_target_embedding_weight_step = None
    tr._has_ever_applied_target_embedding = False
    tr._pending_full_checkpoint_future = None
    tr._dump_ep_expert_slices_or_fail = lambda _p: None
    tr._use_flattened_drafter_fsdp_mesh = lambda: False
    tr._use_replica_local_bubble_group = lambda: False
    tr._is_checkpoint_leader = lambda: False
    tr._sync_checkpoint_phase_error = lambda _err, _phase: None
    tr._save_optimizer_checkpoint = lambda _p: {}
    saved_snapshots: list[tuple[torch.Tensor, int | None]] = []

    def fake_save_async(_step, _opt, defer_completion=False):
        saved_snapshots.append(
            (
                tr.model.embed_tokens.weight.detach().clone(),
                tr._applied_target_embedding_weight_step,
            )
        )
        return None

    tr._save_checkpoint_async = fake_save_async
    tr.save_checkpoint(step=2, wait=True)
    assert len(saved_snapshots) == 1
    saved_w, saved_step = saved_snapshots[0]
    assert float(saved_w.mean().item()) == pytest.approx(4.0)
    assert saved_step == 2
    assert tr._pending_target_embedding_weight is None
    assert float(tr.model.embed_tokens.weight.mean().item()) == pytest.approx(4.0)

    # 3) R2-P1-02: 4-rank reshaped FSDP2 (world_size=4, fsdp_shard_size=2, shard
    #    groups [[0,1], [2,3]], rollout_dp_rank=0..3) — ALL 4 ranks materialize
    #    pending embeddings BEFORE not_checkpoint_replica early return.
    materialized_ranks: list[int] = []
    checkpoint_returns: list[dict[str, object]] = []
    trainers_4: list[DrafterBaseTrainer] = []
    for rank in range(4):
        tr_r = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
        tr_r.backend = SimpleNamespace(trains_draft_embeddings=False)
        tr_r.model = _ToyDrafter(vocab=6, dim=4)
        with torch.no_grad():
            tr_r.model.embed_tokens.weight.fill_(1.0)
        tr_r.checkpoint_dir = str(tmp_path / "ckpt_4rank")
        tr_r.rollout_dp_rank = rank
        tr_r.training_device_mesh = None
        tr_r.fsdp_device_mesh = None
        tr_r._pending_target_embedding_weight = torch.full((6, 4), 4.0)
        tr_r._pending_target_embedding_weight_step = 2
        tr_r._applied_target_embedding_weight_step = None
        tr_r._has_ever_applied_target_embedding = False
        tr_r._pending_full_checkpoint_future = None
        tr_r._dump_ep_expert_slices_or_fail = lambda _p: None
        tr_r._use_flattened_drafter_fsdp_mesh = lambda: False
        tr_r._use_replica_local_bubble_group = lambda: False
        tr_r._is_checkpoint_leader = lambda r=rank: r == 0
        tr_r._sync_checkpoint_phase_error = lambda _err, _phase: None
        tr_r._save_optimizer_checkpoint = lambda _p: {}
        tr_r._save_checkpoint_async = lambda _step, _opt, defer_completion=False: None

        orig_apply = tr_r._apply_pending_target_embedding_weight

        def tracked_apply(*, record_for_training_rpc=True, _orig=orig_apply, _r=rank):
            materialized_ranks.append(_r)
            return _orig(record_for_training_rpc=record_for_training_rpc)

        tr_r._apply_pending_target_embedding_weight = tracked_apply
        trainers_4.append(tr_r)

    for tr_r in trainers_4:
        checkpoint_returns.append(tr_r.save_checkpoint(step=2, wait=True))

    # All 4 ranks (including shard-group peers rank 1, 2, 3) materialized before return
    assert materialized_ranks == [0, 1, 2, 3]
    assert checkpoint_returns[0]["saved"] is True
    for r in (1, 2, 3):
        assert checkpoint_returns[r]["reason"] == "not_checkpoint_replica"
    for tr_r in trainers_4:
        assert tr_r._pending_target_embedding_weight is None
        assert tr_r._applied_target_embedding_weight_step == 2
        assert float(tr_r.model.embed_tokens.weight.mean().item()) == pytest.approx(4.0)


def test_export_actor_embedding_weight_strategies(monkeypatch):
    # 1) Non-actor worker returns None
    assert export_actor_embedding_weight(SimpleNamespace(_is_actor=False)) is None

    # 2) Megatron engine path: rank 0 extracts embed_tokens, rank 1 drains PP generator
    emb = torch.ones((6, 4), dtype=torch.float32) * 5.0
    drained = False

    def make_gen():
        nonlocal drained
        yield ("lm_head.weight", torch.zeros((6, 4)))
        yield ("model.embed_tokens.weight", emb)
        drained = True

    megatron_cfg = OmegaConf.create({"actor": {"strategy": "megatron"}})
    worker_r0 = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config=megatron_cfg,
        actor=SimpleNamespace(
            engine=SimpleNamespace(
                get_per_tensor_param=lambda **_kw: (make_gen(), None)
            )
        ),
    )
    snap0 = export_actor_embedding_weight(worker_r0)
    assert snap0 is not None and snap0["export_strategy"] == "engine_full_param"
    torch.testing.assert_close(snap0["weight"], emb)

    drained = False
    worker_r1 = SimpleNamespace(
        _is_actor=True,
        rank=1,
        config=megatron_cfg,
        actor=SimpleNamespace(
            engine=SimpleNamespace(
                get_per_tensor_param=lambda **_kw: (make_gen(), None)
            )
        ),
    )
    assert export_actor_embedding_weight(worker_r1) is None
    assert drained is True

    # 3) P2-02: VeOmni embedding export preserves existing residency and keep_model_on_device
    veomni_events: list[str] = []
    fake_veomni_utils = SimpleNamespace(
        load_veomni_model_to_gpu=lambda _m: veomni_events.append("load"),
        offload_veomni_model_to_cpu=lambda _m: veomni_events.append("offload"),
    )
    monkeypatch.setitem(
        sys.modules, "verl.workers.engine.veomni.utils", fake_veomni_utils
    )
    veomni_cfg = OmegaConf.create({"actor": {"strategy": "veomni"}})

    class _ResidentEmbed(nn.Module):
        def __init__(self, device_type: str):
            super().__init__()
            self.embed_tokens = nn.Embedding(6, 4)
            with torch.no_grad():
                self.embed_tokens.weight.fill_(2.5)
            self._fake_dev_type = device_type

        def parameters(self, recurse=True):
            if self._fake_dev_type != "cpu":
                return iter(
                    [SimpleNamespace(device=SimpleNamespace(type=self._fake_dev_type))]
                )
            return super().parameters(recurse=recurse)

    # Already resident on accelerator -> 0 loads, 0 offloads (preserves LM-head keep-on-device)
    veomni_events.clear()
    resident_worker = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config=veomni_cfg,
        actor=SimpleNamespace(
            engine=SimpleNamespace(_is_offload_param=True, module=_ResidentEmbed("npu"))
        ),
    )
    snap_res = export_actor_embedding_weight(resident_worker)
    assert snap_res is not None and snap_res["export_strategy"] == "veomni_direct"
    assert veomni_events == []

    # Offloaded on CPU with keep_model_on_device=True -> 1 load, 0 offloads
    veomni_events.clear()
    cpu_worker = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config=veomni_cfg,
        actor=SimpleNamespace(
            engine=SimpleNamespace(_is_offload_param=True, module=_ResidentEmbed("cpu"))
        ),
    )
    export_actor_embedding_weight(cpu_worker, keep_model_on_device=True)
    assert veomni_events == ["load"]

    # Offloaded on CPU with keep_model_on_device=False -> 1 load, 1 offload
    veomni_events.clear()
    export_actor_embedding_weight(cpu_worker, keep_model_on_device=False)
    assert veomni_events == ["load", "offload"]

    # 3) VeOmni direct path restores CPU offload in finally
    events: list[str] = []
    fake_veomni = SimpleNamespace(
        load_veomni_model_to_gpu=lambda _m: events.append("load"),
        offload_veomni_model_to_cpu=lambda _m: events.append("offload"),
    )
    monkeypatch.setitem(sys.modules, "verl.workers.engine.veomni.utils", fake_veomni)
    veomni_mod = _ToyDrafter(vocab=6, dim=4)
    veomni_worker = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config=OmegaConf.create({"actor": {"strategy": "veomni"}}),
        actor=SimpleNamespace(
            engine=SimpleNamespace(module=veomni_mod, _is_offload_param=True)
        ),
    )
    veomni_snap = export_actor_embedding_weight(veomni_worker)
    assert veomni_snap is not None and veomni_snap["export_strategy"] == "veomni_direct"
    assert events == ["load", "offload"]


def test_r3_partial_ack_cleanup_preflight_rollback_and_asymmetric_pending_rejection():
    """R3-P1-01 & R3-P1-02: Partial ACK/dispatch cleanup, abort rollback, mixed pending guard."""

    def _make_distributed_pair(
        *, step: int = 4, applied_step: int = 2
    ) -> tuple[list[DrafterBaseTrainer], list[SpecoWorker]]:
        trainers: list[DrafterBaseTrainer] = []
        workers: list[SpecoWorker] = []
        for rank in (0, 1):
            tr = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
            tr.backend = SimpleNamespace(trains_draft_embeddings=False)
            tr.model = _ToyDrafter(vocab=6, dim=4)
            with torch.no_grad():
                tr.model.embed_tokens.weight.fill_(1.0)
            tr.training_device_mesh = object()
            tr._target_embedding_sync_config = TargetEmbeddingSyncConfig(
                enabled=True, interval=2
            )
            tr._pending_target_embedding_weight = None
            tr._pending_target_embedding_weight_step = None
            tr._applied_target_embedding_weight_step = applied_step
            tr._has_ever_applied_target_embedding = True
            tr._last_target_embedding_sync_metrics = {}
            tr._target_lm_head_weight_step = step
            tr._training_device_resident = False
            tr.buffer_version = 1
            tr.optimizer_steps_total = 0
            tr._last_activation_stage_timings = {}
            tr._last_cleanup_stage_timings = {}
            tr._gpu_transfer_metrics = {}
            tr.get_training_data_status = lambda **_kw: {
                "data_version": step,
                "trainable_batches": 1,
                "trainable_samples": 1,
            }
            tr.release_training_data_reservation = lambda _pid: None
            tr.clear_pending_publish_state_dict = lambda: None
            tr.reset_training_metrics = lambda: None
            tr.get_training_metrics = lambda: {}
            tr.get_training_data_stats = lambda: None
            tr.finalize_training_data_reservation = lambda _pid, consume=False: 0

            async def _act(*, apply_pending_embeddings: bool = True):
                assert apply_pending_embeddings is False
                return True

            async def _cleanup(**_kw):
                return None

            tr.activate_training_model = _act
            tr.cleanup_training = _cleanup

            w = SpecoWorker.__new__(SpecoWorker)
            w._rank = rank
            w.worker_incarnation = f"inc-{rank}"
            w.device_name = "cpu"
            w.enable_drafter = True
            w.enable_drafter_training = True
            w.in_drafter_train_group = True
            w.is_drafter_group_leader = rank == 0
            w.trainer = tr
            w.is_global_publish_leader = rank == 0
            w.last_global_step = step
            w._active_drafter_training_plan_id = None
            w._prepared_training_plan_id = None
            w._prepared_training_data_version = None
            w._prepared_training_target_version = None
            w._prepared_training_activation_elapsed_sec = 0.0
            w._prepared_training_preflight_elapsed_sec = 0.0
            w._prepared_training_ready_ts = None
            w._prepared_activation_started_resident = False
            w._prepared_activation_stage_timings = {}
            w._prepared_cost_interval = None
            w._drafter_reclaim_requested = False
            w._drafter_reclaim_received_perf = None
            w._drafter_reclaim_received_ts = None
            w._drafter_reclaim_source = None
            w._reclaim_control_lock = contextmanager(lambda: (yield))
            w._use_replica_local_idle_training = lambda: False
            w._use_versioned_target_lm_head = lambda: False
            w._bubble_cost_clock = SimpleNamespace(now=lambda: 0.0)
            w._speco_rl_insight_labels = lambda: {}
            w._speco_emit_rl_insight_worker_metrics = lambda _r, _l: None
            w._should_keep_drafter_training_hot = lambda *_a, **_kw: False
            w.training_group_ranks = (0, 1)
            w.sync_collective_ranks = (0, 1)
            w.full_collective_ranks = (0, 1)
            w.replica_rank = 0
            trainers.append(tr)
            workers.append(w)
        return trainers, workers

    def _make_driver(
        workers: list[SpecoWorker],
        *,
        sync_fn,
        export_counter: list[int],
        weight_value: float = 9.0,
    ) -> SpecoRayPPOTrainer:
        driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
        driver.global_steps = 4
        driver.device_name = "cpu"
        driver.config = OmegaConf.create(
            {"actor_rollout_ref": {"actor": {"strategy": "fsdp"}}}
        )
        driver._target_embedding_sync_config = TargetEmbeddingSyncConfig(
            enabled=True, interval=2
        )
        driver._speco_last_embedding_sync_step = 2
        driver._speco_prev_embedding_sync_step = None
        driver._speco_pending_embedding_sync_step = None
        driver._speco_drafter_frozen = False
        driver._speco_target_embedding_sync_enabled = lambda: True
        driver._speco_set_drafter_global_step = lambda: None
        driver._speco_dspark_history_enabled = lambda: False
        driver._speco_start_target_lm_head_weight_sync = lambda _plan: ({}, None)
        driver._speco_rollout_idle_worker_enabled = lambda: False
        driver._speco_invalidate_v1_drafter_park = lambda: None
        driver._ray_get_if_needed = lambda x: x
        driver._first_non_null = lambda seq: next(
            (x for x in seq if x is not None), None
        )

        def _get_actor_emb(**_kw):
            export_counter[0] += 1
            return [
                {
                    "weight": torch.full((6, 4), weight_value),
                    "name": "model.embed_tokens.weight",
                }
            ]

        driver._speco_actor_rollout_method = lambda _name: _get_actor_emb
        driver.speco_sync_target_embeddings_weight = sync_fn
        driver.drafter_wg = SimpleNamespace(
            preflight_drafter_training=lambda payload: [
                asyncio.run(w.preflight_drafter_training(payload)) for w in workers
            ],
            abort_drafter_training_preflight=lambda plan_id: [
                asyncio.run(w.abort_drafter_training_preflight(plan_id))
                for w in workers
            ],
            train_drafter=lambda payload: [
                asyncio.run(w.train_drafter(payload)) for w in workers
            ],
        )
        return driver

    def _make_plan(
        *,
        plan_id: str,
        buf_v0: int = 1,
        buf_v1: int = 1,
        step: int = 4,
    ) -> TrainingPlan:
        return TrainingPlan(
            launch=True,
            reason="training_ready",
            interval_matched=True,
            execution_strategy=DrafterExecutionStrategy.SYNC,
            source_global_step=step,
            max_batches=0,
            publish_after_success=False,
            min_batches=1,
            data_version=step,
            required_target_version=step,
            plan_id=plan_id,
            worker_snapshots={
                "0": {
                    "worker_incarnation": "inc-0",
                    "buffer_version": buf_v0,
                    "data_version": step,
                    "trainable_samples": 1,
                },
                "1": {
                    "worker_incarnation": "inc-1",
                    "buffer_version": buf_v1,
                    "data_version": step,
                    "trainable_samples": 1,
                },
            },
            target_worker_ids=(),
        )

    # 1) R3-P1-01: Partial ACK (2 workers, 1 ACK, empty target_worker_ids) AND dispatch
    #    exception both clear staged pending weights across ALL workers to [None, None]
    #    and never advance driver._speco_last_embedding_sync_step.
    trainers_1, workers_1 = _make_distributed_pair(step=4, applied_step=2)
    exports_1 = [0]

    def partial_ack_sync(payload, global_step=None):
        ack0 = workers_1[0].sync_target_embeddings_weight(
            payload, global_step=global_step
        )
        # Rank 1 never received / did not ACK -> only 1 result returned
        return [ack0]

    driver_1 = _make_driver(
        workers_1, sync_fn=partial_ack_sync, export_counter=exports_1
    )
    plan_1 = _make_plan(plan_id="p-partial-ack")
    with pytest.raises(RuntimeError, match="incomplete worker acknowledgements"):
        driver_1._speco_sync_target_embeddings_weight(plan_1)
    assert [tr._pending_target_embedding_weight for tr in trainers_1] == [None, None]
    assert [tr._pending_target_embedding_weight_step for tr in trainers_1] == [
        None,
        None,
    ]
    assert driver_1._speco_last_embedding_sync_step == 2

    def dispatch_fail_sync(payload, global_step=None):
        trainers_1[0].sync_target_embeddings_weight(
            payload["weight"], global_step=global_step
        )
        raise RuntimeError("simulated worker rpc drop")

    driver_1.speco_sync_target_embeddings_weight = dispatch_fail_sync
    with pytest.raises(RuntimeError, match="simulated worker rpc drop"):
        driver_1._speco_sync_target_embeddings_weight(plan_1)
    assert [tr._pending_target_embedding_weight for tr in trainers_1] == [None, None]
    assert driver_1._speco_last_embedding_sync_step == 2

    # 2) R3-P1-02A: Full ACK step 4 -> rank 1 rejects buffer_version_changed -> abort
    #    clears all worker pending AND rolls back driver._speco_last_embedding_sync_step
    #    -> retrying step 4 re-exports and succeeds cleanly.
    trainers_2, workers_2 = _make_distributed_pair(step=4, applied_step=2)
    exports_2 = [0]

    def full_sync_2(payload, global_step=None):
        return [
            w.sync_target_embeddings_weight(payload, global_step=global_step)
            for w in workers_2
        ]

    driver_2 = _make_driver(
        workers_2, sync_fn=full_sync_2, export_counter=exports_2, weight_value=9.0
    )
    submit_count_2 = [0]

    def tracked_submit_2(payload):
        submit_count_2[0] += 1
        return driver_2.speco_train_drafter(payload)

    executor_2 = CallbackDrafterWorkerExecutor(
        submit=tracked_submit_2,
        resolve=driver_2._ray_get_if_needed,
        inspect_data=lambda *_a, **_kw: [],
        prepare=driver_2._speco_prepare_drafter_training_rpc,
        activate=lambda: [],
        preflight=driver_2.speco_preflight_drafter_training,
        abort_preflight=driver_2.speco_abort_drafter_training_preflight,
    )
    plan_4a = _make_plan(plan_id="p-step4-attempt1", buf_v0=1, buf_v1=1, step=4)
    driver_2._speco_prepare_drafter_training_rpc(plan_4a)
    assert exports_2[0] == 1
    assert driver_2._speco_last_embedding_sync_step == 4
    assert [tr._pending_target_embedding_weight_step for tr in trainers_2] == [4, 4]

    # Rank 1 buffer version drifts before preflight
    trainers_2[1].buffer_version = 2
    rt_state_2 = DrafterRuntimeState()
    out_4a = SyncExecutionStrategy().execute(
        plan_4a, executor=executor_2, runtime_state=rt_state_2
    )
    assert out_4a.launched is False
    assert out_4a.reason == "worker_preflight_failed"
    assert submit_count_2[0] == 0
    assert [tr._pending_target_embedding_weight for tr in trainers_2] == [None, None]
    assert driver_2._speco_last_embedding_sync_step == 2
    assert driver_2._speco_pending_embedding_sync_step is None
    train_out_4a = TrainingOutcome.from_execution(
        out_4a, runtime_state=rt_state_2, plan=plan_4a
    )
    assert train_out_4a.trained is False
    assert train_out_4a.reason == "worker_preflight_failed"

    # Retry step 4 with updated buffer snapshot -> re-exports and applies on both ranks
    plan_4b = _make_plan(plan_id="p-step4-attempt2", buf_v0=1, buf_v1=2, step=4)
    driver_2._speco_prepare_drafter_training_rpc(plan_4b)
    assert exports_2[0] == 2
    assert driver_2._speco_last_embedding_sync_step == 4
    assert [tr._pending_target_embedding_weight_step for tr in trainers_2] == [4, 4]

    out_4b = SyncExecutionStrategy().execute(
        plan_4b, executor=executor_2, runtime_state=rt_state_2
    )
    assert out_4b.launched is True
    assert out_4b.reason == "completed"
    assert submit_count_2[0] == 1
    assert driver_2._speco_last_embedding_sync_step == 4
    assert driver_2._speco_pending_embedding_sync_step is None
    assert [tr._pending_target_embedding_weight for tr in trainers_2] == [None, None]
    assert [tr._applied_target_embedding_weight_step for tr in trainers_2] == [4, 4]
    for tr in trainers_2:
        assert float(tr.model.embed_tokens.weight.mean().item()) == pytest.approx(9.0)

    # 3) R3-P1-02B: Mixed staged (rank 0 pending=4) + already-applied (rank 1 pending=None,
    #    applied=4) on the same due version must be rejected as asymmetric at preflight,
    #    calling abort + rolling back driver dedup and NEVER submitting training.
    trainers_3, workers_3 = _make_distributed_pair(step=4, applied_step=2)
    trainers_3[0]._pending_target_embedding_weight = torch.full((6, 4), 11.0)
    trainers_3[0]._pending_target_embedding_weight_step = 4
    trainers_3[1]._pending_target_embedding_weight = None
    trainers_3[1]._pending_target_embedding_weight_step = None
    trainers_3[1]._applied_target_embedding_weight_step = 4

    driver_3 = _make_driver(
        workers_3, sync_fn=lambda *_a, **_kw: [], export_counter=[0]
    )
    driver_3._speco_prev_embedding_sync_step = 2
    driver_3._speco_last_embedding_sync_step = 4
    driver_3._speco_pending_embedding_sync_step = 4
    submit_count_3 = [0]

    def fail_if_submitted(payload):
        submit_count_3[0] += 1
        raise AssertionError("submit_training must not run on asymmetric pending state")

    executor_3 = CallbackDrafterWorkerExecutor(
        submit=fail_if_submitted,
        resolve=driver_3._ray_get_if_needed,
        inspect_data=lambda *_a, **_kw: [],
        prepare=driver_3._speco_prepare_drafter_training_rpc,
        activate=lambda: [],
        preflight=driver_3.speco_preflight_drafter_training,
        abort_preflight=driver_3.speco_abort_drafter_training_preflight,
    )
    plan_mixed = _make_plan(plan_id="p-step4-mixed", step=4)
    rt_state_mixed = DrafterRuntimeState()
    out_mixed = SyncExecutionStrategy().execute(
        plan_mixed, executor=executor_3, runtime_state=rt_state_mixed
    )
    assert out_mixed.launched is False
    assert out_mixed.reason == "asymmetric_pending_target_embedding"
    train_out_mixed = TrainingOutcome.from_execution(
        out_mixed, runtime_state=rt_state_mixed, plan=plan_mixed
    )
    assert train_out_mixed.trained is False
    assert train_out_mixed.reason == "asymmetric_pending_target_embedding"
    assert submit_count_3[0] == 0
    assert [tr._pending_target_embedding_weight for tr in trainers_3] == [None, None]
    assert driver_3._speco_last_embedding_sync_step == 2
    assert driver_3._speco_pending_embedding_sync_step is None

    # Same guard also holds for RolloutIdleWorkerExecutionStrategy
    trainers_3[0]._pending_target_embedding_weight = torch.full((6, 4), 11.0)
    trainers_3[0]._pending_target_embedding_weight_step = 4
    driver_3._speco_prev_embedding_sync_step = 2
    driver_3._speco_last_embedding_sync_step = 4
    driver_3._speco_pending_embedding_sync_step = 4
    out_idle_mixed = RolloutIdleWorkerExecutionStrategy().execute(
        plan_mixed, executor=executor_3, runtime_state=DrafterRuntimeState()
    )
    assert out_idle_mixed.launched is False
    assert out_idle_mixed.reason == "asymmetric_pending_target_embedding"
    assert submit_count_3[0] == 0
    assert [tr._pending_target_embedding_weight for tr in trainers_3] == [None, None]
    assert driver_3._speco_last_embedding_sync_step == 2
