# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Small, real DSpark MLA models and synthetic training inputs for CPU tests."""

import torch

from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
from verl_speco.models.dflash.draft_attention import (
    inspect_target_attention,
    select_draft_attention,
)
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


def make_mla_training_model(shape="tiny", confidence=True, algorithm="dspark"):
    if shape == "tiny":
        dims = dict(
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
        )
    else:
        # Preserve GLM projection/head dimensions while reducing hidden width,
        # layer count, query-head count and vocabulary for local CPU execution.
        target = dict(
            num_hidden_layers=4,
            num_attention_heads=2,
            q_lora_rank=2048,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=0 if shape == "glm_zero_rope" else 64,
            v_head_dim=256,
        )
        dims = select_draft_attention(
            inspect_target_attention(target), draft_model="dspark", mode="target"
        ).config_kwargs
    config_cls = DSparkConfig if algorithm == "dspark" else DFlashConfig
    head_options = (
        dict(
            markov_rank=4,
            markov_head_type="vanilla",
            enable_confidence_head=confidence,
            confidence_head_alpha=0.2 if confidence else 0.0,
            confidence_head_with_markov=True,
        )
        if algorithm == "dspark"
        else {}
    )
    config = config_cls(
        draft_attn="mla",
        block_size=2,
        num_anchors=2,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        vocab_size=16,
        num_target_layers=4,
        target_num_hidden_layers=4,
        target_hidden_size=8,
        num_context_layers=1,
        target_layer_ids=[1],
        mask_token_id=15,
        max_position_embeddings=32,
        **head_options,
        **dims,
    )
    model_cls = DSparkDraftModel if algorithm == "dspark" else DFlashDraftModel
    return wrap_mla_draft(model_cls(config))


def wrap_mla_draft(draft):
    draft.freeze_embedding()
    if draft.config.model_type == "dflash":
        return DFlashTrainingModel(
            draft,
            block_size=draft.config.block_size,
            num_anchors=draft.config.num_anchors,
        )
    return DSparkTrainingModel(
        draft_model=draft,
        block_size=draft.config.block_size,
        num_anchors=draft.config.num_anchors,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=draft.config.confidence_head_alpha,
        distribution_loss_impl="eager",
    )


def mla_training_inputs():
    return dict(
        input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        hidden_states_list=[torch.randn(1, 9, 8)],
        loss_mask=torch.ones(1, 9),
        lm_head_weight=torch.randn(16, 8),
        target_last_hidden_states=torch.randn(1, 9, 8),
    )
