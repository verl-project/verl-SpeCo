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
from __future__ import annotations

import torch.nn as nn

from verl_speco.models.dflash import DFlashDraftModel

from .configuration_domino import DominoConfig


class _PrefixGRU(nn.GRU):
    """GRU whose cuDNN weight packing never rebinds the lent flat weights.

    FSDP/FSDP2 lend parameter views to the module for each forward. The base
    ``nn.GRU`` calls ``flatten_parameters()`` from ``forward``; on CUDA, cuDNN
    repacks ``_flat_weights`` into a private buffer, so subsequent forwards keep
    reading the pre-optimizer-step storage while the optimizer updates the
    sharded parameters. That fails silently: loss still decreases because the
    other parameters train. Disable the packing and let the GRU consume the
    current weight views directly.
    """

    def flatten_parameters(self) -> None:
        # cuDNN packing rebinds each weight to a private buffer; a sharding
        # runtime lends views of its own storage, which would then go stale.
        return


class DominoDraftModel(DFlashDraftModel):
    """DFlash block drafter plus the Domino causal correction head.

    Adds two modules on top of the DFlash backbone (both faithful to the
    AutoModel ``projector_type='domino'`` build in ``draft_qwen3.py``):

    - ``prefix_gru``: a single-layer GRU over the block's previous-token
      embeddings, producing a causal state for each block position.
    - ``embed_proj``: a low-rank MLP over ``[backbone hidden | GRU state]`` that
      emits a full-vocabulary logit delta added to the parallel base logits.

    The head is applied by the training wrapper (``DominoTrainingModel``), mirroring
    how DSpark keeps the Markov head callable but applies the bias in the trainer.
    """

    config_class = DominoConfig

    def __init__(self, config: DominoConfig):
        super().__init__(config)
        self.projector_type = str(getattr(config, "projector_type", "domino"))
        self.pure_draft_prefix_len = int(getattr(config, "pure_draft_prefix_len", 1))
        self.shift_label = bool(getattr(config, "shift_label", True))
        self.emb_dim = int(getattr(config, "emb_dim", 256))
        self.gru_hidden_dim = int(getattr(config, "gru_hidden_dim", 1024))

        self.prefix_gru = _PrefixGRU(
            input_size=config.hidden_size,
            hidden_size=self.gru_hidden_dim,
            num_layers=1,
            batch_first=True,
            bias=False,
        )
        self.embed_proj = nn.Sequential(
            nn.Linear(
                config.hidden_size + self.gru_hidden_dim, self.emb_dim, bias=False
            ),
            nn.SiLU(),
            nn.Linear(self.emb_dim, config.vocab_size, bias=False),
        )


__all__ = ["DominoConfig", "DominoDraftModel"]
