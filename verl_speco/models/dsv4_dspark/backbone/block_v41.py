# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DeepSeek-V4.1 draft decoder block (delayed mHC residual flow).

Same sublayer structure as :class:`MhcDecoderBlock` (latent attention + MoE), but
the mHC hyper-connections use the *delayed* dataflow: the placement of a
sublayer's output (its post/comb) is deferred to the next sublayer's pre, and
the collapse coefficient is threaded across sublayers (see ``delayed_hyper``).
"""

from __future__ import annotations

import os
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from verl.utils.device import get_device_name

from .attention import LatentAttention
from .delayed_hyper import hc_collapse, mhc_pre_delayed
from .hyper import HyperConnection, place
from .moe import MoE
from .norm import RMSNorm

_FWD_PROF = os.environ.get("DSPARK_PROFILE_FWD") == "1"
_FWD_PROF_MS = float(os.environ.get("DSPARK_PROFILE_FWD_MS", "2000"))


def _device_synchronize():
    device = get_device_name()
    if device == "npu":
        torch.npu.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _prof(tag, fn):
    if not _FWD_PROF:
        return fn()
    _device_synchronize()
    _t0 = time.perf_counter()
    out = fn()
    _device_synchronize()
    _dt = (time.perf_counter() - _t0) * 1000.0
    if _dt > _FWD_PROF_MS:
        print(f"[FWD_PROF] {tag}: {_dt:.0f} ms", flush=True)
    return out


def run_delayed_backbone(
    layers,
    streams: torch.Tensor,
    context_feature: torch.Tensor,
    block_freqs: torch.Tensor,
    context_freqs: torch.Tensor,
    attn_bias: torch.Tensor | None,
    checkpointing: bool = False,
) -> torch.Tensor:
    """Run the delayed-mHC layer loop and collapse with the last FFN pre-mix.

    Standalone pure-torch function (no transformers/modeling imports) so the
    V4.1 model-level state threading — the deferred placement, the
    incoming-vs-produced pre-mix, and the final last-FFN-pre collapse — is
    testable directly instead of only through a hand-copied transcription.
    ``DSV4DSparkDraftModel._run_backbone_v41`` is a thin wrapper over this.
    """
    layer_list = list(layers)
    if not layer_list:
        raise ValueError("run_delayed_backbone requires at least one layer")
    x_prev = post = comb = pre = None
    for layer in layer_list:
        x_prev, streams, post, comb, pre = layer(
            x_prev,
            streams,
            post,
            comb,
            pre,
            context_feature,
            block_freqs,
            context_freqs,
            attn_bias,
            checkpointing,
        )
    # Place the last FFN output, then collapse with the last FFN pre-mix.
    assert x_prev is not None
    assert post is not None and comb is not None and pre is not None
    streams = place(x_prev, streams, post, comb)
    return hc_collapse(streams, pre)


class MhcDelayedDecoderBlock(nn.Module):
    """One DeepSeek-V4.1 draft layer: latent attention + MoE under delayed mHC.

    The block carries the running delayed state ``(x_prev, streams, post, comb,
    pre)`` across the model's layer loop. ``x_prev``/``post``/``comb``/``pre``
    are ``None`` only for the first sublayer of the first layer.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.attn = LatentAttention(cfg)
        self.ffn = MoE(cfg)
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn_hc = HyperConnection(cfg)
        self.ffn_hc = HyperConnection(cfg)

    def forward(
        self,
        x_prev: torch.Tensor | None,
        streams: torch.Tensor,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
        pre: torch.Tensor | None,
        context_x: torch.Tensor,
        block_freqs: torch.Tensor,
        context_freqs: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        use_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # --- attention sublayer -------------------------------------------------
        if x_prev is not None:
            assert post is not None and comb is not None
            streams = place(x_prev, streams, post, comb)
        post, comb, li, pre = mhc_pre_delayed(self.attn_hc, streams, pre)
        attn_in = self.attn_norm(li)
        if use_checkpoint:
            attn_out = checkpoint(
                self.attn,
                attn_in,
                context_x,
                block_freqs,
                context_freqs,
                attn_bias,
                use_reentrant=False,
            )
        else:
            attn_out = _prof(
                "MLA.attn",
                lambda: self.attn(
                    attn_in, context_x, block_freqs, context_freqs, attn_bias
                ),
            )

        # --- MoE sublayer -------------------------------------------------------
        streams = place(attn_out, streams, post, comb)
        post, comb, li, pre = mhc_pre_delayed(self.ffn_hc, streams, pre)
        ffn_in = self.ffn_norm(li)
        if use_checkpoint:
            ffn_out = checkpoint(self.ffn, ffn_in, use_reentrant=False)
        else:
            ffn_out = _prof("MoE.ffn", lambda: self.ffn(ffn_in))

        # The MoE output is placed by the *next* block's attention (delayed);
        # ``streams`` here is already post-attention, ``post``/``comb`` describe
        # how to place ``ffn_out`` and ``pre`` is the next collapse coefficient.
        return ffn_out, streams, post, comb, pre


__all__ = ["MhcDelayedDecoderBlock", "run_delayed_backbone"]
