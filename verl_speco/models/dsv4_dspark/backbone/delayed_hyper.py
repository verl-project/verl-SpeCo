# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Delayed mHC hyper-connections (DeepSeek-V4.1 draft backbone).

DeepSeek-V4.1 uses a *delayed* mHC dataflow: the mixing coefficients that
collapse the ``hc_mult`` residual streams for a sublayer are produced one
sublayer earlier (the reference folds each sublayer's post into the next
sublayer's pre). Concretely, for sublayer ``s`` with hyper-connection ``fn``:

* the *input collapse* uses the pre-mix computed by the *previous* sublayer
  (identity — copy 0 — for the very first attention sublayer);
* the same call produces the pre-mix that the *next* collapse will consume.

The final head collapse reuses the last FFN's pre-mix: DeepSeek-V4.1 ships no
learned ``hc_head``. This mirrors vLLM's ``mhc_pre_delayed`` /
``hc_collapse`` and the Ascend ``mhc_shifted_post_pre`` reference so the trained
drafter matches the served one numerically.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mhc_pre_delayed(
    module,
    streams: torch.Tensor,
    pre_mix: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Delayed mHC pre op.

    Args:
        module: a :class:`~verl_speco.models.dsv4_dspark.backbone.hyper.HyperConnection`
            providing ``fn``/``base``/``scale``/``input_norm`` and the mHC knobs.
        streams: ``[..., hc_mult, hidden_size]`` residual streams.
        pre_mix: ``[..., hc_mult]`` collapse coefficients produced by the
            previous sublayer, or ``None`` for the first sublayer (use copy 0).

    Returns:
        ``(post, comb, layer_input, pre_new)`` where ``layer_input`` uses the
        *incoming* ``pre_mix`` and ``pre_new`` is the coefficient the next
        collapse must apply.
    """
    hc = module.hc_mult
    eps = module.hc_eps
    flat = module.input_norm(streams.flatten(start_dim=2).float())
    mix = F.linear(flat, module.fn.float())
    pre_w, post_w, comb_w = mix.split([hc, hc, hc * hc], dim=-1)
    pre_b, post_b, comb_b = module.base.float().split([hc, hc, hc * hc])
    pre_s, post_s, comb_s = module.scale.float().unbind(0)

    pre = torch.sigmoid(pre_w * pre_s + pre_b) + eps
    # ``hc_post_alpha`` is 2.0 in both DeepSeek-V4 and -V4.1.
    post = 2 * torch.sigmoid(post_w * post_s + post_b)
    comb_logits = comb_w.reshape(*comb_w.shape[:-1], hc, hc) * comb_s + comb_b.reshape(
        hc, hc
    )
    comb = torch.softmax(comb_logits, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(module.hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

    if pre_mix is None:
        # First sublayer: the identity pre-mix selects residual copy 0.
        layer_input = streams.select(-2, 0)
    else:
        layer_input = (
            (pre_mix.unsqueeze(-1) * streams.float()).sum(dim=-2).to(streams.dtype)
        )
    return post, comb, layer_input, pre


def hc_collapse(streams: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse the ``hc_mult`` streams with FP32 pre-mix coefficients."""
    return (pre_mix.unsqueeze(-1) * streams.float()).sum(dim=-2).to(streams.dtype)
