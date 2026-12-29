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
import torch
import torch._dynamo as dynamo
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from transformers.utils import is_torchdynamo_compiling

dynamo.config.recompile_limit = 64


class WrappedFlexAttention:
    _instance = None
    _is_flex_compiled = False
    _compiled_flex_attention = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @torch.compiler.disable(recursive=False)
    def __init__(self):
        if not self._is_flex_compiled:
            self._compiled_flex_attention = torch.compile(flex_attention)
            self._is_flex_compiled = True

    def __call__(self):
        return self._compiled_flex_attention


def compile_friendly_flex_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    wide_head_mla: bool = False,
    **kwargs,
) -> torch.Tensor:
    # Bound wide-head MLA tiles for the per-kernel shared-memory limit.
    if wide_head_mla and query.device.type == "cuda" and query.size(-1) > 128:
        kwargs["kernel_options"] = {
            "BLOCK_M": 32,
            "BLOCK_N": 32,
            "BLOCK_M1": 16,
            "BLOCK_N1": 16,
            "BLOCK_M2": 16,
            "BLOCK_N2": 16,
            "num_stages": 1,
            **dict(kwargs.get("kernel_options") or {}),
        }
    if (
        query.device.type == "cuda"
        and torch.is_grad_enabled()
        and (query.requires_grad or key.requires_grad or value.requires_grad)
    ):
        # Short draft training queries can select flex_decoding. With GQA,
        # its packed query tile can exceed the mask block size (e.g. 56 * 4
        # rounds up to 256, while the mask uses 128), leaving no valid kernel.
        # Use the general training kernel, keeping explicit caller overrides.
        options = dict(kwargs.get("kernel_options") or {})
        if "BACKEND" not in options:
            options.setdefault("FORCE_USE_FLEX_ATTENTION", True)
        kwargs["kernel_options"] = options
    flex_attention_compiled = (
        WrappedFlexAttention()() if not is_torchdynamo_compiling() else flex_attention
    )
    return flex_attention_compiled(
        query,
        key,
        value,
        **kwargs,
    )


class WrappedCreateBlockMask:
    _instance = None
    _is_create_block_mask_compiled = False
    _compiled_create_block_mask = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @torch.compiler.disable(recursive=False)
    def __init__(self):
        if not self._is_create_block_mask_compiled:
            self._compiled_create_block_mask = torch.compile(create_block_mask)
            self._is_create_block_mask_compiled = True

    def __call__(self):
        return self._compiled_create_block_mask


def compile_friendly_create_block_mask(
    mask_mod,
    B,
    H,
    Q_LEN,
    KV_LEN,
    device,
):
    create_block_mask_compiled = (
        WrappedCreateBlockMask()()
        if not is_torchdynamo_compiling()
        else create_block_mask
    )
    return create_block_mask_compiled(
        mask_mod,
        B,
        H,
        Q_LEN,
        KV_LEN,
        device,
    )
