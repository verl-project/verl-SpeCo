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

from collections.abc import Iterable, Mapping
import inspect
import json
import math
import os
import re
from typing import Any

from huggingface_hub import snapshot_download
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import PreTrainedModel

from verl_speco.models.dflash import DFlashDraftModel

from .configuration_dflash2 import DFlash2Config

_DFLASH2_MODULE_KEY_MARKERS = ("attention_conv.", "mlp_conv.", "candidate_selector.")


def _is_dflash2_module_key(key: str) -> bool:
    return any(marker in key for marker in _DFLASH2_MODULE_KEY_MARKERS)


def _add_variant(weights_name: str, variant: str | None = None) -> str:
    """Match HuggingFace ``transformers.modeling_utils._add_variant`` naming."""
    if variant:
        path, ext = weights_name.rsplit(".", 1)
        return f"{path}.{variant}.{ext}"
    return weights_name


# Kwargs consumed by ``PreTrainedModel.from_pretrained`` rather than
# ``PretrainedConfig.from_pretrained`` during the legacy 4.x fallback.
_MODEL_LOADING_KWARGS = frozenset(
    {
        "_fast_init",
        "attn_implementation",
        "device_map",
        "dtype",
        "from_flax",
        "from_tf",
        "gguf_file",
        "ignore_mismatched_sizes",
        "low_cpu_mem_usage",
        "max_memory",
        "mirror",
        "offload_buffers",
        "offload_folder",
        "offload_state_dict",
        "quantization_config",
        "resume_download",
        "torch_dtype",
        "weights_only",
    }
)
_HUB_RESOLVE_KWARGS = (
    "cache_dir",
    "force_download",
    "local_files_only",
    "proxies",
    "revision",
    "token",
)
_CONFIG_LOADING_KWARGS = (*_HUB_RESOLVE_KWARGS, "subfolder", "trust_remote_code")


def _from_pretrained_supports_key_mapping() -> bool:
    """Return True when installed ``transformers`` consumes ``key_mapping``.

    ``transformers`` 5.x (and late 4.53+ builds) accept ``key_mapping`` in
    ``PreTrainedModel.from_pretrained``; older ``transformers`` 4.x builds forward
    unknown kwargs to ``__init__`` or ignore them silently. Probing once at load
    time lets ``DFlash2DraftModel.from_pretrained`` use native ``key_mapping`` on
    supporting versions and cleanly fall back to local state-dict remapping on
    older 4.x builds.
    """
    from_pretrained_fn = getattr(
        PreTrainedModel.from_pretrained, "__func__", PreTrainedModel.from_pretrained
    )
    try:
        if "key_mapping" in inspect.signature(from_pretrained_fn).parameters:
            return True
    except (TypeError, ValueError):
        pass
    try:
        source = inspect.getsource(from_pretrained_fn)
    except (OSError, TypeError):
        source = ""
    if 'kwargs.pop("key_mapping"' in source or "kwargs.pop('key_mapping'" in source:
        return True
    try:
        from transformers import modeling_utils
    except ImportError:
        return False
    conv_fn = getattr(modeling_utils, "get_model_conversion_mapping", None)
    if callable(conv_fn):
        try:
            return "key_mapping" in inspect.signature(conv_fn).parameters
        except (TypeError, ValueError):
            return False
    return False


def _autocast_enabled(device_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        if device_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled())
        return bool(torch.is_autocast_enabled())


def _match_linear_dtype(hidden: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    weight_dtype = linear.weight.dtype
    if hidden.dtype != weight_dtype and not _autocast_enabled(hidden.device.type):
        return hidden.to(weight_dtype)
    return hidden


def grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Depthwise causal convolution with a content-adaptive per-group correction.

    ``base`` is a static per-channel kernel of shape ``[kernel_size, hidden]``;
    ``dynamic`` carries one extra coefficient per (position, tap, group) so every
    ``group_size`` channels share a correction. Faithful to the upstream
    ``_grouped_dynamic_convolve`` in z-lab/dflash.

    Args:
        hidden: ``[batch, length, hidden]`` activations. ``length`` must already
            be block-local, since tap ``offset`` reads position ``t - offset``.
        dynamic: ``[batch, length, kernel_size, groups]`` correction coefficients.
        base: ``[kernel_size, hidden]`` static kernel.
        group_size: Number of channels sharing one dynamic coefficient.

    Returns:
        torch.Tensor: Same shape as ``hidden``.
    """
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
    output = torch.zeros_like(blocks)
    for offset in range(base.shape[0]):
        if offset == 0:
            values = blocks
        else:
            values = F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
        kernel = base[offset].view(1, 1, groups, group_size).to(hidden.dtype)
        output = output + kernel * values
        output = torch.addcmul(output, dynamic[:, :, offset].to(hidden.dtype), values)
    return output.reshape_as(hidden)


class GroupedDynamicCausalConv(nn.Module):
    """Two-tap dynamic depthwise convolution wrapped around a transformer sublayer.

    ``prepare`` runs before the sublayer and also emits the dynamic kernel that
    ``finish`` applies after it, so one projection feeds both taps.

    Unlike the upstream inference implementation, which only ever sees a single
    draft block, the training path packs ``n_blocks`` blocks into one flat
    sequence. The convolution is causal along the sequence axis, so it is applied
    block-locally here; otherwise tap 1 at a block's first position would read the
    last position of the previous, unrelated block.
    """

    def __init__(
        self, hidden_size: int, kernel_size: int, group_size: int, block_size: int
    ):
        super().__init__()
        if hidden_size % group_size != 0:
            raise ValueError(
                f"DFlash2 conv_group_size={group_size} must divide hidden_size={hidden_size}"
            )
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        self.block_size = int(block_size)
        groups = hidden_size // group_size
        # Start as an identity passthrough (tap 0 = 1, later taps = 0) with a
        # zeroed projection, so a freshly built DFlash2 is numerically identical
        # to DFlash and learns the correction from there.
        base_kernel = torch.zeros(2, self.kernel_size, hidden_size)
        base_kernel[:, 0, :] = 1.0
        self.base_kernel = nn.Parameter(base_kernel)
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * self.kernel_size * groups, bias=False
        )
        # Preserve zero-init under PyTorch post-order Module.apply(_init_weights)
        # where child nn.Linear modules are visited before GroupedDynamicCausalConv.
        setattr(self.kernel_projection, "_dflash2_zero_init", True)
        nn.init.zeros_(self.kernel_projection.weight)

    def _to_block_local(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        batch, length, hidden_size = hidden.shape
        if length % self.block_size != 0:
            raise ValueError(
                f"DFlash2 conv expects the draft sequence length ({length}) to be a "
                f"multiple of block_size ({self.block_size}); the causal taps must not "
                "cross a block boundary."
            )
        n_blocks = length // self.block_size
        return (
            hidden.reshape(batch * n_blocks, self.block_size, hidden_size),
            (batch, length, hidden_size),
        )

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        block_hidden, shape = self._to_block_local(hidden)
        groups = self.hidden_size // self.group_size
        proj_input = _match_linear_dtype(block_hidden, self.kernel_projection)
        dynamic = self.kernel_projection(proj_input).view(
            *block_hidden.shape[:-1], 2, self.kernel_size, groups
        )
        convolved = grouped_dynamic_convolve(
            block_hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size
        )
        return convolved.reshape(*shape), dynamic[..., 1, :, :]

    def finish(self, hidden: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        block_hidden, shape = self._to_block_local(hidden)
        convolved = grouped_dynamic_convolve(
            block_hidden, dynamic, self.base_kernel[1], self.group_size
        )
        return convolved.reshape(*shape)


class CandidateSelector(nn.Module):
    """Scores adjacent (predecessor, candidate) pairs to pick one coherent path.

    For block position ``t``, candidate ``b`` and the token ``a`` chosen at
    ``t - 1``::

        S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>

    where ``U_t(b)`` is the drafter's own logit for ``b``, ``A``/``B`` are the
    predecessor/successor codebooks and ``H`` projects the backbone hidden state.
    """

    def __init__(self, config: DFlash2Config):
        super().__init__()
        self.rank = int(config.selector_rank)
        self.top_k = int(config.selector_top_k)
        self.predecessor_codebook = nn.Embedding(config.vocab_size, self.rank)
        self.successor_codebook = nn.Embedding(config.vocab_size, self.rank)
        self.hidden_projection = nn.Linear(config.hidden_size, self.rank, bias=False)

    def pair_scores(
        self,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        candidates: torch.Tensor,
        predecessor_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score every candidate against a known predecessor, all positions at once.

        Training teacher-forces the predecessor (it is the ground-truth previous
        token), so unlike :meth:`select` this needs no sequential loop.

        Args:
            hidden: ``[n, hidden]`` backbone states for the scored positions.
            unary: ``[n, k]`` drafter logits for the candidates.
            candidates: ``[n, k]`` candidate token ids.
            predecessor_ids: ``[n]`` ground-truth previous token per position.

        Returns:
            torch.Tensor: ``[n, k]`` pair scores.
        """
        projected = self.hidden_projection(
            _match_linear_dtype(hidden, self.hidden_projection)
        )
        predecessor = self.predecessor_codebook(predecessor_ids)
        gated = predecessor * projected.to(predecessor.dtype)
        successor = self.successor_codebook(candidates)
        score_dtype = torch.promote_types(
            unary.dtype, torch.promote_types(gated.dtype, successor.dtype)
        )
        return unary.to(score_dtype) + torch.einsum(
            "nr,nkr->nk", gated.to(score_dtype), successor.to(score_dtype)
        )

    @torch.no_grad()
    def select(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy/sampled path trace through the per-position candidate sets.

        Mirrors the upstream inference-time selector: the predecessor at position
        ``t`` is whatever was chosen at ``t - 1``, seeded by ``anchor_ids``.

        Args:
            hidden: ``[batch, block, hidden]`` backbone states.
            logits: ``[batch, block, vocab]`` drafter logits.
            anchor_ids: ``[batch]`` token preceding the block.
            temperature: 0 for argmax, otherwise softmax sampling.

        Returns:
            tuple: ``(path [batch, block], candidates [batch, block, k])``.
        """
        top_k = min(self.top_k, logits.shape[-1])
        unary, candidates = torch.topk(logits, top_k, dim=-1, sorted=False)
        projected = self.hidden_projection(
            _match_linear_dtype(hidden, self.hidden_projection)
        )
        predecessor = anchor_ids
        path = []
        for position in range(hidden.shape[1]):
            pred_emb = self.predecessor_codebook(predecessor)
            gated = pred_emb * projected[:, position].to(pred_emb.dtype)
            successor = self.successor_codebook(candidates[:, position])
            pos_unary = unary[:, position]
            score_dtype = torch.promote_types(
                pos_unary.dtype, torch.promote_types(gated.dtype, successor.dtype)
            )
            scores = pos_unary.to(score_dtype) + torch.einsum(
                "br,bkr->bk", gated.to(score_dtype), successor.to(score_dtype)
            )
            if temperature > 0:
                probs = torch.softmax(scores.float() / temperature, dim=-1)
                index = torch.multinomial(probs, num_samples=1)[:, 0]
            else:
                index = torch.argmax(scores, dim=-1)
            predecessor = candidates[:, position].gather(-1, index[:, None])[:, 0]
            path.append(predecessor)
        return torch.stack(path, dim=1), candidates


class DFlash2DraftModel(DFlashDraftModel):
    """DFlash block drafter plus the DFlash2 dynamic convolutions and selector.

    The convolutions are attached to the existing :class:`DFlashDecoderLayer`
    hooks, which are inert (``None``) for every other DFlash-family drafter, so
    DFlash / Domino / DSpark / JetSpec keep their exact behaviour.
    """

    config_class = DFlash2Config

    def __init__(self, config: DFlash2Config):
        super().__init__(config)
        self.block_size = int(getattr(config, "block_size", 8))
        self.conv_kernel_size = int(getattr(config, "conv_kernel_size", 2))
        self.conv_group_size = int(getattr(config, "conv_group_size", 16))
        for layer in self.layers:
            layer.attention_conv = GroupedDynamicCausalConv(
                config.hidden_size,
                self.conv_kernel_size,
                self.conv_group_size,
                self.block_size,
            )
            layer.mlp_conv = GroupedDynamicCausalConv(
                config.hidden_size,
                self.conv_kernel_size,
                self.conv_group_size,
                self.block_size,
            )
        self.candidate_selector = CandidateSelector(config)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, GroupedDynamicCausalConv):
            if (
                module.base_kernel.device.type != "meta"
                and not self._is_param_hf_initialized(module, module.base_kernel)
            ):
                module.base_kernel.zero_()
                module.base_kernel[:, 0, :].fill_(1.0)
                setattr(module.base_kernel, "_is_hf_initialized", True)
            if (
                module.kernel_projection.weight.device.type != "meta"
                and not self._is_param_hf_initialized(
                    module.kernel_projection, module.kernel_projection.weight
                )
            ):
                module.kernel_projection.weight.zero_()
                setattr(module.kernel_projection.weight, "_is_hf_initialized", True)
                setattr(module.kernel_projection, "_is_hf_initialized", True)
            setattr(module, "_is_hf_initialized", True)
            return
        if isinstance(module, CandidateSelector):
            for emb in (module.predecessor_codebook, module.successor_codebook):
                if (
                    emb.weight.device.type != "meta"
                    and not self._is_param_hf_initialized(emb, emb.weight)
                ):
                    nn.init.normal_(emb.weight)
                    if emb.padding_idx is not None:
                        emb.weight[emb.padding_idx].zero_()
                    setattr(emb.weight, "_is_hf_initialized", True)
                    setattr(emb, "_is_hf_initialized", True)
            proj = module.hidden_projection
            if proj.weight.device.type != "meta" and not self._is_param_hf_initialized(
                proj, proj.weight
            ):
                nn.init.kaiming_uniform_(proj.weight, a=math.sqrt(5))
                setattr(proj.weight, "_is_hf_initialized", True)
                if proj.bias is not None and not self._is_param_hf_initialized(
                    proj, proj.bias
                ):
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(proj.weight)
                    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                    nn.init.uniform_(proj.bias, -bound, bound)
                    setattr(proj.bias, "_is_hf_initialized", True)
                setattr(proj, "_is_hf_initialized", True)
            setattr(module, "_is_hf_initialized", True)
            return
        super()._init_weights(module)

    _EXPORT_CODEBOOK_WEIGHT_SUFFIXES = (
        "candidate_selector.predecessor_codebook.weight",
        "candidate_selector.successor_codebook.weight",
    )
    # Supported checkpoint key prefixes for ``DFlash2DraftModel.from_pretrained``.
    # Both canonical unprefixed checkpoints (z-lab / RadixArk / save_pretrained)
    # and ``model.``-prefixed checkpoints (vLLM/SGLang wrapper layout) are
    # accepted, with either bare ``candidate_selector.*_codebook`` or
    # ``nn.Embedding`` ``..._codebook.weight`` spellings. Any other prefix,
    # mixed prefixes, duplicate bare+weight codebooks, or partial/renamed
    # selector keys fail fast with ``ValueError``.
    _SUPPORTED_CHECKPOINT_PREFIXES = ("", "model.")
    _CANONICAL_BACKBONE_MARKERS = (
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "embed_tokens.weight",
    )
    _CANONICAL_SELECTOR_KEYS = frozenset(
        {
            "candidate_selector.hidden_projection.weight",
            *_EXPORT_CODEBOOK_WEIGHT_SUFFIXES,
        }
    )

    @staticmethod
    def _apply_key_mapping_to_name(key: str, mapping: Mapping[str, str] | None) -> str:
        renamed = key
        if mapping:
            for pattern, replacement in mapping.items():
                renamed = re.sub(pattern, replacement, renamed)
        return renamed

    @classmethod
    def _supported_layout_summary(cls) -> str:
        return (
            "Supported DFlash2 checkpoint key layouts are: "
            "(1) unprefixed ('fc.weight', 'candidate_selector.hidden_projection.weight', "
            "'candidate_selector.{predecessor,successor}_codebook' or '..._codebook.weight'), or "
            "(2) 'model.'-prefixed ('model.fc.weight', 'model.candidate_selector.hidden_projection.weight', "
            "'model.candidate_selector.{predecessor,successor}_codebook' or '..._codebook.weight'). "
            "Pass an explicit key_mapping to translate custom checkpoint prefixes."
        )

    @classmethod
    def _parse_sharded_index(
        cls,
        index_path: str,
        base_dir: str,
    ) -> tuple[list[str], dict[str, str]]:
        """Validate a sharded checkpoint index and return ``(shards, key_to_shard)``."""
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                index_data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Failed to read DFlash2 checkpoint index {index_path!r}: {exc}"
            ) from exc
        if not isinstance(index_data, Mapping):
            raise ValueError(
                f"DFlash2 checkpoint index {index_path!r} must be a JSON object, "
                f"got {type(index_data).__name__}"
            )
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, Mapping) or not weight_map:
            raise ValueError(
                f"DFlash2 checkpoint index {index_path!r} must contain a non-empty "
                "'weight_map' mapping"
            )
        key_to_shard: dict[str, str] = {}
        shard_paths: set[str] = set()
        for tensor_key, shard_rel in weight_map.items():
            if (
                not isinstance(tensor_key, str)
                or not tensor_key
                or not isinstance(shard_rel, str)
                or not shard_rel
            ):
                raise ValueError(
                    f"DFlash2 checkpoint index {index_path!r} contains invalid "
                    f"weight_map entry ({tensor_key!r}: {shard_rel!r})"
                )
            shard_path = os.path.normpath(os.path.join(base_dir, shard_rel))
            if not os.path.isfile(shard_path):
                raise FileNotFoundError(
                    f"DFlash2 checkpoint index {index_path!r} references missing "
                    f"shard {shard_path!r} for key {tensor_key!r}"
                )
            key_to_shard[tensor_key] = shard_path
            shard_paths.add(shard_path)
        return sorted(shard_paths), key_to_shard

    @classmethod
    def _resolve_local_weight_paths(
        cls,
        pretrained_model_name_or_path: Any,
        kwargs: Mapping[str, Any],
    ) -> tuple[list[str], dict[str, str] | None] | None:
        """Return ``(shard_paths, key_to_shard_or_None)`` for local checkpoints.

        Matches HuggingFace ``transformers`` artifact filenames and precedence:
        single safetensors -> sharded safetensors -> single PyTorch ``.bin`` ->
        sharded PyTorch ``.bin``. When ``variant`` is requested, only
        variant-qualified artifacts (via ``_add_variant``) are considered and an
        absent variant fails closed with ``FileNotFoundError``.
        """
        if pretrained_model_name_or_path is None:
            return None
        path = os.fspath(pretrained_model_name_or_path)
        if os.path.isfile(path):
            return [os.path.normpath(path)], None
        if not os.path.isdir(path):
            return None
        subfolder = kwargs.get("subfolder")
        if subfolder:
            path = os.path.join(path, str(subfolder))
            if not os.path.isdir(path):
                raise FileNotFoundError(
                    f"DFlash2 checkpoint subfolder {path!r} does not exist"
                )

        variant = kwargs.get("variant")
        use_safetensors = kwargs.get("use_safetensors")
        candidates: list[tuple[str, bool]] = []
        if use_safetensors is not False:
            candidates.append((_add_variant("model.safetensors", variant), False))
            candidates.append(
                (_add_variant("model.safetensors.index.json", variant), True)
            )
        if use_safetensors is not True:
            candidates.append((_add_variant("pytorch_model.bin", variant), False))
            candidates.append(
                (_add_variant("pytorch_model.bin.index.json", variant), True)
            )

        for filename, is_index in candidates:
            candidate_path = os.path.join(path, filename)
            if not os.path.isfile(candidate_path):
                continue
            if is_index:
                return cls._parse_sharded_index(candidate_path, path)
            return [os.path.normpath(candidate_path)], None

        checked = [name for name, _ in candidates]
        variant_note = f" for variant={variant!r}" if variant else ""
        raise FileNotFoundError(
            f"No matching DFlash2 checkpoint weights found in {path!r}{variant_note}; "
            f"checked {checked}"
        )

    @classmethod
    def _read_weight_file_keys(cls, file_path: str) -> list[str]:
        if file_path.endswith(".safetensors"):
            with safe_open(file_path, framework="pt", device="cpu") as f:
                return list(f.keys())
        loaded = torch.load(file_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, Mapping):
            raise ValueError(
                f"Expected checkpoint mapping in {file_path}, got {type(loaded).__name__}"
            )
        return list(loaded.keys())

    @classmethod
    def _validate_sharded_keys(
        cls,
        shard_keys_by_path: Mapping[str, Iterable[str]],
        expected_shard_by_key: Mapping[str, str] | None,
        *,
        source: Any,
    ) -> list[str]:
        seen_origin: dict[str, str] = {}
        ordered_keys: list[str] = []
        for shard_path, shard_keys in shard_keys_by_path.items():
            norm_shard = os.path.normpath(shard_path)
            for key in shard_keys:
                if key in seen_origin:
                    raise ValueError(
                        f"Duplicate tensor key {key!r} across shards "
                        f"{seen_origin[key]!r} and {norm_shard!r} in {source!r}"
                    )
                seen_origin[key] = norm_shard
                ordered_keys.append(key)

        if expected_shard_by_key is not None:
            mismatched_location = sorted(
                key
                for key, actual_shard in seen_origin.items()
                if key in expected_shard_by_key
                and os.path.normpath(expected_shard_by_key[key]) != actual_shard
            )
            extra_in_shards = sorted(
                key for key in seen_origin if key not in expected_shard_by_key
            )
            missing_in_shards = sorted(
                key for key in expected_shard_by_key if key not in seen_origin
            )
            if mismatched_location or extra_in_shards or missing_in_shards:
                raise ValueError(
                    f"DFlash2 sharded checkpoint index/shard mismatch in {source!r}: "
                    f"missing_in_shards={missing_in_shards[:8]} "
                    f"extra_in_shards={extra_in_shards[:8]} "
                    f"wrong_shard={mismatched_location[:8]}"
                )
        return ordered_keys

    @classmethod
    def _inspect_local_checkpoint_keys(
        cls,
        pretrained_model_name_or_path: Any,
        kwargs: Mapping[str, Any],
    ) -> list[str] | None:
        resolved = cls._resolve_local_weight_paths(
            pretrained_model_name_or_path, kwargs
        )
        if resolved is None:
            return None
        shard_paths, expected_shard_by_key = resolved
        shard_keys_by_path = {
            shard_path: cls._read_weight_file_keys(shard_path)
            for shard_path in shard_paths
        }
        return cls._validate_sharded_keys(
            shard_keys_by_path,
            expected_shard_by_key,
            source=pretrained_model_name_or_path,
        )

    @classmethod
    def _load_local_checkpoint_state_dict(
        cls,
        pretrained_model_name_or_path: Any,
        kwargs: Mapping[str, Any],
    ) -> dict[str, torch.Tensor] | None:
        resolved = cls._resolve_local_weight_paths(
            pretrained_model_name_or_path, kwargs
        )
        if resolved is None:
            return None
        shard_paths, expected_shard_by_key = resolved
        state_dict: dict[str, torch.Tensor] = {}
        shard_keys_by_path: dict[str, list[str]] = {}
        for shard_path in shard_paths:
            if shard_path.endswith(".safetensors"):
                with safe_open(shard_path, framework="pt", device="cpu") as f:
                    shard_keys = list(f.keys())
                    shard_keys_by_path[shard_path] = shard_keys
                    for key in shard_keys:
                        if key in state_dict:
                            raise ValueError(
                                f"Duplicate tensor key {key!r} across shards in "
                                f"{pretrained_model_name_or_path!r}"
                            )
                        state_dict[key] = f.get_tensor(key)
            else:
                loaded = torch.load(shard_path, map_location="cpu", weights_only=True)
                if not isinstance(loaded, Mapping):
                    raise ValueError(
                        f"Expected checkpoint mapping in {shard_path}, "
                        f"got {type(loaded).__name__}"
                    )
                shard_keys = list(loaded.keys())
                shard_keys_by_path[shard_path] = shard_keys
                for key, tensor in loaded.items():
                    if key in state_dict:
                        raise ValueError(
                            f"Duplicate tensor key {key!r} across shards in "
                            f"{pretrained_model_name_or_path!r}"
                        )
                    state_dict[key] = tensor
        cls._validate_sharded_keys(
            shard_keys_by_path,
            expected_shard_by_key,
            source=pretrained_model_name_or_path,
        )
        return state_dict

    @classmethod
    def _resolve_checkpoint_source(
        cls,
        pretrained_model_name_or_path: Any,
        kwargs: Mapping[str, Any],
    ) -> tuple[str | None, bool]:
        """Resolve local paths or Hub repo IDs to a local path before inspection."""
        if pretrained_model_name_or_path is None:
            return None, False
        path = os.fspath(pretrained_model_name_or_path)
        if os.path.isfile(path) or os.path.isdir(path):
            return path, False
        if not _from_pretrained_supports_key_mapping():
            raise RuntimeError(
                "DFlash2DraftModel.from_pretrained requires a transformers "
                "version with key_mapping support (transformers >= 5.x or "
                "4.53+) when loading non-local checkpoints: "
                f"{pretrained_model_name_or_path!r}. Download the checkpoint "
                "locally or upgrade transformers."
            )
        download_kwargs = {
            key: kwargs[key] for key in _HUB_RESOLVE_KWARGS if key in kwargs
        }
        snapshot_dir = snapshot_download(repo_id=path, **download_kwargs)
        return snapshot_dir, True

    @classmethod
    def _validate_checkpoint_key_layout(
        cls,
        raw_keys: Iterable[str],
        *,
        key_mapping: Mapping[str, str] | None,
        source: Any,
    ) -> tuple[str, dict[str, str]]:
        """Validate checkpoint keys against supported DFlash2 layouts.

        Returns ``(detected_prefix, raw_to_canonical)`` where ``detected_prefix``
        is ``""`` or ``"model."`` and ``raw_to_canonical`` maps each raw key to
        its single-step canonical parameter name.
        """
        raw_key_list = list(raw_keys)
        mapped_pairs: list[tuple[str, str]] = [
            (raw_key, cls._apply_key_mapping_to_name(raw_key, key_mapping))
            for raw_key in raw_key_list
        ]
        # Catch duplicate raw keys or caller key_mapping collisions before loading.
        seen_mapped: set[str] = set()
        duplicate_mapped: list[str] = []
        for _, mapped_key in mapped_pairs:
            if mapped_key in seen_mapped:
                duplicate_mapped.append(mapped_key)
            seen_mapped.add(mapped_key)
        if duplicate_mapped:
            reason = (
                "colliding keys after applying key_mapping"
                if key_mapping
                else "duplicate checkpoint keys"
            )
            raise ValueError(
                f"DFlash2 checkpoint {source!r} has {reason}: "
                f"duplicates={sorted(set(duplicate_mapped))}. "
                f"{cls._supported_layout_summary()}"
            )

        mapped_keys = [mapped for _, mapped in mapped_pairs]
        backbone_prefixes: set[str] = set()
        for key in mapped_keys:
            if key.startswith("layers."):
                backbone_prefixes.add("")
                continue
            layers_idx = key.find(".layers.")
            if layers_idx != -1:
                backbone_prefixes.add(key[: layers_idx + 1])
                continue
            for marker in cls._CANONICAL_BACKBONE_MARKERS:
                if key == marker:
                    backbone_prefixes.add("")
                elif key.endswith(f".{marker}"):
                    backbone_prefixes.add(key[: -len(marker)])
        unsupported_backbone_prefixes = sorted(
            prefix
            for prefix in backbone_prefixes
            if prefix not in cls._SUPPORTED_CHECKPOINT_PREFIXES
        )
        if unsupported_backbone_prefixes:
            raise ValueError(
                f"Unsupported DFlash2 checkpoint key prefix(es) "
                f"{unsupported_backbone_prefixes} in {source!r}. "
                f"{cls._supported_layout_summary()}"
            )
        if len(backbone_prefixes) > 1:
            raise ValueError(
                f"Mixed DFlash2 checkpoint backbone prefixes "
                f"{sorted(backbone_prefixes)} in {source!r}. "
                f"{cls._supported_layout_summary()}"
            )

        selector_related = [
            key
            for key in mapped_keys
            if "candidate_selector" in key
            or "predecessor_codebook" in key
            or "successor_codebook" in key
            or "codebook" in key
        ]
        valid_hidden = {
            f"{prefix}candidate_selector.hidden_projection.weight": prefix
            for prefix in cls._SUPPORTED_CHECKPOINT_PREFIXES
        }
        valid_codebook: dict[str, tuple[str, str, str]] = {}
        for prefix in cls._SUPPORTED_CHECKPOINT_PREFIXES:
            for weight_suffix in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
                bare_suffix = weight_suffix.removesuffix(".weight")
                valid_codebook[f"{prefix}{bare_suffix}"] = (
                    prefix,
                    weight_suffix,
                    "bare",
                )
                valid_codebook[f"{prefix}{weight_suffix}"] = (
                    prefix,
                    weight_suffix,
                    "weight",
                )

        if selector_related:
            selector_prefixes: set[str] = set()
            unsupported_selector_keys: list[str] = []
            found_hidden = False
            codebook_spellings: dict[str, set[str]] = {}
            for key in selector_related:
                if key in valid_hidden:
                    selector_prefixes.add(valid_hidden[key])
                    found_hidden = True
                elif key in valid_codebook:
                    prefix, canonical_weight, spelling = valid_codebook[key]
                    selector_prefixes.add(prefix)
                    codebook_spellings.setdefault(canonical_weight, set()).add(spelling)
                else:
                    unsupported_selector_keys.append(key)

            if unsupported_selector_keys:
                raise ValueError(
                    f"Unsupported DFlash2 selector/codebook checkpoint key layout in "
                    f"{source!r}: unrecognized={sorted(unsupported_selector_keys)}. "
                    f"{cls._supported_layout_summary()}"
                )
            if len(selector_prefixes) > 1 or (
                backbone_prefixes and selector_prefixes != backbone_prefixes
            ):
                raise ValueError(
                    f"Mixed DFlash2 checkpoint key prefixes in {source!r}: "
                    f"backbone={sorted(backbone_prefixes)} "
                    f"selector={sorted(selector_prefixes)}. "
                    f"{cls._supported_layout_summary()}"
                )

            conflicting = sorted(
                canonical
                for canonical, spellings in codebook_spellings.items()
                if len(spellings) > 1
            )
            if conflicting:
                raise ValueError(
                    f"Conflicting DFlash2 codebook keys in {source!r}: checkpoint "
                    f"contains both bare and '.weight' entries for {conflicting}. "
                    f"{cls._supported_layout_summary()}"
                )

            missing_selector: list[str] = []
            if not found_hidden:
                missing_selector.append("candidate_selector.hidden_projection.weight")
            for canonical_weight in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
                if canonical_weight not in codebook_spellings:
                    missing_selector.append(canonical_weight)
            if missing_selector:
                raise ValueError(
                    f"Incomplete DFlash2 candidate_selector checkpoint layout in "
                    f"{source!r}: missing={sorted(missing_selector)}; refusing to "
                    f"silently randomly initialize missing selector weights. "
                    f"{cls._supported_layout_summary()}"
                )
            detected_prefix = next(iter(selector_prefixes))
        else:
            detected_prefix = next(iter(backbone_prefixes), "")

        bare_to_weight = {
            weight_key.removesuffix(".weight"): weight_key
            for weight_key in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES
        }
        raw_to_canonical: dict[str, str] = {}
        seen_canonical: dict[str, str] = {}
        for raw_key, mapped_key in mapped_pairs:
            canonical = mapped_key
            if detected_prefix and canonical.startswith(detected_prefix):
                canonical = canonical[len(detected_prefix) :]
            if canonical in bare_to_weight:
                canonical = bare_to_weight[canonical]
            if canonical in seen_canonical:
                raise ValueError(
                    f"Conflicting DFlash2 checkpoint keys {seen_canonical[canonical]!r} "
                    f"and {raw_key!r} both map to {canonical!r} in {source!r}. "
                    f"{cls._supported_layout_summary()}"
                )
            seen_canonical[canonical] = raw_key
            raw_to_canonical[raw_key] = canonical

        return detected_prefix, raw_to_canonical

    @classmethod
    def _build_single_step_key_mapping(
        cls,
        raw_to_canonical: Mapping[str, str] | None,
        *,
        detected_prefix: str = "",
        caller_key_mapping: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Build a single-step ``key_mapping`` compatible with 4.57.x and 5.x.

        Transformers 4.57.x stops after the first matching ``key_mapping`` entry,
        whereas 5.x applies matching entries sequentially. Emitting exact
        full-key rules ``^raw_key$ -> canonical_key`` for every transformed key
        guarantees one-step canonicalization (combining custom prefixes,
        ``model.``, and bare codebook ``.weight`` renames) identically across
        both engines without double-rewriting.
        """
        if raw_to_canonical is not None:
            return {
                rf"^{re.escape(raw_key)}$": canonical_key
                for raw_key, canonical_key in raw_to_canonical.items()
                if canonical_key != raw_key
            }

        mapping: dict[str, str] = {}
        if caller_key_mapping:
            mapping.update(caller_key_mapping)
        # Put combined prefix + bare-codebook rules before the generic prefix strip
        # so first-match engines (4.57.x) complete both steps in a single match.
        if detected_prefix:
            for weight_key in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
                bare_key = weight_key.removesuffix(".weight")
                mapping.setdefault(
                    rf"^{re.escape(detected_prefix)}{re.escape(bare_key)}$",
                    weight_key,
                )
            mapping.setdefault(rf"^{re.escape(detected_prefix)}", "")
        for weight_key in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
            bare_key = weight_key.removesuffix(".weight")
            mapping.setdefault(rf"^{re.escape(bare_key)}$", weight_key)
        return mapping

    @classmethod
    def _remap_state_dict_keys(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        mapping: Mapping[str, str],
    ) -> dict[str, torch.Tensor]:
        remapped: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            target_key = cls._apply_key_mapping_to_name(key, mapping)
            if target_key in remapped:
                raise ValueError(
                    f"Conflicting DFlash2 checkpoint keys remap to {target_key!r}. "
                    f"{cls._supported_layout_summary()}"
                )
            remapped[target_key] = value
        return remapped

    @classmethod
    def _validate_post_load_info(
        cls,
        model: "DFlash2DraftModel",
        loading_info: Mapping[str, Any],
        *,
        source: Any,
    ) -> None:
        mismatched = list(loading_info.get("mismatched_keys") or [])
        if mismatched:
            raise ValueError(
                f"DFlash2 checkpoint {source!r} has shape-mismatched tensors: "
                f"{mismatched}. {cls._supported_layout_summary()}"
            )

        unexpected = sorted(loading_info.get("unexpected_keys") or [])
        if unexpected:
            raise ValueError(
                f"DFlash2 checkpoint {source!r} contains unexpected/unrecognized "
                f"keys: unexpected={unexpected[:8]}"
                f"{'...' if len(unexpected) > 8 else ''}. "
                f"{cls._supported_layout_summary()}"
            )

        expected_keys = set(model.state_dict().keys())
        embedding_keys = {"embed_tokens.weight"}
        dflash2_keys = {k for k in expected_keys if _is_dflash2_module_key(k)}
        backbone_keys = expected_keys - dflash2_keys - embedding_keys
        missing = set(loading_info.get("missing_keys") or [])

        missing_backbone = sorted(backbone_keys.intersection(missing))
        if missing_backbone:
            raise ValueError(
                f"Incomplete DFlash2 backbone checkpoint {source!r}: "
                f"missing={missing_backbone[:8]}"
                f"{'...' if len(missing_backbone) > 8 else ''}; refusing to "
                f"silently randomly initialize missing backbone weights. "
                f"{cls._supported_layout_summary()}"
            )

        missing_dflash2 = dflash2_keys.intersection(missing)
        if missing_dflash2 and missing_dflash2 != dflash2_keys:
            raise ValueError(
                f"Incomplete DFlash2 modules loaded from {source!r}: "
                f"missing={sorted(missing_dflash2)[:8]}"
                f"{'...' if len(missing_dflash2) > 8 else ''}; checkpoints must "
                f"provide either all DFlash2 convolution and selector weights or "
                f"none (plain DFlash backbone warm-start). "
                f"{cls._supported_layout_summary()}"
            )

        if "embed_tokens.weight" in missing:
            if getattr(model.config, "has_embed_tokens", True) is False:
                model._has_loaded_embed_tokens = False
            else:
                raise ValueError(
                    f"DFlash2 checkpoint {source!r} is missing 'embed_tokens.weight' "
                    "and config does not declare has_embed_tokens=False; refusing to "
                    "silently use randomly initialized embeddings."
                )
        else:
            model._has_loaded_embed_tokens = True

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *model_args,
        state_dict=None,
        key_mapping=None,
        **kwargs,
    ):
        """Load DFlash2 weights across supported layouts and ``transformers`` versions.

        Explicitly supports unprefixed (``candidate_selector.*_codebook[.weight]``)
        and ``model.``-prefixed (``model.candidate_selector.*_codebook[.weight]``)
        layouts for both local directories and resolved Hub repositories. Uses
        single-step ``PreTrainedModel.from_pretrained(..., key_mapping=...)`` on
        ``transformers`` builds that support it (5.x / late 4.53+) and falls back
        to local state-dict remapping on older ``transformers`` 4.x builds.
        Unsupported prefixes, mixed prefixes, duplicate bare+weight codebooks,
        incomplete/renamed backbone or DFlash2 modules, missing variants, or
        corrupt sharded indexes fail closed with ``ValueError``/``FileNotFoundError``.
        """
        caller_wants_info = bool(kwargs.pop("output_loading_info", False))
        resolved_path: str | None = None
        resolved_from_hub = False
        if state_dict is not None:
            raw_keys: list[str] | None = list(state_dict.keys())
        else:
            resolved_path, resolved_from_hub = cls._resolve_checkpoint_source(
                pretrained_model_name_or_path, kwargs
            )
            raw_keys = (
                cls._inspect_local_checkpoint_keys(resolved_path, kwargs)
                if resolved_path is not None
                else None
            )

        if raw_keys is not None:
            detected_prefix, raw_to_canonical = cls._validate_checkpoint_key_layout(
                raw_keys,
                key_mapping=key_mapping,
                source=pretrained_model_name_or_path,
            )
            effective_mapping = cls._build_single_step_key_mapping(
                raw_to_canonical,
                detected_prefix=detected_prefix,
                caller_key_mapping=key_mapping,
            )
        else:
            effective_mapping = cls._build_single_step_key_mapping(
                None,
                detected_prefix="",
                caller_key_mapping=key_mapping,
            )

        if _from_pretrained_supports_key_mapping():
            load_source = (
                resolved_path if resolved_from_hub else pretrained_model_name_or_path
            )
            load_kwargs = dict(kwargs)
            if resolved_from_hub:
                for hub_key in _HUB_RESOLVE_KWARGS:
                    load_kwargs.pop(hub_key, None)
            model, loading_info = super().from_pretrained(
                load_source,
                *model_args,
                state_dict=state_dict,
                key_mapping=effective_mapping,
                output_loading_info=True,
                **load_kwargs,
            )
        else:
            loaded_state = (
                state_dict
                if state_dict is not None
                else cls._load_local_checkpoint_state_dict(
                    resolved_path
                    if resolved_path is not None
                    else pretrained_model_name_or_path,
                    kwargs,
                )
            )
            if loaded_state is None:
                raise RuntimeError(
                    "DFlash2DraftModel.from_pretrained requires a transformers "
                    "version with key_mapping support (transformers >= 5.x or "
                    "4.53+) when loading non-local checkpoints: "
                    f"{pretrained_model_name_or_path!r}. Download the checkpoint "
                    "locally or upgrade transformers."
                )
            remapped_state = cls._remap_state_dict_keys(loaded_state, effective_mapping)
            config = kwargs.pop("config", None)
            kwargs.pop("variant", None)
            kwargs.pop("use_safetensors", None)
            model_load_kwargs = {
                key: kwargs.pop(key)
                for key in list(kwargs)
                if key in _MODEL_LOADING_KWARGS
            }
            config_kwargs = {
                key: kwargs.pop(key) for key in _CONFIG_LOADING_KWARGS if key in kwargs
            }
            if config is None:
                config, remaining_kwargs = cls.config_class.from_pretrained(
                    resolved_path
                    if resolved_path is not None
                    else pretrained_model_name_or_path,
                    return_unused_kwargs=True,
                    **config_kwargs,
                    **kwargs,
                )
            else:
                remaining_kwargs = kwargs
            model, loading_info = super().from_pretrained(
                None,
                *model_args,
                config=config,
                state_dict=remapped_state,
                output_loading_info=True,
                **model_load_kwargs,
                **remaining_kwargs,
            )

        cls._validate_post_load_info(
            model, loading_info, source=pretrained_model_name_or_path
        )
        if caller_wants_info:
            return model, loading_info
        return model

    def save_pretrained(
        self,
        save_directory,
        *args,
        is_main_process: bool = True,
        state_dict: dict[str, torch.Tensor] | None = None,
        **kwargs,
    ):
        """Export DFlash2 weights with upstream/vLLM bare selector codebook names.

        Upstream z-lab checkpoints and vLLM/SGLang's ``CandidateSelector`` store
        the two selector codebooks as bare ``nn.Parameter`` tensors
        (``candidate_selector.*_codebook``), whereas this training model wraps
        them in ``nn.Embedding`` (``..._codebook.weight``). vLLM's
        ``AutoWeightsLoader`` rejects ``..._codebook.weight`` on disk load,
        while ``DFlash2TrainerBackend._CHECKPOINT_KEY_ALIASES`` transparently
        maps the bare names back onto ``nn.Embedding`` on reload.
        """
        exported_state = state_dict
        if is_main_process or state_dict is not None:
            omit_embed = state_dict is None and not getattr(
                self, "_has_loaded_embed_tokens", True
            )
            source_state = self.state_dict() if state_dict is None else state_dict
            exported_state = {
                (
                    key[: -len(".weight")]
                    if key.endswith(self._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
                    else key
                ): value
                for key, value in source_state.items()
                if not (omit_embed and key == "embed_tokens.weight")
            }
        return super().save_pretrained(
            save_directory,
            *args,
            is_main_process=is_main_process,
            state_dict=exported_state,
            **kwargs,
        )


__all__ = [
    "CandidateSelector",
    "DFlash2Config",
    "DFlash2DraftModel",
    "GroupedDynamicCausalConv",
    "grouped_dynamic_convolve",
]
