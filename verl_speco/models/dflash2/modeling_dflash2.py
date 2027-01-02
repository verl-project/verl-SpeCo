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

from collections.abc import Mapping
import inspect
import math
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel

from verl_speco.models.dflash import DFlashDraftModel

from .configuration_dflash2 import DFlash2Config

_DFLASH2_MODULE_KEY_MARKERS = ("attention_conv.", "mlp_conv.", "candidate_selector.")


def _is_dflash2_module_key(key: str) -> bool:
    return any(marker in key for marker in _DFLASH2_MODULE_KEY_MARKERS)


def _from_pretrained_supports_key_mapping() -> bool:
    """Return True when installed ``transformers`` natively consumes ``key_mapping``.

    ``transformers`` >= 4.51 (and 5.x, which project CI pins at >= 5.5.3)
    consumes ``key_mapping`` inside ``PreTrainedModel.from_pretrained``; older
    4.x builds forward unknown kwargs to ``__init__`` or ignore them silently.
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


def _save_pretrained_supports_save_original_format() -> bool:
    """Return True when ``PreTrainedModel.save_pretrained`` accepts ``save_original_format``."""
    try:
        if (
            "save_original_format"
            in inspect.signature(PreTrainedModel.save_pretrained).parameters
        ):
            return True
    except (TypeError, ValueError):
        pass
    try:
        source = inspect.getsource(PreTrainedModel.save_pretrained)
    except (OSError, TypeError):
        return False
    return (
        'kwargs.pop("save_original_format"' in source
        or "kwargs.pop('save_original_format'" in source
    )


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
    _CANONICAL_SELECTOR_KEYS = frozenset(
        {
            "candidate_selector.hidden_projection.weight",
            *_EXPORT_CODEBOOK_WEIGHT_SUFFIXES,
        }
    )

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
    def _build_effective_key_mapping(
        cls, caller_key_mapping: Mapping[str, str] | None = None
    ) -> dict[str, str]:
        """Build single-step ``key_mapping`` rules for 4.51+/4.57.x and 5.x.

        Transformers 4.51/4.57 stops after the first matching ``key_mapping``
        entry, whereas 5.x applies matching entries in order. Placing anchored
        prefix+codebook rules ahead of generic prefix-stripping rules makes both
        engines canonicalize ``model.`` (or caller-stripped) bare codebooks in a
        single step.
        """
        mapping: dict[str, str] = {}
        if caller_key_mapping:
            for pattern, replacement in caller_key_mapping.items():
                if (
                    replacement == ""
                    and pattern.startswith("^")
                    and not pattern.endswith("$")
                ):
                    prefix_body = pattern[1:]
                    for weight_key in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
                        bare_key = weight_key.removesuffix(".weight")
                        mapping.setdefault(
                            rf"^(?:{prefix_body})model\.{re.escape(bare_key)}$",
                            weight_key,
                        )
                    for weight_key in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
                        bare_key = weight_key.removesuffix(".weight")
                        mapping.setdefault(
                            rf"^(?:{prefix_body}){re.escape(bare_key)}$",
                            weight_key,
                        )
                    mapping.setdefault(rf"^(?:{prefix_body})model\.", "")
                mapping[pattern] = replacement
        for weight_key in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
            bare_key = weight_key.removesuffix(".weight")
            mapping.setdefault(rf"^model\.{re.escape(bare_key)}$", weight_key)
        for weight_key in cls._EXPORT_CODEBOOK_WEIGHT_SUFFIXES:
            bare_key = weight_key.removesuffix(".weight")
            mapping.setdefault(rf"^{re.escape(bare_key)}$", weight_key)
        mapping.setdefault(r"^model\.", "")
        return mapping

    @classmethod
    def _validate_in_memory_state_dict_keys(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        *,
        effective_mapping: Mapping[str, str],
        source: Any,
    ) -> None:
        """Fail closed on mixed ``model.`` prefixes or colliding keys in ``state_dict``."""
        seen_first_match: dict[str, str] = {}
        seen_sequential: dict[str, str] = {}
        model_prefixed: list[str] = []
        unprefixed: list[str] = []
        for raw_key in state_dict:
            if raw_key.startswith("model."):
                model_prefixed.append(raw_key)
            else:
                unprefixed.append(raw_key)
            first_target = raw_key
            for pattern, replacement in effective_mapping.items():
                rewritten, count = re.subn(pattern, replacement, first_target)
                if count > 0:
                    first_target = rewritten
                    break
            seq_target = raw_key
            for pattern, replacement in effective_mapping.items():
                seq_target = re.sub(pattern, replacement, seq_target)
            if first_target in seen_first_match:
                raise ValueError(
                    f"Conflicting DFlash2 checkpoint keys {seen_first_match[first_target]!r} "
                    f"and {raw_key!r} both map to {first_target!r} in {source!r}. "
                    f"{cls._supported_layout_summary()}"
                )
            if seq_target in seen_sequential:
                raise ValueError(
                    f"Conflicting DFlash2 checkpoint keys {seen_sequential[seq_target]!r} "
                    f"and {raw_key!r} both map to {seq_target!r} in {source!r}. "
                    f"{cls._supported_layout_summary()}"
                )
            seen_first_match[first_target] = raw_key
            seen_sequential[seq_target] = raw_key
        if model_prefixed and unprefixed:
            raise ValueError(
                f"Mixed DFlash2 checkpoint key prefixes in {source!r}: "
                f"prefixed={sorted(model_prefixed)[:4]} "
                f"unprefixed={sorted(unprefixed)[:4]}. "
                f"{cls._supported_layout_summary()}"
            )

    @classmethod
    def _validate_post_load_info(
        cls,
        model: "DFlash2DraftModel",
        loading_info: Mapping[str, Any],
        *,
        source: Any,
        device_map: Any = None,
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

        if device_map is None:
            meta_tensors = sorted(
                [
                    name
                    for name, param in model.named_parameters()
                    if param.device.type == "meta"
                ]
                + [
                    name
                    for name, buf in model.named_buffers()
                    if buf.device.type == "meta"
                ]
            )
            if meta_tensors:
                raise ValueError(
                    f"DFlash2 checkpoint {source!r} left unmaterialized meta tensors "
                    f"after load: meta={meta_tensors[:8]}"
                    f"{'...' if len(meta_tensors) > 8 else ''}."
                )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *model_args,
        state_dict=None,
        key_mapping=None,
        **kwargs,
    ):
        """Load DFlash2 weights through HuggingFace's native ``key_mapping`` loader.

        Supports unprefixed (``candidate_selector.*_codebook[.weight]``) and
        ``model.``-prefixed (``model.candidate_selector.*_codebook[.weight]``)
        layouts for local directories, sharded/variant artifacts, Hub repos, and
        explicit ``state_dict`` loads on ``transformers >= 4.51`` (project CI
        pins ``>= 5.5.3``). Older builds without native ``key_mapping`` fail
        closed with ``RuntimeError``. Unsupported prefixes, unexpected keys,
        incomplete backbone or DFlash2 modules, and uncontracted missing
        embeddings fail closed with ``ValueError`` (native shape/file errors
        propagate as ``RuntimeError``/``OSError``).
        """
        if not _from_pretrained_supports_key_mapping():
            raise RuntimeError(
                "DFlash2DraftModel.from_pretrained requires transformers >= 4.51 "
                "(project CI pins >= 5.5.3) with native key_mapping support."
            )
        caller_wants_info = bool(kwargs.pop("output_loading_info", False))
        effective_mapping = cls._build_effective_key_mapping(key_mapping)
        if state_dict is not None:
            cls._validate_in_memory_state_dict_keys(
                state_dict,
                effective_mapping=effective_mapping,
                source=pretrained_model_name_or_path,
            )
        model, loading_info = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            state_dict=state_dict,
            key_mapping=effective_mapping,
            output_loading_info=True,
            **kwargs,
        )
        cls._validate_post_load_info(
            model,
            loading_info,
            source=pretrained_model_name_or_path,
            device_map=kwargs.get("device_map"),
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
        omit_embed = not getattr(self, "_has_loaded_embed_tokens", True)
        source_state = self.state_dict() if state_dict is None else state_dict
        exported_state = {
            (
                key[: -len(".weight")]
                if key.endswith(self._EXPORT_CODEBOOK_WEIGHT_SUFFIXES)
                else key
            ): value
            for key, value in source_state.items()
            if not (
                omit_embed
                and (
                    key == "embed_tokens.weight" or key.endswith(".embed_tokens.weight")
                )
            )
        }
        save_kwargs = dict(kwargs)
        if _save_pretrained_supports_save_original_format():
            # Prevent transformers 5.19+ from reversing key_mapping back onto
            # non-codebook weights (which would emit mixed model./unprefixed keys).
            save_kwargs.setdefault("save_original_format", False)
        return super().save_pretrained(
            save_directory,
            *args,
            is_main_process=is_main_process,
            state_dict=exported_state,
            **save_kwargs,
        )


__all__ = [
    "CandidateSelector",
    "DFlash2Config",
    "DFlash2DraftModel",
    "GroupedDynamicCausalConv",
    "grouped_dynamic_convolve",
]
