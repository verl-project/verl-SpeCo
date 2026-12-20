# SPDX-License-Identifier: Apache-2.0
"""Training-only DSpark hybrid: selective historical writes and parallel block reads."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .base import positive_dimension
from .cache import dimension
from .gqa import GQAAttentionKind


class MambaBlockKind(GQAAttentionKind):
    name = "mamba2_block"
    draft_models = frozenset({"dspark"})
    target_attention_types = ()
    defaults = dict(
        mamba_state_size=64,
        mamba_conv_width=4,
        mamba_head_dim=64,
        mamba_version=1,
        mamba_state_dtype="float32",
    )
    config_fields = (*GQAAttentionKind.config_fields, *defaults, "mamba_inner_size")

    def window_config(self, window, num_layers):
        if window is not None:
            raise ValueError("mamba2_block cannot implement sliding windows")
        return {}

    def validate_serving(self, config):
        raise ValueError("mamba2_block is training only")

    def validate(self, config):
        for key, value in self.defaults.items():
            if not hasattr(config, key):
                setattr(config, key, value)
        if not hasattr(config, "mamba_inner_size"):
            config.mamba_inner_size = config.hidden_size
        for key in (
            "mamba_inner_size",
            "mamba_head_dim",
            "mamba_conv_width",
            "mamba_state_size",
            "num_attention_heads",
            "num_key_value_heads",
        ):
            positive_dimension(key, getattr(config, key))
        if config.mamba_version != 1 or config.mamba_state_dtype != "float32":
            raise ValueError("Expected mamba_version=1 and FP32 state")
        if config.mamba_inner_size % config.mamba_head_dim:
            raise ValueError("mamba_head_dim must divide mamba_inner_size")
        if config.num_attention_heads % config.num_key_value_heads:
            raise ValueError("Invalid block GQA head count")
        if config.sliding_window is not None or "sliding_attention" in (
            config.layer_types or []
        ):
            raise ValueError("mamba2_block cannot implement sliding windows")

    def cache_bytes(self, config, context_len, dtype_bytes, tp_size):
        if tp_size != 1:
            raise ValueError("mamba2_block state layout only supports TP=1")
        inner = dimension(config, "mamba_inner_size")
        n = dimension(config, "mamba_state_size")
        width = dimension(config, "mamba_conv_width")
        return dimension(config, "num_hidden_layers") * (
            4 * inner * n + dtype_bytes * (width - 1) * (inner + n)
        )

    def build_attention(self, config, layer_idx):
        return MambaBlockAttention(config)


class MambaBlockAttention(nn.Module):
    """One state per sequence. No speculative token is ever written to it."""

    chunk_size = 64

    def __init__(self, config):
        super().__init__()
        from ..modeling_dflash import DFlashAttention, DFlashRMSNorm

        self.local = DFlashAttention(config)
        self.k = positive_dimension("block_size", config.block_size)
        self.inner = config.mamba_inner_size
        self.p = config.mamba_head_dim
        self.heads = self.inner // self.p
        self.n = config.mamba_state_size
        self.width = config.mamba_conv_width
        channels = self.inner + self.n
        self.in_proj = nn.Linear(config.hidden_size, channels + self.heads, bias=False)
        self.conv = nn.Conv1d(channels, channels, self.width, groups=channels)
        self.a_log = nn.Parameter(torch.zeros(self.heads))
        self.dt_bias = nn.Parameter(torch.full((self.heads,), -3.0))
        self.offset = nn.Embedding(self.k, config.hidden_size)
        nn.init.normal_(self.offset.weight, std=0.02)
        self.read_proj = nn.Linear(config.hidden_size, channels, bias=False)
        self.norm = DFlashRMSNorm(self.inner, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.inner, config.hidden_size, bias=False)

    def initial_state(self):
        weight = self.in_proj.weight
        return (
            weight.new_zeros(self.heads, self.p, self.n, dtype=torch.float32),
            weight.new_zeros(self.width - 1, self.inner + self.n),
        )

    def _writes(self, context, history):
        u, raw = self.in_proj(context).split([self.inner + self.n, self.heads], -1)
        seq = torch.cat((history.to(u.dtype), u))
        values = F.silu(self.conv(seq.T.unsqueeze(0)).squeeze(0).T)
        x, b = values.float().split([self.inner, self.n], -1)
        dt = F.softplus(raw.float() + self.dt_bias.float())
        return (
            x.reshape(-1, self.heads, self.p) * dt[..., None],
            b,
            -self.a_log.float().exp() * dt,
            seq[len(context) :].clone(),
        )

    def append_context(self, state, context):
        """Independent token recurrence for a confirmed [T,H] segment."""
        s, history = state
        if not len(context):
            return state
        x, b, log_decay, history = self._writes(context, history)
        for xt, bt, ld in zip(x, b, log_decay, strict=True):
            s = ld.exp()[:, None, None] * s + xt[:, :, None] * bt
        return s, history

    def _queries(self, blocks):
        c, z = self.read_proj(blocks + self.offset.weight).split(
            [self.n, self.inner], -1
        )
        return c.float(), z

    def _combine(self, blocks, read, z):
        # Only relative distances within a block matter for RoPE.
        pos = torch.arange(self.k, device=blocks.device).expand(len(blocks), -1)
        local = self.local(blocks, blocks[:, :0], pos, pos[:, :0])
        mixed = self.norm(read.flatten(-2).to(z.dtype)) * F.silu(z)
        return local + self.out_proj(mixed)

    def propose(self, state, blocks):
        """Read [A,K,H] queries at a common prefix without changing state."""
        c, z = self._queries(blocks)
        with torch.autocast(device_type=blocks.device.type, enabled=False):
            read = torch.einsum("hpn,akn->akhp", state[0], c)
        return self._combine(blocks, read, z)

    def _chunk(self, s, x, b, ld, c, ends):
        # Prefix sums of log decays. Each read covers [0,end) exclusively.
        # Contract B with C before X, avoiding a [T,heads,P,N] state tensor.
        with torch.autocast(device_type=x.device.type, enabled=False):
            cum = F.pad(ld.cumsum(0), (0, 0, 1, 0))
            prefix = cum[ends]
            diff = prefix[:, None, :] - cum[None, 1:, :]
            future = torch.arange(len(x), device=x.device)[None, :] >= ends[:, None]
            weights = diff.masked_fill(future[..., None], -torch.inf).exp()
            prev = torch.einsum("hpn,akn->akhp", s, c) * prefix.exp()[:, None, :, None]
            scores = torch.einsum("akn,tn->akt", c, b)
            read = prev + torch.einsum(
                "akth,thp->akhp", scores[..., None] * weights[:, None], x
            )
            last = x * (cum[-1] - cum[1:]).exp()[..., None]
            new = cum[-1].exp()[:, None, None] * s + torch.einsum(
                "thp,tn->hpn", last, b
            )
            return new, read

    def _sequence(self, context, blocks, anchors, keep):
        order = anchors.masked_fill(~keep, 0).argsort()
        ends = anchors.masked_fill(~keep, 0)[order]
        c, z = self._queries(blocks[order])
        state, history = self.initial_state()
        x, b, ld, _ = self._writes(context, history)
        boundaries = torch.arange(0, len(context), self.chunk_size, device=ends.device)
        counts = torch.searchsorted(
            ends, boundaries + self.chunk_size, right=True
        ).tolist()
        reads = []
        start = 0
        for i, stop in enumerate(counts):
            lo = i * self.chunk_size
            segment = slice(lo, lo + self.chunk_size)
            args = (
                state,
                x[segment],
                b[segment],
                ld[segment],
                c[start:stop],
                ends[start:stop] - lo,
            )
            if self.training and torch.is_grad_enabled():
                state, read = checkpoint(self._chunk, *args, use_reentrant=False)
            else:
                state, read = self._chunk(*args)
            reads.append(read)
            start = stop
            if stop == len(ends):
                break
        output = self._combine(blocks[order], torch.cat(reads), z)[order.argsort()]
        return output.masked_fill(~keep[:, None, None], 0)

    def forward(
        self,
        draft_hidden,
        context_hidden,
        draft_position_ids,
        context_position_ids,
        block_mask=None,
        dense_attention_mask=None,
        *,
        block_layout=None,
    ):
        if (
            block_layout is None
            or block_mask is not None
            or dense_attention_mask is not None
        ):
            raise ValueError(
                "mamba2_block requires explicit anchors and no attention mask"
            )
        if len(block_layout) not in (2, 3):
            raise ValueError("Invalid mamba2_block layout")
        anchors, keep = block_layout[:2]
        document_ids = block_layout[2] if len(block_layout) == 3 else None
        batch, length, hidden = draft_hidden.shape
        if (
            anchors.shape != keep.shape
            or anchors.shape != (batch, length // self.k)
            or length % self.k
            or keep.dtype != torch.bool
            or not context_hidden.size(1)
        ):
            raise ValueError("Invalid mamba2_block layout")
        if ((anchors[keep] < 0) | (anchors[keep] >= context_hidden.size(1))).any():
            raise ValueError("Anchor outside the context")
        blocks = draft_hidden.reshape(batch, -1, self.k, hidden)
        if document_ids is not None:
            if (
                document_ids.shape != context_hidden.shape[:2]
                or document_ids.dtype != torch.long
                or document_ids.device != anchors.device
                or (document_ids < -1).any()
            ):
                raise ValueError("Invalid mamba2_block document IDs")
            selected_docs = document_ids.gather(
                1, anchors.clamp(0, context_hidden.size(1) - 1)
            )
            if (keep & (selected_docs < 0)).any():
                raise ValueError("Mamba anchor points to packing padding")
            return torch.stack(
                [
                    self._packed_sequence(context, queries, positions, active, docs)
                    for context, queries, positions, active, docs in zip(
                        context_hidden, blocks, anchors, keep, document_ids, strict=True
                    )
                ]
            ).reshape_as(draft_hidden)
        outputs = [
            self._sequence(*args)
            for args in zip(context_hidden, blocks, anchors, keep, strict=True)
        ]
        return torch.stack(outputs).reshape_as(draft_hidden)

    def _packed_sequence(self, context, blocks, anchors, keep, document_ids):
        """Reset both the SSM and convolution history at each document boundary."""
        ids, counts = torch.unique_consecutive(document_ids, return_counts=True)
        output = None
        seen = set()
        start = 0
        has_reads = False
        for doc, count in zip(ids.tolist(), counts.tolist(), strict=True):
            end = start + count
            if doc >= 0:
                if doc in seen:
                    raise ValueError("Packed Mamba documents must be contiguous")
                seen.add(doc)
                slots = (
                    (keep & (anchors >= start) & (anchors < end)).nonzero().flatten()
                )
                if slots.numel():
                    # Do not scan another document or its alignment padding.
                    read = self._sequence(
                        context[start:end],
                        blocks[slots],
                        anchors[slots] - start,
                        torch.ones_like(slots, dtype=torch.bool),
                    )
                    if output is None:
                        # Autocast projections can return BF16 from FP32 inputs.
                        # Preserve the read dtype, including inactive block slots.
                        output = read.new_zeros(blocks.shape)
                    output = output.index_copy(0, slots, read)
                    has_reads = True
            start = end
        if not has_reads:
            # Keep zero gradients for every parameter on an empty DDP rank.
            dummy = self._sequence(
                context[:1], blocks[:1], anchors.new_zeros(1), keep.new_zeros(1)
            )
            output = dummy.new_zeros(blocks.shape) + dummy.sum() * 0
        return output
