"""Static-shape PA-Tree edge scoring for ACL graph capture."""

import torch
import torch.nn.functional as F

from .config import TreeOptions


class EdgeScorer:
    def __init__(self, weights, vocab, stops, tau, device, options=None):
        options = options or TreeOptions()
        self.options = options
        steps, k = options.draft_steps, options.draft_top_k
        model, other, grid, parent = weights

        def tensor(x):
            return torch.tensor(x, device=device, dtype=torch.float32)

        self.model = {k: tensor(v) for k, v in model.items()}
        self.other, self.grid, self.parent = map(tensor, (other, grid, parent))
        self.vocab, self.tau = vocab, tau
        self.stops = torch.tensor(stops or [-2], device=device, dtype=torch.int32)
        self.rank = torch.arange(k, device=device, dtype=torch.float32)
        self.depth = torch.arange(steps, device=device, dtype=torch.float32).view(
            1, 1, -1, 1
        )
        self.state = torch.arange(3, device=device, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        self.gaps = torch.arange(k + 1, device=device, dtype=torch.float32) / k
        self.mix = tensor(([0.85, 0.65, 0.65, 0.65] + [0] * steps)[:steps]).view(
            1, 1, -1, 1
        )
        self.corners = torch.tensor(
            [[i // 4, i // 2 % 2, i % 2] for i in range(8)], device=device
        )

    def _lookup(self, p, mid, draw):
        xyz = torch.stack((p.clamp_min(0).sqrt(), mid, draw.expand_as(p)), dim=-1)
        size = len(self.grid)
        resolution = 192 if size == 192 else 3 * size
        cell = (xyz * resolution).floor().clamp(0, resolution - 1)
        if len(self.grid) == 192:
            return self.grid[tuple(cell.long().unbind(-1))]
        # Interpolate the coarse table at the same cell centers as the reference.
        point = ((cell + 0.5) / 3 - 0.5).clamp(0, size - 1)
        low = point.floor()
        idx = (low.long().unsqueeze(-2) + self.corners).clamp_max(size - 1)
        v = self.grid[tuple(idx.unbind(-1))]
        frac = (point - low).unsqueeze(-2)
        w = torch.where(self.corners.bool(), frac, 1 - frac).prod(-1) * (v >= 0)
        total = w.sum(-1)
        return torch.where(total > 0.01, (v * w).sum(-1) / total.clamp_min(0.01), -1.0)

    def _mlp(self, key, x):
        m = self.model
        h = F.silu(x.flatten(0, -2) @ m[key + "W"] + m[key + "b"])
        return (h @ m[key + "V"][:, None] + m[key + "c"]).reshape(x.shape[:-1])

    def distribution(self, ids, values, past):
        # Shapes are [batch, representative parent state, depth, rank].
        n, steps, width = ids.shape
        history = past.shape[1]
        if history < 3:
            past = F.pad(past, (3 - history, 0), value=-1)
        h = past.shape[1]
        ids = ids.int()
        x = ids[:, None]
        d, r, s = self.depth, self.rank, self.state
        lp = F.log_softmax(values[:, None].float() / self.tau, dim=-1)
        p = lp.exp()
        other = (
            self.other[:-3].view(1, 1, -1, 1)
            - self.other[-3] * (lp * p).sum(-1, keepdim=True)
            + self.other[-2] * (lp[..., :1] - lp[..., 1:2])
            + self.other[-1]
        ).sigmoid()
        rho = torch.where(d > 0, s / (width * d.clamp_min(1)), 0.0)
        # Each representative prefix ends in rank s, with all earlier ranks zero.
        prefix = torch.where(
            d.transpose(-1, -2) == d - 1,
            ids[:, :, :3].transpose(1, 2)[:, :, None, :],
            x[..., 0].unsqueeze(2),
        )
        prefix = torch.where(d.transpose(-1, -2) < d, prefix, -2)
        recent = past.int()[:, None, None, :].expand(n, 3, steps, h)
        seq = torch.cat((recent, prefix), -1)
        last = seq.gather(-1, (d.long() + h - 1).expand(n, 3, steps, 1))
        matches = x[..., None] == past[:, None, None, None, :]
        counts = [matches.float().sum(-1).log1p()]
        for k in range(1, 4):
            key = seq.gather(-1, (d.long() + h - k).expand(n, 3, steps, 1))
            prev = F.pad(past[:, :-k], (k, 0), value=-2)[:, None, None, :]
            matches = matches & ((prev == key) & (key >= 0)).unsqueeze(-2)
            counts.append(matches.float().sum(-1).log1p())
        tok = values.new_zeros((n, 3, steps, width, 29))
        for j, v in enumerate(
            (
                1,
                d / (steps - 1),
                r / (width - 1),
                1 / (1 + r),
                lp / 8,
                p,
                p[..., :1],
                (lp[..., :1] - lp) / 8,
                rho,
                rho * p,
                p * d / (steps - 1),
                d * r / ((steps - 1) * (width - 1)),
                counts[0],
                x == last,
                (x[..., None] == prefix.unsqueeze(-2)).any(-1),
                *counts[1:],
            )
        ):
            tok[..., j] = v
        tok[..., 23] = (x[..., None] == self.stops).any(-1)
        tok[..., 24] = (past >= 0).float().sum(-1).view(n, 1, 1, 1) / max(history, 1)
        # Gaps and prior mass are identical across the three parent states.
        y, order = x.sort(-1)
        v = p.gather(-1, order) * (1 - other)
        a, b = F.pad(y, (1, 0)), F.pad(y, (0, 1), value=250000)
        gap = values.new_zeros((n, 1, steps, width + 1, 16))
        for j, t in enumerate(
            (
                a.float().log1p() / 13,
                b.float().log1p() / 13,
                (b - a - 1).clamp_min(0).float().log1p() / 13,
                a / 250000,
                b / 250000,
                self.gaps,
                other,
                d / (steps - 1),
                F.pad(v, (1, 0)),
                F.pad(v, (0, 1)),
            )
        ):
            gap[..., j] = t
        valid = F.pad(y, (0, 1), value=self.vocab) - F.pad(y, (1, 0), value=-1) > 1
        gap_prior = (
            other.clamp_min(1e-8) / valid.sum(-1, keepdim=True).clamp_min(1)
        ).log()
        logits = values.new_empty((n, 3, steps, 2 * width + 1))
        idx = order.expand(n, 3, steps, width)
        logits[..., ::2] = (gap_prior + self._mlp("gap", gap)).masked_fill(
            ~valid, -torch.inf
        )
        logits[..., 1::2] = (
            v.clamp_min(1e-8).log() + 4 * self._mlp("token", tok).gather(-1, idx).tanh()
        )
        return logits, idx, p[:, 0, :, 0]

    def __call__(self, ids, values, past, draws, greedy):
        logits, idx, top = self.distribution(ids, values, past)
        d = self.depth
        bins = logits.softmax(-1)
        cdf = bins.cumsum(-1)
        lo, hi = cdf[..., :-1:2], cdf[..., 1::2]
        u = draws[:, None, :, None]
        mass = bins[..., 1::2]
        smooth = ((hi - u) / self.options.cdf_width).sigmoid() - (
            (lo - u) / self.options.cdf_width
        ).sigmoid()
        base = mass + self.mix * (smooth - mass)
        edge = base
        blend = self.options.table_blend
        if blend:
            hit = self._lookup(mass, (hi + lo) * 0.5, u)
            edge = torch.where(
                (hit >= 0) & (d > 0), (1 - blend) * base + blend * hit, base
            )
        ranked = torch.zeros_like(edge).scatter_(-1, idx, edge)
        strength = self.options.parent_strength
        if strength:
            coef = self.parent[self.parent_index(ranked).long()]
            ranked = ranked * torch.where(d > 0, (1 - strength) + strength * coef, 1.0)
        raw = torch.zeros_like(mass).scatter_(-1, idx, mass)
        return top, torch.where(greedy.view(-1, 1, 1, 1), raw, ranked)

    def parent_index(self, ranked):
        bins = len(self.parent) // 24
        return (
            self.state * (6 * bins)
            + ((self.depth >= 3) * 3 + self.rank.clamp_max(2)) * bins
            + (ranked * bins).floor().clamp(0, bins - 1)
        )
