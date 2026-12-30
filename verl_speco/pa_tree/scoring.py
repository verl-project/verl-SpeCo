"""Static-shape PA-Tree edge scoring for ACL graph capture."""

import torch
import torch.nn.functional as F


class EdgeScorer:
    def __init__(self, weights, vocab, stops, tau, device):
        model, other, grid, parent = weights

        def tensor(x):
            return torch.tensor(x, device=device, dtype=torch.float32)

        self.model = {k: tensor(v) for k, v in model.items()}
        self.other, self.grid, self.parent = map(tensor, (other, grid, parent))
        self.vocab, self.tau = vocab, tau
        self.stops = torch.tensor(stops or [-2], device=device, dtype=torch.int32)
        self.rank = torch.arange(16, device=device, dtype=torch.float32)
        self.depth = torch.arange(7, device=device, dtype=torch.float32).view(
            1, 1, 7, 1
        )
        self.state = torch.arange(3, device=device, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        self.gaps = torch.arange(17, device=device, dtype=torch.float32) / 16
        self.mix = tensor([0.85, 0.65, 0.65, 0.65, 0, 0, 0]).view(1, 1, 7, 1)
        self.corners = torch.tensor(
            [[i // 4, i // 2 % 2, i % 2] for i in range(8)], device=device
        )

    def _lookup(self, p, mid, draw):
        xyz = torch.stack((p.clamp_min(0).sqrt(), mid, draw.expand_as(p)), dim=-1)
        cell = (xyz * 192).floor().clamp(0, 191)
        if len(self.grid) == 192:
            return self.grid[tuple(cell.long().unbind(-1))]
        # Interpolate the 64^3 table at the same cell centers as the reference.
        point = ((cell + 0.5) / 3 - 0.5).clamp(0, 63)
        low = point.floor()
        idx = (low.long().unsqueeze(-2) + self.corners).clamp_max(63)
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
        n = ids.shape[0]
        ids = ids.int()
        x = ids[:, None]
        d, r, s = self.depth, self.rank, self.state
        lp = F.log_softmax(values[:, None].float() / self.tau, dim=-1)
        p = lp.exp()
        other = (
            self.other[:7].view(1, 1, 7, 1)
            - self.other[7] * (lp * p).sum(-1, keepdim=True)
            + self.other[8] * (lp[..., :1] - lp[..., 1:2])
            + self.other[9]
        ).sigmoid()
        rho = torch.where(d > 0, s / (16 * d.clamp_min(1)), 0.0)
        # Each representative prefix ends in rank s, with all earlier ranks zero.
        prefix = torch.where(
            d.transpose(-1, -2) == d - 1,
            ids[:, :, :3].transpose(1, 2)[:, :, None, :],
            x[..., 0].unsqueeze(2),
        )
        prefix = torch.where(d.transpose(-1, -2) < d, prefix, -2)
        recent = past.int()[:, None, None, :].expand(n, 3, 7, 96)
        seq = torch.cat((recent, prefix), -1)
        last = seq.gather(-1, (d.long() + 95).expand(n, 3, 7, 1))
        matches = x[..., None] == past[:, None, None, None, :]
        counts = [matches.float().sum(-1).log1p()]
        for k in range(1, 4):
            key = seq.gather(-1, (d.long() + 96 - k).expand(n, 3, 7, 1))
            prev = F.pad(past[:, :-k], (k, 0), value=-2)[:, None, None, :]
            matches = matches & ((prev == key) & (key >= 0)).unsqueeze(-2)
            counts.append(matches.float().sum(-1).log1p())
        tok = values.new_zeros((n, 3, 7, 16, 29))
        for j, v in enumerate(
            (
                1,
                d / 6,
                r / 15,
                1 / (1 + r),
                lp / 8,
                p,
                p[..., :1],
                (lp[..., :1] - lp) / 8,
                rho,
                rho * p,
                p * d / 6,
                d * r / 90,
                counts[0],
                x == last,
                (x[..., None] == prefix.unsqueeze(-2)).any(-1),
                *counts[1:],
            )
        ):
            tok[..., j] = v
        tok[..., 23] = (x[..., None] == self.stops).any(-1)
        tok[..., 24] = (past >= 0).float().sum(-1).view(n, 1, 1, 1) / 96
        # Gaps and prior mass are identical across the three parent states.
        y, order = x.sort(-1)
        v = p.gather(-1, order) * (1 - other)
        a, b = F.pad(y, (1, 0)), F.pad(y, (0, 1), value=250000)
        gap = values.new_zeros((n, 1, 7, 17, 16))
        for j, t in enumerate(
            (
                a.float().log1p() / 13,
                b.float().log1p() / 13,
                (b - a - 1).clamp_min(0).float().log1p() / 13,
                a / 250000,
                b / 250000,
                self.gaps,
                other,
                d / 6,
                F.pad(v, (1, 0)),
                F.pad(v, (0, 1)),
            )
        ):
            gap[..., j] = t
        valid = F.pad(y, (0, 1), value=self.vocab) - F.pad(y, (1, 0), value=-1) > 1
        gap_prior = (
            other.clamp_min(1e-8) / valid.sum(-1, keepdim=True).clamp_min(1)
        ).log()
        logits = values.new_empty((n, 3, 7, 33))
        idx = order.expand(n, 3, 7, 16)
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
        smooth = ((hi - u) / 0.08).sigmoid() - ((lo - u) / 0.08).sigmoid()
        base = mass + self.mix * (smooth - mass)
        hit = self._lookup(mass, (hi + lo) * 0.5, u)
        edge = torch.where((hit >= 0) & (d > 0), 0.5 * (base + hit), base)
        ranked = torch.zeros_like(edge).scatter_(-1, idx, edge)
        key = self.parent_index(ranked)
        ranked = ranked * torch.where(d > 0, self.parent[key.long()], 1.0)
        raw = torch.zeros_like(mass).scatter_(-1, idx, mass)
        return top, torch.where(greedy.view(-1, 1, 1, 1), raw, ranked)

    def parent_index(self, ranked):
        return (
            self.state * 72
            + ((self.depth >= 3) * 3 + self.rank.clamp_max(2)) * 12
            + (ranked * 12).floor().clamp(0, 11)
        )
