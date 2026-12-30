"""Portable tree builder, with a three-leaf limit and no target calls."""

from functools import lru_cache

import numpy as np


def features(ids, logits, history, prefix, ranks, vocab, other, temperature, stops=()):
    """Return token inputs (in ID order), gap inputs, log priors and rank permutation."""
    ids = np.asarray(ids, dtype=int)
    x = np.asarray(logits, dtype=float)
    if ids.shape != (16,) or len(set(ids)) < 16 or min(ids) < 0 or max(ids) >= vocab:
        raise ValueError("invalid Top-16 IDs")
    if x.shape != (16,) or not np.isfinite(x).all() or np.any(np.diff(x) > 0):
        raise ValueError("supply 16 finite draft logits in descending order")
    if (
        not 0 < other < 1
        or temperature <= 0
        or len(prefix) != len(ranks)
        or len(ranks) > 6
    ):
        raise ValueError("invalid omitted mass, temperature or parent path")
    x = (x - x.max()) / temperature
    lp = x - np.log(np.exp(x).sum())
    p = np.exp(lp)
    h = list(history[-96:])
    past = h + list(prefix)
    d = len(prefix)
    rho = sum(ranks) / (16 * max(d, 1))
    r = np.arange(16)
    tok = np.zeros((16, 29))
    tok[:, :12] = np.stack(
        np.broadcast_arrays(
            1,
            d / 6,
            r / 15,
            1 / (1 + r),
            lp / 8,
            p,
            p[0],
            (lp[0] - lp) / 8,
            rho,
            rho * p,
            p * d / 6,
            d * r / 90,
        ),
        axis=1,
    )
    for k in range(4):
        if len(past) < k:
            continue
        hits = [h[j] for j in range(k, len(h)) if not k or h[j - k : j] == past[-k:]]
        tok[:, 12 if not k else 14 + k] = np.log1p([hits.count(i) for i in ids])
    tok[:, 13] = ids == (past[-1] if past else -1)
    tok[:, 14] = np.isin(ids, list(prefix))
    tok[:, 23] = np.isin(ids, list(stops))
    tok[:, 24] = len(h) / 96
    order = ids.argsort()
    y = ids[order]
    v = p[order] * (1 - other)
    a, b = np.r_[0, y], np.r_[y, 250000]
    valid = np.diff(np.r_[-1, y, vocab]) > 1
    gap = np.zeros((17, 16))
    gap[:, :10] = np.stack(
        np.broadcast_arrays(
            np.log1p(a) / 13,
            np.log1p(b) / 13,
            np.log1p(np.maximum(b - a - 1, 0)) / 13,
            a / 250000,
            b / 250000,
            np.arange(17) / 16,
            other,
            d / 6,
            np.r_[0, v],
            np.r_[v, 0],
        ),
        axis=1,
    )
    prior = np.full(33, -np.inf)
    prior[1::2] = np.log(np.maximum(v, 1e-8))
    if valid.any():
        prior[::2][valid] = np.log(max(other, 1e-8) / valid.sum())
    return tok[order], gap, prior, order


def forward(model, rows):
    tok, gap, prior = rows
    score = prior.copy()

    for key, x, start in [("token", tok, 1), ("gap", gap, 0)]:
        a = x @ model[key + "W"] + model[key + "b"]
        sig = 1 / (1 + np.exp(-np.clip(a, -60, 60)))
        h = a * sig
        y = h @ model[key + "V"] + model[key + "c"]
        score[:, start::2] += 4 * np.tanh(y) if start else y

    p = np.exp(score - score.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def intervals(bins):
    hi = np.cumsum(bins, axis=-1)
    return hi[..., :-1:2], hi[..., 1::2]


def score(bins, depth, draw, grid=None):
    lo, hi = intervals(bins)
    p = hi - lo

    def sigmoid(x):
        return 1 / (1 + np.exp(-x / 0.08))

    mix = (0.85, 0.65, 0.65, 0.65, 0, 0, 0)[depth]
    base = p + mix * (sigmoid(hi - draw) - sigmoid(lo - draw) - p)
    if grid is None or depth == 0:
        return base
    # Evaluate the coarse grid at the center of the corresponding 192-bin cell.
    k = len(grid)
    coords = np.array([np.sqrt(np.maximum(p, 0)), (hi + lo) / 2, np.full_like(p, draw)])
    if k == 192:
        hit = grid[tuple(np.clip((coords * 192).astype(int), 0, 191))]
        return np.where(hit >= 0, 0.5 * (base + hit), base)
    xyz = ((np.clip(np.floor(coords * 192), 0, 191) + 0.5) * k / 192 - 0.5).clip(
        0, k - 1
    )
    low = xyz.astype(int)
    value = weight = 0
    for corner in np.ndindex(2, 2, 2):
        off = np.array(corner)[:, None]
        v = grid[tuple(np.minimum(low + off, k - 1))]
        w = np.where(off, xyz - low, 1 - (xyz - low)).prod(0) * (v >= 0)
        weight += w
        value += w * v
    return np.where(
        weight > 0.01, 0.5 * (base + value / np.maximum(weight, 0.01)), base
    )


def parent_index(depth, parent, ranked_scores):
    rank = np.minimum(2, np.arange(16))
    return (
        parent * 72
        + ((depth >= 3) * 3 + rank) * 12
        + np.clip((ranked_scores * 12).astype(int), 0, 11)
    )


def solve(ids, top, edges, budget=7, stops=()):
    """Multiple-choice knapsack over children, indexed by node and leaf budgets."""
    if not 1 <= budget <= 7:
        raise ValueError("budget must be 1..7")
    chain = np.cumprod(edges[0, :, 0] * np.array([1] + [1.3] * 6))
    prior = np.cumprod(top)

    @lru_cache(None)
    def subtree(d, state):
        main = state == 3
        row = edges[0 if main else state, d]
        best = {(0, 0): (0.0, ())}
        # Ranks >= 2 share the same continuation state. At most three
        # siblings can fit, so lower scores in each class are dominated.
        seen = [0, 0]
        for r in np.argsort(-row, kind="stable").tolist():
            token = int(ids[d, r])
            terminal = token in stops
            if r >= 2:
                if seen[terminal] == 3:
                    continue
                seen[terminal] += 1
            keep = main and r == 0
            w = row[r] * (1.3 if d else 1) * (chain[d - 1] if main and d else 1)
            base = w + (0.5 * max(0, prior[d] - w) if keep else 0)
            choices = {(1, 1): (base, ((token,),))}
            if d + 1 < budget and not terminal:
                child = subtree(d + 1, 3 if keep else min(r, 2))
                for (n, l), (val, paths) in child.items():
                    if n:
                        choices[n + 1, l] = (
                            base + (1 if keep else w) * val,
                            tuple((token,) + p for p in paths),
                        )
            for (n, l), (a, paths) in list(best.items()):
                for (m, k), (b, extra) in choices.items():
                    key = n + m, l + k
                    if (
                        n + m <= budget - d
                        and l + k <= 3
                        and a + b > best.get(key, (-1, ()))[0]
                    ):
                        best[key] = a + b, paths + extra
        return best

    options = subtree(0, 3)
    for n in range(budget, 0, -1):
        valid = [v for (size, _), v in options.items() if size == n]
        if valid:
            return max(valid, key=lambda x: x[0])[1]


def propose(
    model,
    ids,
    logits,
    history,
    draws,
    vocab,
    other,
    temperature=1.0,
    stops=(),
    budget=7,
    grid=None,
    parent=None,
):
    """Return leaf paths in token IDs. A verifier must preserve each path's ancestors."""
    greedy = draws is None
    if greedy:
        draws = np.zeros(7)
    ids, logits, draws = map(np.asarray, (ids, logits, draws))
    if ids.shape != (7, 16) or logits.shape != ids.shape or draws.shape != (7,):
        raise ValueError("expected ids/logits [7,16] and draws [7]")
    if not np.all((draws >= 0) & (draws < 1)):
        raise ValueError("draws must be uniform values in [0,1)")
    omitted = np.broadcast_to(other, (7,))
    rows = []
    for s in range(3):
        for d in range(7):
            ranks = [0] * (d - 1) + [s] if d else []
            prefix = [ids[j, r] for j, r in enumerate(ranks)]
            rows.append(
                features(
                    ids[d],
                    logits[d],
                    history,
                    prefix,
                    ranks,
                    vocab,
                    omitted[d],
                    temperature,
                    stops,
                )
            )
    bins = forward(model, [np.stack(x) for x in list(zip(*rows))[:3]])
    edges = np.empty((3, 7, 16))
    for i, dist in enumerate(bins):
        s, d = divmod(i, 7)
        edges[s, d, rows[i][3]] = (
            dist[1::2] if greedy else score(dist, d, draws[d], grid)
        )
        if not greedy and parent is not None and d:
            edges[s, d] *= parent[parent_index(d, s, edges[s, d])]
    top = 1 / np.exp((logits - logits[:, :1]) / temperature).sum(1)
    return solve(ids, top, edges, budget, stops)
