"""Portable tree builder, with configurable budgets and no target calls."""

from functools import lru_cache

import numpy as np


def solve(
    ids,
    top,
    edges,
    budget=7,
    stops=(),
    max_leaves=3,
    depth_bonus=1.3,
    main_protection=0.5,
):
    """Multiple-choice knapsack over children, indexed by node and leaf budgets."""
    if not 1 <= budget <= 128:
        raise ValueError("budget must be 1..128")
    chain = np.cumprod(edges[0, :, 0] * np.array([1] + [depth_bonus] * (len(ids) - 1)))
    prior = np.cumprod(top)

    @lru_cache(None)
    def subtree(d, state):
        main = state == 3
        row = edges[0 if main else state, d]
        best = {(0, 0): (0.0, ())}
        # Ranks >= 2 share the same continuation state. At most max_leaves
        # siblings can fit, so lower scores in each class are dominated.
        seen = [0, 0]
        for r in np.argsort(-row, kind="stable").tolist():
            token = int(ids[d, r])
            terminal = token in stops
            if r >= 2:
                if seen[terminal] == max_leaves:
                    continue
                seen[terminal] += 1
            keep = main and r == 0
            w = row[r] * (depth_bonus if d else 1) * (chain[d - 1] if main and d else 1)
            base = w + (main_protection * max(0, prior[d] - w) if keep else 0)
            choices = {(1, 1): (base, ((token,),))}
            if d + 1 < min(budget, len(ids)) and not terminal:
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
                        and l + k <= max_leaves
                        and a + b > best.get(key, (-1, ()))[0]
                    ):
                        best[key] = a + b, paths + extra
        return best

    options = subtree(0, 3)
    for n in range(budget, 0, -1):
        valid = [v for (size, _), v in options.items() if size == n]
        if valid:
            return max(valid, key=lambda x: x[0])[1]
