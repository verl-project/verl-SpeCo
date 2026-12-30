"""Bridge full-vocabulary draft candidates and Ascend's packed tree layout."""

from pathlib import Path

import numpy as np

SHAPES = {
    name + suffix: shape
    for name, n, w in (("token", 29, 48), ("gap", 16, 24))
    for suffix, shape in zip("WbVc", ((n, w), (w,), (w,), (1,)))
}


def load_weights(directory, other_mass=None, steps=None):
    """Read a user-provided reference export or original M0O1 calibration bundle."""
    truncate = steps is not None
    steps = 7 if steps is None else steps
    root = Path(directory)
    if (root / "model.npz").exists():
        with np.load(root / "model.npz", allow_pickle=False) as f:
            model = {key: f[key] for key in SHAPES}
    else:
        import torch

        state = torch.load(
            root / "calibrators.pt", map_location="cpu", weights_only=True
        )["M0O1"]
        model = {}
        for key in ("token", "gap"):
            for suffix, name in zip(
                "WbVc", ("0.weight", "0.bias", "2.weight", "2.bias")
            ):
                x = state[f"{key}_net.{name}"].float().numpy()
                model[key + suffix] = x.T if suffix == "W" else x.reshape(-1)
    for key, ref in SHAPES.items():
        if model[key].shape != ref or not np.isfinite(model[key]).all():
            raise ValueError(f"Invalid PA-Tree parameter {key}")
    # InvariantOther: per-step coefficients, entropy, top-two gap, bias.
    if other_mass is None:
        other = np.load(root / "other.npy", allow_pickle=False)
    elif 0 < other_mass < 1:
        other = np.r_[np.zeros(steps + 2), np.log(other_mass / (1 - other_mass))]
    else:
        raise ValueError("--other-mass must be strictly between zero and one")
    if truncate and other.ndim == 1 and len(other) > steps + 3:
        other = np.r_[other[:steps], other[-3:]]
    if other.shape != (steps + 3,) or not np.isfinite(other).all():
        raise ValueError(
            f"Expected {steps + 3} finite InvariantOther coefficients for {steps} draft steps. Check --draft-steps or refit."
        )
    if (root / "tables.npz").exists():
        with np.load(root / "tables.npz", allow_pickle=False) as f:
            grid, parent = f["grid"], f["parent"]
    else:
        grid = np.load(root / "lookup192.npy", mmap_mode="r", allow_pickle=False)
        parent = np.load(root / "coef.npy", allow_pickle=False)[0]
    if (
        grid.ndim != 3
        or grid.shape != (len(grid),) * 3
        or not 2 <= len(grid) <= 192
        or parent.ndim != 1
        or not parent.size
        or parent.size % 24
        or not np.isfinite(grid).all()
        or not np.isfinite(parent).all()
        or (parent < 0).any()
    ):
        raise ValueError("Invalid teacher or parent calibration table")
    return model, other, grid, parent


def candidates(drafter, kind, output, n):
    """Bypass each native correction head. Keep global token IDs in draft rank order."""
    steps, k = drafter.pa.draft_steps, drafter.pa.draft_top_k
    hidden = output[0] if kind == "dspine" else output
    rows = hidden[drafter.sample_indices[: n * steps]]
    model = drafter.model
    if kind == "dspark":
        values, ids = model.compute_draft_logits(rows).topk(k, dim=-1)
        ids = model.map_draft_to_target(ids)
    elif kind == "dspine":
        ids, values = model.logits_processor.get_top_k_tokens(
            model.lm_head, drafter.to_head_dtype(rows), k
        )
    else:
        ids, values = model.compute_candidates(drafter.to_head_dtype(rows), top_k=k)
    return ids.reshape(n, steps, k), values.float().reshape(n, steps, k)


def pack(paths, budget=7):
    """Index the root at zero. Each prefix gets one slot, always after its parent."""
    index = {(): 0}
    tokens, parents = [], [-1]
    for path in paths:
        for i, tok in enumerate(path, 1):
            prefix = path[:i]
            if prefix not in index:
                index[prefix] = len(index)
                tokens.append(tok)
                parents.append(index[prefix[:-1]])
    if len(tokens) != budget:
        raise ValueError(
            f"Expected {budget} distinct nodes, got {len(tokens)}. Increase Top-K or max leaves, or lower the budget."
        )
    return tokens, parents
