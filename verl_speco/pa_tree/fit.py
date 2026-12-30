"""Fit sparse CDFs, then calibrate the teacher grid and parent multipliers on separate prompts."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .head import SHAPES, load_weights
from .scoring import EdgeScorer


def rows(root):
    for path in sorted(root.glob("*.jsonl")):
        with path.open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)


def batches(root, meta, size):
    it = rows(root)
    while block := list(islice(it, size)):
        if any(any(row[k] != v for k, v in meta.items()) for row in block):
            raise ValueError("Mixed backbone, vocabulary, temperature or stop IDs")
        ids, x, h, u, y, r = [
            torch.tensor([row[k] for row in block])
            for k in ("ids", "values", "past", "draws", "labels", "ranks")
        ]
        n = len(block)
        step = torch.arange(7)
        prev = torch.nn.functional.pad(r[:, :-1], (1, 0))
        index = (torch.arange(n)[:, None], prev, step)
        # Only supervise the actual representative history, never a fictitious continuation.
        chosen = ids.gather(2, r[..., None])
        order = ids.argsort(-1).argsort(-1).gather(2, r[..., None])
        prob = y[..., 1::2].gather(2, order).squeeze(-1)
        prob.masked_fill_(
            torch.isin(
                chosen.squeeze(-1), torch.tensor(meta["stops"], dtype=torch.long)
            ),
            0,
        )
        reach = torch.nn.functional.pad(
            (prob * (prev == 0))[:, :-1].cumprod(1), (1, 0), value=1
        )
        sampled = torch.tensor(
            [row["sampled"] + [-1] * (7 - len(row["sampled"])) for row in block]
        )
        yield (ids, x.float(), h), u.float(), y.float(), index, reach, sampled


def add_grid(events, pred, target, weight):
    # Integrate each teacher interval over uniform draw bins using fractional endpoints.
    k = events.shape[-1] - 1

    def bounds(bins):
        c = bins.cumsum(-1)
        return c[..., :-1:2], c[..., 1::2]

    lo, hi = bounds(pred)
    cells = ((hi - lo).clamp_min(0).sqrt() * k).long().clamp_max(k - 1) * k
    cells += ((hi + lo) * k / 2).long().clamp_max(k - 1)
    for edge, sign in zip(bounds(target), (1, -1)):
        pos = (edge * k).clamp(0, k)
        i = pos.long()
        frac = pos - i
        for j, f in ((i, 1 - frac), ((i + 1).clamp_max(k), frac)):
            np.add.at(
                events,
                (cells.numpy(), j.numpy()),
                (sign * f * weight[..., None]).numpy(),
            )
    return np.bincount(
        cells.flatten().numpy(),
        weights=weight.repeat_interleave(16).numpy(),
        minlength=k * k,
    )


@torch.no_grad()
def calibrate(net, grid_batches, parent_batches):
    k = 64
    events = np.zeros((k * k, k + 1))
    counts = np.zeros(k * k)
    for inputs, _, y, index, reach, _ in grid_batches:
        pred = net.distribution(*inputs)[0][index].softmax(-1)
        counts += add_grid(events, pred, y, reach)
    table = events[:, :k].cumsum(1) / counts[:, None].clip(1e-12)
    if not counts.any():
        raise ValueError("Empty teacher calibration set")
    table = table.clip(0, 1)
    table[counts == 0] = -1
    net.grid.copy_(torch.tensor(table.reshape(k, k, k)))
    hits = torch.zeros(288)
    expected = torch.zeros(288)
    for inputs, u, _, index, reach, sampled in parent_batches:
        ids = inputs[0]
        _, edges = net(*inputs, u, torch.zeros(len(ids), dtype=torch.bool))
        valid = (sampled >= 0) & (reach > 0) & (index[2] > 0)
        key = net.parent_index(edges)[index][valid].long().flatten()
        hits.scatter_add_(0, key, (ids == sampled[..., None])[valid].float().flatten())
        expected.scatter_add_(0, key, edges[index][valid].flatten())
    if expected.sum() == 0:
        raise ValueError("No reachable non-root samples for parent calibration")
    net.parent.copy_(((hits + 30) / (expected + 30)).clamp(0.55, 1.65))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "grid", "parent", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=64, help="blocks per update")
    p.add_argument("--lr", type=float, default=0.0015)
    a = p.parse_args(argv)
    if (
        len({d.resolve() for d in (a.train, a.grid, a.parent)}) != 3
        or min(a.epochs, a.batch, a.lr) <= 0
    ):
        p.error("Use three separate trace directories and positive hyperparameters")
    if a.output.exists() and any(a.output.iterdir()):
        p.error("Output directory must be empty")
    first = next(rows(a.train), None)
    if not first:
        p.error("No training traces")
    meta = {k: first[k] for k in ("kind", "tau", "stops", "vocab")}
    rng = np.random.default_rng(791932)
    model = {
        k: rng.uniform(-(s[0] ** -0.5), s[0] ** -0.5, s)
        if k.endswith("W")
        else np.zeros(s)
        for k, s in SHAPES.items()
    }
    weights = model, np.zeros(10), np.full((64,) * 3, -1.0), np.ones(288)
    net = EdgeScorer(weights, meta["vocab"], meta["stops"], meta["tau"], "cpu")
    params = [v.requires_grad_() for v in (*net.model.values(), net.other)]
    opt = torch.optim.AdamW(params, lr=a.lr)
    for epoch in range(a.epochs):
        total = count = 0
        for inputs, _, y, index, reach, _ in batches(a.train, meta, a.batch):
            logits = net.distribution(*inputs)[0][index]
            logp = logits.log_softmax(-1)
            ce = -(y * logp.masked_fill(y == 0, 0)).sum(-1)
            cdf = (logp.exp() - y).cumsum(-1).square().mean(-1)
            w = reach.sqrt()
            loss = ((ce + 3 * cdf) * w).sum(-1) / w.sum(-1)
            if not loss.isfinite().all():
                raise ValueError("Invalid label mass or nonfinite loss")
            opt.zero_grad()
            loss.mean().backward()
            opt.step()
            total += loss.detach().sum().item()
            count += len(loss)
        print(f"epoch={epoch + 1} blocks={count} loss={total / count:.6f}")
    calibrate(net, batches(a.grid, meta, a.batch), batches(a.parent, meta, a.batch))
    a.output.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.output / "model.npz", **{k: v.detach().numpy() for k, v in net.model.items()}
    )
    np.save(a.output / "other.npy", net.other.detach().numpy())
    np.savez(a.output / "tables.npz", grid=net.grid.numpy(), parent=net.parent.numpy())
    (a.output / "metadata.json").write_text(json.dumps(meta), encoding="utf8")
    load_weights(a.output)


if __name__ == "__main__":
    main()
