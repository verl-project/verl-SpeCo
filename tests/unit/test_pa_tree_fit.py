"""Exercise the collection hook and export without a vLLM installation."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from verl_speco.pa_tree.collect import Collector, teacher_bins
from verl_speco.pa_tree.fit import main
from verl_speco.pa_tree.head import load_weights, pack
from verl_speco.pa_tree.inference import solve
from verl_speco.pa_tree.scoring import EdgeScorer
from verl_speco.pa_tree.serve import command


def test_sparse_labels():
    ids = torch.arange(1, 32, 2).flip(0)[None]
    bins = teacher_bins(torch.zeros(1, 33), ids)
    torch.testing.assert_close(bins, torch.full((1, 33), 1 / 33))
    with pytest.raises(ValueError):
        teacher_bins(torch.zeros(1, 33), ids * 0)


@pytest.mark.parametrize("d,k,h", [(7, 16, 96), (5, 8, 2)])
def test_pipeline(tmp_path, monkeypatch, d, k, h):
    import sys

    from verl_speco.pa_tree.config import TreeOptions

    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 0)
    )
    rng = torch.Generator().manual_seed(42)
    ids = torch.stack(
        [torch.randperm(64, generator=rng)[:k] for _ in range(2 * d)]
    ).view(2, d, k)
    values = torch.randn((2, d, k), generator=rng).sort(-1, descending=True).values
    past = torch.randint(64, (2, h), generator=rng)
    u = torch.rand(2, d, generator=rng)
    args = ["--model", "target", "--draft-model", "draft", "--backbone", "dflash2"]
    fit = []
    for name in ("train", "grid", "parent"):
        root = tmp_path / name
        cli, cfg = command(
            args
            + [
                "--collect-dir",
                str(root),
                "--draft-steps",
                str(d),
                "--draft-top-k",
                str(k),
                "--history-tokens",
                str(h),
            ]
        )
        assert "--enforce-eager" in cli
        collector = Collector(cfg, 64, [])
        batch = NS(req_ids=["a", "b"], idx_mapping_np=np.array([4, 1]))
        positions = torch.arange(d)[None] + torch.tensor([[96], [117]])
        tokens = collector.stage(batch, ids, values, past, u, positions)
        # The next scheduler step permutes the two requests.
        batch.req_ids.reverse()
        batch.idx_mapping_np = np.array([1, 4])
        batch.positions = (positions[:, 0:1] + torch.arange(-1, d)).flip(0).flatten()
        batch.logits_indices = torch.arange(2 * (d + 1))
        batch.input_ids = torch.cat((past[:, -1:], tokens), 1).flip(0).flatten()
        batch.cu_num_logits = torch.tensor([0, d + 1, 2 * (d + 1)])

        def verify(*a, tokens=tokens):
            return NS(
                num_sampled=torch.tensor([4, 2]), sampled_token_ids=tokens.flip(0)
            )

        verify.sampler = NS(sampling_states=NS(temperature=NS(np=np.ones(5))))
        runner = NS(load_model=lambda: None, rejection_sampler=verify)
        collector.attach(runner)
        runner.load_model()
        assert runner.rejection_sampler is collector
        collector(torch.randn((2 * (d + 1), 64), generator=rng), batch)
        # A reused slot must never match the previous request.
        collector.stage(batch, ids, values, past, u, positions)
        batch.req_ids = ["new", "other"]
        collector(torch.zeros((2 * (d + 1), 64)), batch)
        records = [json.loads(s) for s in collector.path.read_text().splitlines()]
        assert len(records) == 2 and records[0]["ids"] == ids[1].tolist()
        assert records[1]["ranks"][0] == 1
        fit += ["--" + name, str(root)]
    out = tmp_path / "bundle"
    if d != 7:
        fit += ["--grid-size", "32", "--parent-bins", "8", "--parent-prior", "10"]
    main(fit + ["--output", str(out), "--epochs", "2", "--batch", "2"])
    _, cfg = command(args + ["--pa-tree-model", str(out)])
    opts = TreeOptions(**cfg["options"])
    assert (
        opts.draft_steps,
        opts.tree_budget,
        opts.draft_top_k,
        opts.history_tokens,
    ) == (d, d, k, h)
    weights = load_weights(out, steps=d)
    model, other, grid, parent = weights
    assert np.any(model["tokenV"]) and np.any(model["gapV"]) and np.any(other)
    assert (grid.shape, parent.size) == (
        ((64,) * 3, 288) if d == 7 else ((32,) * 3, 192)
    )
    assert (grid > 0).any() and (parent != 1).any()
    scorer = EdgeScorer(weights, 64, [], cfg["tau"], "cpu", opts)
    top, edges = scorer(ids, values, past, u, torch.zeros(2, dtype=torch.bool))
    assert (
        len(
            pack(
                solve(ids[0].numpy(), top[0].numpy(), edges[0].numpy(), budget=d),
                budget=d,
            )[0]
        )
        == d
    )
