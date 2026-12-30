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


def test_pipeline(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tensor_model_parallel_rank=lambda: 0)
    )
    rng = torch.Generator().manual_seed(42)
    ids = torch.stack([torch.randperm(64, generator=rng)[:16] for _ in range(14)]).view(
        2, 7, 16
    )
    values = torch.randn((2, 7, 16), generator=rng).sort(-1, descending=True).values
    past = torch.randint(64, (2, 96), generator=rng)
    u = torch.rand(2, 7, generator=rng)
    args = ["--model", "target", "--draft-model", "draft", "--backbone", "dflash2"]
    fit = []
    for name in ("train", "grid", "parent"):
        root = tmp_path / name
        cli, cfg = command(args + ["--collect-dir", str(root)])
        assert "--enforce-eager" in cli
        collector = Collector(cfg, 64, [])
        batch = NS(req_ids=["a", "b"], idx_mapping_np=np.array([4, 1]))
        positions = torch.arange(7)[None] + torch.tensor([[96], [117]])
        tokens = collector.stage(batch, ids, values, past, u, positions)
        # The next scheduler step permutes the two requests.
        batch.req_ids.reverse()
        batch.idx_mapping_np = np.array([1, 4])
        batch.positions = (positions[:, 0:1] + torch.arange(-1, 7)).flip(0).flatten()
        batch.logits_indices = torch.arange(16)
        batch.input_ids = torch.cat((past[:, -1:], tokens), 1).flip(0).flatten()
        batch.cu_num_logits = torch.tensor([0, 8, 16])

        def verify(*a, tokens=tokens):
            return NS(
                num_sampled=torch.tensor([4, 2]), sampled_token_ids=tokens.flip(0)
            )

        verify.sampler = NS(sampling_states=NS(temperature=NS(np=np.ones(5))))
        runner = NS(load_model=lambda: None, rejection_sampler=verify)
        collector.attach(runner)
        runner.load_model()
        assert runner.rejection_sampler is collector
        collector(torch.randn((16, 64), generator=rng), batch)
        # A reused slot must never match the previous request.
        collector.stage(batch, ids, values, past, u, positions)
        batch.req_ids = ["new", "other"]
        collector(torch.zeros((16, 64)), batch)
        records = [json.loads(s) for s in collector.path.read_text().splitlines()]
        assert len(records) == 2 and records[0]["ids"] == ids[1].tolist()
        assert records[1]["ranks"][0] == 1
        fit += ["--" + name, str(root)]
    out = tmp_path / "bundle"
    main(fit + ["--output", str(out), "--epochs", "2", "--batch", "2"])
    command(args + ["--pa-tree-model", str(out)])
    weights = load_weights(out)
    model, other, grid, parent = weights
    assert np.any(model["tokenV"]) and np.any(model["gapV"]) and np.any(other)
    assert (grid > 0).any() and (parent != 1).any()
    scorer = EdgeScorer(weights, 64, [], cfg["tau"], "cpu")
    top, edges = scorer(ids, values, past, u, torch.zeros(2, dtype=torch.bool))
    assert len(pack(solve(ids[0].numpy(), top[0].numpy(), edges[0].numpy()))[0]) == 7
