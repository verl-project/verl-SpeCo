"""CPU contracts for the PA-Tree server, without installing a fake vLLM package."""

import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from verl_speco.pa_tree.head import SHAPES, load_weights, pack
from verl_speco.pa_tree.serve import KINDS, command, register, validate


@pytest.fixture
def bundle(tmp_path):
    np.savez(
        tmp_path / "model.npz",
        **{key: np.zeros(shape) for key, shape in SHAPES.items()},
    )
    np.save(tmp_path / "other.npy", np.zeros(10))
    np.savez(tmp_path / "tables.npz", grid=np.full((64,) * 3, 0.1), parent=np.ones(288))
    return tmp_path


def test_pack_shared_prefix():
    assert pack([(1, 2, 3), (1, 4, 3), (5, 6)]) == (
        [1, 2, 3, 4, 3, 5, 6],
        [-1, 0, 1, 2, 1, 4, 0, 6],
    )
    with pytest.raises(ValueError):
        pack([(1, 2)])


def test_opt_in(monkeypatch, bundle):
    monkeypatch.delenv("SPECO_PA_TREE", raising=False)
    register()
    np.save(bundle / "other.npy", np.ones(9))
    with pytest.raises(ValueError):
        load_weights(bundle)
    assert np.isclose(load_weights(bundle, 0.2)[1][-1], np.log(0.25))


@pytest.mark.parametrize("kind", KINDS)
def test_launch(bundle, kind):
    torch = pytest.importorskip("torch")
    args = [
        "--backbone",
        kind,
        "--draft-model",
        "draft",
        "--model",
        "target",
        "--pa-tree-model",
        str(bundle),
        "--port",
        "8111",
    ]
    if kind == "dspark":
        with pytest.raises(SystemExit):
            command(args)
        args += ["--draft-temperature", "1.2"]
    with pytest.raises(SystemExit):
        command(args + ["--enforce-eager", "--check-graphs"])
    cmd, cfg = command(args + ["--check-graphs"])
    assert cfg["check_graphs"] and "--check-graphs" not in cmd
    assert cmd[-2:] == ["--port", "8111"] and cfg["kind"] == kind
    assert (
        json.loads(cmd[cmd.index("--compilation-config") + 1])["cudagraph_mode"]
        == "FULL_DECODE_ONLY"
    )
    eager, _ = command(args + ["--enforce-eager"])
    assert (
        "--compilation-config" not in eager
        and json.loads(eager[eager.index("--speculative-config") + 1])["enforce_eager"]
    )
    spec = NS(**json.loads(cmd[cmd.index("--speculative-config") + 1]))
    assert spec.method == ("dspark" if kind == "dspark" else "dflash")
    width = 7 if kind == "dspark" else 8
    spec.speculator_config = NS(speculator_class=KINDS[kind], num_query_tokens=width)
    spec.draft_model_config = NS(hf_config=NS(block_size=width))
    spec.enable_adaptive_verification = spec.prefill_context_kv_only = False
    spec.uses_dynamic_speculative_decoding = lambda: False
    spec.draft_decode_context_parallel_size = 1
    config = NS(
        speculative_config=spec,
        model_config=NS(
            architectures=["Qwen3_5ForConditionalGeneration"],
            dtype=torch.bfloat16,
            enforce_eager=False,
        ),
        parallel_config=NS(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=NS(async_scheduling=False),
        cache_config=NS(enable_prefix_caching=False),
    )
    validate(NS(budget=7), config, kind)
    validate(NS(budget=15), config, kind)
    with pytest.raises(ValueError):
        validate(NS(budget=6), config, kind)
    for override in (
        "--speculative-config.method=ngram",
        "--enforce_eager",
        "-cc.mode=NONE",
    ):
        with pytest.raises(SystemExit):
            command(args + [override])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("budget,k,history", [(7, 16, 96), (15, 8, 0)])
def test_batch(monkeypatch, bundle, kind, budget, k, history):
    torch = pytest.importorskip("torch")
    from verl_speco.pa_tree.worker import TreeDraft

    monkeypatch.setitem(
        sys.modules,
        "verl_speco.pa_tree.rng",
        NS(uniform=lambda seeds, m, p: torch.full_like(p, 0.5, dtype=torch.float32)),
    )
    from verl_speco.pa_tree.config import TreeOptions

    draft = TreeDraft()
    draft.pa = TreeOptions(tree_budget=budget, draft_top_k=k, history_tokens=history)
    draft.pa_kind = kind
    draft.pa_stops = []
    draft._pa_dummy = False
    draft.pa_greedy = torch.tensor([True, False])
    draft.pa_states = NS(all_token_ids=NS(gpu=torch.zeros((3, 128), dtype=torch.long)))
    draft.sample_indices = torch.arange(14)
    draft.sample_idx_mapping = torch.tensor([2] * 7 + [0] * 7)
    draft.sample_pos = torch.arange(1, 15)
    draft.seeds = torch.arange(3)
    draft.draft_tokens = torch.zeros(2, budget, dtype=torch.long)
    draft.spec_tree_parents = torch.full((3, budget + 1), -9, dtype=torch.int32)
    logits = torch.arange(32, dtype=torch.float32).repeat(14, 1)
    logits[7:] = logits[7:].flip(1)
    draft._run_model = lambda: (logits, None) if kind == "dspine" else logits
    draft.to_head_dtype = lambda x: x
    draft.model = NS(
        compute_draft_logits=lambda x: x,
        map_draft_to_target=lambda ids: ids + 32,
        compute_candidates=lambda x, top_k: x.topk(top_k)[::-1],
        logits_processor=NS(get_top_k_tokens=lambda head, x, k: x.topk(k)[::-1]),
        lm_head=None,
    )
    draft.pa_window = torch.arange(history, 0, -1)
    from verl_speco.pa_tree.scoring import EdgeScorer

    draft.pa_scorer = EdgeScorer(load_weights(bundle), 256, [], 1.0, "cpu", draft.pa)
    draft.pa_output = torch.empty(2, 7 * (4 * k + 1))
    draft.pa_cpu = True
    draft._generate_draft(2)
    draft._finish(2, torch.tensor([2, 0]))
    expected = draft.draft_tokens.clone(), draft.spec_tree_parents.clone()
    draft.pa_cpu = False
    draft.draft_tokens.zero_()
    draft.spec_tree_parents.fill_(-9)
    draft._generate_draft(2)
    assert not draft.draft_tokens.any()
    draft._finish(1, torch.tensor([2]))
    assert not draft.draft_tokens[1].any()
    draft._finish(2, torch.tensor([2, 0]))
    assert torch.equal(expected[0], draft.draft_tokens)
    assert torch.equal(expected[1], draft.spec_tree_parents)
    assert (draft.spec_tree_parents[1] == -9).all()
    offset = 32 if kind == "dspark" else 0
    for i, req in enumerate((2, 0)):
        parents = draft.spec_tree_parents[req].tolist()
        assert parents[0] == -1 and all(
            0 <= parents[j] < j for j in range(1, budget + 1)
        )
        assert len(set(range(1, budget + 1)) - set(parents)) <= 3
        x = draft.draft_tokens[i] - offset
        assert (
            ((x >= 32 - k) & (x < 32)).all() if i == 0 else ((x >= 0) & (x < k)).all()
        )

    # A later replay has different data and a padded row. Never commit padding.
    address = draft.pa_output.data_ptr()
    logits[:7] = logits[:7].flip(1)
    draft.sample_idx_mapping[7:] = -1
    draft._generate_draft(2)
    draft._finish(1, torch.tensor([2]))
    assert draft.pa_output.data_ptr() == address
    assert (draft.draft_tokens[0] - offset < 16).all()
    assert torch.equal(draft.spec_tree_parents[0], expected[1][0])


def test_worker_hook(monkeypatch, bundle):
    pytest.importorskip("torch")
    from verl_speco.pa_tree import serve, worker

    class Native:
        def __init__(self, config, device):
            self.max_num_reqs = 3

    def original(*args):
        return "stock"

    runner = NS(init_speculator=original)
    common = NS(get_tree_spec_config=lambda config: NS(budget=7))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.attention.tree_attention.common_tree", common
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2", NS(model_runner=runner))
    monkeypatch.setattr(worker, "validate", lambda *args: None)
    monkeypatch.setattr(
        worker, "import_module", lambda name: NS(AscendDSparkSpeculator=Native)
    )
    monkeypatch.setenv(
        serve.ENV,
        json.dumps(
            {
                "kind": "dspark",
                "options": {},
                "tau": 1.2,
                "checkpoint": str(bundle),
                "stops": None,
                "other_mass": None,
            }
        ),
    )
    cfg = NS(
        parallel_config=NS(worker_extension_cls=""),
        speculative_config=NS(num_speculative_tokens=7),
        model_config=NS(
            enforce_eager=True,
            get_vocab_size=lambda: 256,
            hf_text_config=NS(eos_token_id=10),
        ),
    )
    worker.install()
    worker.install()
    assert runner.init_speculator(cfg, "cpu") == "stock"
    cfg.parallel_config.worker_extension_cls = serve.EXTENSION
    draft = runner.init_speculator(cfg, "cpu", NS())
    assert isinstance(draft, worker.TreeDraft) and isinstance(draft, Native)
    assert draft.spec_tree_parents.shape == (3, 8)
    assert draft.pa_stops == [10]
    cfg.speculative_config.num_speculative_tokens = 6
    with pytest.raises(ValueError, match="draft depth"):
        runner.init_speculator(cfg, "cpu", NS())


@pytest.mark.parametrize("size", [64, 192])
def test_scores(size):
    torch = pytest.importorskip("torch")
    from verl_speco.pa_tree.inference import solve
    from verl_speco.pa_tree.scoring import EdgeScorer

    rng = np.random.default_rng(73)
    model = {k: rng.normal(0, 0.12, shape) for k, shape in SHAPES.items()}
    weights = (
        model,
        rng.normal(size=10),
        rng.uniform(-0.2, 1, (size,) * 3).astype("f"),
        rng.uniform(0.6, 1.3, 288),
    )
    scorer = EdgeScorer(weights, 128, [3, 11], 1.3, "cpu")
    ids = np.stack([rng.choice(128, 16, replace=False) for _ in range(21)]).reshape(
        3, 7, 16
    )
    logits = np.sort(rng.normal(0, 2, ids.shape), axis=-1)[..., ::-1].copy().astype("f")
    past = rng.integers(0, 32, (3, 96))
    past[0, :95] = -1
    past[1, :60] = -1
    draws = rng.random((3, 7)).astype("f")
    greedy = np.array([False, True, False])
    top, edges = scorer(*map(torch.tensor, (ids, logits, past, draws, greedy)))
    # Frozen outputs from the independent NumPy reference at 4c47ea2.
    totals, tokens = {
        64: (
            [72.6716411, 6.0917794, 72.590041],
            [
                [125, 68, 92, 105, 92, 106, 92],
                [12, 79, 38, 21, 79, 50, 79],
                [17, 124, 103, 36, 92, 2, 13],
            ],
        ),
        192: (
            [54.7103252, 6.5557875, 53.3303836],
            [
                [87, 105, 34, 84, 84, 117, 30],
                [24, 92, 16, 1, 15, 92, 43],
                [67, 44, 82, 3, 35, 34, 118],
            ],
        ),
    }[size]
    np.testing.assert_allclose(edges.double().sum((1, 2, 3)), totals, atol=2e-5)
    for i in range(3):
        paths = solve(ids[i], top[i].numpy(), edges[i].numpy(), stops=[3, 11])
        assert pack(paths)[0] == tokens[i]


def test_graph_checks(caplog):
    pytest.importorskip("torch")
    from verl_speco.pa_tree.worker import _check_graphs

    target = NS(graphs={1: object()}, run_fullgraph=lambda desc: desc)
    draft = NS(graphs={}, run_fullgraph=lambda desc: desc)
    runner = NS(
        spec_tree=None,
        capture_model=lambda **kw: 17,
        cudagraph_manager=target,
        speculator=NS(query_cudagraph_manager=draft),
    )
    _check_graphs(runner)
    assert runner.capture_model(profile_only=True) == 17
    with pytest.raises(RuntimeError, match="verifier"):
        runner.capture_model()
    runner.spec_tree = object()
    with pytest.raises(RuntimeError, match="draft"):
        runner.capture_model()
    draft.graphs[1] = object()
    with caplog.at_level("INFO", logger="vllm.pa_tree"):
        assert runner.capture_model() == 17
        for manager in (target, draft):
            assert manager.run_fullgraph(3) == 3
            assert manager.run_fullgraph(5) == 5
    assert caplog.text.count("first replay returned") == 2


def test_budget_and_overrides(bundle):
    args = [
        "--backbone",
        "dspine",
        "--model",
        "target",
        "--draft-model",
        "draft",
        "--pa-tree-model",
        str(bundle),
    ]
    cmd, cfg = command(
        args
        + [
            "--tree-budget",
            "15",
            "--draft-top-k",
            "32",
            "--history-tokens",
            "128",
            "--max-leaves",
            "4",
            "--table-blend",
            "0",
            "--parent-strength",
            "0",
        ]
    )
    assert (
        json.loads(cmd[cmd.index("--speculative-config") + 1])["num_speculative_tokens"]
        == 7
    )
    assert (
        json.loads(cmd[cmd.index("--additional-config") + 1])["tree_spec_config"][
            "budget"
        ]
        == 15
    )
    assert (
        cfg["options"]["draft_top_k"] == 32 and cfg["options"]["history_tokens"] == 128
    )
    assert command(args + ["--tree-budget", "4"])[1]["options"]["draft_steps"] == 4
    for invalid in (
        ["--tree-budget", "22"],
        ["--draft-top-k", "2"],
        ["--table-blend", "1.1"],
        ["--tree-budget", "5", "--draft-steps", "7"],
    ):
        with pytest.raises(SystemExit):
            command(args + invalid)


def test_propose_compaction(monkeypatch):
    pytest.importorskip("torch")
    from verl_speco.pa_tree.worker import TreeDraft

    calls = []
    name = "vllm_ascend.worker.v2.spec_decode.tree_utils.commit"
    monkeypatch.setitem(
        sys.modules, name, NS(compact_draft_inputs=lambda *a: calls.append(a))
    )

    class Native:
        def propose(self, batch, *args, **kwargs):
            calls.append("forward")
            return batch

    class Draft(TreeDraft, Native):
        def _finish(self, n, requests):
            calls.append((n, requests))

    draft = Draft()
    draft.model_state = NS(tree=NS(path="path"))
    b = NS(num_reqs=2, idx_mapping="mapping")
    kw = {
        "attn_metadata": None,
        "slot_mappings": None,
        "last_hidden_states": "h",
        "aux_hidden_states": "aux",
    }
    assert draft.propose(b, None, None, "h", "aux") is b
    draft.propose(b, **kw)
    assert calls == [(b, "path", "h", "aux"), "forward", (2, "mapping")] * 2
    calls.clear()
    draft.propose(b, dummy_run=True, **kw)
    draft.model_state.tree.path = None
    draft.propose(b, num_speculative_tokens=0, **kw)
    assert calls == ["forward", "forward"]
