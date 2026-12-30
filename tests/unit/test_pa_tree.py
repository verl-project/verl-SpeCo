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
    cmd, cfg = command(args)
    assert cmd[-2:] == ["--port", "8111"] and cfg["kind"] == kind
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
            enforce_eager=True,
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
    with pytest.raises(ValueError):
        validate(NS(budget=15), config, kind)
    with pytest.raises(SystemExit):
        command(args + ["--speculative-config.method", "ngram"])


@pytest.mark.parametrize("kind", KINDS)
def test_batch(monkeypatch, bundle, kind):
    torch = pytest.importorskip("torch")
    from verl_speco.pa_tree.worker import TreeDraft

    monkeypatch.setitem(
        sys.modules,
        "verl_speco.pa_tree.rng",
        NS(uniform=lambda seeds, m, p: torch.full_like(p, 0.5, dtype=torch.float32)),
    )
    draft = TreeDraft()
    draft.pa = {"kind": kind, "tau": 1.0}
    draft.pa_weights = load_weights(bundle)
    draft.pa_vocab = 256
    draft.pa_stops = []
    draft._pa_dummy = False
    draft._pa_greedy = [True, False]
    draft.pa_states = NS(all_token_ids=NS(gpu=torch.zeros((3, 128), dtype=torch.long)))
    draft.sample_indices = torch.arange(14)
    draft.sample_idx_mapping = torch.tensor([2] * 7 + [0] * 7)
    draft.sample_pos = torch.arange(1, 15)
    draft.seeds = torch.arange(3)
    draft.draft_tokens = torch.zeros(2, 7, dtype=torch.long)
    draft.spec_tree_parents = torch.full((3, 8), -9, dtype=torch.int32)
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
    draft._generate_draft(2)
    assert (draft.spec_tree_parents[1] == -9).all()
    offset = 32 if kind == "dspark" else 0
    for i, req in enumerate((2, 0)):
        parents = draft.spec_tree_parents[req].tolist()
        assert parents[0] == -1 and all(0 <= parents[j] < j for j in range(1, 8))
        assert len(set(range(1, 8)) - set(parents)) <= 3
        x = draft.draft_tokens[i] - offset
        assert ((x >= 16) & (x < 32)).all() if i == 0 else ((x >= 0) & (x < 16)).all()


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
                "checkpoint": str(bundle),
                "stops": None,
                "other_mass": None,
            }
        ),
    )
    cfg = NS(
        parallel_config=NS(worker_extension_cls=""),
        model_config=NS(get_vocab_size=lambda: 256, hf_text_config=NS(eos_token_id=10)),
    )
    worker.install()
    worker.install()
    assert runner.init_speculator(cfg, "cpu") == "stock"
    cfg.parallel_config.worker_extension_cls = serve.EXTENSION
    draft = runner.init_speculator(cfg, "cpu", NS())
    assert isinstance(draft, worker.TreeDraft) and isinstance(draft, Native)
    assert draft.spec_tree_parents.shape == (3, 8)
    assert draft.pa_stops == [10]
