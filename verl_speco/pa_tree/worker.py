"""SpeCo worker extension for Ascend MRV2 tree verification."""

import json
import os
from importlib import import_module

import torch

from .head import candidates, load_weights, pack
from .inference import solve
from .scoring import EdgeScorer
from .serve import ENV, EXTENSION, KINDS, validate


class TreeDraft:
    collector = None

    def _num_graph_context_tokens(self, num_reqs):
        # Stage the compacted context once, like AscendDFlash2TreeSpeculator.
        return 0

    def _prepare_graph_forward(self, num_reqs, attn_metadata):
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler):
        temps = sampler.sampling_states.temperature
        batch = (
            temps.np[input_batch.idx_mapping_np]
            if self.pa_cpu
            else temps.gpu[input_batch.idx_mapping]
        )
        self.pa_greedy[: input_batch.num_reqs].copy_(torch.as_tensor(batch == 0))
        return super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)

    def commit_spec_tree(self, input_batch, num_sampled):
        self.model_state.commit_tree_step(input_batch, num_sampled)

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        *args,
        **kwargs,
    ):
        from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import (
            compact_draft_inputs,
        )

        self._pa_dummy = kwargs.get("dummy_run", False)
        if not self._pa_dummy and (path := self.model_state.tree.path) is not None:
            compact_draft_inputs(
                input_batch, path, last_hidden_states, aux_hidden_states
            )
        result = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            *args,
            **kwargs,
        )

        if (
            not self._pa_dummy
            and input_batch.num_reqs
            and kwargs.get("num_speculative_tokens") != 0
        ):
            if self.collector:
                tokens = self.collector.stage(input_batch, *self._collect_rows)
                self.draft_tokens[: input_batch.num_reqs].copy_(tokens)
            else:
                self._finish(input_batch.num_reqs, input_batch.idx_mapping)
        return result

    def _generate_draft(self, num_reqs, *args, **kwargs):
        from .rng import uniform

        output = self._run_model(*args, **kwargs)
        n = num_reqs
        ids, values = candidates(self, self.pa_kind, output, n)
        if not n or (self.pa_cpu and self._pa_dummy):
            return
        mapping = self.sample_idx_mapping[: n * 7]
        positions = self.sample_pos[: n * 7]
        draws = uniform(self.seeds, mapping, positions).view(n, 7)
        requests = mapping.view(n, 7)[:, 0].long().clamp_min(0)
        # postprocess_sampled has already appended the newly verified anchor.
        history = self.pa_states.all_token_ids.gpu
        offsets = positions.view(n, 7)[:, :1] - self.pa_window
        past = history[
            requests[:, None], offsets.clamp(0, history.shape[1] - 1)
        ].masked_fill(offsets < 0, -1)
        if self.pa_cpu:
            ids, values, past, draws = (t.cpu() for t in (ids, values, past, draws))
        if self.collector:
            self._collect_rows = (ids, values, past, draws, positions.view(n, 7).cpu())
            return
        top, edges = self.pa_scorer(ids, values, past, draws, self.pa_greedy[:n])
        # Replays write to the same storage. Only active requests are read back.
        out = self.pa_output[:n]
        out[:, :112].copy_(ids.reshape(n, 112))
        out[:, 112:119].copy_(top)
        out[:, 119:].copy_(edges.reshape(n, 336))

    def _finish(self, n, requests):
        trees = []
        for row in self.pa_output[:n].cpu().numpy():
            ids = row[:112].astype(int).reshape(7, 16)
            edges = row[119:].reshape(3, 7, 16)
            paths = solve(ids, row[112:119], edges, stops=self.pa_stops)
            tokens, parents = pack(paths)
            trees.append(tokens + parents)
        packed = torch.tensor(trees, device=self.draft_tokens.device, dtype=torch.int32)
        self.draft_tokens[:n].copy_(packed[:, :7])
        self.spec_tree_parents[requests] = packed[:, 7:]


def install():
    from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
    from vllm_ascend.worker.v2 import model_runner

    original = model_runner.init_speculator
    if getattr(original, "_pa_tree", False):
        return

    def create(vllm_config, device, req_states=None):
        if vllm_config.parallel_config.worker_extension_cls != EXTENSION:
            return original(vllm_config, device, req_states)
        cfg = json.loads(os.environ[ENV])
        kind = cfg["kind"]
        validate(get_tree_spec_config(vllm_config), vllm_config, kind)
        module = import_module(f"vllm_ascend.worker.v2.spec_decode.{kind}.speculator")
        base = getattr(module, "Ascend" + KINDS[kind])
        draft = type("PATree" + KINDS[kind], (TreeDraft, base), {})(vllm_config, device)
        draft.pa_kind = kind
        draft.pa_states = req_states
        draft.pa_cpu = vllm_config.model_config.enforce_eager
        scoring_device = "cpu" if draft.pa_cpu else device
        target = vllm_config.model_config
        vocab = target.get_vocab_size()
        if cfg.get("vocab") and cfg["vocab"] != vocab:
            raise ValueError("Calibration and target vocabulary sizes differ")
        if vocab > 2**24:
            raise ValueError("Packed float32 candidate IDs require vocab size <= 2**24")
        eos = cfg["stops"] or getattr(target.hf_text_config, "eos_token_id", None)
        draft.pa_stops = [eos] if isinstance(eos, int) else eos or []
        if cfg.get("collect"):
            from .collect import Collector

            draft.collector = Collector(cfg, vocab, draft.pa_stops)
        else:
            weights = load_weights(cfg["checkpoint"], cfg["other_mass"])
            draft.pa_scorer = EdgeScorer(
                weights, vocab, draft.pa_stops, cfg["tau"], scoring_device
            )
        draft.pa_window = torch.arange(96, 0, -1, device=device)
        n = draft.max_num_reqs
        draft.pa_greedy = torch.zeros(n, device=scoring_device, dtype=torch.bool)
        draft.pa_output = torch.empty(
            (n, 455), device=scoring_device, dtype=torch.float32
        )
        draft.spec_tree_parents = torch.arange(
            -1, 7, dtype=torch.int32, device=device
        ).repeat(draft.max_num_reqs, 1)
        return draft

    create._pa_tree = True
    model_runner.init_speculator = create


def _check_graphs(runner):
    """Observe these two runner instances only, after non-profiling capture."""
    from logging import getLogger

    log = getLogger("vllm.pa_tree")
    capture = runner.capture_model

    def watch(manager, name):
        log.info("PA-Tree %s captured %d graphs", name, len(manager.graphs))
        replay = manager.run_fullgraph

        def first(desc):
            result = replay(desc)
            log.info("PA-Tree %s first replay returned: %s", name, desc)
            manager.run_fullgraph = replay
            return result

        manager.run_fullgraph = first

    def checked(*args, **kwargs):
        result = capture(*args, **kwargs)
        if not kwargs.get("profile_only"):
            if getattr(runner, "spec_tree", None) is None:
                raise RuntimeError("PA-Tree verifier was not installed")
            managers = {
                "target": runner.cudagraph_manager,
                "draft": runner.speculator.query_cudagraph_manager,
            }
            for name, manager in managers.items():
                if not getattr(manager, "graphs", None):
                    raise RuntimeError(f"PA-Tree: no {name} FULL graphs captured")
            for name, manager in managers.items():
                watch(manager, name)
            runner.capture_model = capture
        return result

    runner.capture_model = checked


class PATreeWorker:
    def __new__(cls, *args, **kwargs):
        install()
        return object.__new__(cls)

    def init_worker_extension(self):
        runner = self.model_runner
        if not isinstance(getattr(runner, "speculator", None), TreeDraft):
            raise TypeError(
                "PA-Tree requires the Ascend MRV2 tree runner and worker extension"
            )
        if runner.speculator.collector:
            runner.speculator.collector.attach(runner)
        if json.loads(os.environ[ENV]).get("check_graphs"):
            _check_graphs(runner)
