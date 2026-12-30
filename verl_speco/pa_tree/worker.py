"""SpeCo worker extension for Ascend MRV2 tree verification."""

import json
import os
from importlib import import_module

import torch

from .head import candidates, load_weights, plan
from .serve import ENV, EXTENSION, KINDS, validate


class TreeDraft:
    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler):
        self._pa_greedy = (
            sampler.sampling_states.temperature.np[input_batch.idx_mapping_np] == 0
        )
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
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            *args,
            **kwargs,
        )

    def _generate_draft(self, num_reqs, *args, **kwargs):
        from .rng import uniform

        output = self._run_model(*args, **kwargs)
        n = num_reqs
        ids, values = candidates(self, self.pa["kind"], output, n)
        if not n or self._pa_dummy:
            return
        mapping = self.sample_idx_mapping[: n * 7]
        positions = self.sample_pos[: n * 7]
        draws = uniform(self.seeds, mapping, positions).view(n, 7)
        requests = mapping.view(n, 7)[:, 0].long()
        # postprocess_sampled has already appended the newly verified anchor.
        history = self.pa_states.all_token_ids.gpu
        offsets = positions.view(n, 7)[:, :1] - torch.arange(
            96, 0, -1, device=ids.device
        )
        past = history[
            requests[:, None], offsets.clamp(0, history.shape[1] - 1)
        ].masked_fill(offsets < 0, -1)
        rows = zip(*(t.cpu().numpy() for t in (ids, values, past, draws)))
        trees = [
            plan(
                self.pa_weights,
                i,
                v,
                h[h >= 0],
                None if greedy else u,
                self.pa_vocab,
                self.pa["tau"],
                self.pa_stops,
            )
            for (i, v, h, u), greedy in zip(rows, self._pa_greedy, strict=True)
        ]
        tokens, parents = zip(*trees)
        self.draft_tokens[:n].copy_(
            torch.tensor(tokens, device=ids.device, dtype=self.draft_tokens.dtype)
        )
        self.spec_tree_parents[requests] = torch.tensor(
            parents, device=ids.device, dtype=torch.int32
        )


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
        draft.pa = cfg
        draft.pa_states = req_states
        draft.pa_weights = load_weights(cfg["checkpoint"], cfg["other_mass"])
        draft.pa_vocab = vllm_config.model_config.get_vocab_size()
        eos = cfg["stops"] or getattr(
            vllm_config.model_config.hf_text_config, "eos_token_id", None
        )
        draft.pa_stops = [eos] if isinstance(eos, int) else eos or []
        draft.spec_tree_parents = torch.arange(
            -1, 7, dtype=torch.int32, device=device
        ).repeat(draft.max_num_reqs, 1)
        return draft

    create._pa_tree = True
    model_runner.init_speculator = create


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
