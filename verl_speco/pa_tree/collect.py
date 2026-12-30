"""Collect sparse labels from the next verification of each draft block."""

import json
from pathlib import Path
from uuid import uuid4

import torch
import torch.nn.functional as F


def teacher_bins(logits, ids):
    """Interleave the K token masses and K+1 gaps in target vocabulary order."""
    y = ids.long().sort(-1).values
    if (y[:, 1:] == y[:, :-1]).any() or y.min() < 0 or y.max() >= logits.shape[-1]:
        raise ValueError("Expected distinct target IDs per position")
    cdf = F.pad(logits.double().softmax(-1).cumsum(-1), (1, 0))
    bounds = cdf.gather(1, torch.stack((y, y + 1), -1).flatten(1))
    return torch.diff(torch.cat((cdf[:, :1], bounds, cdf[:, -1:]), 1)).float()


class Collector:
    def __init__(self, cfg, vocab, stops):
        self.path = Path(cfg["collect"]) / f"{uuid4().hex}.jsonl"
        self.meta = {
            "kind": cfg["kind"],
            "vocab": vocab,
            "stops": stops,
            "tau": cfg["tau"],
        }
        self.pending = {}

    def stage(self, batch, ids, values, past, draws, positions):
        # Alternate the main chain with one deviation. All TP ranks use the same probe.
        tokens = ids[:, :, 0].clone()
        for i, slot in enumerate(batch.idx_mapping_np):
            pos = int(positions[i, 0])
            steps = ids.shape[1]
            probe = pos % (4 * (steps - 1))
            ranks = [0] * steps
            if probe < 2 * (steps - 1):
                ranks[probe // 2] = 1 + probe % 2
                tokens[i, probe // 2] = ids[i, probe // 2, ranks[probe // 2]]
            self.pending[int(slot)] = (
                batch.req_ids[i],
                pos,
                tokens[i].tolist(),
                {
                    "ids": ids[i].tolist(),
                    "values": values[i].tolist(),
                    "past": past[i].tolist(),
                    "draws": draws[i].tolist(),
                    "ranks": ranks,
                },
            )
        return tokens

    def attach(self, runner):
        from vllm.distributed import get_tensor_model_parallel_rank

        load = runner.load_model

        def setup(*args, **kwargs):
            result = load(*args, **kwargs)
            # With TP batch sharding each rank verifies disjoint requests.
            if (
                getattr(runner, "batch_sharder", None) is None
                and get_tensor_model_parallel_rank() != 0
            ):
                return result
            self.verify = runner.rejection_sampler
            runner.rejection_sampler = self
            return result

        runner.load_model = setup

    def __call__(self, logits, input_batch, *args, **kwargs):
        result = self.verify(logits, input_batch, *args, **kwargs)
        b = input_batch
        cu = b.cu_num_logits.cpu().tolist()
        temps = self.verify.sampler.sampling_states.temperature.np
        for i, slot in enumerate(b.idx_mapping_np):
            pending = self.pending.pop(int(slot), None)
            start, end = cu[i : i + 2]
            if (
                not pending
                or end - start != len(pending[2]) + 1
                or b.req_ids[i].startswith(
                    ("_warmup", "_context_warmup", "_v2_mixed_warmup")
                )
            ):
                continue
            req, pos, tokens, row = pending
            ix = b.logits_indices[start:end]
            if (
                req != b.req_ids[i]
                or int(b.positions[ix[0]]) != pos - 1
                or b.input_ids[ix[1:]].tolist() != tokens
            ):
                continue
            if temps[slot] != 1:
                raise ValueError("Collect PA-Tree labels with temperature=1")
            # Row j predicts draft j. The last row predicts the bonus token.
            row["labels"] = teacher_bins(
                logits[start : end - 1].float().cpu(),
                torch.tensor(row["ids"], device="cpu"),
            ).tolist()
            row["sampled"] = result.sampled_token_ids[
                i, : min(len(tokens), int(result.num_sampled[i]))
            ].tolist()
            with self.path.open("a", encoding="utf8") as f:
                f.write(json.dumps({**self.meta, **row}, allow_nan=False) + "\n")
        return result
