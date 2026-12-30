"""Match Ascend categorical_sample's target stream, never the salted draft stream."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _uniform(seeds, mapping, positions, result):
    i = tl.program_id(0)
    req = tl.load(mapping + i)
    seed = tl.load(seeds + req, mask=req >= 0, other=0)
    # A draft at absolute position P is verified by the logits at P-1.
    pos = tl.load(positions + i).to(tl.int32) - 1
    u = tl.rand(tl.randint(seed, pos), tl.arange(0, 1)).to(tl.float32)
    tl.store(result + i, tl.minimum(tl.max(u, axis=0), 0.99999994))


def uniform(seeds, mapping, positions):
    result = torch.empty_like(positions, dtype=torch.float32)
    _uniform[(positions.numel(),)](seeds, mapping, positions, result)
    return result
