# PA-Tree on Ascend

SpeCo starts an OpenAI-compatible vLLM service. Choose one draft checkpoint
per server. This experimental adapter targets a BF16 Qwen3.5 hybrid target
(`Qwen3_5ForConditionalGeneration`) with a compatible draft and an
unquantized LM head. Install SpeCo **in the Ascend serving environment**.

```bash
uv pip install -e '.[pa-tree]'
verl-speco-serve-pa-tree \
  --model /models/target --draft-model /models/dflash2 \
  --backbone dflash2 --pa-tree-model /models/calibration/dflash2 \
  --tensor-parallel-size 2 --served-model-name pa-tree --port 8000
```

Pass normal server options such as `--max-model-len` through the launcher.
For another backbone change both checkpoint paths and the following flags.

| Backbone | Flags | Candidate source before native correction |
|---|---|---|
| DFlash2 | `--backbone dflash2` | Global LM head Top-K before the selector |
| DSpine | `--backbone dspine` | Global LM head Top-K before transition scoring |
| DSpark | `--backbone dspark --draft-temperature "$TAU"` | Draft logits before Markov bias, mapped to target IDs |

Use the temperature fitted with that calibration bundle. The DFlash2 and
DSpine reference defaults are 1.353506 and 1.490752. DSpark requires an
explicit value. This scale is separate from request sampling temperature.
Use `--stop-ids` to override the target EOS IDs for pruning.

## Configure the tree

Set these flags at launch. For example, append `--tree-budget 15` to the
server command to verify 15 distinct draft nodes with paths up to seven
tokens long. Shared prefixes count once. The verified root is separate.

| Server flag | Default | Effect |
|---|---:|---|
| `--draft-steps` | 7 | Number of parallel draft positions and maximum path depth |
| `--tree-budget` | Same as depth | Total verification nodes per tree, up to 128 |
| `--max-leaves` | 3 | Maximum number of terminal paths. Use 1 for a single chain |
| `--draft-top-k` | 16 | Candidates per position, at least 3 for the representative parent states |
| `--history-tokens` | 96 | Committed tokens for history features. Use 0 to disable history matching |
| `--depth-bonus` | 1.30 | Multiplier per edge after the first |
| `--main-protection` | 0.5 | Fraction of the main-chain score deficit restored |
| `--cdf-width` | 0.08 | Positive smoothing width for the sampling interval |
| `--table-blend` | 0.5 | Teacher hit probability weight on supported non-root edges |
| `--parent-strength` | 1 | Interpolation from no parent correction (0) to full correction (1) |

Use `--table-blend 0 --parent-strength 0` for the no-table ablation with
the same bundle. Greedy requests already bypass both corrections.
Protection, blend and strength range from 0 to 1.

Depth must fit the draft checkpoint and be at least 2. A smaller budget
automatically shortens an implicit depth. An explicit depth cannot exceed
the budget. Allow enough leaves to fill the budget, including when EOS
ends a branch. Changing only the budget or leaf limit requires no refit.

For custom traces, pass e.g. `--draft-steps 5 --draft-top-k 8 --history-tokens 128`
to all three collectors. Collection always uses a chain. Fitting infers
these dimensions and saves them in the bundle. Serving reads them unless
overridden. Refit after changing the candidate count or history for reliable
calibration. A shorter depth can reuse the first position coefficients.
A longer depth needs a bundle with enough coefficients.

## Collect, train and calibrate

Start a **dedicated** collector without a PA-Tree checkpoint. Use three
disjoint prompt sets and keep evaluation prompts out of all three. For
each set, choose a fresh directory and send requests to that server.

```bash
# Run once per split, changing train to grid and then parent.
verl-speco-serve-pa-tree --model /models/target --draft-model /models/dflash2 \
  --backbone dflash2 --collect-dir traces/train --tensor-parallel-size 2 \
  --served-model-name pa-tree --port 8000
```

Send plain temperature-1 requests as in the curl example below. Stop the
collector before fitting. Collection forces eager mode. By default it uses a seven-token
Top-1 chain, occasionally probing rank 2 or 3 at one depth. Only complete
verification blocks matching the same request, position and draft tokens
are recorded. Each worker group writes JSONL with recent token IDs,
candidates, scores, draws, sampled tokens and 2K+1 teacher masses per step.
These traces can contain sensitive text. Keep them private.

```bash
verl-speco-fit-pa-tree --train traces/train --grid traces/grid \
  --parent traces/parent --output /models/calibration/dflash2
```

CPU fitting learns both MLPs and the outside-mass projection together.
It uses soft cross-entropy plus three times mean squared CDF error,
weighted by square-root prefix probability within each block. Rows beyond
the representative parent history or an EOS receive zero weight.
Defaults are 10 epochs, 64 blocks per update and AdamW at 0.0015.
By default the second split fits the 64³ hit-rate grid. The third estimates 288
smoothed parent factors from reached non-root positions.
Set `--grid-size 64 --parent-bins 12 --parent-prior 30` on the fit command
to control grid side length (2 to 192), probability bins per parent group
and shrinkage toward 1. The server reads both table shapes from the files.

The output contains the three portable files below and `metadata.json`.
Serve it with `--pa-tree-model` as above. Keep the same target, tokenizer,
draft checkpoint and temperature. This is a compact online collection
recipe, distinct from the original cluster-specific data pipeline.

## Calibration directory

Supply these files locally on every worker. The repository contains source only.

| Components | Portable files | Original export |
|---|---|---|
| Token and gap MLPs | `model.npz` with `tokenW,b,V,c` and `gapW,b,V,c` (prefix each key) | `calibrators.pt`, key `M0O1` |
| Teacher lookup and parent correction | `tables.npz` with `grid` (G³) and `parent` (24 × parent bins,) | `lookup192.npy` and `coef.npy` (row 0) |
| Outside mass | `other.npy` (depth + 3,) | Export the history-independent InvariantOther projection below |

```python
import numpy as np

# other is the trained InvariantOther layer with history disabled.
linear = other.project
np.save("other.npy", np.r_[linear.weight.detach().float().cpu().numpy().ravel(),
                          linear.bias.detach().float().cpu().numpy()])
```

The coefficients correspond to the draft positions, entropy, top-two logit gap
and bias. For a smoke test without this layer, explicitly pass e.g.
`--other-mass 0.1`. This substitutes a constant and changes the experiment.

## Check the service

```bash
curl http://localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"pa-tree","prompt":"Explain a binary tree.","temperature":1,"top_p":1,"seed":42,"max_tokens":64}'
```

Use plain sampling without penalties, logprobs or logits processors.
Leave top-k disabled, top-p at 1 and min-p at 0. For greedy requests the
planner uses estimated token masses and skips draw-conditioned calibration.

By default the draft emits 7 × 16 candidates. SpeCo estimates 33 CDF bins using the
last 96 committed tokens and representative parent histories. It matches
the target RNG by request seed and logical position, applies the lookup
tables and solves for seven nodes with at most three leaves. Shared prefixes
occupy one slot. The root occupies a separate slot. Ascend verifies the
tree, commits the accepted path and compacts the next draft context.

## Compatibility

The default requests `FULL_DECODE_ONLY` for the target and enables draft
graphs. Actual replay depends on the Ascend attention backend and batch
shape. Add `--check-graphs` to fail on an empty target or draft graph cache
after capture. Check the INFO logs for both `target first replay returned`
and `draft first replay returned`. A warmup can trigger these events.
They confirm a returned graph call, not which requests used it or when
asynchronous device work finished. Use the NPU profiler for that. Prefill and unsupported shapes can still run eagerly.

| Phase | Execution |
|---|---|
| Draft forward, LM head, Top-K and RNG | Draft graph when eligible |
| Batched history features, token/gap MLPs, CDF and both lookups | Same draft graph, FP32 scores |
| Three-leaf DP | CPU, once per active request after replay |
| Tree attention and target forward | Target decode graph when eligible |

The worker reads one packed buffer per batch and returns token IDs and parents
together. DP still synchronizes the device. Graph capture does not freeze the tree.
Pass `--enforce-eager` for the same FP32 scorer on CPU and eager model
execution. Compare both modes with the same model, bundle, prompts and seed.
Floating-point differences near table boundaries or ties can change a tree.

Use synchronous scheduling, fixed depth and no prefix cache. Do not use PP,
CP, ReplaySSM or adaptive verification. Start with text-only requests.

The general plugin scopes runtime validation to the PA-Tree worker.
The worker wraps the MRV2 speculator factory in its own process. The installed
vLLM and vllm-ascend files stay unchanged. These are private interfaces.
Source references are [Ascend 33c7fdb](https://github.com/vllm-project/vllm-ascend/tree/33c7fdbd70ed4114b0c95dd49009bc2eca83f656/vllm_ascend/worker/v2/spec_decode)
and [vLLM 2db85e2](https://github.com/vllm-project/vllm/tree/2db85e2172048a5dcba05531a445a87329cad59a/vllm/v1/worker/gpu/spec_decode).
They have not been qualified together on hardware. Before benchmarking,
check greedy output against target-only decoding and test mixed-length
batches, EOS and streaming on each backbone.

Last updated 12/30/2026
