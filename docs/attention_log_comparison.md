# Compare standalone training logs

Run from the repository root in a Python environment with matplotlib. No torch,
GPU, running teacher, or training dependencies are needed. On an offline server,
install matplotlib and its dependencies from available wheels, or copy the logs
to a plotting machine.

```bash
python3 tools/plot_attention_training_logs.py \
  --log-dir /model/ljh/speco_experiments/qwen3_32b_TIMESTAMP/logs \
  --output-dir /model/ljh/speco_experiments/qwen3_32b_TIMESTAMP/comparison
```

The directory must contain `train_baseline.log`, `train_mla.log`, and
`train_mamba.log`. To select logs from different runs:

```bash
python3 tools/plot_attention_training_logs.py \
  --logs /path/train_baseline.log /path/train_mla.log /path/train_mamba.log \
  --labels baseline MLA Mamba \
  --output-dir /path/comparison \
  --min-step 101 --max-step 50000 --smooth-window 20
```

All outputs go into the specified directory:

- `overview.png`: acceptance length, average accuracy, step time, loss, top1/top5,
  when available. Every panel overlays the selected logs.
- `train__*.png`, `perf__*.png`: one overlay plot per logged metric.
- `accs.png`: per-position accuracy panels, if `train/acc_0`, etc. are logged.
- `summary.txt`: each metric's arithmetic mean of finite logged step values,
  count, nonfinite count, source paths, and observed step ranges.
- `metrics.csv`: merged raw values for auditing or further plotting.
- `memory_teacher.png`, `memory_training.png`: board VRAM per GPU and simultaneous
  group total. Each panel overlays baseline, MLA, Mamba by elapsed seconds.
- `memory_summary.txt`, `gpu_memory_summary.csv`: mean and sampled peak (GiB),
  number of observations, invalid rows and incomplete queries. Also in `summary.txt`.
- `kv_cache_notes.txt`: measurement scope and distinction from KV/state estimates.
- `kv_state_estimates.png`: three theoretical persistent KV/state curves at the
  same context lengths, linear and logarithmic views, separate from measured VRAM.
- `kv_state_estimates.csv`, `.txt`: numeric estimates in bytes/MiB per context,
  also included in `summary.txt`. CSV explicitly marks `measured=False`.
- `kv_state_estimates.json`: numeric results and original config provenance.

The updated **8B launcher** queries nvidia-smi once per second while each training
process is alive, with one query for both GPU groups. It creates six files next to
the training logs: `memory_{baseline,mla,mamba}_{teacher,training}.csv`. Raw rows
contain sample ID, monotonic elapsed seconds, UTC time, physical GPU index/UUID,
memory.used/total in MiB, and expected GPU count. Set `MEMORY_SAMPLE_INTERVAL=2`
at launch to change the period. All raw CSVs are flushed each query. Sampler
errors go to `memory_<group>.sampler.log`; the main launcher stops its owned
sampler on normal group completion, training failure, or termination.

No extra sampler file or framework changes are required: the collector is embedded
in the 8B shell script. The environment needs nvidia-smi and permission to query
GPUs. Existing runs without CSVs are reported as unmeasured, not zero.

The default window includes training-process initialization, training, and final
checkpoint saving. The common teacher has already started when sampling begins.
`--min-step`/`--max-step` only filter training metrics. To exclude initialization
from memory statistics use, for example, `--memory-min-seconds 120`; to stop at a
specific elapsed time use `--memory-max-seconds`. For CSVs stored elsewhere,
provide `--memory-dir /path/to/memory_csvs`. Custom `--labels` do not change CSV
discovery, which uses the input log's stem: `train_mla.log` -> `memory_mla_*.csv`.

Mean memory is the arithmetic mean of observed samples, not time-weighted.
Peaks are the maximum raw samples, unaffected by plot smoothing; short peaks can
be missed. Group totals are calculated at the same query tick, not by adding
each GPU's independent peak. Incomplete ticks are excluded from group totals;
valid per-GPU observations remain. Board-wide readings include unrelated GPU
processes and are not equivalent to PyTorch allocated/reserved counters.

**KV/state scope:** the GPU memory plots are actual sampled board VRAM, not
KV-only measurements. Standalone training does not measure deployed draft
inference KV/state bytes. The separate offline tool's `logical_cache_bytes` is a
theoretical per-sequence payload estimate excluding page/allocator overhead.
The report uses matching dependency-free formulas and actual saved draft config
dimensions; it does not infer KV bytes from total VRAM. In `teacher.log`,
KV usage percent is runtime block occupancy of the common teacher; startup
capacity is profiling/layout-derived and may include memory estimates. Neither
is a measurement of baseline/MLA/Mamba draft inference cache.

## Logical KV/state comparison

```bash
python3 tools/plot_attention_training_logs.py \
  --log-dir "$RUN_DIR/logs" --output-dir "$RUN_DIR/comparison" \
  --cache-context-lengths 2048 8192 32768 \
  --cache-dtype bf16 --cache-tp-size 1
```

These are also the defaults. Cache TP refers to the hypothetical **draft cache**,
not the common teacher TP=4 or four DDP training ranks. Every number is for one
sequence, all draft layers, one draft TP rank. The script discovers each group's
newest completed `draft_step_N` under `gqa`, `mla`, and `mamba2_block` beside `logs`.
It prefers `speco_training_config.json`, then `config.json`. Checkpoints explicitly
marked incomplete are skipped. When plotting copied logs or comparing custom
paths, pass saved configs in the same order as the input logs:

```bash
python3 tools/plot_attention_training_logs.py \
  --logs /logs/train_baseline.log /logs/train_mla.log /logs/train_mamba.log \
  --draft-configs /ckpts/gqa/config.json /ckpts/mla/config.json /ckpts/mamba/config.json \
  --output-dir /results/comparison
```

Use **draft** configs, not the Qwen teacher config. Missing configs/dimensions are
reported as N/A with reasons; the script does not invent ranks or hidden widths.
GQA estimates both K and V with per-layer window handling. MLA estimates the
compressed latent plus rotary-key layout, not the expanded K/V tensors used in
training. Mamba estimates FP32 SSM state plus convolution history at the requested
cache dtype, so its curve is constant with context length. Mamba remains a
training-only implementation: this is a logical-state estimate, not evidence of
a supported vLLM serving backend. All curves exclude temporary block-local KV,
activations, weights, optimizer state, speculative rollback copies, page padding,
allocator fragmentation and serving overhead. Analytical results have no temporal
mean/peak; those statistics belong to the independent nvidia-smi sample report.

Step filters apply to both statistics and plots; by default all logged positive
steps are included. Smoothing only affects plots. Means are not token-weighted;
logs can have different step coverage, so select a shared range for comparisons.
Compact rank-zero logs and console logs are merged by step; console metrics take
precedence because compact logs round values. Within the same format, the last
value for a repeated step/metric wins. Do not concatenate separate experiments
with resetting step numbers. Missing metrics are not invented or filled with zero.

Compact logs alone do not contain per-position accuracies. In that case the
script plots available average/top1/top5 accuracy and reports the missing accs
in `summary.txt`. Logged training acceptance length is not an actual vLLM
speculative-inference measurement. Plotting can also be run on an active log;
the report covers only the complete metric records read so far.
