# Vocabulary loss recomputation for DFlash, DFlash2, and DSpark

Last updated: 12/17/2026

The vocabulary projection produces one logit per supervised row and vocabulary entry. When this tensor is large enough to limit training, use loss recomputation to project a few supervised rows at a time and replay each chunk during backward.

## Configuration

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      training:
        loss_recompute: true
        loss_chunk_size: 128
        loss_recompute_min_rows: 1792
        loss_recompute_min_bytes: 0
```

- `loss_recompute` is disabled by default. Enabling it requires a positive `loss_chunk_size`.
- `loss_chunk_size` limits the number of supervised rows in each projection. The final chunk may be smaller. It is ignored, with a startup warning, when `loss_recompute` is false.
- `loss_recompute_min_rows` is the minimum number of supervised rows in the loss call. Tune this for the model's vocabulary size, dtype, and runtime. The threshold is a row count, so the same value means a very different logit footprint on different vocabularies; raise it for smaller vocabularies where the full projection is already cheap.
- `loss_recompute_min_bytes` is an optional floor on the retained `[rows, vocab]` loss footprint. It defaults to `0` (row-count gate only). The gate estimate is `rows * vocab * (logit_dtype_size + 4)`, where `logit_dtype_size` is the linear output dtype (the low-precision autocast dtype under mixed precision, not necessarily the weight's storage dtype) and the extra `4` accounts for the FP32 CE log-softmax kept for backward. This is only a lower bound for deciding whether replay is worthwhile, not a peak-memory budget: top-k diagnostics and backward temporaries add more, and the measured peak is higher still (roughly 12 bytes/element for BF16 in the reference benchmark). Calibrate against `tools/benchmark_loss_recompute` if precision matters.

A chunked loss uses the existing global normalization after concatenating the per-row CE values. Quality metrics and the DFlash2 selector reuse sparse predictions from the same forward projections. The selector receives detached logits and hidden states, as on the full-vocabulary path.

Evaluation, no-grad execution, small batches, and single-chunk calls use the existing path. Restricted and sampled CE, verification-aware training (VAT), and end-to-end TV keep their existing loss execution. When replay is enabled but a training call falls back, the backend logs a one-time warning naming the reason (eval, disabled grad, below threshold, single chunk, restricted loss mode, VAT, or e2e TV), so a silently inactive switch is visible in the logs.

Chunk replay trades latency for memory: backward recomputes only the projection and cross-entropy for each chunk. The sparse top-1/top-K diagnostics and the DFlash2 selector top-K are produced during forward and reused, so they are not repeated during backward. Account for this extra projection and CE pass when comparing step time.

The replay decision is made per rank from that rank's supervised-row count. With data parallelism and variable sequence lengths, ranks can land on different sides of the threshold, in which case some ranks replay (about 2x the loss time) and others do not, creating step-time skew. Set the threshold below the smallest per-rank row count you expect if you want a uniform decision across ranks. Avoid setting a threshold near the typical row count: oscillating across steps changes the autograd graph shape and hurts `torch.compile`/graph capture.

DSpark replays full-vocabulary CE with the Markov bias, using the configured eager or fused loss. For CE-only training set `dspark_l1_loss_alpha: 0`, `dspark_lk_loss_alpha: 0`, and `dspark_confidence_loss_alpha: 0`. The default L1 objective and the optional LK and confidence losses reuse the full draft distribution, so DSpark falls back to the existing path when any of these objectives is active. With target-argmax labels, the verifier projection still uses the full vocabulary.

`loss_chunk_size` only bounds the cross-entropy path. It is not a complete peak-memory budget: a chunk retains projected logits in the compute dtype and an FP32 log-softmax, while top-k diagnostics and backward temporaries coexist during replay. Budget at least `loss_chunk_size * vocab_size * (logit_dtype_size + 4)` bytes, and expect more in practice (about 10-12 bytes/element for BF16 in the reference benchmark).

When the LK objective is active (`lk_loss_alpha > 0`), it keeps its own row chunking through `lk_chunk_size` and materializes several FP32 `[chunk, vocab]` tensors at once: `draft_logits`, `target_logits`, `draft_probs`, and `target_probs`, plus FP32 temporaries in the KL/TV computations and backward recomputation. Budget at least `lk_chunk_size * vocab_size * 16` bytes for those four FP32 tensors and expect additional workspace, so LK usually dominates loss-phase peak memory. The effective loss-phase peak is roughly `max(loss_chunk_size * C_ce, lk_chunk_size * C_lk) * vocab_size` bytes, where `C_ce` and `C_lk` are higher than the single-tensor byte counts; tune both chunk sizes and validate against device memory. The benchmark below covers only the CE path, not LK.

On Ascend, the replay path uses a custom autograd function that explicitly restores the forward autocast dtype before replaying the projection and CE, rather than relying on reentrant checkpoint autocast restoration. The feature was validated with `torch_npu` 2.10.0.post7; check parity on older releases before enabling it.

## Measure on your device

Run the vocabulary projection and loss benchmark on the target device to compare peak allocator memory above the starting allocation and median elapsed time for forward and backward:

```bash
python -m tools.benchmark_loss_recompute --device npu:0 --rows 1792 --chunk-size 128
```

The measured scope includes a frozen target head, CE, and top-1/top-5 diagnostics. The benchmark uses generated inputs and an identical head in both arms. Its output also includes `training_trigger`, which reports the estimated logit bytes and whether the row, byte, and chunk gates would enable replay in training. The benchmark itself always measures the replay path directly via `_replay_ce_chunks`, so check `training_trigger.would_replay_in_training` when comparing against a given training configuration.
