# FlexMuon for standalone drafter training

Last updated: 12/24/2026

FlexMuon keeps the existing Muon and AdamW update rules. It moves weights in
modules named `mlp` and fusion weights named `fc.weight` to AdamW. The usual
embedding, head and vector exclusions and `muon_adamw_name_hints` still apply.
On DSpark this leaves the Q, K, V and O projections on Muon.

## Run a comparison

Append these Hydra overrides to the standalone training command for static
FlexMuon. Use a PyTorch build with Muon support. The existing FSDP1 restriction
applies. The example uses the DSpark experiment learning rates.

```bash
actor_rollout_ref.rollout.drafter.training.optimizer=flex_muon \
actor_rollout_ref.rollout.drafter.training.lr=6e-4 \
actor_rollout_ref.rollout.drafter.training.muon_lr=3e-3
```

Static mode uses `training.muon_ns_steps` (default 5) without sampling.
For the dynamic run, also pass these overrides and use a separate checkpoint directory.

```bash
actor_rollout_ref.rollout.drafter.training.flex_muon.dynamic_ns=true \
'trainer.logger=["console","tensorboard"]'
```

Existing AdamW and Muon runs keep their original behavior. Resume a FlexMuon run with
the same optimizer and schedule settings. The optimizer state stores the sample
history, step counter and next budgets.

## Dynamic schedule

Dynamic mode expects separate `q_proj`, `k_proj`, `v_proj` and `o_proj` weights
in the Muon group. It groups matrices by shape after transposing tall matrices.
Each sampling step reads the first Gram matrix `G = X @ X.T` from PyTorch's
Muon implementation. For an m-row X it computes the normalized participation
ratio `R = trace(G)^2 / (m * ||G||_F^2)`. This measures spectral energy
concentration. It does not estimate the smallest singular value directly.

| Setting under `training.flex_muon` | Default | Meaning |
|---|---|---|
| `dynamic_ns` | `false` | Enable the relative schedule |
| `check_interval` | `100` | Optimizer updates between samples |
| `warmup_samples` | `5` | Valid group means in the fixed median baseline |
| `ratio_thresholds` | `[1.5, 3.0]` | Increasing positive boundaries on current mean divided by baseline |
| `ns_steps` | `[5, 4, 3]` | Decreasing iteration counts, one more entry than boundaries |

With defaults the first 500 steps use five iterations. On the fifth valid
sample and each later sample, ratios below 1.5 select five iterations, ratios
from 1.5 to below 3 select four, and ratios of at least 3 select three.
Decisions apply from the next update. Missing or invalid observations revert
the affected group to the largest count. Check the logs for warnings after a
PyTorch upgrade because sampling depends on the internal Muon operation sequence.

TensorBoard records `flex_muon/r_mean/<rows>x<cols>` and
`flex_muon/ns_steps/<rows>x<cols>` at sample steps. The count is the one
actually used on that step. Sampling incurs reductions and a host read.
Sharded Gram matrices may also require communication.

The thresholds are experimental. Compare static and dynamic runs on the same
hardware with equal `tokens/run_source`, and report `tokens/run_source_per_second`,
`perf/run_training_time` and acceptance length on the same evaluation prompts.
