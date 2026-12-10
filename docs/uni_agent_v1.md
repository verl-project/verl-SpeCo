# Uni-Agent V1 co-training on Ascend

Last updated: 12/09/2026

The two-node DSpark runs use the Uni-Agent task runner and the SpeCo V1
synchronous trainer. Use two nodes with 16 Ascend dies per node, Actor TP4,
PP1 and CP2, and vLLM-Ascend TP4. Supply the Uni-Agent runtime, datasets,
target model, and vLLM-compatible draft checkpoint through your launcher.

## Actor hidden collection

CP2 capture is experimental and requires static THD inputs with
`use_remove_padding=true`, PP1, and TP greater than 1 with sequence
parallelism. The V1 trainer sends the sparse hidden rows using Ray ObjectRefs.

Set these keys under `actor_rollout_ref.rollout.drafter.training` in the
composed config.

```yaml
collect_hidden_states_from_old_logprob: true
use_data_buffer: true
sample_last_n_steps: 2
hidden_state_window_tokens_per_sample: 2144
dspark_response_window_sampling: true
oldlogprob_prefix_context_rows: 2048
dspark_block_size: 16
max_collect_samples_per_step_per_replica: 20
max_collect_tokens_per_step_per_replica: 51220
batch_size_per_gpu: 8
publish_interval_steps: 0
npu_publish_numpy_transport: true
draft_update_shm_ack_timeout_s: 180
draft_update_weights_bucket_megabytes: 256
```

Choose one collection and training cadence.

| Run | `collect_interval_steps` | `training_interval_steps` |
| --- | ---: | ---: |
| Collect every step and train every two steps | 1 | 2 |
| Collect every two steps and train every four steps | 2 | 4 |

The 2,144-token budget reserves up to 2,048 context rows and 96 response
rows. Capture can use 2,145 rows including the shifted-label row. Non-padding
tool and user tokens retain their positions in the input. The loss uses only
the assistant supervision mask. Set `packing.enable=false` for DSpark
response-window sampling. Use `dspark_block_size: 16` only with a draft
checkpoint that uses that block size.

`npu_publish_numpy_transport` controls the Ascend transport independently of
the CUDA `gpu_transfer_optimizations` switch. `draft_update_shm_ack_timeout_s`
sets the timeout for each shared-memory acknowledgement wait.

The reference runs also used capture-version teacher heads, the Ascend Actor
cache trim option, and runtime-specific verl, TransferQueue, and vLLM-Ascend
patches. Those dependencies must be available in the deployment. Validate
that the first scheduled update consumes Actor hidden samples, that all
rollout workers acknowledge the draft publication, and that the next rollout
reports the new draft revision.

The Uni-Agent V1 integration builds on Chen Runping's work in
[#115](https://github.com/verl-project/verl-SpeCo/pull/115).
