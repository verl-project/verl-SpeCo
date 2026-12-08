# Qwen3.6 Long-Context DSpark Training

Train a Qwen3.6-35B-A3B DSpark drafter on long-context examples using a separate vLLM hidden-state service. The service extracts features online, and the standalone trainer consumes them.

## Requirements

- Eight Ascend devices: four for vLLM and four for training.
- The project training environment and a compatible vLLM/Ascend environment with `ExampleHiddenStatesConnector`.
- A JSONL or Parquet training file prepared in a format accepted by the producer.
- A hidden-state directory accessible to both the service and the trainer.

## 1. Start the vLLM service

In the first terminal, set the model and shared hidden-state paths:

```bash
export MODEL_PATH=/path/to/Qwen3.6-35B-A3B
export HIDDEN_TMP_DIR=/path/to/shared/hidden-states
bash examples/long-context-dspark/run_qwen3.6-35b_drafter_dspark_vllm.sh
```

The service defaults to Ascend devices `4,5,6,7` and listens on port `8000`. Set `ASCEND_RT_VISIBLE_DEVICES` before running the script to use different devices.

## 2. Start training

Once the service is ready, run the following in a second terminal:

```bash
export MODEL_PATH=/path/to/Qwen3.6-35B-A3B
export TRAIN_FILE=/path/to/train.jsonl
export DRAFT_CKPTS_DIR=/path/to/checkpoints
export SPECO_VLLM_ENDPOINTS='[http://127.0.0.1:8000/v1]'
bash examples/long-context-dspark/run_qwen3.6-35b_drafter_dspark_separate_training.sh
```

Training defaults to devices `0,1,2,3`; set `TRAIN_DEVICES` to change them. The script uses FSDP2 with four training devices, keeps the full feature sequence, and sets the producer sequence limit to 81,920 tokens. It runs 100 smoke-test steps and does not save a final checkpoint.

## Training configuration

The example uses 512 anchors by default. Set `DSPARK_NUM_ANCHORS` to adjust the maximum number of sampled anchors per packed row:

```bash
export DSPARK_NUM_ANCHORS=256
bash examples/long-context-dspark/run_qwen3.6-35b_drafter_dspark_separate_training.sh
```

To limit each anchor's attention to a 2,048-token sliding window, append the following override to the training command:

```bash
actor_rollout_ref.rollout.drafter.training.dspark_sliding_window=2048
```

The normal NPU training path still loads and projects the full context; this setting changes the attention mask and does not by itself shorten context hidden states or K/V. `DSPARK_MAX_WINDOW=0` keeps the trainer-side input sequence intact.

### Owned windows with saved hidden states

For offline `DATA_SOURCE=saved_hidden` training, `reference_owned_windows` samples anchors using the packed batch layout, then loads and trains on one anchor window at a time, accumulating gradients before one optimizer update. With sliding-window attention on every draft layer, this can reduce the context loaded for each part. It may be slower due to repeated reads and forward/backward passes.

Add these overrides to the standalone training command:

```bash
actor_rollout_ref.rollout.drafter.training.reference_owned_windows=true \
actor_rollout_ref.rollout.drafter.training.dspark_sliding_window=2048 \
actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_batch_workers=0 \
actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_prefetch_batches=4 \
actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_prefetch_host_bytes=0 \
actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_device_prefetch_bytes=0
```

Use a saved-hidden dataset directory as `TRAIN_FILE`, keep `DSPARK_MAX_WINDOW=0`, and keep `gradient_accumulation_steps=1`. Owned windows require scheduled file-backed references and a supported DSpark loss configuration. The online wrapper above fixes `DATA_SOURCE=online`; use the standalone training script directly for saved-hidden data. The owned-windows configuration has not been tested in the reported experiment.

## Experiment and memory use

The reported saved-hidden experiment used prompts of 32k–64k in length selected from [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2), with Qwen3.6-35B-A3B and FSDP2 across four training devices:

| Anchors | Batch size per device | Observed result |
| --- | --- | --- |
| 512 | 2 | Ran successfully |
| 512 | 3 | Out of memory |
| 256 | 3 | Ran successfully |

The example wrapper uses batch size 2. Memory requirements depend on the hardware, data and configuration.

## Validation status

The original saved-hidden training and vLLM service commands were run successfully. This combined online workflow has not yet been verified end to end.
