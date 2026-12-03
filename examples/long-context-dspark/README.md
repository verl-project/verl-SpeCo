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

## Experiment and memory use

The reported experiment used prompts of 32k–64k in length selected from [LongBench v2](https://huggingface.co/datasets/zai-org/LongBench-v2). With Qwen3.6-35B-A3B and FSDP2 across four training devices:

| Batch size per device | Observed result |
| --- | --- |
| 2 | Ran successfully |
| 3 | Out of memory |

The training script uses a batch size of 2 based on this result. Memory requirements depend on the hardware and input lengths.

## Validation status

The original saved-hidden training and vLLM service commands were run successfully. This combined online workflow has not yet been verified end to end.
