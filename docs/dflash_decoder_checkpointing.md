# Activation checkpointing for the shared DFlash decoder

Last updated: 12/17/2026

Long-context drafter training retains decoder activations until backward. Decoder checkpointing retains the inputs to each layer and recomputes its activations during backward. This reduces activation memory and adds compute to the backward pass.

## Configuration

```yaml
actor_rollout_ref:
  rollout:
    drafter:
      training:
        enable_drafter_gradient_checkpointing: true
```

The option defaults to `false`. DFlash, DFlash2, DSpark, and Domino apply it to their shared decoder during model setup. Checkpointing operates during training with gradients enabled. Evaluation and no-grad calls run the decoder normally. DSV4 DSpark uses `DSPARK_RECOMPUTE` for its separate decoder and logs a warning if the shared option is enabled.

The implementation checkpoints every decoder layer on its current device. The Transformers API accepts `every_n_layers=1` and `offload=False` for this decoder. Other values raise `ValueError`.

The config controls decoder activations independently of vocabulary loss execution. The parameter keys in saved checkpoints stay the same, so toggling this setting requires no checkpoint conversion.

## Reproduce the decoder benchmark

Fetch the released DFlash2 config:

```bash
hf download z-lab/Qwen3.8-27B-DFlash2 config.json --local-dir /tmp/dflash2-config
```

Then compare both settings on one device:

```bash
python -m tools.benchmark_dflash_decoder_checkpoint \
  --config-dir /tmp/dflash2-config --device npu:0 --context-length 32768 --anchors 64
```

The script uses generated weights and inputs with the released model's dimensions. Before timing, it verifies that the forward output, context-feature gradient, and every parameter gradient match between the default and checkpointed decoders using the same random upstream gradient. It measures decoder forward and backward with BF16 autocast and reports peak allocated memory relative to the allocation at the start of each step. The target model, vocabulary loss, and optimizer are outside the measured region.
