# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Standalone epoch scheduling. Executors perform effects; only this owns progress."""


def epoch_checkpoint_due(interval, progress):
    """Checkpoint on the completed last global batch of every N-th epoch."""
    return bool(
        interval > 0
        and progress
        and progress["epoch"] % interval == 0
        and progress["epoch_batch"] == progress["epoch_batches"]
    )
