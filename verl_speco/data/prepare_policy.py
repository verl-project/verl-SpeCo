# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Canonical preparation options shared by CLI, online and saved features."""


def resolve_dflash2_block_size(training, checkpoint_block_size=8):
    """Match DFlash2's training wrapper and backbone block size."""
    value = training.get("dflash2_block_size")
    return int(checkpoint_block_size if value is None else value)


def resolve_prepare_block_size(algorithm, block_size=None):
    defaults = {"DSPARK": 7, "DSV4_DSPARK": 6, "DFLASH2": 8}
    return int(
        defaults.get(algorithm.upper(), 16) if block_size is None else block_size
    )


def normalize_prepare_options(options=None, *, algorithm="DSPARK", block_size=None):
    algorithm = algorithm.upper()
    block = resolve_prepare_block_size(algorithm, block_size)
    response_rows = (
        2
        if algorithm in {"DSPARK", "DSV4_DSPARK"}
        else block
        if algorithm in {"DFLASH", "DFLASH2"}
        else 1
    )
    defaults = {
        "max_sequence_length": 0,
        "max_feature_length": 0,
        "min_supervised_tokens": 1,
        "min_feature_rows": 3 if algorithm == "EAGLE3" else 1,
        "min_response_feature_rows": response_rows,
        "response_block_size": block if algorithm in {"DFLASH", "DFLASH2"} else 0,
        "preserve_prompt_context": algorithm != "EAGLE3",
        "response_feature_budget": algorithm != "EAGLE3",
        "on_truncated_supervision": "keep",
        "prepare_right_truncate": True,
    }
    defaults.update(dict(options or {}))
    defaults["min_feature_rows"] = max(
        defaults["min_feature_rows"], 3 if algorithm == "EAGLE3" else 1
    )
    defaults["min_response_feature_rows"] = max(
        int(defaults["min_response_feature_rows"]), response_rows
    )
    if algorithm in {"DFLASH", "DFLASH2"} and block < 2:
        raise ValueError("block_size must be at least 2")
    # Explicit algorithm-independent filters may be stricter than model minima.
    defaults["min_supervised_tokens"] = max(1, int(defaults["min_supervised_tokens"]))
    return defaults
