#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""CLI for verl_speco.data.prepare; see docs/standalone-epoch-training.md."""

import argparse
import json
import os
from pathlib import Path

from verl_speco.data.prepare import prepare_data
from verl_speco.data.prepare_policy import normalize_prepare_options


def run_preparation(*args, algorithm="DSPARK", block_size=None, **kwargs):
    """Shared callable entry for CLI and automatic training preparation."""
    kwargs["token_config"] = normalize_prepare_options(
        kwargs.get("token_config"), algorithm=algorithm, block_size=block_size
    )
    return prepare_data(*args, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare standalone text or saved hidden data"
    )
    parser.add_argument(
        "dataset", nargs="?", type=Path, default=os.getenv("TRAIN_FILE")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=os.getenv("PREPARED_OUTPUT") or os.getenv("PREPARED_CACHE_DIR"),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate an existing prepared directory without replacing it",
    )
    parser.add_argument(
        "--mode",
        choices=("saved_hidden", "online"),
        default=os.getenv("DATA_SOURCE", "saved_hidden"),
    )
    parser.add_argument(
        "--tokenizer",
        default=os.getenv("MODEL_PATH"),
        help="Local tokenizer directory or Hugging Face model ID (online)",
    )
    parser.add_argument(
        "--token-config",
        type=Path,
        help="JSON file of Producer token/window settings (online)",
    )
    parser.add_argument("--parser-strict-roles", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Online tokenizer processes (default: up to 8 CPUs); 1 runs serially",
    )
    for flag, env, key, value_type in (
        (
            "max-sequence-length",
            "PRODUCER_MAX_SEQUENCE_LENGTH",
            "max_sequence_length",
            int,
        ),
        (
            "max-feature-length",
            "PRODUCER_MAX_FEATURE_LENGTH",
            "max_feature_length",
            int,
        ),
        (
            "min-supervised-tokens",
            "PRODUCER_MIN_SUPERVISED_TOKENS",
            "min_supervised_tokens",
            int,
        ),
    ):
        default_value = os.getenv(env)
        parser.add_argument(
            "--" + flag, dest=key, type=value_type, default=default_value
        )
    parser.add_argument(
        "--preserve-prompt-context", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--algorithm",
        default=os.getenv("SPECULATIVE_ALGORITHM", "DSPARK"),
        choices=("DSPARK", "DSV4_DSPARK", "DFLASH", "DFLASH2", "EAGLE3"),
    )
    parser.add_argument("--block-size", type=int, default=None)
    args = parser.parse_args(argv)
    if args.block_size is None:
        value = os.getenv(args.algorithm + "_BLOCK_SIZE")
        if value:
            args.block_size = int(value)
    if args.dataset is None:
        parser.error("Specify dataset or export TRAIN_FILE")
    if args.output is None:
        args.output = args.dataset.resolve().parent / f"{args.dataset.stem}_prepared"
    if (
        args.mode == "online"
        and args.num_workers is None
        and os.getenv("PREPARE_NUM_WORKERS")
    ):
        args.num_workers = int(os.environ["PREPARE_NUM_WORKERS"])
    try:
        tokenizer, config = None, None
        if args.mode == "online":
            if not args.tokenizer:
                raise ValueError("--tokenizer is required for --mode online")
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer, trust_remote_code=args.trust_remote_code
            )
        elif args.parser_strict_roles or args.trust_remote_code:
            raise ValueError("Tokenizer and parser options require --mode online")
        if args.token_config:
            config = json.loads(args.token_config.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("--token-config must contain a JSON object")
        config = dict(config or {})
        for key in (
            "max_sequence_length",
            "max_feature_length",
            "min_supervised_tokens",
            "preserve_prompt_context",
        ):
            value = getattr(args, key)
            if value is not None:
                config[key] = value
        config.setdefault("max_sequence_length", 8192)
        # Match standalone epoch training's full-context feature window.
        if config:
            config.setdefault("preserve_prompt_context", True)
        index = run_preparation(
            args.dataset,
            args.output,
            check=args.check,
            mode=args.mode,
            algorithm=args.algorithm,
            block_size=args.block_size,
            tokenizer=tokenizer,
            token_config=config or None,
            parser_strict_roles=args.parser_strict_roles,
            num_workers=(
                args.num_workers
                if args.num_workers is not None
                else min(8, os.cpu_count() or 1)
                if args.mode == "online"
                else 1
            ),
            tokenizer_path=args.tokenizer,
            trust_remote_code=args.trust_remote_code,
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"prepare_data: {exc}\n")
    print(
        f"{'Validated' if args.check else 'Prepared'} {index['num_samples']} samples, "
        f"{index['context_tokens']} context tokens: {args.output}"
    )


if __name__ == "__main__":
    main()
