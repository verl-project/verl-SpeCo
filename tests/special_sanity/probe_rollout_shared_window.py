# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Exercise short rollout window visibility across a shared filesystem."""

import argparse
import json
from uuid import uuid4

import torch

from verl_speco.integration import rollout_reference as reference
from verl_speco.integration.vllm_rollout_capture import plan_directory
from verl_speco.producer.rollout_window_store import write_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("write")
    reader = commands.add_parser("read")
    reader.add_argument("sample_id")
    args = parser.parse_args()

    hidden = torch.arange(300, dtype=torch.bfloat16).reshape(100, 3)
    response = list(range(2, 102))
    if args.command == "write":
        sample_id = uuid4().hex
        plan = {
            "sample_id": sample_id,
            "global_step": 2,
            "replica_rank": 0,
            "window_store": True,
            "start": 0,
            "end": 512,
            "min_rows": 64,
            "request_id": sample_id,
            "target_version": 1,
        }
        directory = plan_directory(plan)
        directory.mkdir(parents=True)
        marker = directory / "probe.pending"
        marker.touch()
        write_window(
            directory,
            {
                "hidden_states": hidden,
                "positions": torch.arange(len(response)),
                "token_ids": torch.arange(1, 101),
                "layer_ids": [1],
                "layout": "aux",
                "last_hidden_norm": "post_norm",
            },
            plan,
        )
        handle = reference.submit(plan, [1], response, sample_id, 1)
        if handle is None:
            raise RuntimeError("Probe could not reserve a rollout window")
        marker.unlink()
        print(sample_id)
        return

    directory = plan_directory({"sample_id": args.sample_id})
    handle = json.loads((directory / "reference.json").read_text(encoding="utf-8"))
    sample = reference.resolve(handle, timeout=10)
    if (
        sample is None
        or sample["hidden_position_end"] != len(response)
        or not torch.equal(sample["hidden_states"], hidden.unsqueeze(0))
        or not torch.equal(sample["responses"].reshape(-1), torch.tensor(response))
    ):
        raise RuntimeError("Unexpected short rollout window contents")
    budget = handle["budget"]
    ticket = directory.parent / ".reference-budget" / budget["owner"] / budget["ticket"]
    if not ticket.is_file():
        raise RuntimeError("Probe reservation was missing before ACK")
    reference.begin_collection([handle])
    reference.finish_collection([handle], collected=True)
    reference.acknowledge(handle)
    if directory.exists() or ticket.exists():
        raise RuntimeError("Probe reference or reservation was not reclaimed")
    print("Short rollout window verified and released")


if __name__ == "__main__":
    main()
