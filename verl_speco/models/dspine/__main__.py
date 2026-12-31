# Copyright 2026 The verl-SpeCo contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare feature capture, validate a resume source, or export a DSpine draft."""

import argparse
import json
from pathlib import Path

from verl_speco.models.dflash.configuration_dflash import is_dspine_config
from verl_speco.producer.target_config import resolve_local_num_hidden_layers
from verl_speco.standalone_layer_ids import normalize_standalone_layer_ids

from .checkpoint import check_resume_source, export_dspine_checkpoint


def capture_layer_ids(target, draft):
    depth = resolve_local_num_hidden_layers(str(target))
    config = json.loads((draft / "config.json").read_text())
    if (
        not is_dspine_config(config)
        or depth is None
        or depth != config["num_target_layers"]
    ):
        raise ValueError("Target depth and draft feature config disagree")
    ids = config["dflash_config"]["target_layer_ids"]
    if any(type(i) is not int or not 0 <= i < depth for i in ids) or ids != sorted(
        set(ids)
    ):
        raise ValueError(
            "DSpine capture needs distinct layer IDs in target decoder order"
        )
    _, outputs = normalize_standalone_layer_ids("DSPINE", ids, None)
    return list(dict.fromkeys([*outputs, depth]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    layers = commands.add_parser("capture-layers")
    layers.add_argument("target", type=Path)
    layers.add_argument("draft", type=Path)
    resume = commands.add_parser("check-resume")
    resume.add_argument("directory", type=Path)
    resume.add_argument("draft", type=Path)
    export = commands.add_parser("export")
    export.add_argument("draft", type=Path)
    export.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "capture-layers":
        print(
            json.dumps(
                capture_layer_ids(args.target, args.draft), separators=(",", ":")
            )
        )
    elif args.command == "check-resume":
        try:
            check_resume_source(args.directory, args.draft)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        export_dspine_checkpoint(args.draft, args.destination)


if __name__ == "__main__":
    main()
