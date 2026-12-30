"""Opt-in OpenAI server launcher. The worker imports the adapter before device setup."""

import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

from .config import TreeOptions

ENV = "SPECO_PA_TREE"
EXTENSION = "verl_speco.pa_tree.worker.PATreeWorker"
KINDS = {
    "dflash2": "DFlash2Speculator",
    "dspine": "DSpineSpeculator",
    "dspark": "DSparkSpeculator",
}


def command(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft-model", required=True)
    parser.add_argument("--backbone", choices=KINDS, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pa-tree-model", type=Path)
    mode.add_argument(
        "--collect-dir",
        type=Path,
        help="Collect training traces in eager mode without a calibration bundle",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Use CPU tensor scoring without ACL graphs",
    )
    parser.add_argument(
        "--check-graphs",
        action="store_true",
        help="Require both decode graphs and report their first replay",
    )
    parser.add_argument("--draft-temperature", type=float)
    parser.add_argument(
        "--other-mass",
        type=float,
        help="Use a fixed probability outside Top-K instead of other.npy (ablation only)",
    )
    parser.add_argument("--stop-ids", type=int, nargs="+")
    TreeOptions.add_args(parser)
    args, extra = parser.parse_known_args(argv)
    if args.collect_dir:
        args.enforce_eager = True
        if args.other_mass is not None:
            parser.error("Collection does not use --other-mass")
    if args.check_graphs and args.enforce_eager:
        parser.error("--check-graphs conflicts with --enforce-eager")
    meta_file = args.pa_tree_model / "metadata.json" if args.pa_tree_model else None
    meta = (
        json.loads(meta_file.read_text(encoding="utf8"))
        if meta_file and meta_file.exists()
        else {}
    )
    if meta and meta["kind"] != args.backbone:
        parser.error("Calibration bundle was fitted for a different backbone")
    opts = TreeOptions.parse(parser, args, meta)
    tau = (
        args.draft_temperature
        if args.draft_temperature is not None
        else meta.get("tau")
    )
    if tau is None:
        tau = {"dflash2": 1.353506, "dspine": 1.490752}.get(args.backbone)
    if tau is None or not 0 < tau < float("inf"):
        parser.error("provide a positive --draft-temperature (required for DSpark)")
    if args.collect_dir:
        path = args.collect_dir.resolve()
        path.mkdir(parents=True, exist_ok=True)
    else:
        from .head import load_weights

        path = args.pa_tree_model.resolve(strict=True)
        load_weights(path, args.other_mass, opts.draft_steps)
    cfg = {
        "options": vars(opts),
        "kind": args.backbone,
        "check_graphs": args.check_graphs,
        "checkpoint": None if args.collect_dir else str(path),
        "collect": str(path) if args.collect_dir else None,
        "tau": tau,
        "stops": args.stop_ids or meta.get("stops"),
        "vocab": meta.get("vocab"),
        "other_mass": args.other_mass,
    }
    spec = {
        "method": "dspark" if args.backbone == "dspark" else "dflash",
        "model": args.draft_model,
        "num_speculative_tokens": opts.draft_steps,
        "enforce_eager": args.enforce_eager,
        "use_local_argmax_reduction": False,
    }
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--dtype",
        "bfloat16",
        *(
            ["--enforce-eager"]
            if args.enforce_eager
            else [
                "--compilation-config",
                json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"}),
            ]
        ),
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--generation-config",
        "vllm",
        "--worker-extension-cls",
        EXTENSION,
        "--speculative-config",
        json.dumps(spec),
        "--additional-config",
        json.dumps({"tree_spec_config": {"budget": opts.tree_budget}}),
    ]
    fixed = {k for k in cmd if k.startswith("--")} | {
        "--enable-prefix-caching",
        "--async-scheduling",
        "--config",
        "-cc",
        "--compilation-config",
    }
    for arg in extra:
        key = arg.split("=")[0].replace("_", "-")
        if key.split(".")[0] in fixed:
            parser.error(f"{key} is managed by PA-Tree")
    return cmd + extra, cfg


def main():
    cmd, cfg = command(sys.argv[1:])
    if not any(
        e.value == "verl_speco.pa_tree.serve:register"
        for e in entry_points(group="vllm.general_plugins")
    ):
        raise SystemExit("Reinstall verl-SpeCo with its PA-Tree plugin before serving")
    env = dict(os.environ, SPECO_PA_TREE=json.dumps(cfg))
    if "VLLM_PLUGINS" in env and "speco_pa_tree" not in env["VLLM_PLUGINS"].split(","):
        raise SystemExit("Include speco_pa_tree and the Ascend plugins in VLLM_PLUGINS")
    return subprocess.call(cmd, env=env)


def validate(tree, config, kind):
    """Enforce the small, synchronous subset supported by our tree adapter."""
    import torch

    spec = config.speculative_config
    target = config.model_config
    parallel = config.parallel_config
    if (
        spec is None
        or spec.speculator_config.speculator_class.split(".")[-1] != KINDS[kind]
        or spec.method != ("dspark" if kind == "dspark" else "dflash")
    ):
        raise ValueError(
            f"Expected a {kind} checkpoint with its native MRV2 speculator"
        )
    if (
        "Qwen3_5ForConditionalGeneration" not in target.architectures
        or target.dtype != torch.bfloat16
        or bool(target.enforce_eager) != bool(spec.enforce_eager)
        or config.scheduler_config.async_scheduling
    ):
        raise ValueError(
            "PA-Tree requires a BF16 Qwen3.x hybrid target and matching synchronous execution modes"
        )
    if (
        not 2 <= spec.num_speculative_tokens <= tree.budget <= 128
        or spec.enable_adaptive_verification
        or spec.uses_dynamic_speculative_decoding()
        or spec.prefill_context_kv_only
        or spec.use_local_argmax_reduction
    ):
        raise ValueError(
            "PA-Tree requires fixed draft steps <= tree budget <= 128 and global logits"
        )
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or spec.draft_decode_context_parallel_size not in (1, None)
        or config.cache_config.enable_prefix_caching
        or getattr(config.cache_config, "use_replayssm", False)
    ):
        raise ValueError("PA-Tree does not support PP, CP, prefix caching or ReplaySSM")
    hf = spec.draft_model_config.hf_config
    block = getattr(hf, "block_size", None) or (
        getattr(hf, "dflash_config", None) or {}
    ).get("block_size")
    if kind == "dspark":
        block = block or getattr(hf, "dspark_block_size", None)
    width = spec.speculator_config.num_query_tokens
    if block and int(block) < width:
        raise ValueError(
            f"Draft checkpoint block size {block} is smaller than query width {width}"
        )


def register():
    """vLLM general plugin. Leave unrelated engines and their validation untouched."""
    if not os.environ.get(ENV):
        return
    from vllm_ascend.attention.tree_attention.common_tree import TreeSpecConfig

    original = TreeSpecConfig.validate_runtime
    if getattr(original, "_pa_tree", False):
        return

    def checked(self, vllm_config):
        if vllm_config.parallel_config.worker_extension_cls != EXTENSION:
            return original(self, vllm_config)
        kind = json.loads(os.environ[ENV])["kind"]
        validate(self, vllm_config, kind)
        if kind == "dflash2":
            original(self, vllm_config)

    checked._pa_tree = True
    TreeSpecConfig.validate_runtime = checked


if __name__ == "__main__":
    raise SystemExit(main())
