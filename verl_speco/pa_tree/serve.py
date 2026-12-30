"""Opt-in OpenAI server launcher. The worker imports the adapter before device setup."""

import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

from .config import TreeOptions

TEMPERATURE = {"dflash2": 1.353506, "dspine": 1.490752}

ENV = "SPECO_PA_TREE"
EXTENSION = "verl_speco.pa_tree.worker.PATreeWorker"
KINDS = {
    "dflash2": "DFlash2Speculator",
    "dspine": "DSpineSpeculator",
    "dspark": "DSparkSpeculator",
}


def method(kind):
    return "dspark" if kind == "dspark" else "dflash"


def command(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add = parser.add_argument
    add("--model", required=True)
    add("--draft-model", required=True)
    add("--backbone", choices=KINDS, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pa-tree-model", type=Path)
    mode.add_argument("--collect-dir", type=Path, help="Collect traces in eager mode")
    add("--enforce-eager", action="store_true", help="Use CPU scoring")
    add("--check-graphs", action="store_true", help="Check capture and replay")
    add("--draft-temperature", type=float)
    add("--other-mass", type=float, help="Override probability outside Top-K")
    add("--stop-ids", type=int, nargs="+")
    TreeOptions.add_args(parser)
    args, extra = parser.parse_known_args(argv)
    path = (args.collect_dir or args.pa_tree_model).resolve()
    meta = {}
    if args.collect_dir:
        args.enforce_eager = True
        if args.other_mass is not None:
            parser.error("Collection does not use --other-mass")
    elif (path / "metadata.json").is_file():
        meta = json.loads((path / "metadata.json").read_text(encoding="utf8"))
        if meta.get("kind") != args.backbone:
            parser.error("Calibration bundle was fitted for a different backbone")
    if args.check_graphs and args.enforce_eager:
        parser.error("--check-graphs requires graph mode")
    opts = TreeOptions.parse(parser, args, meta)
    tau = args.draft_temperature
    if tau is None:
        tau = meta.get("tau")
    if tau is None:
        tau = TEMPERATURE.get(args.backbone)
    if tau is None or not 0 < tau < float("inf"):
        parser.error("provide a positive --draft-temperature (required for DSpark)")
    if args.collect_dir:
        path.mkdir(parents=True, exist_ok=True)
    else:
        from .head import load_weights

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
        "method": method(args.backbone),
        "model": args.draft_model,
        "num_speculative_tokens": opts.draft_steps,
        "enforce_eager": args.enforce_eager,
        "use_local_argmax_reduction": False,
    }
    tree = {"tree_spec_config": {"budget": opts.tree_budget}}
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    cmd.extend(
        ["--model", args.model, "--dtype", "bfloat16", "--generation-config", "vllm"]
    )
    cmd.extend(["--no-enable-prefix-caching", "--no-async-scheduling"])
    cmd.extend(["--worker-extension-cls", EXTENSION])
    cmd.extend(["--speculative-config", json.dumps(spec)])
    cmd.extend(["--additional-config", json.dumps(tree)])
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    else:
        cmd.extend(["--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}'])
    fixed = {k for k in cmd if k.startswith("--")}
    fixed.update({"--enable-prefix-caching", "--async-scheduling", "--config"})
    fixed.update({"--enforce-eager", "-cc", "--compilation-config"})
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
    native = getattr(spec, "speculator_config", None)
    name = (getattr(native, "speculator_class", None) or "").split(".")[-1]
    if name != KINDS[kind] or spec.method != method(kind):
        raise ValueError(f"Expected a native {kind} MRV2 draft checkpoint")
    budget = getattr(tree, "budget", None) or 0
    if (
        "Qwen3_5ForConditionalGeneration" not in target.architectures
        or target.dtype != torch.bfloat16
        or bool(target.enforce_eager) != bool(spec.enforce_eager)
        or config.scheduler_config.async_scheduling
    ):
        raise ValueError("Expected BF16 Qwen3.5 with synchronous, matching modes")
    if (
        not 2 <= spec.num_speculative_tokens <= budget <= 128
        or spec.enable_adaptive_verification
        or spec.uses_dynamic_speculative_decoding()
        or spec.prefill_context_kv_only
        or spec.use_local_argmax_reduction
    ):
        raise ValueError("Require global logits and fixed steps <= budget <= 128")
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
    width = native.num_query_tokens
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
