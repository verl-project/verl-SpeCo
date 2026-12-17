# SPDX-License-Identifier: Apache-2.0
"""Freeze one offline DSpark dataset, then train and evaluate A/B/C on it."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from verl_speco.backends.dspark_trainer_backend import (
    DSparkTrainerBackend,
    DSparkTrainingModel,
)
from verl_speco.models.dflash.draft_attention.cache import cache_bytes
from verl_speco.models.dflash.modeling_dflash import build_target_layer_ids
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel

KINDS = ("gqa", "mla", "mamba2_block")


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


def make_config(target, kind, args, layers):
    options = dict(
        dspark_draft_attn=kind,
        dspark_mla_preset=args.mla_preset,
        dspark_mla_q_lora_rank=args.mla_q_rank,
        dspark_mla_kv_lora_rank=args.mla_kv_rank,
        dspark_block_size=args.block_size,
        dspark_num_anchors=args.anchors,
        dspark_num_hidden_layers=args.layers,
        dspark_num_target_layers=len(layers),
        dspark_markov_rank=8 if args.synthetic else 256,
        dspark_confidence_head_alpha=0.2,
    )
    cfg = OmegaConf.create(
        {"rollout": {"drafter": {"model_path": None, "training": options}}}
    )
    config = DSparkTrainerBackend(cfg, None)._build_fallback_config(target)
    config.target_layer_ids = list(layers)
    if args.synthetic and kind == "mla":
        config = DSparkConfig.from_dict(
            {
                **config.to_dict(),
                "q_lora_rank": 8,
                "kv_lora_rank": 8,
                "qk_nope_head_dim": 4,
                "qk_rope_head_dim": 4,
                "v_head_dim": 4,
            }
        )
    assert config.draft_attn == kind
    return config


def prepare(args):
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    if args.synthetic:
        target = SimpleNamespace(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
            head_dim=16,
            intermediate_size=96,
            max_position_embeddings=512,
            rope_theta=10000.0,
        )
        embedding = torch.randn(128, 64) * 0.1
        head = torch.randn(128, 64) * 0.1
        layers = [1]
    else:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        source_config = AutoConfig.from_pretrained(args.target, local_files_only=True)
        family = source_config.model_type
        if family not in ("qwen3", "qwen3_5_text", "qwen3_5"):
            raise ValueError(f"Unsupported offline text teacher: {family}")
        loader = AutoModelForCausalLM
        if family == "qwen3_5":
            from transformers import AutoModelForImageTextToText

            loader = AutoModelForImageTextToText
        teacher = (
            loader.from_pretrained(
                args.target,
                local_files_only=True,
                dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
            )
            .eval()
            .requires_grad_(False)
            .to(args.device)
        )
        target = getattr(teacher.config, "text_config", teacher.config)
        backbone = (
            teacher.model.language_model if family == "qwen3_5" else teacher.model
        )
        tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
        layers = build_target_layer_ids(
            min(5, target.num_hidden_layers), target.num_hidden_layers
        )
        embedding = teacher.get_input_embeddings().weight.detach().cpu()
        head = teacher.get_output_embeddings().weight.detach().cpu()
    configs = {kind: make_config(target, kind, args, layers) for kind in KINDS}
    torch.save(dict(embedding=embedding, head=head), args.out / "shared.pt")
    records = []
    seen = set()
    for split, count in [("train", args.steps), ("eval", args.eval_samples)]:
        lines = None
        if not args.synthetic:
            path = getattr(args, split)
            with path.open(encoding="utf8") as stream:
                lines = [next(stream, "") for _ in range(count)]
        for index in range(count):
            if args.synthetic:
                ids = torch.randint(
                    0, 127, (1, min(args.max_length, 80)), generator=gen
                )
                hidden = [torch.randn(1, ids.size(1), 64, generator=gen)]
                last = torch.randn(1, ids.size(1), 64, generator=gen)
            else:
                if not lines[index].strip():
                    raise ValueError(f"Need {count} nonempty JSONL rows in {path}")
                row = json.loads(lines[index])
                ids = tokenizer(
                    row["text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                ).input_ids
                with torch.no_grad():
                    output = backbone(
                        input_ids=ids.to(args.device),
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    hidden = [output.hidden_states[i + 1].cpu() for i in layers]
                    last = output.last_hidden_state.cpu()
                    del output
            digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            if split == "train":
                seen.add(digest)
            elif digest in seen:
                raise ValueError("Train/eval overlap after truncation")
            candidates = ids.size(1) - args.block_size
            if candidates < 1:
                raise ValueError(f"{split} row {index} needs at least K+1 tokens")
            anchors = (
                torch.randperm(candidates, generator=gen)[: args.anchors]
                .sort()
                .values[None]
            )
            name = f"{split}-{index:06d}.pt"
            torch.save(
                dict(
                    input_ids=ids,
                    loss_mask=torch.ones_like(ids, dtype=torch.float32),
                    hidden_states_list=hidden,
                    target_last_hidden_states=last,
                    preselected_anchor_positions=anchors,
                    preselected_anchor_keep_mask=torch.ones_like(
                        anchors, dtype=torch.bool
                    ),
                ),
                args.out / name,
            )
            records.append(
                dict(
                    split=split,
                    file=name,
                    sha256=digest,
                    length=ids.size(1),
                    anchors=anchors[0].tolist(),
                )
            )
    dump(
        args.out / "manifest.json",
        dict(
            options={
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            target_layers=layers,
            records=records,
            torch_version=torch.__version__,
            teacher_model_type="synthetic" if args.synthetic else family,
            teacher_layer_types=getattr(target, "layer_types", None),
        ),
    )
    for kind, config in configs.items():
        config.save_pretrained(args.out / kind / "initial")
    # Freeze common initialization during preparation so each group can run
    # independently, in any order, without requiring a trained GQA baseline.
    torch.manual_seed(args.seed)
    baseline = DSparkDraftModel(configs["gqa"])
    torch.save(
        {
            n: p.detach()
            for n, p in baseline.named_parameters()
            if ".self_attn." not in n and n != "embed_tokens.weight"
        },
        args.out / "common_init.pt",
    )


def wrap(draft):
    draft.freeze_embedding()
    cfg = draft.config
    return DSparkTrainingModel(
        draft_model=draft,
        block_size=cfg.block_size,
        num_anchors=cfg.num_anchors,
        ce_loss_alpha=cfg.ce_loss_alpha,
        l1_loss_alpha=cfg.l1_loss_alpha,
        confidence_head_alpha=cfg.confidence_head_alpha,
        distribution_loss_impl="eager",
        force_dense_attention=True,
        l1_chunk_size=32,
    )


def batch(path, device, head):
    data = torch.load(path, map_location="cpu", weights_only=True)
    return {
        key: [x.to(device) for x in value]
        if isinstance(value, list)
        else value.to(device)
        for key, value in data.items()
    } | {"lm_head_weight": head}


def sync(device):
    if device.type != "cpu":
        getattr(torch, device.type).synchronize(device)


def memory_snapshot(device):
    """Allocator counters for this process, not whole-device usage."""
    if device.type == "cpu":
        return None
    api = getattr(torch, device.type)
    return {
        label: getattr(api, method)(device) if hasattr(api, method) else None
        for label, method in (
            ("allocated_bytes", "memory_allocated"),
            ("reserved_bytes", "memory_reserved"),
            ("peak_allocated_bytes", "max_memory_allocated"),
            ("peak_reserved_bytes", "max_memory_reserved"),
        )
    }


def run_group(args, kind, shared, records):
    root = args.out / kind
    if (root / "checkpoint").exists() or (root / "metrics.json").exists():
        raise FileExistsError(
            f"Group already trained: {root}; prepare a new experiment"
        )
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    cfg = DSparkConfig.from_dspark_pretrained(root / "initial")
    draft = DSparkDraftModel(cfg)
    with torch.no_grad():
        draft.embed_tokens.weight.copy_(shared["embedding"])
        # Draws inside attention differ. Copy identical initial values elsewhere.
        common = {
            n: p
            for n, p in draft.named_parameters()
            if ".self_attn." not in n and n != "embed_tokens.weight"
        }
        frozen = torch.load(
            args.out / "common_init.pt", map_location="cpu", weights_only=True
        )
        if common.keys() != frozen.keys():
            raise ValueError("Non-attention parameter sets differ")
        for name, param in common.items():
            param.copy_(frozen[name])
    del common, frozen
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = wrap(draft).to(device)
    head = shared["head"].to(device)
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, foreach=False
    )
    train_losses = []
    elapsed = 0.0
    memory_steps = []
    if device.type != "cpu":
        getattr(torch, device.type).reset_peak_memory_stats(device)
    torch.manual_seed(args.seed)
    for record in records:
        if record["split"] != "train":
            continue
        opt.zero_grad(set_to_none=True)
        if device.type != "cpu":
            getattr(torch, device.type).reset_peak_memory_stats(device)
        data = batch(args.out / record["file"], device, head)
        sync(device)
        start = time.perf_counter()
        memory_row = dict(
            step=len(train_losses) + 1, after_batch=memory_snapshot(device)
        )
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"
        ):
            loss = model(**data)[0]
        memory_row["after_forward"] = memory_snapshot(device)
        if not torch.isfinite(loss):
            raise FloatingPointError(kind)
        loss.backward()
        memory_row["after_backward"] = memory_snapshot(device)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sync(device)
        elapsed += time.perf_counter() - start
        memory_row["after_optimizer"] = memory_snapshot(device)
        memory_steps.append(memory_row)
        train_losses.append(loss.item())
        # Do not retain the preceding step's feature batch or loss graph.
        del data, loss
    peak = (
        None
        if device.type == "cpu"
        else max(r["after_optimizer"]["peak_allocated_bytes"] for r in memory_steps)
    )
    peak_reserved = (
        None
        if device.type == "cpu"
        else max(
            (r["after_optimizer"]["peak_reserved_bytes"] or 0 for r in memory_steps)
        )
    )
    dump(
        root / "training_memory.json",
        dict(
            scope="training_process_pytorch_allocator; excludes teacher and evaluation",
            device=str(device),
            steps=memory_steps,
            peak_allocated_bytes=peak,
            peak_reserved_bytes=peak_reserved,
        ),
    )
    del opt
    draft.save_pretrained(root / "checkpoint", max_shard_size="50GB")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del model, draft
    restored = DSparkDraftModel(
        DSparkConfig.from_dspark_pretrained(root / "checkpoint")
    )
    restored.load_state_dict(
        load_file(root / "checkpoint" / "model.safetensors"), strict=True
    )
    model = wrap(restored).to(device).eval()
    correct = torch.zeros(cfg.block_size, dtype=torch.float64)
    totals = torch.zeros_like(correct)
    prefix = blocks = 0
    rows = []
    with (
        torch.no_grad(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"),
    ):
        for record in records:
            if record["split"] != "eval":
                continue
            result = model(**batch(args.out / record["file"], device, head))
            loss, acc, _, per_pos, count, diag = result
            if not torch.isfinite(loss):
                raise FloatingPointError(kind)
            correct += (per_pos * count).cpu()
            totals += count.cpu()
            prefix += int(diag["accepted_length_sum"])
            blocks += int(diag["scored_block_count"])
            rows.append(
                dict(file=record["file"], loss=loss.item(), accuracy=acc.item())
            )
    if not blocks or not totals.min():
        raise ValueError("No scored blocks")
    metrics = dict(
        kind=kind,
        device=str(device),
        precision="fp32" if device.type == "cpu" else "fp32_weights_bf16_autocast",
        trainable=trainable,
        train_loss=train_losses,
        train_seconds=elapsed,
        train_tokens=sum(
            len(r["anchors"]) * cfg.block_size for r in records if r["split"] == "train"
        ),
        peak_allocated_bytes=peak,
        peak_reserved_bytes=peak_reserved,
        training_memory_file="training_memory.json",
        cache_estimate=dict(
            measured=False,
            scope="inference_logical_payload_per_sequence_all_draft_layers",
            dtype_bytes=2,
            tp_size=1,
            includes_allocator_overhead=False,
            training_persistent_kv_cache=False,
        ),
        logical_cache_bytes={
            str(t): cache_bytes(cfg, t, dtype_bytes=2) for t in (2048, 8192, 32768)
        },
        eval_tokens=int(totals.sum()),
        accuracy=float(correct.sum() / totals.sum()),
        position_accuracy=(correct / totals).tolist(),
        offline_prefix=prefix / blocks,
        blocks=blocks,
        eval_rows=rows,
    )
    dump(root / "metrics.json", metrics)
    print(kind, metrics["accuracy"], metrics["offline_prefix"], flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "prepare", "train"), default="all")
    parser.add_argument(
        "--kind", choices=KINDS, help="Single group; otherwise train all"
    )
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--target", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--eval", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--anchors", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mla-preset", choices=("default", "glm5"), default="default")
    parser.add_argument("--mla-q-rank", type=int)
    parser.add_argument("--mla-kv-rank", type=int)
    args = parser.parse_args()
    if args.phase == "train":
        saved = json.loads((args.out / "manifest.json").read_text(encoding="utf8"))
        # The cached experiment owns hyperparameters. Only group and device are
        # selected at training time, avoiding accidental cross-group drift.
        for key, value in saved["options"].items():
            if key not in ("out", "device", "phase", "kind"):
                setattr(
                    args,
                    key,
                    Path(value)
                    if key in ("target", "train", "eval") and value
                    else value,
                )
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device).index or 0)
    elif args.device.startswith("npu"):
        torch.npu.set_device(torch.device(args.device).index or 0)
    if not args.synthetic and not all((args.target, args.train, args.eval)):
        parser.error("Supply --target, --train and --eval or choose --synthetic")
    if (
        min(
            args.steps,
            args.eval_samples,
            args.anchors,
            args.layers,
            args.block_size,
            args.lr,
        )
        <= 0
    ):
        parser.error("Counts and learning rate must be positive")
    if args.phase != "train":
        args.out.mkdir(parents=True, exist_ok=False)
        prepare(args)
        if args.phase == "prepare":
            return
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    shared = torch.load(args.out / "shared.pt", map_location="cpu", weights_only=True)
    records = json.loads((args.out / "manifest.json").read_text(encoding="utf8"))[
        "records"
    ]
    for kind in (args.kind,) if args.kind else KINDS:
        run_group(args, kind, shared, records)
    if all((args.out / k / "metrics.json").exists() for k in KINDS):
        dump(
            args.out / "comparison.json",
            [
                json.loads((args.out / k / "metrics.json").read_text(encoding="utf8"))
                for k in KINDS
            ],
        )


if __name__ == "__main__":
    main()
