"""Static per-launch dimensions and scoring controls."""

from dataclasses import dataclass, fields, replace
from math import isfinite


@dataclass(frozen=True)
class TreeOptions:
    draft_steps: int = 7
    draft_top_k: int = 16
    history_tokens: int = 96
    tree_budget: int = 7
    max_leaves: int = 3
    depth_bonus: float = 1.3
    main_protection: float = 0.5
    cdf_width: float = 0.08
    table_blend: float = 0.5
    parent_strength: float = 1.0

    @classmethod
    def add_args(cls, parser):
        for field in fields(cls):
            parser.add_argument(
                "--" + field.name.replace("_", "-"),
                type=field.type,
                help=f"PA-Tree {field.name.replace('_', ' ')} (default {field.default})",
            )

    @classmethod
    def parse(cls, parser, args, meta):
        settings = {
            f.name: getattr(args, f.name)
            for f in fields(cls)
            if getattr(args, f.name) is not None
        }
        opts = cls(**{**meta.get("options", {}), **settings})
        if args.tree_budget is None:
            opts = replace(opts, tree_budget=opts.draft_steps)
        elif (
            args.draft_steps is None
            and opts.tree_budget < opts.draft_steps
            and not args.collect_dir
        ):
            opts = replace(opts, draft_steps=opts.tree_budget)
        d, k = opts.draft_steps, opts.draft_top_k
        if not 2 <= d <= opts.tree_budget <= 128 or k < 3 or opts.history_tokens < 0:
            parser.error(
                "Require 2 <= draft steps <= tree budget <= 128, draft Top-K >= 3 and nonnegative history"
            )
        if args.collect_dir and opts.tree_budget != d:
            parser.error("Collection uses one chain. Omit --tree-budget")
        if not 1 <= opts.max_leaves <= 128 or opts.tree_budget > sum(
            min(k**i, opts.max_leaves) for i in range(1, d + 1)
        ):
            parser.error(
                "Infeasible tree budget for these draft steps, Top-K and max leaves"
            )
        if not all(
            0 <= v <= 1
            for v in (opts.table_blend, opts.parent_strength, opts.main_protection)
        ):
            parser.error("Blend, strength and protection must be in [0, 1]")
        if not all(isfinite(v) and v > 0 for v in (opts.depth_bonus, opts.cdf_width)):
            parser.error("Depth bonus and CDF width must be finite and positive")
        return opts
