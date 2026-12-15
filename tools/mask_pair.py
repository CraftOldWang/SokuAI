"""同一份妖梦录像和配方，只改变是否启用主动作过滤。两组独立初始化并按相同更新数存档。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from ml.train.recipes import load_recipe
from ml.train.stages import train_stage, verify_frozen


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("bc", "ppo"))
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arm", choices=("open", "legal", "both"), default="both")
    p.add_argument(
        "--bc-arm",
        choices=("open", "legal"),
        help="Start both PPO arms from the same frozen BC policy",
    )
    p.add_argument("--updates", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--envs", type=int, default=24)
    p.add_argument("--experimental-bc", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    cfg = load_recipe(args.recipe)
    if cfg.algorithm != args.phase or not cfg.cycleHead or cfg.macroMode != "youmu":
        p.error("Expected matching conditional Youmu recipe")
    if args.phase == "ppo" and cfg.youmuPlannerMode != "static":
        p.error("PPO must use the same static executor in both arms")
    if args.phase == "bc" and cfg.initWeights:
        p.error("The BC comparison starts from scratch")
    if args.phase == "bc" and args.bc_arm:
        p.error("--bc-arm selects a PPO initializer")
    updates = args.updates if args.updates is not None else (450 if args.phase == "bc" else 80)
    if min(args.workers, args.envs, updates) < 1:
        p.error("Expected positive budgets")
    workers = min(args.workers, 4) if args.quiet else args.workers
    seed = cfg.seed if args.seed is None else args.seed
    for arm in ("open", "legal") if args.arm == "both" else (args.arm,):
        plan = replace(
            cfg, seed=seed, unmaskPrimary=arm == "open", workers=workers, updates=updates
        )
        folder = args.root / arm
        if args.phase == "bc":
            plan = replace(plan, saveEvery=updates)
            out = folder / "bc"
        else:
            initial = args.bc_arm or arm
            bc = args.root / initial / "bc"
            verify_frozen(bc)
            prior = load_recipe(bc / "plan.json")
            if prior.algorithm != "bc" or prior.unmaskPrimary != (initial == "open"):
                raise ValueError("Wrong BC initializer for arm")
            plan = replace(
                plan,
                envsPerWorker=args.envs,
                saveEvery=min(5, updates),
                initWeights=str(bc / "checkpoint.pt"),
                allowFailedBcGate=args.experimental_bc,
            )
            suffix = "" if initial == arm else f"-from-{initial}"
            out = folder / f"ppo-{seed}{suffix}"
        train_stage(plan, out, args.quiet)


if __name__ == "__main__":
    main()
