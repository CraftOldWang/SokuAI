"""在同一代冻结对手上交替计时真实 PPO 更新。计入训练和采样，同时报告含进程启动与冷却的总耗时。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Literal
from unittest.mock import patch

from ml.train.league import digest, read, train_stage, write
from ml.train.recipes import Recipe, load_recipe

Planner = Literal["static", "forecast"]


def measure(
    plan: Recipe,
    folder: Path,
    node: Path,
    simd: bool,
    planner: Planner,
    warm: int,
    steps: int,
    *,
    quiet: bool,
) -> dict[str, Any]:
    actual = replace(
        plan,
        updates=warm + steps,
        saveEvery=warm + steps,
        opponentPlannerMode=planner,
        quietCooldownMs=plan.quietCooldownMs if quiet else 0,
    )
    env = {
        "PATH": str(node.parent) + os.pathsep + os.environ["PATH"],
        "SOKU_WASM_SIMD": str(int(simd)),
    }
    folder.mkdir(parents=True, exist_ok=True)
    key = folder / "mode.json"
    result = folder / "timing.json"
    with patch.dict(os.environ, env):
        executable = shutil.which("node")
        if not executable or not node.samefile(executable):
            raise RuntimeError("Node executable mismatch")
        version = subprocess.check_output(["node", "-p", "process.version"], text=True).strip()
        identity = {
            "runtime": version,
            "node": str(node),
            "simd": simd,
            "planner": planner,
            "warm": warm,
            "steps": steps,
            "initial": digest(Path(actual.initWeights)),
        }
        # 已有计时目录均为静音模式，保留其旧身份以便直接复用。
        if not quiet:
            identity["turbo"] = True
        if key.exists() and read(key) != identity:
            raise ValueError("Timing setup changed")
        write(key, identity)
        fresh = not (folder / "updates.jsonl").exists()
        start = perf_counter()
        train_stage(actual, folder, quiet)
        elapsed = perf_counter() - start
    if result.exists() and not fresh:
        saved = read(result)
        if saved["actor"] != digest(folder / "actor.json"):
            raise ValueError("Timing actor changed")
        return saved
    data = [
        json.loads(row)["metrics"]
        for row in (folder / "updates.jsonl").read_text(encoding="utf8").splitlines()
    ][warm:]
    if len(data) != steps:
        raise ValueError("Incomplete measurements")

    def total(name: str) -> float:
        return sum(float(m[name]) for m in data)

    wall = total("update_wall_ms")
    row = {
        **identity,
        "frames": int(total("frames")),
        "decisions": int(total("decisions")),
        "fps": 1000 * total("frames") / wall,
        "dps": 1000 * total("decisions") / wall,
        "msPerUpdate": wall / steps,
        "runSeconds": elapsed if fresh else None,
        "milliseconds": {
            k: total(k) / steps
            for k in (
                "rollout_ms",
                "train_ms",
                "advance_ms",
                "p1_plan_ms",
                "opp_plan_ms",
                "opp_infer_ms",
            )
        },
        "actor": digest(folder / "actor.json"),
    }
    write(result, row)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--alternate-node", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--steps", type=int, default=6)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quiet", action="store_true", help="Use quiet limits and cooldown")
    mode.add_argument("--turbo", action="store_true", help="Normal process priority, no cooldown")
    args = p.parse_args()
    if min(args.steps, args.rounds) < 1 or args.warm < 0:
        p.error("Invalid timing budget")
    executable = shutil.which("node")
    if not executable:
        raise RuntimeError("Missing Node")
    node = Path(executable)
    plan = load_recipe(args.generation / "main" / "plan.json")
    pool = read(args.generation / "pool.json")
    if (
        plan.algorithm != "ppo"
        or plan.macroMode != "youmu"
        or not plan.leagueMembers
        or plan.workers != 1
    ):
        raise ValueError("Use a single-worker Youmu league to control scheduling")
    for key, member in plan.leagueMembers.items():
        if digest(Path(member.path)) != pool["digests"][key]:
            raise ValueError("Changed opponent " + key)
    modes: list[tuple[str, Path, bool, Planner]] = [
        ("js-forecast", node, False, "forecast"),
        ("simd-forecast", node, True, "forecast"),
        ("simd-static", node, True, "static"),
        ("js-static", node, False, "static"),
    ]
    if args.alternate_node:
        alt = args.alternate_node.resolve(strict=True)
        modes.append(("alternate-simd-static", alt, True, "static"))
    rows = []
    for i in range(args.rounds):
        for label, binary, simd, planner in modes if i % 2 == 0 else modes[::-1]:
            trial = measure(
                plan,
                args.out / f"{i}-{label}",
                binary,
                simd,
                planner,
                args.warm,
                args.steps,
                quiet=args.quiet,
            )
            print(
                label,
                trial["runtime"],
                round(trial["fps"]),
                round(trial["dps"]),
                trial["actor"][:12],
                flush=True,
            )
            rows.append({"label": label, **trial})
    summary = {}
    for name, *_ in modes:
        group = [r for r in rows if r["label"] == name]
        summary[name] = {k: median(r[k] for r in group) for k in ("fps", "dps", "msPerUpdate")}
        summary[name]["actors"] = sorted({r["actor"] for r in group})
    write(args.out / "results.json", {"summary": summary, "rows": rows})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
