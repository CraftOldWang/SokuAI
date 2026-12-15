"""同一批妖梦录像的两种动作表示对照。BC 和 PPO 预算固定，各自读取相应的标签和示范。"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from ml.datasets.replay_split import grouped_split
from ml.train.league import digest, read, train_stage, write
from ml.train.recipes import load_recipe


def check_sources(inputs: list[tuple[Path, Path]], seed: int) -> dict[str, Any]:
    """比较原始对局和分区。两种决策节拍下的行数、取消窗口标签可以不同。"""
    reference = None
    manifest: dict[str, Any] = {}
    for index, (data, demos) in enumerate(inputs):
        source = read(data / "meta.json")
        demo = read(demos / "meta.json")
        for m in (source, demo):
            if m.get("cycleHead", False) is not bool(index) or m["macroMode"] != "youmu":
                raise ValueError("Expected ordinary then conditional Youmu inputs")
        key = source["selectionManifestSha256"]
        if not key or key != demo["manifestSha256"]:
            raise ValueError("Different BC and demonstration manifests")
        episodes = source["episodes"]
        split = grouped_split((e["group"] for e in episodes), seed)
        if (
            source["layoutFingerprint"] != demo["layoutFingerprint"]
            or source["actionsFingerprint"] != demo["actionFingerprint"]
            or source["basicHoldCadence"] != demo["basicHoldCadence"]
        ):
            raise ValueError("Different BC and demonstration contracts")
        shared = (
            key,
            source["layoutFingerprint"],
            source["actionsFingerprint"],
            source["basicHoldCadence"],
            source["holdCadence"],
            source["replayIds"],
            [(e["replayId"], e["side"], e["round"], e["frames"], e["group"]) for e in episodes],
            split,
            demo["trainReplays"],
            demo["validationReplaysExcluded"],
            demo["warmupDecisions"],
        )
        if reference is not None and shared != reference:
            raise ValueError("Different replay order, groups, split or layout")
        reference = shared
        name = "conditional" if index else "ordinary"
        manifest[name] = {
            "dataset": str(data),
            "datasetMeta": digest(data / "meta.json"),
            "demo": str(demos),
            "demoMeta": digest(demos / "meta.json"),
            "decisions": source["totalMacroSteps"],
            "demoRows": demo["rows"],
        }
        manifest.update(
            replayManifest=key,
            split=split,
            replays=source["totalReplays"],
            episodes=len(episodes),
            frames=source["totalFightingFrames"],
        )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bc", type=Path, required=True, help="Conditional BC recipe")
    p.add_argument("--ppo", type=Path, required=True, help="Conditional PPO recipe")
    p.add_argument("--ordinary-data", type=Path, required=True)
    p.add_argument("--ordinary-demo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[301, 302])
    p.add_argument("--experimental-bc", action="store_true")
    args = p.parse_args()
    bc, ppo = load_recipe(args.bc), load_recipe(args.ppo)
    if bc.algorithm != "bc" or ppo.algorithm != "ppo" or bc.initWeights:
        p.error("Use a fresh BC start and an online PPO recipe")
    if any(not r.cycleHead or r.unmaskPrimary or r.macroMode != "youmu" for r in (bc, ppo)):
        p.error("Expected conditional Youmu recipes with normal primary masks")
    lanes = ppo.workers * ppo.envsPerWorker
    if args.workers < 1 or lanes % args.workers or len(set(args.seeds)) != len(args.seeds):
        p.error("Workers must divide the original environment count and seeds must be unique")
    inputs = [
        (args.ordinary_data, args.ordinary_demo),
        (Path(bc.datasetPath), Path(ppo.demoPath)),
    ]
    meta = check_sources(inputs, bc.seed)
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    record = root / "inputs.json"
    if record.exists() and read(record) != meta:
        raise ValueError("Changed input files")
    write(record, meta)
    pairs = list(zip(("ordinary", "conditional"), inputs, strict=True))
    for name, (data, _) in pairs:
        result = root / f"{name}-health.json"
        if not result.exists():
            subprocess.run(
                ["node", "tools/recheck-macro-dataset.ts", "--dataset", data, "--out", result],
                check=True,
            )
        if read(result)["passed"] is not True:
            raise ValueError(f"Dataset health failed: {name}")
    for name, (data, _) in pairs:
        plan = replace(
            bc, cycleHead=name == "conditional", datasetPath=str(data), quietCooldownMs=0
        )
        train_stage(plan, root / name / "bc", False)
    # 从同一更新步数开始，避免两种损失函数选择的最佳步骤不同。
    for i, seed in enumerate(args.seeds):
        for name, (_, demos) in pairs if i % 2 == 0 else pairs[::-1]:
            init = root / name / "bc" / "last.pt"
            plan = replace(
                ppo,
                cycleHead=name == "conditional",
                workers=args.workers,
                envsPerWorker=lanes // args.workers,
                quietCooldownMs=0,
                seed=seed,
                allowFailedBcGate=args.experimental_bc,
                demoPath=str(demos),
                initWeights=str(init),
            )
            folder = root / name / f"ppo-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            source = folder / "initial.json"
            stamp = {"sha256": digest(init), "bcUpdates": bc.updates}
            if source.exists() and read(source) != stamp:
                raise ValueError("Changed BC initializer")
            write(source, stamp)
            train_stage(plan, folder, False)


if __name__ == "__main__":
    main()
