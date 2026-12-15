"""从按角色验证的回放训练冻结陪练，按代训练克星和主策略。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

from ml.atomic import publish
from ml.datasets.replay_split import grouped_split
from ml.networks import load_checkpoint, save_checkpoint
from ml.sampling.league import LeagueMember

from .recipes import Recipe, load_recipe, starter

SHARES = {"anchor": 0.35, "history": 0.20, "exploiter": 0.30, "style": 0.15}


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise TypeError(f"Invalid document: {path}")
    return value


def write(path: Path, data: object) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    publish(temp, path)


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def role_weights(members: dict[str, LeagueMember]) -> dict[str, float]:
    counts = Counter(m.role for m in members.values())
    if not {"anchor", "history", "style"} <= set(counts):
        raise ValueError("Expected anchors, history and styles")
    mass = sum(SHARES[k] for k in counts)
    return {
        name: SHARES[member.role] / (counts[member.role] * mass) for name, member in members.items()
    }


def select_counters(previous: dict[str, Any], eligible: list[int], n: int) -> list[int]:
    """按上一代主策略对各角色的战绩挑选。未打过的角色保留中性先验。"""
    wins: Counter[int] = Counter()
    losses: Counter[int] = Counter()
    for name, score in previous.get("results", {}).items():
        member = previous["members"][name]
        if member["role"] == "history":
            continue
        key = member["charId"]
        wins[key] += score["win"]
        losses[key] += score["loss"]
    return sorted(eligible, key=lambda c: (wins[c] + 1) / (wins[c] + losses[c] + 2))[:n]


def eligible_counters(root: Path, characters: list[int], experimental: bool) -> list[int]:
    """已冻结的陪练可参加对战，自动挑选 PPO 起点时先检查 BC 就绪报告。"""
    if experimental:
        return characters.copy()
    return [
        c
        for c in characters
        if read(root / "anchors" / f"c{c}" / "bc_health.json")["passed"] is True
    ]


def align_stage_log(out: Path, step: int) -> None:
    """停机时日志可能比检查点多几步。先备份，再只保留已存档的完整更新。"""
    path = out / "updates.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) < step or any(
        json.loads(row)["step"] != i + 1 for i, row in enumerate(lines[:step])
    ):
        raise ValueError("Training log lacks the checkpoint prefix")
    if (
        step
        and len(lines) == step
        and (out / "report.json").exists()
        and read(out / "report.json")["step"] == step
    ):
        return
    backup = Path(mkdtemp(dir=out, prefix="before-resume-"))
    for name in (
        "updates.jsonl",
        "metrics.jsonl",
        "report.json",
        "league.json",
        "recipe.snapshot.json",
    ):
        if (out / name).is_file():
            copyfile(out / name, backup / name)

    def restore(name: str, content: bytes) -> None:
        temp = out / (name + ".restoring")
        temp.write_bytes(content)
        publish(temp, out / name)

    restore("updates.jsonl", b"".join(lines[:step]))
    if step:
        restore("report.json", lines[step - 1])
    if (backup / "metrics.jsonl").exists():
        samples = (backup / "metrics.jsonl").read_bytes().splitlines(keepends=True)
        stops = [i + 1 for i, line in enumerate(samples) if b'"train.updates"' in line]
        end = stops[step - 1] if step and len(stops) >= step else (len(samples) if step else 0)
        restore("metrics.jsonl", b"".join(samples[:end]))


def verify_frozen(folder: Path) -> None:
    saved = read(folder / "frozen.json")
    if saved.get("actor") != digest(folder / "actor.json") or saved.get("checkpoint") != digest(
        folder / "checkpoint.pt"
    ):
        raise ValueError(f"Frozen model changed: {folder}")


def stage_cost(folder: Path, start: int, end: int, elapsed: float) -> dict[str, int | float]:
    """只统计本次实际运行的更新。总耗时含子进程启动、验证、存档和静音间隔。"""
    frames = decisions = supervised = 0
    update_ms = 0.0
    count = 0
    with (folder / "updates.jsonl").open(encoding="utf8") as stream:
        for i, line in enumerate(stream, 1):
            if i <= start:
                continue
            row = json.loads(line)
            if row["step"] != i or i > end:
                raise ValueError("Unexpected stage log sequence")
            metrics = row["metrics"]
            frames += int(metrics.get("frames", 0))
            decisions += int(metrics.get("decisions", 0))
            supervised += int(metrics.get("batch_supervised_rows", 0))
            update_ms += (
                metrics["train_ms"] if row.get("algorithm") == "bc" else metrics["update_wall_ms"]
            )
            count += 1
    if count != end - start:
        raise ValueError("Missing stage log entries")
    return {
        "fromStep": start,
        "updates": count,
        "elapsedSeconds": elapsed,
        "updateSeconds": update_ms / 1000,
        "frames": frames,
        "decisions": decisions,
        "supervisedRows": supervised,
    }


def train_stage(plan: Recipe, out: Path, quiet: bool) -> None:
    """每阶段独立存档。已完成且方案和权重一致才复用，损坏的输出不覆盖。"""
    out.mkdir(parents=True, exist_ok=True)
    config = out / "plan.json"
    marker = out / "frozen.json"
    actor = out / "actor.json"
    if not config.exists() and (out / "updates.jsonl").exists():
        raise ValueError(f"Existing run has no league plan: {out}")
    if config.exists() and load_recipe(config) != plan:
        raise ValueError(f"New plan requires a new stage directory: {out}")
    if marker.exists():
        verify_frozen(out)
        return
    write(config, asdict(plan))
    command = [sys.executable, "-m", "ml.train.cli", "--recipe", str(config), "--out", str(out)]
    if quiet:
        command.extend(["--quiet", "--torch-threads", "1"])
    checkpoint = out / ("last.pt" if plan.algorithm == "bc" else "checkpoint.pt")
    remaining = plan.updates
    if (out / "updates.jsonl").exists():
        import torch

        step = (
            int(torch.load(checkpoint, map_location="cpu", weights_only=True)["step"])
            if checkpoint.exists()
            else 0
        )
        if not 0 <= step <= plan.updates:
            raise ValueError(f"Invalid checkpoint step: {out}")
        align_stage_log(out, step)
        remaining -= step
        if step:
            command.extend(["--resume", str(checkpoint), "--override", f"updates={remaining}"])
    cost = None
    if remaining:
        print(f"Training {out} ({remaining} updates)", flush=True)
        start = perf_counter()
        subprocess.run(command, check=True)
        cost = stage_cost(out, plan.updates - remaining, plan.updates, perf_counter() - start)
        volume = (
            f"{cost['supervisedRows']} supervised rows"
            if plan.algorithm == "bc"
            else f"{cost['decisions']} rollout decisions"
        )
        print(
            f"{out}: {cost['elapsedSeconds']:.1f}s elapsed, "
            f"{cost['updateSeconds']:.1f}s updating, {volume}",
            flush=True,
        )
    if read(out / "report.json")["step"] != plan.updates:
        raise ValueError("Incomplete stage")
    write(
        marker,
        {
            "actor": digest(actor),
            "checkpoint": digest(out / "checkpoint.pt"),
            "steps": plan.updates,
            "cost": cost,
        },
    )


def anchor_deck(root: Path, char: int, seed: int) -> list[int]:
    """从训练组取最常见的改卡组合，选其中一副完整实战牌组。"""
    meta = read(root / "datasets" / f"c{char}" / "meta.json")
    manifest = root / "manifests" / f"char-{char}.json"
    if digest(manifest) != meta["selectionManifestSha256"]:
        manifest = root / "enriched" / f"char-{char}.json"
    if digest(manifest) != meta["selectionManifestSha256"]:
        raise ValueError("Training manifest changed")
    train = set(grouped_split([e["group"] for e in meta["episodes"]], seed)["trainSets"])
    rows = [r for r in read(manifest)["replays"] if str(r["set"]) in train]
    skills = Counter(r["skillCards"] for r in rows)
    best = skills.most_common(1)[0][0]
    decks = Counter(
        tuple(r["decks"][r["characters"].index(char)]) for r in rows if r["skillCards"] == best
    )
    return list(decks.most_common(1)[0][0])


def train_anchors(args: argparse.Namespace) -> None:
    for char in args.characters:
        data = args.root / "datasets" / f"c{char}"
        meta = read(data / "meta.json")
        health = read(data / "health.json")
        if (
            meta["charId"] != char
            or meta["macroMode"] != "generic"
            or meta["emptyPerspectives"]
            or not health["passed"]
        ):
            raise ValueError(f"Check exported perspectives and health: {data}")
        plan = replace(
            starter("bc"),
            charId=char,
            macroMode="generic",
            basicHoldCadence=meta["basicHoldCadence"],
            holdCadence=meta["holdCadence"],
            blockIds=tuple(meta["blockIds"]),
            datasetPath=str(data),
            device=args.device,
            workers=args.workers,
            hiddenDim=192,
            learningRate=0.002,
            updates=args.bc_updates,
            saveEvery=max(1, args.bc_updates // 4),
            classWeights=tuple(2.0 if 28 <= m <= 51 else 1.0 for m in range(55)),
            seed=args.seed,
            quietCooldownMs=160 if args.quiet else 0,
        )
        folder = args.root / "anchors" / f"c{char}"
        train_stage(plan, folder, args.quiet)
        metrics = read(folder / "validation.json")
        print(
            f"c{char}: attack F1={metrics['best']['val_attack_f1']:.3f}, gate={metrics['gatePassed']}",
            flush=True,
        )


def export_anchors(args: argparse.Namespace) -> None:
    """每个角色单独导出并复核摘要。某个角色健康检查失败时仍收集其余角色的结果。"""
    manifests = args.root / ("enriched" if args.enriched else "manifests")
    table = {row["id"]: row for row in read(manifests / "index.json")["characters"]}
    failed = []
    for char in args.characters:
        dest = args.root / "datasets" / f"c{char}"
        info = table[char]
        manifest = manifests / info["file"]
        if digest(manifest) != info["sha256"]:
            raise ValueError(f"Manifest changed: {manifest}")
        if not (dest / "health.json").is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            command = [
                "node",
                "ml/datasets/export-macro-dataset.ts",
                "--generic-macro-v3",
                "--target-char",
                str(char),
                "--manifest",
                str(manifest),
                "--verified-manifest-sha256",
                info["sha256"],
                "--min-elo",
                "0",
                "--allow-unrated",
                "--compact",
                "--resume-shards",
                "--basic-hold-cadence",
                "4",
                "--workers",
                str(1 if args.quiet else args.workers),
                "--blocks",
                "self,environment,actions,cards,projectiles,macro-context",
                "--out",
                str(dest),
            ]
            print(f"Exporting {char}", flush=True)
            with dest.with_suffix(".log").open("w", encoding="utf8") as log:
                status = subprocess.run(
                    command,
                    check=False,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=0x4000 if args.quiet and sys.platform == "win32" else 0,
                )
            if status.returncode:
                failed.append(char)
                continue
        if not (dest / "health.json").is_file() or not (dest / "meta.json").is_file():
            failed.append(char)
            continue
        meta = read(dest / "meta.json")
        if (
            meta.get("selectionManifestSha256") != info["sha256"]
            or meta.get("charId") != char
            or meta["totalReplays"] != info["count"]
            or meta["emptyPerspectives"]
            or not read(dest / "health.json")["passed"]
        ):
            failed.append(char)
            continue
        print(f"c{char}: {meta['totalMacroSteps']} decisions, {meta['valid']} verified", flush=True)
    if failed:
        raise ValueError(f"Review export logs and health reports for {failed}")


def online(
    args: argparse.Namespace, source: Path, members: dict[str, LeagueMember], main: bool, seed: int
) -> Recipe:
    prior = load_recipe(source / "recipe.snapshot.json")
    if (
        prior.algorithm == "bc"
        and not args.experimental_bc
        and not read(source / "bc_health.json")["passed"]
    ):
        raise ValueError(f"BC gate failed: {source}")
    n = args.main_updates if main else args.counter_updates
    return replace(
        starter("ppo"),
        seed=seed,
        initWeights=str(source / "checkpoint.pt"),
        charId=prior.charId,
        macroMode=prior.macroMode,
        cycleHead=prior.cycleHead,
        blockIds=prior.blockIds,
        basicHoldCadence=prior.basicHoldCadence,
        holdCadence=prior.holdCadence,
        recurrentSemantics=prior.recurrentSemantics,
        hiddenDim=prior.hiddenDim,
        device=args.device,
        workers=args.workers,
        envsPerWorker=args.envs,
        stepsPerUpdate=128,
        batchSize=32,
        epochs=2,
        updates=n,
        saveEvery=min(5, max(1, n // 4)),
        learningRate=0.00005 if main else 0.00015,
        horizonFrames=65000,
        gaeMode="frame",
        gaeLambda=0.96,
        damageTakenWeight=1.2,
        klCoef=0.018 if main else 0.01,
        criticMode="separate",
        criticLr=0.00045,
        lookaheadBlockSize=min(24, args.workers * args.envs),
        quietCooldownMs=350 if args.quiet else 0,
        youmuPlannerMode="static",
        opponentPlannerMode=args.planner,
        deckPolicy="mainstream",
        freshStartRatio=1.0,
        allowFailedBcGate=args.experimental_bc and prior.algorithm == "bc",
        rewardTerms=("winLoss", "damage"),
        opponentMix=role_weights(members) if main else {name: 1.0 for name in members},
        leagueMembers=members,
        pfsp=main and not args.uniform,
        leagueBothSides=args.both_sides,
    )


def add_tactic(members: dict[str, LeagueMember], path: Path) -> None:
    """只接收复测后冻结的规则文档。逐项成绩、规则与基底指纹在 worker 启动时再次核对。"""
    doc = read(path)
    if not path.name.endswith(".tactic.json") or doc.get("kind") != "tactic-v1":
        raise ValueError("Expected frozen tactic")
    spec = doc["tactic"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", spec["name"]) or not spec["rules"]:
        raise ValueError("Invalid tactic")
    name = "exploiter-script-" + spec["name"]
    if name in members:
        raise ValueError(f"Duplicate tactic: {name}")
    if doc["base"] and digest(Path(doc["base"]["path"])) != doc["base"]["hash"]:
        raise ValueError("Tactic base changed")
    members[name] = LeagueMember(str(path), spec["charId"], "exploiter", 0.0)


def evolve(args: argparse.Namespace) -> None:
    if args.previous:
        previous = read(args.previous / "main" / "league.json")
        source = args.previous / "main"
        old = read(args.previous / "pool.json")
        verify_frozen(source)
        if previous["members"] != old["members"] or previous["base"] != old["weights"]:
            raise ValueError("Previous generation results do not match pool")
        generation = int(old["generation"]) + 1
    elif args.main:
        previous = {}
        old = {}
        source = args.main
        generation = 1
    else:
        raise ValueError("Specify --main or --previous")
    identity = load_recipe(source / "recipe.snapshot.json")
    if (identity.charId, identity.macroMode, identity.algorithm) != (5, "youmu", "ppo"):
        raise ValueError("Expected a Youmu PPO main")
    folder = args.out or args.root / f"gen-{generation:02}"
    folder.mkdir(parents=True, exist_ok=True)
    members: dict[str, LeagueMember] = {}
    for key, v in old.get("members", {}).items():
        if v["role"] in ("history", "exploiter"):
            if digest(Path(v["path"])) != old["digests"][key]:
                raise ValueError(f"Historical member changed: {key}")
            members[key] = LeagueMember(**v)
    for c in args.characters:
        anchor = args.root / "anchors" / f"c{c}"
        file = anchor / "actor.json"
        verify_frozen(anchor)
        recipe = load_recipe(anchor / "plan.json")
        if recipe.charId != c:
            raise ValueError("Wrong anchor character")
        member = LeagueMember(str(file), c, "anchor", 0.55)
        members[f"anchor-{c}"] = member
        members[f"style-{c}"] = replace(
            member,
            role="style",
            temperature=0.88,
            delayTemperature=0.75,
            deck=anchor_deck(args.root, c, recipe.seed),
        )
    key = f"history-{generation:02}"
    members[key] = LeagueMember(str(source / "actor.json"), 5, "history", 0.55)
    for path in args.tactic:
        add_tactic(members, path)
    counters = args.counters or []
    if not counters and args.counter_count:
        eligible = eligible_counters(args.root, args.characters, args.experimental_bc)
        counters = select_counters(previous, eligible, args.counter_count)
    if not set(counters) <= set(args.characters):
        raise ValueError("Missing selected counter anchor")
    if args.counters_only and not counters and not args.mirror_counter:
        raise ValueError("No eligible counter selected")
    if args.counter_count and not args.counters and len(counters) < args.counter_count:
        print(
            f"Only {len(counters)} eligible BC starters. See anchors/c*/bc_health.json", flush=True
        )
    seed = args.seed + generation * 100
    trials: dict[str, dict[str, Any]] = {}
    candidates = [(str(c), c, args.root / "anchors" / f"c{c}", seed + c) for c in counters]
    if args.mirror_counter:
        candidates.append(("mirror", 5, source, seed + 25))
    for label, c, initial, trial_seed in candidates:
        rival = folder / f"counter-{label}"
        plan = online(args, initial, {key: members[key]}, False, trial_seed)
        train_stage(plan, rival, args.quiet)
        results = read(rival / "league.json")["results"][key]
        # 针对策略至少要实际击败过一次目标。全败和只有截断的候选保留审计记录。
        trials[label] = {"charId": c, "accepted": results["win"] > 0, **results}
        if not trials[label]["accepted"]:
            continue
        members[f"exploiter-{generation:02}-{label}"] = LeagueMember(
            str(rival / "actor.json"), c, "exploiter", 0.6
        )
    if args.counters_only:
        return
    plan = online(args, source, members, True, seed + 30)
    pool = {
        "generation": generation,
        "members": asdict(plan)["leagueMembers"],
        "weights": plan.opponentMix,
        "digests": {k: digest(Path(m.path)) for k, m in members.items()},
        "counters": counters,
        "trials": trials,
    }
    if (folder / "pool.json").exists() and read(folder / "pool.json") != pool:
        raise ValueError("Generation already contains a different pool")
    write(folder / "pool.json", pool)
    train_stage(plan, folder / "main", args.quiet)


def retain_rounds(plan: Recipe, folder: Path) -> Recipe:
    """从已校验的妖梦 PPO 权重派生实验起点，只改变回合记忆，不继承优化器。"""
    if plan.algorithm != "ppo" or plan.charId != 5 or not plan.recurrentSemantics["resetOnRound"]:
        raise ValueError("Expected a round-resetting Youmu PPO plan")
    model = load_checkpoint(Path(plan.initWeights), semantics=plan.recurrentSemantics)
    if (model.char_id, model.macro_mode) != (plan.charId, plan.macroMode):
        raise ValueError("Main policy identity mismatch")
    semantics = plan.recurrentSemantics.copy()
    semantics["resetOnRound"] = False
    for encoder in (model.encoder, model.critic_encoder):
        if encoder is not None:
            encoder.semantics = semantics
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "retained-init.pt"
    source_hash = digest(Path(plan.initWeights))
    if path.exists():
        import torch

        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved.get("source_sha256") != source_hash
            or saved["recipe"]["recurrentSemantics"] != semantics
            or any(not torch.equal(v, saved["weights"][k]) for k, v in model.state_dict().items())
        ):
            raise ValueError("Changed memory experiment input")
    else:
        save_checkpoint(model, path, algorithm="ppo", source_sha256=source_hash)
    return replace(plan, recurrentSemantics=semantics, initWeights=str(path))


def refit(args: argparse.Namespace) -> None:
    """复用同一轮的起始策略、种子及预算，可插入已复测的脚本，无需重训旧对手。"""
    if not args.previous or not args.out or args.previous.resolve() == args.out.resolve():
        raise ValueError("refit requires --previous and a separate --out")
    plan = load_recipe(args.previous / "main" / "plan.json")
    pool = read(args.previous / "pool.json")
    if not plan.leagueMembers or asdict(plan)["leagueMembers"] != pool["members"]:
        raise ValueError("Expected matching pool and main plan")
    for name, member in plan.leagueMembers.items():
        if digest(Path(member.path)) != pool["digests"][name]:
            raise ValueError(f"Changed opponent: {name}")
    if args.tactic:
        members = plan.leagueMembers.copy()
        for path in args.tactic:
            add_tactic(members, path)
        plan = replace(plan, leagueMembers=members, opponentMix=role_weights(members))
    if args.uniform:
        plan = replace(plan, pfsp=False)
    if args.both_sides:
        plan = replace(plan, leagueBothSides=True)
    if args.retain_rounds:
        plan = retain_rounds(plan, args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(args.previous),
        "sourcePool": digest(args.previous / "pool.json"),
        "initialWeights": digest(Path(plan.initWeights)),
        "digests": {k: digest(Path(v.path)) for k, v in (plan.leagueMembers or {}).items()},
        "pfsp": plan.pfsp,
        "bothSides": plan.leagueBothSides,
        "resetOnRound": plan.recurrentSemantics["resetOnRound"],
    }
    path = args.out / "comparison.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Comparison inputs changed")
    revised = {
        **pool,
        "members": asdict(plan)["leagueMembers"],
        "weights": plan.opponentMix,
        "digests": manifest["digests"],
    }
    refit_pool = args.out / "pool.json"
    if refit_pool.exists() and read(refit_pool) != revised:
        raise ValueError("Comparison pool changed")
    write(path, manifest)
    train_stage(plan, args.out / "main", args.quiet)
    write(refit_pool, revised)


def run_generations(args: argparse.Namespace) -> None:
    """按代依次训练。每代读取前一代实际战绩，重跑相同命令可从冻结阶段继续。"""
    if args.generations == 1:
        evolve(args)
        return
    first = 1 if args.previous is None else int(read(args.previous / "pool.json")["generation"]) + 1
    output = args.out or args.root
    previous = args.previous
    for i in range(args.generations):
        stage = argparse.Namespace(**vars(args))
        stage.out = output / f"gen-{first + i:02}"
        stage.previous = previous
        if i:
            stage.main = None
            stage.tactic = []  # 通过上一代清单继承，避免重复入池。
        print(f"Generation {first + i} -> {stage.out}", flush=True)
        evolve(stage)
        previous = stage.out


def character_ids(value: str) -> list[int]:
    ids = [int(x) for x in value.split(",")]
    if not ids or len(ids) != len(set(ids)) or not all(0 <= x < 20 for x in ids):
        raise argparse.ArgumentTypeError("Expected distinct character IDs 0..19")
    return ids


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("export", "anchors", "evolve", "refit"))
    p.add_argument("--root", type=Path, default=Path("output/league"))
    p.add_argument("--characters", type=character_ids, default=list(range(20)))
    p.add_argument(
        "--enriched",
        action="store_true",
        help="Use additional replay groups when exporting rare skill slots",
    )
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--generations", type=int, default=1, help="Train this many consecutive generations"
    )
    start = p.add_mutually_exclusive_group()
    start.add_argument("--main", type=Path)
    start.add_argument("--previous", type=Path)
    p.add_argument("--counters", type=character_ids)
    p.add_argument(
        "--counter-count",
        type=int,
        default=1,
        choices=(0, 1, 2, 3),
        help="Number of automatic BC responses, zero for script or mirror rounds",
    )
    p.add_argument("--counters-only", action="store_true")
    p.add_argument(
        "--tactic",
        type=Path,
        action="append",
        default=[],
        help="Add a validated frozen .tactic.json to a generation or refit",
    )
    p.add_argument(
        "--mirror-counter",
        action="store_true",
        help="Also train a response from the current main policy",
    )
    p.add_argument(
        "--experimental-bc",
        action="store_true",
        help="Allow exploratory PPO from BC that missed an existing gate",
    )
    p.add_argument("--uniform", action="store_true", help="Use fixed role weights without PFSP")
    p.add_argument("--both-sides", action="store_true", help="Randomize the learner seat per match")
    p.add_argument(
        "--retain-rounds",
        action="store_true",
        help="On refit, carry the main GRU within each match",
    )
    p.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    p.add_argument("--planner", choices=("forecast", "static"), default="forecast")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--bc-updates", type=int, default=400)
    p.add_argument("--main-updates", type=int, default=80)
    p.add_argument("--counter-updates", type=int, default=80)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    if min(args.bc_updates, args.main_updates, args.counter_updates, args.workers, args.envs) < 1:
        p.error("Expected positive budgets")
    if args.quiet:
        args.workers = min(4, args.workers)
    if args.generations < 1 or (
        args.generations != 1 and (args.phase != "evolve" or args.counters_only)
    ):
        p.error("Multiple generations require evolve with a main stage")
    if args.retain_rounds and args.phase != "refit":
        p.error("Use refit --retain-rounds with an existing frozen league")
    if args.tactic and (args.phase not in ("evolve", "refit") or args.counters_only):
        p.error("Use --tactic with evolve or refit and a main training stage")
    if args.phase == "refit":
        refit(args)
    elif args.phase == "export":
        export_anchors(args)
    elif args.phase == "anchors":
        train_anchors(args)
    else:
        run_generations(args)


if __name__ == "__main__":
    main()
