"""执行一次训练，校验产物，并从已保存的更新继续。联盟和独立实验共用。"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

from ml.atomic import publish

from .recipes import Recipe, load_recipe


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
