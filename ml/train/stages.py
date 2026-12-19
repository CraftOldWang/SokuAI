"""执行一次训练，校验产物，并从已保存的更新继续。"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp
from time import perf_counter, time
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
        and (out / "report.json").read_bytes().strip() == lines[-1].strip()
    ):
        return
    backup = Path(mkdtemp(dir=out, prefix="before-resume-"))
    for name in (
        "updates.jsonl",
        "metrics.jsonl",
        "report.json",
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


def _finalize(out: Path, saved: dict[str, Any]) -> None:
    """末次存档后中断时，重新发布对应模型和验证报告。"""
    from ml.networks.serialization import restore_model

    from .bc.health import write_health, write_report
    from .run import publish_model

    step = saved["step"]
    loss, f1, gate = saved.get("best_loss"), saved.get("best_f1"), saved.get("best_gate")
    best = gate or f1
    publish_model(out, restore_model(saved), step, loss, f1, gate)
    if saved["algorithm"] != "bc":
        return
    if best and best["checkpoint_step"] != step:
        # 之前入选的检查点应当已经完整发布。拒绝冻结错配的模型。
        import torch

        selected = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
        if selected["step"] != best["checkpoint_step"]:
            raise ValueError("Missing selected BC checkpoint")
        publish_model(out, restore_model(selected), selected["step"], None, None, None)
    minimum = saved.get("min_batch_supervised_rows")
    rows = int(best["min_batch_supervised_rows"]) if best else minimum or 0
    write_health(out, best, rows, best_gate=gate, best_f1=f1)
    metrics = read(out / "report.json")["metrics"]
    validation = {
        key: value
        for key, value in metrics.items()
        if (key.startswith("val_") or key == "projectile_vs_noproj_attack_ratio")
        and key not in ("val_gate_passed", "val_selection_score")
    }
    write_report(
        out / "validation.json",
        {
            "schemaVersion": 1,
            "step": step,
            "min_batch_supervised_rows": minimum,
            **validation,
            "best": best,
            "best_loss": loss,
            "best_gate": gate,
            "best_f1": f1,
            "gatePassed": gate is not None,
        },
    )


def train_stage(plan: Recipe, out: Path, quiet: bool) -> None:
    """按相同方案续训，冻结后仅校验并复用。"""
    out.mkdir(parents=True, exist_ok=True)
    config = out / "plan.json"
    marker = out / "frozen.json"
    timing = out / "timing.json"
    log = out / "updates.jsonl"
    checkpoint = out / "checkpoint.pt"
    latest = out / "last.pt" if plan.algorithm == "bc" and (out / "last.pt").exists() else checkpoint
    if config.exists():
        if load_recipe(config) != plan:
            raise ValueError(f"New plan requires a new stage directory: {out}")
    elif any(p.exists() for p in (log, latest, marker, timing, out / "actor.json")):
        raise ValueError(f"Existing run has no stage plan: {out}")
    else:
        write(config, asdict(plan))
    if marker.exists():
        verify_frozen(out)
        return

    step = 0
    if latest.exists():
        import torch

        saved = torch.load(latest, map_location="cpu", weights_only=True)
        step = saved["step"]
        if not 0 <= step <= plan.updates or saved["algorithm"] != plan.algorithm:
            raise ValueError(f"Invalid stage checkpoint: {out}")
    if log.exists() or step:
        align_stage_log(out, step)
    remaining = plan.updates - step
    history = read(timing) if timing.exists() else {}
    previous = history.get("elapsedSeconds", 0.0)
    if "startedAt" in history and step:
        # 进程被强制终止时，以最后一次存档为止，排除停机等待时间。
        previous += max(0.0, latest.stat().st_mtime - history["startedAt"])
    elif not history and step:
        previous = stage_cost(out, 0, step, 0)["updateSeconds"]
    write(timing, {"elapsedSeconds": previous, "startedAt": time()})
    started = perf_counter()
    try:
        if remaining:
            command = [
                sys.executable, "-m", "ml.train.cli", "--recipe", str(config), "--out", str(out)
            ]
            if quiet:
                command.extend(["--quiet", "--torch-threads", "1"])
            if step:
                command.extend(["--resume", str(latest), "--override", f"updates={remaining}"])
                if plan.algorithm == "bc" and saved.get("best_validation"):
                    # 入选模型可能在 last.pt 写完后、复制到正式检查点前中断。
                    _finalize(out, saved)
                del saved
            subprocess.run(command, check=True)
        else:
            _finalize(out, saved)
    finally:
        segment = perf_counter() - started
        elapsed = previous + segment
        write(timing, {"elapsedSeconds": elapsed, "segmentElapsedSeconds": segment})
    if read(out / "report.json")["step"] != plan.updates:
        raise ValueError("Incomplete stage")
    cost = stage_cost(out, step, plan.updates, segment)
    cost["segmentElapsedSeconds"] = segment
    cost["cumulativeElapsedSeconds"] = elapsed
    write(
        marker,
        {
            "actor": digest(out / "actor.json"),
            "checkpoint": digest(checkpoint),
            "steps": plan.updates,
            "cost": cost,
            "totalCost": stage_cost(out, 0, plan.updates, elapsed),
        },
    )
