"""读取训练快照、增量日志和同目录的评测报告。"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

Record = dict[str, Any]
Roots = Path | Sequence[Path]


def read_json(path: Path) -> Record:
    """读取可带 BOM 的 UTF-8 JSON 对象，把 NaN 和无穷大常量转成空值供页面展示。"""
    result = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=lambda _: None)

    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def read_report(directory: Path) -> Record:
    """按步号合并 updates.jsonl 和 report.json，同一步以快照为准，允许日志末行尚未写完。"""
    rows: dict[int, Record] = {}
    algorithm: str | None = None

    def ingest(report: object) -> None:
        """校验报告版本、算法一致性和指标有限性，将 step 转为图表使用的 update。"""
        nonlocal algorithm
        if isinstance(report, dict) and "schemaVersion" not in report:
            step = report.get("step", report.get("update"))
            if type(step) is int:
                rows[step] = {**report.get("metrics", report), "update": step}
                return
        if not isinstance(report, dict) or report.get("schemaVersion") != 1:
            raise ValueError("Unsupported training report version")
        step, values = report.get("step"), report.get("metrics")
        if (
            type(step) is not int
            or not isinstance(values, dict)
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values.values())
        ):
            raise ValueError("Invalid training metrics")
        name = report.get("algorithm")
        if name not in ("bc", "ppo", "grpo") or (algorithm and name != algorithm):
            raise ValueError("Invalid training algorithm")
        algorithm = name
        row = {**values, "update": step}
        # 离线摘要卡沿用旧版字段名，曲线保留训练日志的原始键。
        for source, card in (
            ("explained_variance", "explainedVariance"),
            ("approx_kl", "approxKl"),
            ("grad_norm_pre_clip", "gradNorm"),
        ):
            if source in values:
                row[card] = values[source]
        # 统一看板用嵌套路径绘图。旧版训练记录缺少分项时不补零。
        imbalance = values.get("rollout.worker_imbalance_ratio")
        if any(k.startswith(("rollout.", "train.", "worker.")) for k in values):
            row["pipeline"] = {
                "fps": values.get("rollout.fps"),
                "totalFps": values.get("train.total_fps"),
                "imbalance": imbalance,
                "imbalanced": imbalance is not None and imbalance > 1.5,
                "cudaMs": values.get("train.cuda_ms"),
                "worker": {k[7:]: v for k, v in values.items() if k.startswith("worker.")},
            }
        if "update_wall_ms" in values:
            row["updateSec"] = values["update_wall_ms"] / 1000
        elif "rollout_ms" in values and "train_ms" in values:
            row["updateSec"] = (values["rollout_ms"] + values["train_ms"]) / 1000
        rows[step] = row

    journal = directory / "updates.jsonl"
    latest = directory / "report.json"
    if journal.is_file():
        with journal.open("rb") as stream:
            for line in stream:
                try:
                    ingest(json.loads(line))
                except json.JSONDecodeError:
                    if line.endswith(b"\n"):
                        raise
                    break
    if latest.is_file():
        try:
            ingest(read_json(latest))
        except (FileNotFoundError, json.JSONDecodeError):
            if not rows:
                raise
    return {
        "algorithm": algorithm,
        "arch": "bc_macro" if algorithm == "bc" else "gru_macro",
        "updates": [rows[n] for n in sorted(rows)],
    }


def read_metrics(path: Path) -> Record:
    """统一读取运行目录、新版报告或旧版指标文件。旧版按快照最后一步补齐日志并更新耗时。"""
    if path.is_dir():
        return read_report(path)
    if path.name in ("updates.jsonl", "report.json"):
        return read_report(path.parent)
    if path.suffix == ".jsonl":
        path = path.with_suffix(".json")
    journal = path.with_suffix(".jsonl")
    try:
        metrics = read_json(path)
    except FileNotFoundError:
        if not journal.is_file():
            raise
        metrics = {"arch": "gru_macro", "updates": []}
    if not journal.is_file():
        return metrics

    latest = max(
        (
            row["update"]
            for row in metrics["updates"]
            if isinstance(row, dict) and type(row.get("update")) is int
        ),
        default=-math.inf,
    )
    # 以 JSON 快照的最新 update 为界，从 JSONL 补入更晚的记录，按更新号去重排序；遇到正在追加的残缺尾行就停读。
    newer = {}
    try:
        with journal.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line, parse_constant=lambda _: None)
                except ValueError:
                    if not line.endswith(b"\n"):
                        break  # An append may still be in progress.
                    raise
                if (
                    isinstance(row, dict)
                    and type(row.get("update")) is int
                    and row["update"] > latest
                ):
                    newer[row["update"]] = row
    except FileNotFoundError:
        return metrics  # The trainer may reset the journal when resuming.
    if newer:
        rows = [newer[update] for update in sorted(newer)]
        metrics["updates"].extend(rows)
        elapsed = metrics.get("elapsedSeconds")
        if isinstance(elapsed, (float, int)) and math.isfinite(elapsed) and elapsed >= 0:
            _, _, extra = training_timing({"updates": rows})
            metrics["elapsedSeconds"] += extra or 0
    return metrics


def display_elapsed(seconds: float | None) -> str:
    """将秒数四舍五入后拆成时、分、秒，省略不需要的高位单位。"""
    if seconds is None:
        return "—"
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def training_timing(metrics: Record) -> tuple[float | None, float | None, float | None]:
    """依次计算总耗时、平均每步耗时和有效更新耗时之和，单位为秒。缺少总耗时时用更新耗时之和估算。"""
    updates = metrics["updates"]
    durations = [row.get("updateSec") for row in updates]
    durations = [
        value
        for value in durations
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
    ]
    update_total = sum(durations) if durations else None
    elapsed = metrics.get("elapsedSeconds")
    if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        elapsed = update_total
    if durations and update_total is not None:
        average = update_total / len(durations)
    else:
        average = elapsed / len(updates) if elapsed is not None and updates else None
    return elapsed, average, update_total


def timing_labels(elapsed: float | None, average: float | None) -> tuple[str, str]:
    """将总秒数和平均每步秒数排成两条卡片标签，缺失项显示破折号。"""
    return display_elapsed(elapsed), f"{average:.1f}s/u" if average is not None else "—"



REPORTS = {
    "recipe": "recipe.snapshot.json",
    "eval": "eval.json",
    "coach": "coach.json",
    "benchmarks": "benchmarks.json",
    "scorecard": "scorecard.json",
    "validation": "validation.json",
    "bc_health": "bc_health.json",
}
FILES = (*REPORTS.values(), "coach-diagnosis.json", "updates.jsonl", "report.json", "metrics.jsonl")


def regular(path: Path) -> bool:
    """只读取本目录内的普通文件。"""
    return not path.is_symlink() and path.is_file()


def regular_directory(path: Path) -> bool:
    """排除符号链接和 Windows 目录联接。"""
    return path.is_dir() and not path.is_symlink() and not (
        hasattr(path, "is_junction") and path.is_junction()
    )


def checkpoints(directory: Path) -> list[Path]:
    """只收录有评测产物的更新目录。"""
    names = ("eval.json", "coach.json", "coach-diagnosis.json", "scorecard.json", "benchmarks.json")
    return sorted(
        (
            p for p in directory.glob("u[0-9]*")
            if p.name[1:].isdecimal() and regular_directory(p)
            and any(regular(p / name) for name in names)
        ),
        key=lambda p: int(p.name[1:]),
    )


def _root_paths(root: Path) -> dict[str, Path]:
    """发现根目录和直接子目录的实验，兼容旧版独立指标文件。"""
    if not root.is_dir():
        return {}
    paths: dict[str, Path] = {}
    for path in root.glob("*_metrics.json*"):
        if path.suffix in (".json", ".jsonl") and regular(path):
            tag = path.stem.removeprefix("youmu_").removesuffix("_metrics")
            if tag not in paths or path.name.startswith("youmu_"):
                paths[tag] = path.with_suffix(".json")
    direct = any(regular(root / name) for name in FILES)
    for folder in (root, *root.iterdir()):
        if not regular_directory(folder):
            continue
        if direct and folder != root and re.fullmatch(r"u[0-9]+", folder.name):
            continue
        if any(regular(folder / name) for name in FILES) or (folder != root and checkpoints(folder)):
            paths[folder.name] = folder
    return paths


def run_paths(root: Roots) -> dict[str, Path]:
    """多个来源使用父目录简称，重名时按参数顺序编号。"""
    roots = list(dict.fromkeys([root] if isinstance(root, Path) else root))
    if len(roots) == 1:
        return _root_paths(roots[0])
    paths: dict[str, Path] = {}
    used: set[str] = set()
    for directory in roots:
        base = directory.parent if directory.name in {"runs", "models", "ml-models"} else directory
        name = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", base.absolute().name) or "root"
        prefix = name
        suffix = 2
        while prefix in used:
            prefix = f"{name}-{suffix}"
            suffix += 1
        used.add(prefix)
        for tag, path in _root_paths(directory).items():
            paths[f"{prefix}/{tag}"] = path
    return paths


def performance(path: Path) -> Record:
    """按名称汇总增量和独立采样，异步 GPU 样本按到达顺序排列。"""
    samples: dict[str, list[float]] = {}
    counters: dict[str, float] = {}
    if regular(path):
        with path.open("rb") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                name, value = event.get("name"), event.get("value")
                if (
                    not isinstance(name, str)
                    or not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                ):
                    continue
                if event.get("kind") == "increment":
                    counters[name] = counters.get(name, 0) + value
                elif event.get("kind") == "observe":
                    samples.setdefault(name, []).append(value)
    return {"samples": samples, "counters": counters}


def load_run(path: Path, *, summary_only: bool = False) -> Record:
    """装配训练记录和选优报告，兼容旧版 BC 就绪标记。"""
    directory = path if path.is_dir() else path.parent
    modern = path.is_dir() or path.name in FILES
    sources = [directory / name for name in FILES] if modern else [path.with_suffix(ext) for ext in (".json", ".jsonl")]
    if any(source.is_symlink() for source in sources):
        raise ValueError("Linked run file")
    data = read_metrics(directory if modern else path)
    times = [source.stat().st_mtime_ns for source in sources if regular(source)]
    data["mtime"] = (max(times) if times else directory.stat().st_mtime_ns) / 1e9
    if summary_only:
        return data
    if modern:
        data["metrics"] = performance(directory / "metrics.jsonl")
        for key, filename in REPORTS.items():
            source = directory / filename
            if key == "coach" and not regular(source):
                source = directory / "coach-diagnosis.json"
            try:
                data[key] = json.loads(source.read_text("utf-8-sig"), parse_constant=lambda _: None)
            except (OSError, ValueError):
                data[key] = {}
        health = data["bc_health"]
        if isinstance(health, dict) and "passed" in health:
            health.setdefault("gatePassed", health["passed"])
    else:
        evaluations = {}
        for source in directory.glob("eval_vs_lua_*.json"):
            if regular(source):
                try:
                    evaluations[source.stem.removeprefix("eval_vs_lua_")] = read_json(source)
                except (OSError, ValueError):
                    continue
        data["evaluations"] = evaluations
    return data


def discover_runs(root: Roots, tag: str | None = None, *, summary_only: bool = False) -> list[tuple[Record, Record]]:
    """按最近更新时间返回摘要和对应数据，指定名称时只读取该实验。"""
    runs: list[tuple[Record, Record]] = []
    for name, path in run_paths(root).items():
        if tag is not None and name != tag:
            continue
        try:
            data = load_run(path, summary_only=summary_only)
        except (OSError, ValueError):
            continue
        rows = data.get("updates")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            continue
        elapsed, average, _ = training_timing(data)
        total, mean = timing_labels(elapsed, average)
        summary = {
            "tag": name, "mtime": data["mtime"], "live": time.time() - data["mtime"] < 120,
            "updatesCount": len(rows), "latestUpdate": rows[-1].get("update") if rows else None,
            "elapsedTime": total, "avgUpdateTime": mean,
            "elapsedSeconds": elapsed, "avgUpdateSeconds": average,
        }
        runs.append((summary, data))
    return sorted(runs, key=lambda pair: (-pair[0]["mtime"], pair[0]["tag"]))
