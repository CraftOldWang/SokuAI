"""按对手版本、席位和种子对齐完整的三局两胜比赛，分别统计首局、后续小局与逆转。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

Key = tuple[str, int, str | None, int, int]
Jobs = dict[Key, dict[str, Any]]


def complete(report: dict[str, Any]) -> Jobs:
    jobs: Jobs = {}
    seen: set[Key] = set()
    for job in report["jobs"]:
        key = (job["rival"], job["charId"], job["actorSha"], job["randomSeed"], job["side"])
        if key in seen or job["settings"] != report["settings"] or key[-1] not in (0, 1):
            raise ValueError("Repeated match or inconsistent settings")
        seen.add(key)
        if job["outcome"] == "truncated":
            continue
        if job["stop"] != "match-complete" or len(job["rounds"]) not in (2, 3):
            raise ValueError("Incomplete scored match")
        score = [0, 0]
        for row in job["rounds"]:
            a, b = score
            score = row["score"]
            if (
                not row["ko"]
                or max(a, b) >= 2
                or score not in ([a + 1, b], [a, b + 1], [a + 1, b + 1])
            ):
                raise ValueError("Invalid round progression")
        expected = "draw" if score[0] == score[1] else "win" if score[0] > score[1] else "loss"
        if max(score) != 2 or job["outcome"] != expected:
            raise ValueError("Inconsistent match outcome")
        jobs[key] = job
    return jobs


def summarize(jobs: Jobs, keys: list[Key], reference: Jobs) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    rivals: dict[str, Counter[str]] = {}
    cases: dict[str, list[Key]] = {"gains": [], "regressions": []}
    for key in keys:
        row = jobs[key]
        win = row["outcome"] == "win"
        if win != (reference[key]["outcome"] == "win"):
            cases["gains" if win else "regressions"].append(key)
        group = rivals.setdefault(key[0], Counter())
        group.update({"games": 1, "wins": int(win)})
        counts.update(row["stats"])
        counts.update({"games": 1, "wins": int(win)})
        if row["outcome"] == "draw":
            counts["draws"] += 1
            group["draws"] += 1
        previous = [0, 0]
        for i, r in enumerate(row["rounds"]):
            stage = "late" if i else "first"
            counts[stage + "Rounds"] += 1
            # 双方同时倒地时双方可能各得一分，不能把这小局记为主策略获胜。
            if all(a > b for a, b in zip(r["score"], previous, strict=True)):
                counts[stage + "Draws"] += 1
            else:
                counts[stage + "Wins"] += r["score"][0] - previous[0]
            counts["net"] += r["net"]
            counts["frames"] += r["frames"]
            previous = r["score"]
        if row["rounds"][0]["score"] == [0, 1]:
            counts["firstLoss"] += 1
            counts["comeback"] += int(win)
    return {
        "counts": dict(counts),
        "netPerK": round(1000 * counts["net"] / max(1, counts["frames"]), 3),
        "rivals": rivals,
        **cases,
    }


def compare(paths: list[Path]) -> dict[str, Any]:
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected distinct evaluation directories")
    reports = [json.loads((p / "results.json").read_text(encoding="utf8")) for p in paths]
    for field in ("schemaVersion", "panelSha", "games", "seed", "temp"):
        if len({report["settings"][field] for report in reports}) != 1:
            raise ValueError("Mismatched " + field)
    jobs = [complete(report) for report in reports]
    shared = set.intersection(*(set(j) for j in jobs))
    # 同一个种子必须两边都有结果，避免有一边失败时只保留另一边。
    keys = sorted(k for k in shared if (*k[:-1], 1 - k[-1]) in shared)
    if not keys:
        raise ValueError("No completed seat pairs in common")
    return {
        str(path): {
            "settings": report["settings"],
            "invalid": report["invalid"],
            "cutoffs": len(report["jobs"]) - len(task),
            "omittedComplete": len(task) - len(keys),
            **summarize(task, keys, jobs[0]),
        }
        for path, report, task in zip(paths, reports, jobs, strict=True)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compare(args.paths)
    if args.out:
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )
    for path, summary in result.items():
        c = summary["counts"]
        print(
            f"{path} {c['wins']}/{c['games']} | first {c.get('firstWins', 0)}/{c['firstRounds']} "
            f"| later {c.get('lateWins', 0)}/{c['lateRounds']} | comeback {c.get('comeback', 0)}/{c.get('firstLoss', 0)} "
            f"| gained {len(summary['gains'])}, lost {len(summary['regressions'])} "
            f"| invalid {len(summary['invalid'])}, cutoff {summary['cutoffs']}, unpaired {summary['omittedComplete']}"
        )
