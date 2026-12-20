"""Qualify frozen counters on paired full matches, independently of rollout metrics."""

import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from .stages import digest


def admission(
    outcomes: list[str], pairs: int, min_win: float, min_decisive: float
) -> dict[str, Any]:
    if pairs < 1 or len(outcomes) != 2 * pairs or not (0 < min_win <= 1 and 0 < min_decisive <= 1):
        raise ValueError("Invalid evaluation size or threshold")
    counts = Counter(outcomes)
    if counts.keys() - {"win", "loss", "draw", "double-ko", "timeout"}:
        raise ValueError("Unknown evaluation result")
    # All scheduled games count in both denominators. A timeout never improves either rate.
    win = counts["win"] / len(outcomes)
    decisive = (counts["win"] + counts["loss"]) / len(outcomes)
    return dict(
        counts=dict(counts),
        winRate=win,
        decisiveRate=decisive,
        minWinRate=min_win,
        minDecisiveRate=min_decisive,
        accepted=win >= min_win and decisive >= min_decisive,
    )


def evaluate_counter(
    counter: Path,
    target: Path,
    char: int,
    seed: int,
    pairs: int,
    min_win: float,
    min_decisive: float,
    planner: str,
) -> dict[str, Any]:
    actors = [p / "actor.json" for p in (counter, target)]
    hashes = [digest(p) for p in actors]
    command = [
        "node",
        str(Path(__file__).with_name("paired-match.ts")),
        *map(str, actors),
        str(char),
        str(seed),
        str(pairs),
        planner,
    ]
    rows = json.loads(subprocess.check_output(command))
    if hashes != [digest(p) for p in actors]:
        raise ValueError("Frozen actor changed during qualification")
    if [(r["seed"], r["side"]) for r in rows] != [
        (seed + i, side) for i in range(pairs) for side in (0, 1)
    ]:
        raise ValueError("Incomplete paired evaluation")
    return dict(
        admission([r["outcome"] for r in rows], pairs, min_win, min_decisive),
        charId=char,
        counterSha256=hashes[0],
        targetSha256=hashes[1],
        planner=planner,
        matches=rows,
    )
