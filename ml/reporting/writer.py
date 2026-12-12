import json
import math
from collections.abc import Mapping
from pathlib import Path


def assert_reward_accounting(terms: Mapping[str, float], total: float) -> None:
    if not abs(math.fsum(terms.values()) - total) <= 1e-9:
        raise ValueError("Reward accounting mismatch")


class ReportWriter:
    def __init__(self, run_dir: Path, algorithm: str):
        self.run_dir = run_dir
        self.algorithm = algorithm
        run_dir.mkdir(parents=True, exist_ok=True)

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        line = (
            json.dumps(
                {
                    "schemaVersion": 1,
                    "algorithm": self.algorithm,
                    "step": step,
                    "metrics": dict(metrics),
                },
                allow_nan=False,
            )
            + "\n"
        )
        with (self.run_dir / "updates.jsonl").open("a", encoding="utf8") as out:
            out.write(line)
        tmp = self.run_dir / "report.json.tmp"
        tmp.write_text(line, encoding="utf8")
        tmp.replace(self.run_dir / "report.json")
