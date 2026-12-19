"""【ml/reporting/ 训练报告层】
核对奖励分项，并为每次优化记录算法、步数与指标。
TrainingRun 追加更新日志并替换最新快照，供静态和实时看板读取。
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

from ml.atomic import publish


def assert_reward_accounting(terms: Mapping[str, float], total: float) -> None:
    """用 math.fsum 汇总各奖励项，与 total 的绝对误差须在 1e-9 以内，否则抛出 ValueError。"""
    if not abs(math.fsum(terms.values()) - total) <= 1e-9:
        raise ValueError("Reward accounting mismatch")


class ReportWriter:
    """为一次训练同时维护可回放的 updates.jsonl 和只含最新一步的 report.json。"""

    def __init__(self, run_dir: Path, algorithm: str):
        """创建运行目录并记下算法名，使每条更新都带有来源。"""
        self.run_dir = run_dir
        self.algorithm = algorithm
        run_dir.mkdir(parents=True, exist_ok=True)

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """先追加版本 1 的更新记录，再用临时文件替换最新快照，避免看板读到半份 JSON。"""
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
        publish(tmp, self.run_dir / "report.json")
