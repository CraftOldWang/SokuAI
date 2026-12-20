"""生成 BC 就绪报告，缺少验证分组时明确标记检查失败。"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

from ml.atomic import atomic_output


def write_report(path: Path, report: Mapping[str, object]) -> None:
    """以临时文件替换报告，避免看板读取到半份内容。"""
    with atomic_output(path) as pending:
        pending.write_text(json.dumps(dict(report), allow_nan=False, indent=2) + "\n", "utf8")


def evaluate_health(
    validation: Mapping[str, float] | None,
    min_batch_rows: int,
) -> dict[str, object]:
    """用同一套门槛检查每次验证和最终入选的策略。"""
    metrics = validation or {}
    checks: dict[str, dict[str, object]] = {}

    def check(
        key: str,
        minimum: float,
        *,
        maximum: float | None = None,
        supported: bool = True,
        value: float | None = None,
    ) -> None:
        """缺少样本覆盖或数值无效时，该项判为失败。"""
        measured = metrics.get(key) if value is None else value
        finite = measured is not None and math.isfinite(measured)
        passed = (
            supported
            and measured is not None
            and finite
            and measured >= minimum
            and (maximum is None or measured <= maximum)
        )
        result: dict[str, object] = {
            "passed": passed,
            "value": measured if supported and finite else None,
            "min": minimum,
        }
        if maximum is not None:
            result["max"] = maximum
        if not supported or not finite:
            result["reason"] = "missing validation coverage"
        checks[key] = result

    attacks = metrics.get("val_attack_support", 0) > 0
    check("val_attack_f1", 0.35, supported=attacks)
    check("val_attack_recall", 0.35, supported=attacks)
    # Require useful positive predictions (F1) and at least half the ambiguous
    # decisions timed exactly. Single legal buckets contribute to neither check.
    check(
        "val_optional_nonzero_delay_f1",
        0.15,
        supported=metrics.get("val_optional_nonzero_delay_support", 0) > 0,
    )
    check("val_multi_delay_exact_acc", 0.5, supported=metrics.get("val_multi_delay_support", 0) > 0)
    human = metrics.get("human_projectile_vs_noproj_attack_ratio", 0)
    model = metrics.get("projectile_vs_noproj_attack_ratio", 0)
    check(
        "relative_projectile_vs_noproj_attack_ratio",
        0.5,
        maximum=2.0,
        value=model / human if human > 0 else 0,
        supported=(
            human > 0
            and metrics.get("val_proj_support", 0) >= 20
            and metrics.get("val_noproj_support", 0) >= 20
            and metrics.get("val_noproj_attack_rate", 0) > 0
        ),
    )
    check("min_batch_supervised_rows", 64, value=min_batch_rows)
    passed = all(result["passed"] for result in checks.values())
    return {
        "schemaVersion": 1,
        "passed": passed,
        "gatePassed": passed,
        "checkpointStep": metrics.get("checkpoint_step"),
        "checks": checks,
    }


def write_health(
    run_dir: Path,
    validation: Mapping[str, float] | None,
    min_batch_rows: int,
    *,
    best_gate: Mapping[str, float] | None = None,
    best_f1: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """记录正式检查点的各项结果及两种选优记录。"""
    report = evaluate_health(validation, min_batch_rows)
    report.update(best_gate=best_gate, best_f1=best_f1)
    write_report(run_dir / "bc_health.json", report)
    return report
