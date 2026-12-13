"""Join the P5 mask and rollout measurements after checking their common sources."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path("output/route2/bench/youmu_static_mask")
GROUPS = {
    "all": "全部",
    "live": "v5.3 镜像",
    "human": "真人训练集",
    "groundNeutral": "地面中立",
    "air": "空中",
    "postContactCancel": "接触后取消",
    "techBeGuard": "受身、结界及防御",
    "tech": "受身可选",
    "borderEscape": "结界可选",
    "guard": "防御中",
    "cards": "有手牌",
    "cardLegal": "可用顶牌",
    "top202": "顶牌 202",
    "top205": "顶牌 205",
    "myonBusy": "半灵忙碌",
}


def pct(x: float) -> str:
    return f"{100 * x:.4f}%"


def read(name: str) -> dict[str, Any]:
    return dict(json.loads((ROOT / name).read_text(encoding="utf8")))


def counts(errors: dict[str, Any]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for name, detail in errors.items():
        totals[name.split("/")[0]] += detail["count"]
    return dict(totals.most_common())


def main() -> None:
    val = read("validation.json")
    bench = read("bench.json")
    assert val["complete"] and all(val["gates"].values())
    for sources in (val["config"]["sha256"], bench["planner_source_sha256"]):
        for path, sha in sources.items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
    t = val["total"]
    calls = val["calls"]
    assert calls and not any(calls.values())
    busy: Counter[str] = Counter()
    for item in val["myon"].values():
        busy.update(item)
    metrics = bench["aggregate"]
    speedup = metrics["static+static"]["rollout_fps"] / metrics["forecast+forecast"]["rollout_fps"]
    union = t["tp"] + t["fp"] + t["fn"]
    summary = {
        "validation": {
            k: val[k]
            for k in (
                "config",
                "complete",
                "gates",
                "total",
                "groups",
                "calls",
                "myon",
                "driftCauses",
                "crossChecks",
            )
        },
        "clone_count": sum(
            n for k, n in calls.items() if "clone" in k.lower() or k.endswith(":copy")
        ),
        "advance_count": sum(
            n for k, n in calls.items() if k.endswith((":advance", ":replayStepper", ".step"))
        ),
        "myon_totals": busy,
        "execution_failures": counts(val["failures"]),
        "label_losses": counts(val["lostLabels"]),
        "benchmark": bench,
        "rollout_ratio": speedup,
    }
    causes = {
        "owner damage": "本体受伤",
        "object collision": "物件碰撞",
        "new spell stop": "新时停",
        "other": "其他",
    }
    detail = val["disagreements"]
    jump_fp = sum(d["count"] for k, d in detail.items() if k.startswith("FP/HIGH_JUMP_"))
    be_delay = sum(d["count"] for k, d in detail.items() if k.startswith("delay/BORDER_ESCAPE_"))
    cfg = bench["configuration"]
    proj = cfg["projection"]
    lines = [
        "# 妖梦静态宏规划验证",
        "",
        (
            f"{t['states']:,} 个决策状态，覆盖全部 {len(val['trainIds'])} 份高 Elo 训练录像和"
            f" {len(val['seeds'])} 局 v5.3 镜像。全静态相对全预测的采样吞吐为 {speedup:.3f} 倍。"
        ),
        "",
        "| 验收项 | 实测 | 分子 / 分母 | 要求 |",
        "|---|---:|---:|---:|",
        "| 观测、掩码、策略、执行器的克隆 / 推进 | 0 / 0 | 全部监测点 | 0 / 0 |",
        f"| 合法集合 Jaccard | {pct(t['jaccard'])} | {t['tp']:,} / {union:,} | ≥98% |",
        f"| 实战执行成功 | {pct(t['execution'])} | {t['committed']:,} / {t['settled']:,} | ≥99.5% |",
        f"| 真人宏及延迟均保留 | {pct(t['retention'])} | {t['retained']:,} / {t['labels']:,} | ≥99.5% |",
        f"| 完整延迟位一致 | {pct(t['delayAgreement'])} | {t['exact']:,} / {union:,} | ≥98% |",
        "",
        "## 场景误差",
        "",
        (
            "分组可以重叠。Jaccard 用合法宏交集之和除以并集之和，延迟一致要求并集中的宏全部延迟位相同。"
            "FP 率分母为预测模式非法的宏数，FN 率分母为预测模式合法的宏数。"
        ),
        "",
        "| 场景 | 状态 | Jaccard | 逐状态均值 | FP | FP 率 | FN | FN 率 | 延迟一致 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in GROUPS.items():
        g = val["groups"][key]
        lines.append(
            f"| {label} | {g['states']:,} | {pct(g['jaccard'])} | {pct(g['meanJaccard'])} | "
            f"{g['fp']:,} | {pct(g['falsePositiveRate'])} | {g['fn']:,} | "
            f"{pct(g['falseNegativeRate'])} | {pct(g['delayAgreement'])} |"
        )
    lines += [
        "",
        (
            f"真人数据按 R4 分组拆分和源文件哈希核对，每份等距抽取至多 {val['config']['perReplay']} 条"
            f"有效且非强制的标签。重放核对动作、帧和回合，使用导出时的预测掩码，并现场复算 "
            f"{val['crossChecks']:,} 个掩码。仅按宏统计，保留率为 {pct(t['macroRetention'])}。"
        ),
        "",
        (
            f"两侧均使用冻结 v5.3，温度 {val['config']['temperature']}。实战选中 {t['chosen']:,} 次，"
            f"预测模式也允许该宏和延迟的比例为 {pct(t['forecastAcceptance'])}。"
            f"执行率按实际提交回执计算，含受击及换回合等未提交失败，采样边界有 {t['pending']} 次未结算。"
            "监测器用真实克隆和推进作阳性对照，预测参照与实际对战推进在监测区间外。"
        ),
        "",
    ]
    lines += [
        (
            f"门槛按总体判定。防御分组误差较大，静态规划按当前防御动画的结束帧安排大跳和结界，"
            f"后续攻击可能重置防御。全部误报中有 {jump_fp:,} 个大跳，双方都允许但延迟不同的"
            f" {t['tp'] - t['exact']:,} 个宏中有 {be_delay:,} 个结界。"
        ),
        "",
    ]
    if (ROOT / "first-pass.json").exists():
        first = read("first-pass.json")
        old = first["total"]
        if (
            first["trainIds"] == val["trainIds"]
            and first["config"]["live"] == val["config"]["live"]
        ):
            summary["first_pass"] = old
            lines += [
                "## 首轮误差与修正",
                "",
                (
                    f"[首轮](first-pass.json)有 {old['fp']:,} 个误报和 {old['fn']:,} 个漏报，"
                    f"执行率 {pct(old['execution'])}。其中 {counts(first['failures'])['hitstun']} 次因受击中断。"
                    "飞行落地时按住 D 会进入硬着陆，空中射击落地也有单独的恢复姿势。"
                    "修正这两处边界后，规划器还会在攻击期间检查当前碰撞框重叠。"
                    "执行器识别射击释放时预期的接触标记变化，保留后续大跳取消。"
                    "以下为相同采样规模下的误差计数。策略选择变化会影响实战状态分布。"
                ),
                "",
                "| 项目 | 首轮 | 本轮 |",
                "|---|---:|---:|",
            ]
            for label, key in [
                ("误报", "fp"),
                ("漏报", "fn"),
                ("未提交", "settled"),
                ("真人标签丢失", "labels"),
            ]:
                adjustment = {"settled": "committed", "labels": "retained"}.get(key, "")
                lines.append(
                    f"| {label} | {old[key] - old.get(adjustment, 0):,} | {t[key] - t.get(adjustment, 0):,} |"
                )
            lines.append("")
    lines += [
        "## 半灵计时",
        "",
        (
            f"对照旧版 myonBusyFrames 的相同帧数为 {busy['equal']:,} / {busy['active']:,}"
            f"（{pct(busy['equal'] / busy['active'])}）。旧版部分序列也使用公式。另抽样复制对局并空输入推进，"
            f"逐帧完全相同 {busy['oracleEqual']:,} / {busy['oracle']:,}，平均绝对误差 "
            f"{busy['oracleAbsoluteError'] / busy['oracle']:.3f} 帧。静态计算使用当前状态和动画数据，"
            "未来的受击、物件碰撞和 KO 可能改变实际归还时间。"
        ),
        "",
        f"独立试走中，未观测到受击、物件碰撞、新时停或 KO 的样本有 {busy['uninterrupted']:,} 个，"
        f"其中 {busy['uninterruptedEqual']:,} 个与静态结果逐帧相同。全部偏差按首先观测到的事件分组为 "
        + "、".join(f"{causes.get(k, k)} {n}" for k, n in val["driftCauses"].items())
        + "。",
        "",
        "| 半灵序列 | 活跃状态 | 与旧版相同 | 独立试走 | 与试走相同 |",
        "|---|---:|---:|---:|---:|",
    ]
    for seq, c in val["myon"].items():
        lines.append(
            f"| {seq} | {c['active']} | {c['equal']} | {c['oracle']} | {c['oracleEqual']} |"
        )
    lines += [
        "",
        "## PPO 采样基准",
        "",
        (
            "4 个 worker，每个 8 个环境，OMP、MKL、OpenBLAS 均为 2。三组依次运行，"
            "每组使用相同种子、对手分配和 R2v2 U400 学习方。四个区块各预热 80 步，再合计计时 16,000 次决策。"
            "按指定决策配比，v5.3、v4.3、U200 自博弈分别占 10%、8%、10%，五名 Generic v3.4 各占 8.4%，"
            "Lua 普通和困难各占 15%。仓库 R2v2 默认配比为 30% / 40% / 30%。"
        ),
        "",
        "| 妖梦双方 + Generic | frames | p1_plan_ms | opp_plan_ms | advance_ms | Rollout FPS | 预计 Total FPS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, row in metrics.items():
        lines.append(
            f"| {mode} | {row['frames']:,.0f} | {row['p1_plan_ms']:.3f} | {row['opp_plan_ms']:.3f} | "
            f"{row['advance_ms']:.3f} | {row['rollout_fps']:.3f} | {row['projected_total_fps']:.3f} |"
        )
    lines += [
        "",
        (
            f"计时列为全部 worker 累计毫秒。Rollout FPS 按采样墙钟时间计算。预计 Total FPS "
            f"使用 R2v2 P2 共 {proj['updates']} 次更新的平均训练开销 "
            f"{proj['train_ms_per_decision']:.6f} ms/决策，计算式为 "
            "`1000 × frames / (rollout_ms + decisions × train_ms_per_decision)`。"
        ),
        "",
        (
            "逐宏 FP/FN、丢失标签、执行失败与计时偏差样例见 [validation.json](validation.json)。"
            "分区间计时、模型及源码哈希见 [bench.json](bench.json)。"
        ),
        "",
    ]
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf8")
    (ROOT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
