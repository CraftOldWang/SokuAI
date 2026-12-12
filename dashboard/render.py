"""【dashboard/ 独立看板应用】
合并训练快照与增量日志，把更新曲线和可选对战评估渲染成独立 HTML。
命令行可导出多次训练供切换，实时服务也复用这里的读取器和页面模板。
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from pathlib import Path
from urllib.parse import quote
from typing import Any
from collections.abc import Sequence

Record = dict[str, Any]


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
        rows[step] = {**values, "update": step}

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
    if latest.is_file() or not journal.is_file():
        ingest(read_json(latest))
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


def display(value: float | None, percent: bool = False) -> str:
    """将指标格式化为六位有效数字或两位小数的百分比，用破折号区分缺失值和零。"""
    if value is None:
        return "—"
    return f"{value:.2%}" if percent else f"{value:,.6g}"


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


def summary_cards(metrics: Record) -> str:
    """用最新一步指标和全程统计生成摘要卡片 HTML，按报告中实际提供的字段选择展示项。"""
    updates = metrics["updates"]
    latest = updates[-1] if updates else {}
    fps = [row["fps"] for row in updates if row.get("fps") is not None]
    elapsed, average, update_total = training_timing(metrics)
    elapsed_label, average_label = timing_labels(elapsed, average)
    cards = [
        ("Total Updates", str(len(updates)), ""),
        ("Total Elapsed Time", elapsed_label, '<span lang="zh-CN">总耗时</span>'),
        ("Avg Update Time", average_label, '<span lang="zh-CN">平均每轮耗时</span>'),
        (
            "Trainer-selected Update",
            display(metrics.get("selectedUpdate")),
            "Selection recorded in training metrics",
        ),
    ]
    if metrics.get("algorithm"):
        cards.append(("Loss", display(latest.get("loss")), metrics["algorithm"].upper()))
    if metrics.get("macroSchema") and all(
        isinstance(metrics.get(k), int) for k in ("selfDim", "envDim")
    ):
        cards.append(
            (
                "Observation schema",
                html.escape(metrics["macroSchema"]),
                f"{int(metrics['selfDim'])} self / {int(metrics['envDim'])} environment",
            )
        )
    rolling_metrics = [
        ("Rolling Win Rate", "rollingWinRate", max, True),
    ]
    for title, key in (
        ("对 Lua AI 胜率", "rollingLuaWinRate"),
        ("对对手池胜率", "rollingPoolWinRate"),
    ):
        if any(row.get(key) is not None for row in updates):
            rolling_metrics.append((title, key, max, True))
    rolling_metrics.extend(
        (
            ("Rolling Avg Damage Dealt", "rollingAvgDmgDealt", max, False),
            ("Rolling Avg Damage Taken", "rollingAvgDmgTaken", min, False),
        )
    )
    for title, key, best, percent in rolling_metrics:
        values = [row[key] for row in updates if row.get(key) is not None]
        cards.append(
            (
                title,
                display(latest.get(key), percent),
                f"Latest · Best {display(best(values, default=None), percent)}",
            )
        )
    macro = metrics.get("arch") == "gru_macro"
    cards.extend(
        (
            ("Final KL vs BC", display(latest.get("kl")), "Last recorded update"),
            (
                "Mean macro steps/s" if macro else "Mean FPS",
                display(sum(fps) / len(fps) if fps else None),
                "Across recorded updates",
            ),
        )
    )
    for label, key in (
        ("Approximate PPO KL", "approxKl"),
        ("Explained variance", "explainedVariance"),
        ("Mean gradient norm", "gradNorm"),
    ):
        if any(row.get(key) is not None for row in updates):
            cards.append((label, display(latest.get(key)), "Last recorded update"))
    if grpo := latest.get("grpo"):
        cards.append(
            (
                "GRPO groups",
                display(grpo.get("groups")),
                f"{grpo['trajectories']} trajectories in the last update",
            )
        )
        cards.append(
            (
                "GRPO mean return",
                display(grpo.get("meanReturn")),
                f"Best {display(grpo.get('bestReturn'))} · Zero variance {display(grpo.get('zeroVarFrac'), True)}",
            )
        )
    if macro:
        frames = sum(row.get("gameFrames", 0) for row in updates)
        cards.append(
            (
                "Game frames/s",
                display(frames / update_total if update_total else None),
                "Engine frames across all environments",
            )
        )
        for difficulty, rate in latest.get("rollingLuaDifficultyWinRate", {}).items():
            count = latest.get("rollingLuaDifficultyEpisodes", {}).get(difficulty, 0)
            cards.append(
                (f"Lua {html.escape(difficulty)}", display(rate, True), f"Last {count} rounds")
            )
    return "\n".join(
        f'<div class="card"><h2>{title}</h2><strong>{value}</strong><small>{detail}</small></div>'
        for title, value, detail in cards
    )


def benchmark_table(evaluations: dict[str, Record]) -> str:
    """按模型分列展示对战胜场、伤害和按键频率，仅在有数据时加入可选指标行。"""
    if not evaluations:
        return '<p class="muted">No arena evaluation files found.</p>'

    def wins(result: Record) -> str:
        """有总场次时并列展示胜场和总场次，否则只格式化胜场数。"""
        count, matches = result.get("wins"), result.get("matches")
        return (
            f"{count} / {matches}" if count is not None and matches is not None else display(count)
        )

    rows = [("Wins", [wins(result) for result in evaluations.values()])]
    for label, key in (
        ("Avg HP · Youmu", "avgP1Hp"),
        ("Avg HP · Lua", "avgP2Hp"),
        ("Avg Damage Dealt", "avgDmgDealt"),
        ("Avg Damage Taken", "avgDmgTaken"),
        ("Distinct Actions", "totalDistinctActions"),
    ):
        rows.append((label, [display(result.get(key)) for result in evaluations.values()]))
    for label, key in (
        ("Avg Net Damage", "avgNetDamage"),
        ("KOs", "koDealt"),
        ("KOs Suffered", "koTaken"),
        ("2C → 623C", "twoCTo623C"),
        ("2C → High Jump", "twoCToJump"),
    ):
        if any(key in result for result in evaluations.values()):
            rows.append((label, [display(result.get(key)) for result in evaluations.values()]))
    for button in ("A", "B", "C", "D", "AB", "BC"):
        rates = [
            display((result.get("btnRates") or {}).get(button), True)
            for result in evaluations.values()
        ]
        rows.append((f"Button {button} Press Rate", rates))

    headings = "".join(f'<th scope="col">{html.escape(tag)}</th>' for tag in evaluations)
    body = "\n".join(
        f'<tr><th scope="row">{label}</th>'
        + "".join(f"<td>{html.escape(value)}</td>" for value in values)
        + "</tr>"
        for label, values in rows
    )
    return (
        '<div class="table-wrap"><table><thead><tr><th scope="col">Metric</th>'
        f"{headings}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def bo3_benchmark(evaluation_dir: Path) -> str:
    """从评估目录的 JSON 中筛选三局两胜记录，按模型与对手整理成对战表格。"""
    results = [read_json(path) for path in sorted(evaluation_dir.glob("*.json"))]
    show_iku_4a = any(
        result.get("mode") == "bo3" and "iku4aStartsPer1kFightingFrames" in result
        for result in results
    )
    rows = []
    for result in results:
        if result.get("mode") != "bo3":
            continue
        model = Path(result["model"]).stem
        opponent = Path(result["opponent"]).stem
        if result["difficulty"]:
            parts = opponent.split("_")
            character = parts[1].capitalize() if len(parts) == 3 and parts[0].isdigit() else "Youmu"
            opponent = f"{character} Lua {result['difficulty']}"
        guards = result["guardsPer1kFightingFrames"][0]
        wins, matches = result["wins"], result["completeMatches"]
        rate = result.get("iku4aStartsPer1kFightingFrames")
        starts = "" if not show_iku_4a else "<td>—</td>" if rate is None else f"<td>{rate:.2f}</td>"
        rows.append(
            f'<tr><th scope="row">{html.escape(model)}</th><td>{html.escape(opponent)}</td>'
            f"<td>{wins}/{matches} ({wins / matches:.0%})</td>"
            f"<td>{result['avgDmgDealt']:,.1f} / {result['avgDmgTaken']:,.1f}</td>"
            f"<td>{guards:.2f}</td>{starts}</tr>"
        )
    if not rows:
        raise ValueError(f"No BO3 results found in {evaluation_dir}")
    header = "<th>Iku 4A starts / 1,000 fighting frames</th>" if show_iku_4a else ""
    return (
        '<section class="panel benchmark"><h2>Rival BO3 benchmark</h2>'
        '<div class="table-wrap"><table><thead><tr><th>Rival checkpoint</th><th>Opponent</th>'
        "<th>Wins</th><th>Mean damage dealt / taken</th><th>Guards / 1,000 fighting frames</th>"
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>"
    )


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TAG@@ · Training dashboard</title>
<style>
:root {
  color-scheme: dark;
  --page: #0b111a; --panel: #111b29; --line: #28364a;
  --text: #eef3fb; --muted: #a7b7cc;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text);
       font: 15px/1.5 system-ui, "Microsoft YaHei", sans-serif; }
main { max-width: 1440px; margin: 0 auto; padding: 36px clamp(16px, 4vw, 52px) 48px; }
h1 { font-size: clamp(28px, 5vw, 44px); line-height: 1.15; margin: 0 0 8px; overflow-wrap: anywhere; }
h2 { font-size: 17px; margin: 0; }
p { margin: 0; }
header { margin-bottom: 24px; }
.muted, small { color: var(--muted); }
.kpis, .charts { display: grid; gap: 14px; margin-bottom: 14px; }
.kpis { grid-template-columns: repeat(auto-fit, minmax(min(100%, 155px), 1fr)); }
.charts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.card, .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px; }
.card h2 { font-size: 13px; color: var(--muted); }
.card strong { display: block; margin-top: 7px; font-size: 25px; font-variant-numeric: tabular-nums; }
.card small { display: block; margin-top: 3px; }
.chart-keys { display: flex; flex-wrap: wrap; gap: 4px 14px; min-height: 28px; margin: 6px 0; }
.chart-key { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; }
.swatch { width: 17px; border-top: 2px solid currentColor; }
.swatch.baseline { border-top-style: dashed; }
.plot { position: relative; }
svg { display: block; width: 100%; height: auto; }
svg:focus-visible { outline: 2px solid #62d9f3; outline-offset: 2px; }
svg text { fill: var(--muted); font-size: 17px; }
.grid-line { stroke: var(--line); }
.cursor-line { stroke: #a7b7cc; stroke-dasharray: 4 4; }
.tooltip { position: absolute; top: 8px; right: 8px; pointer-events: none; z-index: 1;
           padding: 8px 12px; background: var(--page); border: 1px solid var(--line);
           border-radius: 8px; font-size: 12px; font-variant-numeric: tabular-nums; }
.tooltip strong { display: block; }
.benchmark { margin-bottom: 14px; }
.benchmark summary { cursor: pointer; font-weight: 600; }
.benchmark a { color: #64dcf4; }
.benchmark h2, .guide h2 { margin-bottom: 8px; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 8px 12px; border-bottom: 1px solid var(--line); text-align: right; }
thead { background: var(--page); }
th:first-child { text-align: left; }
tbody th { font-weight: 500; }
.guide dl { display: grid; grid-template-columns: max-content 1fr; gap: 7px 16px; margin: 0; }
.guide dt { font-weight: 600; }
.guide dd { margin: 0; color: var(--muted); }
@media (max-width: 900px) { .charts { grid-template-columns: 1fr; } }
@media (max-width: 560px) { .guide dl { display: block; } .guide dd { margin-bottom: 8px; } }
@@EXTRA_CSS@@
</style>
</head>
<body>
<main>
<header>
  <h1>Training dashboard</h1>
  <p id="run-subtitle" class="muted">Youmu · @@TAG@@</p>
</header>
@@CONTROLS@@
@@BO3_BENCHMARK@@
<section id="kpis" class="kpis" aria-label="Training summary">@@CARDS@@</section>
<section id="charts" class="charts" aria-label="Training charts"></section>
<section id="pipeline" aria-labelledby="pipeline-title" hidden>
  <h2 id="pipeline-title">Pipeline Telemetry</h2>
  <div id="pipeline-charts" class="charts"></div>
</section>
<section id="behavior" aria-labelledby="behavior-title" hidden>
  <h2 id="behavior-title">Policy &amp; Behavior Telemetry</h2>
  <div id="behavior-charts" class="charts"></div>
</section>
<section class="panel benchmark">
  <h2>Arena benchmark vs Lua</h2>
  <div id="benchmark-data">@@BENCHMARK@@</div>
</section>
<section class="panel guide" lang="zh-CN">
  <h2>指标说明</h2>
  <dl>
    <dt>总耗时</dt><dd>训练记录中的累计耗时。缺少该字段时，汇总已记录的各轮耗时。</dd>
    <dt>平均每轮耗时</dt><dd>取各轮记录的耗时平均值。没有分轮耗时时，用总耗时除以轮数。</dd>
    <dt>Rolling Win Rate</dt><dd>最近一批已完成回合的胜率。右轴显示平均回合奖励。</dd>
    <dt>Rolling Avg Episode Reward</dt><dd>同一窗口内，每个回合累计奖励的平均值。</dd>
    <dt>Damage Dealt / Taken</dt><dd>同一窗口内平均打出与承受的伤害。虚线是 v01 对 Lua 的评测均值。最佳承伤取最低值。</dd>
    <dt>KL(pi || pi_bc)</dt><dd>当前策略相对初始 BC 策略的 KL 散度。数值越大，两个动作分布差异越大。</dd>
    <dt>Entropy</dt><dd>动作分布的熵，读右轴。数值越高，选择越分散。</dd>
    <dt>Policy Loss</dt><dd>PPO 裁剪目标的负值，用于更新动作策略。</dd>
    <dt>Value Loss</dt><dd>价值网络预测值与回报目标之间的均方误差。</dd>
    <dt>Clip Fraction</dt><dd>新旧策略的动作概率比超出裁剪区间的样本比例，读右轴。</dd>
    <dt>Approximate PPO KL</dt><dd>从采样动作估计当前策略相对采样策略的 KL 散度。</dd>
    <dt>Explained Variance</dt><dd>价值网络对 GAE 回报目标方差的解释比例。目标近乎恒定时留空。</dd>
    <dt>Gradient Norm</dt><dd>梯度裁剪前的全局 L2 范数，按每次更新显示小批次的均值与最大值。</dd>
    <dt>Performance breakdown &amp; FPS</dt><dd>左轴显示每次更新各环节的耗时（秒）。逐帧模型的 FPS 为环境步数/秒；宏模型分别显示宏决策步/秒与游戏帧/秒。</dd>
    <dt>宏版专项指标</dt><dd>Limit 100 按滚动连段回合计算出圈率。破防、抓逃、反击、抓受身与确反按每次更新的次数统计，削灵读右轴的灵力点数。</dd>
    <dt>宏版 KL</dt><dd>KL(BC || policy) 从 BC 动作分布衡量策略偏移，与 KL(pi || pi_bc) 共用左轴。</dd>
    <dt>JS 模拟耗时</dt><dd>每个采样步取各 worker 的平均模拟耗时，再按更新累加。包含环境推进、对手决策和特征提取。</dd>
    <dt>IPC 通信耗时</dt><dd>步进请求到响应的总耗时减去 JS 模拟耗时，最低计为零。JSONL 模式以 Env/IPC 耗时显示两者合计。</dd>
    <dt>推理+GAE耗时</dt><dd>加载观测、运行网络、采样和打包动作、计算 GAE 的耗时。</dd>
    <dt>PPO 更新耗时</dt><dd>PPO 优化的耗时，包含损失计算、反向传播和参数更新。</dd>
    <dt>更新、重置与其他耗时</dt><dd>更新耗时涵盖采样、优化和 JS 权重同步。重置耗时统计采样期间已结束环境的重置。其他耗时为扣除已记录阶段后的剩余时间。</dd>
  </dl>
</section>
</main>
<script type="application/json" id="chart-data">@@DATA@@</script>
<script>
"use strict";
const charts = document.getElementById("charts");
const pipelineCharts = document.getElementById("pipeline-charts");
const behaviorCharts = document.getElementById("behavior-charts");
const palette = ["#64dcf4", "#fbb979", "#c5a7ff", "#8ae8a9", "#f47c9e", "#f5e38d", "#82a6fc", "#e0e5ed", "#ffa87e", "#83bd97"];
const axes = {left: 98, right: 606, top: 38, bottom: 238};

function series(key, label, color, side = "left", percent = false) {
  return {key, label, color: palette[color] ?? `hsl(${color * 137.5 % 360} 82% 70%)`, side, percent};
}

function chartConfigs(updates, baseline, arch) {
  if (updates.some(row => Number.isFinite(row.loss))) return [
    {title: "Training loss", left: "Loss", xLabel: "Update",
     series: [series("loss", "Loss", 0)]},
  ];
  if (arch === "bc_macro") return [
    {title: "Validation accuracy", left: "Top-1 (%)", leftRange: [0, 100], xLabel: "Epoch",
     series: [series("macro_top1", "Macro", 0, "left", true), series("attack_macro_top1", "Attack", 1, "left", true),
              series("cancel_macro_top1", "Cancel", 2, "left", true), series("cancel_delay_top1", "Cancel delay", 3, "left", true)]},
    {title: "Behavior cloning loss", left: "Loss", floor: 0, xLabel: "Epoch",
     series: [series("train_loss", "Train", 0), series("val_loss", "Validation", 1)]},
  ];
  const macro = arch === "gru_macro";
  const configs = [
    {
      title: "Rolling win rate & episode reward",
      left: "Win rate (%)", right: "Episode reward", leftRange: [0, 100],
      series: [
        series("rollingWinRate", "Win rate", 0, "left", true),
        ...[
          series("rollingLuaWinRate", "对 Lua AI 胜率", 2, "left", true),
          series("rollingPoolWinRate", "对对手池胜率", 3, "left", true),
        ].filter(line => updates.some(row => Number.isFinite(row[line.key]))),
        series("rollingAvgReward", "Avg episode reward", 1, "right"),
      ],
    },
    {
      title: "Rolling damage",
      left: "Damage", floor: 0,
      series: [
        series("rollingAvgDmgDealt", "Avg damage dealt", 0),
        series("rollingAvgDmgTaken", "Avg damage taken", 1),
      ],
      baselines: [
        {value: baseline.avgDmgDealt, label: "v01 dealt", color: palette[0]},
        {value: baseline.avgDmgTaken, label: "v01 taken", color: palette[1]},
      ].filter(line => Number.isFinite(line.value)),
    },
    {
      title: "Policy health",
      left: "KL vs BC", right: "Entropy",
      series: [series("kl", "KL(pi || pi_bc)", 0), ...(macro ? [series("bcForwardKl", "KL(BC || policy)", 2)] : []), series("entropy", "Entropy", 1, "right")],
    },
    {
      title: "Optimization health",
      left: "Loss", right: "Clip fraction (%)", rightRange: [0, 100],
      series: [
        series("policyLoss", "Policy loss", 0),
        series("valueLoss", "Value loss", 1),
        series("clipFrac", "Clip fraction", 2, "right", true),
      ],
    },
  ];
  const diagnostics = [
    {title: "Approximate PPO KL", left: "KL", floor: 0, series: [series("approxKl", "Approximate KL", 0)]},
    {title: "Explained variance", left: "Explained variance", series: [series("explainedVariance", "Explained variance", 2)]},
    {title: "Gradient norm before clipping", left: "L2 norm", floor: 0,
     series: [series("gradNorm", "Mean norm", 0), series("maxGradNorm", "Maximum norm", 1)]},
  ];
  for (const config of diagnostics) {
    config.series = config.series.filter(line => updates.some(row => Number.isFinite(row[line.key])));
    if (config.series.length) configs.push(config);
  }
  if (macro || updates.some(row => Number.isFinite(row.rolloutEnvSec) || Number.isFinite(row.ppoUpdateSec))) {
    const envSeries = macro ? [series("rolloutJsSimSec", "Mean worker simulation", 0),
                               series("rolloutEnvSec", "Parent send and receive", 1)]
      : updates.some(row => Number.isFinite(row.rolloutJsSimSec))
      ? [series("rolloutJsSimSec", "JS 模拟耗时", 0), series("rolloutIpcSec", "IPC 通信耗时", 1)]
      : [series("rolloutEnvSec", "Env/IPC 耗时", 1)];
    configs.push({
      title: "Performance breakdown & FPS",
      left: "Time (s / update)", floor: 0, right: "FPS (steps/s)",
      series: [
        ...envSeries,
        series("rolloutInferSec", "推理+GAE耗时", 2),
        series("ppoUpdateSec", "PPO 更新耗时", 3),
        series("fps", macro ? "Macro steps/s" : "FPS", 4, "right"),
        ...(macro ? [series("gameFps", "Game frames/s", 5, "right")] : []),
      ],
    });
  }
  if (updates.some(row => row.rollingLuaDifficultyWinRate)) configs.push({
    title: "Rolling Lua results by difficulty", left: "Win rate (%)", leftRange: [0, 100],
    series: [...new Set(updates.flatMap(row => Object.keys(row.rollingLuaDifficultyWinRate || {})))].map((name, i) =>
      series(`rollingLuaDifficultyWinRate.${name}`, name, i, "left", true)),
  });
  if (macro) configs.push({
    title: "Seven phases of update wall time", left: "Seconds per update", floor: 0,
    series: [["pack", "Pack"], ["inference", "Inference and GAE"], ["send", "IPC send"],
      ["receive", "IPC wait"], ["reset", "Reset dispatch"], ["ppo", "Optimization"], ["other", "Other"]]
      .map(([key, label], i) => series(`timingBreakdown.${key}`, label, i)),
  });
  if (macro) configs.push({
    title: "Combo conversion", left: "Rolling Limit 100 (%)", leftRange: [0, 100],
    series: [series("rollingComboLimit100Rate", "Limit 100", 0, "left", true)],
  }, {
    title: "Pressure events", left: "Events per update", right: "Spirit damage", floor: 0,
    series: [series("pressureEvents.guardCrush", "Guard crush", 0),
      series("pressureEvents.counterHit", "Counter hit", 1), series("pressureEvents.escapeCatch", "Escape catch", 2),
      series("pressureEvents.spiritDamage", "Spirit damage", 3, "right")],
  }, {
    title: "Specialist outcomes", left: "Events per update", floor: 0,
    series: [series("techCatches", "Tech catches", 0), series("cleanPunishes", "Clean punishes", 1)],
  }, {
    title: "Training episodes and warnings", left: "Count per update", floor: 0,
    series: [series("snapshotEpisodes", "Pressure snapshots", 0), series("comboEpisodes", "Combo", 1),
      series("specialistEpisodes", "Specialist", 2), series("luaWarnings", "Lua warnings", 3)],
  });
  if (updates.some(row => row.grpo)) configs.push({
    title: "GRPO snapshot returns", left: "Discounted return",
    series: [series("grpo.meanReturn", "Mean", 0), series("grpo.bestReturn", "Best", 1),
      ...[...new Set(updates.flatMap(row => Object.keys(row.grpo?.perTag || {})))].map((tag, i) =>
        series(`grpo.perTag.${tag}.meanReturn`, tag, i + 2))],
  }, {
    title: "GRPO group variance", left: "Advantage standard deviation", right: "Zero variance (%)",
    series: [series("grpo.advStd", "Advantage standard deviation", 0),
      series("grpo.zeroVarFrac", "Zero variance groups", 1, "right", true)],
  });
  if (!updates.length) return configs;
  return configs.map(config => ({...config,
    series: config.series.filter(line => updates.some(row => valueAt(row, line) !== null)),
  })).filter(config => config.series.length);
}

function svgNode(parent, name, attributes, label) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (label !== undefined) node.textContent = label;
  parent.append(node);
  return node;
}

function element(parent, name, className, label) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (label !== undefined) node.textContent = label;
  parent.append(node);
  return node;
}

function valueAt(row, line) {
  const value = line.key.split(".").reduce((obj, key) => obj?.[key], row);
  return Number.isFinite(value) ? (line.percent ? value * 100 : value) : null;
}

function domain(values, floor) {
  if (!values.length) return [0, 1];
  let low = floor ?? Math.min(...values);
  let high = Math.max(...values);
  const padding = high === low ? Math.abs(high) * 0.08 || 0.01 : (high - low) * 0.08;
  if (floor === undefined) low -= padding;
  high += padding;
  return [low, high];
}

function axisLabel(value) {
  return String(Number(value.toPrecision(3)));
}

function pipelineConfigs(updates) {
  const lines = (path, fields, start = 0, side = "left") => fields.map(([key, label], i) =>
    series("pipeline." + path + "." + key, label, i + start, side));
  const configs = [
    {title: "Python Update Phase Breakdown", left: "ms per update", floor: 0,
     series: lines("pythonBreakdownMs", [["ipcMs", "IPC"], ["packMs", "Pack observations"],
       ["onlineInferMs", "Online inference"], ["postRolloutMs", "Post rollout"], ["waitWorkerMs", "Wait for workers"],
       ["resetMs", "Reset"], ["ppoUpdateMs", "PPO update"], ["otherMs", "Other"],
       ["weightSyncMs", "Weight sync"], ["rolloutSleepMs", "Rollout sleep"]])},
    {title: "Worker Internal Breakdown", left: "ms per worker per update", floor: 0,
     series: lines("workerBreakdownMs", [["simStepMs", "Simulation"], ["p1MaskMs", "P1 mask"], ["p2MaskMs", "P2 mask"],
       ["p2NnMs", "P2 neural forward"], ["p2OtherMs", "P2 other"], ["obsRewardMs", "Observation and reward"],
       ["workerOtherMs", "Worker other"], ["p1NnMs", "P1 neural inference and sampling"]])},
    {title: "Worker Step Tail Latency", left: "ms", right: "Rows per inference call", floor: 0, series: [
      ...lines("workerStepTailMs", [["p50", "p50"], ["p95", "p95"], ["p99", "p99"], ["max", "Max"]]),
      ...lines("stragglerMs", [["gapMs", "Straggler gap"]], 4),
      ...lines("inferBatch", [["mean", "Mean inference batch"]], 5, "right")
        .filter(line => updates.some(row => valueAt(row, line) > 0)),
    ]},
    {title: "System Resources", left: "MiB", right: "GC pause (ms) / write (KiB)", floor: 0, series: [
      ...lines("resources", [["nodeRssMb", "Node RSS"], ["pythonRssMb", "Python RSS"],
        ["sysAvailRamMb", "Available RAM"], ["cudaReservedMb", "CUDA reserved"]]),
      ...lines("nodeGc", [["pauseMs", "Node GC pause"]], 4, "right"),
      ...lines("resources", [["diskWrittenKb", "Metrics written"]], 5, "right"),
    ]},
  ];
  for (const config of configs) {
    config.series = config.series.filter(line => updates.some(row => valueAt(row, line) !== null));
    if (!config.series.some(line => line.side === "right")) delete config.right;
  }
  return configs.filter(config => config.series.length);
}

function behaviorConfigs(updates) {
  const keys = path => [...new Set(updates.flatMap(row => Object.keys(row.behavior?.[path] ?? {})))].sort();
  const opponents = keys("byOpponent");
  const opponentsChart = (field, title) => ({title, left: "%", leftRange: [0, 100],
    series: opponents.map((key, i) => ({
      ...series(`behavior.byOpponent.${key}.${field}`, key, i, "left", true),
      macroKey: field === "top2ActionShare" ? key : undefined,
    })),
  });
  const habits = (key, label, i, side = "left", percent = false) =>
    series(`behavior.badHabits.${key}`, label, i, side, percent);
  const configs = [
    opponentsChart("winRate", "Per-Opponent Win Rate"),
    opponentsChart("maskedEntropyNorm", "Per-Opponent Masked Entropy"),
    opponentsChart("top2ActionShare", "Per-Opponent Top-2 Action Share"),
    {title: "Live Bad-Habit Guardrails", left: "Count per update", right: "Ratio (%)", floor: 0, series: [
      habits("uncoveredCharged3A", "Uncovered charged 3A", 0),
      habits("spell603_604ChipOnly", "603/604 chip only", 1),
      habits("airJ6cGapCount", "j.6A → j.6C gaps", 2),
      habits("selfGuardCrushCount", "Self guard crush", 3),
      habits("c236ToB236Ratio", "236C as % of 236B starts", 4, "right", true),
      habits("lowSpiritFlightFrameFrac", "Low-spirit flight frames", 5, "right", true),
      habits("airJ6cContacts", "j.6A → j.6C contacts", 6),
      habits("airJ6cGapRate", "j.6A → j.6C gaps per contact", 7, "right", true),
    ]},
    {title: "Macro Execution Health", left: "%", leftRange: [0, 100],
      series: [["completed", "Completed"], ["interrupted", "Interrupted"], ["invalidCancel", "Invalid cancel"]]
        .map(([key, label], i) => series(`behavior.macroHealth.${key}Rate`, label, i, "left", true))},
    {title: "PPO & BC KL", left: "Approximate PPO KL", right: "BC KL", floor: 0, series: [
      series("behavior.global.ppoApproxKl", "PPO", 0),
      series("behavior.global.bcPriorKl", "Policy → BC", 1, "right"),
      series("behavior.global.bcForwardKl", "BC → policy", 2, "right"),
    ]},
    {title: "Reward Component Absolute Shares", left: "%", leftRange: [0, 100],
      series: keys("rewardShares").filter(key => updates.some(row => row.behavior?.rewardShares?.[key]?.absoluteShare > 0))
        .map((key, i) => series(`behavior.rewardShares.${key}.absoluteShare`, key, i, "left", true))},
  ];
  for (const config of configs) {
    config.series = config.series.filter(line => updates.some(row => valueAt(row, line) !== null));
    if (!config.series.some(line => line.side === "right")) delete config.right;
  }
  return configs.filter(config => config.series.length);
}

function drawChart(config, updates, chartIndex, container = charts) {
  const panel = element(container, "article", "panel");
  element(panel, "h2", "", config.title);
  const keys = element(panel, "div", "chart-keys");
  const baselines = config.baselines ?? [];
  for (const line of [...config.series, ...baselines]) {
    const key = element(keys, "span", "chart-key");
    const swatch = element(key, "i", baselines.includes(line) ? "swatch baseline" : "swatch");
    swatch.style.color = line.color;
    key.append(line.label);
  }

  const plot = element(panel, "div", "plot");
  const svg = svgNode(plot, "svg", {
    viewBox: "0 0 704 294", role: "img", "aria-label": config.title + " by " + (config.xLabel || "update").toLowerCase(),
  });
  const {left, right, top, bottom} = axes;
  const first = updates[0]?.update ?? 1;
  const last = updates.at(-1)?.update ?? first;
  const x = update => first === last
    ? (left + right) / 2 : left + (update - first) / (last - first) * (right - left);
  const valuesFor = side => config.series.filter(line => line.side === side)
    .flatMap(line => updates.map(row => valueAt(row, line))).filter(Number.isFinite);
  const ranges = {
    left: config.leftRange ?? domain([...valuesFor("left"), ...baselines.map(line => line.value)], config.floor),
    right: config.rightRange ?? domain(valuesFor("right")),
  };
  const y = (value, side) => {
    const [low, high] = ranges[side];
    return bottom - (value - low) / (high - low) * (bottom - top);
  };

  svgNode(svg, "text", {x: left, y: 22}, config.left);
  if (config.right) svgNode(svg, "text", {x: right, y: 22, "text-anchor": "end"}, config.right);
  for (let i = 0; i <= 4; i++) {
    const tickY = bottom - i / 4 * (bottom - top);
    svgNode(svg, "line", {x1: left, x2: right, y1: tickY, y2: tickY, class: "grid-line"});
    for (const side of config.right ? ["left", "right"] : ["left"]) {
      const [low, high] = ranges[side];
      svgNode(svg, "text", {
        x: side === "left" ? left - 9 : right + 9, y: tickY + 5,
        "text-anchor": side === "left" ? "end" : "start",
      }, axisLabel(low + i / 4 * (high - low)));
    }
  }

  const tickCount = Math.min(5, updates.length);
  for (let i = 0; i < tickCount; i++) {
    const index = tickCount === 1 ? 0 : Math.round(i * (updates.length - 1) / (tickCount - 1));
    const update = updates[index].update;
    svgNode(svg, "text", {x: x(update), y: bottom + 23, "text-anchor": "middle"}, update);
  }
  svgNode(svg, "text", {x: (left + right) / 2, y: 286, "text-anchor": "middle"}, config.xLabel || "Update");

  for (const line of baselines) {
    const height = y(line.value, "left");
    const mark = svgNode(svg, "line", {
      x1: left, x2: right, y1: height, y2: height, stroke: line.color,
      "stroke-width": 2, "stroke-dasharray": "7 6",
    });
    svgNode(mark, "title", {}, line.label + ": " + line.value);
  }
  for (const line of config.series) {
    let path = "";
    let previous = false;
    const points = [];
    for (const row of updates) {
      const value = valueAt(row, line);
      if (value === null) {
        previous = false;
        continue;
      }
      const point = {cx: x(row.update), cy: y(value, line.side)};
      path += (previous ? "L" : "M") + point.cx + " " + point.cy + " ";
      previous = true;
      points.push(point);
    }
    svgNode(svg, "path", {"data-series": line.key, d: path, fill: "none", stroke: line.color, "stroke-width": 2});
    for (const point of points) {
      svgNode(svg, "circle", {...point, fill: line.color, r: 3.5});
    }
  }

  if (!config.series.some(line => updates.some(row => valueAt(row, line) !== null))) {
    svgNode(svg, "text", {
      x: (left + right) / 2, y: (top + bottom) / 2, "text-anchor": "middle",
    }, "No training values recorded for this chart");
  }
  if (!updates.length) return;

  const cursor = svgNode(svg, "line", {
    y1: top, y2: bottom, class: "cursor-line", visibility: "hidden", "pointer-events": "none",
  });
  const tooltip = element(plot, "div", "tooltip");
  tooltip.hidden = true;
  tooltip.id = "tooltip-" + chartIndex;
  tooltip.setAttribute("aria-live", "polite");
  svg.setAttribute("tabindex", "0");
  svg.setAttribute("aria-describedby", tooltip.id);
  let activeIndex = null;

  function show(index) {
    if (activeIndex === index) return;
    activeIndex = index;
    const row = updates[index];
    svg.dataset.activeUpdate = row.update;
    cursor.setAttribute("x1", x(row.update));
    cursor.setAttribute("x2", x(row.update));
    cursor.setAttribute("visibility", "visible");
    tooltip.replaceChildren();
    element(tooltip, "strong", "", (config.xLabel || "Update") + " " + row.update);
    for (const line of config.series) {
      const value = valueAt(row, line);
      let label = "—";
      if (value !== null) {
        label = line.percent ? Number(value.toPrecision(15)) + "%" : String(value);
        const macros = row.behavior?.byOpponent?.[line.macroKey]?.top2Macros;
        if (line.macroKey && macros?.length) label += " (macro IDs " + macros.join(", ") + ")";
      }
      element(tooltip, "div", "", line.label + ": " + label);
    }
    for (const line of baselines) element(tooltip, "div", "", line.label + ": " + line.value);
    tooltip.hidden = false;
  }

  function hide() {
    activeIndex = null;
    delete svg.dataset.activeUpdate;
    cursor.setAttribute("visibility", "hidden");
    tooltip.hidden = true;
  }

  svg.addEventListener("pointermove", event => {
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    if (point.x < left || point.x > right || point.y < top || point.y > bottom) {
      hide();
      return;
    }
    let nearest = 0;
    for (let i = 1; i < updates.length; i++) {
      if (Math.abs(x(updates[i].update) - point.x) < Math.abs(x(updates[nearest].update) - point.x)) {
        nearest = i;
      }
    }
    show(nearest);
  });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => show(updates.length - 1));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", event => {
    if (event.key === "Escape") hide();
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const offset = event.key === "ArrowLeft" ? -1 : 1;
      show(Math.max(0, Math.min(updates.length - 1, (activeIndex ?? updates.length - 1) + offset)));
    }
  });
  return {svg, show, hide};
}

function renderCharts(updates, baseline, arch, preserve = false) {
  const containers = [charts, pipelineCharts, behaviorCharts];
  const previous = preserve ? containers.flatMap(container => [...container.querySelectorAll("svg")]) : [];
  const focused = previous.indexOf(document.activeElement);
  const active = previous.map(svg => svg.dataset.activeUpdate);
  for (const container of containers) container.replaceChildren();
  const normal = chartConfigs(updates, baseline, arch);
  const pipelineRows = updates.filter(row => row.pipeline);
  const pipeline = pipelineConfigs(pipelineRows);
  const behaviorRows = updates.filter(row => row.behavior);
  const behavior = behaviorConfigs(behaviorRows);
  document.getElementById("pipeline").hidden = !pipeline.length;
  document.getElementById("behavior").hidden = !behavior.length;
  const groups = [[normal, updates, charts], [pipeline, pipelineRows, pipelineCharts],
    [behavior, behaviorRows, behaviorCharts]];
  groups.flatMap(([configs, rows, container]) => configs.map(config => ({config, rows, container})))
    .forEach(({config, rows, container}, index) => {
    const chart = drawChart(config, rows, index, container);
    if (!chart) return;
    if (index === focused) chart.svg.focus({preventScroll: true});
    const selected = rows.findIndex(row => String(row.update) === active[index]);
    if (selected >= 0) chart.show(selected);
    else if (index === focused) chart.hide();
  });
}

const initial = JSON.parse(document.getElementById("chart-data").textContent);
renderCharts(initial.updates, initial.baseline, initial.arch);
</script>
@@EXTRA_SCRIPT@@
</body>
</html>
"""


def make_page(**sections: str) -> str:
    """按模板中的占位标记填入具名页面片段，未提供的区域留空。"""
    return "".join(
        sections.get(part, "") if index % 2 else part for index, part in enumerate(PAGE.split("@@"))
    )


def chart_data_json(chart_data: object) -> str:
    """将图表数据编码为 JSON，拒绝非有限数并转义小于号，避免字符串提前结束脚本标签。"""
    # Escape HTML's script boundary even when it appears inside a JSON string.
    return json.dumps(chart_data, allow_nan=False).replace("<", "\\u003c")


def dashboard_run(tag: str, models_dir: Path, metrics_path: Path | None = None) -> Record:
    """把一次训练整理成曲线、摘要卡和评估区块，旧版行为克隆报告用 epoch 作为横轴。"""
    if metrics_path is None and any(
        (models_dir / n).is_file() for n in ("updates.jsonl", "report.json")
    ):
        metrics_path = models_dir
    metrics = read_metrics(
        metrics_path if metrics_path is not None else models_dir / f"youmu_{tag}_metrics.json"
    )
    if "epochs" in metrics and "updates" not in metrics:
        best = metrics["bestValMetrics"]
        cards = [
            ("Epochs", len(metrics["epochs"])),
            ("Selected epoch", metrics["bestEpoch"]),
            ("Validation macro top-1", display(best["macro_top1"], percent=True)),
            ("Total elapsed time", display_elapsed(metrics.get("elapsedSeconds"))),
        ]
        return {
            "updates": [dict(row, update=row["epoch"]) for row in metrics["epochs"]],
            "arch": "bc_macro",
            "baseline": {},
            "cards": "".join(
                f'<div class="card"><h2>{label}</h2><strong>{value}</strong></div>'
                for label, value in cards
            ),
            "benchmark": '<p class="muted">Behavior cloning validation is shown above.</p>',
        }
    evaluations = {}
    for name in dict.fromkeys(("v0", "v01", "ppo_v1")):
        path = models_dir / f"eval_vs_lua_{name}.json"
        if path.is_file():
            evaluations[name] = read_json(path)
    for name in (tag, f"{tag}_final"):
        for candidate in (f"normal_{name}", name):
            path = models_dir / f"eval_vs_lua_{candidate}.json"
            if path.is_file():
                evaluations[candidate] = read_json(path)
                break
    for difficulty in ("human", "hard", "super"):
        name = f"{difficulty}_{tag}"
        path = models_dir / f"eval_vs_lua_{name}.json"
        if path.is_file():
            evaluations[name] = read_json(path)
    if metrics.get("arch") == "gru_macro":
        for difficulty in ("normal", "human", "hard", "super"):
            path = models_dir / f"eval_vs_lua_{difficulty}_ppo_gru_scheme1_final_combat.json"
            if path.is_file():
                evaluations[f"Plan 1 {difficulty}"] = read_json(path)
    baseline = evaluations.get("v01", {})
    return {
        "updates": metrics["updates"],
        "arch": metrics.get("arch"),
        "baseline": {key: baseline.get(key) for key in ("avgDmgDealt", "avgDmgTaken")},
        "cards": summary_cards(metrics),
        "benchmark": benchmark_table(evaluations),
    }


RUN_PICKER_SCRIPT = """
<script>
const runPicker = document.getElementById("static-run-picker");
const runs = JSON.parse(document.getElementById("static-runs").textContent);
runPicker.addEventListener("change", () => {
  const run = runPicker.value ? runs[runPicker.value] : initial;
  document.getElementById("run-subtitle").textContent = runPicker.selectedOptions[0].textContent;
  document.getElementById("kpis").innerHTML = run.cards;
  document.getElementById("benchmark-data").innerHTML = run.benchmark;
  renderCharts(run.updates, run.baseline, run.arch);
});
</script>
"""


def render_dashboard(
    tag: str,
    models_dir: Path,
    metrics_path: Path | None = None,
    bo3_dir: Path | None = None,
    additional_metrics: Sequence[Path] = (),
    published_models: Sequence[Path] = (),
    out_dir: Path | None = None,
) -> str:
    """生成完整 HTML 字符串，可嵌入其他训练供切换，并按 out_dir 计算模型下载链接。

    额外训练名须唯一，发布的每个模型都要有配套的 JSON 和二进制文件。
    """
    run = dashboard_run(tag, models_dir, metrics_path)
    controls, extra_script = "", ""
    if additional_metrics:
        label = (
            f"youmu_{tag}" if metrics_path is None else metrics_path.stem.removesuffix("_metrics")
        )
        runs = {}
        for path in additional_metrics:
            name = path.stem.removesuffix("_metrics")
            if name == label or name in runs:
                raise ValueError(f"Duplicate dashboard run: {name}")
            runs[name] = dashboard_run(name, models_dir, path)
        options = [f'<option value="">{html.escape(label)}</option>']
        options.extend(
            f'<option value="{html.escape(name)}">{html.escape(name)}</option>' for name in runs
        )
        controls = (
            '<p><label>Training run <select id="static-run-picker">'
            + "".join(options)
            + "</select></label></p>"
        )
        extra_script = (
            '<script type="application/json" id="static-runs">'
            + chart_data_json(runs)
            + "</script>"
            + RUN_PICKER_SCRIPT
        )
    if published_models:
        rows = []
        for model in published_models:
            files = [model.with_suffix(suffix) for suffix in (".json", ".bin")]
            links = []
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(path)
                try:
                    href = quote(Path(os.path.relpath(path, out_dir or models_dir)).as_posix())
                except ValueError:  # Windows paths on different drives have no relative URL.
                    href = path.resolve().as_uri()
                links.append(f'<a href="{href}" download>{path.suffix[1:].upper()}</a>')
            rows.append(
                f'<tr><th scope="row">{html.escape(model.stem)}</th><td>{" · ".join(links)}</td></tr>'
            )
        controls += (
            '<details class="panel benchmark"><summary>Published models</summary>'
            '<div class="table-wrap"><table><thead><tr><th>Checkpoint</th><th>Files</th></tr></thead>'
            "<tbody>" + "".join(rows) + "</tbody></table></div></details>"
        )
    return make_page(
        TAG=html.escape(tag),
        CARDS=run["cards"],
        BENCHMARK=run["benchmark"],
        DATA=chart_data_json(run),
        CONTROLS=controls,
        EXTRA_SCRIPT=extra_script,
        BO3_BENCHMARK=bo3_benchmark(bo3_dir) if bo3_dir is not None else "",
    )


def main() -> None:
    """从命令行确定指标来源、标签和输出路径，将独立看板写入 HTML 文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument(
        "--additional-metrics",
        type=Path,
        nargs="+",
        default=(),
        help="Additional runs to include in a standalone dashboard",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--bo3-dir", type=Path, help="Directory of full-match evaluation JSON files"
    )
    parser.add_argument(
        "--published-models",
        type=Path,
        nargs="+",
        default=(),
        help="Checkpoint filenames with matching JSON and binary exports",
    )
    args = parser.parse_args()
    tag = args.tag or (
        args.metrics.stem.removeprefix("youmu_").removesuffix("_metrics")
        if args.metrics is not None
        else "ppo_v1"
    )
    models_dir = args.models_dir or (
        args.metrics.parent if args.metrics is not None else Path("output/ml-models")
    )
    out = args.out if args.out is not None else models_dir / f"{tag}_dashboard.html"
    try:
        document = render_dashboard(
            tag,
            models_dir,
            args.metrics,
            args.bo3_dir,
            args.additional_metrics,
            args.published_models,
            out.parent,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(document, encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
