"""将共用的看板资源和实验数据打包为单个离线页面。"""

from __future__ import annotations

import argparse
import html
import json
import os
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

from .compare import compare_rows
from .data import Record, display_elapsed, load_run, read_json, timing_labels, training_timing

STATIC = Path(__file__).with_name("static")


def display(value: float | None, percent: bool = False) -> str:
    """将指标格式化为六位有效数字或两位小数的百分比，用破折号区分缺失值和零。"""
    if value is None:
        return "—"
    return f"{value:.2%}" if percent else f"{value:,.6g}"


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


def chart_data_json(chart_data: object) -> str:
    """将图表数据编码为 JSON，拒绝非有限数并转义小于号，避免字符串提前结束脚本标签。"""
    # Escape HTML's script boundary even when it appears inside a JSON string.
    return json.dumps(chart_data, allow_nan=False).replace("<", "\\u003c")


def dashboard_run(tag: str, models_dir: Path, metrics_path: Path | None = None) -> Record:
    """把一次训练整理成曲线、摘要卡和评估区块，旧版行为克隆报告用 epoch 作为横轴。"""
    metrics = load_run(metrics_path or resolve_run(models_dir, tag))
    metrics["tag"] = tag
    if "updates" in metrics:
        elapsed, average, _ = training_timing(metrics)
        metrics["elapsedTime"], metrics["avgUpdateTime"] = timing_labels(elapsed, average)
        metrics["elapsedSeconds"], metrics["avgUpdateSeconds"] = elapsed, average
    if "epochs" in metrics and "updates" not in metrics:
        best = metrics["bestValMetrics"]
        cards = [
            ("Epochs", len(metrics["epochs"])),
            ("Selected epoch", metrics["bestEpoch"]),
            ("Validation macro top-1", display(best["macro_top1"], percent=True)),
            ("Total elapsed time", display_elapsed(metrics.get("elapsedSeconds"))),
        ]
        return {
            **metrics,
            "updates": [dict(row, update=row["epoch"]) for row in metrics["epochs"]],
            "arch": "bc_macro",
            "baseline": {},
            "cards": "".join(
                f'<div class="card"><h2>{label}</h2><strong>{value}</strong></div>'
                for label, value in cards
            ),
            "benchmark": '<p class="muted">Behavior cloning validation is shown above.</p>',
        }
    evaluations = metrics.get("evaluations", {})
    return {
        **metrics,
        "baseline": evaluations.get("v01", {}),
        "cards": summary_cards(metrics),
        "benchmark": benchmark_table(evaluations) if evaluations else "",
    }


def resolve_run(root: Path, tag: str) -> Path:
    """按短标签查找目录或旧版指标文件。"""
    from .data import run_paths

    paths = run_paths(root)
    if tag in paths:
        return paths[tag]
    if root in paths.values():
        return root
    raise FileNotFoundError(tag)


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
    primary = metrics_path or resolve_run(models_dir, tag)
    run = dashboard_run(tag, models_dir, primary)
    comparison = compare_rows(primary, tag) if primary.is_dir() else []
    runs: dict[str, Record] = {}
    for path in additional_metrics:
        name = path.stem.removesuffix("_metrics")
        if name == tag or name in runs:
            raise ValueError(f"Duplicate dashboard run: {name}")
        runs[name] = dashboard_run(name, models_dir, path)
        if path.is_dir():
            comparison.extend(compare_rows(path, name))
    controls = ""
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
    page = (STATIC / "index.html").read_text("utf8")
    page = page.replace('<link rel="stylesheet" href="static/styles.css">',
                        "<style>" + (STATIC / "styles.css").read_text("utf8") + "</style>")
    for script in ("compare.js", "app.js"):
        page = page.replace(f'<script src="static/{script}"></script>',
                            "<script>" + (STATIC / script).read_text("utf8") + "</script>")
    if bo3_dir is not None:
        controls += bo3_benchmark(bo3_dir)
    return (page.replace("<!--downloads-->", controls)
                .replace("<!--cards-->", run["cards"])
                .replace("<!--payload-->",
                    f'<script type="application/json" id="compare-data">{chart_data_json({"rows": comparison})}</script>'
                    f'<script type="application/json" id="chart-data">{chart_data_json(run)}</script>'
                    f'<script type="application/json" id="static-runs">{chart_data_json(runs)}</script>'))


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
