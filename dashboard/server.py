"""【dashboard/ 独立看板应用】
通过本地 HTTP 服务展示磁盘上的训练进度，供浏览器轮询。
按请求发现运行目录，复用静态渲染器读取报告并生成摘要和评估表。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .render import (
    Record,
    benchmark_table,
    chart_data_json,
    make_page,
    read_json,
    read_metrics,
    summary_cards,
    timing_labels,
    training_timing,
)


RUN_PREFIX = "youmu_"
RUN_SUFFIX = "_metrics.json"
EVAL_PREFIX = "eval_vs_lua_"
BENCHMARK_ORDER = (
    "v0",
    "v01",
    "ppo_v1",
    "ppo_v2",
    "ppo_v2_final",
    "bc_gru_v1",
    "ppo_gru_v1",
    "ppo_gru_v1_final",
)


LIVE_CSS = """
.live-controls { display: grid; gap: 12px; margin-bottom: 14px; }
.refresh-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.run-switcher { min-width: 0; max-height: 240px; }
.run-switcher thead { position: sticky; top: 0; z-index: 1; }
.run-switcher td { white-space: nowrap; }
.live-controls button {
  font: inherit; color: var(--text); background: var(--page); border: 1px solid var(--line);
  border-radius: 8px; padding: 6px 10px; cursor: pointer; overflow-wrap: anywhere;
}
.live-controls button[aria-pressed="true"] { border-color: #64dcf4; background: #172d3c; }
.live-controls button:focus-visible { outline: 2px solid #64dcf4; outline-offset: 2px; }
.live-badge {
  display: inline-flex; align-items: center; gap: 5px; margin-inline-start: 8px;
  color: #8ae8a9; font-size: 11px; font-weight: 700; vertical-align: middle;
}
.live-badge::before {
  content: ""; width: 7px; height: 7px; border-radius: 50%;
  background: currentColor; animation: live-pulse 1.7s infinite;
}
@keyframes live-pulse {
  0%, 100% { box-shadow: 0 0 0 0 #8ae8a955; }
  60% { box-shadow: 0 0 0 5px #8ae8a900; }
}
@media (prefers-reduced-motion: reduce) { .live-badge::before { animation: none; } }
.refresh-status { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
#poll-status::before {
  content: ""; display: inline-block; width: 7px; height: 7px;
  background: #8ae8a9; border-radius: 50%; margin-inline-end: 6px;
}
#poll-status[data-state="paused"]::before { background: var(--muted); }
#poll-status[data-state="error"]::before { background: #fbb979; }
"""


CONTROLS = """
<section class="panel live-controls" lang="zh-CN" aria-label="实验与刷新控制">
  <div class="run-switcher table-wrap" role="region" aria-label="选择实验" tabindex="0">
    <table>
      <thead><tr><th scope="col">实验</th><th scope="col">总耗时</th><th scope="col">平均每轮耗时</th></tr></thead>
      <tbody id="run-switcher"></tbody>
    </table>
  </div>
  <div class="refresh-controls">
    <button type="button" id="toggle-poll">暂停刷新</button>
    <button type="button" id="refresh-now">立即刷新</button>
    <div class="refresh-status muted">
      <span id="poll-status" role="status">正在读取实验</span>
      <span>上次刷新 <time id="last-updated">—</time></span>
    </div>
  </div>
</section>
"""


LIVE_SCRIPT = """
<script>
"use strict";
const switcher = document.getElementById("run-switcher");
const toggle = document.getElementById("toggle-poll");
const pollStatus = document.getElementById("poll-status");
const lastUpdated = document.getElementById("last-updated");
const kpis = document.getElementById("kpis");
const benchmarks = document.getElementById("benchmark-data");
let selected = null;
let previousRuns = [];
let switcherSignature = null;
let shown = null;
let paused = false;
let pending = null;

function setStatus(label, state) {
  if (pollStatus.textContent !== label) pollStatus.textContent = label;
  pollStatus.dataset.state = state;
}

function showRuns(runs) {
  const signature = JSON.stringify([selected, runs.map(run => [run.tag, run.live, run.elapsedTime, run.avgUpdateTime])]);
  if (signature === switcherSignature) return;
  switcherSignature = signature;
  const focused = switcher.contains(document.activeElement) ? document.activeElement.dataset.tag : null;
  switcher.replaceChildren();
  for (const run of runs) {
    const row = element(switcher, "tr");
    const name = element(row, "th");
    name.scope = "row";
    const button = element(name, "button", "", run.tag);
    button.type = "button";
    button.dataset.tag = run.tag;
    button.setAttribute("aria-pressed", String(run.tag === selected));
    if (run.live) element(button, "span", "live-badge", "LIVE");
    element(row, "td", "", run.elapsedTime);
    element(row, "td", "", run.avgUpdateTime);
    button.addEventListener("click", () => {
      if (selected === run.tag) return;
      selected = run.tag;
      showRuns(previousRuns);
      refresh(true);
    });
    if (focused === run.tag) button.focus({preventScroll: true});
  }
}

async function getJson(url, signal) {
  const response = await fetch(url, {cache: "no-store", signal});
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

async function refresh(force = false) {
  if (!force && (paused || pending)) return;
  if (pending) pending.abort();
  const request = new AbortController();
  pending = request;
  try {
    const runs = await getJson("/api/runs", request.signal);
    if (request.signal.aborted) return;
    if (selected === null) selected = runs[0]?.tag ?? null;
    if (selected !== null && !runs.some(run => run.tag === selected)) {
      const former = previousRuns.find(run => run.tag === selected);
      if (former) runs.push({...former, live: false});
    }
    previousRuns = runs;
    showRuns(runs);
    if (selected === null) {
      setStatus("等待 PPO 训练数据", paused ? "paused" : "ready");
      return;
    }

    const run = await getJson("/api/run?tag=" + encodeURIComponent(selected), request.signal);
    if (request.signal.aborted) return;
    const sameRun = shown?.tag === run.tag;
    const baseline = JSON.stringify(run.baseline);
    if (!sameRun || shown.mtime !== run.mtime || shown.baseline !== baseline) {
      document.getElementById("run-subtitle").textContent = "Youmu · " + run.tag;
      kpis.innerHTML = run.cardsHtml;
      renderCharts(run.updates, run.baseline, run.arch, sameRun);
    }
    if (shown?.benchmarkHtml !== run.benchmarkHtml) benchmarks.innerHTML = run.benchmarkHtml;
    shown = {tag: run.tag, mtime: run.mtime, baseline, benchmarkHtml: run.benchmarkHtml};
    const now = new Date();
    lastUpdated.dateTime = now.toISOString();
    lastUpdated.textContent = now.toLocaleTimeString();
    setStatus(paused ? "已暂停自动刷新" : "自动刷新中", paused ? "paused" : "ready");
  } catch (error) {
    if (!request.signal.aborted) {
      setStatus(shown ? "暂时无法刷新，保留上次数据" : "暂时无法读取训练数据", "error");
    }
  } finally {
    if (pending === request) pending = null;
  }
}

toggle.addEventListener("click", () => {
  paused = !paused;
  toggle.textContent = paused ? "恢复刷新" : "暂停刷新";
  if (paused) {
    if (pending) pending.abort();
    setStatus("已暂停自动刷新", "paused");
  } else {
    setStatus("自动刷新中", "ready");
    refresh(true);
  }
});
document.getElementById("refresh-now").addEventListener("click", () => refresh(true));
setInterval(refresh, 2500);
refresh();
</script>
"""


def read_snapshot(path: Path, journal: Path | None = None) -> tuple[Record, float] | None:
    """比对读取前后的文件信息，稳定时交回数据和最新修改时间（秒）。

    跳过符号链接，读写冲突时短暂等待并重试一次，仍无法取得稳定快照则给出 None。
    """
    sources = (path,) if journal is None else (path, journal)

    def signature() -> list[tuple[Path, int, int, int]]:
        """记录现有数据源的文件编号、纳秒修改时间和大小，用于识别追加写入或整体替换。"""
        revisions = []
        for source in sources:
            try:
                stat = source.stat()
            except FileNotFoundError:
                continue
            revisions.append((source, stat.st_ino, stat.st_mtime_ns, stat.st_size))
        return revisions

    for attempt in range(2):
        try:
            if any(source.is_symlink() for source in sources):
                return None
            # 读取前后比对快照和增量日志的文件标识、时间与大小；训练器恰在写入时可重新读取。
            before = signature()
            data = read_json(path) if journal is None else read_metrics(path)
            after = signature()
            if after and before == after:
                return data, max(revision[2] for revision in after) / 1e9
        except (OSError, ValueError):
            pass
        if attempt == 0:
            time.sleep(0.025)
    return None


def discover_runs(models_dir: Path, tag: str | None = None) -> list[tuple[Record, Record]]:
    """扫描指标文件及运行目录，可按 tag 精确筛选。按修改时间从新到旧排列摘要和完整数据，120 秒内更新的标为活跃。"""
    now = time.time()
    runs: list[tuple[Record, Record]] = []
    paths = {
        *models_dir.glob(f"*{RUN_SUFFIX}"),
        *(path.with_suffix(".json") for path in models_dir.glob(f"*{RUN_SUFFIX}l")),
    }
    for filename in ("report.json", "updates.jsonl"):
        paths.update(
            path.parent / "report.json"
            for path in models_dir.glob("*/" + filename)
            if not path.parent.is_symlink()
        )
        if (models_dir / filename).is_file():
            paths.add(models_dir / "report.json")
    for path in paths:
        # Keep the established short tag if a custom run uses the same name.
        if not path.name.startswith(RUN_PREFIX) and models_dir / (RUN_PREFIX + path.name) in paths:
            continue
        name = path.name.removeprefix(RUN_PREFIX).removesuffix(RUN_SUFFIX)
        if path.name == "report.json":
            name = path.parent.name
        if not valid_tag(name) or (tag is not None and name != tag):
            continue
        snapshot = read_snapshot(
            path,
            path.with_name("updates.jsonl")
            if path.name == "report.json"
            else path.with_suffix(".jsonl"),
        )
        if snapshot is None:
            continue
        metrics, mtime = snapshot
        if not isinstance(metrics, dict) or not isinstance(metrics.get("updates"), list):
            continue
        updates = metrics["updates"]
        if not all(isinstance(row, dict) for row in updates):
            continue
        latest = updates[-1] if updates else {}
        elapsed, average, _ = training_timing(metrics)
        elapsed_label, average_label = timing_labels(elapsed, average)
        runs.append(
            (
                {
                    "tag": name,
                    "updatesCount": len(updates),
                    "selectedUpdate": metrics.get("selectedUpdate"),
                    "mtime": mtime,
                    "live": now - mtime < 120,
                    "latestUpdate": latest.get("update"),
                    "rollingWinRate": latest.get("rollingWinRate"),
                    "rollingLuaWinRate": latest.get("rollingLuaWinRate"),
                    "rollingPoolWinRate": latest.get("rollingPoolWinRate"),
                    "fps": latest.get("fps"),
                    "elapsedTime": elapsed_label,
                    "avgUpdateTime": average_label,
                },
                metrics,
            )
        )
    return sorted(runs, key=lambda run: (-run[0]["mtime"], run[0]["tag"]))


def valid_tag(tag: str) -> bool:
    """排除空名称、点目录、路径分隔符、冒号和控制字符，限制查询参数为单个运行名。"""
    return bool(tag) and tag not in (".", "..") and not re.search(r"[/\\:\x00-\x1f\x7f]", tag)


def evaluation_order(name: str) -> tuple[object, ...]:
    """优先按预设基准次序排列，其余名称忽略大小写并按数字大小自然排序。"""
    if name in BENCHMARK_ORDER:
        return (0, BENCHMARK_ORDER.index(name))
    parts = re.split(r"([0-9]+)", name.casefold())
    return (1, tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), name)


def read_evaluations(models_dir: Path) -> dict[str, Record]:
    """读取模型目录中稳定的 Lua 评估快照，按展示顺序组织成名称到结果的映射。"""
    evaluations = {}
    for path in models_dir.glob(f"{EVAL_PREFIX}*.json"):
        snapshot = read_snapshot(path)
        if snapshot is not None and isinstance(snapshot[0], dict):
            name = path.name.removeprefix(EVAL_PREFIX).removesuffix(".json")
            evaluations[name] = snapshot[0]
    return dict(sorted(evaluations.items(), key=lambda item: evaluation_order(item[0])))


def live_page() -> str:
    """将轮询脚本和选择控件填入共享模板，初始曲线留空，等待浏览器请求数据。"""
    return make_page(
        TAG="Live",
        EXTRA_CSS=LIVE_CSS,
        CONTROLS=CONTROLS,
        DATA=chart_data_json({"updates": [], "baseline": {}}),
        EXTRA_SCRIPT=LIVE_SCRIPT,
    )


def make_handler(models_dir: Path) -> type[BaseHTTPRequestHandler]:
    """绑定模型目录并预先编码首页，生成供 HTTP 服务器使用的请求处理类。"""
    page = live_page().encode("utf-8")

    class DashboardHandler(BaseHTTPRequestHandler):
        """处理看板首页、运行列表和单次训练详情的读取请求。"""
        def send_body(self, body: bytes, content_type: str, status: int = 200) -> None:
            """写入状态码、UTF-8 内容类型及字节长度，禁用缓存以便下次轮询拿到最新数据。"""
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data: object, status: int = 200) -> None:
            """保留中文并拒绝非有限数，将数据编码为 UTF-8 JSON 后按指定状态码发送。"""
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_body(body, "application/json", status)

        def do_GET(self) -> None:
            """将根路径、/api/runs 和 /api/run 分发到相应视图，未知路径应答 404。"""
            try:
                url = urlsplit(self.path)
            except ValueError:
                self.send_json({"error": "Invalid URL"}, 400)
                return

            if url.path == "/":
                self.send_body(page, "text/html")
            elif url.path == "/api/runs":
                self.send_json([run for run, _ in discover_runs(models_dir)])
            elif url.path == "/api/run":
                self.send_run(parse_qs(url.query, keep_blank_values=True).get("tag", []))
            else:
                self.send_json({"error": "Not found"}, 404)

        def send_run(self, tags: list[str]) -> None:
            """按唯一合法标签查找训练，合并更新记录、基线和评估表。参数错误应答 400，查无记录应答 404。"""
            if len(tags) != 1 or not valid_tag(tags[0]):
                self.send_json({"error": "Specify one valid tag"}, 400)
                return
            matches = discover_runs(models_dir, tags[0])
            if not matches:
                self.send_json({"error": "Run not found"}, 404)
                return
            run, metrics = matches[0]
            evaluations = read_evaluations(models_dir)
            v01 = evaluations.get("v01", {})
            self.send_json(
                {
                    **run,
                    "updates": metrics["updates"],
                    "arch": metrics.get("arch"),
                    "baseline": {key: v01.get(key) for key in ("avgDmgDealt", "avgDmgTaken")},
                    "evaluations": evaluations,
                    "cardsHtml": summary_cards(metrics),
                    "benchmarkHtml": benchmark_table(evaluations),
                }
            )

    return DashboardHandler


def main() -> None:
    """按命令行配置启动看板服务，默认监听 127.0.0.1 的 8765 端口，按 Ctrl+C 退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--models-dir", type=Path, default=Path("output/ml-models"))
    args = parser.parse_args()

    with ThreadingHTTPServer((args.host, args.port), make_handler(args.models_dir)) as server:
        print(f"training dashboard at http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
