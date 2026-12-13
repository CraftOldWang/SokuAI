# 验证看板能发现训练记录，正确展示模型、指标和运行状态。
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from dashboard.server import discover_runs, live_page
from dashboard.render import render_dashboard


class DashboardTest(unittest.TestCase):
    def test_published_models_and_bc_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            models = root / "model files"
            models.mkdir()
            (models / "youmu_ppo_metrics.json").write_text('{"updates":[]}')
            bc = models / "youmu_bc_metrics.json"
            bc.write_text(
                json.dumps(
                    {
                        "bestEpoch": 2,
                        "bestValMetrics": {"macro_top1": 0.75},
                        "epochs": [{"epoch": 1}, {"epoch": 2}],
                    }
                )
            )
            model = models / "youmu_bc.json"
            model.write_text("{}")
            kwargs = dict(additional_metrics=[bc], published_models=[model], out_dir=root)
            with self.assertRaises(FileNotFoundError):
                render_dashboard("ppo", models, **kwargs)
            model.with_suffix(".bin").write_bytes(b"x")
            doc = render_dashboard("ppo", models, **kwargs)
        self.assertIn('href="model%20files/youmu_bc.bin"', doc)
        changes = json.loads(re.search(r'id="static-runs"[^>]*>(.*?)</script>', doc, re.S)[1])
        self.assertEqual(changes["youmu_bc"]["arch"], "bc_macro")
        self.assertEqual([row["update"] for row in changes["youmu_bc"]["updates"]], [1, 2])
        self.assertIn("75.00%", changes["youmu_bc"]["cards"])

    def test_rollout_timing_and_imbalance_threshold(self):
        """对照两侧阈值，核实新版日志的工作进程及训练耗时均可绘制。"""
        from dashboard.data import read_report

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            values = {
                "rollout.fps": 4800,
                "train.total_fps": 4450,
                "worker.advance_ms": 31,
                "worker.p1_plan_ms": 29,
                "worker.opp_plan_ms": 42,
                "worker.opp_infer_ms": 0,
                "train.cuda_ms": 12,
            }
            with (root / "updates.jsonl").open("w") as f:
                for step, ratio in enumerate((1.5, 1.51), 1):
                    report = dict(
                        schemaVersion=1,
                        algorithm="ppo",
                        step=step,
                        metrics={**values, "rollout.worker_imbalance_ratio": ratio},
                    )
                    print(json.dumps(report), file=f)
            rows = read_report(root)["updates"]
            self.assertEqual([r["pipeline"]["imbalanced"] for r in rows], [False, True])
            script = (Path(__file__).resolve().parents[2] / "dashboard/static/app.js").read_text(
                "utf8"
            )
            script = script.split("const palette =", 1)[1].split("const initial =", 1)[0]
            code = (
                "const palette ="
                + script
                + "\nconst rows="
                + json.dumps(rows)
                + ";console.log(JSON.stringify(pipelineConfigs(rows).flatMap(c=>"
                "c.series.map(line=>valueAt(rows[1],line)))))"
            )
            self.assertEqual(
                json.loads(subprocess.check_output(["node", "-e", code])),
                [4800, 4450, 1.51, 12, 31, 29, 42, 0],
            )

    def test_behavior_charts_support_mixed_records(self):
        rows = [
            {"update": 1},
            {"update": 2, "behavior": {}},
            {
                "update": 3,
                "behavior": {
                    "byOpponent": {
                        "5:normal": {
                            "winRate": 0.5,
                            "maskedEntropyNorm": 0.6,
                            "top2ActionShare": 0.7,
                            "top2Macros": [2, 4],
                        }
                    },
                    "global": {"ppoApproxKl": 0, "bcPriorKl": 0.1, "bcForwardKl": 0.2},
                    "badHabits": {"uncoveredCharged3A": 3, "lowSpiritFlightFrameFrac": 0.01},
                    "macroHealth": {
                        "completedRate": 1,
                        "interruptedRate": 0,
                        "invalidCancelRate": 0,
                    },
                    "rewardShares": {
                        "damageDealt": {"absoluteShare": 1},
                        "block": {"absoluteShare": 0},
                    },
                },
            },
        ]
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            path = models / "youmu_macro_metrics.json"
            path.write_text(json.dumps({"arch": "gru_macro", "updates": rows}))
            page = render_dashboard("macro", models, path)
        self.assertIn("Policy &amp; Behavior Telemetry", page)
        script = page.split("const palette =", 1)[1].split("const initial =", 1)[0]
        output = subprocess.check_output(
            [
                "node",
                "-e",
                "const palette ="
                + script
                + "\nconst rows="
                + json.dumps(rows)
                + ";console.log(JSON.stringify([behaviorConfigs(rows.slice(0, 2)),"
                "behaviorConfigs(rows).flatMap(c=>c.series.map(s=>[s.key, valueAt(rows[2], s), s.macroKey]))]));",
            ],
            text=True,
        )
        legacy, mixed = json.loads(output)
        self.assertEqual(legacy, [])
        values = {key: (value, macro_key) for key, value, macro_key in mixed}
        self.assertEqual(values["behavior.byOpponent.5:normal.top2ActionShare"], (70, "5:normal"))
        self.assertEqual(values["behavior.badHabits.lowSpiritFlightFrameFrac"][0], 1)
        self.assertEqual(values["behavior.global.ppoApproxKl"][0], 0)
        self.assertEqual(values["behavior.macroHealth.interruptedRate"][0], 0)
        self.assertEqual(values["behavior.rewardShares.damageDealt.absoluteShare"][0], 100)
        self.assertNotIn("behavior.rewardShares.block.absoluteShare", values)

    def test_pipeline_charts_support_legacy_rows_and_missing_resources(self):
        pipeline = {
            "pythonBreakdownMs": {"ipcMs": 0},
            "workerBreakdownMs": {"p2NnMs": 12},
            "workerStepTailMs": {"p99": 23},
            "stragglerMs": {"gapMs": 4},
            "inferBatch": {"mean": 9},
            "nodeGc": {"pauseMs": 0.5},
            "resources": {"nodeRssMb": None, "diskWrittenKb": 2},
        }
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            path = models / "youmu_macro_metrics.json"
            js = {"pythonBreakdownMs": {"weightSyncMs": 3}, "workerBreakdownMs": {"p1NnMs": 7}}
            rows = [
                {"update": 1},
                {"update": 2, "pipeline": pipeline},
                {"update": 3, "pipeline": js},
            ]
            path.write_text(json.dumps({"arch": "gru_macro", "updates": rows}))
            page = render_dashboard("macro", models, path)
            self.assertIn("Pipeline Telemetry", page)
            script = page.split("const palette =", 1)[1].split("const initial =", 1)[0]
            result = subprocess.check_output(
                [
                    "node",
                    "-e",
                    "const palette ="
                    + script
                    + "\nconst rows="
                    + json.dumps(rows)
                    + ";console.log(JSON.stringify([pipelineConfigs(rows.slice(0, 1)),"
                    "pipelineConfigs(rows).map(c => [c.title, Object.fromEntries(c.series.map(s => "
                    "[s.key, rows.map(row => valueAt(row, s))]))])]))",
                ],
                text=True,
            )
            legacy, mixed = json.loads(result)
            self.assertEqual(legacy, [])
            charts = dict(mixed)
            self.assertEqual(
                list(charts),
                [
                    "Python Update Phase Breakdown",
                    "Worker Internal Breakdown",
                    "Worker Step Tail Latency",
                    "System Resources",
                ],
            )
            self.assertEqual(
                charts["Python Update Phase Breakdown"]["pipeline.pythonBreakdownMs.ipcMs"],
                [None, 0, None],
            )
            self.assertEqual(
                charts["Python Update Phase Breakdown"]["pipeline.pythonBreakdownMs.weightSyncMs"],
                [None, None, 3],
            )
            self.assertEqual(
                charts["Worker Internal Breakdown"]["pipeline.workerBreakdownMs.p1NnMs"],
                [None, None, 7],
            )
            self.assertEqual(
                charts["Worker Step Tail Latency"]["pipeline.stragglerMs.gapMs"], [None, 4, None]
            )
            self.assertEqual(
                charts["System Resources"],
                {
                    "pipeline.nodeGc.pauseMs": [None, 0.5, None],
                    "pipeline.resources.diskWrittenKb": [None, 2, None],
                },
            )

    def test_live_journal_merges_newer_rows_and_ignores_incomplete_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            path = models / "youmu_macro_metrics.json"
            journal = path.with_suffix(".jsonl")
            prefix = {"update": 1, "fps": 10, "updateSec": 19}
            second = {"update": 2, "fps": 20, "updateSec": 19}
            third = {"update": 3, "fps": 30, "updateSec": 19}
            path.write_text(
                json.dumps({"arch": "gru_macro", "elapsedSeconds": 20, "updates": [prefix]})
            )
            journal.write_text(
                "\n".join(
                    map(json.dumps, [dict(prefix, fps=99), third, dict(second, fps=99), second])
                )
                + '\n{"update":4'
            )

            def render(expected):
                page = render_dashboard("macro", models)
                payload = json.loads(
                    re.search(r'id="chart-data"[^>]*>(.*?)</script>', page, re.S)[1]
                )
                self.assertEqual(payload["updates"], expected)
                self.assertEqual(payload["arch"], "gru_macro")
                ((run, metrics),) = discover_runs(models)
                self.assertEqual(metrics["updates"], expected)
                self.assertEqual(run["latestUpdate"], 3)
                self.assertEqual(run["updatesCount"], 3)
                return run, page

            run, page = render([prefix, second, third])
            self.assertIn("<h2>Total Elapsed Time</h2><strong>58s</strong>", page)
            self.assertEqual(run["mtime"], journal.stat().st_mtime_ns / 1e9)
            path.unlink()
            render([dict(prefix, fps=99), second, third])
            journal.write_bytes(journal.read_bytes().rsplit(b"\n", 1)[0])
            render([dict(prefix, fps=99), second, third])

    def test_ppo_diagnostics_plot_only_available_values(self):
        keys = ("approxKl", "explainedVariance", "gradNorm", "maxGradNorm")
        legacy = {"update": 1}
        constant = {"update": 2, "approxKl": 0, "explainedVariance": None}
        latest = dict(zip(keys, (0.003, -0.25, 0.75, 1.5)), update=3)
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            path = models / "youmu_macro_metrics.json"
            for rows in ([legacy], [legacy, constant], [legacy, constant, latest]):
                with self.subTest(rows=rows):
                    path.write_text(json.dumps({"arch": "gru_macro", "updates": rows}))
                    page = render_dashboard("macro", models, path)
                    script = page.split("const palette =", 1)[1].split("const initial =", 1)[0]
                    result = subprocess.check_output(
                        [
                            "node",
                            "-e",
                            "const palette ="
                            + script
                            + "\nconst rows="
                            + json.dumps(rows)
                            + ";console.log(JSON.stringify(Object.fromEntries(chartConfigs(rows,{},'gru_macro')"
                            ".flatMap(c=>c.series.map(s=>[s.key,rows.map(row=>valueAt(row,s))])))))",
                        ],
                        text=True,
                    )
                    curves = json.loads(result)
                    expected = {
                        key: [row.get(key) for row in rows]
                        for key in keys
                        if any(row.get(key) is not None for row in rows)
                    }
                    self.assertEqual({key: curves[key] for key in keys if key in curves}, expected)
                    self.assertEqual(
                        "<h2>Explained variance</h2>" in page, "explainedVariance" in expected
                    )

    def test_timing_labels_match_on_cards_and_run_overview(self):
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            cases = (
                (
                    "macro",
                    {
                        "arch": "gru_macro",
                        "elapsedSeconds": 3912,
                        "updates": [
                            {"updateSec": 5.6},
                            {"updateSec": 6.0},
                        ],
                    },
                    ("1h 05m 12s", "5.8s/u"),
                ),
                (
                    "legacy",
                    {
                        "updates": [
                            {"updateSec": 350},
                            {"updateSec": 404},
                            {"updateSec": None},
                        ]
                    },
                    ("12m 34s", "377.0s/u"),
                ),
                ("untimed", {"updates": [{}]}, ("—", "—")),
                ("empty", {"updates": []}, ("—", "—")),
                ("elapsed_only", {"elapsedSeconds": 8, "updates": [{}, {}]}, ("8s", "4.0s/u")),
            )
            for tag, metrics, (elapsed, average) in cases:
                with self.subTest(tag=tag):
                    path = models / f"youmu_{tag}_metrics.json"
                    path.write_text(json.dumps(metrics))
                    page = render_dashboard(tag, models, path)
                    self.assertIn(f"<h2>Total Elapsed Time</h2><strong>{elapsed}</strong>", page)
                    self.assertIn(f"<h2>Avg Update Time</h2><strong>{average}</strong>", page)
                    ((run, _),) = discover_runs(models, tag)
                    self.assertEqual((run["elapsedTime"], run["avgUpdateTime"]), (elapsed, average))
            self.assertIn(
                '<th scope="col">总耗时</th><th scope="col">平均每轮耗时</th>', live_page()
            )

    def test_macro_and_legacy_series_use_the_recorded_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            for macro in (True, False):
                arch = "gru_macro" if macro else "gru"
                row = {"update": 1, "rollingWinRate": 0.5, "fps": 300, "ppoUpdateSec": 1}
                if macro:
                    row.update(
                        gameFps=1800,
                        pressureEvents={"guardCrush": 0, "spiritDamage": 400},
                        rollingLuaDifficultyWinRate={"hard": 0.25},
                        rollingComboLimit100Rate=0.2,
                        techCatches=3,
                        cleanPunishes=0,
                        bcForwardKl=0.01,
                        specialistEpisodes=2,
                    )
                path = models / f"youmu_{arch}_metrics.json"
                path.write_text(json.dumps({"arch": arch, "updates": [row]}))
                page = render_dashboard(arch, models, path)
                payload = json.loads(
                    re.search(r'id="chart-data"[^>]*>(.*?)</script>', page, re.S)[1]
                )
                script = page.split("const palette =", 1)[1].split("const initial =", 1)[0]
                result = subprocess.check_output(
                    [
                        "node",
                        "-e",
                        "const palette ="
                        + script
                        + "\nconst d="
                        + json.dumps(payload)
                        + ";console.log(JSON.stringify(chartConfigs(d.updates,d.baseline,d.arch)"
                        ".flatMap(c=>c.series.map(s=>[s.key,valueAt(d.updates[0],s)]))))",
                    ],
                    text=True,
                )
                curves = dict(json.loads(result))
                self.assertEqual(curves["rollingWinRate"], 50)
                self.assertEqual(curves["fps"], 300)
                if macro:
                    self.assertEqual(curves["rollingLuaDifficultyWinRate.hard"], 25)
                    self.assertEqual(curves["rollingComboLimit100Rate"], 20)
                    self.assertEqual(curves["pressureEvents.guardCrush"], 0)
                    self.assertEqual(curves["pressureEvents.spiritDamage"], 400)
                    self.assertEqual(curves["bcForwardKl"], 0.01)
                    self.assertEqual(curves["cleanPunishes"], 0)
                else:
                    self.assertNotIn("techCatches", curves)
            (models / "custom_metrics.json").write_text(
                json.dumps({"arch": "gru_macro", "updates": []})
            )
            (models / "broken_metrics.json").write_text("{")
            self.assertEqual(
                {run["tag"] for run, _ in discover_runs(models)}, {"gru_macro", "gru", "custom"}
            )


def test_unified_dashboard_api_and_export(tmp_path):
    from http.client import HTTPConnection
    from http.server import HTTPServer
    from urllib.parse import quote

    from dashboard.server import make_handler

    run = tmp_path / "实验 A"
    run.mkdir()
    reports = {
        "recipe.snapshot": {"optimizer": "adamw", "label": "</script><b>"},
        "eval": {"wins": 2, "matches": 3},
        "coach": {"profiles": {"main": {"findings": [
            {"key": "idle", "status": "RED", "observation": {"value": 0.5}}
        ]}}},
        "benchmarks": {"combo": 1, "neutral": 2, "pressure": 3, "tech": 4},
    }
    for name, report in reports.items():
        (run / f"{name}.json").write_text(json.dumps(report))
    (run / "updates.jsonl").write_text(json.dumps({
        "schemaVersion": 1, "step": 3, "algorithm": "ppo",
        "metrics": {"loss": 0.25, "reward": 4, "winRate": 0.5},
    }) + '\n{"step":4')
    events = [
        ("observe", "train.cuda_ms", 3), ("observe", "worker.step_ms", 5),
        ("observe", "throughput", 111), ("observe", "train.cuda_ms", 2),
        ("increment", "rollout.frames", 4), ("increment", "rollout.frames", 6),
    ]
    (run / "metrics.jsonl").write_text("".join(
        json.dumps(dict(kind=k, name=n, value=v)) + "\n" for k, n, v in events
    ) + '{"kind":')
    second = tmp_path / "partial"
    second.mkdir()
    (second / "coach-diagnosis.json").write_text('{"score":0}')
    with HTTPServer(("127.0.0.1", 0), make_handler(tmp_path)) as server:
        def get(path, expected=200):
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                client.request("GET", path)
                server.handle_request()
                response = client.getresponse()
                assert response.status == expected
                return response.read().decode()
            finally:
                client.close()

        assert "static/app.js" in get("/")
        assert "function diagnostics" in get("/static/app.js")
        assert "color-scheme" in get("/static/styles.css")
        assert {item["tag"] for item in json.loads(get("/api/runs"))} == {run.name, second.name}
        detail = json.loads(get("/api/runs/" + quote(run.name)))
        partial = json.loads(get("/api/runs/partial"))
        assert partial["coach"] == {"score": 0} and partial["updates"] == []
        get("/api/runs/missing", 404)
        get("/api/runs/..%2Fsecret", 400)
        get("/static/../data.py", 404)

    page = render_dashboard(run.name, tmp_path, additional_metrics=[second])
    assert "static/app.js" not in page and "static/styles.css" not in page
    assert "</script><b>" not in page
    embedded = json.loads(re.search(r'id="chart-data"[^>]*>(.*?)</script>', page, re.S)[1])
    for data in (detail, embedded):
        assert data["recipe"] == reports["recipe.snapshot"]
        assert data["updates"] == [{"update": 3, "loss": 0.25, "reward": 4, "winRate": 0.5}]
        assert data["metrics"]["samples"] == {
            "train.cuda_ms": [3, 2], "worker.step_ms": [5], "throughput": [111]
        }
        assert data["metrics"]["counters"] == {"rollout.frames": 10}
        for key in ("eval", "coach", "benchmarks"):
            assert data[key] == reports[key]
