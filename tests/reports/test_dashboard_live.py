"""Live dashboard integration using the same static bundle as standalone exports."""

import json
import re
import subprocess
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

from dashboard.data import read_report, run_paths
from dashboard.render import render_dashboard
from dashboard.server import STATIC, make_handler


def test_multi_root_live_comparison(tmp_path: Path) -> None:
    roots = [tmp_path / name / "runs" for name in ("track2", "overnight-2026-12-13")]
    for root in roots:
        (root / "ppo").mkdir(parents=True)
        (root / "ppo" / "updates.jsonl").write_text('{"update":1}\n')
    anchor = roots[1] / "anchor_v5_3_final"
    anchor.mkdir()
    (anchor / "eval.json").write_text('{"results":{"all":{"wins":18,"matches":30}}}')
    assert set(run_paths(roots[0])) == {"ppo"}
    with HTTPServer(("127.0.0.1", 0), make_handler(roots)) as server:
        def get(path: str, status: int = 200) -> Any:
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                client.request("GET", path)
                server.handle_request()
                response = client.getresponse()
                assert response.status == status
                assert response.getheader("Cache-Control") == "no-store"
                data = response.read().decode()
                return json.loads(data) if path.startswith("/api/") else data
            finally:
                client.close()

        assert "static/compare.js" in get("/")
        assert "chartConfigs" in get("/static/app.js")
        assert "/api/compare" in get("/static/compare.js")
        assert {r["tag"] for r in get("/api/runs")} == {
            "track2/ppo", "overnight/ppo", "overnight/anchor_v5_3_final",
        }
        detail = "/api/runs/" + quote("track2/ppo", safe="")
        assert get(detail)["latestUpdate"] == 1
        get("/api/runs/track2%2F..", 400)
        assert get("/api/compare")["rows"][0]["is_anchor"]
        run = roots[0] / "ppo"
        (run / "report.json").write_text('{"step":')
        with (run / "updates.jsonl").open("a") as stream:
            stream.write('{"update":2}\n{"update":')
        checkpoint = run / "u200"
        checkpoint.mkdir()
        (checkpoint / "eval.json").write_text('{"results":')
        assert len(get("/api/compare")["rows"]) == 1
        results = {
            "all": dict(wins=8, matches=30, rounds=73, roundWins=25,
                        fightingFrames=123456, damageDealt=222222, damageTaken=333333),
            "normal": dict(wins=6, matches=10),
            "hard": dict(wins=2, matches=10),
            "neural": dict(wins=0, matches=10),
        }
        (checkpoint / "eval.json").write_text(json.dumps({"results": results}))
        stats = {
            "guard": {"n": 101, "d": 1980},
            "passiveShare": {"n": 107450, "d": 124303},
            "uncancelled623C": {"n": 49, "d": 59},
            "punished623C": {"n": 34, "d": 49},
        }
        (checkpoint / "coach.json").write_text(json.dumps({"byOpponent": {"all": stats}}))
        (checkpoint / "benchmarks.json").write_text('{"all":{"multiConversion":{"n":4,"d":7}}}')
        (checkpoint / "scorecard.json").write_text('{"result":"FAIL","met":6,"required":7}')
        assert get(detail)["latestUpdate"] == 2
        rows = {r["label"]: r for r in get("/api/compare")["rows"]}
        row = rows["track2/ppo/u200"]
        assert row["gate_status"] == "FAIL" and len(row["gates"]) == 7
        metrics = row["metrics"]
        assert [metrics[k]["value"] for k in ("bo3", "normal", "hard", "neural")] == [8, 6, 2, 0]
        assert metrics["round_win_pct"]["value"] == 2500 / 73
        assert metrics["damage_per_1k"]["value"] == 222222000 / 123456
        assert metrics["multi_hit_pct"]["value"] == 400 / 7
        assert metrics["passive_pct"]["value"] == 10745000 / 124303
        assert "101 / (101 + 1,879)" in metrics["guard_pct"]["tooltip"]
        assert "34" in metrics["unsafe_623c"]["tooltip"]
        page = render_dashboard("ppo", roots[0])
        assert "static/compare.js" not in page and "ppo/u200" in page


def test_track2_metrics_and_chart_series(tmp_path: Path) -> None:
    keys = """
        grad_norm_actor_pre_clip grad_norm_critic_pre_clip grad_norm_pre_clip grad_norm_pre_clip_max
        actor_clip_fraction critic_clip_fraction clip_fraction actor_update_norm critic_update_norm
        rollout.fps train.total_fps rollout.worker_imbalance_ratio train.cuda_ms critic_rollout_ms
        update_wall_ms worker.advance_ms worker.opp_infer_ms explained_variance value_loss
        approx_kl kl entropy damage_dealt_per_1k damage_taken_per_1k win_rate
    """.split()
    values = {key: i / 31 for i, key in enumerate(keys)}
    report = dict(schemaVersion=1, algorithm="ppo", step=20, metrics=values)
    (tmp_path / "updates.jsonl").write_text(json.dumps(report))
    row, = read_report(tmp_path)["updates"]
    assert row["updateSec"] == values["update_wall_ms"] / 1000
    assert row["pipeline"]["worker"]["advance_ms"] == values["worker.advance_ms"]
    assert {key: row[key] for key in keys} == values
    source = (STATIC / "app.js").read_text("utf8")
    script = source[source.index("const palette ="):source.index("const initial =")]
    script += "const row=" + json.dumps(row) + """;
    const lines = chartConfigs([row], {}, 'gru_macro', 'ppo').flatMap(c => c.series);
    console.log(JSON.stringify(Object.fromEntries(lines.map(s => [s.key, rawValueAt(row, s)]))));
    """
    plotted = json.loads(subprocess.check_output(["node"], input=script.encode()))
    assert {key: plotted[key] for key in keys} == values


def test_no_native_tooltip_attributes() -> None:
    for name in ("index.html", "compare.js", "app.js"):
        source = (STATIC / name).read_text("utf8")
        assert not re.search(r"""<[^>]*\stitle\s*=|\.title\s*=(?!=)|setAttribute\(['"]title['"]""", source)
