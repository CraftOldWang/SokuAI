"""Live dashboard integration using the same static bundle as standalone exports."""

import json
import re
import subprocess
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

from dashboard.compare import build_scorecard, compare_row, compare_rows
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
        assert row["gate_version"] == 1 and row["gates_met"] == 6
        assert row["passive_input_gate"]["status"] == "PENDING"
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


def test_live_gate_uses_exact_frame_counts_across_cadences(tmp_path: Path) -> None:
    # The historical scorecard passes the 86% decision gate. The current gate uses frame counts.
    (tmp_path / "scorecard.json").write_text(json.dumps({
        "result": "PASS", "met": 7, "required": 7,
        "gates": {"passiveShare": {"actual": 85, "threshold": 86, "passed": True}},
    }))
    results = {"wins": 2, "matches": 4, "roundWins": 1, "rounds": 10, "damageDealt": 45_000}
    (tmp_path / "eval.json").write_text(json.dumps({"results": {"all": results}}))
    metrics = {
        "offenseInitiation": {"n": 3, "d": 10},
        "multiConversion": {"n": 9, "d": 20},
        "midWhiffs": {"n": 4, "d": 10},
    }

    def read_gate(passive_decisions: int, decisions: int, passive_input: int, free_frames: int) -> dict[str, Any]:
        report = {**metrics, "passiveShare": {"n": passive_decisions, "d": decisions},
                  "passiveInputShare": {"n": passive_input, "d": free_frames, "value": 65}}
        (tmp_path / "coach.json").write_text(json.dumps({"byOpponent": {"all": report}}))
        row = compare_row(tmp_path, "test")
        assert row is not None and row["gate_version"] == 2
        assert row["metrics"]["passive_pct"]["value"] == 100 * passive_decisions / decisions
        assert row["recorded_gate_summary"] == {"version": 1, "status": "PASS", "met": 7, "required": 7}
        scorecard = build_scorecard(results, report)
        assert row["gate_status"] == scorecard["result"] and row["gates_met"] == scorecard["met"]
        assert row["passive_input_gate"]["passed"] is scorecard["gates"]["passiveInputShare"]["passed"]
        return row["passive_input_gate"]

    first = read_gate(9, 10, 65, 100)
    second = read_gate(3, 10, 65, 100)
    assert first == second
    assert (first["status"], first["actual"], first["threshold"], first["exact"]) == ("PASS", 65, 65, "65")
    precise = read_gate(9, 10, 65 * 10**16 + 1, 100 * 10**16)
    assert precise["status"] == "FAIL" and precise["actual"] == 65
    empty = read_gate(9, 10, 0, 0)
    assert empty["actual"] is None and empty["passed"] is None and empty["status"] == "PENDING"


def test_compare_uses_profile_counts_and_preserves_combo_comparison(tmp_path: Path) -> None:
    buckets = {
        "light|corner|ground|ch": {
            "ai": {"n": 4, "censored": 0, "forcedKnockdownRate": 0.5},
            "human": {"n": 8, "censored": 1, "forcedKnockdownRate": 0.75},
            "delta": {"forcedKnockdownRate": -0.25},
        },
        "air|corner|ground|normal": None,
    }
    comparison = {
        "buckets": buckets,
        "coverage": {"totalBuckets": 60, "aiBuckets": 1, "humanBuckets": 2,
                     "sharedBuckets": 1, "humanWeightCovered": 0.8},
        "composite": buckets["light|corner|ground|ch"],
    }
    coach = {"primaryModel": "model", "profiles": {"model": {
        "rawCounts": {"passiveInput": 17, "freeInputFrames": 25},
        "scorecard": {"gateVersion": 2, "gates": {"passiveInputShare": {
            "numerator": 9, "denominator": 25, "actual": 36, "passed": True,
        }}},
        "comboComparison": comparison,
    }}}
    checkpoint = tmp_path / "u100"
    checkpoint.mkdir()
    path = checkpoint / "coach-diagnosis.json"
    path.write_text(json.dumps(coach))
    row, = compare_rows(tmp_path, "model")
    assert row["label"] == "model/u100" and row["combo_comparison"] == comparison
    assert row["passive_input_gate"]["status"] == "FAIL"
    assert row["metrics"]["passive_input_pct"]["value"] == 68

    profile = coach["profiles"]["model"]
    del profile["comboComparison"], profile["rawCounts"]
    profile["comboBuckets"] = {"light|corner|ground|ch": {"n": 3}, "air|corner|ground|normal": None}
    path.write_text(json.dumps(coach))
    row, = compare_rows(tmp_path, "model")
    assert row["passive_input_gate"]["status"] == "PASS"
    assert row["combo_comparison"] == {"buckets": {
        "light|corner|ground|ch": {"ai": {"n": 3}, "human": None, "delta": None},
        "air|corner|ground|normal": None,
    }}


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


def test_combo_tooltip_renders_immediately_on_hover() -> None:
    compare = (STATIC / "compare.js").read_text("utf8")
    app = (STATIC / "app.js").read_text("utf8")
    script = (
        compare[compare.index("const deltaNumber"):compare.index("let comboRows")]
        + compare[compare.index("function comboValue"):compare.index("function renderCombo")]
        + app[app.index("function attachTooltip"):app.index("function rawValueAt")]
        + """
const document = { activeElement: {} };
let tooltipOwner;
let visible;
function showLiveTooltip(_node, lines) { visible = lines; }
function add(parent, tag, label) {
  const events = {};
  const node = { tag, label, children: [], events,
    addEventListener: (name, listener) => { events[name] = listener; } };
  parent.children.push(node);
  return node;
}
function tooltipFor(cell, _row, _key, lines) { attachTooltip(cell, lines); }
const table = { children: [] };
addComboRow(table, {}, 'light|corner|ground|ch', 'Light', {
  ai: { n: 4, forcedKnockdownRate: 0.5, rateIntervals95: { forcedKnockdownRate: [0.15, 0.85] } },
  human: { n: 8, forcedKnockdownRate: 0.75 },
  delta: { forcedKnockdownRate: -0.25 },
});
const row = table.children[0];
const cell = row.children.find((node) => node.label === '50% / 75% / -25 pp');
cell.events.pointerenter({ clientX: 0, clientY: 0 });
console.log(JSON.stringify({ count: row.children[1].label, visible }));
"""
    )
    rendered = json.loads(subprocess.check_output(["node"], input=script.encode()))
    assert rendered["count"] == "4 / 8"
    assert "AI 95% CI 15% – 85%" in rendered["visible"]
    assert "Δ -25 pp" in rendered["visible"]
