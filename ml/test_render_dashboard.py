import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from dashboard_server import discover_runs, live_page
from render_dashboard import render_dashboard


class DashboardTest(unittest.TestCase):
    def test_timing_labels_match_on_cards_and_run_overview(self):
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            cases = (
                ("macro", {"arch": "gru_macro", "elapsedSeconds": 3912, "updates": [
                    {"updateSec": 5.6}, {"updateSec": 6.0},
                ]}, ("1h 05m 12s", "5.8s/u")),
                ("legacy", {"updates": [
                    {"updateSec": 350}, {"updateSec": 404}, {"updateSec": None},
                ]}, ("12m 34s", "377.0s/u")),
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
                    (run, _), = discover_runs(models, tag)
                    self.assertEqual((run["elapsedTime"], run["avgUpdateTime"]), (elapsed, average))
            self.assertIn('<th scope="col">总耗时</th><th scope="col">平均每轮耗时</th>', live_page())

    def test_macro_and_legacy_series_use_the_recorded_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            for macro in (True, False):
                arch = "gru_macro" if macro else "gru"
                row = {"update": 1, "rollingWinRate": 0.5, "fps": 300, "ppoUpdateSec": 1}
                if macro:
                    row.update(gameFps=1800, pressureEvents={"guardCrush": 0, "spiritDamage": 400},
                               rollingLuaDifficultyWinRate={"hard": 0.25}, rollingComboLimit100Rate=0.2,
                               techCatches=3, cleanPunishes=0, bcForwardKl=0.01, specialistEpisodes=2)
                path = models / f"youmu_{arch}_metrics.json"
                path.write_text(json.dumps({"arch": arch, "updates": [row]}))
                page = render_dashboard(arch, models, path)
                payload = json.loads(re.search(r'id="chart-data"[^>]*>(.*?)</script>', page, re.S)[1])
                script = page.split("const palette =", 1)[1].split("const initial =", 1)[0]
                result = subprocess.check_output(["node", "-e", "const palette =" + script +
                    "\nconst d=" + json.dumps(payload) +
                    ";console.log(JSON.stringify(chartConfigs(d.updates,d.baseline,d.arch)"
                    ".flatMap(c=>c.series.map(s=>[s.key,valueAt(d.updates[0],s)]))))"], text=True)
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
            (models / "custom_metrics.json").write_text(json.dumps({"arch": "gru_macro", "updates": []}))
            (models / "broken_metrics.json").write_text("{")
            self.assertEqual({run["tag"] for run, _ in discover_runs(models)}, {"gru_macro", "gru", "custom"})
