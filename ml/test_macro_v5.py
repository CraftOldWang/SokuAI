import importlib.util
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from render_dashboard import render_dashboard
from train_bc_macro import MACRO_V5_SCHEMA, ROOT


def run(*args):
    result = subprocess.run(list(map(str, args)), cwd=ROOT, capture_output=True, timeout=180)
    assert result.returncode == 0, (result.stdout + result.stderr).decode("utf-8", errors="replace")


def parity(label, measurements):
    errors = [measurements[k] for k in ("macroMaxAbsDiff", "delayMaxAbsDiff")]
    assert measurements["steps"] > 1 and max(errors) <= 1e-5
    print(f"{label}: macro {errors[0]:.9g}, delay {errors[1]:.9g}")


def test_replay_export_aliases(tmp_path):
    replays = tmp_path / "replays"
    replays.mkdir()
    shutil.copyfile(ROOT / "output/replays/22_ppo_v3_allround1_vs_sakuya_bo3_deck20.rep", replays / "match.rep")
    for alias, flags in [("full", ["--schema", MACRO_V5_SCHEMA]), ("short", ["--v5"])]:
        path = tmp_path / alias
        run("node", "ml/export-macro-dataset.mjs", *flags, "--replays", replays, "--out", path, "--workers", "1")
        meta = json.loads((path / "meta.json").read_bytes())
        assert (meta["schema"], meta["featureVersion"], meta["selfDim"], meta["envDim"]) == (MACRO_V5_SCHEMA, 5, 142, 215)
        count = meta["totalMacroSteps"]
        assert count > 0
        for name, width in [("self.f32", 4 * 142), ("env.f32", 4 * 215), ("self_card_ids.bin", 10), ("opp_card_ids.bin", 10)]:
            payload = (path / name).read_bytes()
            assert len(payload) == count * width
            assert payload == (tmp_path / "full" / name).read_bytes()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("macro_v5")
    analysis = ROOT / "output/analysis"
    old = analysis / "cleista-demos-v1/youmu"
    data, demos = folder / "data", folder / "demos"
    for path, tag in [(data, "22b_crush"), (demos, "combo_confirm")]:
        run("node", "analysis/combo/build-cleista-demos.mjs", "--schema", MACRO_V5_SCHEMA,
            "--pool", analysis / "grpo-snapshots-v4-4.json", "--tags", tag,
            "--from-routes", old / "routes.json", "--out-dir", path)
        # Compare the same replay/decision across schemas, independent of export order.
        def columns(root):
            meta = json.loads((root / "meta.json").read_bytes())
            routes = json.loads((root / "routes.json").read_bytes())["routes"]
            slices = {r["anchorId"]: slice(ep["start"], ep["start"] + ep["length"])
                      for r, ep in zip(routes, meta["episodes"], strict=True)}
            return meta, slices

        meta, rows = columns(path)
        legacy, legacy_rows = columns(old)
        assert (meta["featureVersion"], meta["selfDim"], meta["envDim"]) == (5, 142, 215)
        for file, dtype, width, old_width in [("self.f32", "<f4", 142, 138), ("env.f32", "<f4", 215, 190),
                                              ("self_card_ids.bin", "<u2", 5, 5), ("opp_card_ids.bin", "<u2", 5, 5),
                                              ("targets.u16", "<u2", 1, 1), ("dt.u16", "<u2", 1, 1),
                                              ("macro_masks.u8", "u1", 55, 55), ("delay_masks.u8", "u1", 55, 55)]:
            new = np.fromfile(path / file, dtype).reshape(meta["totalMacroSteps"], width)
            before = np.fromfile(old / file, dtype).reshape(legacy["totalMacroSteps"], old_width)
            prefix = 102 if file == "env.f32" else old_width
            for anchor, span in rows.items():
                assert new[span, :prefix].tobytes() == before[legacy_rows[anchor], :prefix].tobytes()
    run(sys.executable, "ml/train_bc_macro.py", "--data", data, "--demo-data", demos, "--demo-weight", ".4",
        "--epochs", "1", "--seq-len", "8", "--stride", "8", "--val-groups", "1",
        "--torch-threads", "1", "--device", "cpu", "--out-dir", folder)
    return folder, data, demos


def test_cleista_bc_exports(trained, tmp_path, monkeypatch):
    folder, _, _ = trained
    stem = "youmu_bc_allchar_macro_v5"
    report = json.loads((folder / f"{stem}_metrics.json").read_bytes())
    assert report["demoTrainSteps"] > 0
    parity("BC JSON", report["parity"])
    parity("BC binary", report["parity"]["binary"])
    # Discover the export through Web Practice's normal local catalog.
    spec = importlib.util.spec_from_file_location("neural_routes", ROOT / "vendor/cleista-web/neural_routes.py")
    routes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(routes)
    monkeypatch.setattr(routes, "MODELS", folder)
    assert any(entry["file"] == f"{stem}.json" and entry["characterId"] == 5 for entry in routes.model_catalog())
    evaluation = tmp_path / "eval.json"
    run("node", "ml/eval-bot.mjs", "--model", folder / f"{stem}.bin", "--matches", "1",
        "--max-frames", "16", "--out", evaluation)
    summary = json.loads(evaluation.read_bytes())
    assert (summary["featureVersion"], summary["macroSchema"]) == (5, MACRO_V5_SCHEMA)
    run("node", "--input-type=module", "-e", """
        import assert from 'node:assert/strict';
        import {loadModel, loadSharedModelSource} from './ml/policy-runtime.mjs';
        for (const read of [undefined, loadSharedModelSource]) {
          const policy = await loadModel(process.argv[1], read);
          assert.deepEqual([policy.featureVersion, policy.selfDim, policy.envDim, policy.handSlots,
            policy.cardVocabSize, policy.cardEmbedDim], [5, 142, 215, 5, 257, 8]);
        }""", folder / f"{stem}.bin")


@pytest.mark.parametrize("mode", ["same", "js"])
def test_mcv5_thread_rollouts(trained, tmp_path, mode):
    folder, data, demos = trained
    pool = json.loads((ROOT / "output/analysis/grpo-snapshots-v4-4.json").read_bytes())
    row = next(r for r in pool["snapshots"] if r["category"] == "22b_crush")
    snapshot = tmp_path / "pool.json"
    snapshot.write_text(json.dumps({"format": pool["format"], "snapshots": [row]}))
    run(sys.executable, "ml/train_ppo_macro.py", "--bc-ckpt", folder / "youmu_bc_allchar_macro_v5.pt",
        "--device", "cpu", "--torch-threads", "1", "--worker-mode", "threads", "--rollout-infer-device", mode,
        "--workers", "1", "--envs-per-worker", "1", "--rollout-steps", "2", "--chunk-len", "2", "--max-frames", "3",
        "--updates", "2", "--ppo-epochs", "1", "--checkpoint-interval", "0", "--snapshot-interval", "0",
        "--opp-chars", str(row["opponent"]), "--lua-prob", "1", "--grpo-pool", snapshot,
        "--grpo-ratio", ".5", "--grpo-group-size", "4", "--grpo-horizon", "20",
        "--demo-data", demos, "--demo-coef", ".3", "--demo-batch-size", "8", "--bc-aux", ".03",
        "--verify-parity", "--parity-data", data, "--out-dir", tmp_path)
    tag = "ppo_allchar_macro_v5"
    stem = f"youmu_{tag}"
    report = json.loads((tmp_path / f"{stem}_metrics.json").read_bytes())
    assert report["cleanWorkerShutdown"] == 1 and report["bcAuxCoef"] == .03
    assert report["rolloutInferDevice"] == ("cpu" if mode == "same" else "js")
    assert MACRO_V5_SCHEMA in render_dashboard(tag, tmp_path)
    for update in report["updates"]:
        assert update["grpo"]["trajectories"] == 4 and update["demo_loss"] >= 0
    parity(f"PPO {mode}", report["parity"][stem])
    if mode == "js":
        assert report["updates"][-1]["pipeline"]["pythonBreakdownMs"]["weightSyncMs"] > 0
        parity("PPO binary", report["parity"][stem]["binary"])
