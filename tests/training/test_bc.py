# 验证宏动作行为克隆的样本筛选、训练、导出与部署结果。
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from render_dashboard import render_dashboard
from train_bc_macro import (
    DELAYS,
    MACRO_V5_SCHEMA,
    MACROS,
    ROOT,
    Dataset,
    MacroGRU,
    combined_loss,
    get_losses,
)
from train_ppo_macro import MacroWorkers, stop_worker
from training_fixtures import checksum, seed_actor, showcase_manifest, verified_pool_proof


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for pinned streaming")
class PinnedBatchesTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")
        self.args = SimpleNamespace(seq_len=7, batch_size=5, pin_memory=True)
        self.windows = np.array([(i * 2, i % 7 + 1) for i in range(28)])
        rng = np.random.default_rng(42)
        rows = 64
        self.data = Dataset.__new__(Dataset)
        self.data.tensors = None
        self.data.arrays = (
            rng.random((rows, 4), dtype=np.float32),
            rng.random((rows, 3), dtype=np.float32),
            *(rng.integers(0, 4, rows) for _ in range(2)),
            rng.integers(0, MACROS, rows),
            rng.integers(0, len(DELAYS), rows),
            np.ones((rows, MACROS), np.uint8),
            np.full(rows, 63, np.uint8),
            *(rng.random(rows) > 0.2 for _ in range(3)),
            *(rng.integers(0, 257, (rows, 5), dtype=np.int32) for _ in range(2)),
        )

    @torch.no_grad()
    def test_equivalence_and_peak_cuda_memory(self):
        model = MacroGRU(4, 3, 4, 4, 8, feature_version=4).to(self.device).eval()
        shifts = torch.arange(len(DELAYS), device=self.device)
        self.args.pin_memory = False
        expected = [
            (
                tuple(t.cpu() for t in batch),
                combined_loss(get_losses(model, batch, shifts)[0], 0.5).item(),
            )
            for batch in self.data.batches(self.windows, self.args, self.device)
        ]
        self.args.pin_memory = True
        torch.cuda.reset_peak_memory_stats(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            batches = self.data.batches(self.windows, self.args, self.device)
            for batch, (expected_batch, expected_loss) in zip(batches, expected, strict=True):
                for actual, want in zip(batch, expected_batch, strict=True):
                    torch.testing.assert_close(actual.cpu(), want, rtol=0, atol=0)
                loss = combined_loss(get_losses(model, batch, shifts)[0], 0.5).item()
                self.assertAlmostEqual(loss, expected_loss, delta=1e-5)

        # Stress full training-sized slots across multiple reuses.
        self.args.batch_size, self.args.seq_len = 64, 64
        self.data.arrays = (
            np.zeros((64, 138), np.float32),
            np.zeros((64, 190), np.float32),
            *self.data.arrays[2:],
        )
        for batch in self.data.batches(
            np.tile([[0, 64]], (64 * 16 + 3, 1)), self.args, self.device
        ):
            value = batch[0].sum()
        self.assertEqual(value.item(), 0)
        self.assertLess(torch.cuda.max_memory_allocated(self.device), 250_000_000)

    def test_early_close_joins_prefetcher_and_keeps_yielded_batch_valid(self):
        batches = self.data.batches(self.windows, self.args, self.device)
        started = threading.Event()
        original = np.take

        def take(array, indices, **kwargs):
            if indices[0, 0] == self.windows[self.args.batch_size, 0]:
                started.set()
            return original(array, indices, **kwargs)

        with patch("train_bc_macro.np.take", side_effect=take):
            for batch in batches:
                self.assertTrue(started.wait(5))
                break
            batches.close()
        self.assertFalse(any(t.name.startswith("bc-prefetch") for t in threading.enumerate()))
        torch.testing.assert_close(batch[0][0, 0].cpu(), torch.from_numpy(self.data.arrays[0][0]))

    def test_extra_feature_batch_normalization(self):
        self.data.metadata = {}
        original = self.data.arrays
        normalized = []
        for side, array in zip(("self", "env"), original[:2]):
            mean = array.mean(axis=0)
            std = np.maximum(array.std(axis=0), 1e-3)
            self.data.metadata.update({f"{side}_mean": mean, f"{side}_std": std})
            normalized.append((array - mean) / std)
        self.data.arrays = (*normalized, *original[2:])
        expected = [
            tuple(t.cpu() for t in batch[:2])
            for batch in self.data.batches(self.windows, self.args, self.device)
        ]
        self.data.arrays = original
        self.data.mmap_features = True
        for batch, want in zip(
            self.data.batches(self.windows, self.args, self.device), expected, strict=True
        ):
            for actual, reference in zip(batch[:2], want):
                torch.testing.assert_close(actual.cpu(), reference, rtol=1e-6, atol=1e-6)

    def test_producer_exception_propagates_unchanged(self):
        failure = ValueError("gather failed on the second batch")
        original = np.take

        def take(array, indices, **kwargs):
            if indices[0, 0] == self.windows[self.args.batch_size, 0]:
                raise failure
            return original(array, indices, **kwargs)

        with patch("train_bc_macro.np.take", side_effect=take):
            batches = self.data.batches(self.windows, self.args, self.device)
            next(batches)
            with self.assertRaises(ValueError) as error:
                next(batches)
        self.assertIs(error.exception, failure)
        self.assertFalse(any(t.name.startswith("bc-prefetch") for t in threading.enumerate()))


SCHEMA = "generic-macro-v3"


def run_command(command):
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        timeout=150,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr + result.stdout


def check_parity(report):
    for key in ("macroMaxAbsDiff", "delayMaxAbsDiff"):
        assert report[key] < 1e-5


def test_generic_v3_export_bc_and_mixed_multi_trainer(tmp_path):
    manifest = showcase_manifest(tmp_path)
    dataset = tmp_path / "dataset"
    run_command(
        [
            "node",
            "ml/export-macro-dataset.mjs",
            "--generic-macro-v3",
            "--target-char",
            "2",
            "--min-elo",
            "2300",
            "--manifest",
            str(manifest),
            "--verified-manifest-sha256",
            checksum(manifest),
            "--limit",
            "4",
            "--workers",
            "2",
            "--out",
            str(dataset),
        ]
    )
    meta = json.loads((dataset / "meta.json").read_bytes())
    contract = dict(
        arch="gru_macro",
        macroMode="generic",
        macroSchema=SCHEMA,
        featureVersion=3,
        charId=2,
        selfDim=115,
        envDim=91,
        cardVocabSize=257,
        cardEmbedDim=8,
        handSlots=5,
    )
    assert {key: meta[key] for key in contract} == contract
    count = meta["totalMacroSteps"]
    for name, dtype, width in [
        ("self.f32", "<f4", 115),
        ("env.f32", "<f4", 91),
        ("acts.i16", "<i2", 2),
        ("macro_masks.u8", "u1", 55),
        ("delay_masks.u8", "u1", 55),
        ("dt.u16", "<u2", 1),
    ]:
        assert np.fromfile(dataset / name, dtype).size == count * width
    for side in ("self", "opp"):
        cards = np.fromfile(dataset / f"{side}_card_ids.bin", "<u2").reshape(count, 5)
        assert cards.any() and (cards == 0).any() and cards.max() <= 256
    run_command(
        [
            sys.executable,
            "ml/train_bc_macro.py",
            "--data",
            str(dataset),
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--val-groups",
            "1",
            "--seq-len",
            "16",
            "--stride",
            "16",
            "--torch-threads",
            "1",
        ]
    )
    stem = tmp_path / "char2_bc_macro_v3"
    bc_json = stem.with_suffix(".json")
    model = json.loads(bc_json.read_bytes())
    assert {key: model[key] for key in contract} == contract
    assert np.asarray(model["weights"]["enc.0.weight"]).shape[1] == 334
    check_parity(json.loads(stem.with_name(stem.name + "_metrics.json").read_bytes())["parity"])
    bc_pt = stem.with_suffix(".pt")
    checkpoint = torch.load(bc_pt, map_location="cpu", weights_only=False)
    for side in ("self", "opp"):
        tensor = checkpoint["model_state"][f"{side}_card_emb.weight"]
        assert tensor.shape == (257, 8) and not tensor[0].any()

    jobs = tmp_path / "jobs.json"
    jobs.write_text(
        json.dumps(
            [dict(name=f"learn_{mode}", rollout_infer_device=mode) for mode in ("same", "js")]
        )
    )
    run_command(
        [
            sys.executable,
            "ml/train_ppo_macro_multi.py",
            "--jobs-config",
            str(jobs),
            "--schedule",
            "concurrent",
            "--bc-ckpt",
            str(bc_pt),
            "--p1-char",
            "2",
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--torch-threads",
            "1",
            "--opp-chars",
            "5",
            "--anchor-models",
            str(seed_actor(tmp_path, 4).with_suffix(".json")),
            "--lua-prob",
            "0",
            "--worker-mode",
            "threads",
            "--workers",
            "1",
            "--envs-per-worker",
            "1",
            "--rollout-steps",
            "3",
            "--chunk-len",
            "3",
            "--max-frames",
            "12",
            "--updates",
            "1",
            "--ppo-epochs",
            "1",
            "--snapshot-interval",
            "0",
            "--verify-parity",
            "--parity-data",
            str(dataset),
        ]
    )
    for mode in ("same", "js"):
        name = f"learn_{mode}"
        report = json.loads((tmp_path / f"{name}_metrics.json").read_bytes())
        assert report["cleanWorkerShutdown"] == 1
        assert report["rolloutInferDevice"] == ("cpu" if mode == "same" else "js")
        check_parity(report["parity"][name])
        if mode == "js":
            check_parity(report["parity"][name]["binary"])
            assert report["updates"][0]["pipeline"]["pythonBreakdownMs"]["weightSyncMs"] > 0

    worker = subprocess.Popen(
        [
            "node",
            "ml/rl-env-worker-macro.mjs",
            "2",
            "190",
            "--chars",
            "2,5",
            "--pipeline-telemetry",
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    try:
        workers = MacroWorkers([worker], 2, 190, 138)
        configs = iter(
            dict(
                seed=100 + index,
                gamma=0.997,
                maxFrames=16,
                opponent=dict(type="neural", modelPath=str(path), temp=0),
            )
            for index, path in enumerate(
                (bc_json, seed_actor(tmp_path, generic=True).with_suffix(".json"))
            )
        )
        workers.reset(range(2), configs.__next__)
        for _ in range(4):
            actions = np.stack(
                [workers.observations[4].argmax(axis=1), np.zeros(2, dtype=np.uint8)], axis=1
            )
            workers.send_step(slice(None), actions.astype(np.uint8))
            body, _, _ = workers.receive(worker)
            assert (body["dt"] > 0).all()
            assert (body["env"][:, 73] == 1).all()
            workers.record_step(0, body, [])
    finally:
        assert stop_worker(worker, b"\x03")


def run(*args):
    result = subprocess.run(list(map(str, args)), cwd=ROOT, capture_output=True, timeout=180)
    assert result.returncode == 0, (result.stdout + result.stderr).decode("utf-8", errors="replace")


def parity(label, measurements):
    errors = [measurements[k] for k in ("macroMaxAbsDiff", "delayMaxAbsDiff")]
    assert measurements["steps"] > 1 and max(errors) <= 1e-5
    print(f"{label}: macro {errors[0]:.9g}, delay {errors[1]:.9g}")


def test_weighted_bc_mixes_each_source_and_repeats_only_primary():
    from types import SimpleNamespace

    from train_bc_macro import training_batches

    class Source:
        def __init__(self, name):
            self.name = name
            self.train_windows = np.array([[1, 2], [3, 2]])
            self.val_windows = np.array([[98, 2]])

        def batches(self, windows, args, device):
            for start, _ in windows:
                yield self.name, start

    primary, a, b = map(Source, ("modern", "a", "b"))
    args = SimpleNamespace(batch_size=1, primary_repeat=3, extra_repeat=1, extra_weight=0.4)
    from collections import Counter

    rows = list(
        training_batches(primary, [a, b], args, "cpu", np.random.default_rng(7), weighted=True)
    )
    assert Counter((name, weight) for (name, start), _, weight in rows) == {
        ("modern", 1.0): 6,
        ("a", 0.4): 2,
        ("b", 0.4): 2,
    }
    assert all(start in (1, 3) and not demo for (_, start), demo, _ in rows)


def test_replay_export_aliases(tmp_path):
    replays = tmp_path / "replays"
    replays.mkdir()
    shutil.copyfile(
        ROOT / "showcases/22_ppo_v3_allround1_vs_sakuya_bo3_deck20.rep", replays / "match.rep"
    )
    for alias, flags in [("full", ["--schema", MACRO_V5_SCHEMA]), ("short", ["--v5"])]:
        path = tmp_path / alias
        run(
            "node",
            "ml/export-macro-dataset.mjs",
            *flags,
            "--replays",
            replays,
            "--out",
            path,
            "--workers",
            "1",
        )
        meta = json.loads((path / "meta.json").read_bytes())
        assert (meta["schema"], meta["featureVersion"], meta["selfDim"], meta["envDim"]) == (
            MACRO_V5_SCHEMA,
            5,
            142,
            215,
        )
        count = meta["totalMacroSteps"]
        assert count > 0
        for name, width in [
            ("self.f32", 4 * 142),
            ("env.f32", 4 * 215),
            ("self_card_ids.bin", 10),
            ("opp_card_ids.bin", 10),
        ]:
            payload = (path / name).read_bytes()
            assert len(payload) == count * width
            assert payload == (tmp_path / "full" / name).read_bytes()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("macro_v5")
    old = ROOT / "benchmarks/demos/cleista-demos-v1/youmu"
    data, demos = folder / "data", folder / "demos"
    proof = verified_pool_proof(ROOT / "benchmarks/manifests/grpo-snapshots-v4-4.json", folder)
    for path, tag in [(data, "22b_crush"), (demos, "combo_confirm")]:
        run(
            "node",
            "analysis/combo/build-cleista-demos.mjs",
            "--schema",
            MACRO_V5_SCHEMA,
            "--pool",
            ROOT / "benchmarks/manifests/grpo-snapshots-v4-4.json",
            "--tags",
            tag,
            "--verified-sources",
            proof,
            "--from-routes",
            old / "routes.json",
            "--out-dir",
            path,
        )

        # Compare the same replay/decision across schemas, independent of export order.
        def columns(root):
            meta = json.loads((root / "meta.json").read_bytes())
            routes = json.loads((root / "routes.json").read_bytes())["routes"]
            slices = {
                r["anchorId"]: slice(ep["start"], ep["start"] + ep["length"])
                for r, ep in zip(routes, meta["episodes"], strict=True)
            }
            return meta, slices

        meta, rows = columns(path)
        legacy, legacy_rows = columns(old)
        assert (meta["featureVersion"], meta["selfDim"], meta["envDim"]) == (5, 142, 215)
        for file, dtype, width, old_width in [
            ("self.f32", "<f4", 142, 138),
            ("env.f32", "<f4", 215, 190),
            ("self_card_ids.bin", "<u2", 5, 5),
            ("opp_card_ids.bin", "<u2", 5, 5),
            ("targets.u16", "<u2", 1, 1),
            ("dt.u16", "<u2", 1, 1),
            ("macro_masks.u8", "u1", 55, 55),
            ("delay_masks.u8", "u1", 55, 55),
        ]:
            new = np.fromfile(path / file, dtype).reshape(meta["totalMacroSteps"], width)
            before = np.fromfile(old / file, dtype).reshape(legacy["totalMacroSteps"], old_width)
            prefix = 102 if file == "env.f32" else old_width
            for anchor, span in rows.items():
                assert (
                    new[span, :prefix].tobytes() == before[legacy_rows[anchor], :prefix].tobytes()
                )
    run(
        sys.executable,
        "ml/train_bc_macro.py",
        "--data",
        data,
        "--demo-data",
        demos,
        "--verified-demo-routes-sha256",
        checksum(demos / "routes.json"),
        "--demo-weight",
        ".4",
        "--epochs",
        "1",
        "--seq-len",
        "8",
        "--stride",
        "8",
        "--val-groups",
        "1",
        "--torch-threads",
        "1",
        "--device",
        "cpu",
        "--out-dir",
        folder,
    )
    return folder, data, demos


def test_primary_validation_with_classic_extra(trained, tmp_path):
    _, primary, classic = trained
    run(
        sys.executable,
        "ml/train_bc_macro.py",
        "--data",
        primary,
        "--extra-data",
        classic,
        "--primary-repeat",
        "3",
        "--extra-weight",
        ".8",
        "--epochs",
        "1",
        "--seq-len",
        "8",
        "--stride",
        "8",
        "--val-groups",
        "1",
        "--device",
        "cpu",
        "--torch-threads",
        "1",
        "--out-dir",
        tmp_path,
    )
    report = json.loads((tmp_path / "youmu_bc_allchar_macro_v5_metrics.json").read_bytes())
    modern = json.loads((primary / "meta.json").read_bytes())
    extra = json.loads((classic / "meta.json").read_bytes())
    val = set(report["valGroups"])
    assert report["valSteps"] == sum(
        ep["length"] for ep in modern["episodes"] if ep["group"] in val
    )
    assert report["combinedTrainSteps"] == 3 * report["trainSteps"] + sum(
        ep["length"] for ep in extra["episodes"] if ep["group"] not in val
    )
    assert "extraVal" not in report["epochs"][0] and np.isfinite(report["epochs"][0]["train_loss"])


def test_cleista_bc_exports(trained, tmp_path, monkeypatch):
    folder, _, _ = trained
    stem = "youmu_bc_allchar_macro_v5"
    report = json.loads((folder / f"{stem}_metrics.json").read_bytes())
    assert report["demoTrainSteps"] > 0
    parity("BC JSON", report["parity"])
    parity("BC binary", report["parity"]["binary"])
    # Discover the export through Web Practice's normal local catalog.
    spec = importlib.util.spec_from_file_location(
        "neural_routes", ROOT / "vendor/cleista-web/neural_routes.py"
    )
    routes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(routes)
    monkeypatch.setattr(routes, "MODELS", folder)
    assert any(
        entry["file"] == f"{stem}.json" and entry["characterId"] == 5
        for entry in routes.model_catalog()
    )
    evaluation = tmp_path / "eval.json"
    run(
        "node",
        "ml/eval-bot.mjs",
        "--model",
        folder / f"{stem}.bin",
        "--matches",
        "1",
        "--max-frames",
        "16",
        "--out",
        evaluation,
    )
    summary = json.loads(evaluation.read_bytes())
    assert (summary["featureVersion"], summary["macroSchema"]) == (5, MACRO_V5_SCHEMA)
    run(
        "node",
        "--input-type=module",
        "-e",
        """
        import assert from 'node:assert/strict';
        import {loadModel, loadSharedModelSource} from './ml/policy-runtime.mjs';
        for (const read of [undefined, loadSharedModelSource]) {
          const policy = await loadModel(process.argv[1], read);
          assert.deepEqual([policy.featureVersion, policy.selfDim, policy.envDim, policy.handSlots,
            policy.cardVocabSize, policy.cardEmbedDim], [5, 142, 215, 5, 257, 8]);
        }""",
        folder / f"{stem}.bin",
    )


@pytest.mark.parametrize("mode", ["same", "js"])
def test_mcv5_thread_rollouts(trained, tmp_path, mode):
    folder, data, demos = trained
    pool = json.loads((ROOT / "benchmarks/manifests/grpo-snapshots-v4-4.json").read_bytes())
    row = next(r for r in pool["snapshots"] if r["category"] == "22b_crush")
    snapshot = tmp_path / "pool.json"
    snapshot.write_text(json.dumps({"format": pool["format"], "snapshots": [row]}))
    run(
        sys.executable,
        "ml/train_ppo_macro.py",
        "--bc-ckpt",
        folder / "youmu_bc_allchar_macro_v5.pt",
        "--device",
        "cpu",
        "--torch-threads",
        "1",
        "--worker-mode",
        "threads",
        "--rollout-infer-device",
        mode,
        "--workers",
        "1",
        "--envs-per-worker",
        "1",
        "--rollout-steps",
        "2",
        "--chunk-len",
        "2",
        "--max-frames",
        "3",
        "--updates",
        "2",
        "--ppo-epochs",
        "1",
        "--checkpoint-interval",
        "0",
        "--snapshot-interval",
        "0",
        "--opp-chars",
        str(row["opponent"]),
        "--lua-prob",
        "1",
        "--grpo-pool",
        snapshot,
        "--grpo-pool-sha256",
        checksum(snapshot),
        "--grpo-ratio",
        ".5",
        "--grpo-group-size",
        "4",
        "--grpo-horizon",
        "20",
        "--demo-data",
        demos,
        "--verified-demo-routes-sha256",
        checksum(demos / "routes.json"),
        "--demo-coef",
        ".3",
        "--demo-batch-size",
        "8",
        "--bc-aux",
        ".03",
        "--verify-parity",
        "--parity-data",
        data,
        "--out-dir",
        tmp_path,
    )
    tag = "ppo_allchar_macro_v5"
    stem = f"youmu_{tag}"
    report = json.loads((tmp_path / f"{stem}_metrics.json").read_bytes())
    assert report["cleanWorkerShutdown"] == 1 and report["bcAuxCoef"] == 0.03
    assert report["rolloutInferDevice"] == ("cpu" if mode == "same" else "js")
    assert MACRO_V5_SCHEMA in render_dashboard(tag, tmp_path)
    for update in report["updates"]:
        assert update["grpo"]["trajectories"] == 4 and update["demo_loss"] >= 0
    parity(f"PPO {mode}", report["parity"][stem])
    if mode == "js":
        assert report["updates"][-1]["pipeline"]["pythonBreakdownMs"]["weightSyncMs"] > 0
        parity("PPO binary", report["parity"][stem]["binary"])
