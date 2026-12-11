import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from train_ppo_macro import MacroWorkers, ROOT, stop_worker


SCHEMA = "generic-macro-v3"
MODELS = ROOT / "output/ml-models"
V4 = MODELS / "youmu_ppo_macro_v4_1.json"
V2 = MODELS / "sakuya_ppo_macro_v2_final.json"


def run(command):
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
    dataset = tmp_path / "dataset"
    run(
        [
            "node",
            "ml/export-macro-dataset.mjs",
            "--generic-macro-v3",
            "--target-char",
            "2",
            "--min-elo",
            "2300",
            "--manifest",
            "output/external-replays/soku-top10-high/manifest.json",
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
    run(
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
    run(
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
            str(V4),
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
            for index, path in enumerate((bc_json, V2))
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
