import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from train_ppo_macro import ROOT, group_advantages


def test_group_relative_advantage_uses_population_variance_and_clips():
    returns = np.array([0.0, 1.0, -2.0, 9.0])
    expected = np.clip((returns - np.mean(returns)) / (np.std(returns, ddof=0) + 1e-6), -0.8, 0.8)
    advantages, flat = group_advantages(returns, 0.8)
    np.testing.assert_allclose(advantages, expected, rtol=0, atol=1e-14)
    assert not flat
    for sample in ([1.0], [3.0, 3.0, 3.0, 3.0], [1.0, 1.0 + 1e-7]):
        advantages, flat = group_advantages(sample, 3.0)
        assert flat
        np.testing.assert_array_equal(advantages, np.zeros(len(sample)))


@pytest.mark.parametrize("mode", ["same", "js"])
def test_grouped_snapshot_ppo_completes_and_keeps_the_critic_on_ordinary_steps(tmp_path, mode):
    directory = ROOT / "output/analysis"
    source = json.loads((directory / "grpo-snapshots-v4-4.json").read_bytes())
    row = next(
        row
        for row in source["snapshots"]
        if row["category"] == "22b_crush" and row["replay"] == "20261107-youmu-utsuho-102"
    )
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"format": source["format"], "snapshots": [row]}), encoding="utf-8")
    ckpt = ROOT / "output/ml-models/youmu_bc_top10_high1500_v4.pt"
    command = [
        sys.executable,
        str(ROOT / "ml/train_ppo_macro.py"),
        "--bc-ckpt",
        str(ckpt),
        "--device",
        "cpu",
        "--torch-threads",
        "1",
        "--worker-mode",
        "threads",
        "--rollout-infer-device",
        mode,
        "--num-envs",
        "1",
        "--envs-per-worker",
        "1",
        "--rollout-steps",
        "2",
        "--chunk-len",
        "1",
        "--updates",
        "1",
        "--ppo-epochs",
        "1",
        "--max-frames",
        "3",
        "--checkpoint-interval",
        "0",
        "--snapshot-interval",
        "0",
        "--opp-chars",
        str(row["opponent"]),
        "--lua-prob",
        "1",
        "--out-tag",
        "test",
        "--bc-aux-coef",
        ".03",
    ]

    def run(name, flags):
        folder = tmp_path / name
        result = subprocess.run(
            [*command, "--out-dir", str(folder), *flags], cwd=ROOT, capture_output=True, timeout=120
        )
        assert result.returncode == 0, (result.stdout + result.stderr).decode(
            "utf-8", errors="replace"
        )
        metrics = [
            json.loads(line)
            for line in (folder / "youmu_test_metrics.jsonl").read_text().splitlines()
        ]
        update = next(row for row in metrics if row["update"] == 1)
        final = torch.load(folder / "youmu_test_final.pt", map_location="cpu", weights_only=False)
        return update, final

    plain, baseline = run("ordinary", [])
    guided, model = run(
        "grouped",
        [
            "--grpo-pool",
            str(pool),
            "--grpo-ratio",
            ".5",
            "--grpo-group-size",
            "4",
            "--grpo-horizon",
            "130",
        ],
    )
    from test_ppo_macro import short_macro_dataset

    demos = short_macro_dataset(tmp_path / "demo", "youmu-allchar-macro-v4", ["combo"])
    okizeme = tmp_path / "okizeme.json"
    subprocess.run(
        [
            "node",
            "analysis/pressure/extract-okizeme-snapshots.mjs",
            "--out",
            str(okizeme),
            "--limit",
            "1",
        ],
        cwd=ROOT,
        check=True,
        timeout=60,
    )
    opponent = json.loads(okizeme.read_bytes())["snapshots"][0]["opponent"]
    assisted, _ = run(
        "supervised",
        [
            "--demo-data",
            str(demos),
            "--demo-coef",
            ".3",
            "--demo-batch-size",
            "2",
            "--opp-chars",
            str(opponent),
            "--grpo-pool",
            str(okizeme),
            "--grpo-ratio",
            ".5",
            "--grpo-group-size",
            "4",
            "--grpo-horizon",
            "130",
        ],
    )
    assert assisted["demo_loss"] > 0 and 0 <= assisted["demo_acc"] <= 1
    assert assisted["grpo"]["perTag"]["okizeme"]["trajectories"] == 4 and "demo_loss" not in guided
    grpo = guided["grpo"]
    assert "grpo" not in plain
    assert grpo["groups"] == 1
    assert grpo["trajectories"] == 4
    assert grpo["criticSteps"] == 0
    assert grpo["steps"] >= 4
    assert grpo["perTag"]["22b_crush"]["trajectories"] == 4
    assert grpo["bestReturn"] >= grpo["meanReturn"]
    assert grpo["advStd"] > 0
    assert guided["valueLoss"] == plain["valueLoss"]
    for key, tensor in baseline["critic_state"].items():
        torch.testing.assert_close(tensor, model["critic_state"][key], rtol=0, atol=0)
    assert any(
        not torch.equal(tensor, model["model_state"][key])
        for key, tensor in baseline["model_state"].items()
    )
