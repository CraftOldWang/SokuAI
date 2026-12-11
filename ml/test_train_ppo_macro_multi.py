import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from train_ppo_macro_multi import load_jobs


@pytest.mark.parametrize("schedule", ["concurrent", "round-robin"])
def test_multi_training_writes_standalone_artifacts(tmp_path, schedule):
    jobs = tmp_path / "jobs.json"
    jobs.write_text(
        json.dumps(
            [
                {"name": "first", "workers": 1, "updates": 2, "rollout_infer_device": "js"},
                {"name": "second", "workers": 1, "updates": 2, "worker_mode": "processes"},
            ]
        )
    )
    entry = Path(__file__).with_name("train_ppo_macro_multi.py")
    command = [
        sys.executable,
        str(entry),
        "--jobs-config",
        str(jobs),
        "--schedule",
        schedule,
        "--out-dir",
        str(tmp_path),
        "--device",
        "cpu",
        "--torch-threads",
        "1",
        "--worker-mode",
        "threads",
        "--node-v8-pool-size",
        "1",
        "--envs-per-worker",
        "1",
        "--rollout-steps",
        "2",
        "--chunk-len",
        "1",
        "--ppo-epochs",
        "1",
        "--max-frames",
        "10",
        "--round-robin-chunk",
        "1",
        "--checkpoint-interval",
        "0",
        "--snapshot-interval",
        "0",
    ]
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as process:
        output, _ = process.communicate(timeout=120)
        assert process.returncode == 0, output[-4000:]
        pid = process.pid
    summary = json.loads((tmp_path / "multi_run_summary.json").read_text())
    assert (summary["status"], summary["schedule"], summary["pythonPid"]) == (
        "completed",
        schedule,
        pid,
    )
    for name, job in summary["jobs"].items():
        assert job["lastUpdate"] == 2 and job["cleanWorkerShutdown"] == 1
        path = Path(job["metrics"])
        report = json.loads(path.read_text())
        journal = list(map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()))
        assert report["updates"] == journal
        assert [row["update"] for row in journal] == [1, 2]
        for row in journal:
            behavior = row["behavior"]
            assert sum(bucket["steps"] for bucket in behavior["byOpponent"].values()) == 2
            assert behavior["macroHealth"]["totalMacros"] == 2
            assert sum(
                part["signedMean"] for part in behavior["rewardShares"].values()
            ) == pytest.approx(row["rolloutMeanStepReward"])
        assert torch.load(job["resume"], weights_only=False, map_location="cpu")["update"] == 2
        assert (tmp_path / f"youmu_{name}.json").is_file()
        assert (tmp_path / f"youmu_{name}_final.json").is_file()


def test_multi_rejects_overlapping_job_outputs(tmp_path):
    config = tmp_path / "jobs.json"
    config.write_text(
        json.dumps(
            [{"name": "first", "out_tag": "shared"}, {"name": "second", "out_tag": "youmu_shared"}]
        )
    )
    with pytest.raises(ValueError, match="output tags overlap"):
        load_jobs(config, ["--out-dir", str(tmp_path)], "concurrent")


def test_multi_passes_grouped_rollouts_and_telemetry(tmp_path):
    config = tmp_path / "jobs.json"
    config.write_text(
        json.dumps(
            [
                {
                    "name": "first",
                    "behavior_telemetry": False,
                    "grpo_pool": "first.json",
                    "grpo_ratio": 0.12,
                    "grpo_group_size": 6,
                    "grpo_horizon": 160,
                    "grpo_coef": 1.0,
                    "grpo_adv_clip": 3.0,
                },
                {"name": "second", "behavior-telemetry": True},
            ]
        )
    )
    first, second = load_jobs(config, ["--behavior-telemetry"], "round-robin")
    assert first.args.behavior_telemetry is False
    assert second.args.behavior_telemetry is True
    assert (
        first.args.grpo_pool,
        first.args.grpo_ratio,
        first.args.grpo_group_size,
        first.args.grpo_horizon,
        first.args.grpo_coef,
        first.args.grpo_adv_clip,
    ) == (Path("first.json"), 0.12, 6, 160, 1.0, 3.0)
