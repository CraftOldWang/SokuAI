"""用真实工作进程验证双角色索引、主动新开局、冻结对手和采样指标。"""

import hashlib
import json
import subprocess
from dataclasses import asdict, replace

import pytest
import torch

from ml.networks import create_layout
from ml.rollout import SubprocessWorkerPool
from ml.train.online import WORKER_SCRIPT, online_curriculum, train_online
from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun


def test_temperature_and_ratio_validation():
    data = json.loads(json.dumps(asdict(starter("ppo"))))
    assert parse_recipe(data).opponentTemperature == 0.55
    for value in (0, 0.31):
        _, args = online_curriculum(parse_recipe(dict(data, opponentTemperature=value)))
        assert float(args[args.index("--opponent-temperature") + 1]) == value
    for key, value in [
        ("opponentTemperature", -1),
        ("opponentTemperature", float("nan")),
        ("freshStartRatio", 1.1),
    ]:
        with pytest.raises(ValueError, match=key):
            parse_recipe({**data, key: value})


@pytest.mark.parametrize(
    "key, flag",
    [
        ("opponentPlannerMode", "--opponent-planner-mode"),
        ("youmuPlannerMode", "--youmu-planner-mode"),
    ],
)
def test_planner_mode(key, flag):
    data = json.loads(json.dumps(asdict(starter("ppo"))))
    del data[key]
    assert getattr(parse_recipe(data), key) == "forecast"
    for mode in ("forecast", "static"):
        recipe = parse_recipe({**data, key: mode})
        _, args = online_curriculum(recipe)
        assert args[args.index(flag) + 1] == mode
    with pytest.raises(ValueError, match=key):
        parse_recipe({**data, key: "other"})


def test_character_first_sampling_and_explicit_fresh_match(tmp_path):
    pool_file, rival = tmp_path / "pool.json", tmp_path / "rival.json"
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """
        import {loadMatchData,startMatch} from './battle/engine.ts';
        import {packSnapshot,poolFormat} from './scenarios/snapshots/index.ts';
        import {recurrentFixture} from './tests/helpers/policy-fixtures.mjs';
        import {writeFileSync} from 'node:fs';
        const data=await loadMatchData(5,6);
        const snapshots = [5,6].flatMap(opponent=>[0,1].flatMap(side=>
          ['mid_guard','corner_guard'].map(category=>{
            const state=startMatch(data,side?opponent:5,31,14,side?5:opponent);
            state.players[side].hp=3000;
            return packSnapshot({side,opponent,sourceType:'human_replay',category,
              replay:'fixture',set:1,frame:state.frame,round:state.currentRound},state);
          })
        ));
        writeFileSync(process.argv[1],JSON.stringify({format:poolFormat,snapshots}));
        writeFileSync(process.argv[2],JSON.stringify(recurrentFixture({cards:true,charId:6})));
    """,
            str(pool_file),
            str(rival),
        ],
        check=True,
    )
    recipe = replace(
        starter("ppo"),
        snapshotPoolPath=str(pool_file),
        sourceType="human_replay",
        snapshotCategory="mid_guard",
        snapshotPoolSha256=hashlib.sha256(pool_file.read_bytes()).hexdigest(),
        frozenOpponents=(str(rival),),
        opponentMix={"lua": 1, "frozen": 1},
        freshStartRatio=0.25,
        workers=1,
        envsPerWorker=4,
        horizonFrames=2,
        stepsPerUpdate=2,
        device="cpu",
        hiddenDim=8,
    )
    curriculum, args = online_curriculum(recipe)
    specs = curriculum.schedule(1000).take(1000)
    for spec in specs:
        if spec.anchor is not None:
            assert spec.anchor in ({"0", "2"} if spec.opponent == "lua" else {"4", "6"})
    stats = curriculum.snapshots.metrics()
    print(stats)
    assert stats["snapshot_restore_rate"] == 1 and stats["unique_snapshots_used"] == 4
    assert 0.2 < stats["fresh_start_rate"] < 0.3
    with SubprocessWorkerPool(
        1,
        create_layout(recipe.blockIds),
        worker_script=WORKER_SCRIPT,
        worker_args=[*args, "--external-reset"],
    ) as pool:
        for anchor in ("0", "2", "4", "6", None):
            spec = next(s for s in specs if s.anchor == anchor)
            obs = pool.reset([spec])[0].observations[0]
            assert obs.dense[6] == pytest.approx(1 if anchor is None else 0.3)
            assert obs.dense[29 + 17 + (5 if spec.opponent == "lua" else 6)] == 1
    run = TrainingRun("ppo", replace(recipe, freshStartRatio=0), tmp_path)
    train_online(run, 0)
    logged = json.loads((tmp_path / "report.json").read_text())["metrics"]
    assert logged["snapshot_restore_rate"] == 1 and logged["unique_snapshots_used"] >= 1
    prefix = "opponent_episodes."
    counts = {
        key.removeprefix(prefix): val for key, val in logged.items() if key.startswith(prefix)
    }
    assert f"neural:{rival.resolve()}" in counts and any(name.startswith("lua:") for name in counts)
    assert sum(counts.values()) == logged["snapshot_scheduled"]
    for name, count in counts.items():
        assert logged[f"opponent_snapshot_episodes.{name}"] == count
        assert logged[f"opponent_fresh_episodes.{name}"] == 0
    assert "rollout.snapshot_restore_rate" in (tmp_path / "metrics.jsonl").read_text()

    quota = replace(
        recipe,
        snapshotSamplingMode="quota_bag",
        snapshotCategoryQuotas={"mid_guard": 1},
        snapshotMaxFrames=1,
        freshStartRatio=0,
    )
    quota_curriculum, quota_args = online_curriculum(quota)
    anchor = next(spec for spec in quota_curriculum.schedule(4).take(4) if spec.opponent == "lua")
    with SubprocessWorkerPool(
        1,
        create_layout(recipe.blockIds),
        worker_script=WORKER_SCRIPT,
        worker_args=[*quota_args, "--external-reset"],
        horizon=2,
    ) as pool:
        client = pool.clients[0]
        client.reset({0: anchor, 1: replace(anchor, anchor=None)})
        drill, fresh = client.step([(0, 1, 0), (1, 1, 0)])
        assert drill.duration_frames == 1 and drill.truncated
        assert fresh.duration_frames == 1 and not fresh.truncated

    quota_out = tmp_path / "quota"
    quota_run = TrainingRun("ppo", quota, quota_out)
    train_online(quota_run, 0)
    logged = json.loads((quota_out / "updates.jsonl").read_text())["metrics"]
    assert logged["snapshot_category_coverage_rate.mid_guard"] == 1
    assert logged["snapshot_character_coverage_rate.5"] == 1
    assert logged["snapshot_character_coverage_rate.6"] == 1
    assert logged["snapshot_duplicates"] > 0
    state = torch.load(quota_out / "checkpoint.pt", weights_only=True)["snapshot_quota"]
    assert state["snapshots"]["pool_sha"] == recipe.snapshotPoolSha256
    assert state == quota_run.quota_state
    resumed_out = tmp_path / "quota_resumed"
    resumed = TrainingRun("ppo", quota, resumed_out, resume=quota_out / "checkpoint.pt")
    train_online(resumed, 0)
    resumed_metrics = json.loads((resumed_out / "updates.jsonl").read_text())["metrics"]
    assert resumed_metrics["snapshot_character_coverage_rate.6"] == 1
    assert resumed_metrics["snapshot_duplicates"] > logged["snapshot_duplicates"]
