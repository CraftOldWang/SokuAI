"""Route 2 fresh-match quotas and observed worker exposure."""

import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml.rollout.workers import WorkerClient
from ml.sampling import EpisodeSpec
from ml.train.curricula.balanced import BalancedCurriculum
from ml.train.online import _OpponentWorker, train_online
from ml.train.recipes import load_recipe, starter
from ml.train.run import TrainingRun


def _phase_one() -> BalancedCurriculum:
    recipe = load_recipe(Path("ml/train/recipes/youmu_ppo_route2_p1.json"))
    rivals = {"reimu": 0, "sakuya": 2, "remilia": 6, "yuyuko": 7, "iku": 13}
    characters = {
        path: rivals.get(Path(path).stem.split("_")[0], 5)
        for path in (name.removeprefix("neural:") for name in recipe.opponentMix)
        if path.endswith(".json")
    }
    rows = [
        {"id": str(c), "sourceType": "human_replay", "category": "guard", "opponent": str(c)}
        for c in rivals.values()
    ]
    return BalancedCurriculum(recipe, rows, characters)


def test_phase_one_snapshot_pressure_preserves_fresh_mix() -> None:
    curriculum = _phase_one()
    fresh: Counter[str] = Counter()
    snapshots: Counter[str] = Counter()
    for spec in curriculum.schedule(600).take(600):
        if spec.anchor is None:
            fresh[spec.opponent] += 1
        else:
            snapshots[spec.opponent] += 1
        if fresh.total() == 200:
            break
    assert snapshots.total() >= 85 and len(snapshots) == 5
    assert all("v3_4" in name and fresh[name] == 15 for name in snapshots)
    assert fresh.total() == 200 and fresh["lua"] == 89


def test_split_checkpoint_and_legacy_resume() -> None:
    original = _phase_one()
    specs = original.schedule(257).take(257)
    state = original.state_dict()
    assert state is not None
    assert state["fresh_counts"] == Counter(s.opponent for s in specs if s.anchor is None)
    assert state["snapshot_counts"] == Counter(s.opponent for s in specs if s.anchor is not None)
    resumed = _phase_one()
    resumed.load_state_dict(state)
    assert resumed.state_dict() == state
    assert resumed.schedule(150).take(150) == original.schedule(150).take(150)
    assert resumed.state_dict() == original.state_dict()

    del state["fresh_counts"], state["snapshot_counts"]
    resumed.load_state_dict(state)
    assert not resumed.fresh_counts and not resumed.snapshot_counts
    assert resumed.rng.getstate() == state["rng"]
    assert resumed.snapshots.metrics()["snapshot_scheduled"] > 0


def test_mixed_opponents_share_one_round_trip() -> None:
    client = Mock(
        spec=WorkerClient, layout=Mock(), semantics=Mock(), telemetry=Mock(fighting_frames=10)
    )
    worker = _OpponentWorker(client)
    worker.reset(
        {
            7: EpisodeSpec(1, "lua", "hard"),
            2: EpisodeSpec(2, "lua", "normal", anchor="snapshot"),
            4: EpisodeSpec(3, "lua", "hard"),
            5: EpisodeSpec(4, "lua", "normal", anchor="snapshot"),
        }
    )
    actions = [(4, 0, 0), (2, 1, 0), (7, 2, 0)]
    reply = [
        Mock(env_id=4, terminated=True, truncated=False, outcome="win"),
        Mock(env_id=2, terminated=True, truncated=False, outcome="double-ko"),
        Mock(env_id=7, terminated=False, truncated=True, outcome="timeout"),
    ]
    client.receive.return_value = reply

    worker.submit(actions)
    assert worker.receive() is reply
    client.submit.assert_called_once_with(actions)
    client.receive.assert_called_once_with()
    assert worker.telemetry is client.telemetry
    fresh, snapshot = ("lua:hard", False), ("lua:normal", True)
    assert worker.results["win"] == {fresh: 1}
    assert worker.results["timeout"] == {fresh: 1}
    assert worker.results["double-ko"] == {snapshot: 1}
    assert not worker.results["loss"]
    assert worker.episodes == {fresh: 2, snapshot: 2}
    assert worker.decisions == {fresh: 2, snapshot: 1}
    assert worker.fighting_frames[fresh] == pytest.approx(20 / 3)
    assert worker.fighting_frames[snapshot] == pytest.approx(10 / 3)
    assert sum(worker.fighting_frames.values()) == 10


def test_update_exposure_by_opponent_and_start(tmp_path: Path) -> None:
    pool = tmp_path / "pool.json"
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """
            import {loadMatchData,startMatch} from './battle/engine.ts';
            import {packSnapshot,poolFormat} from './scenarios/snapshots/index.ts';
            import {writeFileSync} from 'node:fs';
            const state=startMatch(await loadMatchData(5,5),5,31,14,5);
            const snapshot=packSnapshot({side:0,opponent:5,sourceType:'human_replay',
              category:'mid_guard',replay:'fixture',set:1,frame:state.frame,
              round:state.currentRound},state);
            writeFileSync(process.argv[1],JSON.stringify({format:poolFormat,snapshots:[snapshot]}));
            """,
            str(pool),
        ],
        check=True,
    )
    recipe = replace(
        starter("ppo"),
        seed=221,
        device="cpu",
        hiddenDim=8,
        workers=1,
        envsPerWorker=8,
        updates=2,
        stepsPerUpdate=3,
        horizonFrames=20,
        snapshotMaxFrames=1,
        snapshotPoolPath=str(pool),
        snapshotPoolSha256=hashlib.sha256(pool.read_bytes()).hexdigest(),
        sourceType="human_replay",
        snapshotSamplingMode="quota_bag",
        opponentMix={"lua": 1},
        luaDifficulties={"normal": 1, "hard": 1},
        freshStartRatio=0.5,
    )
    train_online(TrainingRun("ppo", recipe, tmp_path), 0)
    totals: Counter[str] = Counter()
    names = ("lua:normal", "lua:hard")
    updates = (tmp_path / "updates.jsonl").read_text().splitlines()
    assert len(updates) == 2
    for line in updates:
        metrics = json.loads(line)["metrics"]
        for metric in ("decisions", "fighting_frames"):
            totals[metric] += metrics[metric]
            assert sum(metrics[f"opponent_{metric}.{n}"] for n in names) == totals[metric]
            for name in names:
                fresh = metrics[f"opponent_fresh_{metric}.{name}"]
                snapshot = metrics[f"opponent_snapshot_{metric}.{name}"]
                assert metrics[f"opponent_{metric}.{name}"] == fresh + snapshot
    for kind in ("fresh", "snapshot"):
        assert sum(metrics[f"opponent_{kind}_decisions.{n}"] for n in names) > 0
