"""逐块与顺序抽样核对，并验证单槽补位、实派统计和中途存档。"""

import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from ml.sampling import EpisodeSpec
from ml.sampling.opponents import OpponentAssignment
from ml.train.curricula.balanced import BalancedCurriculum, LookaheadSchedule
from ml.train.online import train_online
from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun


def test_lookahead_default_and_validation():
    raw = json.loads(json.dumps(asdict(starter("ppo"))))
    assert raw.pop("lookaheadBlockSize") == parse_recipe(raw).lookaheadBlockSize == 0
    for bad in (True, -1, 2.5, "24", None):
        with pytest.raises(ValueError, match="lookaheadBlockSize"):
            parse_recipe(dict(raw, lookaheadBlockSize=bad))
    assert parse_recipe(dict(raw, lookaheadBlockSize=24)).lookaheadBlockSize == 24


def test_checkpoint_metadata_cost_and_tie_order():
    ids = {
        "a.json": 5,
        "b.json": 5,
        "c.json": 5,
        "d.json": 0,
        "e.json": 2,
        "f.json": 13,
        "g.json": 6,
        "h.json": 7,
    }
    a = OpponentAssignment(["lua"] * 4, ids, 2, block_counts={"b.json": 7, "c.json": 10})
    assert a.checkpoint_cost("lua") == 0
    for prefix in ("", "neural:"):
        assert [a.checkpoint_cost(prefix + n) for n in ids] == [1, 1, 2, 3, 3, 4, 5, 5]
        assert [a.checkpoint_cost(prefix + str(Path(n).resolve())) for n in ids] == [
            1,
            1,
            2,
            3,
            3,
            4,
            5,
            5,
        ]
    # 两个候选到目标成本 2 的距离相等，优先最早的抽样。
    assert a.select(0, [3, 1], 2) == 0
    assert a.costs == [3, 0, 0, 0]


def test_single_vacancy_removes_previous_cost_before_choosing():
    r = replace(starter("ppo"), workers=2, envsPerWorker=2, lookaheadBlockSize=3)
    s = LookaheadSchedule(r, BalancedCurriculum(r, frozen_characters={"a.json": 6}))
    heavy = EpisodeSpec(1, "neural:a.json")
    light = EpisodeSpec(2, "lua", "normal")
    s.pending = [(heavy, False), (light, False)]
    s.assignment.costs[:] = [5, 5, 0, 0]
    assert s.dispatch([1]) == {1: light}
    assert s.assignment.costs == [5, 0, 0, 0]
    assert s.dispatch([3]) == {3: heavy}
    assert s.assignment.costs == [5, 0, 0, 5]


def mixture(size):
    r = replace(
        starter("ppo"),
        lookaheadBlockSize=size,
        seed=321,
        device="cpu",
        hiddenDim=8,
        workers=3,
        envsPerWorker=4,
        opponentMix={"lua": 4, "neural:x.json": 1, "frozen": 4},
        frozenOpponents=("y.json", "z.json"),
        freshStartRatio=0.25,
    )
    # z 没有可用起点，抽取失败需要等到派发才计入未匹配。
    rows = [
        {"id": f"{char}-{i}", "opponent": str(char), "sourceType": r.sourceType}
        for char in (5, 13)
        for i in range(4)
    ]
    return r, BalancedCurriculum(r, rows, {"x.json": 13, "y.json": 5, "z.json": 7}, {"y.json": 10})


@pytest.mark.parametrize("size", [1, 7, 24, 32])
def test_exhausted_blocks_are_exact_permutations_and_only_dispatch_counts(size):
    r, c = mixture(size)
    _, legacy = mixture(size)
    scheduler = LookaheadSchedule(r, c)
    actual = []
    for slots in (range(12), [0], [10, 6, 7], [1], range(12), [2, 6], [7], [2]):
        actual.extend(scheduler.dispatch(slots).values())
        assert c.snapshots.episodes == len(actual)
        assert c.snapshots.matched == sum(s.anchor is not None for s in actual)
        assert c.snapshots.used == {s.anchor for s in actual if s.anchor is not None}
    while len(actual) < 4 * size or scheduler.pending:
        actual.extend(scheduler.dispatch([1]).values())
    for i in range(0, len(actual), size):
        assert Counter(actual[i : i + size]) == Counter(legacy.schedule(size).take(size))
    assert c.rng.getstate() == legacy.rng.getstate()
    assert c.snapshots.metrics() == legacy.snapshots.metrics()


def test_mid_block_weights_only_resume_and_next_blocks(tmp_path):
    r, c = mixture(24)
    scheduler = LookaheadSchedule(r, c)
    scheduler.dispatch(range(12))
    scheduler.dispatch([7])
    run = TrainingRun("ppo", r, tmp_path)
    run.lookahead_state = scheduler.state_dict()
    run.step = 3
    run.save()
    resumed = TrainingRun("ppo", r, tmp_path / "resume", resume=tmp_path / "checkpoint.pt")
    _, fresh = mixture(24)
    fresh.rng.seed(9999)
    restored = LookaheadSchedule(r, fresh, resumed.lookahead_state)
    for slots in [[1], [4, 7], [2, 5, 8], range(12)] * 5:
        assert scheduler.dispatch(slots) == restored.dispatch(list(reversed(slots)))
        assert scheduler.state_dict() == restored.state_dict()


def test_online_checkpoint_keeps_undispatched_specs(tmp_path):
    r = replace(
        starter("ppo"),
        lookaheadBlockSize=11,
        workers=2,
        envsPerWorker=2,
        device="cpu",
        hiddenDim=8,
        stepsPerUpdate=2,
        horizonFrames=1,
        opponentMix={"lua": 1},
    )
    run = TrainingRun("ppo", r, tmp_path)
    train_online(run, 0)
    data = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    metrics = json.loads((tmp_path / "report.json").read_text())["metrics"]
    assert sum(v for k, v in metrics.items() if k.startswith("opponent_episodes.")) == 12
    assert len(data["lookahead"]["pending"]) == 10
    ref = BalancedCurriculum(r)
    expected = ref.schedule(22).take(22)[12:]
    assert [EpisodeSpec(*row[:-1]) for row in data["lookahead"]["pending"]] == expected
    assert data["lookahead"]["rng"] == ref.rng.getstate()
    continued = TrainingRun("ppo", r, tmp_path / "resume", resume=tmp_path / "checkpoint.pt")
    train_online(continued, 0)
    state = continued.lookahead_state
    assert [EpisodeSpec(*row[:-1]) for row in state["pending"]] == ref.schedule(11).take(11)[2:]
    assert state["rng"] == ref.rng.getstate()
