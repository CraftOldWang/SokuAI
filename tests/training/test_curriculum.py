import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

import pytest
import torch
from training_fixtures import shard

from dashboard.render import render_dashboard
from dashboard.server import discover_runs
from ml.train import ppo, throttle
from ml.train.curricula import BalancedCurriculum
from ml.train.recipes import load_recipe, parse_recipe, starter
from ml.train.run import TrainingRun


def test_repeatable_sampling_difficulty_and_provenance():
    recipe = replace(starter("ppo"), opponentMix={"lua": 1, "selfplay": 1}, freshStartRatio=0)
    sources = [
        {"sourceType": recipe.sourceType, "id": "yes"},
        {"sourceType": "human_replay", "id": "no"},
    ]
    first = BalancedCurriculum(recipe, sources).schedule(128).take(128)
    assert first == BalancedCurriculum(recipe, sources).schedule(128).take(128)
    assert {row.anchor for row in first} == {"yes"}
    assert len({row.seed for row in first}) == 128
    assert {row.difficulty for row in first if row.opponent == "lua"} == set(recipe.luaDifficulties)
    assert all(row.difficulty is None for row in first if row.opponent == "selfplay")
    with pytest.raises(ValueError):
        BalancedCurriculum(recipe, sources[1:])


@pytest.mark.parametrize("mode", ["with_replacement", "quota_bag"])
@pytest.mark.parametrize("char_id", [0, 1, 6, 7])
def test_snapshot_learner_character(mode, char_id):
    recipe = replace(
        starter("ppo"),
        charId=char_id,
        macroMode="generic",
        opponentMix={"lua": 1},
        snapshotSamplingMode=mode,
        freshStartRatio=0,
    )
    legacy = {"sourceType": recipe.sourceType, "id": "0", "opponent": "5"}
    mismatch = dict(legacy, id="1", targetChar="5")
    match = dict(legacy, id="2", targetChar=str(char_id))
    curriculum = BalancedCurriculum(recipe, [legacy, mismatch, match])
    assert curriculum.schedule(1).take(1)[0].anchor == "2"
    with pytest.raises(ValueError, match="target character"):
        BalancedCurriculum(recipe, [legacy, mismatch])
    default = BalancedCurriculum(replace(recipe, charId=5), [legacy])
    assert default.schedule(1).take(1)[0].anchor == "0"


def test_optimizer_defaults_and_validation():
    data = json.loads(json.dumps(asdict(starter("bc"))))
    assert data.pop("optimizer") == "adamw"
    assert parse_recipe(data).optimizer == "adamw"
    for value in ["adam", "SGD", "", None]:
        with pytest.raises(ValueError, match="optimizer"):
            parse_recipe(dict(data, optimizer=value))


def test_critic_mode_defaults_and_validation():
    for algorithm in ("bc", "grpo", "ppo"):
        data = json.loads(json.dumps(asdict(starter(algorithm))))
        assert data.pop("criticMode") == "shared"
        assert parse_recipe(data).criticMode == "shared"
        for value in ("actor", "Separate", "", None, True):
            with pytest.raises(ValueError, match="criticMode"):
                parse_recipe(dict(data, criticMode=value))
        if algorithm == "ppo":
            assert parse_recipe(dict(data, criticMode="separate")).criticMode == "separate"
        else:
            with pytest.raises(ValueError, match="requires PPO"):
                parse_recipe(dict(data, criticMode="separate"))


def test_track2_recipes():
    recipes = Path("ml/train/recipes")
    bc = load_recipe(recipes / "youmu_bc_track2.json")
    ppo_recipe = load_recipe(recipes / "youmu_ppo_track2.json")
    assert (
        bc.blockIds
        == ppo_recipe.blockIds
        == (
            *starter("bc").blockIds,
            "combat-state",
            "move-timing",
            "projectile-threats",
        )
    )
    assert bc.recurrentSemantics == ppo_recipe.recurrentSemantics
    assert bc.hiddenDim == ppo_recipe.hiddenDim == 256
    assert (bc.bcLanes, bc.bcWindowSteps, bc.batchSize, bc.updates, bc.saveEvery) == (
        64,
        64,
        4096,
        6034,
        431,
    )
    assert bc.learningRate == 0.002 and bc.weightDecay == 0.0001
    assert bc.classWeights == (1.0,) * 28 + (4.0,) * 24 + (1.0,) * 3

    assert ppo_recipe.criticMode == "separate" and not ppo_recipe.allowFailedBcGate
    assert ppo_recipe.rewardTerms == ("winLoss", "damage")
    assert ppo_recipe.opponentMix == {
        "lua": 0.5,
        "frozen": 0.3,
        "neural:output/overnight-2026-12-13/runs/r4_bc_gate/actor.json": 0.2,
    }
    assert ppo_recipe.luaDifficulties == {"easy": 0.1, "normal": 0.6, "hard": 0.3}
    assert len(ppo_recipe.frozenOpponents) == 6
    assert sum("v3_4" in name for name in ppo_recipe.frozenOpponents) == 5
    assert sum("v5_3" in name for name in ppo_recipe.frozenOpponents) == 1
    assert (
        ppo_recipe.workers,
        ppo_recipe.envsPerWorker,
        ppo_recipe.stepsPerUpdate,
        ppo_recipe.minibatchSize,
        ppo_recipe.epochs,
        ppo_recipe.updates,
    ) == (8, 8, 128, 1024, 2, 100)
    assert (ppo_recipe.gaeMode, ppo_recipe.gaeLambda, ppo_recipe.gamma) == ("frame", 0.995, 0.997)
    assert (ppo_recipe.klCoef, ppo_recipe.entropyCoef, ppo_recipe.valueCoef) == (0.018, 0.01, 0.5)
    assert (ppo_recipe.learningRate, ppo_recipe.weightDecay) == (0.00015, 0.0001)
    assert (ppo_recipe.freshStartRatio, ppo_recipe.opponentTemperature) == (0.72, 0.55)

    u200 = load_recipe(recipes / "youmu_ppo_track2_u200.json")
    assert u200 == replace(
        ppo_recipe,
        opponentMix={
            "lua": 0.40,
            "neural:output/overnight-2026-12-13/runs/r4_bc_gate/actor.json": 0.05,
            "neural:models/iku_ppo_macro_v3_4_normal_final.json": 0.07,
            "neural:models/reimu_ppo_macro_v3_4_normal_final.json": 0.07,
            "neural:models/remilia_ppo_macro_v3_4_normal_final.json": 0.07,
            "neural:models/sakuya_ppo_macro_v3_4_normal_final.json": 0.07,
            "neural:models/yuyuko_ppo_macro_v3_4_normal_final.json": 0.07,
            "neural:models/youmu_ppo_macro_v5_3_final.json": 0.10,
            "neural:output/track2/runs/youmu_ppo_t2_p1/u100/actor.json": 0.10,
        },
        luaDifficulties={"normal": 0.5, "hard": 0.5},
        frozenOpponents=(),
        snapshotPoolPath="output/track2/human_snapshots/pool_u200.json",
        snapshotPoolSha256=u200.snapshotPoolSha256,
    )
    assert len(u200.snapshotPoolSha256) == 64 and int(u200.snapshotPoolSha256, 16) != 0
    pool = Path(u200.snapshotPoolPath)
    if pool.is_file():
        assert hashlib.sha256(pool.read_bytes()).hexdigest() == u200.snapshotPoolSha256


def test_u200_explicit_draws_ignore_frozen_fallback():
    recipe = load_recipe(Path("ml/train/recipes/youmu_ppo_track2_u200.json"))
    curriculum = BalancedCurriculum(replace(recipe, frozenOpponents=("unused.json",)))
    samples = curriculum.schedule(1024).take(1024)
    assert {sample.opponent for sample in samples} == set(recipe.opponentMix)
    assert {sample.difficulty for sample in samples if sample.opponent == "lua"} == {
        "normal",
        "hard",
    }
    expected = Random(recipe.seed)
    for sample in samples:
        (name,) = expected.choices(list(recipe.opponentMix), recipe.opponentMix.values())
        difficulty = expected.choices(["normal", "hard"])[0] if name == "lua" else None
        assert (sample.opponent, sample.difficulty, sample.seed) == (
            name,
            difficulty,
            expected.getrandbits(32),
        )


@pytest.mark.parametrize("optimizer", ["adamw", "sgd"])
def test_optimizer_and_dashboard_end_to_end(tmp_path, optimizer):
    recipe = replace(starter("ppo"), hiddenDim=8, optimizer=optimizer)
    run = TrainingRun("ppo", recipe, tmp_path / "check", None, None, None)
    assert isinstance(run.optimizer, torch.optim.AdamW if optimizer == "adamw" else torch.optim.SGD)
    path = tmp_path / "smoke"
    net = ppo.train(recipe, path, shard)
    assert json.loads((path / "recipe.snapshot.json").read_text())["optimizer"] == optimizer
    rows = [json.loads(row) for row in (path / "updates.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1]
    assert all(row["schemaVersion"] == 1 for row in rows)
    html = render_dashboard("smoke", path, path / "updates.jsonl")
    assert "Loss" in html and str(rows[-1]["metrics"]["loss"]) in html
    assert discover_runs(tmp_path, "smoke")[0][0]["updatesCount"] == 1
    repeat = ppo.train(recipe, tmp_path / "again", shard)
    for a, b in zip(net.parameters(), repeat.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("value", ["0", "-1", "1.1", "nan"])
def test_throttle_rejects_bad_gpu_fractions(value):
    with pytest.raises(argparse.ArgumentTypeError):
        throttle.fraction(value)


def test_snapshot_order_and_seeded_sequence_survive_reload(tmp_path):
    from ml.train.recipes import load_recipe, write_snapshot

    recipe = replace(
        starter("ppo"), opponentMix={"lua": 1}, luaDifficulties={"super": 1, "easy": 2}
    )
    saved = load_recipe(write_snapshot(recipe, tmp_path))
    assert list(saved.luaDifficulties) == ["super", "easy"]
    assert BalancedCurriculum(saved).schedule(64).take(64) == BalancedCurriculum(recipe).schedule(
        64
    ).take(64)


def test_balanced_worker_slots_keep_the_seeded_draws():
    """集中抽到通用对手时均摊到各进程，仍能按逻辑列号还原原始抽样。"""
    from ml.sampling.opponents import OpponentAssignment

    names = ["neural:rival.json"] * 20 + ["neural:youmu.json"] * 8 + ["lua"] * 4
    characters = {"rival.json": 7, "youmu.json": 5}
    plan = OpponentAssignment(names, characters, 8)
    order = plan.order
    assert order == OpponentAssignment(names, characters, 8).order
    assert sorted(order) == list(range(32))
    counts = [sum(i < 20 for i in order[j : j + 4]) for j in range(0, 32, 4)]
    assert sorted(counts) == [2] * 4 + [3] * 4
    assert OpponentAssignment(["lua"] * 32, characters, 8).order == list(range(32))
    # 两个进程同时结束一局，将新抽到的通用对手放进剩余开销较小的一侧。
    pair = OpponentAssignment(["lua"] * 8, characters, 2)
    pair.assign({0: "neural:rival.json"})
    assert pair.assign({1: "neural:rival.json", 4: "lua"}) == {4: 1, 1: 4}
