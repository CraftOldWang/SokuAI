import argparse
import json
from dataclasses import asdict, replace

import pytest
import torch
from training_fixtures import shard

from dashboard.render import render_dashboard
from dashboard.server import discover_runs
from ml.train import ppo, throttle
from ml.train.curricula import BalancedCurriculum
from ml.train.recipes import parse_recipe, starter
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


def test_optimizer_defaults_and_validation():
    data = json.loads(json.dumps(asdict(starter("bc"))))
    assert data.pop("optimizer") == "adamw"
    assert parse_recipe(data).optimizer == "adamw"
    for value in ["adam", "SGD", "", None]:
        with pytest.raises(ValueError, match="optimizer"):
            parse_recipe(dict(data, optimizer=value))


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
