from dataclasses import asdict, replace
import json
from pathlib import Path
import pytest
import torch

from ml.networks import StateEncoder, Policy, export_weights
from ml.sampling.league import League, LeagueMember, Results
from ml.train.cli import main
from ml.train.league import role_weights, select_counters, align_stage_log
from ml.train.curricula import BalancedCurriculum
from ml.train.recipes import starter, write_snapshot, load_recipe


@pytest.mark.parametrize("step", [0, 2])
def test_interrupted_stage_retains_full_log_and_restores_only_saved_steps(tmp_path, step):
    raw = b'{"step":1}\n{"step":2}\n{"step":3}\n{"step":'
    (tmp_path / "updates.jsonl").write_bytes(raw)
    metric = b'{"kind":"increment","name":"train.updates","value":1}\n'
    (tmp_path / "metrics.jsonl").write_bytes(metric * 3)
    align_stage_log(tmp_path, step)
    assert next(tmp_path.glob("before-resume-*/updates.jsonl")).read_bytes() == raw
    assert len((tmp_path / "updates.jsonl").read_bytes().splitlines()) == step
    assert (tmp_path / "metrics.jsonl").read_bytes() == metric * step
    if step:
        assert json.loads((tmp_path / "report.json").read_bytes())["step"] == step


def test_population_weights_and_selection():
    members = {f"anchor-{i}": LeagueMember(f"a{i}.json", i, "anchor") for i in (1, 13)}
    members["history-1"] = LeagueMember("past.json", 5, "history")
    members["exploiter-1-13"] = LeagueMember("counter.json", 13, "exploiter")
    members["style-1"] = LeagueMember("a1.json", 1, "style", 0.9)
    weights = role_weights(members)
    no_counter = role_weights({k: m for k, m in members.items() if m.role != "exploiter"})
    assert sum(no_counter.values()) == pytest.approx(1)
    assert no_counter["anchor-1"] == pytest.approx(0.25)
    recipe = replace(starter("ppo"), opponentMix=weights, leagueMembers=members, pfsp=True)
    schedule = BalancedCurriculum(recipe).schedule(len(members))
    assert {s.opponent for s in schedule.take(len(members))} == set(members)
    assert sum(weights.values()) == pytest.approx(1)
    assert weights["anchor-1"] == weights["anchor-13"] == 0.175
    previous = {
        "members": {k: asdict(v) for k, v in members.items()},
        "results": {
            "anchor-13": {"win": 1, "loss": 8, "truncated": 0},
            "anchor-1": {"win": 10, "loss": 0, "truncated": 500},
            "history-1": {"win": 0, "loss": 99, "truncated": 0},
        },
    }
    assert select_counters(previous, [5, 1, 13], 1) == [13]


def test_pfsp_prefers_counters_ignores_time_limits_and_restores():
    members = {
        name: LeagueMember(name + ".json", 13, "anchor") for name in ["anchor-easy", "anchor-hard"]
    }
    base = {"anchor-easy": 1.0, "anchor-hard": 1.0}
    l = League(members, base, True)
    assert l.weights() == {"anchor-easy": 0.5, "anchor-hard": 0.5}
    for _ in range(8):
        l.record("anchor-easy", "win")
        l.record("anchor-hard", "loss")
    before = l.weights()
    for _ in range(100):
        l.record("anchor-easy", "truncated")
    assert before == l.weights()
    assert before["anchor-hard"] / before["anchor-easy"] == pytest.approx(0.91 / 0.11)
    assert Results(draw=30).estimate == 0.5
    assert League(members, base, True, l.state_dict()).state_dict() == l.state_dict()
    with pytest.raises(ValueError, match="checkpoint"):
        League(members, {**base, "anchor-easy": 4.0}, True, l.state_dict())


def test_league_cutoffs_and_resume(tmp_path: Path):
    actors = {}
    for char in [1, 13]:
        path = tmp_path / f"c{char}.json"
        model = Policy(StateEncoder(("self", "actions"), 8), char_id=char, macro_mode="generic")
        export_weights(model, path)
        actors[f"anchor-{char}"] = LeagueMember(str(path), char, "anchor", plannerMode="static")
    actors["style-13"] = replace(
        actors["anchor-13"], role="style", temperature=0.8, delayTemperature=0.4
    )
    recipe = replace(
        starter("ppo"),
        pfsp=True,
        leagueMembers=actors,
        opponentMix={k: 1.0 for k in actors},
        workers=1,
        envsPerWorker=2,
        hiddenDim=8,
        device="cpu",
        horizonFrames=2,
        stepsPerUpdate=5,
        lookaheadBlockSize=3,
        epochs=1,
        updates=1,
        youmuPlannerMode="static",
    )
    first = tmp_path / "run"
    path = write_snapshot(recipe, first)
    assert load_recipe(path) == recipe
    args = ["--recipe", str(path), "--out", str(first)]
    main(args)

    def read():
        summary = json.loads((first / "league.json").read_text())
        assert sum(summary["probabilities"].values()) == pytest.approx(1)
        assert all(x["win"] == x["loss"] == x["draw"] == 0 for x in summary["results"].values())
        return sum(x["truncated"] for x in summary["results"].values())

    n = read()
    assert n > 0
    main([*args, "--resume", str(first / "checkpoint.pt")])
    assert read() > n
    assert torch.load(first / "checkpoint.pt", weights_only=True)["league_state"]["members"] == {
        k: asdict(v) for k, v in actors.items()
    }
