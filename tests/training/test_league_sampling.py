import json
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from ml.networks import Policy, StateEncoder, export_weights, save_checkpoint
from ml.sampling.league import League, LeagueMember, Results
from ml.train import league
from ml.train.cli import main
from ml.train.curricula import BalancedCurriculum
from ml.train.league import add_tactic, eligible_counters, role_weights, select_counters
from ml.train.recipes import load_recipe, starter, write_snapshot
from ml.train.stages import align_stage_log, stage_cost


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


def test_resumed_cost_counts_only_new_updates(tmp_path):
    metrics = {"frames": 321, "decisions": 80, "update_wall_ms": 250}
    log = tmp_path / "updates.jsonl"
    log.write_text("".join(json.dumps({"step": i, "metrics": metrics}) + "\n" for i in range(1, 4)))
    assert stage_cost(tmp_path, 1, 3, 2.5) == {
        "fromStep": 1,
        "updates": 2,
        "elapsedSeconds": 2.5,
        "updateSeconds": 0.5,
        "frames": 642,
        "decisions": 160,
        "supervisedRows": 0,
    }
    with pytest.raises(ValueError, match="Missing"):
        stage_cost(tmp_path, 1, 4, 2.5)
    log.write_text(
        '{"algorithm":"bc","step":1,"metrics":{"train_ms":90,"batch_supervised_rows":45}}\n'
    )
    cost = stage_cost(tmp_path, 0, 1, 1.25)
    assert cost["updateSeconds"] == 0.09 and cost["supervisedRows"] == 45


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


def test_automatic_counters_check_readiness_and_allow_a_script_round(tmp_path: Path):
    for char in [1, 13]:
        folder = tmp_path / "anchors" / f"c{char}"
        folder.mkdir(parents=True)
        (folder / "bc_health.json").write_text(json.dumps({"passed": char == 13}))
    assert eligible_counters(tmp_path, [1, 13], False) == [13]
    assert eligible_counters(tmp_path, [1, 13], True) == [1, 13]
    assert select_counters({}, [13], 0) == []


@pytest.mark.parametrize(
    "original, flags, expected, seed",
    [
        (False, [], False, 537),
        (True, [], True, 537),
        (False, ["--pfsp"], True, 537),
        (True, ["--uniform", "--seed", "0"], False, 0),
        (False, ["--seed", "538"], False, 538),
        (False, ["--seed", "538", "--pfsp"], True, 538),
    ],
)
def test_refit_reuses_opponents_and_changes_only_requested_fields(
    tmp_path: Path, monkeypatch, original, flags, expected, seed
):
    source, dest = tmp_path / "source", tmp_path / "refit"
    (source / "main").mkdir(parents=True)
    checkpoint = source / "start.pt"
    checkpoint.write_bytes(b"starting weights")
    actor = source / "actor.json"
    actor.write_text("{}")
    members = {"anchor-5": LeagueMember(str(actor), 5, "anchor")}
    plan = replace(
        starter("ppo"),
        initWeights=str(checkpoint),
        leagueMembers=members,
        opponentMix={"anchor-5": 1.0},
        pfsp=original,
        seed=537,
    )
    league.write(source / "main/plan.json", asdict(plan))
    pool = {
        "members": asdict(plan)["leagueMembers"],
        "weights": plan.opponentMix,
        "digests": {"anchor-5": league.digest(actor)},
    }
    league.write(source / "pool.json", pool)
    runs = []
    monkeypatch.setattr(league, "train_stage", lambda *args: runs.append(args))
    cli = ["league", "refit", "--previous", str(source), "--out", str(dest)]
    monkeypatch.setattr(sys, "argv", cli + flags)
    league.main()
    assert runs == [(replace(plan, seed=seed, pfsp=expected), dest / "main", False)]
    assert league.read(dest / "pool.json") == pool


@pytest.mark.parametrize("flags", [["--uniform", "--pfsp"], ["--seed", "-1"]])
def test_refit_rejects_invalid_sampling_arguments(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["league", "refit", *flags])
    with pytest.raises(SystemExit, match="2"):
        league.main()


def test_two_generations_carry_frozen_scripts_and_verify_restarts(tmp_path: Path, monkeypatch):
    initial = tmp_path / "seed"
    anchor = tmp_path / "anchors/c5"
    plan = replace(
        starter("ppo"),
        blockIds=("self", "actions"),
        hiddenDim=8,
        device="cpu",
        criticMode="separate",
        cycleHead=True,
    )
    for folder in (initial, anchor):
        net = Policy(StateEncoder(plan.blockIds, 8), critic_mode="separate", cycle_head=True)
        write_snapshot(plan, folder)
        save_checkpoint(net, folder / "checkpoint.pt", algorithm="ppo")
        export_weights(net, folder / "actor.json")
    league.write(anchor / "plan.json", asdict(plan))
    league.write(
        anchor / "frozen.json",
        {
            "actor": league.digest(anchor / "actor.json"),
            "checkpoint": league.digest(anchor / "checkpoint.pt"),
        },
    )
    deck = [
        12,
        12,
        12,
        14,
        101,
        101,
        101,
        108,
        108,
        108,
        108,
        202,
        202,
        202,
        203,
        203,
        204,
        204,
        205,
        205,
    ]
    monkeypatch.setattr(league, "anchor_deck", lambda *_: deck)
    root = tmp_path / "series"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "league",
            "evolve",
            "--main",
            str(initial),
            "--root",
            str(tmp_path),
            "--out",
            str(root),
            "--generations",
            "2",
            "--main-updates",
            "1",
            "--counter-count",
            "0",
            "--both-sides",
            "--workers",
            "1",
            "--envs",
            "4",
            "--characters",
            "5",
            "--device",
            "cpu",
            "--tactic",
            "tools/tactics/safe-check.tactic.json",
            "--quiet",
        ],
    )
    league.main()
    first, second = (root / f"gen-{i:02}" for i in (1, 2))
    old = league.read(first / "pool.json")
    new = league.read(second / "pool.json")
    assert new["generation"] == 2 and new["counters"] == []
    assert set(new["members"]) == set(old["members"]) | {"history-02"}
    key = "exploiter-script-safe-check"
    assert old["digests"][key] == new["digests"][key]
    assert new["digests"]["history-02"] == league.digest(first / "main/actor.json")
    second_plan = load_recipe(second / "main/plan.json")
    assert second_plan.initWeights == str(first / "main/checkpoint.pt")
    assert second_plan.seed == 237 and second_plan.pfsp
    frozen = league.read(second / "main/frozen.json")
    assert frozen["cost"]["decisions"] == 4 * 128
    assert frozen["cost"]["elapsedSeconds"] >= frozen["cost"]["updateSeconds"] > 0
    league.main()
    assert league.read(second / "main/frozen.json") == frozen
    (first / "main/actor.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen model changed"):
        league.main()


@pytest.mark.parametrize("char,hybrid", [(6, False), (5, True)])
def test_validated_script_runs_in_league_worker(tmp_path: Path, char: int, hybrid: bool):
    path = tmp_path / "response.tactic.json"
    spec = {
        "name": "guard",
        "charId": char,
        "rules": [{"name": "low", "when": {}, "actions": ["LOW_GUARD"]}],
    }
    signature = sha256(json.dumps(spec, separators=(",", ":")).encode()).hexdigest()
    base = None
    if hybrid:
        actor = tmp_path / "fallback.json"
        export_weights(Policy(StateEncoder(("self", "actions"), 8)), actor)
        base = {"path": str(actor), "hash": sha256(actor.read_bytes()).hexdigest()}
    trial = {"wins": 2, "winsBySide": [1, 1], "controlWins": 1 if hybrid else None}
    doc = {
        "kind": "tactic-v1",
        "tactic": spec,
        "hash": signature,
        "base": base,
        "targetHash": "f" * 64,
        "targetTemperature": 0,
        "development": dict(seed=1, games=2, **trial),
        "validation": dict(seed=2, games=4, **trial),
    }
    path.write_text(json.dumps(doc), encoding="utf8")
    members = {}
    add_tactic(members, path)
    with pytest.raises(ValueError, match="Duplicate"):
        add_tactic(members, path)
    name = "exploiter-script-guard"
    with pytest.raises(ValueError, match="overridden"):
        replace(members[name], temperature=0.7)
    recipe = replace(
        starter("ppo"),
        pfsp=True,
        leagueMembers=members,
        leagueBothSides=True,
        opponentMix={name: 1.0},
        workers=1,
        envsPerWorker=2,
        hiddenDim=8,
        device="cpu",
        horizonFrames=3,
        stepsPerUpdate=6,
        lookaheadBlockSize=2,
        epochs=1,
        updates=1,
        youmuPlannerMode="static",
        deckPolicy="mainstream",
    )
    out = tmp_path / "run"
    main(["--recipe", str(write_snapshot(recipe, out)), "--out", str(out)])
    row = json.loads((out / "league.json").read_text())["results"][name]
    assert row["truncated"] > 0 and row["win"] == row["loss"] == row["draw"] == 0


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
