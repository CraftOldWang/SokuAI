import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from ml.networks import Policy, StateEncoder, export_weights
from ml.sampling.league import League, LeagueMember, Results
from ml.train.cli import main
from ml.train.curricula import BalancedCurriculum
from ml.train.league import role_weights, select_counters
from ml.train.recipes import load_recipe, starter, write_snapshot
from ml.train.stages import align_stage_log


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
            "anchor-13": {"win": 1, "loss": 8, "timeout": 0},
            "anchor-1": {"win": 10, "loss": 0, "timeout": 500},
            "history-1": {"win": 0, "loss": 99, "timeout": 0},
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
        l.record("anchor-easy", "timeout")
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
        return sum(x["timeout"] for x in summary["results"].values())

    n = read()
    assert n > 0
    main([*args, "--resume", str(first / "checkpoint.pt")])
    assert read() > n
    assert torch.load(first / "checkpoint.pt", weights_only=True)["league_state"]["members"] == {
        k: asdict(v) for k, v in actors.items()
    }


def test_frozen_admission_rejects_weak_and_inconclusive_counters() -> None:
    from ml.train.admission import admission

    weak = ["win"] * 221 + ["loss"] * 2279
    assert not admission(weak, 1250, 0.5, 0.8)["accepted"]
    assert not admission(["win", "timeout"] * 10, 10, 0.5, 0.8)["accepted"]
    assert not admission(["double-ko", "draw"] * 10, 10, 0.5, 0.8)["accepted"]
    strong = ["win"] * 12 + ["loss"] * 4 + ["timeout", "draw", "double-ko", "double-ko"]
    report = admission(strong, 10, 0.6, 0.8)
    assert report["accepted"] and report["counts"]["loss"] == 4
    assert not admission(strong, 10, 0.61, 0.8)["accepted"]
    assert not admission(strong, 10, 0.6, 0.81)["accepted"]
    assert Results(double_ko=5).estimate == 0.5
    with pytest.raises(ValueError):
        admission(["win"], 1, 0.5, 0.8)


def test_paired_eval_uses_frozen_actors_in_both_seats(tmp_path: Path) -> None:
    import subprocess

    for char in (1, 5):
        actor = Policy(
            StateEncoder(("self", "actions"), 8),
            char_id=char,
            macro_mode="generic" if char == 1 else "youmu",
        )
        export_weights(actor, tmp_path / f"{char}.json")
    js = """
    import {pairedMatches} from './ml/train/paired-match.ts';
    console.log(JSON.stringify(await pairedMatches(process.argv[1],process.argv[2],1,101,2,'static',3)));
    """
    rows = json.loads(
        subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                js,
                str(tmp_path / "1.json"),
                str(tmp_path / "5.json"),
            ]
        )
    )
    assert rows == [
        {"seed": seed, "side": side, "outcome": "timeout"} for seed in (101, 102) for side in (0, 1)
    ]


@pytest.mark.parametrize("wins, admitted", [(1, False), (6, True)])
def test_evolve_admits_only_frozen_paired_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wins: int, admitted: bool
) -> None:
    import argparse

    from ml.train import league
    from ml.train.stages import digest, input_hashes, read, write

    source = tmp_path / "source"
    write_snapshot(replace(starter("ppo"), omitProjectileOwnerEmb=True), source)
    (source / "actor.json").write_text("target")
    (source / "checkpoint.pt").write_bytes(b"initial weights")

    def freeze(out: Path) -> None:
        recipe = load_recipe(out / "recipe.snapshot.json")
        write(out / "plan.json", asdict(recipe))
        inputs = input_hashes(recipe)
        write(out / "plan.inputs.json", inputs)
        (out / "actor.json").write_text(out.name)
        (out / "checkpoint.pt").write_bytes(b"checkpoint")
        write(
            out / "frozen.json",
            {
                "actor": digest(out / "actor.json"),
                "checkpoint": digest(out / "checkpoint.pt"),
                "inputSha256": inputs,
            },
        )

    anchor = tmp_path / "anchors/c1"
    plan = replace(starter("bc"), charId=1, macroMode="generic")
    write_snapshot(plan, anchor)
    write(anchor / "bc_health.json", {"passed": True})
    freeze(anchor)
    monkeypatch.setattr(league, "anchor_deck", lambda *_: list(range(20)))

    def train(recipe, out, quiet):
        write_snapshot(recipe, out)
        freeze(out)
        # Deliberately disagree with the qualification result.
        write(out / "league.json", {"results": {"history-01": {"win": int(not admitted)}}})

    def evaluate(command):
        assert command[1].endswith("paired-match.ts")
        assert (Path(command[2]).parent / "frozen.json").is_file()
        assert Path(command[3]) == source / "actor.json"
        return json.dumps(
            [
                {
                    "seed": int(command[5]) + i // 2,
                    "side": i % 2,
                    "outcome": "win" if i < wins else "loss",
                }
                for i in range(10)
            ]
        )

    monkeypatch.setattr(league, "train_stage", train)
    monkeypatch.setattr("ml.train.admission.subprocess.check_output", evaluate)
    league.evolve(
        argparse.Namespace(
            root=tmp_path,
            main=source,
            previous=None,
            out=None,
            seed=7,
            characters=[1],
            counters=[1],
            counter_count=1,
            counters_only=False,
            mirror_counter=False,
            experimental_bc=False,
            main_updates=1,
            counter_updates=1,
            quiet=False,
            pfsp=True,
            device="cpu",
            workers=1,
            envs=1,
            planner="static",
            eval_pairs=5,
            min_win_rate=0.5,
            min_decisive_rate=0.8,
        )
    )
    assert load_recipe(tmp_path / "gen-01/main/plan.json").omitProjectileOwnerEmb
    pool = read(tmp_path / "gen-01/pool.json")
    assert ("exploiter-01-1" in pool["members"]) == admitted
    assert pool["trials"]["1"]["counts"]["win"] == wins


def test_league_compact_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys

    from ml.train import league
    from ml.train.stages import digest, write

    manifests = tmp_path / "manifests"
    manifests.mkdir()
    manifest = manifests / "char-1.json"
    write(manifest, {})
    info = {"id": 1, "file": manifest.name, "sha256": digest(manifest), "count": 1}
    write(manifests / "index.json", {"characters": [info]})
    blocks = "self,actions,move-timing,projectile-threats"
    options = [
        "--planner",
        "static",
        "--dense-dtype",
        "f16",
        "--skip-legacy-v5",
        "--blocks",
        blocks,
    ]
    dest = tmp_path / "datasets/c1"
    meta = {
        "selectionManifestSha256": info["sha256"],
        "charId": 1,
        "totalReplays": 1,
        "emptyPerspectives": [],
        "totalMacroSteps": 10,
        "valid": 10,
        "exporterSemanticsVersion": 3,
        "planner": "static",
        "denseDtype": "f16",
        "legacyV5": False,
        "blockIds": blocks.split(","),
        "macroMode": "generic",
        "columnSha256": {"dense.f16": "pin"},
    }

    def export(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert command[command.index("--planner") : command.index("--out")] == options
        dest.mkdir()
        write(dest / "meta.json", meta)
        write(dest / "health.json", {"passed": True})
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(league.subprocess, "run", export)
    args = ["league", "export", "--root", str(tmp_path), "--characters", "1", *options]
    monkeypatch.setattr(sys, "argv", args)
    league.main()
    write(dest / "meta.json", {**meta, "exporterSemanticsVersion": 2})
    args[1] = "anchors"
    with pytest.raises(ValueError, match="exported perspectives"):
        league.main()
