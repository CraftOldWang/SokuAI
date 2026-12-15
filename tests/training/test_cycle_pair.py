"""切卡对照应保持录像来源、训练步数和采样设置一致。"""

import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml.train.recipes import starter
from ml.train.stages import read, write
from tools import cycle_pair


def sources(root):
    result = []
    for cycle in (False, True):
        data = root / str(cycle)
        demo = data / "demo"
        demo.mkdir(parents=True)
        cfg = {
            "cycleHead": cycle,
            "selectionManifestSha256": "same",
            "actionsFingerprint": "v1",
            "layoutFingerprint": "layout",
            "basicHoldCadence": 4,
            "holdCadence": 4,
            "macroMode": "youmu",
            "replayIds": ["a", "b"],
            "episodes": [
                {"group": k, "replayId": k, "side": 0, "round": 1, "frames": 100}
                for k in ("a", "b")
            ],
            "totalMacroSteps": 30 + cycle,
            "totalFightingFrames": 200,
            "totalReplays": 2,
        }
        write(data / "meta.json", cfg)
        write(
            demo / "meta.json",
            {
                **cfg,
                "manifestSha256": "same",
                "actionFingerprint": "v1",
                "trainReplays": 1,
                "validationReplaysExcluded": 1,
                "warmupDecisions": 10,
                "rows": 3 + cycle,
            },
        )
        result.append((data, demo))
    return result


def test_pair_checks_source_but_allows_different_decision_lengths(tmp_path):
    inputs = sources(tmp_path)
    aligned = cycle_pair.check_sources(inputs, 7)
    assert aligned["conditional"]["decisions"] == 31
    assert aligned["ordinary"]["decisions"] == 30
    path = inputs[1][0] / "meta.json"
    changed = read(path)
    changed["episodes"][0]["side"] = 1
    write(path, changed)
    with pytest.raises(ValueError, match="Different replay"):
        cycle_pair.check_sources(inputs, 7)


def test_pair_uses_fixed_bc_step_and_interleaves_same_budget(tmp_path, monkeypatch):
    inputs = sources(tmp_path)
    bc = replace(starter("bc"), cycleHead=True, datasetPath=str(inputs[1][0]), initWeights="")
    ppo = replace(
        starter("ppo"), cycleHead=True, demoPath=str(inputs[1][1]), workers=2, envsPerWorker=8
    )
    monkeypatch.setattr(cycle_pair, "load_recipe", lambda f: bc if f == Path("bc") else ppo)
    out = tmp_path / "run"
    out.mkdir()
    for name in ("ordinary", "conditional"):
        write(out / (name + "-health.json"), {"passed": True})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cycle_pair",
            "--bc",
            "bc",
            "--ppo",
            "ppo",
            "--ordinary-data",
            str(inputs[0][0]),
            "--ordinary-demo",
            str(inputs[0][1]),
            "--out",
            str(out),
            "--workers",
            "4",
            "--seeds",
            "1",
            "2",
        ],
    )

    def stage(plan, folder, quiet):
        assert not quiet and not plan.quietCooldownMs
        if plan.algorithm == "bc":
            folder.mkdir(parents=True)
            (folder / "last.pt").write_bytes(b"last")

    run = Mock(side_effect=stage)
    monkeypatch.setattr(cycle_pair, "train_stage", run)
    cycle_pair.main()
    assert run.call_count == 6
    plans = [call.args[0] for call in run.call_args_list[2:]]
    assert [(q.seed, q.cycleHead) for q in plans] == [(1, False), (1, True), (2, True), (2, False)]
    for q in plans:
        name = "conditional" if q.cycleHead else "ordinary"
        assert Path(q.initWeights) == out / name / "bc" / "last.pt"
        assert q.workers == q.envsPerWorker == 4
        assert not q.allowFailedBcGate
        assert q.demoPath == str(inputs[int(q.cycleHead)][1])
        assert q.stepsPerUpdate == ppo.stepsPerUpdate and q.updates == ppo.updates
