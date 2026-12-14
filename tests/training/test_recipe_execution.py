"""Cross-language tests for recipe execution and exported action timing."""

import json
import subprocess
from pathlib import Path

import pytest

from ml.datasets import BCDataset
from ml.networks import create_layout, load_checkpoint
from ml.rollout import SubprocessWorkerPool
from ml.sampling import EpisodeSpec
from ml.train.online import WORKER_SCRIPT, online_curriculum
from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun


def test_recipe_validation() -> None:
    default = starter("ppo")
    assert (default.basicHoldCadence, default.damageTakenWeight) == (1, 1.0)
    raw = json.loads(Path("ml/train/recipes/youmu_ppo_v1.json").read_text())
    for key, invalid in (
        ("basicHoldCadence", [False, 0, -1, 1.5]),
        ("damageTakenWeight", [True, 0, -1, float("nan"), float("inf")]),
    ):
        for value in invalid:
            with pytest.raises(ValueError, match=key):
                parse_recipe({**raw, key: value})


def test_cadence_worker_and_actor(tmp_path: Path) -> None:
    raw = json.loads(Path("ml/train/recipes/youmu_ppo_v1.json").read_text())
    recipe = parse_recipe(
        dict(raw, basicHoldCadence=4, damageTakenWeight=1.2, hiddenDim=8, device="cpu")
    )
    _, args = online_curriculum(recipe)
    assert args[args.index("--damage-taken-weight") + 1] == "1.2"
    with SubprocessWorkerPool(
        1,
        create_layout(recipe.blockIds),
        worker_script=WORKER_SCRIPT,
        worker_args=args,
        rewards=recipe.rewardTerms,
        horizon=16,
        gamma=recipe.gamma,
    ) as pool:
        pool.clients[0].reset({7: EpisodeSpec(0, "scripted")})
        pool.submit(0, [(7, 0, 0)])
        assert pool.receive(0)[0].duration_frames == 4

    run = TrainingRun("ppo", recipe, tmp_path)
    # Make WAIT deterministic for the replay exporter.
    run.model.state_dict()["macro_head.bias"][0] = 1000
    actor = tmp_path / "actor.json"
    run.save()
    assert load_checkpoint(tmp_path / "checkpoint.pt").basic_hold_cadence == 4
    assert json.loads(actor.read_text())["recipe"]["basicHoldCadence"] == 4
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """import {loadMacroModel} from './agents/neural/loader.ts';
            const backend = await loadMacroModel(process.argv[1]);
            if (backend.options.basicHoldCadence !== 4) throw Error('cadence');""",
            str(actor),
        ],
        check=True,
    )
    replays = tmp_path / "replays"
    subprocess.run(
        [
            "node",
            "tools/export-replay.ts",
            "--model",
            str(actor),
            "--p2-model",
            str(actor),
            "--max-frames",
            "40",
            "--seed",
            "3",
            "--verify",
            "--no-copy-to-game",
            "--out",
            str(replays / "3" / "match.rep"),
        ],
        check=True,
    )
    dataset = tmp_path / "dataset"
    result = subprocess.run(
        [
            "node",
            "ml/datasets/export-macro-dataset.ts",
            "--workers",
            "1",
            "--replays",
            str(replays),
            "--out",
            str(dataset),
            "--player-filter",
            "any",
            "--schema",
            "v2",
            "--basic-hold-cadence",
            "4",
        ],
        check=False,
        capture_output=True,
    )
    # An all-WAIT fixture intentionally fails the constant-column health gate.
    assert result.returncode == 1 and b"health gate" in result.stderr, result.stderr
    assert json.loads((dataset / "meta.json").read_text())["basicHoldCadence"] == 4
    with pytest.raises(ValueError, match="basicHoldCadence"):
        BCDataset.load(dataset)
    rows = BCDataset.load(dataset, basic_hold_cadence=4)
    assert rows.basic_hold_cadence == 4
    assert (dataset / "dt.u16").read_bytes() == b"\x04\x00" * len(rows)
