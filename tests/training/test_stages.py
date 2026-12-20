from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from ml.train import stages
from ml.train.recipes import starter
from ml.train.run import TrainingRun


def test_stage_rejects_replaced_inputs(tmp_path: Path) -> None:
    data = tmp_path / "dataset"
    data.mkdir()
    paths = [data / "meta.json", tmp_path / "init.pt", tmp_path / "a.json", tmp_path / "b.json"]
    for path in paths:
        path.write_bytes(b"original")
    plan = replace(
        starter("ppo"),
        updates=1,
        datasetPath=str(data),
        initWeights=str(paths[1]),
        frozenOpponents=tuple(map(str, paths[2:])),
    )
    out = tmp_path / "run"

    def train(command: list[str], *, check: bool) -> None:
        stages.write(out / "report.json", {"step": 1})
        stages.write(out / "actor.json", {})
        (out / "checkpoint.pt").write_bytes(b"model")
        (out / "updates.jsonl").write_text('{"step":1,"metrics":{"update_wall_ms":1}}')

    with patch.object(stages.subprocess, "run", train):
        stages.train_stage(plan, out, False)
    stages.verify_frozen(out)
    assert stages.read(out / "frozen.json")["inputSha256"] == {
        str(path): stages.digest(path) for path in paths
    }
    for path in paths:
        path.write_bytes(b"replaced")
        with pytest.raises(ValueError, match="inputs changed"):
            stages.verify_frozen(out)
        with pytest.raises(ValueError, match="inputs changed"):
            stages.train_stage(plan, out, False)
        path.write_bytes(b"original")
    (out / "frozen.json").unlink()
    paths[0].write_bytes(b"changed before resume")
    with pytest.raises(ValueError, match="inputs changed"):
        stages.train_stage(plan, out, False)


def test_resume_preserves_elapsed_and_checkpoint_prefix(tmp_path: Path) -> None:
    plan = replace(starter("ppo"), device="cpu", hiddenDim=8, updates=2)
    run = TrainingRun("ppo", plan, tmp_path)
    metrics = {"frames": 30.0, "decisions": 4.0, "update_wall_ms": 125.0}

    def segment(command: list[str], *, check: bool) -> None:
        assert check
        run.step += 1
        run.writer.write(run.step, metrics)
        run.save()
        if run.step == 1:
            run.writer.write(2, {"frames": 999.0})
            raise InterruptedError
        assert command[-4:] == [
            "--resume",
            str(tmp_path / "checkpoint.pt"),
            "--override",
            "updates=1",
        ]

    with (
        patch.object(stages.subprocess, "run", segment),
        patch.object(stages, "perf_counter", side_effect=[1, 4, 100, 105]),
    ):
        with pytest.raises(InterruptedError):
            stages.train_stage(plan, tmp_path, True)
        stages.train_stage(plan, tmp_path, True)
        stages.train_stage(plan, tmp_path, True)

    cost = stages.read(tmp_path / "frozen.json")["cost"]
    assert cost["segmentElapsedSeconds"] == 5 and cost["cumulativeElapsedSeconds"] == 8
    assert cost["fromStep"] == cost["updates"] == 1
    assert (cost["frames"], cost["decisions"], cost["updateSeconds"]) == (30, 4, 0.125)
    total = stages.read(tmp_path / "frozen.json")["totalCost"]
    assert total["frames"] == 60 and total["elapsedSeconds"] == 8
    assert len(list(tmp_path.glob("before-resume-*"))) == 1
    with pytest.raises(ValueError, match="New plan"):
        stages.train_stage(replace(plan, updates=3), tmp_path, False)
    for file in ("actor.json", "checkpoint.pt"):
        path = tmp_path / file
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Frozen model changed"):
            stages.train_stage(plan, tmp_path, True)
        path.write_bytes(original)


@pytest.mark.parametrize("algorithm", ["ppo", "bc"])
def test_resume_after_last_save_before_publication(tmp_path: Path, algorithm: str) -> None:
    plan = replace(
        starter("bc" if algorithm == "bc" else "ppo"), updates=1, device="cpu", hiddenDim=8
    )
    stages.write(tmp_path / "plan.json", asdict(plan))
    run = TrainingRun(algorithm, plan, tmp_path)
    run.step = 1
    run.writer.write(1, {"train_ms": 50.0, "update_wall_ms": 70.0, "batch_supervised_rows": 42.0})
    if algorithm == "bc":
        run.best_f1 = {"checkpoint_step": 1, "val_attack_f1": 0.4, "min_batch_supervised_rows": 42}
    with (
        patch("ml.train.run.publish_model", side_effect=InterruptedError),
        pytest.raises(InterruptedError),
    ):
        run.save()
    (tmp_path / "report.json").unlink()
    (tmp_path / "actor.json").write_text("stale")
    with patch.object(stages.subprocess, "run", side_effect=AssertionError("unexpected retrain")):
        stages.train_stage(plan, tmp_path, False)
    stages.verify_frozen(tmp_path)
    assert stages.read(tmp_path / "report.json")["step"] == 1
    assert stages.read(tmp_path / "actor.json")["arch"] == "gru_macro"
    assert stages.read(tmp_path / "frozen.json")["cost"]["updates"] == 0
    if algorithm == "bc":
        assert stages.read(tmp_path / "validation.json")["best"] == run.best_f1
        assert stages.read(tmp_path / "bc_health.json")["checkpointStep"] == 1
        assert stages.stage_cost(tmp_path, 0, 1, 0)["supervisedRows"] == 42


def test_reject_incomplete_log(tmp_path: Path) -> None:
    (tmp_path / "updates.jsonl").write_text('{"step":2}\n')
    with pytest.raises(ValueError, match="checkpoint prefix"):
        stages.align_stage_log(tmp_path, 1)


def test_finalization_retains_earlier_bc_winner(tmp_path: Path) -> None:
    plan = replace(starter("bc"), device="cpu", hiddenDim=8, updates=2)
    stages.write(tmp_path / "plan.json", asdict(plan))
    run = TrainingRun("bc", plan, tmp_path)
    run.best_f1 = {"checkpoint_step": 1, "val_attack_f1": 0.5, "min_batch_supervised_rows": 90}
    run.best_loss = run.best_f1
    run.step = 1
    run.writer.write(1, {"train_ms": 3.0})
    run.save()
    winner = (tmp_path / "actor.json").read_bytes()
    run.step = 2
    run.model.state_dict()["macro_head.bias"][0] = 42
    run.writer.write(2, {"train_ms": 4.0})
    run.best_loss = {**run.best_f1, "checkpoint_step": 2}
    with (
        patch("ml.train.run.publish_model", side_effect=InterruptedError),
        pytest.raises(InterruptedError),
    ):
        run.save()
    (tmp_path / "actor.json").unlink()
    (tmp_path / "best_actor.json").write_bytes(b"stale")
    stages.train_stage(plan, tmp_path, False)
    assert (tmp_path / "actor.json").read_bytes() == winner
    assert stages.read(tmp_path / "bc_health.json")["checkpointStep"] == 1
    assert stages.read(tmp_path / "report.json")["step"] == 2
    stages.verify_frozen(tmp_path)

    assert (tmp_path / "best_actor.json").read_bytes() == winner
    assert (tmp_path / "best_loss.pt").read_bytes() == (tmp_path / "last.pt").read_bytes()
    for name in ("best_actor.json", "best_loss.pt"):
        path = tmp_path / name
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Frozen model changed"):
            stages.verify_frozen(tmp_path)
        path.unlink()
        with pytest.raises(ValueError, match="Frozen model changed"):
            stages.verify_frozen(tmp_path)
        path.write_bytes(original)


@pytest.mark.parametrize(
    "newline,tail",
    [(b"", b""), (b"\n", b'{"name":"rollout"}\n{"name":"train.updates"')],
)
def test_align_matching_report_and_unfinished_rollout(
    tmp_path: Path, newline: bytes, tail: bytes
) -> None:
    log = tmp_path / "updates.jsonl"
    metrics = tmp_path / "metrics.jsonl"
    row = b'{"step":1}'
    log.write_bytes(row + newline)
    (tmp_path / "report.json").write_bytes(row)
    complete = b'{"name":"rollout"}\n{"name":"train.updates"}\n'
    metrics.write_bytes(complete + tail)
    stages.align_stage_log(tmp_path, 1)
    assert metrics.read_bytes() == complete
    stages.align_stage_log(tmp_path, 1)
    assert len(list(tmp_path.glob("before-resume-*"))) == 1
    with log.open("ab") as stream:
        stream.write(b'{"step":2}\n')
    assert log.read_bytes() == row + b'\n{"step":2}\n'


@pytest.mark.parametrize("quiet", [True, False])
def test_reject_changed_runtime_before_resume(tmp_path: Path, quiet: bool) -> None:
    plan = replace(starter("ppo"), workers=8)
    with patch.object(stages.subprocess, "run", side_effect=InterruptedError) as launch:
        with pytest.raises(InterruptedError):
            stages.train_stage(plan, tmp_path, quiet)
        settings = stages.read(tmp_path / "runtime.json")
        assert settings["workers"] == (4 if quiet else 8)
        assert settings["quietCooldownMs"] == (150 if quiet else 0)
        with pytest.raises(ValueError, match="--quiet"):
            stages.train_stage(plan, tmp_path, not quiet)
        launch.assert_called_once()


def test_legacy_stage_checks_resolved_workers_before_resume(tmp_path: Path) -> None:
    plan = replace(starter("ppo"), workers=8)
    stages.write(tmp_path / "plan.json", asdict(plan))
    stages.write(tmp_path / "recipe.snapshot.json", asdict(stages.runtime_recipe(plan, True)))
    stages.write(tmp_path / "timing.json", {})
    with pytest.raises(ValueError, match="--quiet"):
        stages.train_stage(plan, tmp_path, False)
    assert not (tmp_path / "runtime.json").exists()
