"""验证 BC 的窗口均衡、多选延迟和检查点就绪报告。"""

import json
import math
from dataclasses import replace

import pytest
import torch

from dashboard.data import load_run
from ml.datasets import BCDataset, mixed_batch
from ml.networks import Policy, StateEncoder
from ml.networks.policy import MACROS
from ml.train import bc
from ml.train.bc.health import write_health
from ml.train.bc.trainer import _select, validate, windows
from ml.train.cli import main
from ml.train.recipes import starter
from ml.train.run import TrainingRun


def test_default_windows_balance_supervision_without_a_sparse_tail(tmp_path):
    recipe = replace(starter("bc"), blockIds=("self",), hiddenDim=8, device="cpu")
    run = TrainingRun("bc", recipe, tmp_path)
    lengths = torch.tensor([64] * 70 + [9] * 65 + [199])
    size = int(lengths.sum())
    frame = torch.arange(size)
    starts = torch.zeros(size, dtype=torch.bool)
    starts[lengths.cumsum(0) - lengths] = True
    supervised = (frame % 5 != 0).float()
    data = BCDataset(
        torch.zeros(size, 29),
        torch.empty(size, 0, dtype=torch.long),
        torch.zeros(size, dtype=torch.long),
        torch.zeros(size, dtype=torch.long),
        supervised,
        episode_start=starts,
        frame_index=frame,
    )
    batches = list(windows(data, run))
    assert len(batches) == 3
    assert all(b.macro.shape == (64, 64) for b in batches)
    counts = [int(b.supervised.sum()) for b in batches]
    assert min(counts) > 1_000 and max(counts) - min(counts) <= 64
    sampled = [b.frame_index[b.supervised] for b in batches]
    assert torch.equal(torch.cat(sampled).sort().values, frame[supervised.bool()])
    assert torch.equal(next(windows(data, run, resume_at=1)).frame_index, batches[1].frame_index)
    assert not torch.equal(next(windows(data, run, cycle=1)).frame_index, batches[0].frame_index)
    cut = starts.cumsum(0)
    for batch in batches:
        rows = batch.frame_index
        real = ~batch.forced_rows | batch.supervised
        for lane, valid in zip(rows, real):
            assert cut[lane[valid]].unique().numel() <= 1


def test_separate_delay_average_and_optional_macro_weights(tmp_path):
    recipe = replace(
        starter("bc"),
        blockIds=("self",),
        hiddenDim=8,
        waitWeight=2.0,
        device="cpu",
        classWeights=tuple(3.0 if i == 28 else 1.0 for i in range(MACROS)),
    )
    model = Policy(StateEncoder(recipe.blockIds, recipe.hiddenDim))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.macro_head.bias[28] = 1.0
    n = 100
    mask = torch.zeros(n, MACROS, dtype=torch.uint8)
    mask[:, [0, 28]] = 1
    delay_mask = mask.clone()
    delay_mask[-1, 28] = 3
    macro = torch.zeros(n, dtype=torch.long)
    macro[-1] = 28
    delay = torch.zeros(n, dtype=torch.long)
    delay[-1] = 1
    dataset = BCDataset(
        torch.zeros(n, 29),
        torch.empty(n, 0, dtype=torch.long),
        macro,
        delay,
        torch.ones(n),
        macro_mask=mask,
        delay_mask=delay_mask,
    )
    log_partition = math.log(1 + math.e)
    assert bc.bc_loss(model, dataset).item() == pytest.approx(
        log_partition - 0.01 + 0.5 * math.log(2)
    )
    # 一次训练窗口覆盖全部标签，验证 WAIT 和动作类别权重实际进入训练损失。
    bc.train(replace(recipe, bcWindowSteps=n, epochs=1), tmp_path, dataset, model=model)
    logged = json.loads((tmp_path / "report.json").read_text())["metrics"]
    assert logged["policy_loss"] == pytest.approx(log_partition - 3 / (99 * 2 + 3))
    assert logged["multi_delay_loss"] == pytest.approx(math.log(2))


def _validation_fixture():
    recipe = replace(starter("bc"), blockIds=("projectiles",), hiddenDim=8, device="cpu")
    model = Policy(StateEncoder(recipe.blockIds, recipe.hiddenDim))
    with torch.no_grad():
        model.macro_head.weight.zero_()
        model.macro_head.bias.zero_()
        model.macro_head.bias[28] = 10
        final = model.delay_head.layers[-1]
        final.weight.zero_()
        final.bias.zero_()
        final.bias[1] = 10
    layout = model.encoder.layout
    dense = torch.zeros(4, layout.dense_dim + layout.capacity)
    dense[:3, layout.dense_dim] = 1
    tokens = torch.zeros(4, layout.token_dim, dtype=torch.long)
    tokens[:3, 0] = torch.tensor([1, 1, 2])
    macro_mask = torch.zeros(4, MACROS, dtype=torch.uint8)
    macro_mask[:, 0] = 1
    macro_mask[:3, 28] = 1
    return (
        recipe,
        model,
        BCDataset(
            dense,
            tokens,
            torch.tensor([28, 0, 28, 0]),
            torch.tensor([1, 0, 1, 0]),
            torch.ones(4),
            macro_mask=macro_mask,
            delay_mask=macro_mask * 3,
        ),
    )


def test_validation_counts_health_and_dashboard(tmp_path):
    recipe, model, data = _validation_fixture()
    run = TrainingRun("bc", recipe, tmp_path, model=model)
    metrics = validate(run, data)
    assert metrics["val_macro_acc"] == pytest.approx(0.75)
    assert metrics["val_attack_f1"] == pytest.approx(0.8)
    assert metrics["val_attack_recall"] == 1
    assert metrics["val_attack_precision"] == pytest.approx(2 / 3)
    assert metrics["val_nonzero_delay_recall"] == 1
    assert metrics["val_proj_attack_rate"] == 1
    assert metrics["val_noproj_attack_rate"] == 0.5
    assert metrics["projectile_vs_noproj_attack_ratio"] == 2

    assert not write_health(tmp_path, metrics, 64)["passed"]  # too few rows per group
    supported = validate(run, mixed_batch([data] * 10))
    assert write_health(tmp_path, supported, 64)["passed"]
    checks = write_health(tmp_path, {**metrics, "val_attack_f1": 0.1}, 5)["checks"]
    assert not checks["val_attack_f1"]["passed"]
    assert not checks["min_batch_supervised_rows"]["passed"]
    missing = write_health(tmp_path, None, 64)
    assert not missing["passed"]
    assert missing["checks"]["val_optional_nonzero_delay_f1"]["reason"] == "missing validation coverage"
    assert load_run(tmp_path)["bc_health"] == missing


def test_best_checkpoint_uses_attack_f1_and_logs_gate(tmp_path, monkeypatch):
    """批次覆盖不足时保留最高 F1，但不发布合格检查点。"""
    recipe, model, data = _validation_fixture()
    recipe = replace(recipe, updates=2, saveEvery=1, epochs=1)
    val = validate(TrainingRun("bc", recipe, tmp_path, model=model), data)
    candidates = iter(
        [
            {**val, "val_macro_acc": 0.6, "val_attack_f1": 0.8},
            {**val, "val_macro_acc": 0.9, "val_attack_f1": 0.1},
        ]
    )
    monkeypatch.setattr("ml.train.bc.trainer.validate", lambda *_: next(candidates))
    bc.train(recipe, tmp_path, data, val=data, model=model)
    checkpoint = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 1
    assert (tmp_path / "best_actor.json").exists()
    report = load_run(tmp_path)
    assert report["bc_health"]["gatePassed"] is False
    assert report["bc_health"]["best_gate"] is None
    assert not (tmp_path / "best_gate.pt").exists()
    assert (tmp_path / "best_f1.pt").read_bytes() == (tmp_path / "best.pt").read_bytes()
    assert report["validation"]["best"]["val_attack_f1"] == 0.8
    assert report["bc_health"]["checks"]["val_attack_f1"]["passed"]
    assert not report["bc_health"]["checks"]["min_batch_supervised_rows"]["passed"]
    assert report["updates"][-1]["val_attack_f1"] == 0.1
    assert report["metrics"]["samples"]["train.val_attack_f1"] == [0.8, 0.1]
    assert report["metrics"]["samples"]["train.min_batch_supervised_rows"] == [4, 4]


def test_gate_winner_beats_higher_f1_with_failed_projectile_ratio(tmp_path, monkeypatch):
    """第二次验证只有弹幕比率失败，即使 F1 更高也保留第一次的正式权重。"""
    recipe, model, data = _validation_fixture()
    recipe = replace(recipe, updates=2, saveEvery=1, epochs=1)
    metrics = validate(TrainingRun("bc", recipe, tmp_path, model=model), mixed_batch([data] * 10))
    a = {**metrics, "val_attack_f1": 0.37}
    b = {**metrics, "val_attack_f1": 0.39, "projectile_vs_noproj_attack_ratio": 2.01}
    candidates = iter([a, b])
    monkeypatch.setattr("ml.train.bc.trainer.validate", lambda *_: next(candidates))
    selected = bc.train(recipe, tmp_path, mixed_batch([data] * 16), val=data, model=model)

    gate = torch.load(tmp_path / "best_gate.pt", weights_only=True)
    f1 = torch.load(tmp_path / "best_f1.pt", weights_only=True)
    assert (gate["step"], f1["step"]) == (1, 2)
    assert (tmp_path / "checkpoint.pt").read_bytes() == (tmp_path / "best_gate.pt").read_bytes()
    actor = json.loads((tmp_path / "actor.json").read_text())
    bias = gate["weights"]["macro_head.bias"]
    assert not torch.equal(bias, f1["weights"]["macro_head.bias"])
    assert actor["weights"]["macro_head.bias"] == bias.tolist()
    assert torch.equal(selected.macro_head.bias, bias)
    report = load_run(tmp_path)
    assert [row["val_gate_passed"] for row in report["updates"]] == [1, 0]
    for summary in (report["validation"], report["bc_health"]):
        assert summary["gatePassed"] is True
        assert summary["best_gate"]["val_attack_f1"] == 0.37
        assert summary["best_f1"]["val_attack_f1"] == 0.39
    health = report["bc_health"]
    assert health["checkpointStep"] == 1 and health["passed"]
    assert len(health["checks"]) == 6 and all(c["passed"] for c in health["checks"].values())


def test_best_loss_is_independent_and_keeps_earlier_ties_on_resume(tmp_path):
    recipe, model, data = _validation_fixture()
    run = TrainingRun("bc", recipe, tmp_path, model=model)
    run.min_batch_supervised_rows = 64
    metrics = validate(run, mixed_batch([data] * 10))
    for step, loss, f1, ratio in [(1, 1.3, 0.37, 1), (2, 1.1, 0.41, 0.4), (3, 0.95, 0.39, 0.4)]:
        run.step = step
        _select(
            run,
            {
                **metrics,
                "val_loss": loss,
                "val_attack_f1": f1,
                "projectile_vs_noproj_attack_ratio": ratio,
            },
        )
        run.save()

    best = torch.load(tmp_path / "best_loss.pt", weights_only=True)
    assert best["step"] == best["best_loss"]["checkpoint_step"] == 3
    assert best["best_loss"]["val_loss"] == 0.95
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=True)["step"] == 1
    assert torch.load(tmp_path / "best_f1.pt", weights_only=True)["step"] == 2

    resumed = TrainingRun("bc", recipe, tmp_path, resume=tmp_path / "last.pt")
    resumed.step += 1
    _select(resumed, {**metrics, "val_loss": 0.95})
    resumed.save()
    assert torch.load(tmp_path / "best_loss.pt", weights_only=True)["step"] == 3


@pytest.mark.parametrize("flag", ["passed", "gatePassed"])
def test_ppo_rejects_failed_bc_before_loading_weights(tmp_path, capsys, flag):
    """两种报告字段均可拦截目录和文件形式的 PPO 启动，且不创建输出目录。"""
    source = tmp_path / "bc"
    source.mkdir()
    (source / "bc_health.json").write_text(json.dumps({flag: False}))
    out = tmp_path / "ppo"
    for path in (source, source / "checkpoint.pt"):
        with pytest.raises(SystemExit) as error:
            main(
                [
                    "--recipe",
                    "ml/train/recipes/youmu_ppo_v1.json",
                    "--out",
                    str(out),
                    "--init-weights",
                    str(path),
                ]
            )
        assert error.value.code == 2
        assert "BC Gate #2 failed" in capsys.readouterr().err
        assert not out.exists()


def test_ppo_explicit_failed_gate_override(tmp_path, monkeypatch):
    """显式放行合成数据时，目录解析为正式权重，且覆盖项保存在配方中。"""
    recipe, model, data = _validation_fixture()
    source = tmp_path / "bc"
    bc.train(recipe, source, data, model=model)
    out = tmp_path / "ppo"
    monkeypatch.setattr("ml.train.cli.train_online", lambda run, flags: run.save())
    main(
        [
            "--recipe",
            "ml/train/recipes/youmu_ppo_v1.json",
            "--out",
            str(out),
            "--init-weights",
            str(source),
            "--override",
            "allowFailedBcGate=true",
            "--override",
            'blockIds=["projectiles"]',
            "--override",
            "hiddenDim=8",
            "--override",
            "device=cpu",
        ]
    )
    assert json.loads((out / "recipe.snapshot.json").read_text())["allowFailedBcGate"] is True
    assert (source / "actor.json").read_bytes() == (out / "actor.json").read_bytes()
