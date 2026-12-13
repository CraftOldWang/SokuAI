"""验证 BC 的窗口均衡、多选延迟和检查点就绪报告。"""

import json
import math
from dataclasses import replace

import pytest
import torch

from dashboard.data import load_run
from ml.datasets import BCDataset
from ml.networks import Policy, StateEncoder
from ml.networks.policy import MACROS
from ml.train import bc
from ml.train.bc.health import write_health
from ml.train.bc.trainer import validate, windows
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

    assert write_health(tmp_path, metrics, 64)["passed"]
    checks = write_health(tmp_path, {**metrics, "val_attack_f1": 0.1}, 5)["checks"]
    assert not checks["val_attack_f1"]["passed"]
    assert not checks["min_batch_supervised_rows"]["passed"]
    missing = write_health(tmp_path, None, 64)
    assert not missing["passed"]
    assert missing["checks"]["val_nonzero_delay_recall"]["reason"] == "missing validation coverage"
    assert load_run(tmp_path)["bc_health"] == missing


def test_best_checkpoint_uses_attack_f1_and_logs_gate(tmp_path, monkeypatch):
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
    assert report["validation"]["best"]["val_attack_f1"] == 0.8
    assert report["bc_health"]["checks"]["val_attack_f1"]["passed"]
    assert not report["bc_health"]["checks"]["min_batch_supervised_rows"]["passed"]
    assert report["updates"][-1]["val_attack_f1"] == 0.1
    assert report["metrics"]["samples"]["train.val_attack_f1"] == [0.8, 0.1]
    assert report["metrics"]["samples"]["train.min_batch_supervised_rows"] == [4, 4]
