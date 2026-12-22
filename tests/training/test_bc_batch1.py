"""Regression tests for calibrated BC validation and continuous round windows."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from contracts import load_action_contract
from ml.datasets import BCDataset
from ml.networks import create_layout, fingerprints
from ml.networks.policy import MACROS
from ml.train.bc.health import evaluate_health
from ml.train.bc.trainer import train_updates, validate, windows
from ml.train.cli import main
from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun


@pytest.mark.parametrize("legacy", [False, True])
def test_human_calibration(tmp_path: Path, legacy: bool) -> None:
    blocks = (
        ("self", "projectiles", "projectile-threats") if legacy else ("self", "projectile-threats")
    )
    recipe = replace(starter("bc"), blockIds=blocks, hiddenDim=8, device="cpu", bcWindowSteps=13)
    run = TrainingRun("bc", recipe, tmp_path)
    layout = run.model.encoder.layout
    dense = torch.zeros(81, layout.dense_dim + layout.capacity)
    dense[:40, -layout.capacity - 100] = 0.1
    tokens = torch.zeros(81, layout.token_dim, dtype=torch.long)
    if legacy:
        dense[:10, layout.dense_dim] = 1
        tokens[:20, 0] = 1
    macro = torch.zeros(81, dtype=torch.long)
    macro[:4] = macro[40:51] = macro[80] = 28
    mask = torch.nn.functional.one_hot(macro, MACROS).byte()
    with torch.no_grad():
        for param in run.model.parameters():
            param.zero_()
        run.model.get_parameter("delay_head.layers.2.bias")[1] = 2
    data = BCDataset(
        dense,
        tokens,
        macro,
        torch.arange(81) % 2,
        torch.ones(81),
        macro_mask=mask,
        delay_mask=mask * 3,
        forced=torch.arange(81) == 80,
    )
    m = validate(run, data)
    assert m["val_proj_support"] == m["val_noproj_support"] == 40
    for group in ("proj", "noproj"):
        assert m[f"val_{group}_attack_precision"] == m[f"val_{group}_attack_recall"] == 1
    assert m["projectile_vs_noproj_attack_ratio"] == pytest.approx(4 / 11)
    assert m["human_projectile_vs_noproj_attack_ratio"] == pytest.approx(4 / 11)
    assert m["relative_projectile_vs_noproj_attack_ratio"] == 1
    if legacy:
        assert m["legacy_val_proj_support"] == 10
        assert m["legacy_human_projectile_vs_noproj_attack_ratio"] == pytest.approx(0.4 / (11 / 70))
    assert evaluate_health(m, 64)["passed"]
    for key, value in (
        ("human_projectile_vs_noproj_attack_ratio", 0),
        ("val_noproj_attack_rate", 0),
        ("val_proj_support", 19),
        ("projectile_vs_noproj_attack_ratio", 0.8),
        ("val_optional_nonzero_delay_f1", 0.14),
        ("val_multi_delay_exact_acc", 0.49),
    ):
        assert not evaluate_health({**m, key: value}, 64)["passed"]


def test_delay_choices_and_split_losses(tmp_path: Path) -> None:
    recipe = replace(
        starter("bc"),
        blockIds=("self",),
        hiddenDim=8,
        device="cpu",
        bcWindowSteps=2,
        classWeights=tuple(2.0 if i == 28 else 1.0 for i in range(MACROS)),
    )
    run = TrainingRun("bc", recipe, tmp_path)
    with torch.no_grad():
        for param in run.model.parameters():
            param.zero_()
        run.model.get_parameter("macro_head.bias")[28] = 1
        run.model.get_parameter("delay_head.layers.2.bias")[1] = 1
    mask = torch.zeros(6, MACROS, dtype=torch.uint8)
    mask[:, [0, 28]] = 1
    # Predicted buckets 1,1,0,1,14,1. Row 4 has two nonzero choices, row 5 only one.
    bits = torch.tensor([3, 3, 16385, 18, 16384, 3], dtype=torch.int32)
    data = BCDataset(
        torch.zeros(6, 29),
        torch.empty(6, 0, dtype=torch.long),
        torch.tensor([28, 0, 0, 28, 28, 28]),
        torch.tensor([1, 0, 14, 4, 14, 1]),
        torch.tensor([1.0, 0.5, 1.0, 1.0, 1.0, 1.0]),
        macro_mask=mask,
        delay_mask=bits[:, None] * mask,
        forced=torch.arange(6) == 5,
    )
    m = validate(run, data)
    assert m["val_nonzero_delay_recall"] == 3 / 4
    assert m["val_multi_delay_support"] == 4
    assert m["val_multi_delay_exact_acc"] == 1 / 4
    assert m["val_delay_mae_frames"] == (1 + 14 + 3) / 4
    assert m["val_optional_nonzero_delay_support"] == 2
    for stat in ("precision", "recall", "f1"):
        assert m["val_optional_nonzero_delay_" + stat] == 0.5
    assert m["val_joint_macro_delay_acc"] == 2 / 5
    z = math.log1p(math.e)
    assert m["val_macro_loss"] == pytest.approx(z - 3 / 5)
    assert m["val_delay_loss"] == pytest.approx((3 * z - 1 + math.log(2)) / 4)
    assert m["val_loss"] == pytest.approx(m["val_macro_loss"] + 0.5 * m["val_delay_loss"])
    assert m["val_weighted_loss"] == pytest.approx(z - 6 / 8 + 0.5 * (5 * z - 2 + math.log(2)) / 6)
    unweighted = replace(
        data, supervision_mask=torch.ones(6, dtype=torch.bool), weights=torch.zeros(6)
    )
    assert validate(run, unweighted) == m
    single = validate(run, data.select(torch.tensor([4])))
    assert single["val_nonzero_delay_recall"] == 1
    assert single["val_optional_nonzero_delay_support"] == single["val_delay_loss"] == 0
    assert single["val_multi_delay_support"] == 0


def test_round_memory_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = replace(
        starter("bc"),
        blockIds=("self",),
        hiddenDim=8,
        device="cpu",
        bcStatefulWindows=True,
        bcLanes=1,
        bcWindowSteps=2,
        updates=3,
        epochs=1,
    )
    assert recipe.recurrentSemantics["resetOnRound"]
    run = TrainingRun("bc", recipe, tmp_path)
    data = BCDataset(
        torch.randn(6, 29),
        torch.empty(6, 0, dtype=torch.long),
        torch.zeros(6, dtype=torch.long),
        torch.zeros(6, dtype=torch.long),
        torch.ones(6),
        round_index=torch.tensor([0, 0, 0, 1, 1, 1]),
        frame_index=torch.arange(6),
    )
    batches = list(windows(data, run))
    assert [b.episode_start.tolist() for b in batches if b.episode_start is not None] == [
        [[True, False]],
        [[False, True]],
        [[False, False]],
    ]
    # A single trailing frame must not form a tiny update. Resume uses window indices.
    tail = data.select(torch.arange(5))
    packed = list(tail.match_windows(1, 4, 7, run.device, reset_round=True))
    assert [b.macro.shape[1] for b in packed] == [3, 2]
    torch.testing.assert_close(
        next(tail.match_windows(1, 4, 7, run.device, reset_round=True, resume_at=1)).frame_index,
        packed[1].frame_index,
    )
    original = run.model.encoder.sequence
    states: list[Tensor] = []

    def record(
        dense: Tensor, tokens: Tensor, hidden: Tensor, reset: Tensor, forced: Tensor
    ) -> tuple[Tensor, Tensor]:
        assert not hidden.requires_grad
        if states:
            torch.testing.assert_close(hidden, states[-1])
            assert hidden.abs().sum() > 0
        features, final = original(dense, tokens, hidden, reset, forced)
        if len(states) == 1:
            _, cold = original(
                dense[1:], tokens[1:], torch.zeros_like(hidden), reset[1:], forced[1:]
            )
            torch.testing.assert_close(final, cold)
        states.append(final.detach())
        return features, final

    monkeypatch.setattr(run.model.encoder, "sequence", record)
    train_updates(run, data)
    assert len(states) == 3
    resumed = TrainingRun("bc", recipe, tmp_path, resume=tmp_path / "checkpoint.pt")
    assert resumed.sequence_cursor is not None
    cycle, offset, saved = resumed.sequence_cursor
    assert (cycle, offset) == (0, 3)
    torch.testing.assert_close(saved, states[-1])


def test_match_tail_preserves_supervision_and_resume() -> None:
    n = 257
    data = BCDataset(
        torch.zeros(n, 1),
        torch.empty(n, 0, dtype=torch.long),
        torch.zeros(n, dtype=torch.long),
        torch.zeros(n, dtype=torch.long),
        torch.ones(n),
        frame_index=torch.arange(n),
        episode_start=torch.arange(n) == 0,
    )
    device = torch.device("cpu")
    batches = list(data.match_windows(1, 128, 7, device, reset_round=False))
    assert [int(b.supervised.sum()) for b in batches] == [128, 65, 64]
    assert torch.equal(
        torch.cat([b.frame_index.flatten() for b in batches if b.frame_index is not None]),
        torch.arange(n),
    )
    last = next(data.match_windows(1, 128, 7, device, resume_at=2))
    torch.testing.assert_close(last.frame_index, batches[-1].frame_index)


def test_dash_forward_repeat_weight(tmp_path: Path) -> None:
    dash = load_action_contract().macroNames.index("DASH_FORWARD")
    _write_holds(tmp_path, [dash, dash, dash, dash, 0, dash], [1] * 6, boundary=3)
    data = BCDataset.load(tmp_path, repeat_weight=0.4, demo_weight=2.0)
    assert data.weights.tolist() == pytest.approx([2.0, 0.8, 0.8, 2.0, 2.0, 2.0])


def test_hold_repeat_and_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = json.loads(json.dumps(asdict(starter("bc"))))
    del raw["bcStatefulWindows"], raw["bcRepeatWeight"]
    old = parse_recipe(raw)
    assert not old.carry_bc_state and old.bcRepeatWeight == 1
    for key, value in (
        ("bcStatefulWindows", 1),
        ("bcRepeatWeight", True),
        ("bcRepeatWeight", -1),
        ("bcRepeatWeight", 1.1),
    ):
        with pytest.raises(ValueError, match=key):
            parse_recipe({**raw, key: value})
    recipe = parse_recipe({**raw, "bcRepeatWeight": 0.5, "bcStatefulWindows": True})
    # Exercise both occurrences of every action, then a boundary and a forced hold.
    macros = [i for i in range(MACROS) for _ in range(2)] + [0] * 4
    n = len(macros)
    _write_holds(tmp_path, macros, [1] * (n - 2) + [9, 1], boundary=n - 3)
    data = BCDataset.load(tmp_path, repeat_weight=recipe.bcRepeatWeight)
    expected = [1.0] * n
    for hold in (*range(5), 11, *range(13, 21), 53):
        expected[2 * hold + 1] = 0.5
    assert data.weights.tolist() == expected
    config = tmp_path / "recipe.json"
    config.write_text(
        json.dumps({**raw, "blockIds": ["self"], "datasetPath": str(tmp_path), "device": "cpu"})
    )
    captured: list[BCDataset] = []
    monkeypatch.setattr(
        "ml.train.cli.train_updates", lambda run, train, val: captured.append(train)
    )
    main(
        [
            "--recipe",
            str(config),
            "--out",
            str(tmp_path / "out"),
            "--override",
            "bcRepeatWeight=0.5",
        ]
    )
    torch.testing.assert_close(captured[0].weights, data.weights)


def _write_holds(tmp_path: Path, macros: list[int], flags: list[int], boundary: int) -> None:
    layout = create_layout(("self",))
    n = len(macros)
    meta = {
        "blockIds": layout.block_ids,
        "macroMode": "youmu",
        "actionsFingerprint": fingerprints()["actionsFingerprint"],
        "layoutFingerprint": layout.fingerprint,
        "totalMacroSteps": n,
        "macroCount": MACROS,
        "delayBuckets": list(range(16)),
        "forcedFlag": 8,
        "episodes": [{"start": 0, "group": 1}, {"start": boundary, "group": 1}],
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    (tmp_path / "dense.f32").write_bytes(bytes(n * layout.dense_dim * 4))
    (tmp_path / "tokens.i32").write_bytes(b"")
    (tmp_path / "targets.u16").write_bytes(b"".join(i.to_bytes(2, "little") for i in macros))
    (tmp_path / "flags.u8").write_bytes(bytes(flags))
    (tmp_path / "macro_masks.u8").write_bytes(bytes([1]) * MACROS * n)
    (tmp_path / "delay_masks.u16").write_bytes(bytes([1, 0]) * MACROS * n)
