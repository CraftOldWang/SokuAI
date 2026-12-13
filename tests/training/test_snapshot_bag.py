"""Quota coverage, opponent compensation, and weights-only checkpoint resumption."""

import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from ml.sampling.snapshots import SnapshotBag
from ml.train.curricula.balanced import BalancedCurriculum, LookaheadSchedule
from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun


def _pool():
    return [
        {
            "id": f"{character}-{i}",
            "sourceType": "human_replay",
            "category": "combo" if i % 3 == 0 else "guard",
            "opponent": str(character),
        }
        for character, size in ((0, 58), (2, 76), (5, 79), (6, 60), (7, 47), (13, 40))
        for i in range(size)
    ]


def _recipe(**overrides):
    return replace(
        starter("ppo"),
        **{
            "seed": 221,
            "snapshotSamplingMode": "quota_bag",
            "sourceType": "human_replay",
            "freshStartRatio": 0,
            "opponentMix": {"lua": 65, **{f"neural:{c}.json": 7 for c in (0, 2, 6, 7, 13)}},
            "device": "cpu",
            "hiddenDim": 8,
            "workers": 2,
            "envsPerWorker": 2,
            **overrides,
        },
    )


def _curriculum(recipe, **kwargs):
    return BalancedCurriculum(recipe, _pool(), {f"{c}.json": c for c in (0, 2, 6, 7, 13)}, **kwargs)


def test_recipe_defaults_and_quota_validation():
    raw = json.loads(json.dumps(asdict(starter("ppo"))))
    for name in (
        "snapshotSamplingMode",
        "snapshotCategoryQuotas",
        "snapshotCharacterQuotas",
        "snapshotMaxFrames",
    ):
        raw.pop(name)
    assert parse_recipe(raw).snapshotSamplingMode == "with_replacement"
    configured = {
        **raw,
        "snapshotSamplingMode": "quota_bag",
        "snapshotCategoryQuotas": {"combo": 20.5},
        "snapshotCharacterQuotas": {"5": 15},
        "snapshotMaxFrames": 80,
    }
    assert parse_recipe(configured).snapshotMaxFrames == 80
    for key, value in (
        ("snapshotSamplingMode", "stratified"),
        ("snapshotCategoryQuotas", {"combo": 0}),
        ("snapshotCategoryQuotas", {"combo": float("inf")}),
        ("snapshotCharacterQuotas", {"20": 12}),
        ("snapshotCharacterQuotas", {"5": True}),
        ("snapshotMaxFrames", True),
        ("snapshotMaxFrames", -1),
    ):
        with pytest.raises(ValueError, match=key):
            parse_recipe({**configured, key: value})


def test_bag_permutations_and_restore():
    ids = [str(i) for i in range(80)]
    bag = SnapshotBag(ids, seed=3)
    assert {bag.draw() for _ in ids} == set(ids)
    assert bag.cycle == 0 and bag.cursor == 80
    state = bag.state_dict()
    restored = SnapshotBag(ids, seed=4)
    restored.restore(state)
    second = [bag.draw() for _ in ids]
    assert second == [restored.draw() for _ in ids]
    assert second != state["ids"]
    assert set(second) == set(ids)
    assert restored.state_dict() == bag.state_dict()


def test_80_unique_then_full_360_and_compatible_low_weight_opponents():
    curriculum = _curriculum(_recipe())
    first = curriculum.schedule(80).take(80)
    assert len({spec.anchor for spec in first}) == 80
    assert curriculum.snapshots.metrics()["snapshot_duplicates"] == 0
    full = first + curriculum.schedule(280).take(280)
    assert {spec.anchor for spec in full} == {row["id"] for row in _pool()}
    for spec in full:
        assert spec.anchor is not None
        character = spec.anchor.split("-")[0]
        expected = "lua" if character == "5" else f"neural:{Path(f'{character}.json').resolve()}"
        assert spec.opponent == expected
    metrics = curriculum.snapshots.metrics()
    assert metrics["snapshot_coverage_rate"] == 1
    assert metrics["snapshot_category_coverage_rate.combo"] == 1
    assert metrics["snapshot_character_coverage_rate.13"] == 1
    assert metrics["snapshot_character_duplicates.13"] == 0
    next_cycle = curriculum.schedule(360).take(360)
    assert len({spec.anchor for spec in next_cycle}) == 360
    metrics = curriculum.snapshots.metrics()
    assert metrics["snapshot_duplicates"] == 360
    assert metrics["snapshot_category_duplicate_rate.guard"] == 0.5
    assert metrics["snapshot_character_duplicates.13"] == 40


def test_category_and_character_quotas_control_early_draws():
    recipe = _recipe(
        snapshotCategoryQuotas={"combo": 1_000, "guard": 1},
        snapshotCharacterQuotas={"13": 10_000},
    )
    curriculum = _curriculum(recipe)
    first = curriculum.schedule(14).take(14)
    assert {s.anchor for s in first} == {f"13-{i}" for i in range(0, 40, 3)}
    rest = curriculum.schedule(346).take(346)
    assert len({s.anchor for s in [*first, *rest]}) == 360


def test_fresh_starts_follow_recipe_independently_of_snapshot_mix():
    recipe = _recipe(freshStartRatio=0.78)
    curriculum = _curriculum(recipe)
    games = curriculum.schedule(2_000).take(2_000)
    counts = Counter(s.opponent for s in games if s.anchor is None)
    assert counts["lua"] == pytest.approx(counts.total() * 0.65, abs=1)
    assert all(
        count == pytest.approx(counts.total() * 0.07, abs=1)
        for name, count in counts.items() if name != "lua"
    )
    snapshots = [s.anchor for s in games if s.anchor is not None]
    assert len(snapshots) >= 360 and len(set(snapshots[:360])) == 360
    assert curriculum.snapshots.metrics()["snapshot_coverage_rate"] == 1


@pytest.mark.parametrize("lookahead", [0, 31])
def test_training_checkpoint_restores_bit_exact_order(tmp_path, lookahead):
    recipe = _recipe(lookaheadBlockSize=lookahead, freshStartRatio=0.2)
    curriculum = _curriculum(recipe, pool_sha="abc")
    run = TrainingRun("ppo", recipe, tmp_path)
    scheduler = None
    if lookahead:
        scheduler = LookaheadSchedule(recipe, curriculum)
        scheduler.dispatch(range(4))
        assert scheduler.pending
        run.lookahead_state = scheduler.state_dict()
    else:
        curriculum.schedule(27)
    run.quota_state = curriculum.quota_state_dict()
    run.step = 3
    run.save()

    filename = tmp_path / "checkpoint.pt"
    state = torch.load(filename, weights_only=True)
    assert state["snapshot_quota"]["snapshots"]["pool_sha"] == "abc"
    assert bool(state["snapshot_quota"]["snapshots"]["pending"]) == bool(lookahead)
    resumed = TrainingRun("ppo", recipe, tmp_path / "resume", resume=filename)
    restored = _curriculum(replace(recipe, seed=999), pool_sha="abc")
    restored.restore_quota(resumed.quota_state)
    changed = _curriculum(recipe, pool_sha="changed")
    with pytest.raises(ValueError, match="pool SHA"):
        changed.restore_quota(resumed.quota_state)
    assert curriculum.quota_state_dict() == restored.quota_state_dict()

    if scheduler:
        other = LookaheadSchedule(recipe, restored, resumed.lookahead_state)
        for slots in ([0], [2, 3], [1], [0, 1, 2, 3]) * 130:
            assert scheduler.dispatch(slots) == other.dispatch(slots)
        assert scheduler.state_dict() == other.state_dict()
    else:
        assert curriculum.schedule(1_040).take(1_040) == restored.schedule(1_040).take(1_040)
    assert curriculum.quota_state_dict() == restored.quota_state_dict()
    assert curriculum.snapshots.metrics() == restored.snapshots.metrics()


def test_lookahead_keeps_first_cycle_unique_across_reordered_dispatches():
    recipe = _recipe(lookaheadBlockSize=97, freshStartRatio=0.3)
    curriculum = _curriculum(recipe)
    schedule = LookaheadSchedule(recipe, curriculum)
    restored = []
    while len(restored) < 361:
        restored += [
            spec.anchor for spec in schedule.dispatch([0]).values() if spec.anchor is not None
        ]
    assert len(set(restored[:360])) == 360
    assert restored[-1] in restored[:360]


def test_quota_lua_fallback_only_for_missing_characters():
    recipe = _recipe()
    rows = [*_pool(), {"id": "other", "sourceType": "human_replay", "opponent": "3"}]
    characters = {f"{c}.json": c for c in (0, 2, 6, 7, 13)}
    with pytest.raises(ValueError, match="No compatible opponent"):
        BalancedCurriculum(recipe, rows, characters)
    recipe = replace(recipe, snapshotLuaFallback=True)
    curriculum = BalancedCurriculum(recipe, rows, characters)
    specs = curriculum.schedule(len(rows)).take(len(rows))
    assert {s.anchor for s in specs if s.opponent == "lua"} == {
        row["id"] for row in rows if row["opponent"] in {"3", "5"}
    }


def test_phase_transition_preserves_reservations_rng_and_coverage():
    first = _recipe(lookaheadBlockSize=24, freshStartRatio=0.55)
    original = _curriculum(first)
    schedule = LookaheadSchedule(first, original)
    schedule.dispatch([0, 1, 2, 3])
    state = original.quota_state_dict()
    second = replace(
        first, freshStartRatio=0.65, opponentMix={**first.opponentMix, "selfplay": 10}
    )
    resumed = _curriculum(second)
    with pytest.raises(ValueError, match="opponent configuration"):
        resumed.restore_quota(state)
    resumed.restore_quota(state, new_mix=True)
    assert resumed.snapshots.state_dict() == {**state["snapshots"], "fresh_ratio": 0.65}
    assert resumed.rng.getstate() == state["rng"]
    assert not resumed.opponent_draws
    restored = LookaheadSchedule(second, resumed, schedule.state_dict())
    assert restored.state_dict() == schedule.state_dict()
    games = [s for _ in range(40) for s in restored.dispatch(range(4)).values()]
    assert any(s.opponent == "selfplay" for s in games)
    same_phase = _curriculum(second)
    same_phase.restore_quota(resumed.quota_state_dict(), new_mix=True)
    assert same_phase.quota_state_dict() == resumed.quota_state_dict()
    with pytest.raises(ValueError, match="reserved opponents"):
        _curriculum(first).restore_quota(resumed.quota_state_dict(), new_mix=True)
