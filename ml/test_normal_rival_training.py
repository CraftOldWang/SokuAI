import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

import normal_rival_curriculum as curriculum
from train_ppo_macro import (
    CriticMacroGRUNet,
    Opponents,
    args_for_run,
    bootstrap_time_limits,
    episode_config,
    semi_mdp_gae,
    win_rate,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def setup_curriculum(tmp_path, monkeypatch):
    bank = tmp_path / "normal.json"
    rows = [
        {"targetChar": 0, "opponent": opp, "category": kind, "tag": kind}
        for kind, opp in zip(curriculum.SNAPSHOT_CATEGORIES, (5, 3, 6, 0))
    ]
    bank.write_text(json.dumps({"snapshots": rows}), encoding="utf8")
    anchors = []
    for i, char in enumerate((2, 2, 5, 6, 7, 13)):
        path = tmp_path / f"peer-{i}.json"
        path.write_text(json.dumps({"charId": char}), encoding="utf8")
        if char == 5:
            monkeypatch.setattr(curriculum, "U420_SHA256", digest(path.read_bytes()))
        anchors.append(str(path))
    flags = [
        "--normal-pool",
        str(bank),
        "--normal-pool-sha256",
        digest(bank.read_bytes()),
        "--reward-profile",
        "rival_normal_v3_3",
        "--full-match-frames",
        "25000",
        "--p1-char",
        "0",
        "--opp-chars",
        "0,2,5,6,7,13",
        "--anchor-models",
        *anchors,
    ]
    args = args_for_run(flags)
    args.all_chars = True
    return args, Opponents(args, tmp_path / "own.json"), rows


def test_reset_mix_is_reproducible_and_balances_characters_before_checkpoints(
    tmp_path, monkeypatch
):
    args, pool, rows = setup_curriculum(tmp_path, monkeypatch)
    counts, peers, peer_models, positions = Counter(), Counter(), set(), set()
    for seed in range(5000):
        cfg = episode_config(args, pool, seed, 91)
        cat = cfg["curriculumCategory"]
        counts[cat] += 1
        opp = cfg["opponent"]
        assert cfg["rewardProfile"] == "rival_normal_v3_3" and "pressureReward" not in cfg
        if cat == "snapshot":
            index = cfg["normalIndex"]
            assert rows[index]["opponent"] == opp["oppCharId"]
            assert cfg["oppChars"] == (opp["oppCharId"],) and "fullMatch" not in cfg
            positions.add(index)
        else:
            assert cfg["fullMatch"] and cfg["maxFrames"] == 25000
        if cat == "cross":
            peers[opp["oppCharId"]] += 1
            peer_models.add(opp["modelPath"])
        if cat == "lua":
            assert opp["scriptId"] in ("local-youmu-normal", "local-youmu-hard")
        if seed < 5:
            assert cfg == episode_config(args, pool, seed, 91)
    for cat, share in {
        "cross": 0.40,
        "u420": 0.25,
        "selfplay": 0.20,
        "lua": 0.05,
        "snapshot": 0.10,
    }.items():
        assert abs(counts[cat] / 5000 - share) < 0.025
    assert set(peers) == {2, 6, 7, 13} and max(peers.values()) / min(peers.values()) < 1.3
    assert len(peer_models) == 5 and positions == set(range(4))
    assert 3 in pool.worker_chars()
    assert (
        "pool",
        str(args.normal_pool),
        {"normal": True, "verifiedSha256": args.normal_pool_sha256},
    ) in pool.worker_resources()
    args.normal_pool.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        Opponents(args, tmp_path / "own.json")


def test_profiles_keep_legacy_defaults_and_exclude_legacy_shaping():
    legacy = args_for_run([])
    assert (
        legacy.reward_profile == "legacy"
        and legacy.dmg_taken_weight == 1.2
        and legacy.ent_coef == 0.008
    )
    args = args_for_run(["--reward-profile", "clean_v2"])
    args.all_chars = True
    cfg = episode_config(args, Opponents(args, Path("seed.json")), 1, 91)
    assert args.ent_coef == 0 and cfg["fullMatch"] and cfg["rewardProfile"] == "clean_v2"
    assert not {"pressureReward", "winBonus", "dmgTakenWeight"} & cfg.keys()
    with pytest.raises(SystemExit):
        args_for_run(["--reward-profile", "clean_v2", "--wasted-spell-penalty", "2"])
    assert (
        win_rate(
            [
                {"winner": "neural_p1", "matchCompleted": True},
                {"winner": "truncated", "matchCompleted": False},
            ]
        )
        == 1
    )


def test_time_limit_td_uses_pre_reset_hidden_and_does_not_leak_next_episode():
    torch.manual_seed(7)
    meta = {
        "feature_version": 2,
        "self_dim": 2,
        "env_dim": 2,
        "self_mean": [0, 0],
        "self_std": [1, 1],
        "env_mean": [0, 0],
        "env_std": [1, 1],
        "self_vocab": {},
        "opp_vocab": {},
    }
    critic = CriticMacroGRUNet(2, 2, 1, 1, 8)
    obs = (
        torch.randn(3, 1, 2),
        torch.randn(3, 1, 2),
        torch.zeros(3, 1, dtype=torch.long),
        torch.zeros(3, 1, dtype=torch.long),
    )
    resets = torch.tensor([[False], [True], [True]])
    initial = torch.randn(1, 1, 8)
    terminal = {"self": [1.0, 2.0], "env": [4.0, 0.0], "selfAct": 9, "oppAct": 15}
    reward = np.array([[7.0], [2.0], [100.0]], np.float32)
    dt = np.array([[1], [3], [1]], np.uint16)
    with torch.inference_mode():
        corrected = bootstrap_time_limits(
            [{"bootstrapObservation": terminal, "_rolloutLocation": (1, 0)}],
            reward,
            dt,
            critic,
            meta,
            obs,
            resets,
            initial,
            3,
            0.9,
        )
        _, carry = critic(tuple(x[1:2].transpose(0, 1) for x in obs), torch.zeros_like(initial))
        val, _ = critic(
            (
                torch.tensor([[[1.0, 2.0]]]),
                torch.tensor([[[4.0, 0.0]]]),
                torch.zeros(1, 1, dtype=torch.long),
                torch.zeros(1, 1, dtype=torch.long),
            ),
            carry,
        )
    assert corrected[1, 0] == pytest.approx(2 + 0.9**3 * val.item(), abs=1e-5)
    np.testing.assert_equal(corrected[[0, 2]], reward[[0, 2]])
    advantages = semi_mdp_gae(
        corrected, dt, np.ones((3, 1), bool), np.zeros_like(reward), np.array([999]), 0.9, 0.96
    )
    np.testing.assert_array_equal(advantages, corrected)
