# 验证训练对手和场景的抽样、回合奖惩及人工示范数据的校验。
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import normal_rival_curriculum as curriculum
import numpy as np
import pytest
import torch
from behavior_telemetry import COUNTER_KEYS, REWARD_KEYS, WIRE, summarize_behavior
from normal_human_aux import NormalHumanAux, normal_aux_feature_digest
from train_bc_macro import GENERIC_MACRO_V3_SCHEMA
from train_ppo_macro import (
    CriticMacroGRUNet,
    Opponents,
    YoumuMacroGRUNet,
    args_for_run,
    bootstrap_time_limits,
    episode_config,
    semi_mdp_gae,
    win_rate,
)
from youmu_clean_curriculum import RIVALS, STYLES, YoumuCleanCurriculum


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


def test_named_reward_shares_reconcile_and_censored_bouts_have_no_win_denominator():
    totals = np.zeros(WIRE.size // 8)
    signed_start = len(COUNTER_KEYS)
    for channel, amount in {
        "damageDealt": 2.0,
        "damageTaken": -1.0,
        "selfGuardCrush": -0.2,
    }.items():
        index = REWARD_KEYS.index(channel)
        totals[signed_start + index] = amount
        totals[signed_start + len(REWARD_KEYS) + index] = abs(amount)
    base = dict(
        oppCharId=5,
        pool="anchor",
        dmgDealt=100,
        dmgTaken=40,
        rewardLedger={
            "guardCrush": [
                {"raw": 0, "credited": 0, "signed": 0.0},
                {"raw": 1, "credited": 1, "signed": -0.2},
            ]
        },
    )
    episodes = [
        dict(base, winner="truncated", matchCompleted=False),
        dict(base, winner="neural_p1", matchCompleted=True),
    ]
    values = np.array([0.0, 0.0])
    result = summarize_behavior(
        np.array([45, 45]),
        np.array([0, 2]),
        values,
        values,
        values,
        episodes,
        totals,
        {"approxKl": 0.0, "kl": 0.0, "bcForwardKl": 0.0},
        reward_profile="rival_normal_v3_3",
    )
    shares = result["rewardShares"]
    assert len(shares) == 10
    assert sum(row["signedMean"] for row in shares.values()) == pytest.approx(0.4)
    assert sum(row["absoluteShare"] for row in shares.values()) == pytest.approx(1.0)
    assert shares["damage"]["signedMean"] == 0.5
    assert result["unmappedRewardAbsolute"] == 0
    assert result["absoluteRewardTotal"] == pytest.approx(3.2)
    rival = result["byOpponent"]["5:anchor"]
    assert (rival["episodes"], rival["completedFreshMatches"], rival["winRate"]) == (2, 1, 1.0)
    assert rival["episodeRewardLedger"]["guardCrush"][1] == dict(raw=2, credited=2, signed=-0.4)
    totals[signed_start + len(REWARD_KEYS) + REWARD_KEYS.index("uncoveredCharge")] = 0.3
    with pytest.raises(ValueError, match="legacy-only shaping"):
        summarize_behavior(
            np.array([45, 45]),
            np.array([0, 2]),
            values,
            values,
            values,
            episodes,
            totals,
            {"approxKl": 0.0, "kl": 0.0, "bcForwardKl": 0.0},
            reward_profile="clean_v2",
        )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(folder, illegal=False):
    meta = dict(
        char_id=0,
        macro_schema=GENERIC_MACRO_V3_SCHEMA,
        self_dim=2,
        env_dim=3,
        hand_slots=5,
        card_vocab_size=257,
        self_mean=[0, 0],
        self_std=[1, 1],
        env_mean=[0, 0, 0],
        env_std=[1, 1, 1],
        self_vocab={300: 1},
        opp_vocab={301: 1},
    )
    own = np.zeros((2, 3, 2), dtype="f4")
    env = np.zeros((2, 3, 3), dtype="f4")
    acts = np.zeros((2, 3), dtype="i2")
    cards = np.zeros((2, 3, 5), dtype="u2")
    mask = np.zeros((2, 55), dtype="u1")
    mask[:, [0, 28]] = 1
    windows = folder / "windows.npz"
    np.savez(
        windows,
        own=own,
        env=env,
        selfAct=acts,
        oppAct=acts,
        selfCards=cards,
        oppCards=cards,
        macroMask=mask,
        macro=np.array([45 if illegal else 28, 28]),
        delay=np.array([1, 1]),
        delayBits=np.array([3, 3]),
    )
    manifest = dict(
        format="normal-human-aux/v1",
        charId=0,
        split="train",
        heldOutOverlap=0,
        censusOverlap=0,
        devOverlap=0,
        ackOverlap=0,
        evaluationOverlap=0,
        windowsSha256=sha(windows),
        featuresSha256=normal_aux_feature_digest(meta),
        sourceBcSha256="0" * 64,
    )
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf8")
    return meta, path, manifest


def test_aux_loss_masked_last_step_conditional_delay_and_actor_gradients(tmp_path):
    meta, path, _ = artifact(tmp_path)
    aux = NormalHumanAux(tmp_path, sha(path), meta, 4, 0.25)
    model = YoumuMacroGRUNet(2, 3, 2, 2, 8, macro_schema=GENERIC_MACRO_V3_SCHEMA)
    with torch.no_grad():
        model.macro_head.weight.zero_()
        model.macro_head.bias.zero_()
        model.delay_head[-1].weight.zero_()
        model.delay_head[-1].bias.zero_()
    loss = aux.loss(model, torch.arange(6), None)
    assert loss.item() == pytest.approx(1.25 * np.log(2), abs=1e-6)
    loss.backward()
    assert model.macro_head.bias.grad[28] == pytest.approx(-0.5)
    assert model.macro_head.bias.grad[39] == 0
    assert model.delay_head[-1].bias.grad[1] == pytest.approx(-0.125)
    assert model.delay_head[-1].bias.grad[2] == 0
    stats = aux.update_stats()
    assert stats["samples"] == stats["timedChoices"] == 4 and stats["minibatches"] == 1
    assert stats["macroCE"] == pytest.approx(np.log(2))


def test_aux_checks_provenance_weights_and_masks(tmp_path):
    meta, path, manifest = artifact(tmp_path)
    with pytest.raises(ValueError, match="manifest digest"):
        NormalHumanAux(tmp_path, "1" * 64, meta, 4, 0.0)
    for k, value in (("devOverlap", 1), ("featuresSha256", "0" * 64), ("windowsSha256", "1" * 64)):
        path.write_text(json.dumps({**manifest, k: value}), encoding="utf8")
        with pytest.raises(ValueError):
            NormalHumanAux(tmp_path, sha(path), meta, 4, 0.0)
    meta, path, _ = artifact(tmp_path, illegal=True)
    with pytest.raises(ValueError, match="Illegal"):
        NormalHumanAux(tmp_path, sha(path), meta, 4, 0.0)
    assert args_for_run([]).normal_aux_coef == 0
    flags = [
        "--normal-aux-coef",
        ".10",
        "--normal-aux-data",
        str(tmp_path),
        "--normal-aux-sha256",
        sha(path),
    ]
    with pytest.raises(SystemExit):
        args_for_run(flags)
    args = args_for_run(["--reward-profile", "rival_normal_v3_3", *flags])
    assert args.normal_aux_coef == 0.10 and args.normal_aux_delay_coef == 0.25


DRILLS = (
    "corner_confirm",
    "combo_confirm",
    "spell_confirm",
    "post_guard_28",
    "post_guard_2dd",
    "blocked_623c",
    "remilia_22b",
)
FULL = {"normalV34", "normalRival", "u420", "u200", "selfplay", "lua", "v3Spec"}


@pytest.fixture
def training_inputs(tmp_path):
    catalog = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmarks/manifests/deck-audit.json").read_bytes()
    )["modernDecks"]
    rows, witnesses = [], []
    for index, tag in enumerate(DRILLS):
        side = index % 2
        row = dict(targetChar=5, opponent=6, side=side, tag=tag, frame=10 + index, sha256="a" * 64)
        rows.append(row)
        seats = (5, 6) if side == 0 else (6, 5)
        witnesses.append(
            {
                **row,
                "index": index,
                "modernDeckIndices": [0, 1],
                "decks": [catalog[char][slot]["cards"] for slot, char in enumerate(seats)],
            }
        )
    bank, proof = tmp_path / "pool.json", tmp_path / "indices.json"
    bank.write_text(json.dumps({"snapshots": rows}))
    digest = hashlib.sha256(bank.read_bytes()).hexdigest()
    proof.write_text(
        json.dumps(dict(poolSha256=digest, indices=list(range(len(rows))), anchors=witnesses))
    )
    args = SimpleNamespace(
        round3b_youmu=True,
        reward_profile="clean_v2",
        p1_char=None,
        macro_v5=True,
        opp_chars=list(range(20)),
        full_match_frames=25000,
        max_frames=3600,
        grpo_pool=bank,
        grpo_pool_sha256=digest,
        modern_grpo_indices=proof,
        seed=31,
        opp_temp=0,
        gamma=0.997,
        balance_lua_starts=True,
        resume_state={"updates": [{"luaStartsByCharacter": {"0": 5}}]},
    )
    anchors = {tmp_path / f"youmu_ppo_macro_v{version}_final.json": 5 for version in ("5_1", "5_2")}
    for char, name in RIVALS.items():
        for version in ("3_3", "3_4"):
            anchors[tmp_path / f"{name}_ppo_macro_v{version}_normal_final.json"] = char
        anchors[tmp_path / (f"{name}_ppo_macro_v3" + ("" if char == 2 else "_final") + ".json")] = (
            char
        )
    return args, anchors


def test_seeded_mix_carries_lua_counts_and_routes_all_drills(training_inputs, tmp_path):
    args, anchors = training_inputs
    curriculum = YoumuCleanCurriculum(args, anchors)
    selfplay = tmp_path / "snap_u0260.json"
    pool = SimpleNamespace(
        snapshots=[selfplay], allowed=args.opp_chars, names=("hard",), weights=(1,)
    )
    assert sum(curriculum.shares.values()) == pytest.approx(1)
    assert sum(curriculum.shares[k] for k in FULL) == pytest.approx(0.72)
    assert curriculum.lua_counts == [5] + [0] * 19
    counts, categories = Counter(), set()
    for seed in range(3000):
        episode = curriculum.episode(args, pool, seed)
        group, _, detail = episode["curriculumCategory"].partition("/")
        opponent = episode["opponent"]
        assert episode["modernDecks"] and episode["rewardProfile"] == "clean_v2"
        assert episode["fullMatch"] == (group in FULL)
        assert "pressureReward" not in episode
        categories.add(episode["curriculumCategory"])
        if group == "lua":
            char = opponent["oppCharId"]
            assert curriculum.lua_counts[char] == min(curriculum.lua_counts)
            curriculum.count_lua({char: 1})
        elif group == "normalV34":
            assert opponent["name"] == f"{detail}_ppo_macro_v3_4_normal_final"
            counts[detail] += 1
        elif group == "selfplay":
            assert Path(opponent["modelPath"]) == selfplay
        elif group in DRILLS:
            assert DRILLS[episode["grpoIndex"]] == group
            assert episode["grpoPoolSha256"] == args.grpo_pool_sha256
            assert [len(deck) for deck in episode["modernSnapshotDecks"]] == [20, 20]
    assert set(DRILLS) | {"lua", "selfplay", "u200", "u420"} <= categories
    for group in ("normalV34", "normalRival", "v3Spec"):
        assert {f"{group}/{name}" for name in RIVALS.values()} <= categories
    assert {f"sparring/{style}" for style in STYLES} <= categories
    assert min(counts["remilia"], counts["iku"]) > max(
        counts[name] for name in ("reimu", "sakuya", "yuyuko")
    )


def test_catalogue_witness_rejects_a_changed_deck(training_inputs):
    args, anchors = training_inputs
    proof = json.loads(args.modern_grpo_indices.read_bytes())
    proof["anchors"][1]["decks"][1][0] = 65535
    args.modern_grpo_indices.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="catalogue witness"):
        YoumuCleanCurriculum(args, anchors)
