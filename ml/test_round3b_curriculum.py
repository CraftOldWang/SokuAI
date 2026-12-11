import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from youmu_clean_curriculum import RIVALS, STYLES, YoumuCleanCurriculum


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
        (
            Path(__file__).resolve().parents[1] / "output/analysis/v5-2-youmu/deck-audit.json"
        ).read_bytes()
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
