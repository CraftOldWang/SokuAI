# 链路 4 · 妖梦 clean_v2 开局课程。按 Round 2 或 Round 3B 的权重选整场、陪练或快照，返回 worker 的 reset 配置。
"""Round 2 episode starts. Full matches and single-round sparring are sampled independently of episode length."""

import hashlib
import json
import random


RIVALS = {0: "reimu", 2: "sakuya", 6: "remilia", 7: "yuyuko", 13: "iku"}
STYLES = ("masher", "patient_punisher", "be_2dd_escaper", "hj_28_escaper", "adaptive_switcher")
SHARES = {
    "normalRival": 0.43,
    "u420": 0.07,
    "selfplay": 0.05,
    "lua": 0.15,
    "sparring": 0.24,
    "remilia_22b": 0.025,
    "okizeme": 0.025,
    "v3Spec": 0.01,
}
ROUND3B_SHARES = {
    "normalV34": 0.24,
    "normalRival": 0.035,
    "u420": 0.06,
    "u200": 0.04,
    "selfplay": 0.035,
    "lua": 0.18,
    "v3Spec": 0.13,
    "sparring": 0.105,
    "corner_confirm": 0.045,
    "combo_confirm": 0.03,
    "spell_confirm": 0.03,
    "post_guard_28": 0.025,
    "post_guard_2dd": 0.02,
    "blocked_623c": 0.015,
    "remilia_22b": 0.01,
}


def load_modern_anchors(args, rows):
    proof = json.loads(args.modern_grpo_indices.read_bytes())
    if proof["poolSha256"] != args.grpo_pool_sha256:
        raise ValueError("Modern-deck audit refers to a different pool")
    anchors = {}
    catalog = None
    for source in proof["anchors"]:
        i = source["index"]
        row = rows[i]
        if "modernDeckIndices" in source:
            if catalog is None:
                from pathlib import Path

                path = (
                    Path(__file__).resolve().parents[1]
                    / "output/analysis/v5-2-youmu/deck-audit.json"
                )
                catalog = json.loads(path.read_bytes())["modernDecks"]
            chars = [row["targetChar"], row["opponent"]][:: 1 if row["side"] == 0 else -1]
            indices = source["modernDeckIndices"]
            if len(indices) != 2 or any(type(slot) != int or not 0 <= slot < 3 for slot in indices):
                raise ValueError("Missing modern catalog slot")
            for char, slot, deck in zip(chars, indices, source["decks"]):
                entry = catalog[char][slot]
                if entry["cards"] != deck or entry["witnessedInSelection"] < 1:
                    raise ValueError("Snapshot deck lacks a modern catalogue witness")
        elif len(source["ratings"]) != 2 or min(source["ratings"]) < 2300:
            raise ValueError("Both source replay seats must meet the rating floor")
        if (
            i in anchors
            or any(source[k] != row[k] for k in ("tag", "sha256", "frame", "side"))
            or len(source["decks"]) != 2
            or any(len(d) != 20 for d in source["decks"])
        ):
            raise ValueError("Invalid modern-deck provenance in GRPO audit")
        anchors[i] = source["decks"]
    if set(anchors) != set(proof["indices"]) or not anchors:
        raise ValueError("Modern-deck index and provenance entries disagree")
    return anchors


class YoumuCleanCurriculum:
    def __init__(self, args, anchors):
        if (
            args.reward_profile != "clean_v2"
            or args.p1_char is not None
            or not args.macro_v5
            or set(args.opp_chars or ()) != set(range(20))
            or not args.full_match_frames
        ):
            raise ValueError(
                "Round 2 requires clean_v2, Youmu V5, all 20 opponents and a BO3 horizon"
            )
        by_name = {p.stem: p for p in anchors}
        self.normal = {
            c: by_name[f"{name}_ppo_macro_v3_3_normal_final"] for c, name in RIVALS.items()
        }
        self.spec = {
            c: by_name[f"{name}_ppo_macro_v3" + ("" if c == 2 else "_final")]
            for c, name in RIVALS.items()
        }
        self.u420 = by_name["youmu_ppo_macro_v5_1_final"]
        self.round3b = getattr(args, "round3b_youmu", False)
        self.shares = ROUND3B_SHARES if self.round3b else SHARES
        if self.round3b:
            self.normal_v34 = {
                c: by_name[f"{name}_ppo_macro_v3_4_normal_final"] for c, name in RIVALS.items()
            }
            self.u200 = by_name["youmu_ppo_macro_v5_2_final"]
            if anchors[self.u200] != 5 or any(anchors[p] != c for c, p in self.normal_v34.items()):
                raise ValueError("Round 3B opponent identity mismatch")
        # Balance future BO3 Lua draws using only resets that actually ran.
        # Undelivered, prefetched seeds are redrawn each update, so assigning
        # characters by the number of configurations generated would bias this.
        self.lua_counts = [0] * 20
        self.balance_lua = getattr(args, "balance_lua_starts", False)
        if self.balance_lua:
            for update in getattr(args, "resume_state", {}).get("updates", ()):
                self.count_lua(update.get("luaStartsByCharacter", {}))
        if anchors[self.u420] != 5 or any(
            anchors[p] != c for group in [self.normal, self.spec] for c, p in group.items()
        ):
            raise ValueError("Round 2 opponent identity mismatch")
        self.path = args.grpo_pool.resolve()
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.grpo_pool_sha256:
            raise ValueError("Round 2 training snapshot digest mismatch")
        self.digest = args.grpo_pool_sha256
        self.anchors = {tag: [] for tag in ("remilia_22b", "okizeme")}
        if self.round3b:
            self.anchors = {
                tag: []
                for tag in (
                    "remilia_22b",
                    "corner_confirm",
                    "combo_confirm",
                    "spell_confirm",
                    "post_guard_28",
                    "post_guard_2dd",
                    "blocked_623c",
                )
            }
        rows = json.loads(raw)["snapshots"]
        self.decks = load_modern_anchors(args, rows)
        for i in self.decks:
            row = rows[i]
            if row["targetChar"] == 5 and row["tag"] in self.anchors:
                self.anchors[row["tag"]].append((i, row["opponent"]))
        if not all(self.anchors.values()):
            raise ValueError(
                f"Missing modern training anchors: {[tag for tag, group in self.anchors.items() if not group]}"
            )

    def count_lua(self, starts):
        for char, n in starts.items():
            self.lua_counts[int(char)] += n

    def episode(self, args, pool, seed):
        rng = random.Random((args.seed << 32) ^ seed ^ 0x52)
        # 权重作用于开局次数。先抽类别，再确定整场标志、对手或快照索引，因此长短对局对实战帧数的贡献可以不同。
        kind = rng.choices(tuple(self.shares), tuple(self.shares.values()))[0]
        full = kind in ("normalRival", "normalV34", "u200", "u420", "selfplay", "lua") or (
            self.round3b and kind == "v3Spec"
        )
        config = {
            "seed": seed,
            "gamma": args.gamma,
            "fullMatch": full,
            "rewardProfile": "clean_v2",
            "modernDecks": True,
            "oppChars": pool.allowed,
            "maxFrames": args.full_match_frames if full else args.max_frames,
        }
        category = kind
        if kind in self.anchors:
            i, char = rng.choice(self.anchors[kind])
            config.update(
                grpoPool=str(self.path),
                grpoIndex=i,
                grpoChar=5,
                grpoPoolSha256=self.digest,
                grpoHorizon=180,
                modernSnapshotDecks=self.decks[i],
            )
            # The snapshot sampler constructs the tag-specific opponent. Setting
            # its type here also allows the reset queue to estimate worker cost.
            opponent = {
                "type": "remilia_22b" if kind == "remilia_22b" else "defense-sparring",
                "oppCharId": char,
            }
        elif kind == "sparring":
            style = rng.choice(STYLES)
            category = f"sparring/{style}"
            opponent = {"type": style, "pool": "defense-sparring", "oppCharId": rng.randrange(20)}
        elif kind == "lua":
            if self.balance_lua:
                least = min(self.lua_counts)
                char = rng.choice([c for c, n in enumerate(self.lua_counts) if n == least])
            else:
                char = rng.randrange(20)
            opponent = {"type": "lua", "oppCharId": char, "scriptSeed": rng.getrandbits(32)}
            if char == 5:
                opponent["scriptId"] = "local-youmu-" + rng.choices(pool.names, pool.weights)[0]
        else:
            if kind == "normalV34":
                char = rng.choices(tuple(RIVALS), (1, 1, 2.5, 1, 2.25))[0]
                path = self.normal_v34[char]
            elif kind == "normalRival":
                char = rng.choices(tuple(RIVALS), (1, 1, 1, 1.25, 1.4))[0]
                path = self.normal[char]
            elif kind == "v3Spec":
                char = rng.choice(tuple(RIVALS))
                path = self.spec[char]
            else:
                char = 5
                if kind == "u200":
                    path = self.u200
                elif kind == "u420":
                    path = self.u420
                else:
                    path = rng.choice(
                        tuple(pool.snapshots) or ((self.u200 if self.round3b else pool.bc_path),)
                    )
            if kind in ("normalRival", "normalV34", "v3Spec"):
                category = f"{kind}/{RIVALS[char]}"
            opponent = {
                "type": "neural",
                "pool": "selfplay" if kind == "selfplay" else "anchor",
                "oppCharId": char,
                "modelPath": str(path),
                "name": path.stem,
                "temp": args.opp_temp,
            }
        return {**config, "opponent": opponent, "curriculumCategory": category}
