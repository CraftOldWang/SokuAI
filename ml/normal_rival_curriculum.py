# 链路 4 · 对手角色训练课程。校验快照池摘要后按场景和标签建索引；episode 按种子返回对手及开局参数，Round 3A 有独立的抽样分支。
"""Seeded reset and matchup selection for the V3.3 normal-rival pilot."""

import hashlib
import json
import random


RIVALS = (0, 2, 6, 7, 13)
U420_SHA256 = "a45026417c919571e3c1dcd8a93bc7a1ab76f7f70a9aaa52e3b02e2f742c2a76"
U200_SHA256 = "aa2aa8f1e30a67e7f50b0e463ea063bb28b728067a0455a03cd080aa675ae8ce"
SNAPSHOT_CATEGORIES = ("punish", "post_escape", "initiative", "hitconfirm")


class NormalRivalCurriculum:
    def __init__(self, args, anchors):
        self.char = args.p1_char
        self.path = args.normal_pool.resolve()
        self.digest = args.normal_pool_sha256
        bank = self.path.read_bytes()
        if hashlib.sha256(bank).hexdigest() != self.digest:
            raise ValueError("Normal snapshot bank does not match its audited digest")
        self.positions = {k: {} for k in SNAPSHOT_CATEGORIES}
        self.chars = set()
        self.round3a = getattr(args, "round3a_rivals", False)
        self.rows = json.loads(bank)["snapshots"]
        for index, row in enumerate(self.rows):
            if row.get("targetChar") != self.char or row.get("opponent") not in range(20):
                raise ValueError("Normal snapshot character mismatch")
            self.positions[row["category"]].setdefault(row["tag"], []).append(
                (index, row["opponent"])
            )
            self.chars.add(row["opponent"])
            if self.round3a:
                decks = row.get("modernSnapshotDecks", [])
                if len(decks) != 2 or any(len(d) != 20 for d in decks):
                    raise ValueError("Round 3A snapshot lacks original modern decks")
        required = ("punish", "hitconfirm", "post_escape") if self.round3a else SNAPSHOT_CATEGORIES
        if not all(self.positions[k] for k in required):
            raise ValueError("Normal snapshot bank lacks a required scenario category")
        self.peers = {char: [] for char in RIVALS if char != self.char}
        self.youmu = None
        self.u200 = None
        for path, char in anchors.items():
            if char == 5:
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if self.round3a and sha == U200_SHA256:
                    self.u200 = path
                    continue
                if sha != U420_SHA256:
                    raise ValueError("The fixed Youmu training opponent must match V5.1 U420")
                self.youmu = path
            elif char in self.peers:
                self.peers[char].append(path)
        if self.char not in RIVALS or self.youmu is None or not all(self.peers.values()):
            raise ValueError(
                "Normal curriculum needs four peer anchors and the frozen U420 opponent"
            )
        if self.round3a and not self.u200:
            raise ValueError("Round 3A requires the frozen U200 opponent")
        self.shares = (
            {
                "cross": 0.35,
                "u420": 0.175,
                "u200": 0.175,
                "selfplay": 0.15 * (1 - args.normal_lua_share),
                "lua": 0.15 * args.normal_lua_share,
                "snapshot": 0.15,
            }
            if self.round3a
            else {
                "cross": 0.40,
                "u420": 0.25,
                "selfplay": 0.25 * (1 - args.normal_lua_share),
                "lua": 0.25 * args.normal_lua_share,
                "snapshot": 0.10,
            }
        )

    def episode(self, args, pool, seed):
        rng = random.Random((args.seed << 32) ^ seed ^ 0x33B)
        if self.round3a:
            return self.round3a_episode(args, pool, rng)
        draw = rng.random()
        options = {"fullMatch": True, "maxFrames": args.full_match_frames}
        if draw < 0.40:
            category, char = "cross", rng.choice(tuple(self.peers))
        elif draw < 0.65:
            category, char = "u420", 5
        elif draw < 0.90:
            if rng.random() < args.normal_lua_share:
                difficulty = rng.choice(("normal", "hard"))
                opponent = {"type": "lua", "oppCharId": 5, "scriptId": f"local-youmu-{difficulty}"}
                return opponent, {**options, "curriculumCategory": "lua"}
            category, char = "selfplay", self.char
        else:
            # 基础课程先按权重选场景，再均匀选该场景的标签，最后在标签内抽快照；条目多的标签不会因此更常被选。
            scenario = rng.choices(SNAPSHOT_CATEGORIES, weights=(3, 2, 2, 3))[0]
            tag_group = rng.choice(tuple(self.positions[scenario].values()))
            index, char = rng.choice(tag_group)
            category = "snapshot"
            options = {
                "snapshotPool": str(self.path),
                "normalPoolSha256": self.digest,
                "normalIndex": index,
                "normalChar": self.char,
                "snapshotHorizon": args.snapshot_horizon,
                "oppChars": (char,),
            }
        options["curriculumCategory"] = category
        if char == 5:
            if category == "snapshot" and rng.random() < 0.5:
                difficulty = rng.choice(("normal", "hard"))
                return {
                    "type": "lua",
                    "oppCharId": 5,
                    "scriptId": f"local-youmu-{difficulty}",
                }, options
            path = self.youmu
        elif char == self.char:
            path = rng.choice(tuple(pool.snapshots) or (pool.bc_path,))
        elif char in self.peers:
            path = rng.choice(self.peers[char])
        else:
            return {"type": "lua", "oppCharId": char, "scriptSeed": rng.getrandbits(32)}, options
        opponent = {
            "type": "neural",
            "pool": "selfplay" if char == self.char else "anchor",
            "oppCharId": char,
            "modelPath": str(path),
            "name": path.stem,
            "temp": args.opp_temp,
        }
        return opponent, options

    def round3a_episode(self, args, pool, rng):
        category = rng.choices(tuple(self.shares), weights=tuple(self.shares.values()))[0]
        options = {
            "fullMatch": True,
            "maxFrames": args.full_match_frames,
            "modernDecks": True,
            "round3a": True,
            "curriculumCategory": category,
        }
        if category == "lua":
            return {
                "type": "lua",
                "oppCharId": 5,
                "scriptId": "local-youmu-" + rng.choice(("normal", "hard")),
            }, options
        if category == "snapshot":
            groups = [
                (k, w)
                for k, w in (
                    ("punish", 48),
                    ("hitconfirm", 29),
                    ("post_escape", 20),
                    ("initiative", 3),
                )
                if self.positions[k]
            ]
            scenario = rng.choices([k for k, _ in groups], weights=[w for _, w in groups])[0]
            tags = tuple(self.positions[scenario])
            tag = rng.choices(tags, weights=[8 if "623" in t else 1 for t in tags])[0]
            index, char = rng.choice(self.positions[scenario][tag])
            row = self.rows[index]
            options = {
                "curriculumCategory": category,
                "round3a": True,
                "scenarioTag": tag,
                "snapshotPool": str(self.path),
                "normalPoolSha256": self.digest,
                "normalIndex": index,
                "normalChar": self.char,
                "snapshotHorizon": args.snapshot_horizon,
                "oppChars": (char,),
                "modernDecks": True,
                "modernSnapshotDecks": row["modernSnapshotDecks"],
            }
        elif category == "cross":
            char = rng.choices(
                tuple(self.peers), weights=[2 if c in (7, 13) else 1 for c in self.peers]
            )[0]
        else:
            char = self.char if category == "selfplay" else 5
        if char == 5:
            source = self.rows[index].get("sourceYoumu") if category == "snapshot" else category
            path = {"u420": self.youmu, "u200": self.u200}.get(source) or rng.choice(
                (self.youmu, self.u200)
            )
        elif char == self.char:
            path = rng.choice(tuple(pool.snapshots) or (pool.bc_path,))
        elif char in self.peers:
            path = rng.choice(self.peers[char])
        else:
            return {"type": "lua", "oppCharId": char, "scriptSeed": rng.getrandbits(32)}, options
        return {
            "type": "neural",
            "pool": "selfplay" if char == self.char else "anchor",
            "oppCharId": char,
            "modelPath": str(path),
            "name": path.stem,
            "temp": args.opp_temp,
        }, options
