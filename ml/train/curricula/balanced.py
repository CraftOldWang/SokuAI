"""【ml/train/curricula/ 课程调度层】
按训练配方抽取对手、Lua 难度和可选快照起点。
复用采样层的加权池，将生成的对局队列交给在线训练器。
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Protocol

from ml.sampling import EpisodeQueue, EpisodeSpec, OpponentPool, lua_difficulties
from ml.sampling.snapshots import SnapshotSampler
from ml.train.recipes import Recipe


class Curriculum(Protocol):
    """约定训练器如何按所需局数请求一批对局配置。"""

    def schedule(self, count: int) -> EpisodeQueue:
        """为接下来的 count 局安排起点和对手，按执行顺序装入队列。"""
        ...


class BalancedCurriculum:
    """用配方种子控制一条可复现的抽样序列，对手和 Lua 难度分别加权。"""

    def __init__(
        self,
        recipe: Recipe,
        snapshots: Sequence[Mapping[str, str]] = (),
        frozen_characters: Mapping[str, int] | None = None,
    ):
        """将冻结模型绑定到角色，快照行号始终指向过滤前的原池。"""
        self.rng = Random(recipe.seed)
        self.opponents = OpponentPool(recipe.opponentMix)
        self.difficulties = lua_difficulties(recipe.luaDifficulties)
        self.frozen = recipe.frozenOpponents
        self.characters = frozen_characters or {}
        self.snapshots = SnapshotSampler(
            snapshots, recipe.sourceType, recipe.snapshotCategory, recipe.freshStartRatio
        )

    def schedule(self, count: int) -> EpisodeQueue:
        """逐局确定对手和角色，再按角色抽取起点，最后分配 32 位种子。"""
        queue = EpisodeQueue()
        for _ in range(count):
            name = self.opponents.sample(self.rng)
            difficulty = self.difficulties.sample(self.rng) if name == "lua" else None
            character: int | None = None
            if name in ("selfplay", "neural", "frozen"):
                character = 5
                if self.frozen:
                    path = self.rng.choice(self.frozen)
                    if self.snapshots.groups:
                        character = self.characters[path]
                    name = "neural:" + str(Path(path).resolve())
            elif name == "lua":
                character = 5
            elif name.startswith("neural:") or name.endswith(".json"):
                path = name.removeprefix("neural:")
                character = self.characters[path] if self.snapshots.groups else 5
            anchor = self.snapshots.sample(self.rng, character)
            queue.extend([EpisodeSpec(self.rng.getrandbits(32), name, difficulty, anchor)])
        return queue
