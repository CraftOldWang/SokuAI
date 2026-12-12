"""【ml/train/curricula/ 课程调度层】
按训练配方抽取对手、Lua 难度和可选快照起点。
复用采样层的加权池，将生成的对局队列交给在线训练器。
"""

from collections.abc import Mapping, Sequence
from random import Random
from typing import Protocol

from ml.sampling import EpisodeQueue, EpisodeSpec, OpponentPool, lua_difficulties
from ml.train.recipes import Recipe


class Curriculum(Protocol):
    """约定训练器如何按所需局数请求一批对局配置。"""

    def schedule(self, count: int) -> EpisodeQueue:
        """为接下来的 count 局安排起点和对手，按执行顺序装入队列。"""
        ...


class BalancedCurriculum:
    """用配方种子控制一条可复现的抽样序列，对手和 Lua 难度分别加权。"""

    def __init__(self, recipe: Recipe, snapshots: Sequence[Mapping[str, str]] = ()):
        """构建两个抽样池，若提供快照则只保留与 sourceType 匹配的编号，全部不符时报错。"""
        self.rng = Random(recipe.seed)
        self.opponents = OpponentPool(recipe.opponentMix)
        self.difficulties = lua_difficulties(recipe.luaDifficulties)
        self.anchors = [s["id"] for s in snapshots if s["sourceType"] == recipe.sourceType]
        if snapshots and not self.anchors:
            raise ValueError("No matching sourceType")

    def schedule(self, count: int) -> EpisodeQueue:
        """逐局抽取对手，仅对 Lua 抽难度，从可用起点中等概率选取快照，并分配 32 位种子。"""
        queue = EpisodeQueue()
        for _ in range(count):
            name = self.opponents.sample(self.rng)
            difficulty = self.difficulties.sample(self.rng) if name == "lua" else None
            anchor = self.rng.choice(self.anchors) if self.anchors else None
            queue.extend([EpisodeSpec(self.rng.getrandbits(32), name, difficulty, anchor)])
        return queue
