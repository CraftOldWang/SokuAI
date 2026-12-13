"""【ml/train/curricula/ 课程调度层】
按训练配方抽取对手、Lua 难度和可选快照起点。
复用采样层的加权池，将生成的对局队列交给在线训练器。
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any, Protocol, TypedDict

from ml.sampling import EpisodeQueue, EpisodeSpec, OpponentPool, lua_difficulties
from ml.sampling.opponents import OpponentAssignment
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
        block_counts: Mapping[str, int] | None = None,
    ):
        """将冻结模型绑定到角色，快照行号始终指向过滤前的原池。"""
        self.rng = Random(recipe.seed)
        self.opponents = OpponentPool(recipe.opponentMix)
        self.difficulties = lua_difficulties(recipe.luaDifficulties)
        self.frozen = recipe.frozenOpponents
        self.characters = frozen_characters or {}
        self.block_counts = block_counts or {}
        self.snapshots = SnapshotSampler(
            snapshots, recipe.sourceType, recipe.snapshotCategory, recipe.freshStartRatio
        )

    def schedule(self, count: int) -> EpisodeQueue:
        """逐局确定对手和角色，再按角色抽取起点，最后分配 32 位种子。"""
        queue = EpisodeQueue()
        for _ in range(count):
            spec, scheduled = self.draw()
            self.snapshots.record(spec.anchor, scheduled)
            queue.extend([spec])
        return queue

    def draw(self) -> tuple[EpisodeSpec, bool]:
        """即时和前瞻调度使用同一个抽样顺序，统计推迟到派发时。"""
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
        anchor, scheduled = self.snapshots.draw(self.rng, character)
        return EpisodeSpec(self.rng.getrandbits(32), name, difficulty, anchor), scheduled


class LookaheadState(TypedDict):
    """只存 weights_only 可读的原生类型，列表顺序即原始抽样顺序。"""

    rng: tuple[Any, ...]
    pending: list[tuple[int, str, str | None, str | None, bool]]
    costs: list[int]
    block_size: int


class LookaheadSchedule:
    """整块抽样，每个物理空位只在当前块中选择。"""

    def __init__(
        self, recipe: Recipe, curriculum: BalancedCurriculum, state: LookaheadState | None = None
    ):
        self.curriculum = curriculum
        self.block_size = recipe.lookaheadBlockSize
        if self.block_size <= 0:
            raise ValueError("Expected positive lookaheadBlockSize")
        self.assignment = OpponentAssignment(
            [""] * (recipe.workers * recipe.envsPerWorker),
            curriculum.characters,
            recipe.workers,
            block_counts={**curriculum.block_counts, "selfplay": len(recipe.blockIds)},
        )
        self.pending: list[tuple[EpisodeSpec, bool]] = []
        if state is not None:
            if state["block_size"] != self.block_size:
                raise ValueError("Resume lookaheadBlockSize mismatch")
            curriculum.rng.setstate(state["rng"])
            self.pending = [
                (EpisodeSpec(seed, name, difficulty, anchor), scheduled)
                for seed, name, difficulty, anchor, scheduled in state["pending"]
            ]
            # 在线续训重新启动全部环境，首次派发会同时清空这些负载。
            if len(state["costs"]) == len(self.assignment.costs):
                self.assignment.costs[:] = state["costs"]

    def state_dict(self) -> LookaheadState:
        return {
            "rng": self.curriculum.rng.getstate(),
            "pending": [
                (s.seed, s.opponent, s.difficulty, s.anchor, scheduled)
                for s, scheduled in self.pending
            ],
            "costs": self.assignment.costs.copy(),
            "block_size": self.block_size,
        }

    def dispatch(self, slots: Sequence[int]) -> dict[int, EpisodeSpec]:
        episodes = {}
        for index, slot in enumerate(self.assignment.vacancies(slots)):
            if not self.pending:
                self.pending = [self.curriculum.draw() for _ in range(self.block_size)]
            costs = [self.assignment.checkpoint_cost(s.opponent) for s, _ in self.pending]
            pick = self.assignment.select(slot, costs, len(slots) - index)
            spec, scheduled = self.pending.pop(pick)
            self.curriculum.snapshots.record(spec.anchor, scheduled)
            episodes[slot] = spec
        return episodes
