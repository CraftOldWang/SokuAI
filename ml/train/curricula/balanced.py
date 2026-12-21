"""【ml/train/curricula/ 课程调度层】
按训练配方抽取对手、Lua 难度和可选快照起点。
复用采样层的加权池，将生成的对局队列交给在线训练器。
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any, NotRequired, Protocol, TypedDict

from ml.sampling import EpisodeQueue, EpisodeSpec, OpponentPool, lua_difficulties
from ml.sampling.opponents import OpponentAssignment
from ml.sampling.snapshots import QuotaSnapshotSampler, SnapshotSampler, SnapshotSamplingState
from ml.train.recipes import Recipe


class Curriculum(Protocol):
    """约定训练器如何按所需局数请求一批对局配置。"""

    def schedule(self, count: int) -> EpisodeQueue:
        """为接下来的 count 局安排起点和对手，按执行顺序装入队列。"""
        ...


@dataclass(frozen=True)
class _OpponentChoice:
    name: str
    character: int | None
    weight: float


class QuotaCurriculumState(TypedDict):
    rng: tuple[Any, ...]
    snapshots: SnapshotSamplingState
    opponents: list[tuple[str, int | None, float]]
    opponent_draws: dict[str, int]
    fresh_counts: NotRequired[dict[str, int]]
    snapshot_counts: NotRequired[dict[str, int]]
    difficulties: list[tuple[str, float]]


class BalancedCurriculum:
    """用配方种子控制一条可复现的抽样序列，对手和 Lua 难度分别加权。"""

    def __init__(
        self,
        recipe: Recipe,
        snapshots: Sequence[Mapping[str, str]] = (),
        frozen_characters: Mapping[str, int] | None = None,
        block_counts: Mapping[str, int] | None = None,
        *,
        pool_sha: str = "",
    ) -> None:
        """将冻结模型绑定到角色，快照行号始终指向过滤前的原池。"""
        self.rng = Random(recipe.seed)
        self.opponents = OpponentPool(recipe.opponentMix)
        # 每代首次派发先覆盖所有冻结策略，包括低权重的卡组变体。
        self.opening = list(recipe.leagueMembers or ())
        if self.opening:
            self.rng.shuffle(self.opening)
        self.difficulties = lua_difficulties(recipe.luaDifficulties)
        self.frozen = recipe.frozenOpponents
        self.characters = frozen_characters or {}
        self.block_counts = block_counts or {}
        self.snapshots: SnapshotSampler | QuotaSnapshotSampler
        self.fresh_counts: Counter[str] = Counter()
        self.snapshot_counts: Counter[str] = Counter()
        self.lua_fallback = recipe.snapshotLuaFallback and "lua" in recipe.opponentMix
        self.opponent_choices: tuple[_OpponentChoice, ...] = ()
        if recipe.snapshotSamplingMode == "quota_bag":
            self.snapshots = QuotaSnapshotSampler(
                snapshots,
                recipe.sourceType,
                recipe.snapshotCategory,
                recipe.freshStartRatio,
                seed=recipe.seed,
                pool_sha=pool_sha,
                target_char=recipe.charId,
                category_quotas=recipe.snapshotCategoryQuotas,
                character_quotas=recipe.snapshotCharacterQuotas,
            )
            self.opponent_choices = self._opponent_choices(bool(self.snapshots.bags))
            self.opponent_weight = sum(choice.weight for choice in self.opponent_choices)
            for character in self.snapshots.character_sizes:
                if not self.lua_fallback and not any(
                    choice.character in (None, character) for choice in self.opponent_choices
                ):
                    raise ValueError(f"No compatible opponent for snapshot character {character}")
        else:
            self.snapshots = SnapshotSampler(
                snapshots,
                recipe.sourceType,
                recipe.snapshotCategory,
                recipe.freshStartRatio,
                target_char=recipe.charId,
            )

    def _opponent_choices(self, has_snapshots: bool) -> tuple[_OpponentChoice, ...]:
        """Expand the frozen aliases while keeping the recipe's mix weights."""
        weights: dict[tuple[str, int | None], float] = {}
        for name, weight in zip(self.opponents.names, self.opponents.weights, strict=True):
            if name in ("selfplay", "neural", "frozen") and self.frozen:
                candidates = [f"neural:{path}" for path in self.frozen]
            elif name in ("neural", "frozen"):
                raise ValueError("Expected frozenOpponents for neural opponents")
            else:
                candidates = [name]
            for candidate in candidates:
                character: int | None = None
                if candidate in ("lua", "selfplay"):
                    character = 5
                elif candidate.endswith(".json"):
                    path = candidate.removeprefix("neural:")
                    character = (
                        self.characters[path] if has_snapshots else self.characters.get(path, 5)
                    )
                    candidate = f"neural:{Path(path).resolve()}"
                key = candidate, character
                weights[key] = weights.get(key, 0) + weight / len(candidates)
        return tuple(
            _OpponentChoice(name, char, weight) for (name, char), weight in weights.items()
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
        if isinstance(self.snapshots, QuotaSnapshotSampler):
            return self._draw_quota(self.snapshots)
        name = self.opening.pop() if self.opening else self.opponents.sample(self.rng)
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

    def _draw_quota(self, snapshots: QuotaSnapshotSampler) -> tuple[EpisodeSpec, bool]:
        anchor, character = (
            snapshots.reserve() if snapshots.wants_snapshot(self.rng) else (None, None)
        )
        # A bag reservation can only affect future snapshot tie-breaking.
        counts = self.fresh_counts if anchor is None else self.snapshot_counts
        total = counts.total() + 1
        options = [
            choice
            for choice in self.opponent_choices
            if character is None or choice.character in (None, character)
        ]
        if not options and self.lua_fallback:
            options = [choice for choice in self.opponent_choices if choice.name == "lua"]
        name = max(
            options,
            key=lambda choice: total * (choice.weight / self.opponent_weight) - counts[choice.name],
        ).name
        counts[name] += 1
        difficulty = self.difficulties.sample(self.rng) if name == "lua" else None
        return EpisodeSpec(self.rng.getrandbits(32), name, difficulty, anchor), anchor is not None

    def _quota_configuration(
        self,
    ) -> tuple[list[tuple[str, int | None, float]], list[tuple[str, float]]]:
        return (
            [(choice.name, choice.character, choice.weight) for choice in self.opponent_choices],
            list(zip(self.difficulties.names, self.difficulties.weights, strict=True)),
        )

    @property
    def opponent_draws(self) -> Counter[str]:
        """Combined totals for legacy checkpoint readers."""
        return self.fresh_counts + self.snapshot_counts

    def state_dict(self) -> QuotaCurriculumState | None:
        if not isinstance(self.snapshots, QuotaSnapshotSampler):
            return None
        opponents, difficulties = self._quota_configuration()
        return {
            "rng": self.rng.getstate(),
            "snapshots": self.snapshots.state_dict(),
            "opponents": opponents,
            "opponent_draws": dict(self.opponent_draws),
            "fresh_counts": dict(self.fresh_counts),
            "snapshot_counts": dict(self.snapshot_counts),
            "difficulties": difficulties,
        }

    def load_state_dict(self, state: QuotaCurriculumState, *, new_mix: bool = False) -> None:
        if not isinstance(self.snapshots, QuotaSnapshotSampler):
            raise TypeError("Snapshot sampling mode mismatch on resume")
        opponents, difficulties = self._quota_configuration()
        if new_mix and (
            state["opponents"] != opponents
            or state["snapshots"]["fresh_ratio"] != self.snapshots.fresh_ratio
        ):
            # Keep existing reservations and bag positions. Only new draws use the new mix.
            previous = {(name, char) for name, char, _ in state["opponents"]}
            current = {(name, char) for name, char, _ in opponents}
            if not previous <= current or state["difficulties"] != difficulties:
                raise ValueError("Incompatible reserved opponents on resume")
            state = {
                **state,
                "opponents": opponents,
                "opponent_draws": {},
                "fresh_counts": {},
                "snapshot_counts": {},
                "snapshots": {**state["snapshots"], "fresh_ratio": self.snapshots.fresh_ratio},
            }
        if (state["opponents"], state["difficulties"]) != (opponents, difficulties):
            raise ValueError("Snapshot opponent configuration mismatch on resume")
        self.snapshots.restore(state["snapshots"])
        self.rng.setstate(state["rng"])
        # Legacy totals mix both start types. Reusing them would carry starvation forward.
        self.fresh_counts = Counter(state.get("fresh_counts", {}))
        self.snapshot_counts = Counter(state.get("snapshot_counts", {}))

    quota_state_dict = state_dict
    restore_quota = load_state_dict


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
            if (
                isinstance(curriculum.snapshots, QuotaSnapshotSampler)
                and curriculum.rng.getstate() != state["rng"]
            ):
                raise ValueError("Snapshot quota and lookahead RNG states differ")
            curriculum.rng.setstate(state["rng"])
            self.pending = [
                (EpisodeSpec(seed, name, difficulty, anchor), scheduled)
                for seed, name, difficulty, anchor, scheduled in state["pending"]
            ]
            # 在线续训重新启动全部环境，首次派发会同时清空这些负载。
            if len(state["costs"]) == len(self.assignment.costs):
                self.assignment.costs[:] = state["costs"]
        snapshots = self.curriculum.snapshots
        if isinstance(snapshots, QuotaSnapshotSampler) and snapshots.pending != {
            spec.anchor for spec, _ in self.pending if spec.anchor is not None
        }:
            raise ValueError("Snapshot reservations do not match pending lookahead episodes")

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
                for _ in range(self.block_size):
                    snapshots = self.curriculum.snapshots
                    if isinstance(snapshots, QuotaSnapshotSampler) and not snapshots.can_reserve():
                        break
                    self.pending.append(self.curriculum.draw())
            costs = [self.assignment.checkpoint_cost(s.opponent) for s, _ in self.pending]
            pick = self.assignment.select(slot, costs, len(slots) - index)
            spec, scheduled = self.pending.pop(pick)
            self.curriculum.snapshots.record(spec.anchor, scheduled)
            episodes[slot] = spec
        return episodes
