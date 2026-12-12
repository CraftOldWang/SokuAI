from collections.abc import Mapping, Sequence
from random import Random
from typing import Protocol

from ml.sampling import EpisodeQueue, EpisodeSpec, OpponentPool, lua_difficulties
from ml.train.recipes import Recipe


class Curriculum(Protocol):
    def schedule(self, count: int) -> EpisodeQueue: ...


class BalancedCurriculum:
    def __init__(self, recipe: Recipe, snapshots: Sequence[Mapping[str, str]] = ()):
        self.rng = Random(recipe.seed)
        self.opponents = OpponentPool(recipe.opponentMix)
        self.difficulties = lua_difficulties(recipe.luaDifficulties)
        self.anchors = [s["id"] for s in snapshots if s["sourceType"] == recipe.sourceType]
        if snapshots and not self.anchors:
            raise ValueError("No matching sourceType")

    def schedule(self, count: int) -> EpisodeQueue:
        queue = EpisodeQueue()
        for _ in range(count):
            name = self.opponents.sample(self.rng)
            difficulty = self.difficulties.sample(self.rng) if name == "lua" else None
            anchor = self.rng.choice(self.anchors) if self.anchors else None
            queue.extend([EpisodeSpec(self.rng.getrandbits(32), name, difficulty, anchor)])
        return queue
