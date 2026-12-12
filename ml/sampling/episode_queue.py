from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    opponent: str
    difficulty: str | None = None
    anchor: str | None = None


class EpisodeQueue:
    def __init__(self, episodes: Iterable[EpisodeSpec] = ()):
        self.pending = deque(episodes)

    def extend(self, episodes: Iterable[EpisodeSpec]) -> None:
        self.pending.extend(episodes)

    def take(self, count: int) -> list[EpisodeSpec]:
        if count < 1 or count > len(self.pending):
            raise ValueError("Insufficient queued episodes")
        return [self.pending.popleft() for _ in range(count)]
