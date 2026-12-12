from collections.abc import Iterable
from random import Random
from typing import TypedDict


class ReplaySplit(TypedDict):
    seed: int
    trainSets: list[str]
    valSets: list[str]


def grouped_split(groups: Iterable[str], seed: int = 7) -> ReplaySplit:
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError("At least two distinct sets are required")
    Random(seed).shuffle(unique)
    n = max(1, round(len(unique) * 0.2))
    return ReplaySplit(seed=seed, trainSets=sorted(unique[n:]), valSets=sorted(unique[:n]))
