from collections.abc import Mapping
from math import isfinite
from random import Random


class OpponentPool:
    def __init__(self, weights: Mapping[str, float]):
        if not weights or any(not name or not isfinite(w) or w <= 0 for name, w in weights.items()):
            raise ValueError("Expected positive finite opponent weights")
        self.names = tuple(weights)
        self.weights = tuple(weights.values())

    def sample(self, rng: Random) -> str:
        return rng.choices(self.names, weights=self.weights, k=1)[0]
