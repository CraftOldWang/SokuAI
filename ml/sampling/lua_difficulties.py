from collections.abc import Mapping

from .opponents import OpponentPool

DIFFICULTIES = ("easy", "normal", "hard", "super", "human")


def lua_difficulties(weights: Mapping[str, float]) -> OpponentPool:
    if set(weights).difference(DIFFICULTIES):
        raise ValueError("Unknown Lua difficulty")
    return OpponentPool(weights)
