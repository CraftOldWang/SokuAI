"""【ml/sampling/ 难度采样层】
限定 Lua 对手支持的难度名称，允许配方只选其中一部分。
配方校验和课程调度都通过这里创建加权抽样池。
"""

from collections.abc import Mapping

from .opponents import OpponentPool

DIFFICULTIES = ("easy", "normal", "hard", "super", "human")


def lua_difficulties(weights: Mapping[str, float]) -> OpponentPool:
    """拒绝未知难度，再按配置的正权重创建供 Lua 对局抽样的难度池。"""
    if set(weights).difference(DIFFICULTIES):
        raise ValueError("Unknown Lua difficulty")
    return OpponentPool(weights)
