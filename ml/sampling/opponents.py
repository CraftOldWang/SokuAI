"""【ml/sampling/ 对手采样层】
按相对权重选择名称，同一实现也可抽取 Lua 难度。
课程传入自己的随机数生成器，让种子控制整段抽样顺序。
"""

from collections.abc import Mapping
from math import isfinite
from random import Random


class OpponentPool:
    """保存名称与相对权重的一一对应关系，支持有放回抽样。"""

    def __init__(self, weights: Mapping[str, float]):
        """要求至少一个非空名称且权重均为有限正数，无需预先归一化。"""
        if not weights or any(not name or not isfinite(w) or w <= 0 for name, w in weights.items()):
            raise ValueError("Expected positive finite opponent weights")
        self.names = tuple(weights)
        self.weights = tuple(weights.values())

    def sample(self, rng: Random) -> str:
        """用调用方的 rng 按权重抽取一个名称，并推进该随机序列。"""
        return rng.choices(self.names, weights=self.weights, k=1)[0]
