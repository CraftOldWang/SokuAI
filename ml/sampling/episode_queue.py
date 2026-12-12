"""【ml/sampling/ 对局调度层】
用一条配置记录复现对局所需的种子、对手和可选起点。
课程按抽样顺序入队，训练器按批取出交给环境重置函数。
"""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class EpisodeSpec:
    """描述一局的随机种子和对手，difficulty 指定难度，anchor 指向可复用的起始快照。"""
    seed: int
    opponent: str
    difficulty: str | None = None
    anchor: str | None = None


class EpisodeQueue:
    """按先进先出顺序交付预先排好的对局，保留课程生成的次序。"""

    def __init__(self, episodes: Iterable[EpisodeSpec] = ()):
        """按输入顺序将已有对局装入双端队列，默认从空队列开始。"""
        self.pending = deque(episodes)

    def extend(self, episodes: Iterable[EpisodeSpec]) -> None:
        """把新一批对局依次追加到现有计划末尾。"""
        self.pending.extend(episodes)

    def take(self, count: int) -> list[EpisodeSpec]:
        """从队首取走 count 局。数量非正或库存不足时整批拒绝，避免只取出一部分。"""
        if count < 1 or count > len(self.pending):
            raise ValueError("Insufficient queued episodes")
        return [self.pending.popleft() for _ in range(count)]
