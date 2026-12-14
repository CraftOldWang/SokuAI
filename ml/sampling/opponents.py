"""【ml/sampling/ 对手采样层】
按相对权重选择名称，同一实现也可抽取 Lua 难度。
课程传入自己的随机数生成器，让种子控制整段抽样顺序。
"""

from collections.abc import Iterator, Mapping, Sequence
from math import isfinite
from pathlib import Path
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


class OpponentAssignment:
    """按角色开销分配物理槽位，保留原始抽样列号和未结束的对局。"""

    def __init__(
        self,
        names: Sequence[str],
        characters: Mapping[str, int],
        workers: int,
        *,
        block_counts: Mapping[str, int] | None = None,
    ):
        if workers < 1 or not names or len(names) % workers:
            raise ValueError("Expected equal nonempty shards")
        self.width = len(names) // workers
        self.workers = workers
        self.ids = {**characters, **{str(Path(k).resolve()): v for k, v in characters.items()}}
        self.modern = {
            alias
            for path, count in (block_counts or {}).items()
            if count == 10
            for alias in (path, str(Path(path).resolve()))
        }
        self.costs = [0] * len(names)
        placement = self.assign(dict(enumerate(names)))
        self.order = [placement[i] for i in range(len(names))]

    def checkpoint_cost(self, name: str) -> int:
        """前瞻调度按导出模型的角色与观测块数估算规划负载。"""
        if name == "selfplay":
            return 2 if name in self.modern else 1
        if not name.endswith(".json") and name not in self.ids:
            return 0
        path = name.removeprefix("neural:")
        character = self.ids.get(path, 5)
        if character == 5:
            return 2 if path in self.modern else 1
        return {0: 3, 2: 3, 13: 4, 6: 5, 7: 5}.get(character, 2)

    def _load(self, worker: int) -> int:
        start = worker * self.width
        return sum(self.costs[start : start + self.width])

    def vacancies(self, slots: Sequence[int]) -> Iterator[int]:
        """先移除全部结束的对局，按剩余空位数和当前负载逐个补位。"""
        free: dict[int, list[int]] = {}
        for slot in sorted(slots, reverse=True):
            free.setdefault(slot // self.width, []).append(slot)
            self.costs[slot] = 0
        while free:
            worker = min(free, key=lambda w: (-len(free[w]), self._load(w), w))
            yield free[worker].pop()
            if not free[worker]:
                del free[worker]

    def select(self, slot: int, costs: Sequence[int], vacancies: int) -> int:
        """按待选平均成本估计填满后的目标均载。稳定取最早抽到的同分候选。"""
        # 分子、分母分开，避免浮点舍入打破等距候选的原始顺序。
        scale = self.workers * len(costs)
        target = sum(self.costs) * len(costs) + vacancies * sum(costs)
        load = self._load(slot // self.width)
        pick = min(range(len(costs)), key=lambda i: abs((load + costs[i]) * scale - target))
        self.costs[slot] = costs[pick]
        return pick

    def _cost(self, name: str) -> int:
        """通用规划优先分散，长硬直预测较多的幽幽子、蕾米莉亚和衣玖排在前面。"""
        if not name.endswith(".json"):
            return 0
        character = self.ids.get(name.removeprefix("neural:"), 5)
        return {5: 1, 13: 3, 6: 4, 7: 5}.get(character, 2)

    def assign(self, names: Mapping[int, str]) -> dict[int, int]:
        """仅在同一步空出的槽位间调配，返回目标槽位到原槽位的映射。"""
        costs = {slot: self._cost(name) for slot, name in names.items()}
        if len(set(costs.values())) <= 1:
            for slot, cost in costs.items():
                self.costs[slot] = cost
            return {slot: slot for slot in names}
        free: dict[int, list[int]] = {}
        for slot in sorted(names, reverse=True):
            free.setdefault(slot // self.width, []).append(slot)
            self.costs[slot] = 0

        def load(worker: int) -> tuple[int, int, int]:
            """先均分通用对手数，再比较预测成本，编号用于稳定打破平局。"""
            start = worker * self.width
            live = self.costs[start : start + self.width]
            return sum(c > 1 for c in live), sum(live), worker

        ranked = iter(sorted(names, key=costs.__getitem__, reverse=True))
        placement: dict[int, int] = {}
        while free:
            for worker in sorted(free, key=load):
                slot = free[worker].pop()
                if not free[worker]:
                    del free[worker]
                source = next(ranked)
                placement[slot] = source
                self.costs[slot] = costs[source]
        return placement
