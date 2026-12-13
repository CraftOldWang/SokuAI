"""【ml/rollout/ 分组采集层】
从同一初始局面展开多条独立采样的轨迹。
GRPO 提供起点和分支工厂，由通用采集器按组连续收集各分支。
"""

from collections.abc import Callable, Sequence

from metrics.sink import MetricSink
from ml.networks import Policy
from ml.sampling import EpisodeSpec

from .collector import RolloutCollector, Shard
from .transitions import TransitionBatch


class GroupedRolloutCollector:
    """让同组分支从相同观测出发，便于用组内回报差异比较策略选择。"""

    def __init__(
        self,
        model: Policy,
        branch: Callable[[EpisodeSpec, int], Shard] | None,
        gamma: float,
        group_size: int,
        *,
        sink: MetricSink | None = None,
    ):
        """branch 接收起点配置和从零开始的组内编号，group_size 至少为 2。"""
        if group_size < 2:
            raise ValueError("Expected at least two branches")
        self.model = model
        self.branch = branch
        self.gamma = gamma
        self.group_size = group_size
        self.sink = sink

    def collect(self, anchors: Sequence[EpisodeSpec], steps: int) -> TransitionBatch:
        """检查每个分支只有一个环境且组内初始观测一致，再按起点和分支顺序采集 steps 步。"""
        if self.branch is None:
            raise ValueError("Missing branch factory")
        shards = []
        for anchor in anchors:
            group = [self.branch(anchor, i) for i in range(self.group_size)]
            if (
                any(len(s.observations) != 1 for s in group)
                or len({next(iter(s.observations.values())) for s in group}) != 1
            ):
                raise ValueError("Grouped rollouts must start at the same anchor")
            shards.extend(group)
        return self.collect_shards(shards, steps)

    def collect_shards(self, shards: Sequence[Shard], steps: int) -> TransitionBatch:
        """按分片内环境顺序检查起点，允许一个工作进程承载多个分支。"""
        observations = [obs for shard in shards for obs in shard.observations.values()]
        if len(observations) % self.group_size or any(
            len(set(observations[i : i + self.group_size])) != 1
            for i in range(0, len(observations), self.group_size)
        ):
            raise ValueError("Grouped rollouts must start at the same anchor")
        with RolloutCollector(self.model, shards, self.gamma, sink=self.sink) as collector:
            return collector.collect(steps, grouped=True)
