from collections.abc import Callable, Sequence

from metrics.sink import MetricSink
from ml.networks import Policy
from ml.sampling import EpisodeSpec

from .collector import RolloutCollector, Shard
from .transitions import TransitionBatch


class GroupedRolloutCollector:
    """Each branch restores the same reset spec with independent policy draws."""

    def __init__(
        self,
        model: Policy,
        branch: Callable[[EpisodeSpec, int], Shard],
        gamma: float,
        group_size: int,
        *,
        sink: MetricSink | None = None,
    ):
        if group_size < 2:
            raise ValueError("Expected at least two branches")
        self.model = model
        self.branch = branch
        self.gamma = gamma
        self.group_size = group_size
        self.sink = sink

    def collect(self, anchors: Sequence[EpisodeSpec], steps: int) -> TransitionBatch:
        shards = []
        for anchor in anchors:
            group = [self.branch(anchor, i) for i in range(self.group_size)]
            if (
                any(len(s.observations) != 1 for s in group)
                or len({next(iter(s.observations.values())) for s in group}) != 1
            ):
                raise ValueError("Grouped rollouts must start at the same anchor")
            shards.extend(group)
        return RolloutCollector(self.model, shards, self.gamma, sink=self.sink).collect(steps)
