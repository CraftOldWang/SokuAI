from collections.abc import Sequence
from ml.rollout import Observation, Shard, Transition
from ml.rollout.transport import Action
from ml.sampling import EpisodeSpec

from ml.networks import create_layout
from ml.train.recipes import starter

LAYOUT = create_layout(starter("ppo").blockIds)
WIDTH = LAYOUT.dense_dim + LAYOUT.capacity
TOKENS = LAYOUT.token_dim
OBS = Observation((0.2,) * LAYOUT.dense_dim, (1, 2) + (0,) * (TOKENS - 2), (0,) * LAYOUT.capacity)


class Stub:
    def __init__(self, branch: int):
        self.branch = branch
        self.tick = 0

    def submit(self, actions: Sequence[Action]) -> None:
        self.ids = [a[0] for a in actions]
        self.tick += 1

    def receive(self) -> list[Transition]:
        end = self.tick % 2 == 0
        return [
            Transition(
                i,
                OBS,
                float(self.branch + 1),
                2,
                0.997**2,
                False,
                end,
                Observation((0.1,) * LAYOUT.dense_dim, (2,) * TOKENS, OBS.validity)
                if end
                else None,
            )
            for i in self.ids
        ]


def shard(spec: EpisodeSpec, branch: int = 0) -> Shard:
    return Shard(Stub(branch), {spec.seed: OBS})
