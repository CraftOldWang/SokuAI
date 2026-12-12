from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.networks import Policy, PolicyOutput
from ml.rollout import RolloutCollector, Shard, TransitionBatch
from ml.sampling import EpisodeSpec
from ml.train.curricula import BalancedCurriculum, Curriculum
from ml.train.recipes import Recipe
from ml.train.run import TrainingRun


def gae(batch: TransitionBatch, lam: float) -> tuple[Tensor, Tensor]:
    """Per-decision lambda. The environment already discounts elapsed frames."""
    delta = batch.reward + batch.discount * batch.next_value - batch.value
    trace = torch.zeros_like(delta[0])
    advantage = torch.empty_like(delta)
    keep = ~(batch.terminated | batch.truncated)
    for t in reversed(range(len(delta))):
        trace = delta[t] + batch.discount[t] * lam * keep[t] * trace
        advantage[t] = trace
    return advantage.flatten(), (advantage + batch.value).flatten()


def ppo_loss(
    model: Policy, batch: TransitionBatch, advantage: Tensor, returns: Tensor, clip: float
) -> Tensor:
    output: PolicyOutput = model(
        batch.dense,
        batch.tokens,
        batch.hidden,
        macro=batch.macro,
        macro_mask=batch.macro_mask,
        delay_mask=batch.delay_mask,
        auxiliary=False,
    )
    ratio = (output.log_prob(batch.delay) - batch.log_prob).exp()
    actor = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
    return actor + 0.5 * (output.value - returns).square().mean()


def train(
    recipe: Recipe,
    run_dir: Path,
    reset: Callable[[EpisodeSpec], Shard],
    *,
    curriculum: Curriculum | None = None,
    steps: int = 4,
    episodes: int = 1,
    epochs: int = 2,
    model: Policy | None = None,
    sink: MetricSink | None = None,
    timer: CudaEventTimer | None = None,
) -> Policy:
    run = TrainingRun("ppo", recipe, run_dir, model, sink, timer)
    queue = (curriculum or BalancedCurriculum(recipe)).schedule(episodes)
    shards = [reset(spec) for spec in queue.take(episodes)]
    collector = RolloutCollector(
        run.model, shards, recipe.gamma, micro_batch=recipe.batchSize, sink=run.sink
    )
    batch = collector.collect(steps)
    advantage, returns = gae(batch, recipe.gaeLambda)
    for _ in range(epochs):
        run.update(lambda: ppo_loss(run.model, batch, advantage, returns, recipe.clip))
    return run.finish()
