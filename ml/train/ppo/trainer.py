"""【ml/train/ppo/ 算法优化层】
根据每次决策实际跨过的帧数估计优势，限制新旧策略的概率比变化对目标的影响。
从批量采集器取得转移，复用同一批优势和价值目标执行多轮更新。
"""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.networks import Policy
from ml.rollout import RolloutCollector, Shard, TransitionBatch
from ml.sampling import EpisodeSpec
from ml.train.curricula import BalancedCurriculum, Curriculum
from ml.train.recipes import Recipe
from ml.train.run import TrainingRun
from ml.train.objective import clipped_objective, reference_probs


def gae(batch: TransitionBatch, lam: float) -> tuple[Tensor, Tensor]:
    """沿时间倒推各环境的优势，保持优势和价值目标的时间与环境维度。

    非终止步的 discount = gamma^dt 已计入持续帧数，lam 每次决策只乘一次。
    终止和截断都切断跨局递推，截断步仍用末观测的 next_value 估值。
    """
    delta = batch.reward + batch.discount * batch.next_value - batch.value
    trace = torch.zeros_like(delta[0])
    advantage = torch.empty_like(delta)
    keep = ~(batch.terminated | batch.truncated)
    for t in reversed(range(len(delta))):
        trace = delta[t] + batch.discount[t] * lam * keep[t] * trace
        advantage[t] = trace
    return advantage, advantage + batch.value


def ppo_loss(
    model: Policy, batch: TransitionBatch, advantage: Tensor, returns: Tensor, clip: float
) -> Tensor:
    """用采集时的记忆与掩码重算动作概率，取裁剪前后较小的策略目标取负，再加一半价值均方误差。"""
    return clipped_objective(model, batch, advantage, clip, returns=returns)["loss"]


def optimize(run: TrainingRun, batch: TransitionBatch, epochs: int) -> None:
    """固定本批优势与价值目标，复用优化器多轮训练。"""
    r = run.recipe
    advantage, returns = gae(batch, r.gaeLambda)
    reference = reference_probs(run, batch)
    run.update(
        lambda: clipped_objective(
            run.model,
            batch,
            advantage,
            r.clip,
            returns=returns,
            reference=reference,
            value_coef=r.valueCoef,
            entropy_coef=r.entropyCoef,
            kl_coef=r.klCoef,
        ),
        epochs=epochs,
        rollout=batch.metrics,
    )


def train(
    recipe: Recipe,
    run_dir: Path,
    reset: Callable[[EpisodeSpec], Shard],
    *,
    curriculum: Curriculum | None = None,
    steps: int = 4,
    episodes: int = 1,
    epochs: int | None = None,
    model: Policy | None = None,
    sink: MetricSink | None = None,
    timer: CudaEventTimer | None = None,
) -> Policy:
    """用 reset 建立 episodes 个分片，采集 steps 个决策步并计算一次优势，复用该批更新 epochs 轮后保存策略。"""
    run = TrainingRun("ppo", recipe, run_dir, model, sink, timer)
    queue = (curriculum or BalancedCurriculum(recipe)).schedule(episodes)
    shards = [reset(spec) for spec in queue.take(episodes)]
    collector = RolloutCollector(
        run.model, shards, recipe.gamma, micro_batch=recipe.batchSize, sink=run.sink
    )
    for _ in range(recipe.updates):
        batch = collector.collect(steps)
        optimize(run, batch, recipe.epochs if epochs is None else epochs)
    return run.finish()
