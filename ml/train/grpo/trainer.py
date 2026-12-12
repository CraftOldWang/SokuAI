"""【ml/train/grpo/ 算法优化层】
比较同一起点各分支的折扣回报，让得分较高的动作更容易被选中。
分组采集器保证同组分支相邻，TrainingRun 用裁剪后的策略损失更新模型。
"""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.networks import Policy, PolicyOutput
from ml.rollout import Shard, TransitionBatch
from ml.rollout.grouped import GroupedRolloutCollector
from ml.sampling import EpisodeSpec
from ml.train.curricula import BalancedCurriculum, Curriculum
from ml.train.recipes import Recipe
from ml.train.run import TrainingRun


def group_advantages(returns: Tensor, group_size: int) -> Tensor:
    """每连续 group_size 个回报为一组，减组均值再除以总体标准差加 1e-6，恢复原形状。"""
    if group_size < 2 or returns.numel() % group_size:
        raise ValueError("Invalid group size")
    groups = returns.reshape(-1, group_size)
    return (
        (groups - groups.mean(1, keepdim=True)) / (groups.std(1, correction=0, keepdim=True) + 1e-6)
    ).reshape_as(returns)


def grpo_loss(model: Policy, batch: TransitionBatch, group_size: int, clip: float) -> Tensor:
    """每条分支只累计到首次终止或截断，包含结束步奖励，排除自动重置后的轨迹。

    将组内优势用于裁剪新旧策略概率比，先按各分支有效步数平均，再对分支求均值。
    """
    # Only score the first trajectory from the anchor. Ignore any autoreset tail.
    keep = ~(batch.truncated | batch.terminated)
    prior = torch.cat((torch.ones_like(keep[:1]), keep[:-1]))
    valid = prior.cumprod(0)
    discounts = torch.cat((torch.ones_like(batch.discount[:1]), batch.discount[:-1])).cumprod(0)
    scores = (batch.reward * discounts * valid).sum(0)
    advantage = group_advantages(scores, group_size)
    output: PolicyOutput = model(
        batch.dense,
        batch.tokens,
        batch.hidden,
        macro=batch.macro,
        macro_mask=batch.macro_mask,
        delay_mask=batch.delay_mask,
        auxiliary=False,
    )
    ratio = (output.log_prob(batch.delay) - batch.log_prob).exp().view_as(valid)
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -((objective * valid).sum(0) / valid.sum(0)).mean()


def train(
    recipe: Recipe,
    run_dir: Path,
    branch: Callable[[EpisodeSpec, int], Shard],
    *,
    curriculum: Curriculum | None = None,
    steps: int = 4,
    groups: int = 1,
    epochs: int = 2,
    model: Policy | None = None,
    sink: MetricSink | None = None,
    timer: CudaEventTimer | None = None,
) -> Policy:
    """选取 groups 个起点，用 branch 为每个起点创建 groupSize 个分支，采集 steps 步后复用该批训练 epochs 轮。"""
    run = TrainingRun("grpo", recipe, run_dir, model, sink, timer)
    anchors = (curriculum or BalancedCurriculum(recipe)).schedule(groups).take(groups)
    collector = GroupedRolloutCollector(
        run.model, branch, recipe.gamma, recipe.groupSize, sink=run.sink
    )
    batch = collector.collect(anchors, steps)
    for _ in range(epochs):
        run.update(lambda: grpo_loss(run.model, batch, recipe.groupSize, recipe.clip))
    return run.finish()
