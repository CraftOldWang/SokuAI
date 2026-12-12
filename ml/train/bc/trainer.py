"""【ml/train/bc/ 行为克隆层】
让策略学习示范中的宏动作及其延迟，按样本权重计算损失。
从数据集选取有标签的窗口，利用共享编码器保留窗口内记忆，再交给 TrainingRun 更新。
"""

from pathlib import Path

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.datasets import BCDataset
from ml.networks import Policy, PolicyOutput
from ml.train.recipes import Recipe
from ml.train.run import TrainingRun


def bc_loss(model: Policy, batch: BCDataset) -> Tensor:
    """用示范宏动作预测对应延迟，对联合负对数概率求加权平均。

    有对局或回合信息时按顺序展开 GRU，在对局开始、回合规则要求重置或非负帧号不再递增时清零记忆。
    缺少两类边界信息时整批独立推理。
    """
    # Ordered windows backpropagate through the GRU. Boundaries come from
    # exporter episodes and, for mixed sources, the start of each source.
    if batch.episode_start is None and batch.round_index is None:
        out: PolicyOutput = model(
            batch.dense,
            batch.tokens,
            macro=batch.macro,
            macro_mask=batch.macro_mask,
            delay_mask=batch.delay_mask,
            auxiliary=False,
        )
        logp = out.log_prob(batch.delay)
    else:
        starts = (
            torch.zeros_like(batch.macro, dtype=torch.bool)
            if batch.episode_start is None
            else batch.episode_start.clone()
        )
        if batch.round_index is not None and model.encoder.semantics["resetOnRound"]:
            starts[1:] |= batch.round_index[1:] != batch.round_index[:-1]
        if batch.frame_index is not None:
            starts[1:] |= (batch.frame_index[1:] >= 0) & (
                batch.frame_index[1:] <= batch.frame_index[:-1]
            )
        state = model.encoder.initial(1)
        likelihoods = []
        for i in range(len(batch)):
            row = slice(i, i + 1)
            state = state.masked_fill(starts[row, None], 0.0)
            prediction: PolicyOutput = model(
                batch.dense[row],
                batch.tokens[row],
                state,
                macro=batch.macro[row],
                macro_mask=batch.macro_mask[row] if batch.macro_mask is not None else None,
                delay_mask=batch.delay_mask[row] if batch.delay_mask is not None else None,
                auxiliary=False,
            )
            likelihoods.append(prediction.log_prob(batch.delay[row]))
            state = prediction.hidden
        logp = torch.cat(likelihoods)
    return -(logp * batch.weights).sum() / batch.weights.sum()


def train(
    recipe: Recipe,
    run_dir: Path,
    dataset: BCDataset,
    *,
    epochs: int = 1,
    model: Policy | None = None,
    sink: MetricSink | None = None,
    timer: CudaEventTimer | None = None,
) -> Policy:
    """校验数据布局并筛选正权重标签，按 epochs 轮打乱窗口但保留窗口内顺序，保存并交回策略。"""
    run = TrainingRun("bc", recipe, run_dir, model, sink, timer)
    if dataset.block_ids is not None and dataset.block_ids != recipe.blockIds:
        raise ValueError("Dataset layout mismatch")
    valid = torch.where(dataset.weights > 0)[0]
    if not len(valid):
        raise ValueError("No valid labels")
    for _ in range(epochs):
        # Shuffle windows, preserving the decision order within each window.
        for i in torch.randperm((len(valid) + recipe.batchSize - 1) // recipe.batchSize).tolist():
            indices = valid[i * recipe.batchSize : (i + 1) * recipe.batchSize]
            batch = dataset.select(indices, run.device)
            if batch.episode_start is not None:
                # A filtered, invalid label may be the first row of the next episode.
                batch.episode_start[1:] |= (indices[1:] != indices[:-1] + 1).to(run.device)
            run.update(lambda: bc_loss(run.model, batch))
    return run.finish()
