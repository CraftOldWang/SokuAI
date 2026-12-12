"""【ml/train/bc/ 行为克隆层】
让策略学习示范中的宏动作及其延迟，按样本权重计算损失。
从数据集选取有标签的窗口，利用共享编码器保留窗口内记忆，再交给 TrainingRun 更新。
"""

from pathlib import Path
from dataclasses import replace
from collections.abc import Iterator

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


def windows(dataset: BCDataset, run: TrainingRun) -> Iterator[BCDataset]:
    """打乱窗口，保留窗口内的示范顺序。按轮次派生排列，支持断点续训。"""
    r = run.recipe
    if dataset.macro_mode != "youmu":
        raise ValueError("Expected youmu BC macroMode")
    if dataset.block_ids is not None and dataset.block_ids != r.blockIds:
        raise ValueError("Dataset layout mismatch")
    valid = torch.where(dataset.weights > 0)[0]
    if not len(valid):
        raise ValueError("No valid labels")
    count = (len(valid) + r.batchSize - 1) // r.batchSize
    cycle, offset = divmod(run.step, count)
    generator = torch.Generator().manual_seed(r.seed + cycle)
    for i in torch.randperm(count, generator=generator).tolist()[offset:]:
        indices = valid[i * r.batchSize : (i + 1) * r.batchSize]
        batch = dataset.select(indices, run.device)
        if batch.episode_start is not None:
            batch.episode_start[1:] |= (indices[1:] != indices[:-1] + 1).to(run.device)
        yield batch


def train_updates(run: TrainingRun, dataset: BCDataset) -> Policy:
    """每次更新使用一个窗口，耗尽后重新洗牌。"""
    end = run.step + run.recipe.updates
    while run.step < end:
        for batch in windows(dataset, run):
            run.update(lambda: bc_loss(run.model, batch), epochs=run.recipe.epochs)
            if run.step == end:
                break
    return run.finish()


def train(
    recipe: Recipe,
    run_dir: Path,
    dataset: BCDataset,
    *,
    epochs: int | None = None,
    model: Policy | None = None,
    sink: MetricSink | None = None,
    timer: CudaEventTimer | None = None,
) -> Policy:
    """与命令行共用更新计数，每个窗口复用 epochs 轮。"""
    if epochs is not None:
        recipe = replace(recipe, epochs=epochs)
    run = TrainingRun("bc", recipe, run_dir, model, sink, timer)
    return train_updates(run, dataset)
