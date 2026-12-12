"""【ml/train/bc/ 行为克隆层】
让策略学习示范中的宏动作及其延迟，按样本权重计算损失。
按对局并行展开连续窗口，跨窗口传递记忆，监督只作用于有效决策。
"""

from pathlib import Path
from dataclasses import replace
from collections.abc import Iterator

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.datasets import BCDataset
from ml.networks import Policy
from ml.train.recipes import Recipe
from ml.train.run import TrainingRun


def _starts(data: BCDataset, reset_round: bool) -> Tensor:
    """只按显式对局和回合坐标确定边界。"""
    starts = (
        data.episode_start.clone()
        if data.episode_start is not None
        else torch.zeros_like(data.macro, dtype=torch.bool)
    )
    if reset_round and data.round_index is not None:
        starts[1:] |= data.round_index[1:] != data.round_index[:-1]
    starts[0] = True
    return starts


def _pack(data: BCDataset, indices: Tensor, ends: Tensor, device: torch.device) -> BCDataset:
    """索引形状为 [批量, 时间]，短局右侧填充不参与监督。"""
    pad = indices >= ends[:, None]
    batch = data.select(indices.masked_fill(pad, 0), device)
    pad = pad.to(device)
    batch.weights.masked_fill_(pad, 0)
    assert batch.episode_start is not None
    batch.episode_start.masked_fill_(pad, False)
    batch.forced = batch.forced_rows | pad
    return batch


def _evaluate(
    model: Policy, batch: BCDataset, hidden: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """整块投影和展开，只取监督行送入动作头，避免无效标签进入对数概率。"""
    if batch.macro.ndim == 1:
        starts = _starts(batch, model.encoder.semantics["resetOnRound"])
        begin = starts.nonzero().flatten()
        end = torch.cat((begin[1:], begin.new_tensor([len(batch)])))
        indices = begin[:, None] + torch.arange(int((end - begin).max()), device=begin.device)
        batch = _pack(replace(batch, episode_start=starts), indices, end, begin.device)
    if hidden is None:
        hidden = model.encoder.initial(len(batch))
    assert batch.episode_start is not None
    features, state = model.encoder.sequence(
        batch.dense.transpose(0, 1),
        batch.tokens.transpose(0, 1),
        hidden,
        batch.episode_start.T,
        batch.forced_rows.T,
    )
    valid = batch.supervised
    macro = batch.macro[valid]
    out = model.heads(
        features.transpose(0, 1)[valid],
        state,
        macro,
        batch.macro_mask[valid] if batch.macro_mask is not None else None,
        batch.delay_mask[valid] if batch.delay_mask is not None else None,
    )
    nll = -(out.log_prob(batch.delay[valid]) * batch.weights[valid]).sum()
    correct = (out.macro_logits.argmax(-1) == macro).sum()
    return nll, correct, state.detach()


def bc_loss(model: Policy, batch: BCDataset) -> Tensor:
    """按样本权重平均监督决策的联合负对数概率。"""
    loss, _, _ = _evaluate(model, batch)
    return loss / batch.weights[batch.supervised].sum().clamp_min(1e-30)


def windows(
    dataset: BCDataset, run: TrainingRun, cycle: int = 0, resume_at: int = 0
) -> Iterator[BCDataset]:
    """按局打乱，每组并行读取连续的时间块，保留无监督的上下文。"""
    r = run.recipe
    if dataset.macro_mode != "youmu":
        raise ValueError("Expected youmu BC macroMode")
    if dataset.block_ids is not None and dataset.block_ids != r.blockIds:
        raise ValueError("Dataset layout mismatch")
    if not dataset.supervised.any():
        raise ValueError("No valid labels")
    starts = _starts(dataset, r.recurrentSemantics["resetOnRound"])
    dataset = replace(dataset, episode_start=starts)
    begin = starts.nonzero().flatten()
    ends = torch.cat((begin[1:], begin.new_tensor([len(dataset)])))
    generator = torch.Generator().manual_seed(r.seed + cycle)
    order = torch.randperm(len(begin), generator=generator)
    lane_count = max(1, r.batchSize // 16)
    for i in range(0, len(order), lane_count):
        lanes = order[i : i + lane_count]
        first, last = begin[lanes], ends[lanes]
        length = int((last - first).max())
        width = max(1, r.batchSize // len(lanes))
        count = (length + width - 1) // width
        if resume_at >= count:
            resume_at -= count
            continue
        for offset in range(resume_at * width, length, width):
            steps = torch.arange(offset, min(offset + width, length), device=begin.device)
            yield _pack(dataset, first[:, None] + steps, last, run.device)
        resume_at = 0


@torch.no_grad()
def validate(run: TrainingRun, dataset: BCDataset) -> dict[str, float]:
    """按全验证集的监督权重汇总损失，宏准确率按决策数统计。"""
    run.model.eval()
    state = None
    totals = torch.zeros(4, device=run.device)
    for batch in windows(dataset, run):
        if state is not None and len(state) != len(batch):
            state = None
        nll, correct, state = _evaluate(run.model, batch, state)
        valid = batch.supervised
        totals += torch.stack((nll, batch.weights[valid].sum(), correct, valid.sum()))
    loss, weight, hits, count = totals.tolist()
    return {"val_loss": loss / weight, "val_macro_acc": hits / count}


def train_updates(run: TrainingRun, dataset: BCDataset, val: BCDataset | None = None) -> Policy:
    """跨块传递截断梯度后的记忆，同一块的各轮更新从相同记忆出发。"""
    end = run.step + run.recipe.updates
    cycle = offset = 0
    state = None
    if run.sequence_cursor is not None:
        cycle, offset, carry = run.sequence_cursor
        state = carry.to(run.device)
    while run.step < end:
        for index, batch in enumerate(windows(dataset, run, cycle, offset), offset):
            if state is not None and len(state) != len(batch):
                state = None
            valid = batch.supervised
            if not valid.any():
                with torch.no_grad():
                    _, _, state = _evaluate(run.model, batch, state)
                continue
            initial = state
            weight = batch.weights[valid].sum()

            def objective() -> Tensor:
                nonlocal state
                nll, _, state = _evaluate(run.model, batch, initial)
                run.sequence_cursor = (cycle, index + 1, state.clone())
                return nll / weight

            evaluate = None
            if val is not None and (
                run.step + 1 == end or (run.step + 1) % run.recipe.saveEvery == 0
            ):
                evaluate = lambda: validate(run, val)
            run.update(objective, epochs=run.recipe.epochs, evaluate=evaluate)
            if run.step == end:
                break
        cycle += 1
        offset = 0
        state = None
    return run.finish()


def train(
    recipe: Recipe,
    run_dir: Path,
    dataset: BCDataset,
    *,
    val: BCDataset | None = None,
    epochs: int | None = None,
    model: Policy | None = None,
    sink: MetricSink | None = None,
    timer: CudaEventTimer | None = None,
) -> Policy:
    """与命令行共用更新计数，每个窗口复用 epochs 轮。"""
    if epochs is not None:
        recipe = replace(recipe, epochs=epochs)
    run = TrainingRun("bc", recipe, run_dir, model, sink, timer)
    return train_updates(run, dataset, val)
