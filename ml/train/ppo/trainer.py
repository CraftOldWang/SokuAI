"""【ml/train/ppo/ 算法优化层】
根据每次决策实际跨过的帧数估计优势，限制新旧策略的概率比变化对目标的影响。
从批量采集器取得转移，复用同一批优势和价值目标执行多轮更新。
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.networks import Policy
from ml.networks.policy import JointLogProbs
from ml.rollout import RolloutCollector, Shard, TransitionBatch
from ml.sampling import EpisodeSpec
from ml.train.curricula import BalancedCurriculum, Curriculum
from ml.train.objective import (
    ObjectiveBatch,
    clipped_objective,
    demo_objective,
    reference_probs,
    unroll,
)
from ml.train.recipes import Recipe
from ml.train.run import BackwardDone, TrainingRun

from .graph import PPOGraph, PPOInputs


def gae(
    batch: TransitionBatch, lam: float, mode: Literal["frame", "decision"] = "frame"
) -> tuple[Tensor, Tensor]:
    """按帧或按决策衰减优势，终止和截断都切断递推，截断保留末帧估值。"""
    delta = batch.reward + batch.discount * batch.next_value - batch.value
    trace = torch.zeros_like(delta[0])
    advantage = torch.empty_like(delta)
    decay = batch.discount * (torch.pow(lam, batch.duration_frames) if mode == "frame" else lam)
    decay = decay.masked_fill(batch.terminated | batch.truncated, 0)
    for t in reversed(range(len(delta))):
        trace = delta[t] + decay[t] * trace
        advantage[t] = trace
    return advantage, advantage + batch.value


def ppo_loss(
    model: Policy, batch: TransitionBatch, advantage: Tensor, returns: Tensor, clip: float
) -> Tensor:
    """用采集时的记忆与掩码重算动作概率，取裁剪前后较小的策略目标取负，再加一半价值均方误差。"""
    return clipped_objective(model, batch, advantage, clip, returns=returns, diagnostics=False)[
        "loss"
    ]


def _lanes(batch: TransitionBatch, index: Tensor) -> ObjectiveBatch:
    """按环境列选取目标所需的整段输入和块首记忆。"""

    def select(x: Tensor) -> Tensor:
        """保留整段时间轴，沿第二维选列。"""
        return x.index_select(1, index)

    return ObjectiveBatch(
        dense=select(batch.dense),
        tokens=select(batch.tokens),
        hidden=batch.hidden.index_select(0, index),
        critic_hidden=(
            batch.critic_hidden.index_select(0, index) if batch.critic_hidden is not None else None
        ),
        macro=select(batch.macro),
        delay=select(batch.delay),
        log_prob=select(batch.log_prob),
        macro_mask=select(batch.macro_mask) if batch.macro_mask is not None else None,
        delay_mask=select(batch.delay_mask) if batch.delay_mask is not None else None,
        reset=select(batch.reset),
        forced=select(batch.forced),
    )


@torch.no_grad()
def _diagnostics(
    model: Policy, batch: TransitionBatch, returns: Tensor, clip: float, reset_cpu: Tensor
) -> dict[str, float]:
    """用最终策略重放已选动作，用采集时的估值衡量回报解释方差。"""
    features, _ = unroll(model, batch, batch.hidden, reset_cpu=reset_cpu)
    output = model.heads(
        features.flatten(0, 1),
        batch.hidden,
        batch.macro.flatten(),
        batch.macro_mask.flatten(0, 1) if batch.macro_mask is not None else None,
        batch.delay_mask.flatten(0, 1) if batch.delay_mask is not None else None,
    )
    logp = output.log_prob(batch.delay.flatten()).view_as(batch.log_prob)
    log_ratio = (logp - batch.log_prob).clamp(-20, 20)
    change = log_ratio.expm1()
    residual_variance = (returns - batch.value).var(correction=0)
    metrics = {
        "approx_kl": (change - log_ratio).mean(),
        "clip_fraction": (change.abs() > clip).float().mean(),
        "explained_variance": 1 - residual_variance / (returns.var(correction=0) + 1e-8),
        "residual_variance": residual_variance,
        "attack_rate": ((batch.macro >= 28) & (batch.macro <= 51)).float().mean(),
        "wait_rate": (batch.macro == 0).float().mean(),
        "guard_rate": ((batch.macro == 2) | (batch.macro == 4)).float().mean(),
    }
    if output.cycle_logits is not None:
        eligible = ~output.cycle_logits.isneginf()
        metrics["cycle_eligible"] = eligible.sum().float()
        metrics["cycle_presses"] = (batch.delay >= output.delay_logits.size(-1)).sum().float()
        metrics["cycle_prob"] = output.cycle_logits.sigmoid().sum() / eligible.sum().clamp_min(1)
    return dict(zip(metrics, torch.stack(list(metrics.values())).tolist(), strict=True))


def optimize(
    run: TrainingRun,
    batch: TransitionBatch,
    epochs: int | None = None,
    *,
    update_started: float | None = None,
) -> None:
    """整批固定优势、归一化统计和参考概率，每轮打乱环境列并保留时间顺序。"""
    if update_started is None:
        update_started = perf_counter() - batch.metrics.get("rollout_ms", 0.0) / 1000
    r = run.recipe
    # 参考策略、小批次和最终诊断共用一次回传的重置标记。
    reset_cpu = batch.reset.cpu()
    advantage, returns = gae(batch, r.gaeLambda, r.gaeMode)
    adv_stats = torch.std_mean(advantage, correction=0)
    reference = reference_probs(run, batch, reset_cpu=reset_cpu)
    steps, envs = advantage.shape
    width = max(1, r.minibatchSize // steps)
    graph = PPOGraph.prepare(run, (steps, min(width, envs)))

    def objective(data: PPOInputs, cuts: Tensor) -> dict[str, Tensor]:
        return clipped_objective(
            run.model,
            data.batch,
            data.advantage,
            r.clip,
            returns=data.returns,
            adv_stats=data.stats,
            reference=data.reference,
            value_coef=r.valueCoef,
            entropy_coef=r.entropyCoef,
            kl_coef=r.klCoef,
            diagnostics=False,
            reset_cpu=cuts,
        )

    def minibatch(inputs: PPOInputs, cuts: Tensor) -> dict[str, Tensor] | BackwardDone:
        # Keep autograd references local so the generator cannot retain an eager
        # loss across the first side-stream capture.
        replay = graph.try_replay(run, inputs, cuts, objective) if graph else None
        losses = objective(inputs, cuts) if replay is None else replay
        if run.demo_sampler is not None and r.demoCoef > 0:
            demo = demo_objective(
                run.model,
                run.demo_sampler.sample(),
                r.demoDelayWeight,
                macro_class_weights=r.demoMacroClassWeights,
                unmask_primary=r.unmaskPrimary,
            )
            losses["loss"] = losses["loss"] + r.demoCoef * demo["demo_loss"]
            losses.update(demo)
            if replay is not None:
                # PPO scalars are detached. Only weighted Demo CE accumulates here.
                torch.autograd.backward(losses["loss"])
        return BackwardDone(losses) if replay is not None else losses

    def batches() -> Iterator[tuple[int, dict[str, Tensor] | BackwardDone]]:
        """按本轮排列逐批计算损失，尾批按实际列数计权。"""
        order = torch.randperm(envs, device="cpu") if width < envs else None
        indices = order.to(advantage.device, non_blocking=True) if order is not None else None
        resets = reset_cpu.index_select(1, order) if order is not None else reset_cpu
        for start in range(0, envs, width):
            part: TransitionBatch | ObjectiveBatch = batch
            adv, targets, ref = advantage, returns, reference
            if indices is not None:
                index = indices[start : start + width]
                part = _lanes(batch, index)
                adv = advantage.index_select(1, index)
                targets = returns.index_select(1, index)
                if reference is not None:
                    ref = JointLogProbs(
                        reference.macro.index_select(1, index),
                        reference.delay.index_select(1, index),
                    )
            inputs = PPOInputs(part, adv, targets, adv_stats, ref)
            yield adv.numel(), minibatch(inputs, resets[:, start : start + width])

    run.update_batches(
        batches,
        epochs=r.epochs if epochs is None else epochs,
        rollout=batch.metrics,
        update_started=update_started,
        evaluate=lambda: _diagnostics(run.model, batch, returns, r.clip, reset_cpu),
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
    with RolloutCollector(
        run.model, shards, recipe.gamma, micro_batch=recipe.batchSize, sink=run.sink
    ) as collector:
        for _ in range(recipe.updates):
            started = perf_counter()
            batch = collector.collect(steps)
            optimize(run, batch, epochs, update_started=started)
    return run.finish()
