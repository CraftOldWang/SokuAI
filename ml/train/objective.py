"""【ml/train/ 优化层】按采集块展开策略记忆，计算联合分布的裁剪目标。"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ml.networks import Policy
from ml.networks.encoder import sequence_segments
from ml.networks.policy import JointLogProbs
from ml.rollout import TransitionBatch
from ml.train.run import TrainingRun


@dataclass(frozen=True)
class ObjectiveBatch:
    """Only the minibatch tensors needed to recompute the PPO objective."""

    dense: Tensor
    tokens: Tensor
    hidden: Tensor
    critic_hidden: Tensor | None
    macro: Tensor
    delay: Tensor
    log_prob: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None
    reset: Tensor
    forced: Tensor


def unroll(
    model: Policy, batch: TransitionBatch | ObjectiveBatch, hidden: Tensor
) -> tuple[Tensor, Tensor]:
    """块内梯度贯穿连续决策，遇到终局后的首步或指定回合边界时清零。"""
    return model.encoder.sequence(batch.dense, batch.tokens, hidden, batch.reset, batch.forced)


@torch.no_grad()
def reference_probs(run: TrainingRun, batch: TransitionBatch) -> JointLogProbs | None:
    """冻结策略独立推进记忆，每批只缓存一次所有宏和延迟的对数概率。"""
    anchor = run.anchor
    if anchor is None:
        return None
    hidden = run.anchor_hidden
    if hidden is None or run.recipe.algorithm == "grpo":
        hidden = anchor.encoder.initial(batch.reward.size(1))
    features, state = unroll(anchor, batch, hidden)
    if run.recipe.algorithm == "ppo":
        done = batch.terminated[-1] | batch.truncated[-1]
        run.anchor_hidden = state.masked_fill(done[:, None], 0)
    return anchor.joint(features, batch.macro_mask, batch.delay_mask)


def clipped_objective(
    model: Policy,
    batch: TransitionBatch | ObjectiveBatch,
    advantage: Tensor,
    clip: float,
    *,
    returns: Tensor | None = None,
    adv_stats: tuple[Tensor, Tensor] | None = None,
    weights: Tensor | None = None,
    reference: JointLogProbs | None = None,
    value_coef: float = 0.5,
    entropy_coef: float = 0,
    kl_coef: float = 0,
    diagnostics: bool = True,
) -> dict[str, Tensor]:
    """对有效决策计算联合熵和正向 KL；PPO 记录归一化前的优势统计。"""

    def mean(x: Tensor) -> Tensor:
        """按有效权重或全部样本取均值。"""
        return x.mean() if weights is None else (x * weights).sum() / weights.sum().clamp_min(1e-12)

    critic_encoder = model.critic_encoder if returns is not None else None
    segments = None
    observes_forced = model.encoder.semantics["observeForcedSpan"]
    if (
        critic_encoder is not None
        and observes_forced == critic_encoder.semantics["observeForcedSpan"]
    ):
        segments = sequence_segments(batch.reset, None if observes_forced else batch.forced)
    actor_features, _ = model.encoder.sequence(
        batch.dense, batch.tokens, batch.hidden, batch.reset, batch.forced, segments=segments
    )
    policy = model.joint(actor_features, batch.macro_mask, batch.delay_mask)
    log_ratio = (policy.selected(batch.macro, batch.delay) - batch.log_prob).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    stats = {}
    if returns is not None:
        std, avg = adv_stats if adv_stats is not None else torch.std_mean(advantage, correction=0)
        stats = {"adv_mean": avg, "adv_std": std}
        advantage = torch.where(std > 1e-8, (advantage - avg) / std.clamp_min(1e-8), advantage)
    actor = -mean(torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage))
    value = actor.new_zeros(())
    if returns is not None:
        critic_features = actor_features
        if critic_encoder is not None:
            if batch.critic_hidden is None:
                raise ValueError("Separate critic requires initial critic_hidden")
            critic_features, _ = critic_encoder.sequence(
                batch.dense,
                batch.tokens,
                batch.critic_hidden,
                batch.reset,
                batch.forced,
                segments=segments,
            )
        value = mean((model.value_head(critic_features).squeeze(-1) - returns).square())
    entropy = mean(policy.entropy())
    kl = mean(policy.kl(reference)) if reference is not None else actor.new_zeros(())
    parts = {
        "loss": actor + value_coef * value - entropy_coef * entropy + kl_coef * kl,
        "policy_loss": actor,
        "value_loss": value,
        "entropy": entropy,
        "kl": kl,
        **stats,
    }
    if diagnostics:
        parts["approx_kl"] = mean((ratio - 1) - log_ratio)
        parts["clip_fraction"] = mean(((ratio - 1).abs() > clip).float())
    return parts
