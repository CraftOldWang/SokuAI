"""【ml/train/ 优化层】按采集块展开策略记忆，计算联合分布的裁剪目标。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from contracts import load_action_contract
from ml.datasets.demo_windows import DemoBatch, attack_targets
from ml.networks import Policy
from ml.networks.encoder import sequence_segments
from ml.networks.policy import DELAYS, MACROS, JointLogProbs
from ml.rollout import TransitionBatch
from ml.train.run import TrainingRun

if TYPE_CHECKING:
    from ml.train.recipes.schema import DemoMacroClassWeights

_MACRO_NAMES = load_action_contract().macroNames
_WAIT = _MACRO_NAMES.index("WAIT")
_CYCLE_HAND = _MACRO_NAMES.index("CYCLE_HAND")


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


def demo_objective(
    model: Policy,
    batch: DemoBatch,
    delay_weight: float = 1.0,
    macro_class_weights: DemoMacroClassWeights | None = None,
) -> dict[str, Tensor]:
    """Unroll actor memory through the demo and score the eligible decisions."""
    hidden = model.encoder.initial(batch.dense.size(0))
    reset = torch.zeros_like(batch.supervise_mask.T, dtype=torch.bool)
    features, state = model.encoder.sequence(
        batch.dense.transpose(0, 1), batch.tokens.transpose(0, 1), hidden, reset
    )
    macro = batch.macro.flatten().long()
    delay = batch.delay.flatten().long()
    macro_target = macro.clamp(0, MACROS - 1)
    delay_target = delay.clamp(0, DELAYS - 1)
    macro_mask = batch.macro_mask.flatten(0, 1).bool()
    delay_mask = batch.delay_mask.flatten(0, 1)
    chosen_delay = delay_mask.gather(1, macro_target[:, None])
    delay_bits = 1 << torch.arange(DELAYS, device=delay.device)
    legal_delays = (chosen_delay & delay_bits) != 0
    supervised = (
        (batch.supervise_mask.flatten() > 0)
        & (macro == macro_target)
        & (delay == delay_target)
        & macro_mask.gather(1, macro_target[:, None]).squeeze(1)
        & legal_delays.gather(1, delay_target[:, None]).squeeze(1)
    )
    legal_count = macro_mask.sum(1)
    macro_rows = supervised & (legal_count > 1)
    delay_rows = supervised & (batch.is_cancel_context.flatten() > 0) & (legal_delays.sum(1) > 1)
    out = model.heads(
        features.transpose(0, 1).flatten(0, 1),
        state,
        macro_target,
        macro_mask,
        delay_mask,
        critic=False,
    )
    macro_logits = out.macro_logits[macro_rows]
    macro_labels = macro[macro_rows]
    macro_count, delay_count = macro_rows.sum(), delay_rows.sum()
    wait = macro_labels == _WAIT
    attack = attack_targets(macro_labels)
    classes = macro_class_weights
    if classes is None:
        denom = macro_count.clamp_min(1)
        macro_ce = cross_entropy(macro_logits, macro_labels, reduction="sum") / denom
        wait_share = wait.sum() / denom
        attack_share = attack.sum() / denom
    else:
        # Legal WAIT plus exactly one other macro, regardless of available delays.
        cycle_only = (macro_mask[:, _CYCLE_HAND] & (legal_count == 2))[macro_rows]
        weights = torch.full_like(macro_labels, classes.movement, dtype=torch.float32)
        weights = torch.where(attack, classes.attack_cancel, weights)
        weights = torch.where(wait, classes.wait_other, weights)
        weights = torch.where(wait & cycle_only, classes.wait_cycle_only, weights)
        if batch.finisher_mask is not None:
            finisher = batch.finisher_mask.flatten()[macro_rows].bool()
            weights = torch.where(attack & finisher, classes.finisher, weights)
        total = weights.sum()
        denom = torch.where(total > 0, total, 1.0)
        losses = cross_entropy(macro_logits, macro_labels, reduction="none")
        macro_ce = (weights * losses).sum() / denom
        wait_share = (weights * wait).sum() / denom
        attack_share = (weights * attack).sum() / denom
    delay_ce = cross_entropy(
        out.delay_logits[delay_rows], delay[delay_rows], reduction="sum"
    ) / delay_count.clamp_min(1)
    macro_acc = (macro_logits.argmax(-1) == macro_labels).sum() / macro_count.clamp_min(1)
    return {
        "demo_loss": macro_ce + delay_weight * delay_ce,
        "demo_macro_ce": macro_ce,
        "demo_delay_ce": delay_ce,
        "demo_macro_acc": macro_acc,
        "demo_macro_rows": macro_count,
        "demo_wait_share": wait_share,
        "demo_weighted_attack_share": attack_share,
        "demo_delay_rows": delay_count,
    }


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
