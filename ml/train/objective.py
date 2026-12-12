"""【ml/train/ 优化层】两种在线算法共用的掩码策略损失。"""

import torch
from torch import Tensor

from ml.networks import Policy, PolicyOutput
from ml.rollout import TransitionBatch


def clipped_objective(
    model: Policy,
    batch: TransitionBatch,
    advantage: Tensor,
    clip: float,
    *,
    returns: Tensor | None = None,
    weights: Tensor | None = None,
    anchor: Policy | None = None,
    value_coef: float = 0.5,
    entropy_coef: float = 0,
    kl_coef: float = 0,
) -> dict[str, Tensor]:
    """对合法宏和已采样宏的条件延迟计算熵与 KL，分组权重排除重置后的尾段。"""

    def predict(policy: Policy) -> PolicyOutput:
        output: PolicyOutput = policy(
            batch.dense,
            batch.tokens,
            batch.hidden,
            macro=batch.macro,
            macro_mask=batch.macro_mask,
            delay_mask=batch.delay_mask,
            auxiliary=False,
        )
        return output

    def mean(x: Tensor) -> Tensor:
        return x.mean() if weights is None else (x * weights).sum() / weights.sum()

    output = predict(model)
    ratio = (output.log_prob(batch.delay) - batch.log_prob).exp()
    actor = -mean(torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage))
    value = actor.new_zeros(()) if returns is None else (output.value - returns).square().mean()
    entropy = actor.new_zeros(())
    kl = actor.new_zeros(())
    with torch.no_grad():
        reference = predict(anchor) if anchor is not None else None
    for name in ("macro_logits", "delay_logits"):
        logits: Tensor = getattr(output, name)
        # 非法位置概率为零，先清除负无穷再做乘法。
        invalid = logits.isneginf()
        logp = logits.log_softmax(-1).masked_fill(invalid, 0)
        p = logits.softmax(-1)
        entropy = entropy - mean((p * logp).sum(-1))
        if reference is not None:
            target: Tensor = getattr(reference, name)
            logq = target.log_softmax(-1).masked_fill(invalid, 0)
            kl = kl + mean((p * (logp - logq)).sum(-1))
    return {
        "loss": actor + value_coef * value - entropy_coef * entropy + kl_coef * kl,
        "policy_loss": actor,
        "value_loss": value,
        "entropy": entropy,
        "kl": kl,
    }
