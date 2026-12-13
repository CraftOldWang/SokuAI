"""【ml/rollout/ 转移数据层】
描述一次决策前后的观测、奖励、持续帧数和结束原因。
工作进程客户端解码单条转移，采集器校验后将它们拼成优化器使用的批次。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from torch import Tensor


@dataclass(frozen=True)
class Observation:
    """一个环境的决策输入，含实体有效位、合法宏动作、各动作的延迟位集及回合起点标志。"""

    dense: tuple[float, ...]
    tokens: tuple[int, ...] = ()
    validity: tuple[int, ...] = ()
    macro_mask: tuple[int, ...] = ()
    delay_mask: tuple[int, ...] = ()
    round_start: bool = False
    forced: bool = False


@dataclass(frozen=True)
class Transition:
    """记录一次跨帧决策的结果。observation 供下一步使用，final_obs 保留自动重置前的末状态。"""

    env_id: int
    observation: Observation
    reward: float
    duration_frames: int
    discount: float
    terminated: bool = False
    truncated: bool = False
    final_obs: Observation | None = None

    def validate(self, gamma: float | None = None) -> None:
        """检查正帧数、有限奖励和结束标志。终止与截断互斥且都需末观测。

        终止折扣必须为零，给定 gamma 时其余转移按 discount = gamma^duration_frames 核对。
        """
        if (
            self.duration_frames < 1
            or not math.isfinite(self.reward)
            or not 0 <= self.discount <= 1
        ):
            raise ValueError("Invalid semi-MDP transition")
        if self.terminated and (self.truncated or self.discount != 0):
            raise ValueError("Invalid terminal discount or flags")
        if (self.terminated or self.truncated) and self.final_obs is None:
            raise ValueError("Missing final observation")
        if (
            gamma is not None
            and not self.terminated
            and not math.isclose(
                self.discount, gamma**self.duration_frames, rel_tol=1e-6, abs_tol=1e-8
            )
        ):
            raise ValueError("Discount mismatch")


@dataclass
class TransitionBatch:
    """奖励、帧数、折扣、结束标志和估值为 [时间, 环境]。

    观测和动作保持相同的前两维。hidden 和可选的 critic_hidden 保存块首的 [环境, 隐层] 记忆。
    reset 在消费本步观测前生效，valid 排除已结束分支的填充位。
    """

    reward: Tensor
    duration_frames: Tensor
    discount: Tensor
    terminated: Tensor
    truncated: Tensor
    final_obs: list[list[Observation | None]]
    dense: Tensor
    tokens: Tensor
    hidden: Tensor
    macro: Tensor
    delay: Tensor
    log_prob: Tensor
    value: Tensor
    next_value: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None
    reset: Tensor
    forced: Tensor
    valid: Tensor
    metrics: dict[str, float] = field(default_factory=dict)
    critic_hidden: Tensor | None = None
