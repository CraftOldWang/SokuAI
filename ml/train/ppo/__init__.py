"""【ml/train/ppo/ 算法优化层】
导出广义优势估计、裁剪损失和 PPO 训练入口。
采集器提供旧策略的决策记录，训练器据此联合更新策略与价值头。
"""

from .trainer import gae, ppo_loss, train

__all__ = ["gae", "ppo_loss", "train"]
