"""【ml/train/grpo/ 算法优化层】
导出组内优势、裁剪损失和分组训练入口。
训练器从同一局面采集多条轨迹，用相对回报更新共享策略。
"""

from .trainer import group_advantages, grpo_loss, train

__all__ = ["grpo_loss", "group_advantages", "train"]
