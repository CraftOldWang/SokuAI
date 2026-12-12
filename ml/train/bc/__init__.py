"""【ml/train/bc/ 行为克隆层】
导出示范动作的加权损失和完整训练入口。
调用方可单独计算一批标签的损失，也可交给训练器按轮更新策略。
"""

from .trainer import bc_loss, train

__all__ = ["train", "bc_loss"]
