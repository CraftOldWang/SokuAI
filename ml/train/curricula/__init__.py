"""【ml/train/curricula/ 课程调度层】
导出课程接口和按配方混合对手的默认实现。
PPO 和 GRPO 通过同一接口取得待重置的对局或分组起点。
"""

from .balanced import BalancedCurriculum, Curriculum

__all__ = ["Curriculum", "BalancedCurriculum"]
