"""【ml/rollout/ 批量采集层】
统一导出采集器、工作进程客户端和转移数据结构。
PPO 与 GRPO 通过这些接口把策略决策和环境回包汇成训练批次。
"""

from .collector import RolloutCollector, Shard
from .grouped import GroupedRolloutCollector
from .transitions import Observation, Transition, TransitionBatch
from .transport import BinaryTransport
from .subprocess_transport import SubprocessBinaryTransport, SubprocessWorkerPool
from .workers import WorkerClient

__all__ = [
    "RolloutCollector",
    "Shard",
    "GroupedRolloutCollector",
    "Transition",
    "TransitionBatch",
    "Observation",
    "BinaryTransport",
    "WorkerClient",
    "SubprocessBinaryTransport",
    "SubprocessWorkerPool",
]
