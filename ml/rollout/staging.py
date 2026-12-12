"""【ml/rollout/ 张量准备层】
把环境的逐条观测拼成模型设备上的小批张量。
采集器推理时需要合法动作掩码，只计算下一状态价值时可省去掩码传输。
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .transitions import Observation


@dataclass
class Staged:
    """每行对应一个环境，数值列末尾附有效位，离散编号与可选的两种动作掩码单独存放。"""
    dense: Tensor
    tokens: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None


def stage(
    observations: Sequence[Observation], device: torch.device, *, include_masks: bool = True
) -> Staged:
    """按输入顺序打包非空观测，启用掩码时要求各行宽度一致。CUDA 路径用锁页内存发起非阻塞传输。"""

    def tensor(rows: list[tuple[float, ...]], dtype: torch.dtype) -> Tensor:
        """按指定精度构建主机张量并传到目标设备，只有发往 CUDA 时才锁页。"""
        return torch.tensor(rows, dtype=dtype, pin_memory=device.type == "cuda").to(
            device, non_blocking=True
        )

    if not observations:
        raise ValueError("Missing observations")
    if include_masks and len({(len(o.macro_mask), len(o.delay_mask)) for o in observations}) > 1:
        raise ValueError("Inconsistent action masks")
    return Staged(
        tensor([o.dense + o.validity for o in observations], torch.float32),
        tensor([o.tokens for o in observations], torch.long),
        tensor([o.macro_mask for o in observations], torch.bool)
        if include_masks and observations[0].macro_mask
        else None,
        tensor([o.delay_mask for o in observations], torch.long)
        if include_masks and observations[0].delay_mask
        else None,
    )
