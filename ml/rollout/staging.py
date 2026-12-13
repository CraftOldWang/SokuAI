"""【ml/rollout/ 张量准备层】
把环境的逐条观测拼成模型设备上的小批张量。
采集器推理时需要合法动作掩码，只计算下一状态价值时可省去掩码传输。
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .transitions import BufferField, Observation


@dataclass
class Staged:
    """每行对应一个环境，数值列末尾附有效位，离散编号与可选的两种动作掩码单独存放。"""

    dense: Tensor
    tokens: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None


type _Widths = tuple[int, int, int, int]


class _HostBatch:
    """准备到设备的数据。事件完成前，复制流仍拥有这块锁页内存。"""

    def __init__(self, width: _Widths, capacity: int, *, pin: bool):
        self.capacity = capacity
        self.buffers = tuple(
            None
            if i >= 2 and not columns
            else torch.empty((capacity, columns), dtype=dtype, pin_memory=pin)
            for i, (columns, dtype) in enumerate(
                zip(width, (torch.float32, torch.long, torch.bool, torch.long))
            )
        )
        self.arrays = tuple(b.numpy() if b is not None else None for b in self.buffers)
        self.event = torch.cuda.Event() if pin else None  # type: ignore[no-untyped-call]

    def load(self, observations: Sequence[Observation], device: torch.device) -> Staged:
        dense, tokens, macros, delays = self.arrays
        assert dense is not None and tokens is not None
        for i, o in enumerate(observations):
            n = len(o.dense)
            dense[i, :n] = _field(o.dense)
            dense[i, n:] = _field(o.validity)
            tokens[i] = _field(o.tokens)
            if macros is not None:
                macros[i] = _field(o.macro_mask)
            if delays is not None:
                delays[i] = _field(o.delay_mask)
        # The event also protects the slot if a later copy fails.
        try:
            results = [
                b[: len(observations)].to(device, non_blocking=True) if b is not None else None
                for b in self.buffers
            ]
        finally:
            if self.event is not None:
                self.event.record(torch.cuda.current_stream(device))
        d, t, m, a = results
        assert d is not None and t is not None
        return Staged(d, t, m, a)


def _field[T: (int, float)](
    field: tuple[T, ...] | BufferField[T],
) -> tuple[T, ...] | NDArray[np.float32 | np.int32 | np.uint8]:
    return field.values if isinstance(field, BufferField) else field


class Staging:
    """每个采集器独占暂存池，读取完成后才可覆盖主机缓冲区。"""

    def __init__(self, device: torch.device, capacity: int):
        self.device = device
        self.capacity = capacity
        self._slots: dict[_Widths, list[_HostBatch]] = {}

    def stage(self, observations: Sequence[Observation], *, include_masks: bool = True) -> Staged:
        if not observations:
            raise ValueError("Missing observations")
        first = observations[0]
        widths = (
            len(first.dense) + len(first.validity),
            len(first.tokens),
            len(first.macro_mask) if include_masks else 0,
            len(first.delay_mask) if include_masks else 0,
        )
        for o in observations:
            if len(o.dense) + len(o.validity) != widths[0] or len(o.tokens) != widths[1]:
                raise ValueError("Inconsistent observation widths")
            if include_masks and (len(o.macro_mask) != widths[2] or len(o.delay_mask) != widths[3]):
                raise ValueError("Inconsistent action masks")

        pin = self.device.type == "cuda"
        if not pin:
            # CPU output aliases its host storage and may outlive the current call.
            return _HostBatch(widths, len(observations), pin=False).load(observations, self.device)
        slots = self._slots.setdefault(widths, [])
        for slot in slots:
            assert slot.event is not None
            if slot.capacity >= len(observations) and slot.event.query():  # type: ignore[no-untyped-call]
                return slot.load(observations, self.device)
        slot = _HostBatch(widths, max(len(observations), self.capacity), pin=True)
        slots.append(slot)
        return slot.load(observations, self.device)

    def close(self) -> None:
        """释放缓冲区之前，等待所有仍在读取它们的设备流。"""
        for slots in self._slots.values():
            for slot in slots:
                assert slot.event is not None
                slot.event.synchronize()
        self._slots.clear()


def stage(
    observations: Sequence[Observation], device: torch.device, *, include_masks: bool = True
) -> Staged:
    """按输入顺序打包非空观测，启用掩码时要求各行宽度一致。CUDA 路径用锁页内存发起非阻塞传输。"""

    return Staging(device, len(observations)).stage(observations, include_masks=include_masks)
