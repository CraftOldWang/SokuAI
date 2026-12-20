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
from .transport import PacketRow


@dataclass
class Staged:
    """每行对应一个环境，数值列末尾附有效位，离散编号与可选的两种动作掩码单独存放。"""

    dense: Tensor
    tokens: Tensor
    macro_mask: Tensor | None
    delay_mask: Tensor | None


type _Widths = tuple[int, int, int, int]


class _HostViews:
    """同一块缓冲区按实际行数划分，复用写入用的 NumPy 视图。"""

    def __init__(self, data: Tensor, batch: Staged):
        self.data = data
        self.batch = batch
        self.dense = batch.dense.numpy()
        self.tokens = batch.tokens.numpy()
        self.macros = batch.macro_mask.numpy() if batch.macro_mask is not None else None
        self.delays = batch.delay_mask.numpy() if batch.delay_mask is not None else None
        self.device_view: tuple[Tensor, Staged] | None = None


class _HostBatch:
    """按列类型打包实际行，事件完成前复制流独占整块锁页内存。"""

    def __init__(self, width: _Widths, capacity: int, *, pin: bool):
        self.capacity = capacity
        self.width = width
        d, t, m, a = width
        self.row_bytes = 8 * (t + a) + 4 * d + m
        self.buffer = torch.empty(capacity * self.row_bytes, dtype=torch.uint8, pin_memory=pin)
        self._device_buffer: Tensor | None = None
        self._stream: torch.cuda.Stream | None = None
        self._views: dict[int, _HostViews] = {}
        self.event = torch.cuda.Event() if pin else None  # type: ignore[no-untyped-call]

    def _unpack(self, data: Tensor, count: int) -> Staged:
        # 先放两个 int64 列组，保证任意行数下起始地址都自然对齐。
        d, t, m, a = self.width
        tokens_end = count * t * 8
        delays_end = tokens_end + count * a * 8
        dense_end = delays_end + count * d * 4
        return Staged(
            data[delays_end:dense_end].view(torch.float32).view(count, d),
            data[:tokens_end].view(torch.long).view(count, t),
            data[dense_end:].view(torch.bool).view(count, m) if m else None,
            data[tokens_end:delays_end].view(torch.long).view(count, a) if a else None,
        )

    def _borrow(self, host: _HostViews, stream: torch.cuda.Stream) -> Staged:
        if self._device_buffer is None:
            self._device_buffer = torch.empty_like(self.buffer, device=stream.device)
        elif self._stream is not None and self._stream != stream:
            stream.wait_stream(self._stream)
            self._device_buffer.record_stream(stream)
        self._stream = stream
        if host.device_view is None:
            data = self._device_buffer[: len(host.data)]
            host.device_view = data, self._unpack(data, len(host.batch.dense))
        data, batch = host.device_view
        data.copy_(host.data, non_blocking=True)
        return batch

    def load(
        self, observations: Sequence[Observation | PacketRow], device: torch.device, *, borrow: bool
    ) -> Staged:
        count = len(observations)
        host = self._views.get(count)
        if host is None:
            data = self.buffer[: count * self.row_bytes]
            host = self._views[count] = _HostViews(data, self._unpack(data, count))
        dense, tokens, macros, delays = host.dense, host.tokens, host.macros, host.delays
        i = 0
        while i < count:
            o = observations[i]
            if isinstance(o, PacketRow):
                c = o.columns
                end = i + len(c.dense)
                n = c.dense.shape[1]
                dense[i:end, :n] = c.dense
                dense[i:end, n:] = c.validity
                tokens[i:end] = c.tokens
                if macros is not None:
                    macros[i:end] = c.masks
                if delays is not None:
                    delays[i:end] = c.delays
                i = end
                continue
            n = len(o.dense)
            dense[i, :n] = _field(o.dense)
            dense[i, n:] = _field(o.validity)
            tokens[i] = _field(o.tokens)
            if macros is not None:
                macros[i] = _field(o.macro_mask)
            if delays is not None:
                delays[i] = _field(o.delay_mask)
            i += 1
        if self.event is None:
            return host.batch if device.type == "cpu" else self._unpack(host.data.to(device), count)
        stream = torch.cuda.current_stream(device)
        try:
            if borrow:
                return self._borrow(host, stream)
            # 设备结果可能被轨迹长期持有。只传有效前缀，所有列共用一次分配和传输。
            result = host.data.to(device, non_blocking=True)
        finally:
            self.event.record(stream)
        return self._unpack(result, count)


def _field[T: (int, float)](
    field: tuple[T, ...] | BufferField[T],
) -> tuple[T, ...] | NDArray[np.float32 | np.int32 | np.uint8 | np.uint16]:
    return field.values if isinstance(field, BufferField) else field


class Staging:
    """每个采集器独占暂存池，读取完成后才可覆盖主机缓冲区。"""

    def __init__(self, device: torch.device, capacity: int):
        self.device = device
        self.capacity = capacity
        self._slots: dict[_Widths, list[_HostBatch]] = {}

    def stage(self, observations: Sequence[Observation], *, include_masks: bool = True) -> Staged:
        """返回可跨批次保存的观测。"""
        return self._stage(observations, include_masks=include_masks, borrow=False)

    def borrow(self, observations: Sequence[Observation], *, include_masks: bool = True) -> Staged:
        """复用设备缓冲区，调用方须在下次暂存前把读取操作提交到当前流。"""
        return self._stage(observations, include_masks=include_masks, borrow=True)

    def _stage(
        self, observations: Sequence[Observation], *, include_masks: bool, borrow: bool
    ) -> Staged:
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

        return self._load(observations, widths, borrow)

    def borrow_ready(self, observations: Sequence[Observation | PacketRow]) -> Staged:
        """Collector provides complete, ordered packets from a single validated layout."""
        first = observations[0]
        if isinstance(first, PacketRow):
            c = first.columns
            widths = (
                c.dense.shape[1] + c.validity.shape[1],
                c.tokens.shape[1],
                c.masks.shape[1],
                c.delays.shape[1],
            )
        else:
            widths = (
                len(first.dense) + len(first.validity),
                len(first.tokens),
                len(first.macro_mask),
                len(first.delay_mask),
            )
        i = 0
        while i < len(observations):
            row = observations[i]
            if isinstance(row, PacketRow):
                columns = row.columns
                end = i + len(columns.dense)
                if (
                    row.index
                    or end > len(observations)
                    or (
                        columns.dense.shape[1] + columns.validity.shape[1],
                        columns.tokens.shape[1],
                        columns.masks.shape[1],
                        columns.delays.shape[1],
                    )
                    != widths
                ):
                    raise ValueError("Inconsistent packet layout")
                i = end
            else:
                if len(row.dense) + len(row.validity) != widths[0] or len(row.tokens) != widths[1]:
                    raise ValueError("Inconsistent observation widths")
                if (len(row.macro_mask), len(row.delay_mask)) != widths[2:]:
                    raise ValueError("Inconsistent action masks")
                i += 1
        return self._load(observations, widths, True)

    def _load(
        self, observations: Sequence[Observation | PacketRow], widths: _Widths, borrow: bool
    ) -> Staged:
        pin = self.device.type == "cuda"
        if not pin:
            # CPU output aliases its host storage and may outlive the current call.
            return _HostBatch(widths, len(observations), pin=False).load(
                observations, self.device, borrow=False
            )
        slots = self._slots.setdefault(widths, [])
        for slot in slots:
            assert slot.event is not None
            if slot.capacity >= len(observations) and slot.event.query():  # type: ignore[no-untyped-call]
                return slot.load(observations, self.device, borrow=borrow)
        slot = _HostBatch(widths, max(len(observations), self.capacity), pin=True)
        slots.append(slot)
        return slot.load(observations, self.device, borrow=borrow)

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
