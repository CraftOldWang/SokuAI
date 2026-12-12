"""【metrics/ GPU 计时层】
在当前 CUDA 流中插入成对的 torch.cuda.Event，延后读取毫秒数。
训练和采集循环每步轮询已完成的事件，收尾时可等待余下的样本。
"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from collections import deque
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.cuda import Event, Stream


class CudaEventTimer:
    """按固定间隔采样 GPU 工作区间，让调用方在后续批次回收耗时。"""

    def __init__(self, *, enabled: bool = True, sample_every: int = 1) -> None:
        """从首段开始每 sample_every 段采一次。间隔至少为 1，缺少 CUDA 时自动停用。"""
        if sample_every < 1:
            raise ValueError("sample_every must be positive")
        self._backend: tuple[Callable[[], Event], Callable[[], Stream]] | None = None
        self._sample_every = sample_every
        self._remaining = 0
        self._active: tuple[Event, Stream] | None = None
        self._pending: deque[tuple[Event, Event]] = deque()

        if enabled:
            try:
                from torch import cuda as torch_cuda
            except ImportError:
                return
            if torch_cuda.is_available():
                self._backend = (
                    partial(torch_cuda.Event, enable_timing=True),
                    torch_cuda.current_stream,
                )

    @property
    def enabled(self) -> bool:
        """指示计时器是否已取得可用的 CUDA 事件和流接口。"""
        return self._backend is not None

    @contextmanager
    def record(self) -> Iterator[None]:
        """用上下文包住待测操作，退出时即使发生异常也会结束本次记录。"""
        self.start()
        try:
            yield
        finally:
            self.end()

    def start(self) -> bool:
        """命中采样时在当前流记录起点并给出 True。已开始的采样区间不能嵌套。"""
        if self._backend is None:
            return False
        if self._active is not None:
            raise RuntimeError("Call end() before starting another CUDA span")
        if self._remaining:
            self._remaining -= 1
            return False
        create_event, current_stream = self._backend
        stream = current_stream()
        start = create_event()
        start.record(stream)
        self._active = (start, stream)
        self._remaining = self._sample_every - 1
        return True

    def end(self) -> None:
        """在起点所在流排入终点事件，把事件对交给待回收队列，立即交还控制权。"""
        if self._backend is None or self._active is None:
            return
        start, stream = self._active
        end = self._backend[0]()
        end.record(stream)
        self._pending.append((start, end))
        self._active = None

    def poll_ready(self) -> list[float]:
        """无阻塞地取走已完成区间的毫秒数，未完成的事件留到下次轮询。"""
        return self.flush()

    def flush(self, *, synchronize: bool = False) -> list[float]:
        """扫描一轮待回收队列并收集毫秒数。仅 synchronize=True 时逐个等待终点事件。"""
        readings: list[float] = []
        for _ in range(len(self._pending)):
            start, end = self._pending[0]
            if synchronize:
                end.synchronize()
            elif not end.query():  # type: ignore[no-untyped-call]  # PyTorch omits the bool annotation.
                self._pending.rotate(-1)
                continue
            readings.append(start.elapsed_time(end))
            self._pending.popleft()
        return readings
