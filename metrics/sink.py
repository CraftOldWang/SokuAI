"""【metrics/ 指标输出层】
区分计数增量和单次观测，让训练与采集共用一套调用方式。
按配置将记录交给 JSONL 文件、TensorBoard 或多个输出端。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Protocol, TypedDict


class MetricSink(Protocol):
    """约定生产者如何提交计数增量、标量样本，以及何时要求输出端刷新。"""

    def increment(self, name: str, amount: float = 1) -> None:
        """给指定计数器增加 amount，默认记录一次事件。"""
        ...

    def observe(self, name: str, value: float) -> None:
        """记录本次测量的原始值，例如一次更新的损失或耗时。"""
        ...

    def flush(self) -> None:
        """在批次边界提交输出端暂存的记录。"""
        ...


class NoopMetricSink:
    """关闭统计时接收全部调用，让采集循环沿用同一套接口。"""

    def increment(self, name: str, amount: float = 1) -> None:
        """忽略计数增量，省去维护计数表的开销。"""
        pass

    def observe(self, name: str, value: float) -> None:
        """丢弃本次样本，无需分配缓冲区。"""
        pass

    def flush(self) -> None:
        """允许调用方照常结束批次，无需执行写入。"""
        pass


class _MetricRecord(TypedDict):
    """用 kind 区分 JSONL 中的增量与观测，value 的含义随类型而定。"""
    kind: Literal["increment", "observe"]
    name: str
    value: float


class JsonlMetricSink:
    """按调用顺序缓存事件，显式刷新时合并成一次文件追加。"""

    def __init__(self, path: str | Path) -> None:
        """记下目标路径，首次刷新非空批次时才打开文件。"""
        self._path = Path(path)
        self._pending: list[_MetricRecord] = []

    def increment(self, name: str, amount: float = 1) -> None:
        """缓存本次增量，累计值由日志读取方计算。"""
        self._pending.append({"kind": "increment", "name": name, "value": amount})

    def observe(self, name: str, value: float) -> None:
        """缓存独立样本，同名指标的多次测量各占一行。"""
        self._pending.append({"kind": "observe", "name": name, "value": value})

    def flush(self) -> None:
        """将整批记录编码为 UTF-8 JSONL，拒绝非有限值，写入成功后清空缓存。"""
        if not self._pending:
            return
        batch = "".join(
            json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            for record in self._pending
        )
        with self._path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(batch)
        self._pending.clear()


class _ScalarWriter(Protocol):
    """限定 TensorBoard 适配器需要的标量写入和资源管理接口。"""

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        """在指定标签的步数位置写入一个标量点。"""
        ...

    def flush(self) -> None:
        """将写入器缓存的事件提交到日志。"""
        ...

    def close(self) -> None:
        """结束事件写入并释放日志资源。"""
        ...


class TensorBoardMetricSink:
    """把增量转成累计曲线，原始观测直接绘点，每个指标独立计步。"""

    def __init__(self, log_dir: str | Path) -> None:
        """尝试在 log_dir 创建事件写入器，缺少 TensorBoard 时自动停用。"""
        self._writer: _ScalarWriter | None = None
        self._counters: dict[str, float] = {}
        self._steps: dict[str, int] = {}
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            return
        self._writer = SummaryWriter(log_dir=str(log_dir))

    @property
    def enabled(self) -> bool:
        """指示写入器是否已创建且尚未关闭。"""
        return self._writer is not None

    def increment(self, name: str, amount: float = 1) -> None:
        """累加同名计数并将最新总数写成一个采样点。"""
        if self._writer is None:
            return
        value = self._counters.get(name, 0) + amount
        self._counters[name] = value
        self.observe(name, value)

    def observe(self, name: str, value: float) -> None:
        """按指标名从第 0 步开始写点，每写一次只推进该指标的步数。"""
        if self._writer is None:
            return
        step = self._steps.get(name, 0)
        self._writer.add_scalar(name, value, step)
        self._steps[name] = step + 1

    def flush(self) -> None:
        """将待写事件提交到 TensorBoard 日志，保留累计值和步数。"""
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        """关闭写入器并停用后续记录，可重复调用。"""
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class CompositeMetricSink:
    """按传入顺序把同一批指标分发到多个输出端。"""

    def __init__(self, sinks: Iterable[MetricSink]) -> None:
        """一次性保存输出端顺序，后续记录可反复遍历同一组实例。"""
        self._sinks = tuple(sinks)

    def increment(self, name: str, amount: float = 1) -> None:
        """将相同增量交给每个输出端，由各端自行累计或记录。"""
        for sink in self._sinks:
            sink.increment(name, amount)

    def observe(self, name: str, value: float) -> None:
        """向每个输出端传递同一份原始测量值。"""
        for sink in self._sinks:
            sink.observe(name, value)

    def flush(self) -> None:
        """依次刷新所有输出端，确保各端都收到批次结束信号。"""
        for sink in self._sinks:
            sink.flush()
