"""Scalar metric sinks shared by Python training and rollout code."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Protocol, TypedDict


class MetricSink(Protocol):
    def increment(self, name: str, amount: float = 1) -> None: ...
    def observe(self, name: str, value: float) -> None: ...
    def flush(self) -> None: ...


class NoopMetricSink:
    def increment(self, name: str, amount: float = 1) -> None:
        pass

    def observe(self, name: str, value: float) -> None:
        pass

    def flush(self) -> None:
        pass


class _MetricRecord(TypedDict):
    kind: Literal["increment", "observe"]
    name: str
    value: float


class JsonlMetricSink:
    """Append newline-delimited records in one write per explicit flush."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._pending: list[_MetricRecord] = []

    def increment(self, name: str, amount: float = 1) -> None:
        self._pending.append({"kind": "increment", "name": name, "value": amount})

    def observe(self, name: str, value: float) -> None:
        self._pending.append({"kind": "observe", "name": name, "value": value})

    def flush(self) -> None:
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
    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class TensorBoardMetricSink:
    """Write cumulative counters and raw observations when TensorBoard is installed."""

    def __init__(self, log_dir: str | Path) -> None:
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
        return self._writer is not None

    def increment(self, name: str, amount: float = 1) -> None:
        if self._writer is None:
            return
        value = self._counters.get(name, 0) + amount
        self._counters[name] = value
        self.observe(name, value)

    def observe(self, name: str, value: float) -> None:
        if self._writer is None:
            return
        step = self._steps.get(name, 0)
        self._writer.add_scalar(name, value, step)
        self._steps[name] = step + 1

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class CompositeMetricSink:
    def __init__(self, sinks: Iterable[MetricSink]) -> None:
        self._sinks = tuple(sinks)

    def increment(self, name: str, amount: float = 1) -> None:
        for sink in self._sinks:
            sink.increment(name, amount)

    def observe(self, name: str, value: float) -> None:
        for sink in self._sinks:
            sink.observe(name, value)

    def flush(self) -> None:
        for sink in self._sinks:
            sink.flush()
