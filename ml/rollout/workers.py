"""【ml/rollout/ 工作进程接入层】
将一次环境推进拆成提交和接收，方便采集器交错处理多个分片。
客户端通过 BinaryTransport 握手和收发，向上提供按原顺序排列的转移。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from contracts import RecurrentSemantics
from ml.networks import Layout
from ml.sampling import EpisodeSpec

from .transitions import Observation, Transition
from .transport import (
    DECISION_EXTRA,
    PROTOCOL,
    SUMMARY,
    Action,
    BinaryTransport,
    Decoder,
    ReadyRows,
    Telemetry,
    decode_ready,
    decode_result,
    hello_payload,
    reset_payload,
    step_payload,
)


class Worker(Protocol):
    """约定采集器可先下发整批动作，处理其他分片后再领取这批结果。"""

    def submit(self, actions: Sequence[Action]) -> None:
        """按环境顺序提交动作，供之后的 receive 匹配。"""
        ...

    def receive(self) -> list[Transition]:
        """按提交时的环境顺序交付每个动作对应的转移。"""
        ...


@dataclass
class Shard:
    """一个工作进程及其观测，环境字典的顺序决定训练批次的列序。"""

    worker: Worker
    observations: dict[int, Observation]


class WorkerClient:
    """为一个工作进程维护至多一批未收回的动作，握手时核对契约和循环规则。"""

    def __init__(
        self,
        transport: BinaryTransport,
        layout: Layout,
        semantics: RecurrentSemantics | None = None,
    ):
        """握手后，每条决策由协议直接携带合法掩码和回合标志。"""
        self.telemetry: Telemetry | None = None
        self.size = 4 * (layout.dense_dim + layout.token_dim) + layout.capacity
        self.transport = transport
        self.layout = layout
        self.semantics = semantics or PROTOCOL.recurrentSemantics
        self.pending: list[int] | None = None
        hello = hello_payload(layout, self.semantics)
        transport.send("hello", hello)
        if transport.receive("hello", len(hello)) != hello:
            raise ValueError(
                "Worker fingerprint, observation widths or RecurrentSemantics mismatch"
            )

    def reset(self, episodes: Mapping[int, EpisodeSpec]) -> dict[int, Observation]:
        """只重置指定的环境，保留其他对局进度。"""
        if self.pending is not None:
            raise RuntimeError("Previous worker request outstanding")
        self.transport.send("reset", reset_payload(episodes))
        size = 4 + len(episodes) * (4 + self.size + DECISION_EXTRA)
        reader = Decoder(self.transport.receive("resetResult", size), self.layout, list(episodes))
        observations = {i: reader.decision(i) for i in episodes}
        reader.finish()
        return observations

    def submit(self, actions: Sequence[Action]) -> None:
        """发送动作并记住环境编号顺序，上一批尚未接收时拒绝再次提交。"""
        if self.pending is not None:
            raise RuntimeError("Previous worker request outstanding")
        self.transport.send("step", step_payload(actions))
        self.pending = [a[0] for a in actions]

    def _read_result(self) -> tuple[bytes, list[int]]:
        """按布局限制回包大小并核对环境顺序，解码成功后仅为下一步观测补充决策信息。"""
        if self.pending is None:
            raise RuntimeError("No worker request")
        size = 4 + SUMMARY.size + len(self.pending) * (21 + DECISION_EXTRA + 2 * self.size)
        data = self.transport.receive("stepResult", size)
        return data, self.pending

    def receive_ready(self) -> ReadyRows:
        if type(self).receive is not WorkerClient.receive:
            return self.receive()
        data, ids = self._read_result()
        rows, self.telemetry = decode_ready(data, self.layout, ids)
        self.pending = None
        return rows

    def receive(self) -> list[Transition]:
        data, ids = self._read_result()
        rows, self.telemetry = decode_result(data, self.layout, ids)
        self.pending = None
        return rows

    def step(self, actions: Sequence[Action]) -> list[Transition]:
        """连续提交并等待同一批结果，适用于无需交错调度的调用方。"""
        self.submit(actions)
        return self.receive()
