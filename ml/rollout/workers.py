"""【ml/rollout/ 工作进程接入层】
将一次环境推进拆成提交和接收，方便采集器交错处理多个分片。
客户端通过 BinaryTransport 握手和收发，向上提供按原顺序排列的转移。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Protocol

from contracts import RecurrentSemantics
from ml.networks import Layout

from .transitions import Observation, Transition
from .transport import PROTOCOL, Action, BinaryTransport, decode_result, hello_payload, step_payload


class Worker(Protocol):
    """约定采集器可先下发整批动作，处理其他分片后再领取这批结果。"""

    def submit(self, actions: Sequence[Action]) -> None:
        """按环境顺序提交动作，供之后的 receive 匹配。"""
        ...

    def receive(self) -> list[Transition]:
        """按提交时的环境顺序交付每个动作对应的转移。"""
        ...


class WorkerClient:
    """为一个工作进程维护至多一批未收回的动作，握手时核对契约和循环规则。"""

    def __init__(
        self,
        transport: BinaryTransport,
        layout: Layout,
        semantics: RecurrentSemantics | None = None,
        *,
        decision_metadata: Callable[[int, Observation], Observation] | None = None,
    ):
        """逐字节核对握手回包。协议第一版只传观测特征，可用 decision_metadata 补齐掩码和回合边界。"""
        # Protocol v1 carries features only. Scenario owners can supply legality
        # masks and round boundaries from the corresponding Decision here.
        self.decision_metadata = decision_metadata
        self.transport = transport
        self.layout = layout
        self.semantics = semantics or PROTOCOL.recurrentSemantics
        self.pending: list[int] | None = None
        hello = hello_payload(layout, self.semantics)
        transport.send("hello", hello)
        if transport.receive("hello", len(hello)) != hello:
            raise ValueError("Worker fingerprint, layout or RecurrentSemantics mismatch")

    def submit(self, actions: Sequence[Action]) -> None:
        """发送动作并记住环境编号顺序，上一批尚未接收时拒绝再次提交。"""
        if self.pending is not None:
            raise RuntimeError("Previous worker request outstanding")
        self.transport.send("step", step_payload(actions))
        self.pending = [a[0] for a in actions]

    def receive(self) -> list[Transition]:
        """按布局限制回包大小并核对环境顺序，解码成功后仅为下一步观测补充决策信息。"""
        if self.pending is None:
            raise RuntimeError("No worker request")
        size = 4 * (self.layout.dense_dim + self.layout.token_dim) + self.layout.capacity
        data = self.transport.receive("stepResult", 4 + len(self.pending) * (19 + 2 * size))
        rows = decode_result(data, self.layout, self.pending)
        self.pending = None
        enrich = self.decision_metadata
        if enrich is not None:
            return [replace(r, observation=enrich(r.env_id, r.observation)) for r in rows]
        return rows

    def step(self, actions: Sequence[Action]) -> list[Transition]:
        """连续提交并等待同一批结果，适用于无需交错调度的调用方。"""
        self.submit(actions)
        return self.receive()
