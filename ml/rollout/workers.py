from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Protocol

from contracts import RecurrentSemantics
from ml.networks import Layout

from .transitions import Observation, Transition
from .transport import PROTOCOL, Action, BinaryTransport, decode_result, hello_payload, step_payload


class Worker(Protocol):
    def submit(self, actions: Sequence[Action]) -> None: ...
    def receive(self) -> list[Transition]: ...


class WorkerClient:
    def __init__(
        self,
        transport: BinaryTransport,
        layout: Layout,
        semantics: RecurrentSemantics | None = None,
        *,
        decision_metadata: Callable[[int, Observation], Observation] | None = None,
    ):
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
        if self.pending is not None:
            raise RuntimeError("Previous worker request outstanding")
        self.transport.send("step", step_payload(actions))
        self.pending = [a[0] for a in actions]

    def receive(self) -> list[Transition]:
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
        self.submit(actions)
        return self.receive()
