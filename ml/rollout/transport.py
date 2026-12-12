from __future__ import annotations

import math
from collections.abc import Sequence
from struct import Struct, pack, unpack
from typing import BinaryIO

from contracts import RecurrentSemantics, load_worker_protocol_contract
from ml.networks import Layout, fingerprints
from ml.networks.policy import DELAYS, MACROS

from .transitions import Observation, Transition

PROTOCOL = load_worker_protocol_contract()
HEADER = Struct("<HHIII")
Action = tuple[int, int, int]


def hello_payload(layout: Layout, semantics: RecurrentSemantics) -> bytes:
    hashes = b"".join(bytes.fromhex(d) for d in fingerprints().values())
    names = [key.encode("utf8") for key in layout.block_ids]
    return (
        hashes
        + pack("<H", len(names))
        + b"".join(pack("<H", len(name)) + name for name in names)
        + bytes([semantics["resetOnRound"], semantics["observeForcedSpan"]])
    )


def step_payload(actions: Sequence[Action]) -> bytes:
    if any(not 0 <= macro < MACROS or not 0 <= delay < DELAYS for _, macro, delay in actions):
        raise ValueError("Invalid action")
    return pack("<I", len(actions)) + b"".join(pack("<IHH", *a) for a in actions)


def read_exact(stream: BinaryIO, n: int) -> bytes:
    data = bytearray()
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError("Worker closed the pipe")
        data.extend(chunk)
    return bytes(data)


class BinaryTransport:
    def __init__(self, reader: BinaryIO, writer: BinaryIO, worker_id: int):
        self.reader = reader
        self.writer = writer
        self.worker_id = worker_id
        self.request_id = 0

    def send(self, kind: str, payload: bytes) -> None:
        self.request_id += 1
        header = HEADER.pack(
            PROTOCOL.schemaVersion,
            PROTOCOL.packets[kind]["id"],
            self.worker_id,
            self.request_id,
            len(payload),
        )
        packet = header + payload
        offset = 0
        while offset < len(packet):
            sent = self.writer.write(packet[offset:])
            if not sent:
                raise EOFError("Worker write failed")
            offset += sent
        self.writer.flush()

    def receive(self, kind: str, max_size: int) -> bytes:
        version, packet, worker, request, size = HEADER.unpack(read_exact(self.reader, HEADER.size))
        if (version, packet, worker, request) != (
            PROTOCOL.schemaVersion,
            PROTOCOL.packets[kind]["id"],
            self.worker_id,
            self.request_id,
        ) or size > max_size:
            raise ValueError("Worker packet header mismatch")
        return read_exact(self.reader, size)


def decode_result(payload: bytes, layout: Layout, ids: Sequence[int]) -> list[Transition]:
    offset = 0

    def take(n: int) -> bytes:
        nonlocal offset
        offset += n
        if offset > len(payload):
            raise ValueError("Short worker packet")
        return payload[offset - n : offset]

    def boolean() -> bool:
        b = take(1)[0]
        if b > 1:
            raise ValueError("Invalid boolean")
        return bool(b)

    def observation() -> Observation:
        dense: list[float] = []
        tokens: list[int] = []
        validity: list[int] = []
        for d, t, n in layout.entries:
            for _ in range(n or 1):
                dense.extend(unpack(f"<{d}f", take(4 * d)))
                tokens.extend(unpack(f"<{t}i", take(4 * t)))
                if n:
                    validity.append(int(boolean()))
        if not all(map(math.isfinite, dense)):
            raise ValueError("Nonfinite observation")
        return Observation(tuple(dense), tuple(tokens), tuple(validity))

    if unpack("<I", take(4))[0] != len(ids):
        raise ValueError("Unexpected worker record count")
    rows = []
    for env_id in ids:
        if unpack("<I", take(4))[0] != env_id:
            raise ValueError("Unexpected worker route")
        obs = observation()
        reward, dt, discount = unpack("<fIf", take(12))
        row = Transition(
            env_id,
            obs,
            reward,
            dt,
            discount,
            boolean(),
            boolean(),
            observation() if boolean() else None,
        )
        row.validate()
        rows.append(row)
    if offset != len(payload):
        raise ValueError("Trailing bytes")
    return rows
