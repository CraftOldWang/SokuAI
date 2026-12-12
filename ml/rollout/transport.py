"""【ml/rollout/ 二进制通信层】
按共享工作进程协议封装握手和动作请求，校验回包后还原转移。
WorkerClient 负责收发时机，本层按网络布局解释小端字节流。
"""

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
    """依次打包三份契约指纹、带长度的观测块名和两个循环状态开关，供对端逐字节确认。"""
    hashes = b"".join(bytes.fromhex(d) for d in fingerprints().values())
    names = [key.encode("utf8") for key in layout.block_ids]
    return (
        hashes
        + pack("<H", len(names))
        + b"".join(pack("<H", len(name)) + name for name in names)
        + bytes([semantics["resetOnRound"], semantics["observeForcedSpan"]])
    )


def step_payload(actions: Sequence[Action]) -> bytes:
    """检查宏动作和延迟编号范围，先写动作数，再逐条写入环境编号、宏动作和延迟档位。"""
    if any(not 0 <= macro < MACROS or not 0 <= delay < DELAYS for _, macro, delay in actions):
        raise ValueError("Invalid action")
    return pack("<I", len(actions)) + b"".join(pack("<IHH", *a) for a in actions)


def read_exact(stream: BinaryIO, n: int) -> bytes:
    """循环读取直到凑齐 n 字节，管道提前关闭时抛出 EOFError。"""
    data = bytearray()
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError("Worker closed the pipe")
        data.extend(chunk)
    return bytes(data)


class BinaryTransport:
    """用工作进程编号和递增请求号匹配请求与响应，防止把回包交给错误的环境批次。"""

    def __init__(self, reader: BinaryIO, writer: BinaryIO, worker_id: int):
        """绑定一对二进制读写流和工作进程编号，首个发送请求从 1 编号。"""
        self.reader = reader
        self.writer = writer
        self.worker_id = worker_id
        self.request_id = 0

    def send(self, kind: str, payload: bytes) -> None:
        """将版本、包类型、路由和负载长度写入包头，循环补齐短写并刷新管道。"""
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
        """核对版本、包类型、工作进程和最近请求号，确认负载未超过 max_size 字节再读取。"""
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
    """按 ids 的预期顺序和 layout 解码转移，拒绝数量或路由错误、残缺字段和尾部多余字节。"""
    offset = 0

    def take(n: int) -> bytes:
        """从当前偏移取出 n 字节并推进游标，越过包尾时立即报错。"""
        nonlocal offset
        offset += n
        if offset > len(payload):
            raise ValueError("Short worker packet")
        return payload[offset - n : offset]

    def boolean() -> bool:
        """严格按单字节 0 或 1 解码标志，避免将异常值当成真。"""
        b = take(1)[0]
        if b > 1:
            raise ValueError("Invalid boolean")
        return bool(b)

    def observation() -> Observation:
        """逐块展开数值、编号及实体有效位，拒绝含非有限数值的观测。"""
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
