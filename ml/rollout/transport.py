"""【ml/rollout/ 二进制通信层】
按共享工作进程协议封装握手和动作请求，校验回包后还原转移。
WorkerClient 负责收发时机，本层按网络布局解释小端字节流。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from collections.abc import Mapping, Sequence
from struct import Struct, pack
from typing import IO

import numpy as np
from numpy.typing import NDArray

from contracts import (
    RecurrentSemantics,
    action_fingerprint,
    compute_contract_fingerprint,
    load_worker_protocol_contract,
)
from ml.sampling import EpisodeSpec
from ml.networks import Layout
from ml.networks.policy import DELAYS, MACROS

from .transitions import BufferField, Observation, Transition

PROTOCOL = load_worker_protocol_contract()
HEADER = Struct("<HHIII")
Action = tuple[int, int, int]


def hello_payload(layout: Layout, semantics: RecurrentSemantics) -> bytes:
    """打包动作、布局和协议指纹，以及观测宽度、块名和循环状态开关。"""
    hashes = b"".join(
        bytes.fromhex(d)
        for d in (action_fingerprint(), layout.fingerprint, compute_contract_fingerprint(PROTOCOL))
    )
    names = [key.encode("utf8") for key in layout.block_ids]
    return (
        hashes
        + pack("<IIIH", layout.dense_dim, layout.token_dim, layout.capacity, len(names))
        + b"".join(pack("<H", len(name)) + name for name in names)
        + bytes([semantics["resetOnRound"], semantics["observeForcedSpan"]])
    )


def step_payload(actions: Sequence[Action]) -> bytes:
    """检查宏动作和延迟编号范围，先写动作数，再逐条写入环境编号、宏动作和延迟档位。"""
    if any(not 0 <= macro < MACROS or not 0 <= delay < DELAYS for _, macro, delay in actions):
        raise ValueError("Invalid action")
    return pack("<I", len(actions)) + b"".join(pack("<IHH", *a) for a in actions)


def read_exact(stream: IO[bytes], n: int) -> bytes:
    """循环读取直到凑齐 n 字节，管道提前关闭时抛出 EOFError。"""
    first = stream.read(n)
    if len(first) == n:
        return first
    if not first:
        raise EOFError("Worker closed the pipe")
    data = bytearray(first)
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError("Worker closed the pipe")
        data.extend(chunk)
    return bytes(data)


class BinaryTransport:
    """用工作进程编号和递增请求号匹配请求与响应，防止把回包交给错误的环境批次。"""

    def __init__(self, reader: IO[bytes], writer: IO[bytes], worker_id: int):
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


DECISION_EXTRA = 2 * MACROS + 2
SUMMARY = Struct("<fIIIffffffIff")
UINT32 = Struct("<I")
RESULT = Struct("<fIf")


@dataclass(frozen=True)
class Telemetry:
    """一批环境实际仿真时间及结束对局的统计，超时计入局数。"""

    sim_ms: float
    episodes_completed: int
    wins: int
    losses: int
    mean_damage_dealt: float
    mean_damage_taken: float
    advance_ms: float
    p1_plan_ms: float
    opp_plan_ms: float
    opp_infer_ms: float
    fighting_frames: int
    damage_dealt: float
    damage_taken: float


def reset_payload(episodes: Mapping[int, EpisodeSpec]) -> bytes:
    """按环境编号写入带字节长度的 UTF-8 对局配置。"""
    data = bytearray(pack("<I", len(episodes)))
    for env_id, episode in episodes.items():
        raw = json.dumps(asdict(episode), ensure_ascii=False, allow_nan=False).encode("utf8")
        data.extend(pack("<II", env_id, len(raw)))
        data.extend(raw)
    return bytes(data)


@dataclass(frozen=True)
class _ObservationFields:
    size: int
    dense: NDArray[np.intp]
    tokens: NDArray[np.intp]
    validity: NDArray[np.intp]


@lru_cache(maxsize=32)
def _observation_fields(layout: Layout) -> _ObservationFields:
    """保存布局中各输入列的字节偏移，包括未按四字节对齐的实体槽。"""
    offset = 0
    dense: list[int] = []
    tokens: list[int] = []
    validity: list[int] = []
    for d, t, n in layout.entries:
        for _ in range(n or 1):
            dense.extend(range(offset, offset + 4 * d, 4))
            offset += 4 * d
            tokens.extend(range(offset, offset + 4 * t, 4))
            offset += 4 * t
            if n:
                validity.append(offset)
                offset += 1
    return _ObservationFields(
        offset,
        np.asarray(dense, dtype=np.intp),
        np.asarray(tokens, dtype=np.intp),
        np.asarray(validity, dtype=np.intp),
    )


class Decoder:
    """按共享布局和提交顺序解码重置结果与转移。"""

    def __init__(self, payload: bytes, layout: Layout, ids: Sequence[int]):
        self.data = memoryview(payload)
        self.offset = 0
        self.fields = _observation_fields(layout)
        if UINT32.unpack(self.take(UINT32.size))[0] != len(ids):
            raise ValueError("Unexpected worker record count")

    def take(self, n: int) -> memoryview:
        """检查剩余长度，返回原包的只读视图。"""
        self.offset += n
        if self.offset > len(self.data):
            raise ValueError("Short worker packet")
        return self.data[self.offset - n : self.offset]

    def boolean(self) -> bool:
        b = self.take(1)[0]
        if b > 1:
            raise ValueError("Invalid boolean")
        return bool(b)

    def observation(self, *, final: bool = False) -> Observation:
        """实体块逐槽交错存放，按模型输入拆成三组。"""
        fields = self.fields
        raw = self.take(fields.size)
        # Byte stride permits reading words at the unaligned offsets in entity blocks.
        words: NDArray[np.uint32] = np.ndarray(
            (max(0, fields.size - 3),), dtype="<u4", buffer=raw, strides=(1,)
        )
        dense = words[fields.dense].view(np.dtype("<f4"))
        tokens = words[fields.tokens].view(np.dtype("<i4"))
        validity = np.frombuffer(raw, dtype=np.uint8)[fields.validity]
        if (validity > 1).any():
            raise ValueError("Invalid boolean")
        if not np.isfinite(dense).all():
            raise ValueError("Nonfinite observation")
        return Observation(
            BufferField(dense),
            BufferField(tokens),
            BufferField(validity),
            round_start=self.boolean() if final else False,
        )

    def decision(self, env_id: int) -> Observation:
        if UINT32.unpack(self.take(UINT32.size))[0] != env_id:
            raise ValueError("Unexpected worker route")
        obs = self.observation()
        masks = np.frombuffer(self.take(MACROS), dtype=np.uint8)
        delays = np.frombuffer(self.take(MACROS), dtype=np.uint8)
        forced, reset = self.boolean(), self.boolean()
        if masks.max() != 1 or delays.max() >= 1 << DELAYS or (masks & (delays == 0)).any():
            raise ValueError("Invalid action mask")
        return Observation(
            obs.dense,
            obs.tokens,
            obs.validity,
            BufferField(masks),
            BufferField(delays),
            reset,
            forced,
        )

    def finish(self) -> None:
        if self.offset != len(self.data):
            raise ValueError("Trailing bytes")


def decode_result(
    payload: bytes, layout: Layout, ids: Sequence[int]
) -> tuple[list[Transition], Telemetry]:
    """校验步进回包，末帧只包含估值所需的特征。"""
    reader = Decoder(payload, layout, ids)
    stats = Telemetry(*SUMMARY.unpack(reader.take(SUMMARY.size)))
    if (
        stats.wins + stats.losses > stats.episodes_completed
        or stats.episodes_completed > len(ids)
        or not all(
            math.isfinite(x) and x >= 0
            for x in (
                stats.sim_ms,
                stats.mean_damage_dealt,
                stats.mean_damage_taken,
                stats.damage_dealt,
                stats.damage_taken,
                stats.advance_ms,
                stats.p1_plan_ms,
                stats.opp_plan_ms,
                stats.opp_infer_ms,
            )
        )
    ):
        raise ValueError("Invalid worker telemetry")
    rows = []
    for env_id in ids:
        obs = reader.decision(env_id)
        reward, dt, discount = RESULT.unpack(reader.take(RESULT.size))
        row = Transition(
            env_id,
            obs,
            reward,
            dt,
            discount,
            reader.boolean(),
            reader.boolean(),
            reader.observation(final=True) if reader.boolean() else None,
        )
        row.validate()
        rows.append(row)
    reader.finish()
    if stats.fighting_frames > sum(row.duration_frames for row in rows):
        raise ValueError("Invalid fighting frame count")
    return rows, stats
