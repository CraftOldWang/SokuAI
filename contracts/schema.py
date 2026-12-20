"""【contracts/ 跨语言契约层】
把共享 JSON 读成 Python 类型，统一双方计算指纹时的序列化规则。
网络据此确定输入和动作维度，采集器用指纹核对工作进程的协议。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Generic, Literal, NotRequired, TypeAlias, TypedDict, TypeVar, cast

JsonValue: TypeAlias = (
    str | int | float | bool | None | Sequence["JsonValue"] | Mapping[str, "JsonValue"]
)


@dataclass(frozen=True, slots=True)
class ActionContract:
    """固定宏动作编号、结果码、按键保持节奏和延迟档位，策略输出按表中顺序解释。"""

    schemaVersion: Literal[1]
    macroNames: tuple[str, ...]
    outcomeCodes: Mapping[str, int]
    defaultHoldCadence: int
    basicHoldCadence: Literal[1]
    cardOnlyCadence: int
    delayBuckets: tuple[int, ...]


class TokenGroup(TypedDict):
    name: str
    count: int
    rows: int
    width: int


class DenseBlockSpec(TypedDict):
    """用 width 指定连续特征占用的 float32 列数，可附带离散字段名。"""

    kind: Literal["dense"]
    dtype: Literal["float32"]
    width: int
    tokens: NotRequired[list[str]]
    denseFields: NotRequired[list[str]]
    tokenGroups: NotRequired[list[TokenGroup]]


class TokenBlockSpec(TypedDict):
    """按 tokens 列出的顺序存放 int32 编号，供编码器查嵌入表。"""

    kind: Literal["tokens"]
    dtype: Literal["int32"]
    tokens: list[str]
    encoding: NotRequired[str]


class ValidityMaskSpec(TypedDict):
    """用一个字节区分有效实体（1）和空槽（0），避免把全零特征误当作空槽。"""

    dtype: Literal["uint8"]
    valid: Literal[1]
    invalid: Literal[0]


class EntitySlotSpec(TypedDict):
    """为同类实体预留 capacity 个槽，每槽包含数值、离散编号和有效位。"""

    kind: Literal["entities"]
    capacity: int
    dense: DenseBlockSpec
    tokens: TokenBlockSpec
    denseFields: list[str]
    validityMask: ValidityMaskSpec
    layout: str


BlockSpec: TypeAlias = DenseBlockSpec | TokenBlockSpec | EntitySlotSpec


@dataclass(frozen=True, slots=True)
class ObservationContract:
    """描述可选观测块及其布局，模型配方从 blocks 中按名称选取输入。"""

    schemaVersion: Literal[1]
    layout: str
    blocks: Mapping[str, BlockSpec]


class RecurrentSemantics(TypedDict):
    """约定换回合时是否清零隐藏状态，以及强制动作期间是否继续更新记忆。"""

    resetOnRound: bool
    observeForcedSpan: bool


Observation = TypeVar("Observation")


@dataclass(frozen=True, slots=True)
class SemiMdpTransition(Generic[Observation]):
    """记录一次决策跨过的帧数和奖励。非终止时按 gamma^帧数折扣，截断时用末观测估值。"""

    reward: float
    durationFrames: int
    discount: float
    terminated: bool
    truncated: bool
    finalObservation: Observation | None


WireEncoding: TypeAlias = Literal[
    "uint16",
    "uint32",
    "float32",
    "bool",
    "sha256",
    "string-list",
    "(envId:u32,bytes:u32,EpisodeSpec:utf8-json)[]",
    "(envId:u32,decisionPayload)[]",
    "(envId:u32,macroId:u16,delayBucket:u16)[]",
    "episode-end:uint8:1=win,2=loss,3=draw,4=double-ko,5=timeout",
    "(envId:u32,decisionPayload,semiMdpTransition)[]",
    "observation",
    "bool[55]",
    "uint16[55]:bits0-15",
    "optional-observation-with-roundReset",
]


class WireField(TypedDict):
    """将字段名对应到线上编码，供双方按协议顺序解释字节。"""

    name: str
    encoding: WireEncoding


class PacketSpec(TypedDict):
    """规定包的编号、允许的传输方向和负载字段顺序。"""

    id: int
    direction: Literal["bidirectional", "collector-to-worker", "worker-to-collector"]
    fields: list[WireField]


@dataclass(frozen=True, slots=True)
class WorkerProtocolContract:
    """汇总小端包头、握手规则、循环状态约定和每次决策的转移格式。"""

    schemaVersion: Literal[8]
    decisionPayload: tuple[WireField, ...]
    byteOrder: Literal["little-endian"]
    header: tuple[WireField, ...]
    packets: Mapping[str, PacketSpec]
    recurrentSemantics: RecurrentSemantics
    semiMdpTransition: tuple[WireField, ...]


Contract: TypeAlias = ActionContract | ObservationContract | WorkerProtocolContract


def _read_contract(filename: str, expected: int = 1) -> dict[str, object]:
    """从契约目录读取 JSON 对象，仅接受指定的整数版本号。"""
    document: object = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{filename} must contain a JSON object")
    document = cast(dict[str, object], document)
    version = document.get("schemaVersion")
    if type(version) is not int or version != expected:
        raise ValueError(f"{filename} has an unsupported schemaVersion. Expected {expected}.")
    return document


def load_action_contract() -> ActionContract:
    """读取 actions.json，保留宏动作和延迟档位的原始编号顺序。"""
    document = _read_contract("actions.json")
    if document["delayBuckets"] != list(range(16)):
        raise ValueError("Invalid delay buckets")
    return ActionContract(
        schemaVersion=1,
        macroNames=tuple(cast(list[str], document["macroNames"])),
        outcomeCodes=cast(dict[str, int], document["outcomeCodes"]),
        defaultHoldCadence=cast(int, document["defaultHoldCadence"]),
        basicHoldCadence=cast(Literal[1], document["basicHoldCadence"]),
        cardOnlyCadence=cast(int, document["cardOnlyCadence"]),
        delayBuckets=tuple(cast(list[int], document["delayBuckets"])),
    )


def load_observation_contract() -> ObservationContract:
    """读取 observation.json，供布局构建器按块名查找字段宽度和槽数。"""
    document = _read_contract("observation.json")
    return ObservationContract(
        schemaVersion=1,
        layout=cast(str, document["layout"]),
        blocks=cast(dict[str, BlockSpec], document["blocks"]),
    )


def load_worker_protocol_contract() -> WorkerProtocolContract:
    """读取 worker-protocol.json，将包头和转移字段按协议顺序保存为元组。"""
    document = _read_contract("worker-protocol.json", 8)
    return WorkerProtocolContract(
        schemaVersion=8,
        decisionPayload=tuple(cast(list[WireField], document["decisionPayload"])),
        byteOrder=cast(Literal["little-endian"], document["byteOrder"]),
        header=tuple(cast(list[WireField], document["header"])),
        packets=cast(dict[str, PacketSpec], document["packets"]),
        recurrentSemantics=cast(RecurrentSemantics, document["recurrentSemantics"]),
        semiMdpTransition=tuple(cast(list[WireField], document["semiMdpTransition"])),
    )


def _json_number(value: int | float) -> str:
    """按 JavaScript 的双精度与指数格式规范化有限数，统一正负零。"""
    # Match JavaScript's binary64 interpretation and shortest decimal formatting.
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("Contract JSON numbers must be finite") from error
    if not math.isfinite(number):
        raise ValueError("Contract JSON numbers must be finite")
    if number == 0:
        return "0"
    shortest = repr(number)
    if 1e-6 <= abs(number) < 1e21:
        return format(Decimal(shortest), "f").removesuffix(".0")
    mantissa, exponent = shortest.split("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent):+d}"


def _json_string(value: str) -> str:
    """保留可编码的 Unicode 字符，将孤立代理码转义以便写入 UTF-8。"""
    return json.dumps(value, ensure_ascii=False).encode("utf-8", "backslashreplace").decode("utf-8")


def _canonical_json(value: JsonValue) -> str:
    """按 UTF-16 码元递归排列对象键，保留数组顺序，生成无多余空白的 JSON。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _json_number(value)
    if isinstance(value, str):
        return _json_string(value)
    if isinstance(value, Mapping):
        keys = sorted(value, key=lambda key: key.encode("utf-16-be", "surrogatepass"))
        entries = (f"{_json_string(key)}:{_canonical_json(value[key])}" for key in keys)
        return "{" + ",".join(entries) + "}"
    if isinstance(value, Sequence):
        return "[" + ",".join(map(_canonical_json, value)) + "]"
    raise TypeError(f"Unsupported contract JSON value: {type(value).__name__}")


def compute_contract_fingerprint(document: Contract | JsonValue) -> str:
    """对规范化的 UTF-8 JSON 计算 SHA-256 十六进制指纹，供 Python 和 TypeScript 逐字比对。"""
    if isinstance(document, (ActionContract, ObservationContract, WorkerProtocolContract)):
        document = cast(Mapping[str, JsonValue], asdict(document))
    return hashlib.sha256(_canonical_json(document).encode("utf-8")).hexdigest()


def action_fingerprint() -> str:
    """计算动作契约摘要，供模型和工作进程共同校验。"""
    return compute_contract_fingerprint(load_action_contract())


def compute_layout_fingerprint(contract: ObservationContract, block_ids: Sequence[str]) -> str:
    """按模型的块顺序计算布局指纹，只纳入实际选中的块规格。"""
    document = {
        "schemaVersion": contract.schemaVersion,
        "layout": contract.layout,
        "blocks": [{"id": key, "spec": contract.blocks[key]} for key in block_ids],
    }
    return compute_contract_fingerprint(cast(JsonValue, document))


def assert_contract_compatible(expected: Contract | str, received: Contract | str) -> None:
    """比对契约对象或现成的十六进制指纹，发现差异时抛出含双方摘要的 ValueError。"""
    expected_hash = (
        expected if isinstance(expected, str) else compute_contract_fingerprint(expected)
    )
    received_hash = (
        received if isinstance(received, str) else compute_contract_fingerprint(received)
    )
    if expected_hash != received_hash:
        raise ValueError(
            f"Contract fingerprint mismatch. Expected {expected_hash}, received {received_hash}."
        )
