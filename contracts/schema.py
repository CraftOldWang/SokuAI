"""Typed Python views of the JSON contracts shared with TypeScript."""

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
    schemaVersion: Literal[1]
    macroNames: tuple[str, ...]
    outcomeCodes: Mapping[str, int]
    defaultHoldCadence: int
    cardOnlyCadence: int
    delayBuckets: tuple[int, ...]


class DenseBlockSpec(TypedDict):
    kind: Literal["dense"]
    dtype: Literal["float32"]
    width: int
    tokens: NotRequired[list[str]]


class TokenBlockSpec(TypedDict):
    kind: Literal["tokens"]
    dtype: Literal["int32"]
    tokens: list[str]


class ValidityMaskSpec(TypedDict):
    dtype: Literal["uint8"]
    valid: Literal[1]
    invalid: Literal[0]


class EntitySlotSpec(TypedDict):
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
    schemaVersion: Literal[1]
    layout: str
    blocks: Mapping[str, BlockSpec]


class RecurrentSemantics(TypedDict):
    resetOnRound: bool
    observeForcedSpan: bool


Observation = TypeVar("Observation")


@dataclass(frozen=True, slots=True)
class SemiMdpTransition(Generic[Observation]):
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
    "actions",
    "transitions",
    "optional-observation",
]


class WireField(TypedDict):
    name: str
    encoding: WireEncoding
    description: str


class PacketSpec(TypedDict):
    id: int
    direction: Literal["bidirectional", "collector-to-worker", "worker-to-collector"]
    fields: list[WireField]


@dataclass(frozen=True, slots=True)
class WorkerProtocolContract:
    schemaVersion: Literal[1]
    byteOrder: Literal["little-endian"]
    framing: str
    header: tuple[WireField, ...]
    packets: Mapping[str, PacketSpec]
    encodings: Mapping[WireEncoding, str]
    negotiation: str
    recurrentSemantics: RecurrentSemantics
    recurrentBehavior: Mapping[Literal["resetOnRound", "observeForcedSpan"], str]
    semiMdpTransition: tuple[WireField, ...]


Contract: TypeAlias = ActionContract | ObservationContract | WorkerProtocolContract


def _read_contract(filename: str) -> dict[str, object]:
    document: object = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{filename} must contain a JSON object")
    document = cast(dict[str, object], document)
    version = document.get("schemaVersion")
    if type(version) is not int or version != 1:
        raise ValueError(f"{filename} has an unsupported schemaVersion. Expected 1.")
    return document


def load_action_contract() -> ActionContract:
    document = _read_contract("actions.json")
    return ActionContract(
        schemaVersion=1,
        macroNames=tuple(cast(list[str], document["macroNames"])),
        outcomeCodes=cast(dict[str, int], document["outcomeCodes"]),
        defaultHoldCadence=cast(int, document["defaultHoldCadence"]),
        cardOnlyCadence=cast(int, document["cardOnlyCadence"]),
        delayBuckets=tuple(cast(list[int], document["delayBuckets"])),
    )


def load_observation_contract() -> ObservationContract:
    document = _read_contract("observation.json")
    return ObservationContract(
        schemaVersion=1,
        layout=cast(str, document["layout"]),
        blocks=cast(dict[str, BlockSpec], document["blocks"]),
    )


def load_worker_protocol_contract() -> WorkerProtocolContract:
    document = _read_contract("worker-protocol.json")
    return WorkerProtocolContract(
        schemaVersion=1,
        byteOrder=cast(Literal["little-endian"], document["byteOrder"]),
        framing=cast(str, document["framing"]),
        header=tuple(cast(list[WireField], document["header"])),
        packets=cast(dict[str, PacketSpec], document["packets"]),
        encodings=cast(dict[WireEncoding, str], document["encodings"]),
        negotiation=cast(str, document["negotiation"]),
        recurrentSemantics=cast(RecurrentSemantics, document["recurrentSemantics"]),
        recurrentBehavior=cast(
            dict[Literal["resetOnRound", "observeForcedSpan"], str], document["recurrentBehavior"]
        ),
        semiMdpTransition=tuple(cast(list[WireField], document["semiMdpTransition"])),
    )


def _json_number(value: int | float) -> str:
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
    return json.dumps(value, ensure_ascii=False).encode("utf-8", "backslashreplace").decode("utf-8")


def _canonical_json(value: JsonValue) -> str:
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
    """Hash compact UTF-8 JSON with object keys sorted by UTF-16 code unit."""
    if isinstance(document, (ActionContract, ObservationContract, WorkerProtocolContract)):
        document = cast(Mapping[str, JsonValue], asdict(document))
    return hashlib.sha256(_canonical_json(document).encode("utf-8")).hexdigest()


def assert_contract_compatible(expected: Contract | str, received: Contract | str) -> None:
    """Compare two local contracts or a local contract and a peer's hex digest."""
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
