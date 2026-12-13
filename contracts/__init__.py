"""【contracts/ 跨语言契约层】
集中导出动作、观测和通信协议的类型与读取入口。
网络和采集器通过这里加载共享 JSON，并与对端核对指纹。
"""

from .schema import (
    ActionContract,
    BlockSpec,
    DenseBlockSpec,
    EntitySlotSpec,
    ObservationContract,
    PacketSpec,
    RecurrentSemantics,
    SemiMdpTransition,
    TokenBlockSpec,
    WireEncoding,
    WireField,
    WorkerProtocolContract,
    action_fingerprint,
    assert_contract_compatible,
    compute_contract_fingerprint,
    compute_layout_fingerprint,
    load_action_contract,
    load_observation_contract,
    load_worker_protocol_contract,
)

__all__ = [
    "ActionContract",
    "BlockSpec",
    "DenseBlockSpec",
    "EntitySlotSpec",
    "ObservationContract",
    "PacketSpec",
    "RecurrentSemantics",
    "SemiMdpTransition",
    "TokenBlockSpec",
    "WireEncoding",
    "WireField",
    "WorkerProtocolContract",
    "action_fingerprint",
    "assert_contract_compatible",
    "compute_contract_fingerprint",
    "compute_layout_fingerprint",
    "load_action_contract",
    "load_observation_contract",
    "load_worker_protocol_contract",
]
