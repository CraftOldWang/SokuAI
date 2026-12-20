import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from contracts import (
    assert_contract_compatible,
    compute_contract_fingerprint,
    load_action_contract,
    load_observation_contract,
    load_worker_protocol_contract,
)
from contracts.schema import JsonValue
from ml.networks.encoder import create_layout, embedding_groups

ROOT = Path(__file__).resolve().parents[2]


def test_route2_and_existing_layouts_match_native_node() -> None:
    native = json.loads(
        subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                """
        import {createLayout, defaultBlockIds, track2CoreBlockIds, track2BlockIds, route2BlockIds}
          from './features/index.ts';
        const layouts = [defaultBlockIds, track2CoreBlockIds, track2BlockIds, route2BlockIds];
        console.log(JSON.stringify(layouts.map(ids => {
          const {denseDim, tokenDim, entityCapacity, fingerprint} = createLayout(ids);
          return [ids, denseDim, tokenDim, entityCapacity, fingerprint];
        })));
        """,
            ],
            cwd=ROOT,
            text=True,
        )
    )
    assert [row[-1] for row in native[:3]] == [
        "aff8232eba94fdbdb1e358719cc3d8921651697383aeef3d6c2fd2a279cc454e",
        "08122a1066f7e5d579d44d8b9064bc8323b8fc86c0b2e19537c7e68731c63918",
        "f42dc321376c591456cfbfadabdbe597f80caaeab2ea1b4cf1a73b866f60aa9b",
    ]
    assert len({row[-1] for row in native}) == 4
    expected_dimensions = [(7, 211, 28), (9, 353, 32), (10, 453, 32), (11, 471, 32)]
    for row, dimensions in zip(native, expected_dimensions, strict=True):
        ids, dense, tokens, capacity, fingerprint = row
        layout = create_layout(tuple(ids))
        assert (len(ids), dense, tokens) == dimensions
        assert (layout.dense_dim, layout.token_dim, layout.capacity) == (dense, tokens, capacity)
        assert layout.fingerprint == fingerprint
    blocks = load_observation_contract().blocks
    for name, width in [
        ("combat-state", 76),
        ("move-timing", 66),
        ("projectile-threats", 100),
        ("hit-and-facing", 18),
    ]:
        spec = blocks[name]
        assert spec["kind"] == "dense"
        assert len(set(spec["denseFields"])) == len(spec["denseFields"]) == spec["width"] == width
    timing = blocks["move-timing"]
    assert timing["kind"] == "dense"
    assert timing["tokens"] == [
        "selfActionCategory",
        "oppActionCategory",
        "selfCharacterAction",
        "oppCharacterAction",
    ]
    groups = embedding_groups(create_layout(("move-timing",)))
    assert (
        [vars(g) for g in groups]
        == timing["tokenGroups"]
        == [
            {"name": "action_category_emb", "count": 2, "rows": 18, "width": 8},
            {"name": "character_action_emb", "count": 2, "rows": 40961, "width": 8},
        ]
    )


def test_loads_all_three_contracts() -> None:
    """核对观测、动作、工作进程协议及战斗统计字段。"""
    actions = load_action_contract()
    observation = load_observation_contract()
    protocol = load_worker_protocol_contract()
    assert actions.schemaVersion == observation.schemaVersion == 1
    assert protocol.schemaVersion == 7
    assert protocol.recurrentSemantics["resetOnRound"] is True
    assert (
        protocol.packets["step"]["fields"][-1]["encoding"]
        == "(envId:u32,macroId:u16,delayBucket:u16)[]"
    )
    assert (
        protocol.semiMdpTransition[-1]["encoding"]
        == "episode-end:uint8:1=win,2=loss,3=draw,4=double-ko,5=timeout"
    )
    assert [f["name"] for f in protocol.packets["hello"]["fields"]] == [
        "actionsFingerprint",
        "layoutFingerprint",
        "workerProtocolFingerprint",
        "denseDim",
        "tokenDim",
        "entityCapacity",
        "blockIds",
        "resetOnRound",
        "observeForcedSpan",
    ]
    assert [f["name"] for f in protocol.packets["stepResult"]["fields"][-4:-1]] == [
        "fightingFrames",
        "damageDealt",
        "damageTaken",
    ]
    assert protocol.packets["reset"]["direction"] == "collector-to-worker"
    assert [f["name"] for f in protocol.decisionPayload] == [
        "observation",
        "macroMask",
        "delayMask",
        "forced",
        "roundReset",
    ]
    assert len(set(actions.macroNames)) == len(actions.macroNames) == 55
    assert actions.delayBuckets == (0, 1, 2, 4, 8, 14)
    assert actions.outcomeCodes == {
        "forced": 0,
        "completed": 1,
        "interrupted": 2,
        "invalid": 3,
        "pending": 4,
    }
    assert observation.blocks["self"] == {"kind": "dense", "dtype": "float32", "width": 29}
    assert observation.blocks["actions"]["kind"] == "tokens"
    entities = observation.blocks["projectiles"]
    assert entities["kind"] == "entities"
    assert entities["capacity"] > 0
    assert entities["dense"]["width"] == len(entities["denseFields"])
    assert entities["validityMask"] == {"dtype": "uint8", "valid": 1, "invalid": 0}
    assert protocol.byteOrder == "little-endian"
    assert isinstance(protocol.recurrentSemantics["resetOnRound"], bool)
    assert isinstance(protocol.recurrentSemantics["observeForcedSpan"], bool)
    assert [field["name"] for field in protocol.semiMdpTransition] == [
        "reward",
        "durationFrames",
        "discount",
        "terminated",
        "truncated",
        "finalObservation",
        "outcome",
    ]


def test_compatibility_rejects_changed_contract() -> None:
    action = load_action_contract()
    assert_contract_compatible(action, compute_contract_fingerprint(action))
    with pytest.raises(ValueError, match="Contract fingerprint mismatch"):
        assert_contract_compatible(action, replace(action, delayBuckets=(0, 2)))
    with pytest.raises(ValueError, match="must be finite"):
        compute_contract_fingerprint({"value": float("inf")})


def test_fingerprints_match_native_node() -> None:
    # Exercise nested numeric-looking keys, Unicode key order and number formatting too.
    canonical_example: JsonValue = {
        "2": -0.0,
        "10": [1.0, 1e-7, 1e-6, 1e20, 1e21],
        "\U0001f600": {"\ue000": "雪", "escaped": "\n\ud800"},
        "\ue000": True,
    }
    result = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """
            import { readFileSync } from 'node:fs';
            import {
              computeContractFingerprint, loadActionContract,
              loadObservationContract, loadWorkerProtocolContract,
            } from './contracts/index.ts';
            const sample = JSON.parse(readFileSync(0, 'utf8'));
            console.log(JSON.stringify([
              loadActionContract(), loadObservationContract(), loadWorkerProtocolContract(), sample,
            ].map(computeContractFingerprint)));
            """,
        ],
        cwd=ROOT,
        input=json.dumps(canonical_example),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == [
        compute_contract_fingerprint(load_action_contract()),
        compute_contract_fingerprint(load_observation_contract()),
        compute_contract_fingerprint(load_worker_protocol_contract()),
        compute_contract_fingerprint(canonical_example),
    ]
