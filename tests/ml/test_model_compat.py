from pathlib import Path

import pytest

from contracts import compute_contract_fingerprint
from ml.networks import Policy, StateEncoder, load_checkpoint
from ml.networks.serialization import metadata, normalization, restore_model

LEGACY_BLOCKS = ("self", "environment", "actions", "cards", "projectiles", "myon", "macro-context")
HISTORICAL_OBSERVATION = "7a938aa2babd9da72de6d7cd2c7bd2452a5b11ee92b6c5f333b47c2072ef8b80"
HISTORICAL_LAYOUT = "aff8232eba94fdbdb1e358719cc3d8921651697383aeef3d6c2fd2a279cc454e"
P7_CHECKPOINT = (
    Path(__file__).resolve().parents[2]
    / "output/overnight-2026-12-13/runs/r4_bc_gate/checkpoint.pt"
)


def historical_checkpoint(model: Policy) -> dict:
    data = {**metadata(model), **normalization(model), "weights": model.state_dict()}
    data["fingerprints"]["observationFingerprint"] = HISTORICAL_OBSERVATION
    data["modelFingerprint"] = compute_contract_fingerprint(
        {
            "arch": data["arch"],
            "hiddenDim": data["hiddenDim"],
            "macroMode": data["recipe"]["macroMode"],
            "layoutFingerprint": data["recipe"]["layoutFingerprint"],
            **data["fingerprints"],
        }
    )
    return data


def test_legacy_checkpoint_observation_allowlist() -> None:
    checkpoint = historical_checkpoint(Policy(StateEncoder(LEGACY_BLOCKS, 8)))
    model = restore_model(checkpoint)
    assert model.encoder.layout.fingerprint == HISTORICAL_LAYOUT
    with pytest.raises(ValueError, match="metadata"):
        restore_model({**checkpoint, "modelFingerprint": "0" * 64})
    with pytest.raises(ValueError, match="fingerprint"):
        restore_model({**checkpoint, "schemaVersion": 1})

    for block_ids in (
        tuple(reversed(LEGACY_BLOCKS)),
        (*LEGACY_BLOCKS, "combat-state", "move-timing"),
        (*LEGACY_BLOCKS, "combat-state", "move-timing", "projectile-threats"),
    ):
        other = historical_checkpoint(Policy(StateEncoder(block_ids, 8)))
        with pytest.raises(ValueError, match="fingerprint"):
            restore_model(other)
        other["recipe"]["layoutFingerprint"] = HISTORICAL_LAYOUT
        with pytest.raises(ValueError, match="fingerprint"):
            restore_model(other)

    for key in ("actionsFingerprint", "observationFingerprint"):
        with pytest.raises(ValueError, match="fingerprint"):
            restore_model(
                {**checkpoint, "fingerprints": {**checkpoint["fingerprints"], key: "0" * 64}}
            )


@pytest.mark.skipif(not P7_CHECKPOINT.is_file(), reason="P7 checkpoint is a local run artifact")
def test_load_p7_checkpoint() -> None:
    assert load_checkpoint(P7_CHECKPOINT).encoder.layout.fingerprint == HISTORICAL_LAYOUT
