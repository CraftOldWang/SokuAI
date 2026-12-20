from dataclasses import replace
from pathlib import Path

import pytest
import torch

from contracts import compute_contract_fingerprint, load_observation_contract
from ml.networks import Policy, StateEncoder, load_checkpoint
from ml.networks.serialization import metadata, normalization, restore_model

P7_BLOCKS = ("self", "environment", "actions", "cards", "projectiles", "myon", "macro-context")
TRACK2_BLOCKS = (*P7_BLOCKS, "combat-state", "move-timing", "projectile-threats")
ROUTE2_BLOCKS = (*TRACK2_BLOCKS, "hit-and-facing")
OUTPUT = Path(__file__).resolve().parents[2] / "output"


@pytest.mark.parametrize("block_ids", [P7_BLOCKS, TRACK2_BLOCKS, ROUTE2_BLOCKS])
def test_checkpoint_uses_selected_block_specs(
    block_ids: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Policy(StateEncoder(block_ids, 8))
    data = {**metadata(model), **normalization(model), "weights": model.state_dict()}
    assert set(data["fingerprints"]) == {"actionsFingerprint"}
    contract = load_observation_contract()
    compatible = replace(contract, blocks={**contract.blocks, "unused": contract.blocks["self"]})
    original_digest = compute_contract_fingerprint(contract)
    assert compute_contract_fingerprint(compatible) != original_digest
    monkeypatch.setattr("ml.networks.encoder.load_observation_contract", lambda: compatible)
    assert restore_model(data).encoder.layout == model.encoder.layout

    old_fingerprints = {**data["fingerprints"], "observationFingerprint": original_digest}
    old = {
        **data,
        "fingerprints": old_fingerprints,
        "modelFingerprint": compute_contract_fingerprint(
            {
                "arch": data["arch"],
                "hiddenDim": data["hiddenDim"],
                "macroMode": data["recipe"]["macroMode"],
                "layoutFingerprint": data["recipe"]["layoutFingerprint"],
                **old_fingerprints,
            }
        ),
    }
    assert restore_model(old).encoder.layout == model.encoder.layout
    assert restore_model(old, model) is model

    with pytest.raises(ValueError, match="metadata"):
        restore_model({**data, "modelFingerprint": "0" * 64})
    with pytest.raises(ValueError, match="schema"):
        restore_model({**data, "schemaVersion": 1})
    with pytest.raises(ValueError, match="fingerprint"):
        restore_model({**data, "fingerprints": {"actionsFingerprint": "0" * 64}})
    for key in (
        "encoder.denseMean",
        "encoder.embeddings.self_act_emb.weight",
        "encoder.enc.0.weight",
    ):
        weights = data["weights"]
        with pytest.raises(RuntimeError, match="size mismatch"):
            restore_model({**data, "weights": {**weights, key: weights[key][1:]}})

    actions = compatible.blocks["actions"]
    assert actions["kind"] == "tokens"
    selected = actions.copy()
    selected["tokens"] = list(reversed(actions["tokens"]))
    incompatible = replace(compatible, blocks={**compatible.blocks, "actions": selected})
    monkeypatch.setattr("ml.networks.encoder.load_observation_contract", lambda: incompatible)
    for saved in (data, old):
        with pytest.raises(ValueError, match="layout fingerprint"):
            restore_model(saved)
        with pytest.raises(ValueError, match="layout fingerprint"):
            restore_model(saved, model)


@pytest.mark.parametrize(
    ("path", "block_ids"),
    [
        ("overnight-2026-12-13/runs/r4_bc_gate/checkpoint.pt", P7_BLOCKS),
        ("overnight-2026-12-13/runs/r4_ppo_p2/u100/checkpoint.pt", P7_BLOCKS),
        ("track2/runs/youmu_bc/checkpoint.pt", TRACK2_BLOCKS),
        ("track2/runs/youmu_ppo_t2_p1/u100/checkpoint.pt", TRACK2_BLOCKS),
    ],
)
def test_reject_old_training_checkpoints(path: str, block_ids: tuple[str, ...]) -> None:
    checkpoint = OUTPUT / path
    if not checkpoint.is_file():
        pytest.skip("Checkpoint is a local run artifact")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert tuple(data["recipe"]["blockIds"]) == block_ids
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(checkpoint)
