from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from contracts import (
    RecurrentSemantics,
    compute_contract_fingerprint,
    load_action_contract,
    load_observation_contract,
    load_worker_protocol_contract,
)

from .encoder import StateEncoder
from .policy import Policy


def fingerprints() -> dict[str, str]:
    return {
        "actionsFingerprint": compute_contract_fingerprint(load_action_contract()),
        "observationFingerprint": compute_contract_fingerprint(load_observation_contract()),
        "workerProtocolFingerprint": compute_contract_fingerprint(load_worker_protocol_contract()),
    }


def metadata(model: Policy) -> dict[str, Any]:
    enc = model.encoder
    return {
        "schemaVersion": 1,
        "arch": "gru_macro",
        "hiddenDim": enc.hidden_dim,
        "fingerprints": fingerprints(),
        "vocabSize": enc.embedding.num_embeddings,
        "embeddingDim": enc.embedding.embedding_dim,
        "recipe": {
            "blockIds": list(enc.layout.block_ids),
            "layoutFingerprint": enc.layout.fingerprint,
            "macroMode": "youmu",
            "recurrentSemantics": enc.semantics,
            "embeddings": [{"table": "embedding.weight"} for _ in range(enc.layout.token_dim)],
        },
    }


def save_checkpoint(model: Policy, path: Path) -> None:
    torch.save({**metadata(model), "weights": model.state_dict()}, path)


def load_checkpoint(
    path: Path, model: Policy | None = None, *, semantics: RecurrentSemantics | None = None
) -> Policy:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("fingerprints") != fingerprints():
        raise ValueError("Contract fingerprint mismatch")
    recipe = data["recipe"]
    if semantics is not None and recipe["recurrentSemantics"] != semantics:
        raise ValueError("Recurrent semantics mismatch")
    if model is None:
        model = Policy(
            StateEncoder(
                tuple(recipe["blockIds"]),
                data["hiddenDim"],
                recipe["recurrentSemantics"],
                data["vocabSize"],
                data["embeddingDim"],
            )
        )
    if any(data.get(k) != v for k, v in metadata(model).items()):
        raise ValueError("Checkpoint metadata mismatch")
    model.load_state_dict(data["weights"], strict=True)
    return model


def export_weights(model: Policy, path: Path) -> None:
    """Export the actor in JsMacroBackend order. GRUCell uses the same gates as GRU layer zero."""
    weights = {}
    for key, tensor in model.state_dict().items():
        if key.startswith(("value_head.", "aux_heads.")):
            continue
        name = (
            key.removeprefix("encoder.")
            .replace("delay_head.layers.", "delay_head.")
            .replace("delay_head.macro_emb.", "macro_emb.")
        )
        if name.startswith("gru."):
            name += "_l0"
        weights[name] = tensor.detach().cpu().tolist()
    path.write_text(
        json.dumps({**metadata(model), "weights": weights}, allow_nan=False), encoding="utf8"
    )
