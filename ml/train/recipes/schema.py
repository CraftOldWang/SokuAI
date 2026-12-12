from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

from contracts import RecurrentSemantics, load_worker_protocol_contract
from ml.networks import create_layout
from ml.sampling import OpponentPool, lua_difficulties

Algorithm = Literal["bc", "ppo", "grpo"]
TERMS = {"winLoss", "damage", "spiritGuard", "combat"}


@dataclass(frozen=True)
class Recipe:
    schemaVersion: int
    algorithm: Algorithm
    blockIds: tuple[str, ...]
    rewardTerms: tuple[str, ...]
    recurrentSemantics: RecurrentSemantics
    opponentMix: dict[str, float]
    luaDifficulties: dict[str, float]
    sourceType: str
    hiddenDim: int
    learningRate: float
    gamma: float
    seed: int
    batchSize: int
    groupSize: int
    clip: float
    gaeLambda: float
    optimizer: Literal["adamw", "sgd"] = "adamw"


def parse_recipe(data: object) -> Recipe:
    if isinstance(data, dict):
        data = {"optimizer": "adamw", **data}
    if not isinstance(data, dict) or data.keys() != {f.name for f in fields(Recipe)}:
        raise ValueError("Missing or unknown recipe fields")
    if type(data["schemaVersion"]) is not int or data["schemaVersion"] != 1:
        raise ValueError("Unsupported schemaVersion")
    if data["optimizer"] not in ("adamw", "sgd"):
        raise ValueError("Unknown optimizer")
    if data["algorithm"] not in ("bc", "ppo", "grpo"):
        raise ValueError("Unknown algorithm")
    for key in ("blockIds", "rewardTerms"):
        seq = data[key]
        if (
            not isinstance(seq, list)
            or not all(isinstance(x, str) for x in seq)
            or len(set(seq)) != len(seq)
        ):
            raise ValueError("Invalid " + key)
    create_layout(tuple(data["blockIds"]))
    if set(data["rewardTerms"]) - TERMS or (data["algorithm"] != "bc" and not data["rewardTerms"]):
        raise ValueError("Invalid reward terms")
    semantics = data["recurrentSemantics"]
    if semantics != load_worker_protocol_contract().recurrentSemantics or not all(
        type(x) is bool for x in semantics.values()
    ):
        raise ValueError("Incompatible RecurrentSemantics")
    if data["sourceType"] not in ("human_replay", "synthetic_drill", "self_play"):
        raise ValueError("Unknown sourceType")
    for k in ("opponentMix", "luaDifficulties"):
        mix = data[k]
        if not isinstance(mix, dict) or not all(
            isinstance(n, str) and type(w) in (int, float) for n, w in mix.items()
        ):
            raise ValueError("Invalid " + k)
    OpponentPool(data["opponentMix"])
    lua_difficulties(data["luaDifficulties"])
    for k in ("seed", "batchSize", "hiddenDim", "groupSize"):
        if type(data[k]) is not int or data[k] < (
            0 if k == "seed" else 2 if k == "groupSize" else 1
        ):
            raise ValueError("Invalid " + k)
    for k in ("learningRate", "clip", "gamma", "gaeLambda"):
        v = data[k]
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or not 0 <= v <= 1
            or (k in ("clip", "learningRate") and not v)
        ):
            raise ValueError("Invalid " + k)
    return Recipe(
        **{**data, "blockIds": tuple(data["blockIds"]), "rewardTerms": tuple(data["rewardTerms"])}
    )


def load_recipe(path: Path) -> Recipe:
    return parse_recipe(json.loads(path.read_text(encoding="utf8")))


def starter(algorithm: Algorithm) -> Recipe:
    return load_recipe(Path(__file__).with_name(f"youmu_{algorithm}_v1.json"))
