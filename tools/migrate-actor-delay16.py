"""Expand the delay head of a six-bucket inference JSON into a new file."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import compute_contract_fingerprint as fingerprint, load_action_contract

OLD = (0, 1, 2, 4, 8, 14)


def migrate(actor: dict[str, Any]) -> None:
    actions = load_action_contract()
    if actor["arch"] != "gru_macro":
        raise ValueError("Expected a macro actor")
    weights = actor["weights"]
    rows, bias = weights["delay_head.2.weight"], weights["delay_head.2.bias"]
    width = len(weights["delay_head.0.bias"])
    if (
        not width
        or len(rows) != len(OLD)
        or len(bias) != len(OLD)
        or any(len(row) != width for row in rows)
    ):
        raise ValueError("Invalid six-bucket delay head")
    if "recipe" not in actor or "delayBuckets" in actor:
        if tuple(actor["delayBuckets"]) != OLD:
            raise ValueError("Unexpected delay buckets")
        actor["delayBuckets"] = actions.delayBuckets
    if "recipe" in actor or "fingerprints" in actor:
        hashes = actor["fingerprints"]
        if hashes["actionsFingerprint"] != fingerprint(replace(actions, delayBuckets=OLD)):
            raise ValueError("Unexpected actions fingerprint")
        hashes["actionsFingerprint"] = fingerprint(actions)
        if "recipe" in actor:
            recipe = actor["recipe"]
            identity = {k: actor[k] for k in ("arch", "hiddenDim")}
            for key in (
                "layoutFingerprint",
                "macroMode",
                "charId",
                "basicHoldCadence",
                "holdCadence",
                "omitProjectileOwnerEmb",
            ):
                if key in recipe:
                    identity[key] = recipe[key]
            for key, default in (
                ("basicHoldCadence", 1),
                ("holdCadence", 4),
                ("omitProjectileOwnerEmb", False),
            ):
                if identity.get(key) == default:
                    del identity[key]
            actor["modelFingerprint"] = fingerprint({**identity, **hashes})
    expanded = [[0.0] * width for _ in actions.delayBuckets]
    offsets = [-10000.0] * len(expanded)
    for frame, row, value in zip(OLD, rows, bias, strict=True):
        expanded[frame], offsets[frame] = row, value
    weights["delay_head.2.weight"] = expanded
    weights["delay_head.2.bias"] = offsets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    actor = json.loads(args.input.read_bytes())
    migrate(actor)
    result = json.dumps(actor, separators=(",", ":"), allow_nan=False)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(result)


if __name__ == "__main__":
    main()
