import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ml.datasets import BCDataset
from ml.networks import create_layout, fingerprints, load_checkpoint
from ml.networks.policy import MACROS
from ml.train.bc import train
from ml.train.recipes import load_recipe
from ml.train.run import TrainingRun

RECIPES = Path(__file__).resolve().parents[2] / "ml" / "train" / "recipes"


def test_route2_dataset_training_and_checkpoint(tmp_path: Path) -> None:
    track2 = load_recipe(RECIPES / "youmu_bc_track2.json")
    route2 = load_recipe(RECIPES / "youmu_bc_route2.json")
    assert route2 == replace(
        track2,
        blockIds=(*track2.blockIds, "hit-and-facing"),
        datasetPath="output/route2/bc_dataset",
    )
    earlier = create_layout(track2.blockIds)
    layout = create_layout(route2.blockIds)
    dense_width = layout.dense_dim + layout.capacity
    dense = ([0.125] * earlier.dense_dim + [0.75] * 18 + [1.0] * layout.capacity) * 2
    meta = {
        "blockIds": layout.block_ids,
        "actionsFingerprint": fingerprints()["actionsFingerprint"],
        "layoutFingerprint": layout.fingerprint,
        "macroMode": "youmu",
        "macroCount": MACROS,
        "delayBuckets": list(range(16)),
        "totalMacroSteps": 2,
        "episodes": [{"start": 0}],
    }
    meta_path = tmp_path / "meta.json"
    # An existing Track 2 export lacks the new columns and must be re-exported.
    meta_path.write_text(
        json.dumps(
            {**meta, "blockIds": earlier.block_ids, "layoutFingerprint": earlier.fingerprint}
        ),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="Missing dataset blocks.*hit-and-facing"):
        BCDataset.load(tmp_path, block_ids=route2.blockIds)
    meta_path.write_text(json.dumps(meta), encoding="utf8")
    for name, data in {
        "dense.f32": struct.pack(f"<{len(dense)}f", *dense),
        "tokens.i32": bytes(layout.token_dim * 2 * 4),
        "targets.u16": struct.pack("<2H", 28, 29),
        "flags.u8": b"\x01\x01",
        "macro_masks.u8": b"\x01" * MACROS * 2,
        "delay_masks.u16": b"\x01\x00" * MACROS * 2,
    }.items():
        (tmp_path / name).write_bytes(data)
    dataset = BCDataset.load(tmp_path, block_ids=route2.blockIds)
    assert dataset.dense.shape == (2, dense_width)
    assert torch.equal(
        dataset.dense[:, earlier.dense_dim : layout.dense_dim], torch.full((2, 18), 0.75)
    )
    projected = BCDataset.load(tmp_path, block_ids=track2.blockIds)
    assert torch.equal(
        projected.dense,
        torch.cat(
            (dataset.dense[:, : earlier.dense_dim], dataset.dense[:, layout.dense_dim :]), dim=1
        ),
    )
    assert torch.equal(projected.tokens, dataset.tokens)

    recipe = replace(route2, hiddenDim=8, device="cpu", updates=1, bcLanes=1, bcWindowSteps=2)
    run_dir = tmp_path / "run"
    model = train(recipe, run_dir, dataset)
    assert load_checkpoint(run_dir / "checkpoint.pt").encoder.layout == layout
    model.encoder.layout = replace(layout, fingerprint="0" * 64)
    with pytest.raises(ValueError, match="Policy is incompatible with recipe"):
        TrainingRun("bc", recipe, run_dir, model)
