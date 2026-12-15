"""独立对手、完整 GRU 前缀和成功切卡标签的保护。"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.networks import Policy, StateEncoder
from tools.fit_cycle import duel_examples


@torch.no_grad()
def test_duel_prefix_retains_state_and_validates_partition(tmp_path: Path):
    torch.manual_seed(173)
    model = Policy(StateEncoder(("self", "actions"), 8), cycle_head=True).eval()
    n = 516
    dense = torch.randn(n, 1, 29)
    tokens = torch.ones(n, 1, 2, dtype=torch.long)
    state, _ = model.encoder.sequence(
        dense, tokens, model.encoder.initial(1), torch.zeros(n, 1, dtype=torch.bool)
    )
    sampled = [511, 512, 515]
    scores = model.cycle_head(state[sampled, 0])[:, 0].tolist()
    dense.numpy().astype("<f4").tofile(tmp_path / "dense.f32")
    tokens.numpy().astype("<i4").tofile(tmp_path / "tokens.i32")
    labels = [
        {"row": r, "slot": slot, "label": int(slot > 0), "score": s}
        for r, slot, s in zip(sampled, [2, 1, 0], scores, strict=True)
    ]
    episode = {"split": "train", "randomSeed": 351, "length": n, "start": 0, "labels": labels}
    meta = {
        "teacher": True,
        "sourceSha256": "source",
        "seed": 351,
        "games": 2,
        "rows": n,
        "rivals": [{"sha256": "a", "split": "train"}, {"sha256": "b", "split": "validation"}],
        "episodes": [episode],
    }

    def load():
        (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf8")
        return duel_examples(model, tmp_path, "train", "source")

    x, y, err = load()
    assert y.tolist() == [1, 1, 0] and err < 1e-5
    torch.testing.assert_close(x, state[sampled, 0])
    episode["randomSeed"] = 1351
    with pytest.raises(ValueError, match="partition"):
        load()
    episode["randomSeed"] = 351
    labels[0]["label"] = 0
    with pytest.raises(ValueError, match="label"):
        load()
    labels[0]["label"] = 1
    labels[-1]["score"] = scores[-1] + 0.1
    with pytest.raises(ValueError, match="inference mismatch"):
        load()
    labels[-1]["score"] = scores[-1]
    meta["rivals"][1]["sha256"] = "a"
    with pytest.raises(ValueError, match="Overlapping"):
        load()
    np.zeros(9, dtype="f4").tofile(tmp_path / "dense.f32")
    with pytest.raises(ValueError, match="column length"):
        load()
