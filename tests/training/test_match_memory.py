import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.datasets import BCDataset
from ml.networks import (
    Policy,
    StateEncoder,
    create_layout,
    fingerprints,
    load_checkpoint,
    save_checkpoint,
)
from ml.train.bc.trainer import _evaluate, train
from ml.train.league import retain_rounds
from ml.train.recipes import starter
from ml.train.run import TrainingRun


def test_refit_preserves_weights_and_changes_only_recurrence(tmp_path: Path):
    path = tmp_path / "initial.pt"
    model = Policy(StateEncoder(("self", "actions"), 8), critic_mode="separate")
    save_checkpoint(model, path, algorithm="ppo")
    initial = replace(
        starter("ppo"),
        blockIds=("self", "actions"),
        hiddenDim=8,
        initWeights=str(path),
        criticMode="separate",
    )
    changed = retain_rounds(initial, tmp_path / "branch")
    assert (
        initial.recurrentSemantics["resetOnRound"]
        and not changed.recurrentSemantics["resetOnRound"]
    )
    other = load_checkpoint(Path(changed.initWeights))
    assert other.critic_encoder is not None
    assert not other.critic_encoder.semantics["resetOnRound"]
    assert load_checkpoint(path).encoder.semantics["resetOnRound"]
    for key, value in model.state_dict().items():
        assert torch.equal(other.state_dict()[key], value)


def test_windows_join_only_contiguous_rounds_of_one_player(tmp_path: Path):
    layout = create_layout(("self", "actions"))
    episodes = [
        {
            "start": i * 3,
            "length": 3,
            "group": "A",
            "replayId": "rep" + str(i // 4),
            "round": i % 2,
            "side": i // 2 % 2,
        }
        for i in range(6)
    ]
    n = 18
    meta = {
        **fingerprints(),
        "macroMode": "youmu",
        "macroCount": 55,
        "delayBuckets": list(range(16)),
        "layoutFingerprint": layout.fingerprint,
        "blockIds": list(layout.block_ids),
        "totalMacroSteps": n,
        "episodes": episodes,
        "forcedFlag": 8,
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    for name, dtype, size in [
        ("dense.f32", "f4", 29),
        ("tokens.i32", "i4", 2),
        ("macro_masks.u8", "u1", 55),
        ("delay_masks.u16", "<u2", 55),
        ("flags.u8", "u1", 1),
    ]:
        np.ones((n, size), dtype=dtype).tofile(tmp_path / name)
    np.zeros(n, dtype="u2").tofile(tmp_path / "targets.u16")
    (np.arange(n, dtype="u4") // 3 % 2).tofile(tmp_path / "round_index.u32")
    np.arange(n, dtype="u4").tofile(tmp_path / "frame_index.u32")
    ds = BCDataset.load(tmp_path, join_rounds=True)
    assert ds.sequence_bounds(False)[1].tolist() == [0, 6, 12]
    assert ds.sequence_bounds(True)[1].tolist() == [0, 3, 6, 9, 12, 15]
    starts = BCDataset.load(tmp_path).episode_start
    assert starts is not None and starts.sum() == 6
    batches = list(ds.match_windows(2, 4, 1, torch.device("cpu")))
    assert len(batches) == 3
    frames = []
    for x in batches:
        assert x.frame_index is not None
        frames.extend(x.frame_index[x.supervised].tolist())
    assert sorted(frames) == list(range(n))
    assert batches[0].episode_start is not None and batches[1].episode_start is not None
    assert batches[0].episode_start[:, 0].all() and not batches[0].episode_start[:, 3].any()
    assert not batches[1].episode_start[:, 0].any()
    assert batches[1].episode_start[:, 2].sum() == 1
    meta["columnSha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.iterdir()
        if p.suffix != ".json"
    }
    meta["exporterSemanticsVersion"] = 2
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert len(BCDataset.load(tmp_path)) == n
    (tmp_path / "flags.u8").write_bytes(bytes(n))
    with pytest.raises(ValueError, match="hash mismatch"):
        BCDataset.load(tmp_path)
    meta["exporterSemanticsVersion"] = 1
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="exporter semantics"):
        BCDataset.load(tmp_path)


def test_stateful_bc_detaches_and_resumes_at_window_boundary(tmp_path: Path):
    r = replace(
        starter("bc"),
        blockIds=("self", "actions"),
        hiddenDim=8,
        device="cpu",
        bcLanes=1,
        bcWindowSteps=3,
        recurrentSemantics={"resetOnRound": False, "observeForcedSpan": False},
        updates=2,
        saveEvery=1,
        epochs=1,
        optimizer="sgd",
    )
    torch.manual_seed(73)
    dataset = BCDataset(
        torch.randn(6, 29),
        torch.ones(6, 2, dtype=torch.long),
        torch.zeros(6, dtype=torch.long),
        torch.zeros(6, dtype=torch.long),
        torch.ones(6),
        round_index=torch.tensor([0, 0, 0, 1, 1, 1]),
        episode_start=torch.tensor([True, False, False, False, False, False]),
    )
    first, second = list(dataset.match_windows(1, 3, 7, torch.device("cpu")))
    model = Policy(StateEncoder(r.blockIds, 8, r.recurrentSemantics))
    h = _evaluate(model, first).hidden
    assert not h.requires_grad
    assert not torch.equal(_evaluate(model, second, h).hidden, _evaluate(model, second).hidden)
    train(replace(r, updates=1), tmp_path, dataset)
    resume = TrainingRun("bc", replace(r, updates=1), tmp_path, resume=tmp_path / "checkpoint.pt")
    assert resume.sequence_cursor is not None
    cycle, idx, state = resume.sequence_cursor
    assert (cycle, idx) == (0, 1) and state.shape == (1, 8) and state.abs().sum() > 0
    from ml.train.bc.trainer import train_updates

    branch = train_updates(resume, dataset)
    direct = train(r, tmp_path / "continuous", dataset)
    for a, b in zip(branch.parameters(), direct.parameters(), strict=True):
        torch.testing.assert_close(a, b)
