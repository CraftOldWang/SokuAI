import subprocess
import json
from dataclasses import replace

import pytest
import torch
from training_fixtures import WIDTH, TOKENS

from ml.datasets import BCDataset, grouped_split, mixed_batch
from ml.networks import Policy, StateEncoder, export_weights
from ml.networks.policy import MACROS
from ml.train import bc
from dashboard.render import render_dashboard
from ml.train.recipes import starter


def demo():
    mask = torch.zeros(4, MACROS, dtype=torch.uint8)
    mask[:, :3] = 1
    return BCDataset(
        torch.randn(4, WIDTH),
        torch.ones(4, TOKENS, dtype=torch.long),
        torch.tensor([0, 1, 2, 1]),
        torch.tensor([1, 0, 1, 0]),
        torch.tensor([1.0, 2.0, 1.0, 1.0]),
        macro_mask=mask,
        delay_mask=mask * 3,
    )


def test_mixed_source_weights_and_episode_isolation():
    torch.manual_seed(7)
    a, b = demo(), demo()
    net = Policy(StateEncoder(starter("bc").blockIds, 8))
    batch = mixed_batch([a, b], [2.0, 1.0])
    assert batch.episode_start.tolist() == [True, False, False, False] * 2
    torch.testing.assert_close(batch.weights, torch.cat([a.weights * 2, b.weights]))
    expected = (2 * bc.bc_loss(net, mixed_batch([a])) + bc.bc_loss(net, mixed_batch([b]))) / 3
    torch.testing.assert_close(bc.bc_loss(net, batch), expected)
    with pytest.raises(ValueError):
        mixed_batch([a, replace(b, block_ids=("other",))])
    with pytest.raises(ValueError):
        mixed_batch([a, replace(b, macro_mode="generic")])


def test_illegal_logits_have_zero_gradient_and_delay_is_conditional():
    torch.manual_seed(11)
    net = Policy(StateEncoder(starter("bc").blockIds, 8))
    batch = demo()
    bc.bc_loss(net, batch).backward()
    grad = net.macro_head.weight.grad
    assert grad[:3].abs().sum() > 0 and not grad[3:].any()
    assert net.delay_head.macro_emb.weight.grad[:3].abs().sum() > 0
    assert not net.delay_head.macro_emb.weight.grad[3:].any()
    assert net.value_head.weight.grad is None


def test_invalid_labels_are_excluded(tmp_path):
    batch = demo()
    with pytest.raises(ValueError, match="valid labels"):
        bc.train(starter("bc"), tmp_path, replace(batch, weights=torch.zeros(4)))


def test_bc_report_renders_without_a_snapshot(tmp_path):
    recipe = replace(starter("bc"), hiddenDim=8)
    bc.train(recipe, tmp_path, demo(), epochs=2)
    snapshot = tmp_path / "report.json"
    assert "Training loss" in render_dashboard("bc", tmp_path, snapshot)
    snapshot.unlink()
    html = render_dashboard("bc", tmp_path, tmp_path / "updates.jsonl")
    assert "BC" in html and '"update": 1' in html


def test_group_split_has_no_leakage():
    groups = ["blue", "blue", "red", "green", "red"]
    split = grouped_split(groups)
    assert split == grouped_split(reversed(groups))
    assert set(split["trainSets"]).isdisjoint(split["valSets"])
    assert set(split["trainSets"] + split["valSets"]) == set(groups)


def test_trained_actor_replays_in_node(tmp_path):
    recipe = replace(starter("bc"), hiddenDim=8)
    net = bc.train(recipe, tmp_path, demo())
    model = tmp_path / "actor.json"
    export_weights(net, model)
    replay = tmp_path / "smoke.rep"
    result = subprocess.run(
        [
            "node",
            "tools/export-replay.ts",
            "--model",
            str(model),
            "--p2-model",
            str(model),
            "--max-frames",
            "6",
            "--verify",
            "--no-copy-to-game",
            "--out",
            str(replay),
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    info = json.loads(result.stdout)
    assert info["verifiedFrames"] == info["finalFrame"] + 1
    assert replay.read_bytes()[:4] == (210).to_bytes(4, "little")
