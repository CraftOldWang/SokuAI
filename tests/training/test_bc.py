"""验证行为克隆的时序、动作掩码、权重及续训。"""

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


def test_observation_delay_contract(tmp_path):
    from dataclasses import asdict
    from ml.train.recipes import parse_recipe

    recipe = replace(starter("bc"), hiddenDim=8, obsDelayFrames=12)
    raw = json.loads(json.dumps(asdict(recipe)))
    assert parse_recipe(raw).obsDelayFrames == 12
    for invalid in (-1, 31, True, 1.5):
        with pytest.raises(ValueError, match="obsDelayFrames"):
            parse_recipe({**raw, "obsDelayFrames": invalid})
    for saved, requested in [({}, 12), ({"obsDelayFrames": 12}, 0)]:
        (tmp_path / "meta.json").write_text(json.dumps(saved))
        with pytest.raises(ValueError, match="obsDelayFrames"):
            BCDataset.load(tmp_path, obs_delay_frames=requested)
    with pytest.raises(ValueError, match="obsDelayFrames"):
        bc.train(recipe, tmp_path / "wrong", demo())
    batch = replace(demo(), obs_delay_frames=12)
    with pytest.raises(ValueError, match="compatible"):
        mixed_batch([batch, demo()])
    net = bc.train(recipe, tmp_path / "good", batch)
    path = tmp_path / "actor.json"
    export_weights(net, path)
    assert json.loads(path.read_text())["obsDelayFrames"] == 12
    subprocess.run(
        ["node", "--input-type=module", "-e",
         "import {loadModel} from './agents/neural/policy.ts';"
         "if ((await loadModel(process.argv[1])).obsDelayFrames !== 12) process.exit(1)",
         str(path)],
        check=True,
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


@pytest.mark.parametrize("observe", [False, True])
def test_forced_wait_keeps_decision_context_across_windows(tmp_path, observe):
    from ml.train.bc.trainer import _validation_windows, validate
    from ml.train.run import TrainingRun

    semantics = {"resetOnRound": True, "observeForcedSpan": observe}
    recipe = replace(
        starter("bc"),
        hiddenDim=8,
        bcLanes=1,
        bcWindowSteps=2,
        device="cpu",
        recurrentSemantics=semantics,
    )
    run = TrainingRun("bc", recipe, tmp_path)
    data = replace(
        demo(),
        episode_start=torch.tensor([True, False, False, False]),
        frame_index=torch.tensor([0, 5, 5, 30]),
        forced=torch.tensor([False, True, True, False]),
        supervision_mask=torch.tensor([True, False, False, True]),
    )
    data.macro_mask[1:3] = data.delay_mask[1:3] = 0
    chunks = [chunk for chunk, _ in _validation_windows(data, run)]
    assert len(chunks) == 2 and not chunks[1].episode_start.any()
    assert torch.cat([chunk.forced.flatten() for chunk in chunks]).tolist() == [
        False,
        True,
        True,
        False,
    ]
    state = None
    expected = 0
    for i in [0, 1, 2, 3] if observe else [0, 3]:
        row = slice(i, i + 1)
        out = run.model(
            data.dense[row],
            data.tokens[row],
            state,
            macro=data.macro[row],
            macro_mask=data.macro_mask[row],
            delay_mask=data.delay_mask[row],
        )
        state = out.hidden
        if i in (0, 3):
            macro = out.macro_logits.log_softmax(-1)[0, data.macro[i]]
            delay = out.delay_logits.log_softmax(-1)[0, data.delay[i]]
            expected -= (macro + 0.5 * delay) / 2
    torch.testing.assert_close(bc.bc_loss(run.model, data), expected)
    assert validate(run, data)["val_loss"] == pytest.approx(expected.item(), abs=1e-5)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_batched_gru_matches_independent_cells(device):
    torch.manual_seed(17)
    enc = StateEncoder(starter("bc").blockIds, 32).to(device)
    cell = torch.nn.GRUCell(32, 32).to(device)
    cell.load_state_dict({k.removesuffix("_l0"): v for k, v in enc.gru.state_dict().items()})
    dense = torch.randn(9, 4, WIDTH, device=device)
    tokens = torch.randint(0, 8, (9, 4, TOKENS), device=device)
    reset = torch.rand(9, 4, device=device) < 0.2
    forced = torch.rand(9, 4, device=device) < 0.3
    original = state = torch.randn(4, 32, device=device)
    result, last = enc.sequence(dense, tokens, state, reset, forced)
    expected = []
    for t in range(len(dense)):
        state = state.masked_fill(reset[t, :, None], 0)
        state = torch.where(
            forced[t, :, None], state, cell(enc.project(dense[t], tokens[t]), state)
        )
        expected.append(enc.out_ln(state))
    torch.testing.assert_close(result, torch.stack(expected), rtol=0, atol=1e-4)
    torch.testing.assert_close(last, state, rtol=0, atol=1e-4)
    assert not torch.equal(last, original)


def test_resume_restores_chunk_position_and_memory(tmp_path):
    from ml.train.bc.trainer import train_updates
    from ml.train.run import TrainingRun

    dataset = replace(demo(), episode_start=torch.tensor([True, False, False, False]))
    recipe = replace(starter("bc"), hiddenDim=8, bcLanes=1, bcWindowSteps=2, device="cpu")
    expected = bc.train(replace(recipe, updates=2), tmp_path / "full", dataset)
    directory = tmp_path / "short"
    bc.train(recipe, directory, dataset)
    run = TrainingRun("bc", recipe, directory, resume=directory / "checkpoint.pt")
    resumed = train_updates(run, dataset)
    for actual, target in zip(resumed.parameters(), expected.parameters()):
        torch.testing.assert_close(actual, target, atol=0, rtol=0)
