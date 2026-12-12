from __future__ import annotations

import ast
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import pytest
import torch
from torch import nn

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import JsonlMetricSink
from ml.datasets import BCDataset, grouped_split, mixed_batch
from ml.networks import (
    Policy,
    StateEncoder,
    create_layout,
    export_weights,
    load_checkpoint,
    save_checkpoint,
)
from ml.networks.policy import DELAYS, MACROS
from ml.reporting import assert_reward_accounting
from ml.rollout import (
    BinaryTransport,
    Observation,
    RolloutCollector,
    Shard,
    Transition,
    WorkerClient,
)
from ml.rollout.transport import Action
from ml.sampling import EpisodeSpec
from ml.train import bc, grpo, ppo
from ml.train.curricula import BalancedCurriculum
from ml.train.recipes import load_recipe, parse_recipe, starter, write_snapshot

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "tests/helpers/phase4-parity.mjs"


def test_encoder_heads_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(2)
    enc = StateEncoder(("self", "actions"), 8)
    aux = nn.Linear(8, 3)
    calls = []
    aux.register_forward_hook(lambda *args: calls.append(1))
    policy = Policy(enc, aux_heads={"counter": aux})
    x = torch.rand(2, 29)
    t = torch.tensor([[0, 1], [-1, 4096]])
    result = policy(x, t)
    assert result.aux["counter"].shape == (2, 3)
    assert result.macro_logits.shape == (2, MACROS) and result.delay_logits.shape == (2, DELAYS)
    assert not policy.infer(x, t).aux and calls == [1]
    path = tmp_path / "model.pt"
    save_checkpoint(policy, path)
    clone = Policy(StateEncoder(("self", "actions"), 8), aux_heads={"counter": nn.Linear(8, 3)})
    torch.testing.assert_close(
        load_checkpoint(path, clone).infer(x, t).macro_logits, result.macro_logits
    )
    bad = torch.load(path, weights_only=True)
    bad["fingerprints"]["actionsFingerprint"] = "bad"
    torch.save(bad, path)
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(path, clone)


def test_recipe_and_sampling(tmp_path: Path) -> None:
    r = starter("ppo")
    assert load_recipe(write_snapshot(r, tmp_path)) == r
    doc = json.loads(json.dumps(asdict(r)))
    for changes in (
        {"schemaVersion": True},
        {"schemaVersion": 2},
        {"unknown": 1},
        {"rewardTerms": ["unknown"]},
        {"blockIds": ["bad"]},
        {"recurrentSemantics": {"resetOnRound": False, "observeForcedSpan": False}},
        {"luaDifficulties": {"hard": -1}},
    ):
        with pytest.raises(ValueError):
            parse_recipe({**doc, **changes})
    del doc["seed"]
    with pytest.raises(ValueError):
        parse_recipe(doc)
    curriculum = BalancedCurriculum(
        replace(r, opponentMix={"lua": 1}, luaDifficulties={"easy": 1}),
        [{"sourceType": "self_play", "id": "yes"}, {"sourceType": "human_replay", "id": "no"}],
    )
    assert all(e.anchor == "yes" and e.difficulty == "easy" for e in curriculum.schedule(4).take(4))
    assert_reward_accounting({"hp": 1e-9}, 0.0)
    with pytest.raises(ValueError):
        assert_reward_accounting({"hp": 2e-9}, 0.0)


def test_binary_worker() -> None:
    with subprocess.Popen(
        ["node", str(HELPER), "worker"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as p:
        assert p.stdout and p.stdin
        try:
            worker = WorkerClient(
                BinaryTransport(p.stdout, p.stdin, 3),
                create_layout(("self", "actions", "projectiles")),
            )
            (row,) = worker.step([(7, 1, 0)])
            assert row.truncated and row.final_obs and len(row.final_obs.validity) == 16
            assert (row.duration_frames, row.discount, row.reward) == (2, 0.25, 3.0)
        finally:
            p.stdin.close()
            p.wait(timeout=10)
        assert p.returncode == 0


@pytest.mark.parametrize("reset,forced", [(True, False), (False, True)])
def test_recurrent_parity(tmp_path: Path, reset: bool, forced: bool) -> None:
    model = Policy(
        StateEncoder(("self", "actions"), 8, {"resetOnRound": reset, "observeForcedSpan": forced})
    )
    path = tmp_path / "model.json"
    export_weights(model, path)
    rows = json.loads(
        subprocess.check_output(["node", str(HELPER), str(path)], cwd=ROOT, timeout=45)
    )
    assert rows.count(None) == (2 if reset else 1)
    assert any(r and r["forced"] for r in rows) == forced
    state = None
    for row in rows:
        if row is None:
            state = None
            continue
        result = model.infer(torch.tensor([row["dense"]]), torch.tensor([row["tokens"]]), state)
        state = result.hidden
        torch.testing.assert_close(
            result.macro_logits[0], torch.tensor(row["macro"]), atol=2e-5, rtol=2e-5
        )
        delay = model.delay_head(model.encoder.out_ln(state), torch.tensor([28]))
        torch.testing.assert_close(delay[0], torch.tensor(row["delay"]), atol=2e-5, rtol=2e-5)
    assert state is not None
    skip = StateEncoder(("self", "actions"), 8)
    _, same = skip(
        torch.zeros(1, 29), torch.ones(1, 2, dtype=torch.long), state, forced=torch.tensor([True])
    )
    torch.testing.assert_close(same, state)


OBS = Observation((0.2,) * 66, (1, 2))


class Stub:
    def __init__(self, branch: int):
        self.branch = branch
        self.tick = 0

    def submit(self, actions: Sequence[Action]) -> None:
        self.ids = [a[0] for a in actions]
        self.tick += 1

    def receive(self) -> list[Transition]:
        end = self.tick % 2 == 0
        return [
            Transition(
                i,
                OBS,
                float(self.branch + 1),
                2,
                0.997**2,
                False,
                end,
                Observation((0.1,) * 66, (2, 3)) if end else None,
            )
            for i in self.ids
        ]


def shard(spec: EpisodeSpec, branch: int = 0) -> Shard:
    return Shard(Stub(branch), {spec.seed: OBS})


def test_semimdp_and_group_normalization() -> None:
    net = Policy(StateEncoder(starter("ppo").blockIds, 8))
    batch = RolloutCollector(net, [Shard(Stub(0), {0: OBS, 1: OBS})], 0.997, micro_batch=1).collect(
        3
    )
    assert batch.reward.shape == (3, 2) and batch.final_obs[2] and not batch.hidden[-1].any()
    batch.value.zero_()
    batch.next_value.fill_(2.0)
    adv, _ = ppo.gae(batch, 1.0)
    d = 0.997**2
    torch.testing.assert_close(
        adv[::2], torch.tensor([(1 + 2 * d) * (1 + d), 1 + 2 * d, 1 + 2 * d])
    )
    torch.testing.assert_close(
        grpo.group_advantages(torch.tensor([1.0, 3.0, 9.0, 9.0]), 2),
        torch.tensor([-1.0, 1.0, 0.0, 0.0]),
    )
    with pytest.raises(ValueError):
        Transition(7, OBS, 0.0, 1, 1.0, truncated=True).validate()


def test_cpu_training_smoke(tmp_path: Path) -> None:
    start = perf_counter()
    demo = BCDataset(
        torch.ones(4, 66),
        torch.zeros(4, 2, dtype=torch.long),
        torch.arange(4),
        torch.zeros(4, dtype=torch.long),
        torch.ones(4),
        torch.zeros(4, dtype=torch.long),
        torch.arange(4),
    )
    batch = mixed_batch([demo, replace(demo, frame_index=None)], [2.0, 1.0])
    assert batch.weights.sum() == 12 and batch.frame_index[-1] == -1
    for name, train, arg in (
        ("bc", bc.train, batch),
        ("ppo", ppo.train, shard),
        ("grpo", grpo.train, shard),
    ):
        path = tmp_path / name
        recipe = replace(starter(name), hiddenDim=8)
        net = Policy(StateEncoder(recipe.blockIds, 8))
        before = net.macro_head.weight.detach().clone()
        recurrent = net.encoder.gru.weight_hh.detach().clone()
        timer = CudaEventTimer(enabled=False)
        train(
            recipe, path, arg, model=net, timer=timer, sink=JsonlMetricSink(path / "metrics.jsonl")
        )
        assert not torch.equal(before, net.macro_head.weight)
        assert not torch.equal(recurrent, net.encoder.gru.weight_hh)
        assert load_recipe(path / "recipe.snapshot.json") == recipe
        assert (
            load_checkpoint(path / "checkpoint.pt").encoder.semantics == recipe.recurrentSemantics
        )
        report = json.loads((path / "report.json").read_text())
        assert report["schemaVersion"] == 1 and report["algorithm"] == name
        assert json.loads((path / "updates.jsonl").read_text().splitlines()[-1]) == report
        keys = {
            json.loads(line)["name"] for line in (path / "metrics.jsonl").read_text().splitlines()
        }
        assert "train.loss" in keys and (name == "bc" or "rollout.frames" in keys)
    elapsed = perf_counter() - start
    print(f"BC + PPO + GRPO CPU smoke: {elapsed:.3f}s")
    assert elapsed < 2


def test_dataset_roundtrip(tmp_path: Path) -> None:
    ids = starter("bc").blockIds
    layout = create_layout(ids)
    (tmp_path / "meta.json").write_text(
        json.dumps(
            dict(
                blockIds=ids,
                layoutFingerprint=layout.fingerprint,
                totalMacroSteps=2,
                macroCount=MACROS,
                episodes=[{"start": 0}],
            )
        )
    )
    for name, n in {
        "dense.f32": 66 * 4,
        "tokens.i32": 8,
        "targets.u16": 2,
        "flags.u8": 1,
        "macro_masks.u8": MACROS,
        "delay_masks.u8": MACROS,
        "frame_index.u32": 4,
    }.items():
        (tmp_path / name).write_bytes(bytes([int(name.endswith(".u8"))]) * n * 2)
    data = BCDataset.load(tmp_path, repeat_weight=0.5, demo_weight=4)
    assert (
        data.weights.tolist() == [4.0, 2.0]
        and data.frame_index.tolist() == [0, 0]
        and data.round_index is None
    )
    split = grouped_split(["A", "B", "A"])
    assert set(split["trainSets"]).isdisjoint(split["valSets"])


def test_imports() -> None:
    for folder in ("networks", "train/ppo", "train/grpo", "rollout", "sampling"):
        for file in (ROOT / "ml" / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf8"))):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [n.name for n in node.names]
                    if isinstance(node, ast.ImportFrom):
                        names.append(node.module or "")
                    assert not any("bc" in n.split(".") for n in names)
