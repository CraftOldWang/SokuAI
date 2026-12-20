from __future__ import annotations

import ast
import json
import subprocess
from tests.helpers.training_fixtures import OBS, Stub, shard, WIDTH, TOKENS
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Literal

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
    fingerprints,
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
    bad["weights"] = {k.removesuffix("_l0"): v for k, v in bad["weights"].items()}
    torch.save(bad, path)
    torch.testing.assert_close(
        load_checkpoint(path, clone).infer(x, t).macro_logits, result.macro_logits
    )
    bad["fingerprints"]["actionsFingerprint"] = "bad"
    torch.save(bad, path)
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(path, clone)


def test_recipe_and_sampling(tmp_path: Path) -> None:
    """校验默认训练配置、无效覆盖项和采样约束。"""
    r = starter("ppo")
    assert r.minibatchSize == 1024 and r.gaeMode == "frame"
    assert load_recipe(write_snapshot(r, tmp_path)) == r
    doc = json.loads(json.dumps(asdict(r)))
    for changes in (
        {"schemaVersion": True},
        {"minibatchSize": 0},
        {"minibatchSize": True},
        {"gaeMode": "step"},
        {"schemaVersion": 2},
        {"unknown": 1},
        {"rewardTerms": ["unknown"]},
        {"blockIds": ["bad"]},
        {"recurrentSemantics": {"resetOnRound": 0, "observeForcedSpan": False}},
        {"luaDifficulties": {"hard": -1}},
    ):
        with pytest.raises(ValueError):
            parse_recipe({**doc, **changes})
    del doc["seed"]
    with pytest.raises(ValueError):
        parse_recipe(doc)
    curriculum = BalancedCurriculum(
        replace(r, opponentMix={"lua": 1}, luaDifficulties={"easy": 1}, freshStartRatio=0),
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
            (first,) = worker.step([(7, 1, 0)])
            assert not first.truncated and first.duration_frames == 1
            (row,) = worker.step([(7, 1, 0)])
            assert row.truncated and row.final_obs and len(row.final_obs.validity) == 16
            assert (row.duration_frames, row.discount, row.reward) == (1, 0.5, 2.0)
            assert first.reward + first.discount * row.reward == 3.0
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
    if not forced:
        # 在真实 NeuralFrameAgent 的相邻决策间插入无监督等待，比较联合损失。
        decisions = [row for row in rows if row]
        starts = [i == 0 or rows[i - 1] is None for i, row in enumerate(rows) if row]
        n = len(decisions)
        data = BCDataset(
            torch.tensor([d["dense"] for d in decisions]).repeat_interleave(2, dim=0),
            torch.tensor([d["tokens"] for d in decisions]).repeat_interleave(2, dim=0),
            torch.full((2 * n,), 28),
            torch.zeros(2 * n, dtype=torch.long),
            torch.tensor([1.0, 0.0] * n),
            episode_start=torch.tensor([[flag, False] for flag in starts]).flatten(),
            forced=torch.tensor([False, True] * n),
        )
        macro = torch.tensor([d["macro"] for d in decisions]).log_softmax(-1)
        delay_logp = torch.tensor([d["delay"] for d in decisions]).log_softmax(-1)
        torch.testing.assert_close(
            bc.bc_loss(model, data),
            -(macro[:, 28] + 0.5 * delay_logp[:, 0]).mean(),
            rtol=0,
            atol=1e-4,
        )
    skip = StateEncoder(("self", "actions"), 8)
    _, same = skip(
        torch.zeros(1, 29), torch.ones(1, 2, dtype=torch.long), state, forced=torch.tensor([True])
    )
    torch.testing.assert_close(same, state)


def test_semimdp_and_group_normalization() -> None:
    """验证两帧折扣、按帧衰减和组内归一化。"""
    net = Policy(StateEncoder(starter("ppo").blockIds, 8))
    batch = RolloutCollector(net, [Shard(Stub(0), {0: OBS, 1: OBS})], 0.997, micro_batch=1).collect(
        3
    )
    assert batch.reward.shape == (3, 2) and batch.final_obs[1][0] and not batch.hidden[-1].any()
    batch.value.zero_()
    batch.next_value.fill_(2.0)
    adv, _ = ppo.gae(batch, 0.8)
    d = 0.997**2
    torch.testing.assert_close(
        adv[:, 0], torch.tensor([(1 + 2 * d) * (1 + d * 0.8**2), 1 + 2 * d, 1 + 2 * d])
    )
    torch.testing.assert_close(
        grpo.group_advantages(torch.tensor([1.0, 3.0, 9.0, 9.0]), 2),
        torch.tensor([-1.0, 1.0, 0.0, 0.0]),
    )
    with pytest.raises(ValueError):
        Transition(7, OBS, 0.0, 1, 1.0, truncated=True).validate()


def test_cpu_training_smoke(tmp_path: Path) -> None:
    """用小批量核对三种算法的优化步数和权重衰减。"""
    # PyTorch loads optimizer support lazily on the first optimizer construction.
    cold = perf_counter()
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))], foreach=False)
    print(f"AdamW initialization: {perf_counter() - cold:.3f}s")
    start = perf_counter()
    torch.manual_seed(7)
    demo = BCDataset(
        torch.ones(4, WIDTH),
        torch.zeros(4, TOKENS, dtype=torch.long),
        torch.arange(4),
        torch.zeros(4, dtype=torch.long),
        torch.ones(4),
        torch.zeros(4, dtype=torch.long),
        torch.arange(4),
    )
    batch = mixed_batch([demo, replace(demo, frame_index=None)], [2.0, 1.0])
    assert batch.frame_index is not None
    assert batch.weights.sum() == 12 and batch.frame_index[-1] == -1
    name: Literal["bc", "ppo", "grpo"]
    for name in ("bc", "ppo", "grpo"):
        path = tmp_path / name
        recipe = replace(starter(name), hiddenDim=8, device="cpu")
        net = Policy(StateEncoder(recipe.blockIds, 8))
        before = net.get_parameter("macro_head.weight").detach().clone()
        recurrent = net.get_parameter("encoder.gru.weight_hh_l0").detach().clone()
        timer = CudaEventTimer(enabled=False)
        sink = JsonlMetricSink(path / "metrics.jsonl")
        if name == "bc":
            bc.train(recipe, path, batch, model=net, timer=timer, sink=sink)
        elif name == "ppo":
            ppo.train(recipe, path, shard, model=net, timer=timer, sink=sink)
        else:
            grpo.train(recipe, path, shard, model=net, timer=timer, sink=sink)
        assert not torch.equal(before, net.get_parameter("macro_head.weight"))
        assert not torch.equal(recurrent, net.get_parameter("encoder.gru.weight_hh_l0"))
        assert load_recipe(path / "recipe.snapshot.json") == recipe
        assert (
            load_checkpoint(path / "checkpoint.pt").encoder.semantics == recipe.recurrentSemantics
        )
        report = json.loads((path / "report.json").read_text())
        assert report["schemaVersion"] == 1 and report["algorithm"] == name
        assert report["step"] == recipe.updates
        saved = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
        assert saved["optimizer_steps"] == recipe.updates * recipe.epochs
        assert all(
            g["weight_decay"] == recipe.weightDecay for g in saved["optimizer"]["param_groups"]
        )
        assert all(
            state["step"] == recipe.updates * recipe.epochs
            for state in saved["optimizer"]["state"].values()
        )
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
                macroMode="youmu",
                actionsFingerprint=fingerprints()["actionsFingerprint"],
                layoutFingerprint=layout.fingerprint,
                totalMacroSteps=2,
                macroCount=MACROS,
                delayBuckets=list(range(DELAYS)),
                episodes=[{"start": 0}],
            )
        )
    )
    for name, n in {
        "dense.f32": (layout.dense_dim + layout.capacity) * 4,
        "tokens.i32": layout.token_dim * 4,
        "targets.u16": 2,
        "flags.u8": 1,
        "macro_masks.u8": MACROS,
        "frame_index.u32": 4,
    }.items():
        (tmp_path / name).write_bytes(bytes([int(name.endswith(".u8"))]) * n * 2)
    (tmp_path / "delay_masks.u16").write_bytes(bytes([1, 128]) * MACROS * 2)
    data = BCDataset.load(tmp_path, repeat_weight=0.5, demo_weight=4)
    assert data.delay_mask is not None and data.delay_mask[0, 0].item() == 0x8001
    assert (
        data.weights.tolist() == [4.0, 2.0]
        and data.frame_index is not None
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


def test_worker_protocol_is_not_model_identity(tmp_path: Path) -> None:
    net = Policy(StateEncoder(("self", "actions"), 8))
    path = tmp_path / "checkpoint.pt"
    actor = tmp_path / "actor.json"
    save_checkpoint(net, path)
    export_weights(net, actor)
    data = torch.load(path, weights_only=True)
    assert set(data["fingerprints"]) == {"actionsFingerprint"}
    assert data["fingerprints"] == json.loads(actor.read_text())["fingerprints"]
    assert data["modelFingerprint"] == json.loads(actor.read_text())["modelFingerprint"]
    del data["modelFingerprint"]
    data["fingerprints"]["workerProtocolFingerprint"] = "0" * 64
    torch.save(data, path)
    load_checkpoint(path)
    data["recipe"]["macroMode"] = "generic"
    torch.save(data, path)
    with pytest.raises(ValueError, match="metadata"):
        load_checkpoint(path)


def test_wire_cutoff_on_ko_round_boundary() -> None:
    with subprocess.Popen(
        ["node", str(HELPER), "cutoff"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as p:
        assert p.stdout and p.stdin
        try:
            worker = WorkerClient(
                BinaryTransport(p.stdout, p.stdin, 3), create_layout(("self", "actions"))
            )
            macro = 28
            for _ in range(7):
                (row,) = worker.step([(7, macro, 0)])
                if row.truncated:
                    break
                macro = row.observation.macro_mask.index(1)
            assert row.truncated and row.final_obs and row.final_obs.round_start
            assert worker.telemetry and worker.telemetry.mean_damage_dealt == 100
        finally:
            p.stdin.close()
            p.wait(timeout=10)
        assert p.returncode == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("macroMode", "generic"),
        ("actionsFingerprint", "f" * 64),
        ("macroMode", None),
        ("delayBuckets", [0, 1]),
        ("basicHoldCadence", 4),
        ("macroNames", ["WAIT"]),
    ],
)
def test_bc_rejects_wrong_action_semantics_before_columns(
    tmp_path: Path, field: str, value: object
) -> None:
    meta: dict[str, object] = {
        "macroMode": "youmu",
        "actionsFingerprint": fingerprints()["actionsFingerprint"],
    }
    meta["delayBuckets"] = list(range(DELAYS))
    meta[field] = value
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=field):
        BCDataset.load(tmp_path)
