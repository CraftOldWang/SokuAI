"""在线策略展开、联合概率和有效轨迹的回归测试。"""

import json
import math
from dataclasses import replace

import pytest
import torch
from training_fixtures import OBS, Stub

from ml.networks import Policy, StateEncoder
from ml.networks.policy import JointLogProbs, masked_log_probs
from ml.rollout import GroupedRolloutCollector, RolloutCollector, Shard, Transition
from ml.train.grpo import trainer as grpo
from ml.train.ppo import trainer as ppo
from ml.train.objective import clipped_objective, reference_probs
from ml.train.recipes import starter
from ml.train.run import TrainingRun


def test_exact_joint_distribution_and_macro_gradient():
    logits = torch.tensor([0.0, 0.0, -torch.inf], requires_grad=True)
    delays = torch.tensor(
        [[0.0, -torch.inf], [0.0, 0.0], [-torch.inf, -torch.inf]], requires_grad=True
    )
    pi = JointLogProbs(masked_log_probs(logits), masked_log_probs(delays))
    entropy = pi.entropy()
    assert entropy.item() == pytest.approx(1.5 * math.log(2))
    entropy.backward(retain_graph=True)
    g = math.log(2) / 4
    torch.testing.assert_close(logits.grad, torch.tensor([-g, g, 0.0]))
    assert torch.isfinite(delays.grad).all() and not delays.grad[2].any()
    ref = JointLogProbs(
        torch.tensor([0.25, 0.75, 0]).log(),
        torch.tensor([[1.0, 0.0], [0.75, 0.25], [0.0, 0.0]]).log(),
    )
    # 两个非零边缘项和第二个宏下的条件项各贡献一次二元 KL。
    kl = pi.kl(ref)
    assert kl.item() == pytest.approx(0.75 * math.log(4 / 3))
    kl.backward()
    assert torch.isfinite(delays.grad).all() and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("algorithm", ["ppo", "grpo"])
def test_only_last_step_loss_reaches_prior_observation_and_stops_at_reset(algorithm):
    torch.manual_seed(71)
    model = Policy(StateEncoder(starter(algorithm).blockIds, 8))
    collector = RolloutCollector(model, [Shard(Stub(0), {0: OBS, 1: OBS})], 0.997)
    batch = collector.collect(2, grouped=algorithm == "grpo")
    assert batch.dense.shape[:2] == (2, 2) and batch.hidden.shape == (2, 8)
    batch.dense.requires_grad_()
    batch.reset[1, 1] = True
    parts = clipped_objective(
        model,
        batch,
        torch.tensor([[0.0, 0.0], [1.0, -1.0]]),
        0.2,
        returns=batch.value if algorithm == "ppo" else None,
    )
    parts["policy_loss"].backward()
    assert batch.dense.grad[0, 0].abs().sum() > 0
    assert not batch.dense.grad[0, 1].any()
    assert batch.dense.grad[1, 1].abs().sum() > 0


def test_reference_carries_own_state_once_per_batch_and_ppo_logs(tmp_path):
    recipe = replace(starter("ppo"), klCoef=0.2, hiddenDim=8, device="cpu")
    run = TrainingRun("ppo", recipe, tmp_path)
    collector = RolloutCollector(run.model, [Shard(Stub(0), {0: OBS})], recipe.gamma)
    with torch.no_grad():
        run.model.encoder.gru.bias_ih_l0.add_(1.5)
    first = collector.collect(1)
    cached = reference_probs(run, first)
    assert not cached.macro.requires_grad
    expected = run.anchor.infer(first.dense[0], first.tokens[0]).hidden
    torch.testing.assert_close(run.anchor_hidden, expected)
    assert not torch.allclose(expected, collector.hidden)
    seen = []
    run.anchor.encoder.gru.register_forward_pre_hook(lambda _, args: seen.append(args[1].clone()))
    second = collector.collect(1)
    ppo.optimize(run, second, 3)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0][0], expected)
    assert not run.anchor_hidden.any()
    assert collector.collect(1).reset[0, 0]
    record = json.loads((tmp_path / "updates.jsonl").read_text())["metrics"]
    names = {
        json.loads(line)["name"] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    }
    for key in ("approx_kl", "clip_fraction", "adv_mean", "adv_std", "entropy"):
        assert math.isfinite(record[key]) and "train." + key in names
    assert record["adv_std"] == 0 and 0 <= record["clip_fraction"] <= 1


def test_cross_shard_actor_and_bootstrap_reuse():
    net = Policy(StateEncoder(starter("ppo").blockIds, 8))
    calls = []
    net.encoder.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
    batch = RolloutCollector(
        net, [Shard(Stub(i), {0: OBS, 1: OBS}) for i in range(3)], 0.997
    ).collect(3)
    assert calls == [6, 6, 6, 6, 6]  # 三步动作、一次截断、一次块末估值
    torch.testing.assert_close(batch.next_value[0], batch.value[1])
    adv = torch.arange(18, dtype=torch.float32).view(3, 6)
    stats = clipped_objective(net, batch, adv, 0.2, returns=batch.value)
    assert abs(stats["policy_loss"].item()) < 1e-5
    assert stats["adv_std"].item() == pytest.approx(adv.std(correction=0).item())
    batch.log_prob.sub_(1000)
    stats = clipped_objective(net, batch, adv, 0.2, returns=batch.value)
    assert stats["clip_fraction"] == 1 and torch.isfinite(stats["loss"])
    assert stats["approx_kl"].item() == pytest.approx(math.exp(20) - 21)


class Uneven(Stub):
    def receive(self):
        return [
            Transition(
                i,
                OBS,
                float(i + 1),
                1,
                0 if self.tick == i + 1 else 1,
                terminated=self.tick == i + 1,
                final_obs=OBS if self.tick == i + 1 else None,
            )
            for i in self.ids
        ]


def test_group_early_stop_telemetry_ties_and_no_critic(tmp_path):
    recipe = replace(starter("grpo"), groupSize=2, hiddenDim=8, device="cpu", klCoef=0.1)
    run = TrainingRun("grpo", recipe, tmp_path)
    calls = []
    run.model.value_head.register_forward_hook(lambda *_: calls.append(1))
    worker = Uneven(0)
    collector = GroupedRolloutCollector(run.model, None, 1, 2, sink=run.sink)
    batch = collector.collect_shards([Shard(worker, dict.fromkeys(range(4), OBS))], 12)
    assert worker.tick == 4 and worker.ids == [3]
    assert batch.valid.sum(0).tolist() == [1, 2, 3, 4]
    assert batch.metrics["frames"] == batch.metrics["decisions"] == 10
    assert batch.metrics["mean_reward"] == 3 and batch.metrics["episodes_completed"] == 4
    loss = grpo.grpo_loss(run.model, batch, 2, recipe.clip)
    batch.reward[~batch.valid] = 10000
    torch.testing.assert_close(loss, grpo.grpo_loss(run.model, batch, 2, recipe.clip))
    batch.reward[:, :2] = 0
    _, weights = grpo.targets(batch, 2)
    assert not weights[:, :2].any() and not weights[~batch.valid].any()
    grpo.optimize(run, batch, 2)
    before = [p.detach().clone() for p in run.model.parameters()]
    batch.reward.zero_()
    grpo.optimize(run, batch, 2)
    assert not calls and all(torch.equal(p, b) for p, b in zip(run.model.parameters(), before))
    updates = [
        json.loads(line)["metrics"]
        for line in (tmp_path / "updates.jsonl").read_text().splitlines()
    ]
    assert [u["tie_rate"] for u in updates] == [0.5, 1] and updates[1]["loss"] == 0
    metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [m["value"] for m in metrics if m["name"] == "train.tie_rate"] == [0.5, 1]
    assert [m["value"] for m in metrics if m["name"] == "rollout.frames"] == [4, 3, 2, 1]
