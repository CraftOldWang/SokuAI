from dataclasses import replace

import pytest
import torch
from training_fixtures import OBS, Stub, shard
from ml.networks import Policy, StateEncoder
from ml.reporting import assert_reward_accounting
from ml.rollout import GroupedRolloutCollector, RolloutCollector, Shard
from ml.sampling import EpisodeSpec
from ml.train import grpo, ppo
from ml.train.recipes import starter


def test_truncation_cuts_trace_without_losing_bootstrap():
    model = Policy(StateEncoder(starter("ppo").blockIds, 8))
    batch = RolloutCollector(model, [Shard(Stub(0), {0: OBS})], 0.997).collect(3)
    advantage, _ = ppo.gae(batch, 1)
    assert (
        advantage[1] == batch.reward[1] + batch.discount[1] * batch.next_value[1] - batch.value[1]
    )
    batch.reward[2] += 500
    changed, _ = ppo.gae(batch, 1)
    torch.testing.assert_close(advantage[:2], changed[:2])


def test_reward_accounting_threshold():
    assert_reward_accounting({"win": 1.0, "cost": -1.0}, 1e-9)
    for invalid in [1.001e-9, -1.001e-9, float("nan")]:
        with pytest.raises(ValueError):
            assert_reward_accounting({"win": 1.0, "cost": -1.0}, invalid)


def test_grouped_rollout_excludes_reset_tail_and_critic(tmp_path):
    torch.manual_seed(3)
    recipe = replace(starter("grpo"), groupSize=2, hiddenDim=8, device="cpu")
    model = Policy(StateEncoder(recipe.blockIds, 8))
    anchors = [EpisodeSpec(i, "lua") for i in range(2)]
    batch = GroupedRolloutCollector(model, shard, recipe.gamma, 2).collect(anchors, 4)
    assert batch.reward.shape == (4, 4)
    loss = grpo.grpo_loss(model, batch, 2, recipe.clip)
    batch.reward[2:] += torch.arange(4) * 100
    torch.testing.assert_close(loss, grpo.grpo_loss(model, batch, 2, recipe.clip))
    loss.backward()
    assert model.value_head.weight.grad is None
    assert model.macro_head.weight.grad.abs().sum() > 0
    before = model.value_head.weight.clone()
    grpo.train(recipe, tmp_path / "groups", shard, model=model)
    torch.testing.assert_close(before, model.value_head.weight, rtol=0, atol=0)
    ppo.train(
        replace(starter("ppo"), hiddenDim=8, device="cpu"),
        tmp_path / "ordinary",
        shard,
        model=model,
    )
    assert not torch.equal(before, model.value_head.weight)
    assert len((tmp_path / "ordinary/updates.jsonl").read_text().splitlines()) == 1


def test_group_rejects_mismatched_anchors():
    def branch(spec, i):
        return Shard(Stub(i), {i: replace(OBS, tokens=(i, 1))})

    net = Policy(StateEncoder(starter("ppo").blockIds, 8))
    with pytest.raises(ValueError, match="same anchor"):
        GroupedRolloutCollector(net, branch, 0.997, 2).collect([EpisodeSpec(1, "lua")], 1)


@pytest.mark.parametrize("group", [2, 4])
def test_population_variance_and_ties(group):
    values = torch.cat([torch.arange(group), torch.zeros(group)])
    expected = (values[:group] - values[:group].mean()) / (values[:group].std(correction=0) + 1e-6)
    torch.testing.assert_close(
        grpo.group_advantages(values, group), torch.cat([expected, torch.zeros(group)])
    )
