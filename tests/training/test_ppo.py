import json
import math
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from training_fixtures import OBS, Stub, shard

from ml.networks import Policy, StateEncoder, save_checkpoint
from ml.reporting import assert_reward_accounting
from ml.rollout import GroupedRolloutCollector, RolloutCollector, Shard
from ml.rollout.transport import Telemetry
from ml.sampling import EpisodeSpec
from ml.train import cli, grpo, ppo
from ml.train.objective import clipped_objective, reference_probs
from ml.train.ppo import trainer
from ml.train.recipes import starter
from ml.train.run import FailedBcGate, TrainingRun

SPLIT_METRICS = (
    "grad_norm_actor_pre_clip",
    "grad_norm_critic_pre_clip",
    "actor_clip_fraction",
    "critic_clip_fraction",
    "actor_update_norm",
    "critic_update_norm",
)


def test_truncation_cuts_trace_without_losing_bootstrap():
    """截断保留末帧估值并阻止下局奖励回传。"""
    model = Policy(StateEncoder(starter("ppo").blockIds, 8))
    batch = RolloutCollector(model, [Shard(Stub(0), {0: OBS})], 0.997).collect(3)
    batch.next_value[1] = 7.0
    advantage, _ = ppo.gae(batch, 0.8)
    assert (
        advantage[1] == batch.reward[1] + batch.discount[1] * batch.next_value[1] - batch.value[1]
    )
    batch.reward[2] += 500
    changed, _ = ppo.gae(batch, 0.8)
    torch.testing.assert_close(advantage[:2], changed[:2])


def test_frame_decay_matches_four_single_frames():
    """相同末端奖励经过一段四帧和四段单帧后贡献相同。"""
    model = Policy(StateEncoder(starter("ppo").blockIds, 8))
    batch = RolloutCollector(model, [Shard(Stub(0), {0: OBS, 1: OBS})], 0.997).collect(5)
    batch.reward.zero_()
    batch.value.zero_()
    batch.next_value.zero_()
    batch.truncated.zero_()
    batch.duration_frames.fill_(1)
    batch.duration_frames[0, 0] = 4
    batch.discount.copy_(0.9**batch.duration_frames)
    batch.reward[1, 0] = batch.reward[4, 1] = 1
    batch.terminated[1, 0] = True
    batch.discount[1, 0] = 0
    batch.reward[2, 0] = 500
    advantage, _ = ppo.gae(batch, 0.8)
    torch.testing.assert_close(advantage[0], torch.full((2,), (0.9 * 0.8) ** 4))
    legacy, _ = ppo.gae(batch, 0.8, "decision")
    assert legacy[0, 0].item() == pytest.approx(0.9**4 * 0.8)


@pytest.mark.parametrize("mode", ["shared", "separate"])
def test_recurrent_minibatch_steps_and_diagnostics(tmp_path, mode):
    """核对八列一批的真实步数、裁剪前梯度和最终策略变化。"""
    recipe = replace(
        starter("ppo"), hiddenDim=8, device="cpu", weightDecay=0.007, clip=0.01, criticMode=mode
    )
    run = TrainingRun("ppo", recipe, tmp_path)
    assert isinstance(run.optimizer, torch.optim.AdamW)
    assert all(g["weight_decay"] == 0.007 for g in run.optimizer.param_groups)
    batch = RolloutCollector(
        run.model, [Shard(Stub(0), dict.fromkeys(range(64), OBS))], recipe.gamma, sink=run.sink
    ).collect(128)
    batch.reward += torch.arange(64) / 64
    batch.dense[:, :, 0] = torch.arange(64) / 64
    norms = []
    clip = torch.nn.utils.clip_grad_norm_

    def measure(*args, **kwargs):
        """独立记录每次裁剪返回的范数。"""
        norm = clip(*args, **kwargs)
        norms.append(float(norm))
        return norm

    with (
        patch.object(torch.nn.utils, "clip_grad_norm_", measure),
        patch.object(run.optimizer, "step", wraps=run.optimizer.step) as step,
        patch.object(trainer, "gae", wraps=trainer.gae) as gae,
        patch.object(trainer, "reference_probs", wraps=reference_probs) as reference,
        patch.object(trainer, "clipped_objective", wraps=clipped_objective) as objective,
        patch.object(torch, "std_mean", wraps=torch.std_mean) as stats,
    ):
        trainer.optimize(run, batch)
    assert gae.call_count == stats.call_count == reference.call_count == 1
    assert objective.call_count == step.call_count == run.optimizer_steps == 16
    assert len(norms) == (32 if mode == "separate" else 16)
    for epoch in range(2):
        calls = objective.call_args_list[epoch * 8 : (epoch + 1) * 8]
        assert all(c.args[1].dense.shape[:2] == (128, 8) for c in calls)
        assert all(not hasattr(c.args[1], "reward") for c in calls)
        columns = torch.cat([c.args[1].dense[..., 0] for c in calls], dim=1)
        assert not torch.equal(columns, batch.dense[..., 0])
        torch.testing.assert_close(columns.sort(1).values, batch.dense[..., 0])
    assert run.step == 1 and run.optimizer.state
    assert all(s["step"] == 16 for s in run.optimizer.state.values())
    record = json.loads((tmp_path / "updates.jsonl").read_text())["metrics"]
    assert record["optimizer_steps"] == 16
    combined = norms
    clipped = [x > 1 for x in norms]
    if mode == "separate":
        pairs = list(zip(norms[::2], norms[1::2], strict=True))
        combined = [math.hypot(a, c) for a, c in pairs]
        clipped = [a > 1 or c > 1 for a, c in pairs]
        for name, group in (("actor", norms[::2]), ("critic", norms[1::2])):
            assert record[f"grad_norm_{name}_pre_clip"] == pytest.approx(sum(group) / 16)
            assert record[f"{name}_clip_fraction"] == sum(x > 1 for x in group) / 16
            assert record[f"{name}_update_norm"] > 0
        assert 0 <= record["critic_rollout_ms"] <= record["rollout_ms"]
    assert record["update_wall_ms"] >= record["rollout_ms"] + record["train_ms"]
    assert record["grad_norm_pre_clip"] == pytest.approx(sum(combined) / 16)
    assert record["grad_norm_pre_clip_max"] == pytest.approx(max(combined))
    assert record["grad_clip_fraction"] == sum(clipped) / 16
    advantage, returns = ppo.gae(batch, recipe.gaeLambda)
    with torch.no_grad():
        final = clipped_objective(run.model, batch, advantage, recipe.clip, returns=returns)
    assert record["approx_kl"] > 0
    assert record["approx_kl"] == pytest.approx(final["approx_kl"].item(), abs=1e-7)
    assert record["clip_fraction"] == pytest.approx(final["clip_fraction"].item(), abs=2e-4)
    expected = 1 - (returns - batch.value).var(correction=0) / (returns.var(correction=0) + 1e-8)
    assert record["explained_variance"] == pytest.approx(expected.item())
    events = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    for key in (
        "optimizer_steps",
        "grad_norm_pre_clip",
        "grad_norm_pre_clip_max",
        "grad_clip_fraction",
        "grad_norm_encoder",
        "grad_norm_macro",
        "grad_norm_delay",
        "grad_norm_value",
        "explained_variance",
        "approx_kl",
        "clip_fraction",
        "damage_dealt_per_1k",
        "damage_taken_per_1k",
        *(SPLIT_METRICS if mode == "separate" else ()),
    ):
        name = ("rollout." if key.startswith("damage") else "train.") + key
        assert math.isfinite(record[key])
        assert [e["value"] for e in events if e["name"] == name] == [record[key]]
        if key.startswith("grad_norm"):
            assert record[key] > 0


@pytest.mark.parametrize("mode", ["shared", "separate"])
def test_fixed_weights_uneven_minibatches_match_full_loss(tmp_path, mode):
    """用不同初始记忆和不等长尾批验证全局归一化及参考策略对齐。"""
    recipe = replace(
        starter("ppo"), hiddenDim=8, device="cpu", minibatchSize=6, klCoef=0.2, criticMode=mode
    )
    run = TrainingRun("ppo", recipe, tmp_path)
    run.optimizer.param_groups[0]["lr"] = 0.0
    collector = RolloutCollector(
        run.model, [Shard(Stub(i), {i: OBS}) for i in range(5)], recipe.gamma
    )
    collector.hidden.normal_()
    if mode == "separate":
        collector.critic_hidden.normal_()
    run.anchor_hidden = torch.randn_like(collector.hidden)
    batch = collector.collect(3)
    advantage, returns = ppo.gae(batch, recipe.gaeLambda)
    initial = run.anchor_hidden
    with torch.no_grad():
        full = clipped_objective(
            run.model,
            batch,
            advantage,
            recipe.clip,
            returns=returns,
            entropy_coef=recipe.entropyCoef,
            kl_coef=recipe.klCoef,
            reference=reference_probs(run, batch),
        )
    expected_hidden = run.anchor_hidden
    run.anchor_hidden = initial
    trainer.optimize(run, batch)
    torch.testing.assert_close(run.anchor_hidden, expected_hidden)
    metrics = json.loads((tmp_path / "report.json").read_text())["metrics"]
    assert metrics["optimizer_steps"] == 6
    for key in ("loss", "policy_loss", "value_loss", "entropy", "kl", "adv_mean", "adv_std"):
        assert metrics[key] == pytest.approx(full[key].item(), abs=2e-6)


@pytest.mark.parametrize("mode", ["shared", "separate"])
def test_cli_bc_init_zeros_only_fresh_critic_and_resume_keeps_adamw(tmp_path, monkeypatch, mode):
    """从命令行分别加载 BC、续训 PPO、仅导入 PPO 权重，比较价值头和优化器状态。"""
    source = Policy(StateEncoder(starter("ppo").blockIds, 8))
    with torch.no_grad():
        source.encoder.denseMean.fill_(0.15)
        source.encoder.denseStd.fill_(1.75)
        source.value_head.weight.fill_(2)
        source.value_head.bias.fill_(3)
    bc = tmp_path / "bc.pt"
    save_checkpoint(source, bc, algorithm="bc")
    runs = []
    monkeypatch.setattr(cli, "train_online", lambda run, flags: runs.append(run))

    def launch(name, flag, path):
        """运行真实参数解析并在首次采集前取出训练状态。"""
        cli.main(
            [
                "--recipe",
                "ml/train/recipes/youmu_ppo_v1.json",
                "--out",
                str(tmp_path / name),
                "--override",
                "device=cpu",
                "--override",
                "hiddenDim=8",
                "--override",
                f"criticMode={mode}",
                "--override",
                "klCoef=0.018",
                "--override",
                "allowFailedBcGate=true",
                flag,
                str(path),
            ]
        )
        return runs.pop()

    run = launch("fresh", "--init-weights", bc)
    torch.testing.assert_close(run.model.encoder.state_dict(), source.encoder.state_dict())
    torch.testing.assert_close(run.model.macro_head.weight, source.macro_head.weight)
    assert not run.model.value_head.weight.any() and not run.model.value_head.bias.any()
    assert run.anchor.critic_encoder is None
    assert not any(p.requires_grad for p in run.anchor.parameters())
    if mode == "separate":
        actor = run.model.encoder.state_dict()
        critic = run.model.critic_encoder.state_dict()
        torch.testing.assert_close(actor, critic, rtol=0, atol=0)
        assert all(actor[k].data_ptr() != critic[k].data_ptr() for k in actor)
        assert set(run.actor_params).isdisjoint(run.critic_params)
        assert set(run.actor_params + run.critic_params) == set(run.model.parameters())
        assert set(run.optimizer.param_groups[0]["params"]) == set(run.model.parameters())
    batch = RolloutCollector(run.model, [Shard(Stub(0), {0: OBS})], run.recipe.gamma).collect(3)
    trainer.optimize(run, batch)
    run.finish()
    assert run.model.value_head.weight.any() and run.model.value_head.bias.any()
    path = tmp_path / "fresh" / "checkpoint.pt"
    expected_rng = torch.get_rng_state()
    torch.rand(7)
    resumed = launch("resumed", "--resume", path)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.testing.assert_close(resumed.model.state_dict(), run.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.anchor.state_dict(), run.anchor.state_dict(), rtol=0, atol=0)
    if mode == "separate":
        assert all(p in resumed.optimizer.state for p in resumed.critic_params)
    opposite = "shared" if mode == "separate" else "separate"
    with pytest.raises(ValueError, match="critic mode mismatch"):
        TrainingRun("ppo", replace(run.recipe, criticMode=opposite), tmp_path / "bad", resume=path)
    warm = launch("warm", "--init-weights", path)
    for restored in (resumed, warm):
        torch.testing.assert_close(
            restored.model.value_head.state_dict(), run.model.value_head.state_dict()
        )
    assert resumed.optimizer_steps == run.optimizer_steps == 2
    torch.testing.assert_close(resumed.optimizer.state_dict(), run.optimizer.state_dict())
    assert warm.optimizer_steps == 0 and not warm.optimizer.state

    legacy = torch.load(path, map_location="cpu", weights_only=True)
    assert legacy["critic_mode"] == mode
    if mode == "shared":
        del legacy["critic_mode"]
    del legacy["optimizer_steps"]
    legacy["optimizer"]["param_groups"][0]["weight_decay"] = 0.01
    old_path = tmp_path / "legacy.pt"
    torch.save(legacy, old_path)
    migrated = launch("migrated", "--resume", old_path)
    assert migrated.optimizer_steps == 2
    torch.testing.assert_close(migrated.optimizer.state_dict(), run.optimizer.state_dict())


def test_separate_losses_have_disjoint_gradient_paths(tmp_path):
    recipe = replace(starter("ppo"), hiddenDim=8, device="cpu", criticMode="separate", klCoef=0.1)
    run = TrainingRun("ppo", recipe, tmp_path)
    batch = RolloutCollector(run.model, [Shard(Stub(0), {0: OBS})], recipe.gamma).collect(3)
    advantage, returns = ppo.gae(batch, recipe.gaeLambda)
    losses = clipped_objective(
        run.model,
        batch,
        advantage,
        recipe.clip,
        returns=returns,
        reference=reference_probs(run, batch),
    )
    losses["value_loss"].backward()
    assert all(p.grad is None for p in run.actor_params)
    assert run.model.critic_encoder.gru.weight_ih_l0.grad.norm() > 0
    run.optimizer.zero_grad(set_to_none=True)
    (losses["policy_loss"] - 0.01 * losses["entropy"] + 0.1 * losses["kl"]).backward()
    assert all(p.grad is None for p in run.critic_params)
    assert run.model.encoder.gru.weight_ih_l0.grad.norm() > 0


@pytest.mark.parametrize("actor_scale", [0.75, 3.0])
def test_split_clip_isolation_and_exact_adamw_deltas(tmp_path, actor_scale):
    recipe = replace(
        starter("ppo"), hiddenDim=8, device="cpu", criticMode="separate", weightDecay=0.7
    )
    actor_grads = []
    for scale in (0.75, 1e9):
        path = tmp_path / str(scale)
        run = TrainingRun("ppo", recipe, path)
        actor = run.model.macro_head.weight
        critic = run.model.value_head.weight
        groups = {"actor": run.actor_params, "critic": run.critic_params}
        before = {key: [p.detach().clone() for p in params] for key, params in groups.items()}
        loss = actor_scale * actor[0, 0] + scale * critic[0, 0]
        run.update(lambda loss=loss: loss)
        actor_grads.append(actor.grad.clone())
        record = json.loads((path / "report.json").read_text())["metrics"]
        assert record["actor_clip_fraction"] == int(actor_scale > 1)
        assert record["critic_clip_fraction"] == int(scale > 1)
        assert record["grad_clip_fraction"] == int(actor_scale > 1 or scale > 1)
        for key, params in groups.items():
            delta = torch.cat([(p.detach() - old).flatten() for p, old in zip(params, before[key])])
            assert record[key + "_update_norm"] == pytest.approx(delta.norm().item())
    assert actor_grads[0][0, 0].item() == pytest.approx(min(actor_scale, 1))
    assert torch.equal(*actor_grads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_split_cuda_updates_with_an_unused_group(tmp_path):
    recipe = replace(starter("ppo"), hiddenDim=8, device="cuda", criticMode="separate")
    run = TrainingRun("ppo", recipe, tmp_path)
    for active, unused, param in (
        ("actor", "critic", run.model.macro_head.bias),
        ("critic", "actor", run.model.value_head.bias),
    ):
        run.update(lambda param=param: param[0] * 2)
        metrics = json.loads((tmp_path / "report.json").read_text())["metrics"]
        assert metrics[f"{active}_update_norm"] > 0
        assert metrics[f"{active}_clip_fraction"] == 1
        assert metrics[f"{unused}_update_norm"] == metrics[f"grad_norm_{unused}_pre_clip"] == 0


@pytest.mark.parametrize("bad", ["actor", "critic"])
def test_split_clip_nonfinite_rejects_both_groups_before_step(tmp_path, bad):
    recipe = replace(starter("ppo"), hiddenDim=8, device="cpu", criticMode="separate")
    run = TrainingRun("ppo", recipe, tmp_path)
    actor, critic = run.model.macro_head.bias, run.model.value_head.bias
    (actor if bad == "actor" else critic).register_hook(lambda g: g.fill_(float("inf")))
    with patch.object(run.optimizer, "step", wraps=run.optimizer.step) as step:
        with pytest.raises(RuntimeError, match="Non-finite"):
            run.update(lambda: actor[0] + critic[0])
        step.assert_not_called()
    assert run.optimizer_steps == run.step == 0 and not run.optimizer.state


def test_ppo_bc_gate_requires_matching_passing_report(tmp_path):
    bc = tmp_path / "checkpoint.pt"
    recipe = replace(
        starter("ppo"), hiddenDim=8, device="cpu", criticMode="separate", initWeights=str(tmp_path)
    )
    source = Policy(StateEncoder(recipe.blockIds, 8))
    selected = {"checkpoint_step": 42, "val_attack_f1": 0.41}
    save_checkpoint(source, bc, algorithm="bc", step=42, best_gate=selected)
    out = tmp_path / "ppo"
    with pytest.raises(FailedBcGate, match="missing.*bc_health.json"):
        TrainingRun("ppo", recipe, out)
    report = {"checkpointStep": 42, "passed": True, "gatePassed": True, "best_gate": selected}
    path = tmp_path / "bc_health.json"
    for invalid in (
        {},
        dict(report, passed=False),
        dict(report, checks={"val_attack_f1": {"passed": False}}),
        dict(report, checkpointStep=41),
        dict(report, best_gate=dict(selected, val_attack_f1=0.38)),
    ):
        path.write_text(json.dumps(invalid))
        with pytest.raises(FailedBcGate, match="Gate #2"):
            TrainingRun("ppo", recipe, out)
    assert not out.exists()
    path.write_text(json.dumps(report))
    assert TrainingRun("ppo", recipe, out).optimizer_steps == 0


def test_combat_rates_use_current_fighting_frames_without_completions(tmp_path, monkeypatch):
    """未完局按当前战斗帧计伤害，排除非战斗帧和整局均值。"""
    run = TrainingRun("ppo", replace(starter("ppo"), hiddenDim=8, device="cpu"), tmp_path)
    collector = RolloutCollector(
        run.model, [Shard(Stub(0), {0: OBS, 1: OBS})], run.recipe.gamma, sink=run.sink
    )
    receive = collector._receive

    def with_combat(index, actions):
        """四帧中仅两帧处于战斗状态。"""
        rows, _ = receive(index, actions)
        return rows, Telemetry(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 10, 3)

    monkeypatch.setattr(collector, "_receive", with_combat)
    batch = collector.collect(1)
    trainer.optimize(run, batch, 1)
    metrics = json.loads((tmp_path / "updates.jsonl").read_text())["metrics"]
    assert metrics["frames"] == 4 and metrics["fighting_frames"] == 2
    assert metrics["episodes_completed"] == 0
    assert metrics["damage_dealt_per_1k"] == 5000
    assert metrics["damage_taken_per_1k"] == 1500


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
    assert batch.reward.shape == (2, 4)
    loss = grpo.grpo_loss(model, batch, 2, recipe.clip)
    assert batch.metrics["decisions"] == 8 and batch.metrics["frames"] == 16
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
