"""Exercise the demo option through PPO optimization, telemetry and resume."""

import json
import math
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from training_fixtures import OBS, Stub, write_demo_dataset

from ml.rollout import RolloutCollector, Shard
from ml.train.objective import clipped_objective, demo_objective, reference_probs
from ml.train.ppo import trainer
from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun


DEMO_METRICS = {
    "demo_loss",
    "demo_macro_ce",
    "demo_delay_ce",
    "demo_macro_acc",
    "demo_macro_rows",
    "demo_delay_rows",
}


def assert_exact(actual, expected):
    """Compare tensor bytes and the scalar parts of optimizer and model state."""
    if isinstance(expected, Tensor):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert torch.equal(
            actual.reshape(-1).contiguous().view(torch.uint8),
            expected.reshape(-1).contiguous().view(torch.uint8),
        )
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_exact(actual[key], value)
    elif isinstance(expected, (tuple, list)):
        for left, right in zip(actual, expected, strict=True):
            assert_exact(left, right)
    else:
        assert actual == expected


def rollout(run):
    with RolloutCollector(
        run.model, [Shard(Stub(i), {i: OBS}) for i in range(3)], run.recipe.gamma
    ) as collector:
        return collector.collect(run.recipe.stepsPerUpdate)


def last_update(path):
    return json.loads((path / "updates.jsonl").read_text().splitlines()[-1])["metrics"]


def test_zero_demo_coef_is_bit_exact_against_ppo_only_update(tmp_path):
    recipe = replace(
        starter("ppo"),
        hiddenDim=8,
        device="cpu",
        criticMode="separate",
        minibatchSize=2,
        stepsPerUpdate=2,
        epochs=2,
        klCoef=0.02,
    )
    baseline = TrainingRun("ppo", recipe, tmp_path / "baseline")
    init_rng = torch.get_rng_state().clone()
    path = tmp_path / "disabled"
    run = TrainingRun("ppo", replace(recipe, demoPath=str(tmp_path / "absent")), path)
    assert run.demo_sampler is None
    assert_exact(torch.get_rng_state(), init_rng)

    batch = rollout(baseline)
    rng_start = torch.get_rng_state().clone()
    advantage, returns = trainer.gae(batch, recipe.gaeLambda, recipe.gaeMode)
    adv_stats = torch.std_mean(advantage, correction=0)
    reference = reference_probs(baseline, batch)
    assert reference is not None

    def ppo_only():
        for index in torch.randperm(advantage.size(1)).split(1):
            yield (
                advantage.size(0),
                clipped_objective(
                    baseline.model,
                    trainer._lanes(batch, index),
                    advantage.index_select(1, index),
                    recipe.clip,
                    returns=returns.index_select(1, index),
                    adv_stats=adv_stats,
                    reference=type(reference)(
                        reference.macro.index_select(1, index),
                        reference.delay.index_select(1, index),
                    ),
                    value_coef=recipe.valueCoef,
                    entropy_coef=recipe.entropyCoef,
                    kl_coef=recipe.klCoef,
                    diagnostics=False,
                ),
            )

    baseline.update_batches(ppo_only, epochs=recipe.epochs)
    rng_after = torch.get_rng_state().clone()
    torch.set_rng_state(rng_start)
    with patch.object(trainer, "demo_objective") as demo:
        trainer.optimize(run, batch)
    demo.assert_not_called()
    assert_exact(run.model.state_dict(), baseline.model.state_dict())
    assert_exact(run.optimizer.state_dict(), baseline.optimizer.state_dict())
    assert_exact(run.anchor_hidden, baseline.anchor_hidden)
    assert_exact(torch.get_rng_state(), rng_after)
    assert not (DEMO_METRICS & last_update(path).keys())
    run.save()
    assert "demo_sampler" not in torch.load(path / "checkpoint.pt", weights_only=True)


def test_active_demo_ppo_step_lowers_demo_loss_and_records_metrics(tmp_path):
    recipe = replace(
        starter("ppo"),
        hiddenDim=8,
        device="cpu",
        criticMode="separate",
        stepsPerUpdate=4,
        epochs=1,
        minibatchSize=12,
        entropyCoef=0.0,
        valueCoef=0.0,
        weightDecay=0.0,
        demoCoef=0.02,
        demoPath=str(tmp_path / "demo"),
        demoBatchSize=3,
        demoDelayWeight=0.6,
    )
    write_demo_dataset(tmp_path / "demo", block_ids=recipe.blockIds)
    path = tmp_path / "run"
    run = TrainingRun("ppo", recipe, path)
    sampler = run.demo_sampler
    assert sampler is not None
    state = sampler.state_dict()
    demo = sampler.sample()
    sampler.load_state_dict(state)
    batch = rollout(run)
    for targets in (batch.reward, batch.value, batch.next_value):
        targets.zero_()

    with torch.no_grad():
        before = demo_objective(run.model, demo, recipe.demoDelayWeight)
        critic = [parameter.clone() for parameter in run.model.critic_parameters()]
    trainer.optimize(run, batch)
    assert run.optimizer_steps == 1
    with torch.no_grad():
        after = demo_objective(run.model, demo, recipe.demoDelayWeight)
    assert after["demo_loss"] < before["demo_loss"]
    assert_exact(list(run.model.critic_parameters()), critic)

    logged = last_update(path)
    assert DEMO_METRICS <= logged.keys()
    assert logged["demo_macro_rows"] > 0 and logged["demo_delay_rows"] > 0
    assert logged["loss"] == pytest.approx(recipe.demoCoef * before["demo_loss"].item())
    for name, value in before.items():
        assert logged[name] == pytest.approx(value.item())


def test_demo_draws_per_minibatch_and_resumes_checkpoint_rng(tmp_path):
    recipe = replace(
        starter("ppo"),
        hiddenDim=8,
        device="cpu",
        criticMode="separate",
        minibatchSize=4,
        stepsPerUpdate=4,
        epochs=2,
        demoCoef=0.02,
        demoPath=str(tmp_path / "demo"),
        demoBatchSize=3,
    )
    write_demo_dataset(
        tmp_path / "demo",
        block_ids=recipe.blockIds,
        windows=[(0, 4, ("high_damage",)), (4, 3, ("crossup_recovery",))],
        supervise=(0, 1, 1, 1, 0, 1, 1),
    )
    path, resumed_path = tmp_path / "first", tmp_path / "resumed"
    run = TrainingRun("ppo", recipe, path)
    sampler = run.demo_sampler
    assert sampler is not None
    batch = rollout(run)
    with patch.object(sampler, "sample", wraps=sampler.sample) as sample:
        trainer.optimize(run, batch)
    assert sample.call_count == run.optimizer_steps == 6
    run.save()
    checkpoint = path / "checkpoint.pt"
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["demo_sampler"] == sampler.state_dict()

    trainer.optimize(run, batch)
    expected_rng = torch.get_rng_state().clone()
    expected_sampler_state = sampler.state_dict()
    expected_draw = sampler.sample()
    continued = last_update(path)

    resumed = TrainingRun("ppo", recipe, resumed_path, resume=checkpoint)
    restored = resumed.demo_sampler
    assert restored is not None
    assert restored.state_dict() == saved["demo_sampler"]
    trainer.optimize(resumed, batch)
    assert_exact(torch.get_rng_state(), expected_rng)
    assert restored.state_dict() == expected_sampler_state
    assert_exact(vars(restored.sample()), vars(expected_draw))
    assert_exact(resumed.model.state_dict(), run.model.state_dict())
    assert_exact(resumed.optimizer.state_dict(), run.optimizer.state_dict())
    resumed_update = last_update(resumed_path)
    assert resumed.optimizer_steps == run.optimizer_steps == 12
    for name in (*sorted(DEMO_METRICS), "loss", "policy_loss", "value_loss"):
        assert math.isfinite(continued[name]) and resumed_update[name] == continued[name]


def test_demo_recipe_defaults_validation_and_overrides():
    raw = json.loads(json.dumps(asdict(starter("ppo"))))
    for key in list(raw):
        if key.startswith("demo"):
            del raw[key]
    defaults = parse_recipe(raw)
    assert defaults.demoPath == "" and defaults.demoCoef == 0.0
    assert defaults.demoBatchSize == 32 and defaults.demoDelayWeight == 1.0
    assert defaults.demoSeed == 221 and defaults.demoPoolWeights is None
    active = parse_recipe(
        dict(raw, demoPath="demos", demoCoef=0.02, demoPoolWeights={"limit100": 2})
    )
    assert active.demoCoef == 0.02 and active.demoPoolWeights == {"limit100": 2}
    for options, error in (
        ({"demoCoef": 0.02}, "demoPath"),
        ({"demoCoef": 0.02, "demoPath": "demos", "algorithm": "grpo"}, "PPO"),
        ({"demoCoef": -0.1}, "demoCoef"),
        ({"demoBatchSize": 0}, "demoBatchSize"),
        ({"demoDelayWeight": float("inf")}, "demoDelayWeight"),
        ({"demoSeed": True}, "demoSeed"),
        ({"demoPoolWeights": {"unknown": 2}}, "demoPoolWeights"),
        ({"demoPoolWeights": {"limit100": -1}}, "demoPoolWeights"),
    ):
        with pytest.raises(ValueError, match=error):
            parse_recipe(dict(raw, **options))
