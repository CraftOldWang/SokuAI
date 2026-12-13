"""Check independent critic settings, including legacy and tuned AdamW checkpoints."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun


def test_critic_recipe_settings():
    raw = json.loads(Path("ml/train/recipes/youmu_ppo_v1.json").read_text())
    for key in ("criticLr", "criticMaxGradNorm"):
        with pytest.raises(ValueError, match=key):
            parse_recipe(dict(raw, **{key: 0.1}))
        for value in (False, "1", -1, 0, float("inf"), float("nan")):
            with pytest.raises(ValueError, match=key):
                parse_recipe(dict(raw, criticMode="separate", **{key: value}))
    raw["criticMode"] = "separate"
    assert parse_recipe(raw) == parse_recipe(dict(raw, criticLr=None, criticMaxGradNorm=1.0))
    with pytest.raises(ValueError, match="criticLr"):
        parse_recipe(dict(raw, criticLr=1.1))
    with pytest.raises(ValueError, match="criticMaxGradNorm"):
        parse_recipe(dict(raw, criticMaxGradNorm=None))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_fused_critic_clip_and_lr_across_resume(tmp_path):
    recipe = replace(
        starter("ppo"),
        hiddenDim=8,
        device="cuda",
        criticMode="separate",
        adamwBackend="fused",
        lookaheadBlockSize=24,
        weightDecay=0,
    )
    resume = None
    moments = []
    for index, lr in enumerate((None, 0.00015, 0.0001, None)):
        limit = 2.0 if index else 1.0
        current = replace(recipe, criticMaxGradNorm=limit, criticLr=lr)
        out = tmp_path / str(index)
        run = TrainingRun("ppo", current, out, resume=resume)
        groups = run.optimizer.param_groups
        assert groups[0]["lr"] == recipe.learningRate
        assert all(group["fused"] for group in groups)
        if index:
            assert groups[1]["lr"] == (lr or recipe.learningRate)
            assert set(groups[0]["params"]) == set(run.actor_params)
            assert set(groups[1]["params"]) == set(run.critic_params)
        else:
            assert len(groups) == 1
        actor, critic = run.model.macro_head.bias, run.model.value_head.bias
        if index:
            for param, moment in zip((actor, critic), moments, strict=True):
                torch.testing.assert_close(run.optimizer.state[param]["exp_avg"], moment)
        run.update(lambda: 0.5 * actor[0] + 1.5 * critic[0])
        metrics = json.loads((out / "report.json").read_text())["metrics"]
        assert metrics["actor_clip_fraction"] == 0
        for key in ("critic_clip_fraction", "grad_clip_fraction"):
            assert metrics[key] == float(1.5 > limit)
        assert critic.grad[0].item() == pytest.approx(min(limit, 1.5), abs=1e-6)
        moments = [run.optimizer.state[p]["exp_avg"].clone() for p in (actor, critic)]
        run.save()
        resume = out / "checkpoint.pt"
