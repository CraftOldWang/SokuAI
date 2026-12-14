"""Compare complete PPO steps, including the gradients that AdamW receives."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import pytest
import torch
from torch import Tensor

from ml.networks import Policy, StateEncoder
from ml.networks.policy import DELAYS, MACROS
from ml.rollout import TransitionBatch
from ml.train.objective import clipped_objective, reference_probs
from ml.train.ppo import trainer
from ml.train.ppo.graph import PPOGraph, PPOInputs
from ml.train.recipes import load_recipe, starter
from ml.train.run import TrainingRun, _grad_norm
from tests.helpers.training_fixtures import write_demo_dataset

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
SWITCH = "TH123_PPO_CUDA_GRAPH"
pytestmark = pytest.mark.filterwarnings("error")


def _batch(run: TrainingRun, lanes: int = 3, steps: int = 6) -> TransitionBatch:
    device = run.device
    enc = run.model.encoder
    layout = enc.layout
    shape = (steps, lanes)

    def rand(*dims: int) -> Tensor:
        return torch.randn(*shape, *dims, device=device)

    def ids(n: int, *dims: int) -> Tensor:
        return torch.randint(n, (*shape, *dims), device=device)

    macro, delay = ids(MACROS), ids(DELAYS)
    allowed = rand(MACROS) > -1
    allowed.scatter_(-1, macro[..., None], True)
    bits = ids(1 << DELAYS, MACROS) | 1
    bits.scatter_(-1, macro[..., None], (1 << DELAYS) - 1)
    reset = torch.zeros(shape, dtype=torch.bool, device=device)
    return TransitionBatch(
        reward=rand() * 0.3,
        duration_frames=ids(5) + 1,
        discount=torch.full(shape, 0.97, device=device),
        terminated=reset.clone(),
        truncated=reset.clone(),
        final_obs=[],
        dense=rand(layout.dense_dim + layout.capacity),
        tokens=ids(3, layout.token_dim),
        hidden=torch.randn_like(enc.initial(lanes)),
        critic_hidden=torch.randn_like(enc.initial(lanes)) if run.model.critic_encoder else None,
        macro=macro,
        delay=delay,
        log_prob=rand() * 0.2 - 5,
        value=rand() * 0.1,
        next_value=rand() * 0.1,
        macro_mask=allowed,
        delay_mask=bits,
        reset=reset,
        forced=rand() > 0.6,
        valid=torch.ones_like(reset),
    )


def _metrics(run: TrainingRun) -> dict[str, float]:
    lines = (run.writer.run_dir / "updates.jsonl").read_text().splitlines()
    metrics: dict[str, float] = json.loads(lines[-1])["metrics"]
    return {key: v for key, v in metrics.items() if not key.endswith("_ms")}


@CUDA
def test_full_size_zero_cut_backward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SWITCH, "1")
    torch.manual_seed(221)
    recipe = load_recipe(Path("ml/train/recipes/youmu_ppo_route2_v2_p2.json"))
    model = Policy(
        StateEncoder(recipe.blockIds, recipe.hiddenDim, recipe.recurrentSemantics),
        critic_mode="separate",
        aux_heads={"unused": torch.nn.Linear(recipe.hiddenDim, 2)},
    )
    run = TrainingRun("ppo", replace(recipe, demoCoef=0.0, demoPath=""), tmp_path, model)
    graph = PPOGraph.prepare(run, (128, 8))
    assert graph is not None

    def objective(data: PPOInputs, cuts: Tensor) -> dict[str, Tensor]:
        return clipped_objective(
            model,
            data.batch,
            data.advantage,
            recipe.clip,
            returns=data.returns,
            adv_stats=data.stats,
            reference=data.reference,
            value_coef=recipe.valueCoef,
            entropy_coef=recipe.entropyCoef,
            kl_coef=recipe.klCoef,
            diagnostics=False,
            reset_cpu=cuts,
        )

    def snapshot(parts: dict[str, Tensor]) -> tuple[dict[str, Tensor], list[Tensor | None]]:
        return (
            {k: v.detach().clone() for k, v in parts.items()},
            [p.grad.clone() if p.grad is not None else None for p in model.parameters()],
        )

    for reset_first in (False, True):
        batch = _batch(run, lanes=8, steps=128)
        batch.reset[0, ::2] = reset_first
        cuts = batch.reset.cpu()
        adv, returns = trainer.gae(batch, recipe.gaeLambda)
        inputs = PPOInputs(
            batch,
            adv,
            returns,
            torch.std_mean(adv, correction=0),
            reference_probs(run, batch, reset_cpu=cuts),
        )
        actual = graph.try_replay(run, inputs, cuts, objective)
        assert actual is not None
        result = snapshot(actual)
        assert all(p.grad is None for p in model.aux_heads.parameters())
        for _ in range(2):
            run.optimizer.zero_grad(set_to_none=True)
            parts = objective(inputs, cuts)
            torch.autograd.backward(parts["loss"])
            torch.testing.assert_close(result, snapshot(parts), rtol=0, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["shared", "separate"])
def test_mixed_adamw_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: Literal["cuda", "cpu"],
    mode: Literal["shared", "separate"],
) -> None:
    recipe = replace(
        starter("ppo"),
        hiddenDim=32,
        device=device,
        stepsPerUpdate=6,
        minibatchSize=18,
        epochs=1,
        klCoef=0.018,
        criticMode=mode,
        criticLr=0.00045 if mode == "separate" else None,
        demoPath=str(write_demo_dataset(tmp_path / "demo")),
        demoCoef=0.15,
        demoBatchSize=3,
    )
    eager = TrainingRun("ppo", recipe, tmp_path / "eager")
    candidate = TrainingRun("ppo", recipe, tmp_path / "candidate")
    samplers = eager.demo_sampler, candidate.demo_sampler
    eager.optimizer_steps = candidate.optimizer_steps = 16
    assert isinstance(candidate.optimizer, torch.optim.AdamW)
    pre_clip: list[Tensor | None] = []
    clip = torch.nn.utils.clip_grad_norm_
    replay = torch.cuda.CUDAGraph.replay
    replays: list[torch.cuda.CUDAGraph] = []

    def measure(params: Iterable[Tensor], *args: Any, **kwargs: Any) -> Tensor:
        group = tuple(params)
        pre_clip.extend(p.grad.clone() if p.grad is not None else None for p in group)
        return clip(group, *args, **kwargs)

    def track(graph: torch.cuda.CUDAGraph) -> None:
        replays.append(graph)
        replay(graph)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", measure)
    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", track)
    addresses = []
    for i, expected_replay in enumerate((True, False, True, False, True, True)):
        batch = _batch(eager)
        if i == 1:
            batch.reset[3, 1] = True
        if i == 2:
            batch.reset[0, ::2] = True
        eager.demo_sampler, candidate.demo_sampler = samplers if i >= 3 else (None, None)
        monkeypatch.setenv(SWITCH, "0")
        pre_clip.clear()
        count = len(replays)
        trainer.optimize(eager, batch)
        expected = pre_clip.copy()
        assert len(replays) == count and eager.ppo_graph is None
        monkeypatch.delenv(SWITCH)
        pre_clip.clear()
        trainer.optimize(candidate, batch)
        hit = device == "cuda" and expected_replay
        assert len(replays) == count + int(hit)
        if hit:
            assert replays[-1] is replays[0]
            addresses.append(
                [p.grad.data_ptr() for p in candidate.model.parameters() if p.grad is not None]
            )
            assert addresses[-1] == addresses[0]
        assert len(pre_clip) == len(list(candidate.model.parameters()))
        torch.testing.assert_close(pre_clip, expected, rtol=0, atol=1e-5)
        actual = _metrics(candidate)
        assert ("actor_ppo_grad_norm" in actual) == (i == 3)
        assert ("demo_loss" in actual) == (i >= 3)
        assert actual == pytest.approx(_metrics(eager), rel=0, abs=1e-5)
        torch.testing.assert_close(
            candidate.model.state_dict(), eager.model.state_dict(), rtol=0, atol=1e-5
        )
        torch.testing.assert_close(
            candidate.optimizer.state_dict(), eager.optimizer.state_dict(), rtol=0, atol=1e-5
        )
    if device == "cpu":
        assert candidate.ppo_graph is None


@CUDA
def test_first_capture_after_eager_and_uneven_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = replace(
        starter("ppo"),
        device="cuda",
        hiddenDim=16,
        stepsPerUpdate=6,
        epochs=1,
        minibatchSize=12,
        demoPath=str(write_demo_dataset(tmp_path / "demo")),
        demoCoef=0.1,
        demoBatchSize=2,
    )
    run = TrainingRun("ppo", recipe, tmp_path / "run")
    monkeypatch.setenv(SWITCH, "1")
    batch = _batch(run, lanes=5)
    # First full minibatch takes the periodic diagnostic, second captures, last is short.
    run.optimizer_steps = 19
    trainer.optimize(run, batch)
    assert run.ppo_graph and run.ppo_graph.graph and run.optimizer_steps == 22
    first = run.ppo_graph
    assert any(p.grad is not grad for p, grad in first.grads)
    assert "actor_ppo_grad_norm" in _metrics(run)
    run.recipe = replace(recipe, entropyCoef=0.02)
    trainer.optimize(run, batch)
    assert run.ppo_graph is not first and run.ppo_graph is not None
    trainer.optimize(run, _batch(run, steps=4))
    assert run.ppo_graph is None
    trainer.optimize(run, batch)
    assert run.ppo_graph and run.ppo_graph.graph
    monkeypatch.setenv(SWITCH, "0")
    trainer.optimize(run, batch)
    assert run.ppo_graph is None


@pytest.mark.parametrize("device", DEVICES)
def test_foreach_module_norms(device: str) -> None:
    torch.manual_seed(221)
    model = Policy(StateEncoder(starter("ppo").blockIds, 256), critic_mode="separate").to(device)
    zero = torch.zeros((), device=device)
    for module in (model.encoder, model.macro_head, model.delay_head, model.value_head):
        assert _grad_norm(module, zero) is zero
        for p in module.parameters():
            p.grad = torch.randn_like(p)
        for _ in range(2):
            stock = torch.stack([p.grad.norm() for p in module.parameters() if p.grad is not None])
            assert torch.equal(_grad_norm(module, zero), stock.norm())
            next(module.parameters()).grad = None
