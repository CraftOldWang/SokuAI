"""Check the optimized PPO minibatch against the original recurrence and telemetry."""

import os
import subprocess
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor
from tests.helpers.training_fixtures import OBS, Stub

from ml.networks.encoder import StateEncoder, _gru_precision
from ml.rollout import RolloutCollector, Shard, TransitionBatch
from ml.train import objective
from ml.train.ppo.trainer import _lanes, gae
from ml.train.recipes import load_recipe, starter
from ml.train.run import TrainingRun


def legacy_states(encoder, dense, tokens, hidden, reset, forced=None, **_):
    inputs = encoder.project(dense, tokens)
    skip = forced if not encoder.semantics["observeForcedSpan"] else None
    cuts = [0, *(reset[1:].any(1).nonzero().flatten() + 1).tolist(), len(inputs)]
    states = []
    with _gru_precision(inputs.is_cuda):
        for start, end in zip(cuts, cuts[1:]):
            hidden = hidden.masked_fill(reset[start, :, None], 0)
            segment = inputs[start:end]
            if skip is None:
                span, _ = encoder.gru(segment, hidden.unsqueeze(0))
            else:
                paused = skip[start:end, :, None]
                position = (~paused).long().cumsum(0)
                dest = torch.where(paused, len(segment) - paused.long().cumsum(0), position - 1)
                compact = torch.empty_like(segment).scatter_(0, dest.expand_as(segment), segment)
                observed, _ = encoder.gru(compact, hidden.unsqueeze(0))
                span = torch.cat((hidden[None], observed)).gather(0, position.expand_as(segment))
            hidden = span[-1]
            states.append(span)
    return torch.cat(states), hidden


def equal_bytes(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(
        a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("observe_forced", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_full_and_narrowed_minibatches_are_bit_exact(tmp_path, monkeypatch, device, observe_forced):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    recipe = replace(
        starter("ppo"),
        hiddenDim=8,
        device=device,
        criticMode="separate",
        klCoef=0.2,
        recurrentSemantics={"resetOnRound": True, "observeForcedSpan": observe_forced},
    )
    run = TrainingRun("ppo", recipe, tmp_path)
    collector = RolloutCollector(
        run.model, [Shard(Stub(0), dict.fromkeys(range(4), OBS))], recipe.gamma
    )
    batch = collector.collect(5)
    batch.dense.normal_()
    batch.hidden.normal_()
    batch.critic_hidden.normal_()
    batch.reset.zero_()
    batch.reset[1, 3] = batch.reset[3, 0] = True
    batch.forced[::2, 0] = batch.forced[:, 1] = True
    batch.reward[2, 0] += 3
    compare_update(run, batch, [3, 0, 1, 2], monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_u200_fp32_large_embedding_reductions(tmp_path):
    # Set the cuBLAS workspace before CUDA initialization. Repeated embedding
    # indices in the full 128 x 8 minibatch need deterministic backward kernels.
    subprocess.run(
        [sys.executable, __file__, str(tmp_path)],
        check=True,
        env={
            **os.environ,
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONPATH": os.pathsep.join([str(Path.cwd()), str(Path("tests/helpers").resolve())]),
        },
    )


def u200_case(folder):
    torch.use_deterministic_algorithms(True)
    recipe = load_recipe(Path("ml/train/recipes/youmu_ppo_track2_u200.json"))
    run = TrainingRun("ppo", replace(recipe, initWeights=""), folder)
    shape = (128, 8)
    layout = run.model.encoder.layout
    device = run.device
    off = torch.zeros(shape, device=device, dtype=torch.bool)
    reset = off.clone()
    reset[32, 0] = reset[79, 3] = True
    batch = TransitionBatch(
        dense=torch.randn(*shape, layout.dense_dim + layout.capacity, device=device),
        tokens=torch.randint(1, 3, (*shape, layout.token_dim), device=device),
        hidden=torch.randn(8, recipe.hiddenDim, device=device),
        critic_hidden=torch.randn(8, recipe.hiddenDim, device=device),
        reward=torch.randn(shape, device=device),
        duration_frames=torch.ones(shape, device=device, dtype=torch.long),
        discount=torch.full(shape, recipe.gamma, device=device),
        terminated=off,
        truncated=off,
        final_obs=[[None] * 8 for _ in range(128)],
        macro=torch.randint(55, shape, device=device),
        delay=torch.randint(16, shape, device=device),
        log_prob=torch.full(shape, -6.0, device=device),
        value=torch.randn(shape, device=device),
        next_value=torch.randn(shape, device=device),
        macro_mask=torch.ones((*shape, 55), dtype=torch.bool, device=device),
        delay_mask=torch.full((*shape, 55), 65535, device=device),
        reset=reset,
        forced=off,
        valid=~off,
    )
    compare_update(run, batch, [2, 6, 7, 5, 3, 0, 1, 4], pytest.MonkeyPatch())


def compare_update(run, batch, indices, monkeypatch):
    recipe = run.recipe
    advantage, returns = gae(batch, recipe.gaeLambda)
    index = torch.tensor(indices, device=run.device)
    full = replace(
        batch,
        **{
            field: value.index_select(0 if field.endswith("hidden") else 1, index)
            for field, value in vars(batch).items()
            if isinstance(value, Tensor)
        },
        final_obs=[[row[i] for i in indices] for row in batch.final_obs],
    )
    advantage = advantage.index_select(1, index)
    returns = returns.index_select(1, index)
    reference = objective.reference_probs(run, full)
    kwargs = dict(
        returns=returns, reference=reference, entropy_coef=recipe.entropyCoef, kl_coef=recipe.klCoef
    )
    baseline = deepcopy(run.model)
    baseline.encoder.gru.flatten_parameters()
    baseline.critic_encoder.gru.flatten_parameters()
    baseline_optimizer = torch.optim.AdamW(
        baseline.parameters(),
        lr=recipe.learningRate,
        foreach=False,
        weight_decay=recipe.weightDecay,
    )
    baseline_params = (
        tuple(baseline.actor_parameters()),
        tuple(baseline.critic_parameters()),
    )

    for _ in range(2):
        # The old recurrence computed the reset cuts and compaction indices
        # independently in each encoder.
        with monkeypatch.context() as patch:
            patch.setattr(StateEncoder, "sequence_states", legacy_states)
            old = objective.clipped_objective(baseline, full, advantage, recipe.clip, **kwargs)

        with monkeypatch.context() as patch:
            segments = objective.sequence_segments
            calls = []

            def count(*args):
                calls.append(1)
                return segments(*args)

            patch.setattr(objective, "sequence_segments", count)
            new = objective.clipped_objective(
                run.model, _lanes(batch, index), advantage, recipe.clip, diagnostics=False, **kwargs
            )
        assert len(calls) == 1
        assert set(old) - set(new) == {"approx_kl", "clip_fraction"}
        for key in new:
            equal_bytes(old[key], new[key])

        baseline_optimizer.zero_grad(set_to_none=True)
        run.optimizer.zero_grad(set_to_none=True)
        old["loss"].backward()
        new["loss"].backward()
        for p, q in zip(baseline.parameters(), run.model.parameters(), strict=True):
            assert (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                equal_bytes(p.grad, q.grad)

        with torch.no_grad():
            before = [torch.nn.utils.parameters_to_vector(group) for group in baseline_params]
            for group in baseline_params:
                torch.nn.utils.clip_grad_norm_(group, 1.0)
            baseline_optimizer.step()
            expected = [
                snapshot.sub_(torch.nn.utils.parameters_to_vector(group)).norm()
                for snapshot, group in zip(before, baseline_params, strict=True)
            ]
        telemetry = defaultdict(list)
        run._split_step(telemetry)
        for name, value in zip(("actor", "critic"), expected, strict=True):
            equal_bytes(value, telemetry[f"{name}_update_norm"][0])
        for p, q in zip(baseline.parameters(), run.model.parameters(), strict=True):
            equal_bytes(p, q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_optional_adamw_backends_switch_across_checkpoint_resume(tmp_path):
    recipe = replace(starter("ppo"), hiddenDim=8, device="cuda", criticMode="separate")
    resume = None
    for backend, step_device, foreach, fused in (
        ("scalar", "cpu", False, None),
        ("fused", "cuda", False, True),
        ("foreach", "cpu", True, None),
        ("scalar", "cpu", False, None),
    ):
        configured = replace(
            recipe, lookaheadBlockSize=0 if backend == "scalar" else 24, adamwBackend=backend
        )
        out = tmp_path / str(configured.adamwBackend) / str(fused or foreach)
        if resume is not None and backend == "scalar":
            out = tmp_path / "back-to-scalar"
        run = TrainingRun("ppo", configured, out, resume=resume)
        param = next(run.model.parameters())
        group = run.optimizer.param_groups[0]
        assert group["foreach"] is foreach and group["fused"] is fused
        if resume is not None:
            assert run.optimizer.state[param]["step"].device.type == step_device
            assert int(run.optimizer.state[param]["step"]) == run.optimizer_steps
        run.update(lambda: param.square().sum())
        run.save()
        resume = out / "checkpoint.pt"


if __name__ == "__main__":
    u200_case(Path(sys.argv[1]))
