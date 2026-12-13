"""Measure CUDA AdamW backends on one real U200 PPO minibatch.

Run from the repository root with OMP_NUM_THREADS=2:
    python -m ml.train.ppo.qualify_adamw
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from ml.networks.policy import JointLogProbs
from ml.rollout import TransitionBatch
from ml.train.objective import ObjectiveBatch, clipped_objective, reference_probs
from ml.train.online import train_online
from ml.train.recipes import Recipe, load_recipe
from ml.train.recipes.schema import AdamWBackend
from ml.train.run import TrainingRun, _grad_norm

from . import trainer

BACKENDS: tuple[AdamWBackend, ...] = ("scalar", "foreach", "fused")


class Captured(Exception):
    """End the online run after collecting its first update."""


def capture(
    run: TrainingRun,
) -> tuple[ObjectiveBatch, Tensor, Tensor, tuple[Tensor, Tensor], JointLogProbs]:
    batches: list[TransitionBatch] = []

    def collect(_: TrainingRun, batch: TransitionBatch, **kwargs: float) -> None:
        batches.append(batch)
        raise Captured

    with patch.object(trainer, "optimize", collect):
        try:
            train_online(run, 0)
        except Captured:
            pass

    (batch,) = batches
    r = run.recipe
    advantage, returns = trainer.gae(batch, r.gaeLambda, r.gaeMode)
    stats = torch.std_mean(advantage, correction=0)
    ref = reference_probs(run, batch)
    assert ref is not None
    index = torch.randperm(advantage.size(1))[: r.minibatchSize // len(advantage)].to(run.device)
    return (
        trainer._lanes(batch, index),
        advantage.index_select(1, index),
        returns.index_select(1, index),
        stats,
        JointLogProbs(ref.macro.index_select(1, index), ref.delay.index_select(1, index)),
    )


def difference(a: Tensor, b: Tensor) -> tuple[float, int]:
    a = a.reshape(-1).contiguous()
    b = b.reshape(-1).contiguous()
    return float((a - b).abs().max()), int((a.view(torch.uint8) != b.view(torch.uint8)).sum())


@torch.no_grad()
def vectors(run: TrainingRun) -> tuple[Tensor, Tensor]:
    return (
        torch.nn.utils.parameters_to_vector(run.actor_params),
        torch.nn.utils.parameters_to_vector(run.critic_params),
    )


def make_run(recipe: Recipe, base: Path, folder: Path, resumed: bool) -> TrainingRun:
    if resumed:
        return TrainingRun("ppo", recipe, folder, resume=base)
    return TrainingRun("ppo", replace(recipe, initWeights=str(base)), folder)


def measure(
    recipe: Recipe,
    base: Path,
    folder: Path,
    backend: AdamWBackend,
    resumed: bool,
    data: tuple[ObjectiveBatch, Tensor, Tensor, tuple[Tensor, Tensor], JointLogProbs],
    warmup: int,
    samples: int,
) -> tuple[dict[str, float | int | bool], tuple[Tensor, Tensor], Tensor]:
    recipe = replace(recipe, lookaheadBlockSize=24, adamwBackend=backend)
    run = make_run(recipe, base, folder, resumed)
    batch, advantage, returns, stats, reference = data
    run.model.train()

    def forward() -> Tensor:
        return clipped_objective(
            run.model,
            batch,
            advantage,
            recipe.clip,
            returns=returns,
            adv_stats=stats,
            reference=reference,
            value_coef=recipe.valueCoef,
            entropy_coef=recipe.entropyCoef,
            kl_coef=recipe.klCoef,
            diagnostics=False,
        )["loss"]

    def step() -> Iterator[tuple[str, Tensor]]:
        loss = forward()
        run.optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        zero = loss.new_zeros(())
        for module in (
            run.model.encoder,
            run.model.macro_head,
            run.model.delay_head,
            run.model.value_head,
        ):
            _grad_norm(module, zero)
        telemetry: dict[str, list[Tensor]] = defaultdict(list)
        run._split_step(telemetry)
        for name in ("actor", "critic"):
            yield name, telemetry[f"{name}_update_norm"][0]

    for _ in range(warmup):
        list(step())

    whole, opt = CudaEventTimer(), CudaEventTimer()
    optimizer_step = run.optimizer.step

    def timed_step() -> None:
        with opt.record():
            optimizer_step()

    torch.cuda.synchronize()
    started = perf_counter()
    with patch.object(run.optimizer, "step", timed_step):
        for _ in range(samples):
            with whole.record():
                list(step())
    torch.cuda.synchronize()
    wall_ms = (perf_counter() - started) * 1000 / samples

    before = vectors(run)
    actual = dict(step())
    after = vectors(run)
    exact = all(
        difference(actual[name], a.sub(b).norm())[1] == 0
        for name, a, b in zip(("actor", "critic"), before, after, strict=True)
    )
    nonfinite = sum(
        int((~p.grad.isfinite()).sum()) for p in run.model.parameters() if p.grad is not None
    )
    with torch.no_grad():
        encoded, _ = run.model.encoder.sequence(
            batch.dense, batch.tokens, batch.hidden, batch.reset, batch.forced
        )
        policy = run.model.joint(encoded, batch.macro_mask, batch.delay_mask)
        ratio = policy.selected(batch.macro, batch.delay) - batch.log_prob

    # Write and restore the candidate through the same checkpoint machinery as PPO.
    # Save into the scratch folder so no training checkpoint is overwritten.
    run.save()
    restored = make_run(recipe, folder / "checkpoint.pt", folder / "restored", True)
    expected_state = run.optimizer.state_dict()
    resumed_state = restored.optimizer.state_dict()
    state_equal = expected_state["param_groups"] == resumed_state["param_groups"] and all(
        torch.equal(value, resumed_state["state"][param][key])
        for param, fields in expected_state["state"].items()
        for key, value in fields.items()
    )
    compatibility = state_equal and all(
        difference(a, b)[1] == 0 for a, b in zip(after, vectors(restored), strict=True)
    )
    return (
        {
            "step_wall_ms": wall_ms,
            "step_cuda_ms": median(whole.flush(synchronize=True)),
            "optimizer_cuda_ms": median(opt.flush(synchronize=True)),
            "nonfinite_grad_values": nonfinite,
            "exact_update_norm": exact,
            "checkpoint_roundtrip": compatibility,
        },
        after,
        ratio,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe", type=Path, default=Path("ml/train/recipes/youmu_ppo_track2_u200.json")
    )
    parser.add_argument(
        "--resume", type=Path, default=Path("output/track2/runs/youmu_ppo_t2_p1/u100/checkpoint.pt")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("output/track2/bench/infra_opt/adamw.json")
    )
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    recipe = load_recipe(args.recipe)
    if not torch.cuda.is_available() or recipe.criticMode != "separate":
        parser.error("Expected CUDA and a separate critic PPO recipe")
    if args.warmup < 0 or args.samples < 1:
        parser.error("Expected nonnegative warmup and positive sample count")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    with TemporaryDirectory(dir=args.out.parent) as work:
        root = Path(work)
        data = capture(make_run(recipe, args.resume, root / "capture", True))
        for resumed in (False, True):
            mode = "resumed" if resumed else "fresh"
            row = {}
            base_params = base_ratio = None
            for backend in BACKENDS:
                metrics, params, ratio = measure(
                    recipe,
                    args.resume,
                    root / f"{mode}-{backend}",
                    backend,
                    resumed,
                    data,
                    args.warmup,
                    args.samples,
                )
                if base_params is None or base_ratio is None:
                    base_params, base_ratio = params, ratio
                diffs = [difference(a, b) for a, b in zip(params, base_params, strict=True)]
                metrics["max_abs_param_diff"] = max(diff for diff, _ in diffs)
                metrics["differing_param_bytes"] = sum(count for _, count in diffs)
                metrics["log_ratio_delta_p99"] = float((ratio - base_ratio).abs().quantile(0.99))
                metrics["qualified"] = bool(
                    metrics["max_abs_param_diff"] <= 1e-4
                    and metrics["log_ratio_delta_p99"] <= 1e-4
                    and metrics["nonfinite_grad_values"] == 0
                    and metrics["exact_update_norm"]
                    and metrics["checkpoint_roundtrip"]
                )
                row[backend] = metrics
                print(mode, backend, metrics, flush=True)
            results[mode] = row
    args.out.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "warmup": args.warmup,
                "samples": args.samples,
                "minibatch_shape": list(data[0].log_prob.shape),
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
