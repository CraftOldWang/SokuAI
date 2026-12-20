"""One fixed-address PPO forward/backward graph per training run."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, fields
from itertools import chain

import torch
from torch import Tensor

from ml.networks import Policy
from ml.networks.policy import JointLogProbs
from ml.rollout import TransitionBatch
from ml.train.objective import ObjectiveBatch
from ml.train.run import TrainingRun


@dataclass(frozen=True)
class PPOInputs:
    batch: TransitionBatch | ObjectiveBatch
    advantage: Tensor
    returns: Tensor
    stats: tuple[Tensor, Tensor]
    reference: JointLogProbs | None

    def columns(self) -> tuple[Tensor | None, ...]:
        # Only objective inputs are retained, never the rollout or its histories.
        return (
            *(getattr(self.batch, field.name) for field in fields(ObjectiveBatch)),
            self.advantage,
            self.returns,
            *self.stats,
            self.reference.macro if self.reference else None,
            self.reference.delay if self.reference else None,
        )

    def clone(self) -> PPOInputs:
        b = self.batch
        batch = ObjectiveBatch(
            dense=b.dense.clone(),
            tokens=b.tokens.clone(),
            hidden=b.hidden.clone(),
            critic_hidden=b.critic_hidden.clone() if b.critic_hidden is not None else None,
            macro=b.macro.clone(),
            delay=b.delay.clone(),
            log_prob=b.log_prob.clone(),
            macro_mask=b.macro_mask.clone() if b.macro_mask is not None else None,
            delay_mask=b.delay_mask.clone() if b.delay_mask is not None else None,
            reset=b.reset.clone(),
            forced=b.forced.clone(),
        )
        ref = self.reference
        return PPOInputs(
            batch,
            self.advantage.clone(),
            self.returns.clone(),
            (self.stats[0].clone(), self.stats[1].clone()),
            JointLogProbs(ref.macro.clone(), ref.delay.clone()) if ref else None,
        )


type Objective = Callable[[PPOInputs, Tensor], dict[str, Tensor]]


class PPOGraph:
    """Capture lazily on the first full, uninterrupted minibatch."""

    def __init__(self, key: tuple[object, ...], shape: tuple[int, int]):
        self.key = key
        self.shape = shape
        self.graph: torch.cuda.CUDAGraph | None = None
        self.slots: tuple[Tensor | None, ...] = ()
        self.grads: list[tuple[torch.nn.Parameter, Tensor | None]] = []
        self.outputs: dict[str, Tensor] = {}

    @classmethod
    def prepare(cls, run: TrainingRun, shape: tuple[int, int]) -> PPOGraph | None:
        """Check constant arguments and storage once per update, before shuffling."""
        r, model = run.recipe, run.model
        if (
            run.device.type != "cuda"
            or os.getenv("TH123_PPO_CUDA_GRAPH") == "0"
            or torch.is_autocast_enabled()
            or torch.get_float32_matmul_precision() != "highest"
            or shape[0] != r.stepsPerUpdate
        ):
            run.ppo_graph = None
            return None
        state = tuple(chain(model.parameters(), model.buffers()))
        if any(not x.is_cuda or x.dtype != torch.float32 for x in state):
            run.ppo_graph = None
            return None
        key = (
            id(model),
            tuple((id(x), x.data_ptr(), x.requires_grad) for x in state),
            model.encoder.semantics["observeForcedSpan"],
            model.critic_encoder.semantics["observeForcedSpan"] if model.critic_encoder else None,
            r.ampDtype,
            r.clip,
            r.valueCoef,
            r.entropyCoef,
            r.klCoef,
            shape,
            torch.cuda.current_stream(run.device),
        )
        if run.ppo_graph is None or run.ppo_graph.key != key:
            run.ppo_graph = cls(key, shape)
        return run.ppo_graph

    def _capture(
        self,
        model: Policy,
        inputs: PPOInputs,
        reset_cpu: Tensor,
        objective: Objective,
        *,
        overlap: bool,
    ) -> None:
        static = inputs.clone()
        self.slots = static.columns()
        current = torch.cuda.current_stream(inputs.advantage.device)
        side = torch.cuda.Stream(device=inputs.advantage.device)  # type: ignore[no-untyped-call]
        side.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            # Discover unused heads during warmup. AdamW must skip them, including decay.
            params = tuple(p for p in model.parameters() if p.requires_grad)
            warmup = torch.autograd.grad(
                objective(static, reset_cpu)["loss"], params, allow_unused=True
            )
            self.grads = [
                (p, torch.empty_like(p) if grad is not None else None)
                for p, grad in zip(params, warmup, strict=True)
            ]
            del warmup
            for p, grad in self.grads:
                p.grad = grad
            with torch.cuda.graph(
                graph, stream=side, capture_error_mode="thread_local" if overlap else "global"
            ):
                torch._foreach_zero_([g for _, g in self.grads if g is not None])
                parts = objective(static, reset_cpu)
                torch.autograd.backward(parts["loss"])
            # Drop autograd nodes (especially side-stream AccumulateGrad) before Demo CE.
            self.outputs = {name: value.detach() for name, value in parts.items()}
        current.wait_stream(side)
        self.graph = graph

    def try_replay(
        self, run: TrainingRun, inputs: PPOInputs, reset_cpu: Tensor, objective: Objective
    ) -> dict[str, Tensor] | None:
        """Borrow the output scalars until the next replay. None requests eager backward."""
        if (
            inputs.advantage.shape != self.shape
            or (
                run.demo_sampler is not None
                and run.recipe.demoCoef > 0
                and run.actor_diagnostics_due
            )
            or reset_cpu[1:].any()
        ):
            return None
        columns = inputs.columns()
        if any(
            x.device != inputs.advantage.device
            or x.requires_grad
            or (x.is_floating_point() and x.dtype != torch.float32)
            for x in columns
            if x is not None
        ):
            return None
        if self.graph is None:
            with run.ppo_precision():
                self._capture(
                    run.model, inputs, reset_cpu, objective, overlap=run.recipe.asyncRolloutOverlap
                )
        else:
            for dst, src in zip(self.slots, columns, strict=True):
                if dst is None or src is None:
                    if dst is not src:
                        return None
                elif dst.shape != src.shape or dst.dtype != src.dtype:
                    return None
                else:
                    dst.copy_(src)
            # Eager steps clear .grad and allocate unrelated tensors. Restore the
            # exact addresses zeroed and accumulated by the captured backward.
            for p, grad in self.grads:
                p.grad = grad
        assert self.graph is not None
        self.graph.replay()
        return self.outputs.copy()
