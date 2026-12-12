from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import JsonlMetricSink, MetricSink
from ml.networks import Policy, StateEncoder, save_checkpoint
from ml.reporting import ReportWriter

from .recipes import Recipe, write_snapshot


class TrainingRun:
    def __init__(
        self,
        algorithm: str,
        recipe: Recipe,
        run_dir: Path,
        model: Policy | None,
        sink: MetricSink | None,
        timer: CudaEventTimer | None,
    ):
        if algorithm != recipe.algorithm:
            raise ValueError("Wrong algorithm")
        write_snapshot(recipe, run_dir)
        torch.manual_seed(recipe.seed)
        self.model = model or Policy(
            StateEncoder(recipe.blockIds, recipe.hiddenDim, recipe.recurrentSemantics)
        )
        enc = self.model.encoder
        if (
            enc.layout.block_ids != recipe.blockIds
            or enc.semantics != recipe.recurrentSemantics
            or enc.hidden_dim != recipe.hiddenDim
        ):
            raise ValueError("Policy is incompatible with recipe")
        self.device = enc.embedding.weight.device
        self.sink = sink or JsonlMetricSink(run_dir / "metrics.jsonl")
        self.timer = timer or CudaEventTimer(enabled=self.device.type == "cuda")
        self.writer = ReportWriter(run_dir, algorithm)
        self.recipe = recipe
        self.step = 0

    def update(self, objective: Callable[[], Tensor]) -> float:
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        with self.timer.record():
            loss = objective()
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            # Plain SGD keeps the optimizer stateless across checkpoint loads.
            with torch.no_grad():
                for param in self.model.parameters():
                    if param.grad is not None:
                        param.add_(param.grad, alpha=-self.recipe.learningRate)
        self.step += 1
        value = float(loss.detach())
        self.sink.observe("train.loss", value)
        self.sink.increment("train.updates")
        for duration in self.timer.poll_ready():
            self.sink.observe("train.cuda_ms", duration)
        self.writer.write(self.step, {"loss": value})
        self.sink.flush()
        return value

    def finish(self) -> Policy:
        if not self.step:
            raise ValueError("Expected at least one training update")
        save_checkpoint(self.model, self.writer.run_dir / "checkpoint.pt")
        for duration in self.timer.flush(synchronize=True):
            self.sink.observe("train.cuda_ms", duration)
        self.sink.flush()
        return self.model
