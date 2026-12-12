"""【ml/train/ 训练编排层】
统一处理配方快照、策略初始化、优化器更新和检查点保存。
各算法传入计算损失的函数，每次更新的指标由报告层写给看板。
"""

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
    """管理一次训练的模型、优化器和步数，统一三个算法的记录与收尾流程。"""

    def __init__(
        self,
        algorithm: str,
        recipe: Recipe,
        run_dir: Path,
        model: Policy | None,
        sink: MetricSink | None,
        timer: CudaEventTimer | None,
    ):
        """核对算法后自动写出 recipe.snapshot.json，设置随机种子并检查模型布局、循环规则和隐藏宽度。"""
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
        optimizer = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[recipe.optimizer]
        self.optimizer: torch.optim.Optimizer = optimizer(
            self.model.parameters(), lr=recipe.learningRate, foreach=False
        )
        self.step = 0

    def update(self, objective: Callable[[], Tensor]) -> float:
        """调用 objective 计算标量损失并反向传播，将梯度范数裁到 1 后更新参数，记录并交回本步损失值。"""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with self.timer.record():
            loss = objective()
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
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
        """至少更新一次后才能保存 checkpoint.pt，随后等待剩余 GPU 计时事件并交回训练好的策略。"""
        if not self.step:
            raise ValueError("Expected at least one training update")
        save_checkpoint(self.model, self.writer.run_dir / "checkpoint.pt")
        for duration in self.timer.flush(synchronize=True):
            self.sink.observe("train.cuda_ms", duration)
        self.sink.flush()
        return self.model
