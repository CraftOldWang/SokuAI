"""【ml/train/ 训练编排层】管理优化器、冻结参考策略和可续训的更新记录。"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import JsonlMetricSink, MetricSink
from ml.networks import Policy, StateEncoder, export_weights, load_checkpoint, save_checkpoint
from ml.networks.serialization import load_weights, restore_model
from ml.reporting import ReportWriter

from .recipes import Recipe, write_snapshot
from .throttle import idle


def resolve_device(recipe: Recipe) -> torch.device:
    """按配方选择设备，显式指定 CUDA 时检查可用性。"""
    if recipe.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recipe.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return torch.device(recipe.device)


class TrainingRun:
    """一次更新可复用同一批样本多轮，优化器和参考策略贯穿全程。"""

    def __init__(
        self,
        algorithm: str,
        recipe: Recipe,
        run_dir: Path,
        model: Policy | None = None,
        sink: MetricSink | None = None,
        timer: CudaEventTimer | None = None,
        *,
        resume: Path | None = None,
    ):
        if algorithm != recipe.algorithm:
            raise ValueError("Wrong algorithm")
        self.recipe = recipe
        self.device = resolve_device(recipe)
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
        self.model.to(self.device)
        self.sink = sink or JsonlMetricSink(run_dir / "metrics.jsonl")
        self.timer = timer or CudaEventTimer(enabled=self.device.type == "cuda")
        self.writer = ReportWriter(run_dir, algorithm)
        optimizer = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[recipe.optimizer]
        self.optimizer: torch.optim.Optimizer = optimizer(
            self.model.parameters(), lr=recipe.learningRate, foreach=False
        )
        self.step = 0
        self.sequence_cursor: tuple[int, int, Tensor] | None = None
        self.anchor: Policy | None = None
        self.anchor_hidden: Tensor | None = None
        if resume:
            data = torch.load(resume, map_location="cpu", weights_only=True)
            if data.get("algorithm") != algorithm or data.get("optimizer_name") != recipe.optimizer:
                raise ValueError("Resume algorithm or optimizer mismatch")
            restore_model(data, self.model)
            self.optimizer.load_state_dict(data["optimizer"])
            for group in self.optimizer.param_groups:
                group["lr"] = recipe.learningRate
            self.step = int(data["step"])
            self.sequence_cursor = data.get("sequence_cursor")
            torch.set_rng_state(data["rng"])
            if self.device.type == "cuda" and data.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(data["cuda_rng"])
        elif recipe.initWeights:
            load_checkpoint(Path(recipe.initWeights), self.model)
        if recipe.klCoef and algorithm != "bc":
            self.anchor = deepcopy(self.model).eval().requires_grad_(False)
            if resume and data.get("anchor") is not None:
                load_weights(self.anchor, data["anchor"])
        write_snapshot(recipe, run_dir)

    def update(
        self,
        objective: Callable[[], Tensor | dict[str, Tensor]],
        *,
        epochs: int = 1,
        rollout: dict[str, float] | None = None,
        evaluate: Callable[[], dict[str, float]] | None = None,
        skip_step: bool = False,
    ) -> float:
        """记录各轮均值和整批耗时，更新编号只在该批全部完成后递增。"""
        if epochs < 1:
            raise ValueError("Expected at least one epoch")
        started = perf_counter()
        self.model.train()
        totals: dict[str, Tensor] = {}
        with self.timer.record():
            for _ in range(0 if skip_step else epochs):
                self.optimizer.zero_grad(set_to_none=True)
                result = objective()
                parts = (
                    result if isinstance(result, dict) else {"loss": result, "policy_loss": result}
                )
                torch.autograd.backward(parts["loss"])
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0, error_if_nonfinite=True
                )
                self.optimizer.step()
                for key, value in parts.items():
                    totals[key] = totals.get(key, 0) + value.detach()
        self.step += 1
        metrics = dict.fromkeys(
            (
                "value_loss",
                "entropy",
                "kl",
                "win_rate",
                "mean_reward",
                "fps",
                "rollout_ms",
                "worker_sim_ms",
            ),
            0.0,
        )
        if skip_step:
            totals = dict.fromkeys(("loss", "policy_loss"), torch.zeros((), device=self.device))
        metrics.update(rollout or {})
        metrics.update({key: float(value / epochs) for key, value in totals.items()})
        metrics["train_cuda_ms"] = sum(self.timer.flush(synchronize=True))
        metrics["train_ms"] = (perf_counter() - started) * 1000
        for key in (*totals, "train_cuda_ms", "train_ms"):
            self.sink.observe("train." + key.removeprefix("train_"), metrics[key])
        if evaluate is not None:
            for key, score in evaluate().items():
                metrics[key] = score
                self.sink.observe("train." + key, score)
        self.sink.increment("train.updates")
        self.writer.write(self.step, metrics)
        self.sink.flush()
        if self.step % self.recipe.saveEvery == 0:
            self.save()
        idle(self.recipe.quietCooldownMs / 1000, self.device)
        return metrics["loss"]

    def save(self) -> None:
        """检查点包含优化器、随机状态和冻结锚点，推理端只读取精简权重。"""
        folder = self.writer.run_dir
        save_checkpoint(
            self.model,
            folder / "checkpoint.pt",
            step=self.step,
            sequence_cursor=self.sequence_cursor,
            algorithm=self.recipe.algorithm,
            optimizer_name=self.recipe.optimizer,
            optimizer=self.optimizer.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            anchor=self.anchor.state_dict() if self.anchor is not None else None,
        )
        temp = folder / "actor.json.tmp"
        export_weights(self.model, temp)
        temp.replace(folder / "actor.json")

    def finish(self) -> Policy:
        """保存最后一次更新。"""
        if not self.step:
            raise ValueError("Expected at least one training update")
        if self.step % self.recipe.saveEvery:
            self.save()
        return self.model
