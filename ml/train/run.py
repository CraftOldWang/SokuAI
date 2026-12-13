"""【ml/train/ 训练编排层】管理优化器、冻结参考策略和可续训的更新记录。"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from copy import deepcopy
from math import cos, pi
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import JsonlMetricSink, MetricSink
from ml.networks import Policy, StateEncoder, export_weights, save_checkpoint
from ml.networks.serialization import load_weights, restore_model
from ml.reporting import ReportWriter

from .recipes import Recipe, write_snapshot
from .throttle import idle


class FailedBcGate(ValueError):
    """PPO 初始化时，来源目录中的 BC 就绪报告明确拒绝放行。"""


def initial_checkpoint(recipe: Recipe) -> Path:
    """在分配设备和创建输出目录前检查 PPO 初始权重，目录默认使用正式检查点。"""
    path = Path(recipe.initWeights)
    if recipe.algorithm != "ppo":
        return path
    if path.is_dir():
        path = path / "checkpoint.pt"
    health = path.parent / "bc_health.json"
    if health.is_file() and not recipe.allowFailedBcGate:
        report = json.loads(health.read_text(encoding="utf-8-sig"))
        if report.get("passed") is False or report.get("gatePassed") is False:
            raise FailedBcGate(
                f"PPO init refused: BC Gate #2 failed ({health}). "
                "Use a passing BC checkpoint or --override allowFailedBcGate=true for synthetic tests."
            )
    return path


def resolve_device(recipe: Recipe) -> torch.device:
    """按配方选择设备，显式指定 CUDA 时检查可用性。"""
    if recipe.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recipe.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return torch.device(recipe.device)


def _grad_norm(module: torch.nn.Module, zero: Tensor) -> Tensor:
    """合并模块内有梯度的参数，计算裁剪前的二范数。"""
    norms = [p.grad.norm() for p in module.parameters() if p.grad is not None]
    return torch.stack(norms).norm() if norms else zero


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
        """先核对初始化来源，再创建训练状态或恢复续训进度。"""
        if algorithm != recipe.algorithm:
            raise ValueError("Wrong algorithm")
        initial = initial_checkpoint(recipe) if recipe.initWeights and not resume else None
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
            self.model.parameters(),
            lr=recipe.learningRate,
            foreach=False,
            weight_decay=recipe.weightDecay if recipe.optimizer == "adamw" else 0.0,
        )
        self.step = 0
        self.optimizer_steps = 0
        self.best_f1: dict[str, float] | None = None
        self.best_gate: dict[str, float] | None = None
        self.min_batch_supervised_rows: int | None = None
        self.cosine_steps = recipe.updates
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
                if recipe.optimizer == "adamw":
                    group["weight_decay"] = recipe.weightDecay
            self.step = int(data["step"])
            if "optimizer_steps" in data:
                self.optimizer_steps = int(data["optimizer_steps"])
            else:
                self.optimizer_steps = max(
                    (int(s["step"]) for s in data["optimizer"]["state"].values() if "step" in s),
                    default=0 if recipe.optimizer == "adamw" else self.step * recipe.epochs,
                )
            if resume.parent.resolve() == run_dir.resolve():
                self.best_f1 = data.get("best_f1")
                self.best_gate = data.get("best_gate")
            self.min_batch_supervised_rows = data.get("min_batch_supervised_rows")
            self.cosine_steps = max(data.get("cosine_steps", 0), self.step + recipe.updates)
            self.sequence_cursor = data.get("sequence_cursor")
            torch.set_rng_state(data["rng"])
            if self.device.type == "cuda" and data.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(data["cuda_rng"])
        elif initial:
            source = torch.load(initial, map_location="cpu", weights_only=True)
            restore_model(source, self.model)
            if algorithm == "ppo" and source.get("algorithm") == "bc":
                with torch.no_grad():
                    for parameter in self.model.value_head.parameters():
                        parameter.zero_()
        self.model.encoder.gru.flatten_parameters()
        if recipe.klCoef and algorithm != "bc":
            self.anchor = deepcopy(self.model).eval().requires_grad_(False)
            if resume and data.get("anchor") is not None:
                load_weights(self.anchor, data["anchor"])
            self.anchor.encoder.gru.flatten_parameters()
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
        """每轮用整批数据执行一次优化。"""

        def batches() -> Iterator[tuple[int, dict[str, Tensor]]]:
            """把单批损失转换为带权重的训练记录。"""
            result = objective()
            yield 1, result if isinstance(result, dict) else {"loss": result, "policy_loss": result}

        return self.update_batches(
            batches, epochs=epochs, rollout=rollout, evaluate=evaluate, skip_step=skip_step
        )

    def update_batches(
        self,
        batches: Callable[[], Iterator[tuple[int, dict[str, Tensor]]]],
        *,
        epochs: int,
        rollout: dict[str, float] | None = None,
        evaluate: Callable[[], dict[str, float]] | None = None,
        skip_step: bool = False,
    ) -> float:
        """每小批更新一次，损失按样本数加权，梯度统计按实际优化步平均。"""
        if epochs < 1:
            raise ValueError("Expected at least one epoch")
        started = perf_counter()
        if self.recipe.algorithm == "bc":
            # 每次更新使用一个学习率，续训时按检查点中的总步数恢复余弦相位。
            phase = min(self.step / self.cosine_steps, 1.0)
            lr = self.recipe.learningRate * (1 + cos(pi * phase)) / 2
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.sink.observe("train.learning_rate", lr)
        self.model.train()
        totals: dict[str, Tensor] = {}
        samples = 0
        gradients: dict[str, list[Tensor]] = defaultdict(list)
        modules = {
            "encoder": self.model.encoder,
            "macro": self.model.macro_head,
            "delay": self.model.delay_head,
            "value": self.model.value_head,
        }
        with self.timer.record():
            for _ in range(0 if skip_step else epochs):
                for count, parts in batches():
                    self.optimizer.zero_grad(set_to_none=True)
                    torch.autograd.backward(parts["loss"])
                    if self.recipe.algorithm == "ppo":
                        zero = parts["loss"].new_zeros(())
                        for name, module in modules.items():
                            gradients["grad_norm_" + name].append(_grad_norm(module, zero))
                    norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    if gradients:
                        gradients["grad_norm_pre_clip"].append(norm)
                    self.optimizer.step()
                    self.optimizer_steps += 1
                    samples += count
                    for key, value in parts.items():
                        totals[key] = totals.get(key, 0) + value.detach() * count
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
        metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
        training = {key: float(value / max(samples, 1)) for key, value in totals.items()}
        training["optimizer_steps"] = self.optimizer_steps
        if gradients:
            norms = {key: torch.stack(values) for key, values in gradients.items()}
            training.update({key: float(values.mean()) for key, values in norms.items()})
            pre_clip = norms["grad_norm_pre_clip"]
            training["grad_norm_pre_clip_max"] = float(pre_clip.max())
            training["grad_clip_fraction"] = float((pre_clip > 1).float().mean())
        metrics.update(training)
        metrics["train_cuda_ms"] = sum(self.timer.flush(synchronize=True))
        metrics["train_ms"] = (perf_counter() - started) * 1000
        for key in (*training, "train_cuda_ms", "train_ms"):
            self.sink.observe("train." + key.removeprefix("train_"), metrics[key])
        # 两个日志使用同一指标名。总吞吐按采集和优化用时合计，排除存档和冷却。
        if rollout and "frames" in rollout:
            elapsed_ms = metrics["rollout_ms"] + metrics["train_ms"]
            metrics["train.total_fps"] = 1000 * metrics["frames"] / max(elapsed_ms, 1e-6)
            self.sink.observe("train.total_fps", metrics["train.total_fps"])
            metrics["train.cuda_ms"] = metrics["train_cuda_ms"]
            metrics["rollout.fps"] = metrics["fps"]
            metrics["rollout.worker_imbalance_ratio"] = metrics["worker_imbalance_ratio"]
            for key in ("advance_ms", "p1_plan_ms", "opp_plan_ms", "opp_infer_ms"):
                metrics["worker." + key] = metrics[key]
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

    @property
    def best_validation(self) -> dict[str, float] | None:
        """优先使用通过全部检查的策略，缺少合格策略时保留最高 F1 供检查。"""
        return self.best_gate or self.best_f1

    def save(self) -> None:
        """有验证结果的 BC 单独保存最新续训状态，避免覆盖正式策略。"""
        folder = self.writer.run_dir
        best = self.best_validation
        save_checkpoint(
            self.model,
            folder / ("last.pt" if best else "checkpoint.pt"),
            step=self.step,
            optimizer_steps=self.optimizer_steps,
            best_score=best["val_attack_f1"] if best else float("-inf"),
            best_validation=best,
            best_f1=self.best_f1,
            best_gate=self.best_gate,
            min_batch_supervised_rows=self.min_batch_supervised_rows,
            cosine_steps=self.cosine_steps,
            sequence_cursor=self.sequence_cursor,
            algorithm=self.recipe.algorithm,
            optimizer_name=self.recipe.optimizer,
            optimizer=self.optimizer.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            anchor=self.anchor.state_dict() if self.anchor is not None else None,
        )
        if best:
            if self.best_f1 and self.best_f1["checkpoint_step"] == self.step:
                _publish(folder / "last.pt", folder / "best_f1.pt")
            if best["checkpoint_step"] != self.step:
                return
            if self.best_gate:
                _publish(folder / "last.pt", folder / "best_gate.pt")
            selected = folder / ("best_gate.pt" if self.best_gate else "best_f1.pt")
            _publish(selected, folder / "checkpoint.pt")
            _publish(selected, folder / "best.pt")
        temp = folder / "actor.json.tmp"
        export_weights(self.model, temp)
        temp.replace(folder / "actor.json")
        if best:
            _publish(folder / "actor.json", folder / "best_actor.json")

    def finish(self) -> Policy:
        """保存最后一次更新。"""
        if not self.step:
            raise ValueError("Expected at least one training update")
        if self.step % self.recipe.saveEvery:
            self.save()
        return self.model


def _publish(source: Path, target: Path) -> None:
    """用完整副本原子替换目标，让已发布的权重独立于后续训练。"""
    temp = target.with_suffix(target.suffix + ".tmp")
    copyfile(source, temp)
    temp.replace(target)
