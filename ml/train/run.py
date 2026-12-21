"""【ml/train/ 训练编排层】管理优化器、冻结参考策略和可续训的更新记录。"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from math import cos, pi
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import JsonlMetricSink, MetricSink
from ml.atomic import atomic_output
from ml.datasets.demo_windows import DemoSampler
from ml.networks import Policy, StateEncoder, create_layout, export_weights, save_checkpoint
from ml.networks.serialization import load_weights, restore_model
from ml.reporting import ReportWriter

from .curricula.balanced import LookaheadState, QuotaCurriculumState
from .recipes import Recipe, write_snapshot
from .throttle import idle

if TYPE_CHECKING:
    from .ppo.graph import PPOGraph

DEMO_GRAD_INTERVAL = 20


class BackwardDone(NamedTuple):
    """该小批已写入参数梯度，只需统计、裁剪和更新。"""

    parts: dict[str, Tensor]


class FailedBcGate(ValueError):
    """PPO 初始化时缺少与 BC 检查点一致的合格报告。"""


def initial_checkpoint(recipe: Recipe) -> Path:
    """目录形式的 PPO 初始化来源默认使用正式检查点。"""
    path = Path(recipe.initWeights)
    return path / "checkpoint.pt" if recipe.algorithm == "ppo" and path.is_dir() else path


def _initial_weights(recipe: Recipe) -> dict[str, Any]:
    """先拦截明确失败的报告，再与正式 BC 权重的选优记录核对。"""
    path = initial_checkpoint(recipe)
    health = path.parent / "bc_health.json"
    gate = recipe.algorithm == "ppo" and not recipe.allowFailedBcGate
    report = None
    if gate and health.is_file():
        try:
            report = json.loads(health.read_text(encoding="utf-8-sig"))
        except (ValueError, OSError) as error:
            raise FailedBcGate(f"Invalid BC Gate #2 report: {health}") from error
        if not isinstance(report, dict):
            raise FailedBcGate(f"Invalid BC Gate #2 report: {health}")
        checks = report.get("checks", {})
        if (
            report.get("passed", report.get("gatePassed")) is not True
            or report.get("gatePassed", True) is not True
            or not isinstance(checks, dict)
            or any(not isinstance(c, dict) or c.get("passed") is not True for c in checks.values())
        ):
            raise FailedBcGate(
                f"PPO init refused: BC Gate #2 failed ({health}). "
                "Use a passing BC checkpoint or --override allowFailedBcGate=true for synthetic tests."
            )
    source: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    if gate and source.get("algorithm") == "bc":
        if report is None:
            raise FailedBcGate(f"PPO init refused: missing BC Gate #2 report {health}")
        step = source.get("step")
        selected = source.get("best_gate") or source.get("best_validation")
        winner = report.get("best_gate")
        if (
            type(step) is not int
            or type(report.get("checkpointStep")) is not int
            or report["checkpointStep"] != step
            or (selected is not None and winner != selected)
            or (
                winner is not None
                and (not isinstance(winner, dict) or winner.get("checkpoint_step") != step)
            )
        ):
            raise FailedBcGate(f"BC Gate #2 report {health} does not match checkpoint {path}")
    return source


def resolve_device(recipe: Recipe) -> torch.device:
    """按配方选择设备，显式指定 CUDA 时检查可用性。"""
    if recipe.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if recipe.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return torch.device(recipe.device)


def _grad_norm(module: torch.nn.Module, zero: Tensor) -> Tensor:
    """合并模块内有梯度的参数，计算裁剪前的二范数。"""
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    return torch.stack(torch._foreach_norm(grads)).norm() if grads else zero


def _actor_grad_metrics(model: Policy, parts: dict[str, Tensor]) -> dict[str, Tensor]:
    """Measure unscaled loss gradients before clipping without writing parameter .grad."""
    params = tuple(p for p in model.actor_parameters() if p.requires_grad)

    def vector(loss: Tensor) -> Tensor:
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        # Keep parameter offsets identical even for heads unused by one objective.
        return torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params, grads, strict=True)
            ]
        )

    ppo = vector(parts["policy_loss"])
    demo = vector(parts["demo_loss"])
    kl = parts["kl"]
    ppo_norm, demo_norm = ppo.norm(), demo.norm()
    scale = ppo_norm * demo_norm
    cosine = ppo.dot(demo) / torch.where(scale > 0, scale, 1.0)
    return {
        "actor_ppo_grad_norm": ppo_norm,
        "actor_demo_grad_norm": demo_norm,
        "actor_kl_grad_norm": vector(kl).norm() if kl.requires_grad else kl.new_zeros(()),
        "actor_ppo_demo_grad_cos": cosine.clamp(-1, 1),
    }


class ParameterUpdate:
    """Reuse flat buffers for the same parameter-order subtraction and norm."""

    def __init__(self, parameters: tuple[torch.nn.Parameter, ...]):
        self.views = tuple(p.detach().view(-1) for p in parameters)
        self.before = self.views[0].new_empty(sum(p.numel() for p in self.views))
        self.after = torch.empty_like(self.before)

    def snapshot(self) -> None:
        torch.cat(self.views, out=self.before)

    def norm(self) -> Tensor:
        torch.cat(self.views, out=self.after)
        self.before.sub_(self.after)
        norm: Tensor = self.before.norm()
        return norm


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
        initial = _initial_weights(recipe) if recipe.initWeights and not resume else None
        self.recipe = recipe
        self.device = resolve_device(recipe)
        torch.manual_seed(recipe.seed)
        self.model = model or Policy(
            StateEncoder(
                recipe.blockIds,
                recipe.hiddenDim,
                recipe.recurrentSemantics,
                omit_projectile_owner_emb=recipe.omitProjectileOwnerEmb,
            ),
            critic_mode=recipe.criticMode,
            char_id=recipe.charId,
            macro_mode=recipe.macroMode,
        )
        enc = self.model.encoder
        if (
            (model is not None and enc.layout != create_layout(recipe.blockIds))
            or enc.omit_projectile_owner_emb != recipe.omitProjectileOwnerEmb
            or enc.semantics != recipe.recurrentSemantics
            or enc.hidden_dim != recipe.hiddenDim
            or self.model.critic_mode != recipe.criticMode
            or (self.model.char_id, self.model.macro_mode) != (recipe.charId, recipe.macroMode)
        ):
            raise ValueError("Policy is incompatible with recipe")
        if resume:
            data = torch.load(resume, map_location="cpu", weights_only=True)
            if data.get("algorithm") != algorithm or data.get("optimizer_name") != recipe.optimizer:
                raise ValueError("Resume algorithm or optimizer mismatch")
            restore_model(data, self.model)
        elif initial is not None:
            restore_model(
                initial,
                self.model,
                initialize_critic=algorithm == "ppo" and initial.get("algorithm") == "bc",
            )
        if (resume or initial is not None) and self.model.obs_delay_frames != recipe.obsDelayFrames:
            raise ValueError("Checkpoint obsDelayFrames mismatch")
        self.model.obs_delay_frames = recipe.obsDelayFrames
        self.model.basic_hold_cadence = recipe.basicHoldCadence
        if (resume or initial is not None) and self.model.hold_cadence != recipe.holdCadence:
            raise ValueError("Checkpoint holdCadence mismatch")
        self.model.hold_cadence = recipe.holdCadence
        self.model.to(self.device)
        self.model.encoder.gru.flatten_parameters()
        if self.model.critic_encoder is not None:
            if recipe.optimizer != "adamw":
                raise ValueError("Separate critic requires AdamW")
            self.model.critic_encoder.gru.flatten_parameters()
            self.actor_params = tuple(p for p in self.model.actor_parameters() if p.requires_grad)
            self.critic_params = tuple(p for p in self.model.critic_parameters() if p.requires_grad)
            actor_ids = {id(p) for p in self.actor_params}
            critic_ids = {id(p) for p in self.critic_params}
            assert not actor_ids & critic_ids
            assert actor_ids | critic_ids == {
                id(p) for p in self.model.parameters() if p.requires_grad
            }
            self.actor_update = ParameterUpdate(self.actor_params)
            self.critic_update = ParameterUpdate(self.critic_params)
        self.sink = sink or JsonlMetricSink(run_dir / "metrics.jsonl")
        self.timer = timer or CudaEventTimer(enabled=self.device.type == "cuda")
        self.writer = ReportWriter(run_dir, algorithm)
        backend = recipe.adamwBackend
        if backend != "scalar" and (
            algorithm != "ppo"
            or recipe.optimizer != "adamw"
            or self.device.type != "cuda"
            or recipe.lookaheadBlockSize < 1
        ):
            raise ValueError("CUDA AdamW backends require PPO with lookahead enabled")
        foreach = backend == "foreach"
        fused = True if backend == "fused" else None
        self.optimizer: torch.optim.Optimizer
        if recipe.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=recipe.learningRate,
                foreach=foreach,
                fused=fused,
                weight_decay=recipe.weightDecay,
            )
        else:
            self.optimizer = torch.optim.SGD(
                self.model.parameters(), lr=recipe.learningRate, foreach=False, weight_decay=0.0
            )
        self.rollout_rng: Tensor | None = None
        self.update_finished = 0.0
        self.step = 0
        self.optimizer_steps = 0
        self.ppo_graph: PPOGraph | None = None
        self.best_f1: dict[str, float] | None = None
        self.best_loss: dict[str, float] | None = None
        self.best_gate: dict[str, float] | None = None
        self.min_batch_supervised_rows: int | None = None
        self.cosine_steps = recipe.updates
        self.sequence_cursor: tuple[int, int, Tensor] | None = None
        self.lookahead_state: LookaheadState | None = None
        self.quota_state: QuotaCurriculumState | None = None
        self.league_state: dict[str, Any] | None = None
        self.anchor: Policy | None = None
        self.anchor_hidden: Tensor | None = None
        self.demo_sampler: DemoSampler | None = None
        if algorithm == "ppo" and recipe.demoCoef > 0:
            self.demo_sampler = DemoSampler(
                Path(recipe.demoPath),
                block_ids=enc.layout.block_ids,
                batch_size=recipe.demoBatchSize,
                chunk_length=recipe.stepsPerUpdate,
                device=self.device,
                seed=recipe.demoSeed,
                pool_weights=recipe.demoPoolWeights,
                obs_delay_frames=recipe.obsDelayFrames,
                basic_hold_cadence=recipe.basicHoldCadence,
                burn_in_steps=recipe.demoBurnInSteps,
            )
            if resume and "demo_sampler" in data:
                self.demo_sampler.load_state_dict(data["demo_sampler"])
        if resume:
            optimizer_state = data["optimizer"]
            # Match the checkpoint's grouping before loading Adam moments by position.
            if recipe.criticMode == "separate" and len(optimizer_state["param_groups"]) == 2:
                self._split_critic_group()
            if recipe.optimizer == "adamw":
                # torch.load mapped the step counters to CPU. The requested
                # flags tell AdamW where they belong when it restores them.
                for group in optimizer_state["param_groups"]:
                    group.update(foreach=foreach, fused=fused)
            self.optimizer.load_state_dict(optimizer_state)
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
                self.best_loss = data.get("best_loss")
                self.best_gate = data.get("best_gate")
            self.min_batch_supervised_rows = data.get("min_batch_supervised_rows")
            self.cosine_steps = max(data.get("cosine_steps", 0), self.step + recipe.updates)
            self.sequence_cursor = data.get("sequence_cursor")
            if recipe.lookaheadBlockSize:
                self.lookahead_state = data.get("lookahead")
            self.rollout_rng = data.get("rollout_rng")
            self.quota_state = data.get("snapshot_quota")
            self.league_state = data.get("league_state")
            if self.league_state is not None and not recipe.leagueMembers:
                raise ValueError("Expected leagueMembers for league resume")
            if self.quota_state is not None and bool(recipe.lookaheadBlockSize) != bool(
                data.get("lookahead")
            ):
                raise ValueError("Snapshot quota lookahead mode mismatch on resume")
            torch.set_rng_state(data["rng"])
            if self.device.type == "cuda" and data.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(data["cuda_rng"])
        if recipe.criticLr is not None and recipe.criticMode == "separate":
            if len(self.optimizer.param_groups) == 1:
                self._split_critic_group()
            self.optimizer.param_groups[1]["lr"] = recipe.criticLr
        if recipe.klCoef and algorithm != "bc":
            # KL 只需策略侧；跳过独立估值编码器的复制和存档。
            critic = self.model.critic_encoder
            memo = {id(critic): None} if critic is not None else {}
            self.anchor = deepcopy(self.model, memo).eval().requires_grad_(False)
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

    @property
    def actor_diagnostics_due(self) -> bool:
        return (self.optimizer_steps + 1) % DEMO_GRAD_INTERVAL == 0

    def ppo_precision(self) -> AbstractContextManager[object]:
        if self.device.type == "cuda" and self.recipe.ampDtype == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
        return nullcontext()

    def update_batches(
        self,
        batches: Callable[[], Iterator[tuple[int, dict[str, Tensor] | BackwardDone]]],
        *,
        epochs: int,
        rollout: dict[str, float] | None = None,
        evaluate: Callable[[], dict[str, float]] | None = None,
        skip_step: bool = False,
        update_started: float | None = None,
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
                for count, result in batches():
                    if isinstance(result, BackwardDone):
                        parts = result.parts
                    else:
                        parts = result
                        self.optimizer.zero_grad(set_to_none=True)
                        if "demo_loss" in parts and self.actor_diagnostics_due:
                            for key, metric in _actor_grad_metrics(self.model, parts).items():
                                gradients[key].append(metric)
                        with self.ppo_precision():
                            torch.autograd.backward(parts["loss"])
                    if self.recipe.algorithm == "ppo":
                        zero = parts["loss"].new_zeros(())
                        for name, module in modules.items():
                            gradients["grad_norm_" + name].append(_grad_norm(module, zero))
                    if self.model.critic_encoder is not None:
                        self._split_step(gradients)
                    else:
                        norm = torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 1.0, error_if_nonfinite=True
                        )
                        if gradients:
                            gradients["grad_norm_pre_clip"].append(norm)
                            gradients["grad_clip_fraction"].append((norm > 1).float())
                        self.optimizer.step()
                    self.optimizer_steps += 1
                    samples += count
                    for key in parts:
                        totals[key] = totals.get(key, 0) + parts[key].detach() * count
                    # Release eager AccumulateGrad nodes before the iterator can
                    # start a first capture on a different CUDA stream.
                    del parts, result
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
        summaries = {key: value / max(samples, 1) for key, value in totals.items()}
        if gradients:
            norms = {key: torch.stack(values) for key, values in gradients.items()}
            summaries.update({key: values.mean() for key, values in norms.items()})
            summaries["grad_norm_pre_clip_max"] = norms["grad_norm_pre_clip"].max()
        # 全部损失、裁剪和步长统计每次更新只传回一次。
        values_cpu = torch.stack(list(summaries.values())).tolist()
        training: dict[str, float] = dict(zip(summaries, values_cpu, strict=True))
        training["optimizer_steps"] = self.optimizer_steps
        metrics.update(training)
        metrics["train_cuda_ms"] = sum(self.timer.flush(synchronize=True))
        metrics["train_ms"] = (perf_counter() - started) * 1000
        for key in (*training, "train_cuda_ms", "train_ms"):
            self.sink.observe("train." + key.removeprefix("train_"), metrics[key])
        # 两个日志使用同一指标名。总吞吐按采集和优化用时合计，排除存档和冷却。
        overlap = self.recipe.asyncRolloutOverlap
        if rollout and "frames" in rollout:
            elapsed_ms = metrics["rollout_ms"] + metrics["train_ms"]
            metrics["train.total_fps"] = 1000 * metrics["frames"] / max(elapsed_ms, 1e-6)
            if not overlap:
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
        if update_started is not None:
            self.update_finished = perf_counter()
            metrics["update_wall_ms"] = (self.update_finished - update_started) * 1000
            self.sink.observe("train.update_wall_ms", metrics["update_wall_ms"])
            if rollout and "frames" in rollout:
                fps = 1000 * metrics["frames"] / max(metrics["update_wall_ms"], 1e-6)
                metrics["end_to_end_fps"] = fps
                if overlap:
                    metrics["fps"] = metrics["train.total_fps"] = fps
                    self.sink.observe("train.total_fps", fps)
        self.sink.increment("train.updates")
        self.writer.write(self.step, metrics)
        self.sink.flush()
        if self.step % self.recipe.saveEvery == 0:
            self.save()
        idle(self.recipe.quietCooldownMs / 1000, self.device)
        return metrics["loss"]

    def _split_critic_group(self) -> None:
        """仅独立学习率需要拆分参数组，保留按参数绑定的 Adam 状态。"""
        self.optimizer.param_groups[0]["params"] = list(self.actor_params)
        self.optimizer.add_param_group({"params": list(self.critic_params)})

    def _split_step(self, gradients: dict[str, list[Tensor]]) -> None:
        """两组独立裁剪，一起检查有限性，再用同一个 AdamW 更新。"""
        # 整组无梯度时 PyTorch 返回 CPU 标量 0，仍需和另一组放在同一设备。
        actor = torch.nn.utils.clip_grad_norm_(self.actor_params, 1.0).to(self.device)
        limit = self.recipe.criticMaxGradNorm
        critic = torch.nn.utils.clip_grad_norm_(self.critic_params, limit).to(self.device)
        if not torch.isfinite(torch.stack((actor, critic))).all():
            raise RuntimeError("Non-finite actor or critic gradient norm")
        gradients["grad_norm_actor_pre_clip"].append(actor)
        gradients["grad_norm_critic_pre_clip"].append(critic)
        gradients["grad_norm_pre_clip"].append(torch.hypot(actor, critic))
        gradients["actor_clip_fraction"].append((actor > 1).float())
        gradients["critic_clip_fraction"].append((critic > limit).float())
        gradients["grad_clip_fraction"].append(((actor > 1) | (critic > limit)).float())
        self.actor_update.snapshot()
        self.critic_update.snapshot()
        self.optimizer.step()
        gradients["actor_update_norm"].append(self.actor_update.norm())
        gradients["critic_update_norm"].append(self.critic_update.norm())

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
            **({"best_loss": self.best_loss} if self.best_loss is not None else {}),
            best_gate=self.best_gate,
            min_batch_supervised_rows=self.min_batch_supervised_rows,
            cosine_steps=self.cosine_steps,
            sequence_cursor=self.sequence_cursor,
            **({"lookahead": self.lookahead_state} if self.lookahead_state is not None else {}),
            **({"snapshot_quota": self.quota_state} if self.quota_state is not None else {}),
            **({"league_state": self.league_state} if self.league_state is not None else {}),
            **({"demo_sampler": self.demo_sampler.state_dict()} if self.demo_sampler else {}),
            algorithm=self.recipe.algorithm,
            opponent_planner_mode=self.recipe.opponentPlannerMode,
            youmu_planner_mode=self.recipe.youmuPlannerMode,
            optimizer_name=self.recipe.optimizer,
            optimizer=self.optimizer.state_dict(),
            **({"rollout_rng": self.rollout_rng} if self.rollout_rng is not None else {}),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            anchor=self.anchor.state_dict() if self.anchor is not None else None,
        )
        publish_model(folder, self.model, self.step, self.best_loss, self.best_f1, self.best_gate)

    def finish(self) -> Policy:
        """保存最后一次更新。"""
        if not self.step:
            raise ValueError("Expected at least one training update")
        if self.step % self.recipe.saveEvery:
            self.save()
        return self.model


def publish_model(
    folder: Path,
    model: Policy,
    step: int,
    best_loss: dict[str, float] | None,
    best_f1: dict[str, float] | None,
    best_gate: dict[str, float] | None,
) -> None:
    """从已保存的更新发布策略。重复执行时不改动续训检查点。"""
    best = best_gate or best_f1
    if best_loss and best_loss["checkpoint_step"] == step:
        latest = folder / ("last.pt" if best else "checkpoint.pt")
        _publish(latest, folder / "best_loss.pt")
    if best:
        if best_f1 and best_f1["checkpoint_step"] == step:
            _publish(folder / "last.pt", folder / "best_f1.pt")
        if best["checkpoint_step"] != step:
            return
        if best_gate:
            _publish(folder / "last.pt", folder / "best_gate.pt")
        selected = folder / ("best_gate.pt" if best_gate else "best_f1.pt")
        _publish(selected, folder / "checkpoint.pt")
        _publish(selected, folder / "best.pt")
    publish_actor(folder, model, best is not None)


def publish_actor(folder: Path, model: Policy, selected: bool) -> None:
    with atomic_output(folder / "actor.json") as temp:
        export_weights(model, temp)
    if selected:
        _publish(folder / "actor.json", folder / "best_actor.json")


def _publish(source: Path, target: Path) -> None:
    """用完整副本原子替换目标，让已发布的权重独立于后续训练。"""
    with atomic_output(target) as temp:
        copyfile(source, temp)
