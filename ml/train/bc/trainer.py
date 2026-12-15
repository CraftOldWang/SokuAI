"""按均衡窗口训练行为克隆，按完整录像验证宏动作和延迟。"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

from contracts import load_action_contract
from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.datasets import BCDataset
from ml.networks import Policy, load_checkpoint
from ml.networks.policy import allow_primary_attempts
from ml.train.recipes import Recipe
from ml.train.run import TrainingRun

from .health import evaluate_health, write_health, write_report

_MACRO_NAMES = load_action_contract().macroNames
_FIRST_ATTACK = _MACRO_NAMES.index("A")
_LAST_ATTACK = _MACRO_NAMES.index("ACTIVATE_TOP_CARD")


@dataclass
class _Evaluation:
    """保留可跨窗口聚合的损失分子、分母，以及验证预测。"""

    macro_nll: Tensor
    macro_weight: Tensor
    delay_nll: Tensor
    delay_weight: Tensor
    macro_prediction: Tensor
    delay_prediction: Tensor
    hidden: Tensor
    cycle_nll: Tensor
    cycle_count: Tensor
    cycle_prediction: Tensor | None

    def losses(self, delay_loss_weight: float, cycle_loss_weight: float = 1.0) -> dict[str, Tensor]:
        """分别归一化宏动作与多选延迟，再合并训练目标。"""
        macro_loss = self.macro_nll / self.macro_weight.clamp_min(1e-30)
        delay_loss = self.delay_nll / self.delay_weight.clamp_min(1e-30)
        losses = {
            "loss": macro_loss + delay_loss_weight * delay_loss,
            "policy_loss": macro_loss,
            "multi_delay_loss": delay_loss,
        }
        if self.cycle_prediction is not None:
            cycle_loss = self.cycle_nll / self.cycle_count.clamp_min(1)
            losses["cycle_loss"] = cycle_loss
            losses["loss"] = losses["loss"] + cycle_loss_weight * cycle_loss
        return losses


def _evaluate(
    model: Policy,
    batch: BCDataset,
    hidden: Tensor | None = None,
    recipe: Recipe | None = None,
    unmask_primary: bool = False,
) -> _Evaluation:
    """展开循环网络，只在监督行计算标签损失。"""
    if hidden is None:
        hidden = model.encoder.initial(len(batch))
    assert batch.episode_start is not None
    features, state = model.encoder.sequence(
        batch.dense.transpose(0, 1),
        batch.tokens.transpose(0, 1),
        hidden,
        batch.episode_start.T,
        batch.forced_rows.T,
    )
    valid = batch.supervised
    macro = batch.macro[valid]
    macro_mask = batch.macro_mask[valid] if batch.macro_mask is not None else None
    if macro_mask is not None and (unmask_primary or (recipe and recipe.unmaskPrimary)):
        macro_mask = allow_primary_attempts(macro_mask)
    out = model.heads(
        features.transpose(0, 1)[valid],
        state,
        macro,
        macro_mask,
        batch.delay_mask[valid] if batch.delay_mask is not None else None,
    )
    weight = batch.weights[valid]
    if recipe is not None:
        if recipe.classWeights:
            weight = weight * weight.new_tensor(recipe.classWeights)[macro]
        if recipe.waitWeight != 1:
            weight = weight * torch.where(macro == 0, recipe.waitWeight, 1.0)
    multi = (~out.delay_logits.isneginf()).sum(-1) > 1
    macro_nll = (cross_entropy(out.macro_logits, macro, reduction="none") * weight).sum()
    delay_nll = (
        cross_entropy(out.delay_logits[multi], batch.delay[valid][multi], reduction="none")
        * weight[multi]
    ).sum()
    cycle_nll, cycle_count, cycle_pred = weight.new_zeros(()), weight.new_zeros(()), None
    if out.cycle_logits is not None:
        if batch.cycle is None:
            raise ValueError("Missing cycle labels")
        allowed = ~out.cycle_logits.isneginf()
        positive = recipe.cyclePositiveWeight if recipe is not None else 1.0
        # 只对可按下换牌键的决策做二元监督，禁用帧不充当负样本。
        cycle_nll = binary_cross_entropy_with_logits(
            out.cycle_logits[allowed],
            batch.cycle[valid][allowed].float(),
            pos_weight=weight.new_tensor(positive),
            reduction="sum",
        )
        cycle_count = allowed.sum()
        cycle_pred = out.cycle_logits > 0
    return _Evaluation(
        macro_nll,
        weight.sum(),
        delay_nll,
        weight[multi].sum(),
        out.macro_logits.argmax(-1),
        out.delay_logits.argmax(-1),
        state.detach(),
        cycle_nll,
        cycle_count,
        cycle_pred,
    )


def bc_loss(model: Policy, batch: BCDataset, delay_loss_weight: float = 0.5) -> Tensor:
    """在连续示范上分别平均宏动作损失和多选延迟损失。"""
    if batch.macro.ndim == 1:
        data, begin, end = batch.sequence_bounds(model.encoder.semantics["resetOnRound"])
        batch = data.pack_window(begin, end, int((end - begin).max()), begin.device)
    return _evaluate(model, batch).losses(delay_loss_weight)["loss"]


def _check_dataset(dataset: BCDataset, recipe: Recipe) -> None:
    """校验示范与配方的动作、布局和监督约定。"""
    if dataset.macro_mode != recipe.macroMode:
        raise ValueError(f"Expected {recipe.macroMode} BC macroMode")
    if dataset.char_id != recipe.charId:
        raise ValueError("Dataset charId mismatch")
    if dataset.hold_cadence != recipe.holdCadence:
        raise ValueError("Dataset holdCadence mismatch")
    if dataset.basic_hold_cadence != recipe.basicHoldCadence:
        raise ValueError("Dataset basicHoldCadence mismatch")
    if (dataset.cycle is not None) != recipe.cycleHead:
        raise ValueError("Dataset cycleHead mismatch")
    if dataset.block_ids is not None and dataset.block_ids != recipe.blockIds:
        raise ValueError("Dataset layout mismatch")
    if not dataset.supervised.any():
        raise ValueError("No valid labels")


def windows(
    dataset: BCDataset, run: TrainingRun, cycle: int = 0, resume_at: int = 0
) -> Iterator[BCDataset]:
    """每轮用确定性的乱序批次覆盖所有监督行。"""
    recipe = run.recipe
    _check_dataset(dataset, recipe)
    return dataset.balanced_windows(
        lanes=recipe.bcLanes,
        steps=recipe.bcWindowSteps,
        seed=recipe.seed + cycle,
        reset_round=recipe.recurrentSemantics["resetOnRound"],
        device=run.device,
        resume_at=resume_at,
    )


def _validation_windows(dataset: BCDataset, run: TrainingRun) -> Iterator[tuple[BCDataset, bool]]:
    """相近长度的录像并行验证，每条录像的记忆从头保留到末尾。"""
    recipe = run.recipe
    data, begin, end = dataset.sequence_bounds(recipe.recurrentSemantics["resetOnRound"])
    order = (end - begin).argsort(descending=True)
    for base in range(0, len(order), recipe.bcLanes):
        lanes = order[base : base + recipe.bcLanes]
        first, last = begin[lanes], end[lanes]
        length = int((last - first).max())
        for offset in range(0, length, recipe.bcWindowSteps):
            width = min(recipe.bcWindowSteps, length - offset)
            yield data.pack_window(first + offset, last, width, run.device), offset == 0


def _attacks(macro: Tensor) -> Tensor:
    """识别普通攻击、射击、必杀技与主动用卡。"""
    return (macro >= _FIRST_ATTACK) & (macro <= _LAST_ATTACK)


def _enemy_projectiles(model: Policy, batch: BCDataset, valid: Tensor) -> Tensor | None:
    """按契约找出有效且归属对手的弹幕槽。"""
    layout = model.encoder.layout
    if "projectiles" not in layout.block_ids:
        return None
    index = layout.block_ids.index("projectiles")
    mask = layout.dense_dim + sum(n for _, _, n in layout.entries[:index])
    offset = sum(t * (n or 1) for _, t, n in layout.entries[:index])
    _, token_width, slots = layout.entries[index]
    present = batch.dense[valid][:, mask : mask + slots] > 0
    owners = batch.tokens[valid][:, offset : offset + slots * token_width : token_width]
    return (present & (owners == 1)).any(-1)


@torch.no_grad()
def validate(run: TrainingRun, dataset: BCDataset) -> dict[str, float]:
    """汇总完整验证集的预测，延迟召回率以示范宏动作作为条件。"""
    _check_dataset(dataset, run.recipe)
    run.model.eval()
    keys = (
        "macro_nll",
        "macro_weight",
        "delay_nll",
        "delay_weight",
        "hits",
        "count",
        "attack_tp",
        "attack_support",
        "attack_predicted",
        "nonzero_tp",
        "nonzero_support",
        "cycle_nll",
        "cycle_count",
        "cycle_tp",
        "cycle_predicted",
        "cycle_support",
        "proj_attacks",
        "proj_support",
        "noproj_attacks",
        "noproj_support",
    )
    totals = torch.zeros(len(keys), dtype=torch.float64, device=run.device)
    state = None
    for batch, first in _validation_windows(dataset, run):
        result = _evaluate(
            run.model, batch, None if first else state, unmask_primary=run.recipe.unmaskPrimary
        )
        state = result.hidden
        valid = batch.supervised
        macro = batch.macro[valid]
        attack = _attacks(macro)
        predicted = _attacks(result.macro_prediction)
        nonzero = batch.delay[valid] != 0
        values = [
            result.macro_nll,
            result.macro_weight,
            result.delay_nll,
            result.delay_weight,
            (result.macro_prediction == macro).sum(),
            valid.sum(),
            (attack & predicted).sum(),
            attack.sum(),
            predicted.sum(),
            (nonzero & (result.delay_prediction != 0)).sum(),
            nonzero.sum(),
            result.cycle_nll,
            result.cycle_count,
        ]
        if result.cycle_prediction is not None:
            assert batch.cycle is not None
            truth = batch.cycle[valid]
            values += [
                (result.cycle_prediction & truth).sum(),
                result.cycle_prediction.sum(),
                truth.sum(),
            ]
        else:
            values += [result.cycle_count] * 3
        projectiles = _enemy_projectiles(run.model, batch, valid)
        if projectiles is not None:
            values += [
                (projectiles & predicted).sum(),
                projectiles.sum(),
                (~projectiles & predicted).sum(),
                (~projectiles).sum(),
            ]
        totals[: len(values)] += torch.stack(values)
    stats = dict(zip(keys, totals.tolist()))

    def divide(num: float, denom: float) -> float:
        return num / denom if denom else 0.0

    proj_attack_rate = divide(stats["proj_attacks"], stats["proj_support"])
    noproj_attack_rate = divide(stats["noproj_attacks"], stats["noproj_support"])
    metrics = {
        "val_loss": divide(stats["macro_nll"], stats["macro_weight"])
        + run.recipe.delayLossWeight * divide(stats["delay_nll"], stats["delay_weight"]),
        "val_macro_acc": divide(stats["hits"], stats["count"]),
        "val_attack_f1": divide(
            2 * stats["attack_tp"], stats["attack_support"] + stats["attack_predicted"]
        ),
        "val_attack_recall": divide(stats["attack_tp"], stats["attack_support"]),
        "val_attack_precision": divide(stats["attack_tp"], stats["attack_predicted"]),
        "val_nonzero_delay_recall": divide(stats["nonzero_tp"], stats["nonzero_support"]),
        "val_proj_attack_rate": proj_attack_rate,
        "val_noproj_attack_rate": noproj_attack_rate,
        "projectile_vs_noproj_attack_ratio": divide(proj_attack_rate, noproj_attack_rate),
        "val_attack_support": stats["attack_support"],
        "val_nonzero_delay_support": stats["nonzero_support"],
        "val_proj_support": stats["proj_support"],
        "val_noproj_support": stats["noproj_support"],
    }
    if run.recipe.cycleHead:
        loss = divide(stats["cycle_nll"], stats["cycle_count"])
        metrics["val_loss"] += run.recipe.cycleLossWeight * loss
        metrics.update(
            val_cycle_loss=loss,
            val_cycle_support=stats["cycle_support"],
            val_cycle_predicted=stats["cycle_predicted"],
            val_cycle_eligible=stats["cycle_count"],
            val_cycle_precision=divide(stats["cycle_tp"], stats["cycle_predicted"]),
            val_cycle_recall=divide(stats["cycle_tp"], stats["cycle_support"]),
        )
    return metrics


def _select(run: TrainingRun, validation: dict[str, float]) -> bool:
    """独立记录最低损失，正式策略仍按门槛和攻击 F1 选择，平分时保留较早者。"""
    rows = run.min_batch_supervised_rows or 0
    score = validation["val_attack_f1"]
    candidate = {
        **validation,
        "checkpoint_step": run.step,
        "min_batch_supervised_rows": rows,
        "val_selection_score": score,
    }
    passed = evaluate_health(candidate, rows)["passed"] is True
    if run.best_loss is None or validation["val_loss"] < run.best_loss["val_loss"]:
        run.best_loss = candidate
    if run.best_f1 is None or score > run.best_f1["val_attack_f1"]:
        run.best_f1 = candidate
    if passed and (run.best_gate is None or score > run.best_gate["val_attack_f1"]):
        run.best_gate = candidate
    return passed


def train_updates(run: TrainingRun, dataset: BCDataset, val: BCDataset | None = None) -> Policy:
    """每次验证独立选优，返回与正式检查点对应的策略。"""
    _check_dataset(dataset, run.recipe)
    if run.step == 0:
        run.model.encoder.fit_dense(dataset.dense)
    end = run.step + run.recipe.updates
    cycle = offset = 0
    stateful = not run.recipe.recurrentSemantics["resetOnRound"]
    carry: Tensor | None = None
    if run.sequence_cursor is not None:
        cycle, offset, saved = run.sequence_cursor
        if stateful and saved.numel():
            carry = saved.to(run.device)
    folder = run.writer.run_dir
    last_validation: dict[str, float] | None = None
    has_validation = val is not None and bool(val.supervised.any())

    def report_validation() -> None:
        """验证报告保留最新指标，就绪报告使用入选时的批次覆盖。"""
        best = run.best_validation
        rows = (
            int(best["min_batch_supervised_rows"]) if best else run.min_batch_supervised_rows or 0
        )
        write_health(folder, best, rows, best_gate=run.best_gate, best_f1=run.best_f1)
        write_report(
            folder / "validation.json",
            {
                "schemaVersion": 1,
                "step": run.step,
                "min_batch_supervised_rows": run.min_batch_supervised_rows,
                **(last_validation or {}),
                "best": best,
                "best_loss": run.best_loss,
                "best_gate": run.best_gate,
                "best_f1": run.best_f1,
                "gatePassed": run.best_gate is not None,
            },
        )

    while run.step < end:
        for index, batch in enumerate(windows(dataset, run, cycle, offset), offset):
            count = int(batch.supervised.sum())
            initial = carry
            if stateful and not count:
                with torch.no_grad():
                    carry = _evaluate(run.model, batch, carry).hidden
                continue
            previous_min = run.min_batch_supervised_rows
            run.min_batch_supervised_rows = (
                count if previous_min is None else min(previous_min, count)
            )
            run.sequence_cursor = (cycle, index + 1, torch.empty(0))

            def objective(
                batch: BCDataset = batch,
                initial: Tensor | None = initial,
                cycle: int = cycle,
                index: int = index,
            ) -> dict[str, Tensor]:
                nonlocal carry
                result = _evaluate(run.model, batch, initial, recipe=run.recipe)
                if stateful:
                    carry = result.hidden
                    run.sequence_cursor = (cycle, index + 1, carry)
                return result.losses(run.recipe.delayLossWeight, run.recipe.cycleLossWeight)

            def evaluate(count: int = count) -> dict[str, float]:
                """按保存周期和末次更新执行完整验证，记录本次检查是否通过。"""
                nonlocal last_validation
                assert run.min_batch_supervised_rows is not None
                metrics = {
                    "batch_supervised_rows": float(count),
                    "min_batch_supervised_rows": float(run.min_batch_supervised_rows),
                }
                if (
                    has_validation
                    and val is not None
                    and (run.step == end or run.step % run.recipe.saveEvery == 0)
                ):
                    last_validation = validate(run, val)
                    passed = _select(run, last_validation)
                    metrics.update(
                        last_validation,
                        val_selection_score=last_validation["val_attack_f1"],
                        val_gate_passed=float(passed),
                    )
                return metrics

            run.update(objective, epochs=run.recipe.epochs, evaluate=evaluate)
            if run.step == end:
                break
            if has_validation and run.step % run.recipe.saveEvery == 0:
                report_validation()
        cycle += 1
        offset = 0
        carry = None
    model = run.finish()
    report_validation()
    if run.best_validation and run.best_validation["checkpoint_step"] != run.step:
        return load_checkpoint(folder / "checkpoint.pt", model)
    return model


def train(
    recipe: Recipe,
    run_dir: Path,
    dataset: BCDataset,
    *,
    val: BCDataset | None = None,
    epochs: int | None = None,
    model: Policy | None = None,
    sink: MetricSink | None = None,
    timer: CudaEventTimer | None = None,
) -> Policy:
    """与命令行共用更新计数，每个窗口复用 epochs 轮。"""
    if epochs is not None:
        recipe = replace(recipe, epochs=epochs)
    run = TrainingRun("bc", recipe, run_dir, model, sink, timer)
    return train_updates(run, dataset, val)
