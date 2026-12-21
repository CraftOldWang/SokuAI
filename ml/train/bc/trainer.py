"""按均衡窗口训练行为克隆，按完整录像验证宏动作和延迟。"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from contracts import load_action_contract
from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink
from ml.datasets import BCDataset
from ml.networks import Policy, load_checkpoint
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
    macro_ce: Tensor
    delay_ce: Tensor
    multi: Tensor
    optional: Tensor

    def losses(self, delay_loss_weight: float) -> dict[str, Tensor]:
        """分别归一化宏动作与多选延迟，再合并训练目标。"""
        macro_loss = self.macro_nll / self.macro_weight.clamp_min(1e-30)
        delay_loss = self.delay_nll / self.delay_weight.clamp_min(1e-30)
        return {
            "loss": macro_loss + delay_loss_weight * delay_loss,
            "policy_loss": macro_loss,
            "multi_delay_loss": delay_loss,
        }


def _evaluate(
    model: Policy,
    batch: BCDataset,
    hidden: Tensor | None = None,
    recipe: Recipe | None = None,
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
    out = model.heads(
        features.transpose(0, 1)[valid],
        state,
        macro,
        batch.macro_mask[valid] if batch.macro_mask is not None else None,
        batch.delay_mask[valid] if batch.delay_mask is not None else None,
    )
    weight = batch.weights[valid]
    if recipe is not None:
        if recipe.classWeights:
            weight = weight * weight.new_tensor(recipe.classWeights)[macro]
        if recipe.waitWeight != 1:
            weight = weight * torch.where(macro == 0, recipe.waitWeight, 1.0)
    legal = ~out.delay_logits.isneginf()
    multi = legal.sum(-1) > 1
    macro_ce = cross_entropy(out.macro_logits, macro, reduction="none")
    delay_ce = cross_entropy(out.delay_logits[multi], batch.delay[valid][multi], reduction="none")
    macro_nll = (macro_ce * weight).sum()
    delay_nll = (delay_ce * weight[multi]).sum()
    return _Evaluation(
        macro_nll,
        weight.sum(),
        delay_nll,
        weight[multi].sum(),
        out.macro_logits.argmax(-1),
        out.delay_logits.argmax(-1),
        state.detach(),
        macro_ce,
        delay_ce,
        multi,
        multi & legal[:, 0],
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
    if dataset.obs_delay_frames != recipe.obsDelayFrames:
        raise ValueError("Dataset obsDelayFrames mismatch")
    if dataset.basic_hold_cadence != recipe.basicHoldCadence:
        raise ValueError("Dataset basicHoldCadence mismatch")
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
        stateful=recipe.carry_bc_state,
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


def _projectile_masks(
    model: Policy, batch: BCDataset, valid: Tensor
) -> Iterator[tuple[str, Tensor]]:
    """Prefer active threats. Keep legacy slot counts separately when both exist."""
    layout = model.encoder.layout
    threats = "projectile-threats" in layout.block_ids
    if threats:
        index = layout.block_ids.index("projectile-threats")
        # enemy0.present is the first dense field.
        start = sum(d * (n or 1) for d, _, n in layout.entries[:index])
        yield "", batch.dense[..., start][valid] > 0
    if "projectiles" in layout.block_ids:
        index = layout.block_ids.index("projectiles")
        mask = layout.dense_dim + sum(n for _, _, n in layout.entries[:index])
        offset = sum(t * (n or 1) for _, t, n in layout.entries[:index])
        _, width, slots = layout.entries[index]
        present = batch.dense[..., mask : mask + slots][valid] > 0
        owners = batch.tokens[..., offset : offset + slots * width : width][valid]
        yield "legacy_" if threats else "", (present & (owners == 1)).any(-1)


def _divide(num: float, denom: float) -> float:
    return num / denom if denom else 0.0


def _projectile_metrics(stats: dict[str, float], prefix: str) -> dict[str, float]:
    metrics = {}
    for group in ("proj", "noproj"):
        key = prefix + group
        count = stats.get(key + "_support", 0.0)
        predicted = stats.get(key + "_predicted", 0.0)
        human = stats.get(key + "_human", 0.0)
        tp = stats.get(key + "_tp", 0.0)
        metrics[f"val_{group}_support"] = count
        metrics[f"val_{group}_attack_rate"] = _divide(predicted, count)
        metrics[f"val_{group}_human_attack_rate"] = _divide(human, count)
        metrics[f"val_{group}_attack_precision"] = _divide(tp, predicted)
        metrics[f"val_{group}_attack_recall"] = _divide(tp, human)
    model_ratio = _divide(metrics["val_proj_attack_rate"], metrics["val_noproj_attack_rate"])
    human_ratio = _divide(
        metrics["val_proj_human_attack_rate"], metrics["val_noproj_human_attack_rate"]
    )
    metrics["projectile_vs_noproj_attack_ratio"] = model_ratio
    metrics["human_projectile_vs_noproj_attack_ratio"] = human_ratio
    metrics["relative_projectile_vs_noproj_attack_ratio"] = _divide(model_ratio, human_ratio)
    return {prefix + key: value for key, value in metrics.items()}


@torch.no_grad()
def validate(run: TrainingRun, dataset: BCDataset) -> dict[str, float]:
    """Aggregate supervised decisions across windows. Delay uses the demonstrated macro."""
    # Validation uses every labelled decision, even when repeated holds have
    # zero training weight. Padding is masked later by pack_window.
    dataset = replace(dataset, weights=dataset.validation_rows.float())
    _check_dataset(dataset, run.recipe)
    run.model.eval()
    frames = torch.tensor(load_action_contract().delayBuckets, device=run.device)
    totals: Tensor | None = None
    state = None
    for batch, first in _validation_windows(dataset, run):
        valid = batch.supervised
        result = _evaluate(run.model, batch, None if first else state, run.recipe)
        state = result.hidden
        macro = batch.macro[valid]
        delay = batch.delay[valid]
        attack = _attacks(macro)
        predicted = _attacks(result.macro_prediction)
        nonzero = delay != 0
        positive = result.delay_prediction != 0
        hits = result.macro_prediction == macro
        exact = result.delay_prediction == delay
        multi, optional = result.multi, result.optional
        values = {
            "macro_ce": result.macro_ce.sum(),
            "delay_ce": result.delay_ce.sum(),
            "macro_nll": result.macro_nll,
            "macro_weight": result.macro_weight,
            "delay_nll": result.delay_nll,
            "delay_weight": result.delay_weight,
            "hits": hits.sum(),
            "joint": (hits & exact).sum(),
            "count": valid.sum(),
            "attack_tp": (attack & predicted).sum(),
            "attack_support": attack.sum(),
            "attack_predicted": predicted.sum(),
            "nonzero_tp": (nonzero & positive).sum(),
            "nonzero_support": nonzero.sum(),
            "multi": multi.sum(),
            "exact": (multi & exact).sum(),
            "error": ((frames[delay] - frames[result.delay_prediction]).abs() * multi).sum(),
            "optional_tp": (optional & nonzero & positive).sum(),
            "optional_support": (optional & nonzero).sum(),
            "optional_predicted": (optional & positive).sum(),
        }
        for prefix, mask in _projectile_masks(run.model, batch, valid):
            for group, rows in (("proj", mask), ("noproj", ~mask)):
                key = prefix + group
                values[key + "_support"] = rows.sum()
                values[key + "_predicted"] = (rows & predicted).sum()
                values[key + "_human"] = (rows & attack).sum()
                values[key + "_tp"] = (rows & attack & predicted).sum()
        counts = torch.stack(list(values.values())).double()
        totals = counts if totals is None else totals + counts
    assert totals is not None
    stats = dict(zip(values, totals.tolist()))
    macro_loss = _divide(stats["macro_ce"], stats["count"])
    delay_loss = _divide(stats["delay_ce"], stats["multi"])
    scale = run.recipe.delayLossWeight
    metrics = {
        "val_loss": macro_loss + scale * delay_loss,
        "val_macro_loss": macro_loss,
        "val_delay_loss": delay_loss,
        "val_weighted_loss": _divide(stats["macro_nll"], stats["macro_weight"])
        + scale * _divide(stats["delay_nll"], stats["delay_weight"]),
        "val_macro_acc": _divide(stats["hits"], stats["count"]),
        "val_joint_macro_delay_acc": _divide(stats["joint"], stats["count"]),
        "val_multi_delay_support": stats["multi"],
        "val_multi_delay_exact_acc": _divide(stats["exact"], stats["multi"]),
        "val_delay_mae_frames": _divide(stats["error"], stats["multi"]),
        "val_nonzero_delay_recall": _divide(stats["nonzero_tp"], stats["nonzero_support"]),
        "val_nonzero_delay_support": stats["nonzero_support"],
        **_projectile_metrics(stats, ""),
    }
    for label, key in (("attack", "attack"), ("optional_nonzero_delay", "optional")):
        tp, support, predicted_count = (
            stats[key + suffix] for suffix in ("_tp", "_support", "_predicted")
        )
        metrics[f"val_{label}_support"] = support
        metrics[f"val_{label}_precision"] = _divide(tp, predicted_count)
        metrics[f"val_{label}_recall"] = _divide(tp, support)
        metrics[f"val_{label}_f1"] = _divide(2 * tp, support + predicted_count)
    if "legacy_proj_support" in stats:
        metrics.update(_projectile_metrics(stats, "legacy_"))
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
    stateful = run.recipe.carry_bc_state
    carry: Tensor | None = None
    if run.sequence_cursor is not None:
        cycle, offset, saved = run.sequence_cursor
        if stateful and saved.numel():
            carry = saved.to(run.device)
    folder = run.writer.run_dir
    last_validation: dict[str, float] | None = None
    has_validation = val is not None and bool(val.validation_rows.any())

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
                return result.losses(run.recipe.delayLossWeight)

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
