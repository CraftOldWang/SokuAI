"""Read BO3, Coach, and promotion data for the live run comparison."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

from dashboard.data import Record, checkpoints, read_json, regular

Number = int | float
Gate = tuple[str, str, str, str, Number]

_SCORECARD = read_json(Path(__file__).resolve().parents[1] / "contracts" / "scorecard.json")
GATE_VERSION = int(_SCORECARD["gateVersion"])


def gate_definition(key: str, spec: Record) -> Gate:
    return key, spec["label"], spec["metric"], spec["operator"], spec["threshold"]


GATES = tuple(gate_definition(key, spec) for key, spec in _SCORECARD["gates"].items())
_LEGACY_PASSIVE = _SCORECARD["legacyPassiveGate"]
_LEGACY_PASSIVE_GATE = gate_definition(_LEGACY_PASSIVE["key"], _LEGACY_PASSIVE)
LEGACY_GATES = tuple(
    _LEGACY_PASSIVE_GATE if gate[0] == "passiveInputShare" else gate for gate in GATES
)


def record(value: object) -> Record:
    return value if isinstance(value, dict) else {}


def number(value: object) -> Number | None:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    return None


def read_artifact(folder: Path, filename: str) -> Record:
    path = folder / filename
    try:
        return read_json(path) if regular(path) else {}
    except (OSError, ValueError):
        # Evaluators may still be writing the next artifact.
        return {}


def ratio(
    name: str,
    numerator: Number | None,
    denominator: Number | None,
    *,
    scale: int = 1,
    suffix: str = "",
    reported: Number | None = None,
    count: bool = False,
    denominator_text: str | None = None,
) -> Record:
    value = numerator if count else reported
    exact = None
    if numerator is not None and denominator:
        fraction = Fraction(numerator) * scale / Fraction(denominator)
        exact = str(Fraction(numerator) if count else fraction)
        if not count:
            value = float(fraction)
    tooltip = f"{name}: unavailable"
    display = "—"
    if numerator is not None and denominator is not None:
        display = f"{numerator:,}/{denominator:,}"
        tooltip = f"{name}: {numerator:,} / {denominator_text or f'{denominator:,}'}"
        if scale == 1000:
            tooltip += " × 1,000"
    if value is not None and not count:
        display = f"{value:,.2f}{suffix}"
        if numerator is not None and denominator:
            tooltip += f" = {value:,}{suffix}"
        else:
            tooltip = f"{name}: {value:,}{suffix}"
    if count and numerator is not None and denominator is None:
        display = f"{numerator:,}"
        tooltip = f"{name}: {display}"
    return {
        "value": value, "display": display, "tooltip": tooltip, "exact": exact,
        "numerator": numerator, "denominator": denominator,
    }


def coach_ratio(name: str, stats: Record, *, denominator_text: str | None = None) -> Record:
    return ratio(name, number(stats.get("n")), number(stats.get("d")), scale=100, suffix="%",
                 reported=number(stats.get("value")), denominator_text=denominator_text)


def frame_counts(numerator: object, denominator: object) -> tuple[int, int] | None:
    if type(numerator) is int and type(denominator) is int and 0 <= numerator <= denominator:
        return numerator, denominator
    return None


def passive_input_metric(coach: Record, counts: Record, recorded: Record) -> Record:
    stats = record(coach.get("passiveInputShare"))
    name = "Passive input frames / all free input frames"
    for numerator, denominator in (
        (stats.get("n"), stats.get("d")),
        (coach.get("passiveInput"), coach.get("freeInputFrames")),
        (counts.get("passiveInput"), counts.get("freeInputFrames")),
        (recorded.get("numerator"), recorded.get("denominator")),
    ):
        pair = frame_counts(numerator, denominator)
        if pair is not None:
            return ratio(name, *pair, scale=100, suffix="%")
    return ratio(name, None, None, scale=100, suffix="%", reported=number(stats.get("value")))


def wins(name: str, results: Record) -> Record:
    return ratio(name, number(results.get("wins")), number(results.get("matches")), count=True)


def sum_result(groups: list[Record], field: str) -> Number | None:
    values = [number(group.get(field)) for group in groups]
    if not values or any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def damage_total(results: Record, total_key: str, average_key: str, rounds: Number | None) -> Number | None:
    total = number(results.get(total_key))
    if total is not None:
        return total
    # Older BO3 artifacts retain the mean of integral damage totals over the rounds.
    average = number(results.get(average_key))
    if rounds and average is not None:
        recovered = average * rounds
        integral = round(recovered)
        if math.isclose(recovered, integral, rel_tol=1e-15, abs_tol=1e-8):
            return integral
    return None


def evaluation_metrics(
    results: Record, coach: Record, counts: Record | None, passive_gate: Record | None = None,
) -> dict[str, Record]:
    guard = record(coach.get("guard"))
    blocks, contacts = number(guard.get("n")), number(guard.get("d"))
    hits = contacts - blocks if contacts is not None and blocks is not None else None
    if hits is None and counts is not None:
        hits = number(counts.get("hitsTaken", 0))
    guard_denominator = f"({blocks:,} + {hits:,})" if blocks is not None and hits is not None else None
    be = record(coach.get("BE"))
    all_be = number(counts.get("allBE", 0)) if counts is not None else number(coach.get("allBE"))
    two_dd = number(be.get("n"))
    unsafe = record(coach.get("uncancelled623C"))
    unsafe_metric = ratio("Blocked 623C left uncancelled", number(unsafe.get("n")), number(unsafe.get("d")), count=True)
    punished = coach_ratio("Punished uncancelled 623C", record(coach.get("punished623C")))
    if punished["numerator"] is not None:
        unsafe_metric["tooltip"] += f"\n{punished['tooltip']}"
        unsafe_metric["punished"] = punished
    rounds, frames = number(results.get("rounds")), number(results.get("fightingFrames"))
    dealt = damage_total(results, "damageDealt", "damagePerRound", rounds)
    taken = damage_total(results, "damageTaken", "takenPerRound", rounds)
    return {
        "bo3": wins("BO3 wins", results),
        "round_win_pct": ratio("Rounds won", number(results.get("roundWins")), rounds, scale=100, suffix="%"),
        "damage_per_1k": ratio("Damage dealt / 1,000 fighting frames", dealt, frames, scale=1000,
                               reported=number(results.get("damage_dealt_per_1k_frames"))),
        "taken_per_1k": ratio("Damage taken / 1,000 fighting frames", taken, frames, scale=1000,
                              reported=number(results.get("damage_taken_per_1k_frames"))),
        "hits_taken_per_1k": ratio("Hits taken / 1,000 fighting frames", hits, frames, scale=1000),
        "damage_per_round": ratio("Damage dealt / round", dealt, rounds, reported=number(results.get("damagePerRound"))),
        "offense_pct": coach_ratio("Offense initiation", record(coach.get("offenseInitiation"))),
        "multi_hit_pct": coach_ratio("Multi-hit conversions", record(coach.get("multiConversion"))),
        "guard_pct": coach_ratio("Guarded contacts / (guarded + hits taken)", guard, denominator_text=guard_denominator),
        "escape_2dd": ratio("2DD attempts / all border escapes", two_dd, all_be, count=True),
        "border_escapes": ratio("All border escapes", all_be, None, count=True),
        "unsafe_623c": unsafe_metric,
        "mid_whiff_pct": coach_ratio("Mid-range whiffs", record(coach.get("midWhiffs"))),
        "passive_pct": coach_ratio("Passive decisions / all policy decisions", record(coach.get("passiveShare"))),
        "passive_input_pct": passive_input_metric(coach, counts or {}, passive_gate or {}),
    }


def recorded_version(scorecard: Record) -> int | None:
    if not scorecard:
        return None
    version = scorecard.get("gateVersion")
    if type(version) is int:
        return version
    # V1 scorecards predate the version field.
    return 1


def gate_results(metrics: dict[str, Record], scorecard: Record, version: int = GATE_VERSION) -> list[Record]:
    recorded_gates = record(scorecard.get("gates"))
    use_recorded_legacy = version == 1
    gates = []
    definitions = LEGACY_GATES if use_recorded_legacy else GATES
    for key, label, metric_key, default_operator, default_threshold in definitions:
        metric = metrics[metric_key]
        recorded = record(recorded_gates.get(key))
        actual = number(metric.get("value"))
        exact = metric.get("exact")
        operator, threshold = default_operator, default_threshold
        passed = None
        if key == "passiveInputShare":
            pair = frame_counts(metric.get("numerator"), metric.get("denominator"))
            if pair is not None and pair[1] > 0:
                passed = 100 * pair[0] <= threshold * pair[1]
            else:
                actual = exact = None
        else:
            recorded_actual = number(recorded.get("actual"))
            if actual is None or (use_recorded_legacy and recorded_actual is not None):
                actual = recorded_actual
                exact = recorded.get("exact")
            if use_recorded_legacy:
                operator = recorded.get("operator", default_operator)
                recorded_threshold = number(recorded.get("threshold"))
                if recorded_threshold is not None:
                    threshold = recorded_threshold
                recorded_passed = recorded.get("passed")
                if type(recorded_passed) is bool:
                    passed = recorded_passed
            if passed is None and actual is not None:
                precise = Fraction(actual)
                if isinstance(exact, str):
                    try:
                        precise = Fraction(exact)
                    except (ValueError, ZeroDivisionError):
                        pass
                passed = precise <= threshold if operator in ("≤", "<=") else precise >= threshold
        status = "PASS" if passed is True else "FAIL" if passed is False else "PENDING"
        actual_text = f"{actual:,}" if actual is not None else "unavailable"
        if exact and str(exact) != actual_text:
            actual_text += f" (exact fraction {exact})"
        tooltip = f"{label}: {actual_text}\nRequired {operator} {threshold:,} · {status}"
        if metric.get("numerator") is not None:
            tooltip += f"\n{metric['tooltip']}"
        gates.append({
            "key": key, "label": label, "status": status, "tooltip": tooltip, "version": version,
            "actual": actual, "exact": exact, "operator": operator, "threshold": threshold,
            "metric_key": metric_key, "numerator": metric.get("numerator"),
            "denominator": metric.get("denominator"), "passed": passed,
            "unit": "%" if metric_key.endswith("_pct") else "",
        })
    return gates


def summarize_gates(gates: list[Record]) -> tuple[str, int]:
    met = sum(gate["status"] == "PASS" for gate in gates)
    if any(gate["status"] == "PENDING" for gate in gates):
        return "PENDING", met
    return ("PASS" if met == len(gates) else "FAIL"), met


def build_scorecard(results: Record, coach: Record, counts: Record | None = None) -> Record:
    """Build a v2 scorecard from pooled BO3 and Coach statistics."""
    gates = gate_results(evaluation_metrics(results, coach, counts), {})
    result, met = summarize_gates(gates)
    fields = ("actual", "exact", "numerator", "denominator", "operator", "threshold", "passed")
    return {
        "gateVersion": GATE_VERSION, "met": met, "required": len(gates), "result": result,
        "gates": {gate["key"]: {field: gate[field] for field in fields} for gate in gates},
    }


def combo_comparison(profile: Record) -> Record | None:
    # The coach compares both sides with one reducer and records the fixed human weights.
    comparison = record(profile.get("comboComparison"))
    if comparison:
        return comparison
    buckets = record(profile.get("comboBuckets"))
    if not buckets:
        return None
    return {"buckets": {
        key: {"ai": bucket, "human": None, "delta": None} if bucket is not None else None
        for key, bucket in buckets.items()
    }}


def compare_row(folder: Path, label: str, checkpoint: str | None = None) -> Record | None:
    evaluation = read_artifact(folder, "eval.json")
    coach = read_artifact(folder, "coach.json") or read_artifact(folder, "coach-diagnosis.json")
    benchmarks = read_artifact(folder, "benchmarks.json")
    scorecard = read_artifact(folder, "scorecard.json")
    if not (evaluation or coach or benchmarks or scorecard):
        return None

    bo3 = evaluation if evaluation.get("mode", "bo3") == "bo3" else {}
    results = record(bo3.get("results"))
    aggregate = record(results.get("all")) or bo3
    profile_key = coach.get("primaryModel")
    profile = record(record(coach.get("profiles")).get(profile_key)) if isinstance(profile_key, str) else {}
    stats = {**record(profile.get("metrics")), **record(record(coach.get("byOpponent")).get("all")),
             **(record(benchmarks.get("all")) or benchmarks)}
    counts = profile.get("rawCounts")
    recorded = recorded_version(scorecard)
    profile_scorecard = record(profile.get("scorecard"))
    profile_version = recorded_version(profile_scorecard)
    effective_scorecard = scorecard if recorded == GATE_VERSION else profile_scorecard
    effective_gates = record(effective_scorecard.get("gates"))
    metrics = evaluation_metrics(aggregate, stats, counts if isinstance(counts, dict) else None,
                                 record(effective_gates.get("passiveInputShare")))
    normal, hard = record(results.get("normal")), record(results.get("hard"))
    neural = record(results.get("neural"))
    neural_groups = {key: record(group) for key, group in results.items()
                     if key not in {"all", "normal", "hard", "easy", "neural"}}
    if not neural:
        groups = list(neural_groups.values())
        neural = {key: sum_result(groups, key) for key in ("wins", "matches")}
    neural_metric = wins("Neural BO3 wins", neural)
    if neural_groups:
        breakdown = {key: wins(key, group) for key, group in neural_groups.items()}
        neural_metric["breakdown"] = breakdown
        neural_metric["tooltip"] += "\n" + "\n".join(cell["tooltip"] for cell in breakdown.values())
    metrics.update({"normal": wins("Normal BO3 wins", normal), "hard": wins("Hard BO3 wins", hard),
                    "neural": neural_metric})

    use_legacy = (recorded == 1 and profile_version != GATE_VERSION
                  and metrics["passive_input_pct"]["denominator"] is None)
    gate_version = 1 if use_legacy else GATE_VERSION
    available_gates = dict(record(scorecard.get("gates")))
    for key, value in effective_gates.items():
        if key not in available_gates or record(value).get("actual") is not None:
            available_gates[key] = value
    live_gates = gate_results(metrics, {"gates": available_gates})
    gates = gate_results(metrics, scorecard, 1) if use_legacy else live_gates
    for gate in gates:
        gate_label, metric_key = gate["label"], gate["metric_key"]
        actual = number(gate.get("actual"))
        if metrics[metric_key]["value"] is None and actual is not None:
            display = f"{actual:,}" if metric_key == "bo3" else f"{actual:,.2f}"
            if metric_key.endswith("_pct"):
                display += "%"
            metrics[metric_key].update(value=actual, exact=gate["exact"], display=display,
                                       tooltip=f"{gate_label}: {actual:,} (scorecard)")
    status, met = summarize_gates(gates)
    recorded_status = scorecard.get("result")
    recorded_gate_summary = None
    if recorded is not None:
        recorded_gate_summary = {"version": recorded, "status": recorded_status,
                                 "met": scorecard.get("met"), "required": scorecard.get("required")}
    return {
        "label": f"{label}/{checkpoint}" if checkpoint else label, "run": label, "checkpoint": checkpoint,
        "is_anchor": checkpoint is None and label.rsplit("/", 1)[-1].lower() == "anchor_v5_3_final",
        "update": int(checkpoint[1:]) if checkpoint else scorecard.get("update"),
        "metrics": metrics, "gates": gates, "gate_version": gate_version,
        "gate_status": recorded_status if use_legacy and recorded_status in ("PASS", "FAIL") else status,
        "gates_met": scorecard.get("met", met) if use_legacy else met,
        "gates_required": scorecard.get("required", len(gates)) if use_legacy else len(gates),
        "recorded_gate_summary": recorded_gate_summary,
        "passive_input_gate": next(gate for gate in live_gates if gate["key"] == "passiveInputShare"),
        "combo_comparison": combo_comparison(profile),
    }


def compare_rows(run_dir: Path, label: str) -> list[Record]:
    """Return a row for the run and each checkpoint carrying evaluation artifacts."""
    rows = [compare_row(run_dir, label)]
    rows.extend(compare_row(checkpoint, label, checkpoint.name) for checkpoint in checkpoints(run_dir))
    return [row for row in rows if row is not None]
