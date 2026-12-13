"""Measure planner throughput with the production learner, collector and binary workers.

Run from the repository root with `python -m tools.route2_static_rollout_benchmark`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch

from ml.networks import Policy, load_checkpoint
from ml.rollout import RolloutCollector, SubprocessWorkerPool
from ml.rollout.collector import WORKER_TIMINGS
from ml.sampling import EpisodeSpec

Mode = Literal["forecast", "static"]
RIVALS = ("reimu", "sakuya", "remilia", "yuyuko", "iku")
MODELS = {c: f"models/{c}_ppo_macro_v3_4_normal_final.json" for c in RIVALS}
ACTOR = Path("output/track2/runs/youmu_ppo_t2_p2_u200/checkpoint.pt")
WORKER = Path("ml/train/worker_cli.ts")
OUTPUT = Path("output/route2/bench/static_mask")
GAMMA = 0.997
HORIZON_FRAMES = 65_000
TEMPERATURE = 0.55
DECK_POLICY = "mainstream"
REWARDS = ("winLoss", "damage")
SCENARIOS = {
    "groundNeutral": "Ground neutral",
    "airNeutral": "Air neutral",
    "postContactCancel": "Post-contact cancel",
    "techBeCard": "Tech, border escape, or card",
    "otherAttack": "Other attack",
}
MEASUREMENTS = (
    "frames",
    "fighting_frames",
    "decisions",
    "rollout_ms",
    "worker_sim_ms",
    "episodes_completed",
    *WORKER_TIMINGS,
)


@dataclass(frozen=True)
class RunConfig:
    workers: int
    envs_per_worker: int
    warmup_steps: int
    steps_per_batch: int
    batches: int


def lane_mix(config: RunConfig) -> list[str]:
    """Spread the five frozen rivals and two Lua difficulties across worker shards."""
    lanes = config.workers * config.envs_per_worker
    if lanes % 20:
        raise ValueError("The lane count must be a multiple of 20 for an exact 55% mix")
    neural_count = lanes * 11 // 20
    opponents = []
    for slot in range(lanes):
        current = slot * 11 // 20
        if (slot + 1) * 11 // 20 > current:
            opponents.append(RIVALS[current % len(RIVALS)])
        else:
            opponents.append(("lua:normal", "lua:hard")[(slot - current) % 2])
    assert sum(name in RIVALS for name in opponents) == neural_count
    return opponents


def summarize(batches: list[dict[str, float]]) -> dict[str, float]:
    total = {key: sum(batch[key] for batch in batches) for key in MEASUREMENTS}
    seconds = total["rollout_ms"] / 1000
    frames = total["frames"]
    return {
        **total,
        "fps": frames / seconds,
        "decisions_per_s": total["decisions"] / seconds,
        "opp_plan_ms_per_1k_frames": 1000 * total["opp_plan_ms"] / frames,
    }


def run(
    model: Policy,
    mode: Mode,
    config: RunConfig,
    opponents: list[str],
    seed: int,
) -> list[dict[str, float]]:
    torch.manual_seed(seed)
    generations = [0] * len(opponents)

    def episode(slot: int) -> EpisodeSpec:
        # Outcome-dependent resets cannot shift another lane's RNG or opponent.
        episode_seed = seed + slot + len(opponents) * generations[slot]
        generations[slot] += 1
        name = opponents[slot]
        if name.startswith("lua:"):
            return EpisodeSpec(episode_seed, "lua", name.removeprefix("lua:"))
        return EpisodeSpec(episode_seed, "neural:" + MODELS[name])

    def refill(slots: list[int]) -> dict[int, EpisodeSpec]:
        return {slot: episode(slot) for slot in slots}

    with SubprocessWorkerPool(
        config.workers,
        model.encoder.layout,
        worker_script=WORKER,
        worker_args=[
            "--deck-policy",
            DECK_POLICY,
            "--opponent-temperature",
            str(TEMPERATURE),
            "--opponent-planner-mode",
            mode,
            "--external-reset",
        ],
        rewards=REWARDS,
        gamma=GAMMA,
        horizon=HORIZON_FRAMES,
        semantics=model.encoder.semantics,
    ) as pool:
        shards = pool.reset([episode(slot) for slot in range(len(opponents))])
        with RolloutCollector(model, shards, GAMMA, refill_slots=refill) as collector:
            warmup = collector.collect(config.warmup_steps).metrics
            print(
                f"{mode} seed={seed} warmup {warmup['frames']:.0f} frames "
                f"({warmup['fighting_frames']:.0f} fighting)",
                flush=True,
            )
            batches = []
            for index in range(config.batches):
                metrics = collector.collect(config.steps_per_batch).metrics
                print(
                    f"{mode} seed={seed} batch={index + 1} "
                    f"{metrics['fps']:.2f} FPS over {metrics['frames']:.0f} frames",
                    flush=True,
                )
                batches.append({key: metrics[key] for key in (*MEASUREMENTS, "fps")})
            return batches


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def planner_sources() -> dict[str, str]:
    paths = [
        *sorted(Path("macro/planner/static").glob("*.ts")),
        Path("macro/planner/generic.ts"),
        Path("macro/mechanics/generic.ts"),
        Path("macro/executor/generic.ts"),
        Path("agents/neural/policy.ts"),
        Path("env/opponents.ts"),
        WORKER,
    ]
    return {path.as_posix(): digest(path) for path in paths}


def positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def rollouts_table(aggregate: Mapping[str, Mapping[str, float]]) -> list[str]:
    lines = [
        "| Mode | FPS | Frames | Decisions | Wall s | Opp planner ms / 1k frames |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, stats in aggregate.items():
        lines.append(
            f"| {mode} | {stats['fps']:,.2f} | {stats['frames']:,.0f} | "
            f"{stats['decisions']:,.0f} | {stats['rollout_ms'] / 1000:,.2f} | "
            f"{stats['opp_plan_ms_per_1k_frames']:,.2f} |"
        )
    return lines


def render_validation(title: str, rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        (
            "| Group | States | Jaccard | FP rate | FN rate | Exact delay agreement | "
            "Committed / settled | Execution success |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def percentage(rate: float | None) -> str:
        return "—" if rate is None else f"{rate:.3%}"

    for name, row in rows.items():
        execution = row["execution"]
        settled = execution["chosen"] - execution["pending"]
        rates = " | ".join(
            percentage(row[key])
            for key in ("jaccard", "falsePositiveRate", "falseNegativeRate", "delayAgreement")
        )
        lines.append(
            f"| {name} | {row['states']:,} | {rates} | {execution['committed']:,} / {settled:,} | "
            f"{percentage(execution['successRate'])} |"
        )
    return lines


def render_cross_tab(metrics: Mapping[str, Any], thresholds: Mapping[str, float]) -> list[str]:
    def meets_gate(row: Mapping[str, Any]) -> bool:
        pairs = (
            (row["jaccard"], thresholds["jaccard"]),
            (row["delayAgreement"], thresholds["delayAgreement"]),
            (row["execution"]["successRate"], thresholds["executionSuccess"]),
        )
        return all(rate is not None and rate >= limit for rate, limit in pairs)

    required = []
    supplemental = {}
    for rival, scenarios in metrics["byCharacterScenario"].items():
        for scenario, title in SCENARIOS.items():
            row = scenarios.get(scenario)
            if scenario == "otherAttack":
                if row is not None and not meets_gate(row):
                    supplemental[f"{rival.title()}, {title.lower()}"] = row
            else:
                required.append(row is not None and meets_gate(row))
    passed = sum(required)
    first = (
        f"All {len(required)} requested character and scenario combinations met the thresholds."
        if all(required)
        else f"{passed} of {len(required)} requested character and scenario combinations passed."
    )
    if not supplemental:
        return [first]
    return [
        first,
        "",
        *render_validation("Supplemental combinations below a threshold", supplemental),
    ]


def write_combined_report(output: Path) -> None:
    validation = json.loads((output / "validation.json").read_text(encoding="utf8"))
    benchmark = json.loads((output / "bench.json").read_text(encoding="utf8"))
    if set(benchmark["aggregate"]) != {"forecast", "static"}:
        raise ValueError("Both benchmark modes are required")
    validation_sources = validation["sourceSha256"]
    benchmark_sources = benchmark["planner_source_sha256"]
    if any(validation_sources.get(path) != digest for path, digest in benchmark_sources.items()):
        raise ValueError("Validation and benchmark measured different planner sources")
    metrics = validation["metrics"]
    total = metrics["overall"]
    clone_calls = sum(
        value
        for name, value in validation["simulatorCalls"].items()
        if "clone" in name.lower() or "copy" in name.lower()
    )
    advance_calls = sum(
        value for name, value in validation["simulatorCalls"].items() if "advance" in name.lower()
    )
    result = {"validation": validation, "rolloutThroughput": benchmark}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    benchmark_note = (output / "bench.md").read_text(encoding="utf8").splitlines()[2:]
    closed_forecast = benchmark["aggregate"]["forecast"]["episodes_completed"]
    closed_static = benchmark["aggregate"]["static"]["episodes_completed"]
    failures = validation["gate"]["failures"]
    lines = [
        "# Route 2 Stage A P4 validation",
        "",
        "## Static planner accuracy",
        "",
        (
            f"Compared full masks on {total['states']:,} decisions from frozen neural rivals "
            "playing the frozen v5.3 Youmu model. Execution was measured in live static "
            "policy rollouts. "
            f"The static path recorded **{clone_calls} clone calls** and "
            f"**{advance_calls} advance calls**."
        ),
        "",
        (
            "Jaccard uses the legal macro union. Delay agreement requires identical delay buckets "
            "for each macro in that union. FP and FN rates divide by forecast negatives and "
            "positives respectively. Execution success counts commits among settled selections."
        ),
        (
            f"Of {total['execution']['chosen']:,} selections, {total['execution']['pending']} "
            "were still pending at trajectory boundaries."
        ),
        "",
        *render_validation("Overall", {"All rivals": total}),
        "",
        *render_validation(
            "By character", {name.title(): row for name, row in metrics["byCharacter"].items()}
        ),
        "",
        *render_validation(
            "By scenario",
            {name: metrics["byScenario"][key] for key, name in SCENARIOS.items()},
        ),
        "",
        *render_cross_tab(metrics, validation["gate"]["thresholds"]),
        "",
        f"Validation gate {'passed' if validation['gate']['passed'] else 'failed'}.",
        *(["", *(f"- {failure}" for failure in failures)] if failures else []),
        "",
        "## Real rollout throughput",
        "",
        *benchmark_note,
        "",
        (
            f"Timed batches completed {closed_forecast:,.0f} forecast matches and "
            f"{closed_static:,.0f} static matches."
        ),
        "",
        (
            "See [summary.json](summary.json) for counts by character and scenario, seed and model "
            "provenance, per batch measurements, and all worker timing counters."
        ),
    ]
    (output / "report.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--order",
        default="forecast,static,static,forecast",
        choices=("forecast", "static", "forecast,static", "forecast,static,static,forecast"),
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=positive, default=4)
    parser.add_argument("--envs-per-worker", type=positive, default=10)
    parser.add_argument("--warmup-steps", type=positive, default=80)
    parser.add_argument("--steps-per-batch", type=positive, default=128)
    parser.add_argument("--batches", type=positive, default=3)
    parser.add_argument("--seed", type=positive, default=221)
    args = parser.parse_args()
    if args.report_only:
        write_combined_report(args.output)
        return
    config = RunConfig(
        args.workers, args.envs_per_worker, args.warmup_steps, args.steps_per_batch, args.batches
    )
    opponents = lane_mix(config)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    model = load_checkpoint(ACTOR).to(device).eval()
    sources = planner_sources()
    trials = []
    repetitions: Counter[Mode] = Counter()
    by_mode: dict[Mode, list[dict[str, float]]] = {}
    for mode in cast(list[Mode], args.order.split(",")):
        trial_seed = args.seed + 10_000 * repetitions[mode]
        repetitions[mode] += 1
        batches = run(model, mode, config, opponents, trial_seed)
        trials.append(
            {"mode": mode, "seed": trial_seed, "overall": summarize(batches), "batches": batches}
        )
        by_mode.setdefault(mode, []).extend(batches)
    if planner_sources() != sources:
        raise RuntimeError("Planner sources changed during the benchmark")
    aggregate: dict[str, dict[str, float]] = {
        mode: summarize(batches) for mode, batches in by_mode.items()
    }
    speedup = None
    if "forecast" in aggregate and "static" in aggregate:
        speedup = aggregate["static"]["fps"] / aggregate["forecast"]["fps"]
    result = {
        "configuration": {
            **asdict(config),
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
            "gamma": GAMMA,
            "horizon_frames": HORIZON_FRAMES,
            "deck_policy": DECK_POLICY,
            "opponent_temperature": TEMPERATURE,
            "rewards": REWARDS,
            "recurrent_semantics": model.encoder.semantics,
            "learner_checkpoint": str(ACTOR),
            "learner_checkpoint_sha256": digest(ACTOR),
            "learner_observation_blocks": model.encoder.layout.block_ids,
            "opponents_per_lane": opponents,
            "neural_lane_share": sum(name in RIVALS for name in opponents) / len(opponents),
            "opponent_mix_count": dict(Counter(opponents)),
            "rival_checkpoints": {
                name: {"path": path, "sha256": digest(Path(path))} for name, path in MODELS.items()
            },
        },
        "machine": {
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "node": subprocess.check_output(["node", "--version"], text=True).strip(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "trials_in_order": trials,
        "aggregate": aggregate,
        "static_over_forecast_fps": speedup,
        "planner_source_sha256": sources,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "bench.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    lines = [
        "# Rollout throughput",
        "",
        (
            f"Production rollout collector on {device} with {config.workers} Node workers and "
            f"{config.envs_per_worker} environments per worker. Frozen rivals occupy "
            "55% of the lanes throughout. Other lanes use normal or hard Lua. "
            "Each mode uses the pretrained Track 2 Youmu learner, fresh match configuration, "
            "opponent assignment and seeds."
        ),
        "",
        (
            f"Trial order was {args.order.replace(',', ' → ')}. Each trial ran "
            f"{config.warmup_steps} warmup decisions and measured "
            f"{config.batches * config.steps_per_batch} decisions per lane. "
            "FPS divides actual simulator frames by collection wall time."
        ),
        "",
        *rollouts_table(aggregate),
    ]
    if speedup is not None:
        lines.extend(["", f"Static rollout FPS changed by {(speedup - 1) * 100:+.2f}%."])
    (args.output / "bench.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
