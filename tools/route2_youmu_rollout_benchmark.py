"""Paired 4×8 PPO rollouts. Run python -m tools.route2_youmu_rollout_benchmark."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from time import sleep

import torch

from ml.networks import Policy, load_checkpoint
from ml.rollout import RolloutCollector, SubprocessWorkerPool
from ml.sampling import EpisodeSpec
from tools.route2_static_rollout_benchmark import (
    DECK_POLICY,
    GAMMA,
    HORIZON_FRAMES,
    MEASUREMENTS,
    MODELS,
    REWARDS,
    RIVALS,
    TEMPERATURE,
    WORKER,
    digest,
    planner_sources,
    summarize,
)

OUTPUT = Path("output/route2/bench/youmu_static_mask/bench.json")
RUN = Path("output/route2/runs/youmu_ppo_r2v2_p2")
ACTOR = RUN / "checkpoint.pt"
HISTORY = RUN / "updates.jsonl"
OPPONENTS = {
    "v5.3": "models/youmu_ppo_macro_v5_3_final.json",
    "v4.3": "models/youmu_ppo_macro_v4_3_final.json",
    "selfplay": "output/route2/runs/youmu_ppo_r2v2_p1/youmu_ppo_r2v2_u200.json",
    **MODELS,
}
MODES = (("forecast", "forecast"), ("forecast", "static"), ("static", "static"))
WORKERS, WIDTH, WARMUP = 4, 8, 80
CAPS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

# 32 simultaneous lanes cannot match 28/42/30. Vary the measured lengths to
# achieve the exact decision shares across 16,000 decisions per arm. Columns
# are steps, v5.3, v4.3, frozen self-play, five v3.4 rivals, Lua normal/hard.
# Use the requested Route 2 P2 weights with R2v2 checkpoints (the checked-in
# v2 recipe itself has 30/40/30). Every arm repeats all four assignments.
BLOCKS = (
    (100, 4, 3, 4, 3, 3, 3, 3, 1, 4, 4),
    (112, 3, 2, 3, 3, 3, 3, 3, 2, 5, 5),
    (132, 3, 1, 3, 3, 3, 3, 3, 3, 5, 5),
    (156, 3, 4, 3, 2, 2, 2, 2, 4, 5, 5),
)


def schedule() -> list[tuple[int, int, list[str]]]:
    names = (*OPPONENTS, "lua:normal", "lua:hard")
    counts: Counter[str] = Counter()
    blocks = []
    for index, (steps, *widths) in enumerate(BLOCKS):
        slots = [name for name, n in zip(names, widths, strict=True) for _ in range(n)]
        assert len(slots) == WORKERS * WIDTH
        # Deal consecutive entries to separate workers to balance neural load.
        lanes = [name for worker in range(WORKERS) for name in slots[worker::WORKERS]]
        counts.update({k: v * steps for k, v in Counter(lanes).items()})
        blocks.append((221 + 10000 * index, steps, lanes))
    assert counts == {
        "v5.3": 1600,
        "v4.3": 1280,
        "selfplay": 1600,
        **dict.fromkeys(RIVALS, 1344),
        "lua:normal": 2400,
        "lua:hard": 2400,
    }
    return blocks


def collect(
    pool: SubprocessWorkerPool, model: Policy, seed: int, steps: int, lanes: list[str]
) -> dict[str, float]:
    torch.manual_seed(seed)
    generations = [0] * len(lanes)

    def episode(slot: int) -> EpisodeSpec:
        episode_seed = seed + slot + len(lanes) * generations[slot]
        generations[slot] += 1
        name = lanes[slot]
        if name.startswith("lua:"):
            return EpisodeSpec(episode_seed, "lua", name.removeprefix("lua:"))
        return EpisodeSpec(episode_seed, "neural:" + OPPONENTS[name])

    def refill(slots: list[int]) -> dict[int, EpisodeSpec]:
        return {slot: episode(slot) for slot in slots}

    shards = pool.reset([episode(i) for i in range(len(lanes))])
    with RolloutCollector(model, shards, GAMMA, micro_batch=32, refill_slots=refill) as collector:
        collector.collect(WARMUP)
        metrics = collector.collect(steps).metrics
    assert metrics["decisions"] == len(lanes) * steps and metrics["fighting_frames"] > 0
    return {key: metrics[key] for key in (*MEASUREMENTS, "fps")}


def sources() -> dict[str, str]:
    paths = [
        *Path("macro").glob("**/*youmu*.ts"),
        Path("macro/mechanics/myon.ts"),
        Path("features/blocks/myon.ts"),
        Path("agents/neural/macro-controller.ts"),
        Path("agents/neural/recipe-driver.ts"),
        Path("env/macro-env.ts"),
    ]
    return {**planner_sources(), **{p.as_posix(): digest(p) for p in sorted(paths)}}


def main() -> None:
    if any(os.environ.get(k) != "2" for k in CAPS):
        raise SystemExit(f"Set {', '.join(CAPS)} to 2 before launching the benchmark")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(ACTOR).to(device).eval()
    updates = [json.loads(line)["metrics"] for line in HISTORY.read_text("utf8").splitlines()]
    train_ms = sum(row["train_ms"] for row in updates) / sum(row["decisions"] for row in updates)
    blocks = schedule()
    hashes = sources()
    aggregate = {}
    trials = {}
    for youmu, generic in MODES:
        label = f"{youmu}+{generic}"
        batches = []
        with SubprocessWorkerPool(
            WORKERS,
            model.encoder.layout,
            worker_script=WORKER,
            worker_args=[
                "--deck-policy",
                DECK_POLICY,
                "--opponent-temperature",
                str(TEMPERATURE),
                "--opponent-planner-mode",
                generic,
                "--youmu-planner-mode",
                youmu,
                "--external-reset",
            ],
            rewards=REWARDS,
            gamma=GAMMA,
            horizon=HORIZON_FRAMES,
            semantics=model.encoder.semantics,
        ) as pool:
            for seed, steps, lanes in blocks:
                metrics = collect(pool, model, seed, steps, lanes)
                batches.append(metrics)
                print(f"{label} seed={seed} {metrics['fps']:.2f} FPS", flush=True)
                sleep(0.25)
        trials[label] = batches
        stats = summarize(batches)
        stats["rollout_fps"] = stats["fps"]
        stats["projected_total_fps"] = (
            1000 * stats["frames"] / (stats["rollout_ms"] + train_ms * stats["decisions"])
        )
        aggregate[label] = stats
        print(label, stats, flush=True)
    if hashes != sources():
        raise RuntimeError("Planner sources changed during benchmark")
    result = {
        "configuration": {
            "workers": WORKERS,
            "envs_per_worker": WIDTH,
            "thread_caps": {k: os.environ[k] for k in CAPS},
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "learner": ACTOR.as_posix(),
            "learner_sha256": digest(ACTOR),
            "opponents": {k: {"path": v, "sha256": digest(Path(v))} for k, v in OPPONENTS.items()},
            "decision_share": {
                "v5.3": 0.10,
                "v4.3": 0.08,
                "selfplay": 0.10,
                **dict.fromkeys(RIVALS, 0.084),
                "lua:normal": 0.15,
                "lua:hard": 0.15,
            },
            "starts": "fresh",
            "warmup_steps_per_block": WARMUP,
            "blocks": [{"seed": s, "timed_steps": n, "lanes": lanes} for s, n, lanes in blocks],
            "deck_policy": DECK_POLICY,
            "gamma": GAMMA,
            "horizon_frames": HORIZON_FRAMES,
            "opponent_temperature": TEMPERATURE,
            "rewards": REWARDS,
            "mode_order": "Youmu (both seats) + Generic",
            "timing": "Worker ms summed over all timed blocks. FPS uses collector wall time.",
            "projection": {
                "formula": "1000 * frames / (rollout_ms + train_ms_per_decision * decisions)",
                "history": HISTORY.as_posix(),
                "history_sha256": digest(HISTORY),
                "updates": len(updates),
                "train_ms_per_decision": train_ms,
            },
        },
        "planner_source_sha256": hashes,
        "trials_in_order": trials,
        "aggregate": aggregate,
    }
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
