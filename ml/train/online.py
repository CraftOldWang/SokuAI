"""【ml/train/ 在线训练】复用进程池，按课程补齐结束的对局或创建同起点分组。"""

import json
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from ml.networks import Policy, export_weights
from ml.rollout import GroupedRolloutCollector, RolloutCollector, SubprocessWorkerPool
from ml.rollout.transitions import TransitionBatch
from ml.sampling import EpisodeSpec
from ml.sampling.opponents import OpponentAssignment

from .curricula import BalancedCurriculum
from .curricula.balanced import LookaheadSchedule
from .grpo import trainer as grpo
from .ppo import trainer as ppo
from .recipes import Recipe
from .run import TrainingRun

WORKER_SCRIPT = Path(__file__).with_name("worker_cli.ts")


def online_curriculum(
    recipe: Recipe, creationflags: int = 0
) -> tuple[BalancedCurriculum, list[str]]:
    """由场景层解析旧版来源标签。课程与 worker 共用原池行号，避免过滤后错位。"""
    args = [
        "--deck-policy",
        recipe.deckPolicy,
        "--opponent-temperature",
        str(recipe.opponentTemperature),
        "--opponent-planner-mode",
        recipe.opponentPlannerMode,
    ]
    rows: list[dict[str, str]] = []
    characters: dict[str, int] = {}
    block_counts: dict[str, int] = {}
    pool_sha = ""
    if recipe.snapshotPoolPath:
        if recipe.snapshotLuaFallback and recipe.snapshotSamplingMode == "quota_bag":
            args.append("--snapshot-lua-fallback")
        args.extend(["--snapshots", recipe.snapshotPoolPath, "--source-type", recipe.sourceType])
        if recipe.snapshotPoolSha256:
            args.extend(["--snapshot-sha256", recipe.snapshotPoolSha256])
        if recipe.snapshotCategory:
            args.extend(["--snapshot-category", recipe.snapshotCategory])
        if recipe.snapshotMaxFrames is not None:
            args.extend(["--snapshot-max-frames", str(recipe.snapshotMaxFrames)])
    paths = [
        *recipe.frozenOpponents,
        *(k.removeprefix("neural:") for k in recipe.opponentMix if k.endswith(".json")),
    ]
    if recipe.snapshotPoolPath or (paths and (recipe.workers > 1 or recipe.lookaheadBlockSize)):
        metadata = json.loads(
            subprocess.check_output(
                [
                    "node",
                    str(WORKER_SCRIPT),
                    "--snapshot-metadata",
                    "--opponent-paths",
                    json.dumps(paths),
                    *args,
                ],
                creationflags=creationflags,
            )
        )
        rows, characters = metadata["rows"], metadata["characters"]
        block_counts = metadata["blockCounts"]
        pool_sha = metadata["poolSha"]
        if recipe.snapshotPoolPath and not rows:
            raise ValueError("Empty training pool")
    return BalancedCurriculum(recipe, rows, characters, block_counts, pool_sha=pool_sha), args


def train_online(run: TrainingRun, creationflags: int) -> Policy:
    """PPO 保留未结束对局和记忆，GRPO 每批按组复用同一配置。"""
    r = run.recipe
    count = r.workers * r.envsPerWorker
    if r.algorithm == "grpo" and count % r.groupSize:
        raise ValueError("workers * envsPerWorker must be divisible by groupSize")
    curriculum, worker_args = online_curriculum(replace(r, seed=r.seed + run.step), creationflags)
    if run.quota_state is not None:
        curriculum.restore_quota(run.quota_state, new_mix=r.resumeWithNewMix)
    actor = run.writer.run_dir / "actor.json"
    if "selfplay" in r.opponentMix and not r.frozenOpponents:
        export_weights(run.model, actor)
    starts: Counter[tuple[str, bool]] = Counter()

    def resolve(spec: EpisodeSpec) -> EpisodeSpec:
        """将自博弈名称绑定到本次训练导出的模型。"""
        if spec.opponent == "selfplay":
            return replace(spec, opponent="neural:" + str(actor.resolve()))
        if spec.opponent in ("neural", "frozen"):
            raise ValueError("Expected frozenOpponents for neural opponents")
        return spec

    def start(spec: EpisodeSpec) -> EpisodeSpec:
        """记录将交给 worker 的实际模型路径和 Lua 难度。"""
        spec = resolve(spec)
        name = f"lua:{spec.difficulty}" if spec.opponent == "lua" else spec.opponent
        starts[name, spec.anchor is not None] += 1
        return spec

    def schedule_ppo(count: int) -> list[EpisodeSpec]:
        return [start(spec) for spec in curriculum.schedule(count).take(count)]

    def reported(batch: TransitionBatch) -> TransitionBatch:
        """只有重置、采集均成功后才发布累计对手和快照统计。"""
        metrics = curriculum.snapshots.metrics()
        for name in sorted({name for name, _ in starts}):
            fresh, restored = starts[name, False], starts[name, True]
            metrics[f"opponent_episodes.{name}"] = fresh + restored
            metrics[f"opponent_fresh_episodes.{name}"] = fresh
            metrics[f"opponent_snapshot_episodes.{name}"] = restored
        batch.metrics.update(metrics)
        for key, value in metrics.items():
            run.sink.observe("rollout." + key, value)
        run.quota_state = curriculum.quota_state_dict()
        return batch

    with SubprocessWorkerPool(
        r.workers,
        run.model.encoder.layout,
        rewards=r.rewardTerms,
        gamma=r.gamma,
        horizon=r.horizonFrames,
        semantics=r.recurrentSemantics,
        worker_script=WORKER_SCRIPT,
        worker_args=[*worker_args, "--external-reset"],
        creationflags=creationflags,
    ) as pool:
        if r.algorithm == "ppo":
            lookahead = None
            assignment = None
            if r.lookaheadBlockSize:
                state = run.lookahead_state
                if r.snapshotSamplingMode == "quota_bag" and run.quota_state is None:
                    state = None  # Legacy checkpoints have no quota reservations to restore.
                lookahead = LookaheadSchedule(r, curriculum, state)

                def dispatch(slots: list[int]) -> dict[int, EpisodeSpec]:
                    assert lookahead is not None
                    return {i: start(s) for i, s in lookahead.dispatch(slots).items()}

                initial = dispatch(list(range(count)))
                shards = pool.reset([initial[i] for i in range(count)])
            else:
                specs = schedule_ppo(count)
                assignment = OpponentAssignment(
                    [spec.opponent for spec in specs], curriculum.characters, r.workers
                )
                shards = pool.reset([specs[i] for i in assignment.order])

            with RolloutCollector(
                run.model,
                shards,
                r.gamma,
                micro_batch=r.batchSize,
                sink=run.sink,
                refill=(lambda: schedule_ppo(1)[0]) if assignment else None,
                lane_order=assignment.order if assignment else None,
                rebalance=assignment.assign if assignment else None,
                refill_slots=dispatch if lookahead else None,
            ) as collector:
                for _ in range(r.updates):
                    started = perf_counter()
                    batch = reported(collector.collect(r.stepsPerUpdate))
                    if lookahead:
                        run.lookahead_state = lookahead.state_dict()
                    ppo.optimize(run, batch, update_started=started)
        else:
            grouped = GroupedRolloutCollector(run.model, None, r.gamma, r.groupSize, sink=run.sink)
            groups = count // r.groupSize
            for _ in range(r.updates):
                anchors = [resolve(s) for s in curriculum.schedule(groups).take(groups)]
                shards = pool.reset([spec for spec in anchors for _ in range(r.groupSize)])
                grpo.optimize(
                    run, reported(grouped.collect_shards(shards, r.stepsPerUpdate)), r.epochs
                )
    return run.finish()
