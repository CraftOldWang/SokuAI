"""【ml/train/ 在线训练】复用进程池，按课程补齐结束的对局或创建同起点分组。"""

from dataclasses import replace
from pathlib import Path

from ml.networks import Policy, export_weights
from ml.rollout import GroupedRolloutCollector, RolloutCollector, SubprocessWorkerPool
from ml.sampling import EpisodeSpec

from .curricula import BalancedCurriculum
from .grpo import trainer as grpo
from .ppo import trainer as ppo
from .run import TrainingRun


def train_online(run: TrainingRun, creationflags: int) -> Policy:
    """PPO 保留未结束对局和记忆，GRPO 每批按组复用同一配置。"""
    r = run.recipe
    count = r.workers * r.envsPerWorker
    if r.algorithm == "grpo" and count % r.groupSize:
        raise ValueError("workers * envsPerWorker must be divisible by groupSize")
    curriculum = BalancedCurriculum(replace(r, seed=r.seed + run.step))
    actor = run.writer.run_dir / "actor.json"
    if "selfplay" in r.opponentMix and not r.frozenOpponents:
        export_weights(run.model, actor)

    def sample() -> EpisodeSpec:
        spec = curriculum.schedule(1).take(1)[0]
        if spec.opponent in ("selfplay", "neural", "frozen"):
            if r.frozenOpponents:
                path = Path(curriculum.rng.choice(r.frozenOpponents))
            elif spec.opponent == "selfplay":
                path = actor
            else:
                raise ValueError("Expected frozenOpponents for neural opponents")
            return replace(spec, opponent="neural:" + str(path.resolve()))
        return spec

    with SubprocessWorkerPool(
        r.workers,
        run.model.encoder.layout,
        rewards=r.rewardTerms,
        gamma=r.gamma,
        horizon=r.horizonFrames,
        semantics=r.recurrentSemantics,
        snapshots=r.snapshotPoolPath,
        creationflags=creationflags,
    ) as pool:
        if r.algorithm == "ppo":
            shards = pool.reset([sample() for _ in range(count)])
            collector = RolloutCollector(
                run.model,
                shards,
                r.gamma,
                micro_batch=r.batchSize,
                sink=run.sink,
                refill=sample,
            )
            for _ in range(r.updates):
                ppo.optimize(run, collector.collect(r.stepsPerUpdate), r.epochs)
        else:
            grouped = GroupedRolloutCollector(run.model, None, r.gamma, r.groupSize, sink=run.sink)
            for _ in range(r.updates):
                anchors = [sample() for _ in range(count // r.groupSize)]
                shards = pool.reset([spec for spec in anchors for _ in range(r.groupSize)])
                grpo.optimize(run, grouped.collect_shards(shards, r.stepsPerUpdate), r.epochs)
    return run.finish()
