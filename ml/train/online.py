"""【ml/train/ 在线训练】复用进程池，按课程补齐结束的对局或创建同起点分组。"""

import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from metrics.sink import MetricSink
from ml.atomic import atomic_output
from ml.networks import Policy
from ml.rollout import GroupedRolloutCollector, RolloutCollector, SubprocessWorkerPool
from ml.rollout.actor import frozen_actor
from ml.rollout.transitions import OUTCOMES, Observation, Transition, TransitionBatch
from ml.rollout.transport import Action, ReadyRows
from ml.rollout.workers import WorkerClient
from ml.sampling import EpisodeSpec
from ml.sampling.league import League
from ml.sampling.opponents import OpponentAssignment

from .curricula import BalancedCurriculum
from .curricula.balanced import LookaheadSchedule
from .grpo import trainer as grpo
from .ppo import trainer as ppo
from .recipes import Recipe
from .run import TrainingRun, publish_actor
from .throttle import apply_threads

WORKER_SCRIPT = Path(__file__).with_name("worker_cli.ts")


type _Opponent = tuple[str, bool]


class _OpponentWorker(WorkerClient):
    """整批收发一次。按对手和起点精确统计局数、决策数，按本批决策占比估算战斗帧。"""

    def __init__(self, client: WorkerClient, league: League | None = None):
        self.client = client
        self.league = league
        self.results: dict[str, Counter[_Opponent]] = {k: Counter() for k in OUTCOMES}
        self.layout = client.layout
        self.semantics = client.semantics
        self.telemetry = None
        self.active: dict[int, _Opponent] = {}
        self.episodes: Counter[_Opponent] = Counter()
        self.decisions: Counter[_Opponent] = Counter()
        self.fighting_frames: defaultdict[_Opponent, float] = defaultdict(float)

    def reset(self, episodes: Mapping[int, EpisodeSpec]) -> dict[int, Observation]:
        observations = self.client.reset(episodes)
        for lane, spec in episodes.items():
            name = f"lua:{spec.difficulty}" if spec.opponent == "lua" else spec.opponent
            key = name, spec.anchor is not None
            self.active[lane] = key
            self.episodes[key] += 1
        return observations

    def submit(self, actions: Sequence[Action]) -> None:
        self.client.submit(actions)

    def receive(self) -> list[Transition]:
        reply = self.client.receive()
        self._account(reply)
        return reply

    def receive_ready(self) -> ReadyRows:
        reply = self.client.receive_ready()
        self._account(reply)
        return reply

    def _account(self, reply: ReadyRows) -> None:
        self.telemetry = self.client.telemetry
        assert self.telemetry is not None
        counts: Counter[_Opponent] = Counter()
        for row in reply:
            key = self.active[row.env_id]
            if row.terminated or row.truncated:
                outcome = row.outcome
                if outcome is None:
                    raise ValueError("Missing opponent outcome")
                self.results[outcome][key] += 1
                if self.league is not None:
                    self.league.record(key[0], outcome)
            self.decisions[key] += 1
            counts[key] += 1

        # 累计占比取到 2^-20 帧，再作差，避免多次累加后总帧数出现浮点误差。
        units = 1 << 20
        seen = allocated = 0
        for key, count in counts.items():
            seen += count
            target = round(self.telemetry.fighting_frames * seen * units / len(reply))
            self.fighting_frames[key] += (target - allocated) / units
            allocated = target


def _opponent_metrics(workers: list[_OpponentWorker]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    names = sorted({name for worker in workers for name, _ in worker.episodes})
    series: list[tuple[str, Sequence[Mapping[_Opponent, float]]]] = [
        ("episodes", [w.episodes for w in workers]),
        ("decisions", [w.decisions for w in workers]),
        ("fighting_frames", [w.fighting_frames for w in workers]),
    ]
    series.extend((key, [w.results[key] for w in workers]) for key in OUTCOMES)
    for metric, counters in series:
        for name in names:
            fresh = sum(c[name, False] for c in counters)
            restored = sum(c[name, True] for c in counters)
            metrics[f"opponent_{metric}.{name}"] = fresh + restored
            metrics[f"opponent_fresh_{metric}.{name}"] = fresh
            metrics[f"opponent_snapshot_{metric}.{name}"] = restored
    return metrics


def online_curriculum(
    recipe: Recipe, creationflags: int = 0
) -> tuple[BalancedCurriculum, list[str]]:
    """由场景层解析旧版来源标签。课程与 worker 共用原池行号，避免过滤后错位。"""
    args = [
        "--learner-char",
        str(recipe.charId),
        "--macro-mode",
        recipe.macroMode,
        "--deck-policy",
        recipe.deckPolicy,
        "--opponent-temperature",
        str(recipe.opponentTemperature),
        "--opponent-planner-mode",
        recipe.opponentPlannerMode,
        "--youmu-planner-mode",
        recipe.youmuPlannerMode,
        "--obs-delay-frames",
        str(recipe.obsDelayFrames),
        "--basic-hold-cadence",
        str(recipe.basicHoldCadence),
        "--hold-cadence",
        str(recipe.holdCadence),
        "--damage-taken-weight",
        str(recipe.damageTakenWeight),
    ]
    if recipe.leagueMembers:
        profiles = {k: asdict(v) for k, v in recipe.leagueMembers.items()}
        args.extend(
            ["--league-members", json.dumps(profiles, ensure_ascii=False, separators=(",", ":"))]
        )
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
        if any(int(row["targetChar"]) != recipe.charId for row in rows):
            raise ValueError("Snapshot learner charId mismatch")
        block_counts = metadata["blockCounts"]
        pool_sha = metadata["poolSha"]
        if recipe.snapshotPoolPath and not rows:
            raise ValueError("Empty training pool")
    if recipe.leagueMembers:
        characters.update({k: v.charId for k, v in recipe.leagueMembers.items()})
    return BalancedCurriculum(recipe, rows, characters, block_counts, pool_sha=pool_sha), args


class _RolloutEvents:
    """Only publish joined batches to the shared sink on the training thread."""

    def __init__(self) -> None:
        self.pending: list[tuple[bool, str, float]] = []

    def increment(self, name: str, amount: float = 1) -> None:
        self.pending.append((True, name, amount))

    def observe(self, name: str, value: float) -> None:
        self.pending.append((False, name, value))

    def flush(self) -> None:
        pass

    def publish(self, sink: MetricSink) -> None:
        for counter, name, value in self.pending:
            (sink.increment if counter else sink.observe)(name, value)
        self.pending.clear()


def _overlap(
    run: TrainingRun,
    collector: RolloutCollector,
    report: Callable[[TransitionBatch], TransitionBatch],
    events: _RolloutEvents,
    abort: Callable[[], None],
    snapshot: Path | None,
) -> None:
    """One speculative rollout. Only the consumed curriculum and RNG reach checkpoints."""
    r = run.recipe
    inference_actor = collector.model
    stream = None
    if run.device.type == "cuda":
        stream = torch.cuda.Stream(device=run.device)  # type: ignore[no-untyped-call]
    generator = collector.generator = torch.Generator(device=run.device)
    generator.manual_seed(r.seed)
    if run.rollout_rng is not None:
        generator.set_state(run.rollout_rng)

    def collect() -> TransitionBatch:
        if stream is None:
            return collector.collect(r.stepsPerUpdate)
        with torch.cuda.stream(stream):
            try:
                return collector.collect(r.stepsPerUpdate)
            finally:
                stream.synchronize()

    def handoff() -> None:
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(run.device))

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo-rollout") as executor:
        try:
            started = perf_counter()
            handoff()
            future = executor.submit(collect)
            for index in range(r.updates):
                batch = report(future.result())
                collector.finish_overlap(batch, run.model)
                events.publish(run.sink)
                run.rollout_rng = generator.get_state()
                if index + 1 < r.updates:
                    # The preceding optimizer and collector have both finished.
                    if index:
                        inference_actor.load_state_dict(run.model.state_dict())
                        # Refresh only between collections, before the next publication.
                        if snapshot is not None:
                            with atomic_output(snapshot) as pending:
                                copyfile(run.writer.run_dir / "actor.json", pending)
                    handoff()
                    future = executor.submit(collect)
                ppo.optimize(run, batch, update_started=started)
                # Consecutive completion timestamps include wait, handoff and drain.
                started = run.update_finished
        except BaseException:
            # Break any blocked pipe reads before the executor joins its thread.
            abort()
            raise


def train_online(
    run: TrainingRun, creationflags: int, *, threads_configured: bool = False
) -> Policy:
    """PPO 保留未结束对局和记忆，GRPO 每批按组复用同一配置。"""
    r = run.recipe
    if not threads_configured:
        apply_threads(run.device, r.workers)
    count = r.workers * r.envsPerWorker
    if r.algorithm == "grpo" and count % r.groupSize:
        raise ValueError("workers * envsPerWorker must be divisible by groupSize")
    curriculum, worker_args = online_curriculum(replace(r, seed=r.seed + run.step), creationflags)
    league = (
        League(r.leagueMembers, r.opponentMix, r.pfsp, run.league_state)
        if r.leagueMembers
        else None
    )
    if league:
        curriculum.opponents = league.pool()
        if run.league_state:
            pending = run.league_state.get("opening", [])
            if len(pending) != len(set(pending)) or not set(pending) <= league.members.keys():
                raise ValueError("Invalid league opening schedule")
            curriculum.opening = list(pending)
        if run.league_state and not run.lookahead_state:
            curriculum.rng.setstate(run.league_state["rng"])
    if run.quota_state is not None:
        curriculum.restore_quota(run.quota_state, new_mix=r.resumeWithNewMix)
    actor = run.writer.run_dir / "actor.json"
    dynamic = "selfplay" in r.opponentMix and not r.frozenOpponents
    if dynamic:
        publish_actor(run.writer.run_dir, run.model, selected=False)

    def resolve(spec: EpisodeSpec) -> EpisodeSpec:
        """将自博弈名称绑定到本次训练导出的模型。"""
        if spec.opponent == "selfplay":
            return replace(spec, opponent="neural:" + str(actor.resolve()))
        if spec.opponent in ("neural", "frozen"):
            raise ValueError("Expected frozenOpponents for neural opponents")
        return spec

    def schedule_ppo(count: int) -> list[EpisodeSpec]:
        return [resolve(spec) for spec in curriculum.schedule(count).take(count)]

    def reported(batch: TransitionBatch) -> TransitionBatch:
        """只有重置、采集均成功后才发布累计对手和快照统计。"""
        metrics = curriculum.snapshots.metrics()
        metrics.update(_opponent_metrics(workers))
        if league:
            curriculum.opponents = league.pool()
            metrics.update({"pfsp_probability." + k: v for k, v in league.weights().items()})
            run.league_state = {
                **league.state_dict(),
                "rng": curriculum.rng.getstate(),
                "opening": curriculum.opening.copy(),
            }
            path = run.writer.run_dir / "league.json"
            with atomic_output(path) as pending:
                pending.write_text(
                    json.dumps(league.state_dict(), ensure_ascii=False, indent=2), encoding="utf8"
                )
        batch.metrics.update(metrics)
        for key, value in metrics.items():
            run.sink.observe("rollout." + key, value)
        run.quota_state = curriculum.quota_state_dict()
        return batch

    with (
        ExitStack() as resources,
        SubprocessWorkerPool(
            r.workers,
            run.model.encoder.layout,
            rewards=r.rewardTerms,
            gamma=r.gamma,
            horizon=r.horizonFrames,
            semantics=r.recurrentSemantics,
            worker_script=WORKER_SCRIPT,
            worker_args=[*worker_args, "--external-reset"],
            creationflags=creationflags,
        ) as pool,
    ):
        snapshot = None
        if dynamic and r.asyncRolloutOverlap:
            folder = resources.enter_context(TemporaryDirectory(dir=run.writer.run_dir))
            snapshot = actor = Path(folder) / "selfplay_actor.json"
            copyfile(run.writer.run_dir / "actor.json", snapshot)
        workers = [_OpponentWorker(client, league) for client in pool.clients]
        pool.clients[:] = workers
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
                    return {i: resolve(s) for i, s in lookahead.dispatch(slots).items()}

                initial = dispatch(list(range(count)))
                shards = pool.reset([initial[i] for i in range(count)])
            else:
                specs = schedule_ppo(count)
                assignment = OpponentAssignment(
                    [spec.opponent for spec in specs], curriculum.characters, r.workers
                )
                shards = pool.reset([specs[i] for i in assignment.order])

            def consume(batch: TransitionBatch) -> TransitionBatch:
                reported(batch)
                if lookahead:
                    run.lookahead_state = lookahead.state_dict()
                if r.asyncRolloutOverlap:
                    run.quota_state = deepcopy(run.quota_state)
                    run.league_state = deepcopy(run.league_state)
                    run.lookahead_state = deepcopy(run.lookahead_state)
                return batch

            events = _RolloutEvents() if r.asyncRolloutOverlap else None
            with RolloutCollector(
                frozen_actor(run.model) if events else run.model,
                shards,
                r.gamma,
                micro_batch=r.batchSize,
                sink=events or run.sink,
                immediate_refill=r.immediateRefill,
                overlap=r.asyncRolloutOverlap,
                refill=(lambda: schedule_ppo(1)[0]) if assignment else None,
                lane_order=assignment.order if assignment else None,
                rebalance=assignment.assign if assignment else None,
                refill_slots=dispatch if lookahead else None,
            ) as collector:
                if events is not None:
                    _overlap(run, collector, consume, events, pool.close, snapshot)
                else:
                    for _ in range(r.updates):
                        started = perf_counter()
                        batch = consume(collector.collect(r.stepsPerUpdate))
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
