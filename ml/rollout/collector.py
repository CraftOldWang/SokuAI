"""【ml/rollout/ 批量采集层】
就绪分片独立推进，采样随机数和训练张量始终按时间及环境编号排列。
分组采集按步缩减已结束的分支，保留旧策略概率、估值和隐藏状态。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from types import TracebackType
from typing import Self, cast

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink, NoopMetricSink
from ml.networks import Policy, PolicyOutput, StateEncoder
from ml.networks.policy import DELAYS, MACROS
from ml.sampling import EpisodeSpec

from .actor import ActorInput, ActorOutput, ReadyActor
from .staging import Staged, Staging
from .subprocess_transport import ReadyWorkers
from .transitions import Observation, Transition, TransitionBatch
from .transport import Action, PacketRow, ReadyRows, Telemetry
from .workers import Shard as Shard  # noqa: PLC0414 - 显式保留 collector.Shard 的类型导出
from .workers import WorkerClient

WORKER_TIMINGS = ("advance_ms", "p1_plan_ms", "opp_plan_ms", "opp_infer_ms")
type _WorkerReply = tuple[ReadyRows, Telemetry | None] | None


@dataclass
class _RolloutStats:
    """累计每个工作进程的实际执行时间及本次采集的对局统计。"""

    sim_ms: list[float]
    worker_timings: dict[str, float] = field(default_factory=dict)
    wins: int = 0
    losses: int = 0
    dealt: float = 0
    taken: float = 0
    fighting_frames: int = 0
    damage_dealt: float = 0
    damage_taken: float = 0
    frames: int = 0
    decisions: int = 0
    completed: int = 0

    def add(self, worker: int, rows: ReadyRows, telemetry: Telemetry | None) -> None:
        """累积步进帧数与耗时，仿真时间由工作进程本身记录。"""
        self.frames += sum(row.duration_frames for row in rows)
        self.decisions += len(rows)
        self.completed += sum(row.terminated or row.truncated for row in rows)
        if telemetry is not None:
            self.sim_ms[worker] += telemetry.sim_ms
            self.wins += telemetry.wins
            self.losses += telemetry.losses
            self.dealt += telemetry.mean_damage_dealt * telemetry.episodes_completed
            self.taken += telemetry.mean_damage_taken * telemetry.episodes_completed
            self.fighting_frames += telemetry.fighting_frames
            self.damage_dealt += telemetry.damage_dealt
            self.damage_taken += telemetry.damage_taken
            for key in WORKER_TIMINGS:
                self.worker_timings[key] = self.worker_timings.get(key, 0) + getattr(telemetry, key)


@dataclass
class _ShardHistory:
    """按自身步号记录分片的输入、输出和返回观测。"""

    state: Tensor
    reset: Sequence[bool]
    rows: list[ReadyRows] = field(default_factory=list)


class _RolloutStorage:
    """按时间与物理列直接写入。交给调用者的批次独占其张量。"""

    def __init__(self, steps: int, lanes: int):
        self.steps = steps
        self.lanes = lanes
        self.data: dict[str, Tensor] = {}

    def write(
        self, key: str, t: int, rows: Tensor, lanes: slice | Tensor, *, fill: int = 0
    ) -> Tensor:
        column = self.data.get(key)
        if column is None:
            column = self.data[key] = rows.new_empty((self.steps, self.lanes, *rows.shape[1:]))
        target = column[t]
        if isinstance(lanes, Tensor):
            target.fill_(fill)
            target.index_copy_(0, lanes, rows)
        else:
            target[lanes].copy_(rows)
        return target


class _ReadyStorage:
    """按就绪顺序暂存输入和输出，在块末一次性恢复各列的物理顺序。"""

    def __init__(self, steps: int, lanes: int, initial: Tensor):
        self.steps = steps
        self.lanes = lanes
        self.data: dict[str, Tensor] = {}
        # 每组 n 行占 2n 个 long，前半放噪声位置，后半按字节放 forced 和 reset。
        # 各组独占切片，直到动作回传和轨迹拼接完成都不会覆盖。
        self.host = torch.zeros(2 * steps * lanes, dtype=torch.long, pin_memory=initial.is_cuda)
        self.positions = self.host.numpy()
        self.flags = self.host.view(torch.bool).numpy()
        self.inputs = (
            self.host
            if initial.device.type == "cpu"
            else torch.empty_like(self.host, device=initial.device)
        )
        self.input_flags = self.inputs.view(torch.bool)
        self.hidden = torch.empty_like(initial)
        self.rows: dict[str, Tensor] = {}

    def prepare(
        self,
        offset: int,
        observations: list[Observation | PacketRow],
        ready: list[int],
        histories: list[_ShardHistory],
        ranges: list[range],
        logical: tuple[int, ...],
        reset_on_round: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """合并本组的索引和标志传输，只有重置行需要清空循环记忆。"""
        n = len(observations)
        start = 2 * offset
        end = start + 2 * n
        flag_start = (start + n) * self.host.element_size()
        positions = slice(start, start + n)
        forced = slice(flag_start, flag_start + n)
        reset = slice(flag_start + n, flag_start + 2 * n)
        self.positions[positions] = [
            len(histories[i].rows) * self.lanes + logical[lane] for i in ready for lane in ranges[i]
        ]
        self.flags[forced] = [o.forced for o in observations]
        resets = [reset for i in ready for reset in histories[i].reset]
        if reset_on_round:
            resets = [reset or o.round_start for reset, o in zip(resets, observations)]
        self.flags[reset] = resets
        if self.inputs is not self.host:
            self.inputs[start:end].copy_(self.host[start:end], non_blocking=True)
        reset_mask = self.input_flags[reset]
        if len(ready) == 1:
            hidden = histories[ready[0]].state
            if any(resets):
                hidden = hidden.masked_fill(reset_mask[:, None], 0)
        else:
            hidden = self.hidden[:n]
            torch.cat([histories[i].state for i in ready], out=hidden)
            if any(resets):
                hidden.masked_fill_(reset_mask[:, None], 0)
        return self.inputs[positions], self.input_flags[forced], reset_mask, hidden

    def record(
        self, offset: int, batch: Staged, forced: Tensor, reset: Tensor, out: ActorOutput
    ) -> Tensor:
        """动作已提交。借用的观测和图输出在同一流上一次写入本组独占的行。"""
        columns = {
            "dense": batch.dense,
            "tokens": batch.tokens,
            "forced": forced,
            "reset": reset,
            "actions": out.actions,
            "state": out.state,
            "log_prob": out.log_prob,
        }
        if out.value.numel():
            columns["value"] = out.value
        if batch.macro_mask is not None:
            columns["macro_mask"] = batch.macro_mask
        if batch.delay_mask is not None:
            columns["delay_mask"] = batch.delay_mask
        if not offset:
            for key in self.rows.keys() - columns.keys():
                del self.rows[key]
                self.data.pop(key, None)
            for key, src in columns.items():
                shape = (self.steps * self.lanes, *src.shape[1:])
                if key not in self.rows or self.rows[key].shape != shape:
                    self.rows[key] = src.new_empty(shape)
                    self.data.pop(key, None)
        group = slice(offset, offset + len(forced))
        # 统一为字节视图，使混合类型的连续列只需一次 CUDA kernel。
        torch._foreach_copy_(
            [self.rows[key][group].view(torch.uint8) for key in columns],
            [src.contiguous().view(torch.uint8) for src in columns.values()],
        )
        return self.rows["state"][group]

    def assemble(self, destinations: list[int]) -> None:
        """每个时间和物理槽位恰好出现一次，无需初始化或逐分片写入。"""
        index = torch.tensor(destinations, dtype=torch.long, pin_memory=self.inputs.is_cuda)
        index = index.to(self.inputs.device, non_blocking=True)
        columns = self.rows.copy()
        actions = columns.pop("actions")
        columns["macro"], columns["delay"] = actions.unbind(1)
        for key, rows in columns.items():
            target = self.data.get(key)
            if target is None:
                target = self.data[key] = rows.new_empty((self.steps, self.lanes, *rows.shape[1:]))
            target.flatten(0, 1).index_copy_(0, index, rows)


@dataclass
class _CriticRollout:
    """保存逻辑列序下需要额外估值的观测，以及块首的独立循环记忆。"""

    initial: Tensor
    truncated: list[tuple[int, int, Observation]] = field(default_factory=list)
    live: list[tuple[int, Observation]] = field(default_factory=list)

    def record(
        self, t: int, lanes: Sequence[int], rows: Sequence[Transition | PacketRow], *, last: bool
    ) -> None:
        for lane, row in zip(lanes, rows):
            if row.truncated:
                assert row.final_obs is not None
                self.truncated.append((t, lane, row.final_obs))
            elif last and not row.terminated:
                self.live.append((lane, row.observation))


class RolloutCollector:
    """协调多个分片的推理和收发，跨多次 collect 调用保留每个环境的记忆。"""

    def __init__(
        self,
        model: Policy,
        shards: Sequence[Shard],
        gamma: float,
        *,
        micro_batch: int = 64,
        sink: MetricSink | None = None,
        timer: CudaEventTimer | None = None,
        refill: Callable[[], EpisodeSpec] | None = None,
        refill_slots: Callable[[list[int]], dict[int, EpisodeSpec]] | None = None,
        asynchronous: bool | None = None,
        immediate_refill: bool = False,
        overlap: bool = False,
        lane_order: Sequence[int] | None = None,
        rebalance: Callable[[dict[int, str]], dict[int, int]] | None = None,
    ):
        """检查分片独占工作进程及客户端布局与循环约定。gamma 是逐帧折扣，micro_batch 决定采样噪声及同步推理的分块。"""
        if (
            not shards
            or any(not s.observations for s in shards)
            or micro_batch < 1
            or not 0 <= gamma <= 1
        ):
            raise ValueError("Invalid rollout configuration")
        if len({id(s.worker) for s in shards}) != len(shards):
            raise ValueError("Each worker must own one shard")
        for s in shards:
            if isinstance(s.worker, WorkerClient) and (
                model.encoder.layout != s.worker.layout
                or model.encoder.semantics != s.worker.semantics
            ):
                raise ValueError("Worker model mismatch")
        self.immediate_refill = immediate_refill
        self.overlap = overlap
        self._deferred: _CriticRollout | None = None
        self._spare: _ReadyStorage | None = None
        self.generator: torch.Generator | None = None
        self.refill = refill
        if refill_slots is not None and (refill is not None or rebalance is not None):
            raise ValueError("Slot refill requires exclusive control of refill assignments")
        self.refill_slots = refill_slots
        self.asynchronous = (
            all(isinstance(s.worker, WorkerClient) for s in shards)
            if asynchronous is None
            else asynchronous
        )
        self.model = model
        self.shards = shards
        self.gamma = gamma
        self.micro_batch = micro_batch
        self.sink = sink or NoopMetricSink()
        self.hidden = model.encoder.initial(sum(len(s.observations) for s in shards))
        size = len(self.hidden)
        critic = model.critic_encoder
        self.critic_hidden = critic.initial(size) if critic is not None else None
        self._logical_lanes = tuple(range(size) if lane_order is None else lane_order)
        if sorted(self._logical_lanes) != list(range(size)):
            raise ValueError("Invalid logical environment order")
        self.rebalance = rebalance
        if self._logical_lanes != tuple(range(size)) and not self.asynchronous:
            raise ValueError("Logical lane permutation requires asynchronous collection")
        self.timer = timer or CudaEventTimer(enabled=self.hidden.is_cuda)
        self._critic_timer = CudaEventTimer(
            enabled=self.critic_hidden is not None and self.hidden.is_cuda
        )
        self._ready_actor = ReadyActor(model, min(micro_batch, len(self.hidden)))
        self._staging = Staging(self.hidden.device, size)
        self._readers: ReadyWorkers[_WorkerReply] | None = None
        self._noise: tuple[Tensor, Tensor] | None = None
        self._physical: _ReadyStorage | None = None
        self._closed = False

        self.pending_reset = torch.zeros(
            len(self.hidden), dtype=torch.bool, device=self.hidden.device
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """停止发起读任务，释放采集器拥有的锁页缓冲区。"""
        self._closed = True
        readers, self._readers = self._readers, None
        if readers is not None:
            readers.close()
        self._staging.close()
        self._noise = None
        self._physical = self._spare = None
        self._deferred = None

    def _bootstrap(
        self,
        observations: Sequence[Observation],
        state: Tensor,
        encoder: StateEncoder | None = None,
    ) -> Tensor:
        """只对截断末帧和采集块末尾仍存活的环境补算估值。"""
        return self._bootstrap_with(self.model, observations, state, encoder)

    def _bootstrap_with(
        self,
        model: Policy,
        observations: Sequence[Observation],
        state: Tensor,
        encoder: StateEncoder | None = None,
    ) -> Tensor:
        device = state.device
        staged = self._staging.borrow(observations, include_masks=False)
        encoder = model.encoder if encoder is None else encoder
        x, _ = encoder(
            staged.dense,
            staged.tokens,
            state,
            round_start=torch.tensor([o.round_start for o in observations], device=device),
            forced=torch.tensor([o.forced for o in observations], device=device),
        )
        values: Tensor = model.value_head(x).squeeze(-1)
        return values

    def _evaluate_critic(
        self, data: dict[str, Tensor], rollout: _CriticRollout, model: Policy
    ) -> tuple[Tensor, Tensor]:
        """按整个采集块展开独立 critic，用未归一化的循环状态补算下一步价值。"""
        encoder = model.critic_encoder
        assert encoder is not None
        states, final_hidden = encoder.sequence_states(
            data["dense"], data["tokens"], rollout.initial, data["reset"], data["forced"]
        )
        values: Tensor = model.value_head(encoder.out_ln(states)).squeeze(-1)
        ended = data["terminated"] | data["truncated"]
        next_values = torch.zeros_like(values)
        next_values[:-1] = values[1:].masked_fill(ended[:-1], 0)
        bootstrap = partial(self._bootstrap_with, model) if self.overlap else self._bootstrap
        if rollout.truncated:
            times, lanes, observations = zip(*rollout.truncated)
            next_values[times, lanes] = bootstrap(observations, states[times, lanes], encoder)
        if rollout.live:
            live_lanes, observations = zip(*rollout.live)
            indices = list(live_lanes)
            next_values[-1, indices] = bootstrap(observations, final_hidden[indices], encoder)

        carry = final_hidden.masked_fill(ended[-1, :, None], 0)
        # 末步回填可能再次换位，下一批按更新后的物理槽位读取记忆。
        if self._logical_lanes != tuple(range(len(carry))):
            carry = carry[list(self._logical_lanes)]
        self.critic_hidden = carry
        return values, next_values

    @torch.no_grad()
    def finish_overlap(self, batch: TransitionBatch, model: Policy) -> None:
        """Called after collection joins and before the next inference stream starts."""
        self._ready_actor.allow_capture = False
        if self._deferred is None:
            return
        started = perf_counter()
        data = {
            key: getattr(batch, key)
            for key in ("dense", "tokens", "reset", "forced", "terminated", "truncated")
        }
        with self._critic_timer.record():
            batch.value, batch.next_value = self._evaluate_critic(data, self._deferred, model)
        self._deferred = None
        elapsed = (perf_counter() - started) * 1000
        if self._critic_timer.enabled:
            elapsed = sum(self._critic_timer.flush(synchronize=True))
        batch.metrics["critic_rollout_ms"] = elapsed
        self.sink.observe("rollout.critic_rollout_ms", elapsed)

    @torch.no_grad()
    def collect(self, steps: int, *, grouped: bool = False) -> TransitionBatch:
        """按时间采集，分组模式只推进各分支首段并跳过价值头。"""
        if self._deferred is not None:
            raise RuntimeError("Finish the previous critic rollout before collecting")
        if self._closed:
            raise RuntimeError("Rollout collector is closed")
        if steps < 1:
            raise ValueError("Expected positive rollout length")
        started = perf_counter()
        if grouped and self._logical_lanes != tuple(range(len(self.hidden))):
            raise ValueError("Grouped rollouts require adjacent logical lanes")
        if (
            not grouped
            and self.asynchronous
            and (
                self.overlap
                or len(self.shards) > 1
                or self._logical_lanes != tuple(range(len(self.hidden)))
            )
        ):
            if self._readers is None:
                self._readers = ReadyWorkers(len(self.shards))
            try:
                return self._collect_ready(steps, started, self._readers)
            except BaseException:
                # Leave pipe shutdown to the worker owner so blocked system reads can exit.
                self._readers.close(wait=False)
                self._readers = None
                self.close()
                raise
        stats = _RolloutStats([0.0] * len(self.shards))
        initial = self.hidden
        device = initial.device
        size = len(initial)
        critic = (
            _CriticRollout(self.critic_hidden)
            if not grouped and self.critic_hidden is not None
            else None
        )
        inline_value = not grouped and critic is None
        storage = _RolloutStorage(steps, size)
        finals: list[list[Observation | None]] = []
        routes = [(s, key) for s in self.shards for key in s.observations]
        active = list(range(size))
        mask_layout = None
        for t in range(steps):
            if not active:
                break
            obs = [routes[i][0].observations[routes[i][1]] for i in active]
            layout = (len(obs[0].macro_mask), len(obs[0].delay_mask))
            if mask_layout is not None and layout != mask_layout:
                raise ValueError("Action mask layout changed during rollout")
            mask_layout = layout
            batch = self._staging.borrow(obs)
            indices = torch.tensor(active, device=device) if len(active) < size else None

            def full(x: Tensor, fill: int = 0, *, lanes: Tensor | None = indices) -> Tensor:
                """仅为已退出的分支补齐矩形批次，保持原始环境列号。"""
                if lanes is None:
                    return x
                return x.new_full((size, *x.shape[1:]), fill).index_copy_(0, lanes, x)

            def add(
                key: str, x: Tensor, fill: int = 0, *, step: int = t, lanes: Tensor | None = indices
            ) -> None:
                """将当前时间步的数据按原始环境列号写入批次。"""
                storage.write(key, step, x, slice(None) if lanes is None else lanes, fill=fill)

            reset = self.pending_reset if indices is None else self.pending_reset[indices]
            flags = torch.tensor(
                [[o.round_start for o in obs], [o.forced for o in obs]],
                dtype=torch.bool,
                pin_memory=device.type == "cuda",
            ).to(device, non_blocking=True)
            if self.model.encoder.semantics["resetOnRound"]:
                reset = reset | flags[0]
            forced = flags[1]
            hidden = self.hidden if indices is None else self.hidden[indices]
            hidden = hidden.masked_fill(reset[:, None], 0)
            add("dense", batch.dense)
            add("tokens", batch.tokens)
            add("forced", forced)
            add("reset", reset)
            add("valid", torch.ones_like(reset))
            if batch.macro_mask is not None:
                add("macro_mask", batch.macro_mask, 1)
            if batch.delay_mask is not None:
                add("delay_mask", batch.delay_mask, 1)
            predictions: list[tuple[PolicyOutput, Tensor]] = []
            parts: dict[str, list[Tensor]] = {}
            with self.timer.record():
                for start in range(0, len(obs), self.micro_batch):
                    sl = slice(start, start + self.micro_batch)
                    out = self.model.infer(
                        batch.dense[sl],
                        batch.tokens[sl],
                        hidden[sl],
                        forced=forced[sl],
                        macro_mask=batch.macro_mask[sl] if batch.macro_mask is not None else None,
                        delay_mask=batch.delay_mask[sl] if batch.delay_mask is not None else None,
                        sample=True,
                        critic=inline_value,
                    )
                    delay = torch.multinomial(out.delay_logits.softmax(-1), 1).squeeze(1)
                    parts.setdefault("macro", []).append(out.macro)
                    parts.setdefault("delay", []).append(delay)
                    predictions.append((out, delay))
                    parts.setdefault("state", []).append(out.hidden)
                    if inline_value:
                        parts.setdefault("value", []).append(out.value)
            outputs = {k: v[0] if len(v) == 1 else torch.cat(v) for k, v in parts.items()}
            state = outputs.pop("state")
            for name, x in outputs.items():
                add(name, x)
            actions = self._ready_actor.read_actions(
                torch.stack((outputs["macro"], outputs["delay"]), -1)
            )
            requests: dict[int, list[tuple[int, int, int]]] = {}
            for lane, (macro, bucket) in zip(active, actions):
                shard, env_id = routes[lane]
                requests.setdefault(id(shard), []).append((env_id, macro, bucket))
            ready = [(i, s) for i, s in enumerate(self.shards) if id(s) in requests]
            for _, shard in ready:
                shard.worker.submit(requests[id(shard)])
            # 动作已经送出，保留原有微批次和采样顺序，在工作进程仿真时补算联合概率。
            probabilities = [prediction.log_prob(bucket) for prediction, bucket in predictions]
            add(
                "log_prob",
                probabilities[0] if len(probabilities) == 1 else torch.cat(probabilities),
            )
            rows: list[Transition] = []
            lane = 0
            for index, shard in ready:
                reply, telemetry = self._receive(index, requests[id(shard)])
                if (
                    (self.refill is not None or self.refill_slots is not None)
                    and not grouped
                    and isinstance(shard.worker, WorkerClient)
                ):
                    ended = [
                        (active[lane + j], row.env_id)
                        for j, row in enumerate(reply)
                        if row.terminated or row.truncated
                    ]
                    if self.refill_slots is not None and ended:
                        assignments = self._specs_for_slots([slot for slot, _ in ended])
                        refill = {env_id: assignments[slot] for slot, env_id in ended}
                    elif self.refill is not None:
                        refill = {env_id: self.refill() for _, env_id in ended}
                    else:
                        refill = {}
                    if refill:
                        self._reset(index, refill)
                lane += len(reply)
                stats.add(index, reply, telemetry)
                rows.extend(reply)

            end_obs: list[Observation | None] = [None] * size
            for i, row in zip(active, rows):
                end_obs[i] = row.final_obs
            finals.append(end_obs)
            for name, dtype in (
                ("reward", torch.float32),
                ("discount", torch.float32),
                ("duration_frames", torch.long),
                ("terminated", torch.bool),
                ("truncated", torch.bool),
            ):
                # 同一流上的后续计算按序读取，避免每列单独等待主机到设备的传输。
                column = torch.tensor(
                    [getattr(r, name) for r in rows], dtype=dtype, pin_memory=device.type == "cuda"
                )
                add(name, column.to(device, non_blocking=True))
            self.pending_reset = storage.data["terminated"][t] | storage.data["truncated"][t]
            self.hidden = full(state).masked_fill(self.pending_reset[:, None], 0)
            if critic is not None:
                critic.record(t, active, rows, last=t == steps - 1)
            elif inline_value:
                extra = [
                    i
                    for i, r in enumerate(rows)
                    if r.truncated or (t == steps - 1 and not r.terminated)
                ]
                bootstrap = initial.new_zeros(size)
                if extra:
                    observations = [rows[i].final_obs or rows[i].observation for i in extra]
                    bootstrap[extra] = self._bootstrap(observations, state[extra])
                add("bootstrap", bootstrap)
            if grouped:
                active = [i for i, r in zip(active, rows) if not (r.terminated or r.truncated)]
            self.sink.increment("rollout.frames", sum(r.duration_frames for r in rows))
            for reading in self.timer.poll_ready():
                self.sink.observe("rollout.cuda_ms", reading)

        data = {key: value[: len(finals)] for key, value in storage.data.items()}
        return self._finish(data, finals, initial, stats, started, grouped=grouped, critic=critic)

    def _receive(
        self, index: int, actions: Sequence[Action]
    ) -> tuple[list[Transition], Telemetry | None]:
        """读取分片的步进回包，仅更新本分片的环境观测。"""
        shard = self.shards[index]
        reply = shard.worker.receive()
        if [r.env_id for r in reply] != [a[0] for a in actions]:
            raise ValueError("Worker returned wrong environment order")
        for row in reply:
            row.validate(self.gamma)
            shard.observations[row.env_id] = row.observation
        if not isinstance(shard.worker, WorkerClient):
            return reply, None
        telemetry = shard.worker.telemetry
        assert telemetry is not None
        return reply, telemetry

    def _receive_ready(
        self, index: int, actions: Sequence[Action], last: bool
    ) -> tuple[ReadyRows, Telemetry | None]:
        shard = self.shards[index]
        if not isinstance(shard.worker, WorkerClient):
            return self._receive(index, actions)
        rows = shard.worker.receive_ready()
        if len(rows) != len(actions):
            raise ValueError("Worker returned wrong environment order")
        for row, action in zip(rows, actions, strict=True):
            if row.env_id != action[0]:
                raise ValueError("Worker returned wrong environment order")
            if isinstance(row, PacketRow):
                if not math.isclose(
                    row.discount, self.gamma**row.duration_frames, rel_tol=1e-6, abs_tol=1e-8
                ):
                    raise ValueError("Discount mismatch")
                if not last:
                    continue
            else:
                row.validate(self.gamma)
            shard.observations[row.env_id] = row.observation
        return rows, shard.worker.telemetry

    def _reset(self, index: int, episodes: dict[int, EpisodeSpec]) -> None:
        """重置完成的环境，使回包队列将本分片重新标记为就绪。"""
        shard = self.shards[index]
        assert isinstance(shard.worker, WorkerClient)
        shard.observations.update(shard.worker.reset(episodes))

    def _sampling_noise(self, steps: int, initial: Tensor) -> tuple[Tensor, Tensor]:
        """按原时间和微批次顺序生成 multinomial 单样本使用的指数噪声。"""
        size = len(initial)
        if self._noise is None or len(self._noise[0]) != steps:
            self._noise = (
                initial.new_empty((steps, size, MACROS)),
                initial.new_empty((steps, size, DELAYS)),
            )
        macro, delay = self._noise
        for t in range(steps):
            for start in range(0, size, self.micro_batch):
                sl = slice(start, start + self.micro_batch)
                macro[t, sl].exponential_(generator=self.generator)
                delay[t, sl].exponential_(generator=self.generator)
        return macro.view(-1, MACROS), delay.view(-1, DELAYS)

    def _specs_for_slots(self, slots: list[int]) -> dict[int, EpisodeSpec]:
        assert self.refill_slots is not None
        specs = self.refill_slots(sorted(slots))
        if specs.keys() != set(slots):
            raise ValueError("Invalid slot refill assignments")
        return specs

    def _refill_at(
        self,
        t: int,
        ended: list[tuple[int, int, int]],
        orders: list[tuple[int, ...]],
    ) -> dict[int, dict[int, EpisodeSpec]]:
        """按原始列序抽样，再在本步空出的槽位间调整对手开销。"""
        refills: dict[int, dict[int, EpisodeSpec]] = {}
        slots = {lane: (i, env_id) for lane, i, env_id in ended}
        if self.refill_slots is not None:
            for lane, spec in self._specs_for_slots(list(slots)).items():
                i, env_id = slots[lane]
                refills.setdefault(i, {})[env_id] = spec
            return refills
        assert self.refill is not None
        logical = self._logical_lanes
        sampled = {lane: self.refill() for lane in sorted(slots, key=logical.__getitem__)}
        placement = {lane: lane for lane in slots}
        if self.rebalance is not None:
            placement = self.rebalance({lane: s.opponent for lane, s in sampled.items()})
            if placement.keys() != slots.keys() or set(placement.values()) != slots.keys():
                raise ValueError("Invalid refill permutation")
        updated = list(logical)
        for dest, source in placement.items():
            i, env_id = slots[dest]
            refills.setdefault(i, {})[env_id] = sampled[source]
            updated[dest] = logical[source]
        if tuple(updated) != logical:
            self._logical_lanes = tuple(updated)
            if self.immediate_refill:
                for step in range(t + 1, len(orders)):
                    order = list(orders[step])
                    for dest in placement:
                        order[dest] = updated[dest]
                    orders[step] = tuple(order)
            else:
                orders[t + 1 :] = [self._logical_lanes] * (len(orders) - t - 1)
        return refills

    def _collect_ready(
        self,
        steps: int,
        started: float,
        readers: ReadyWorkers[_WorkerReply],
    ) -> TransitionBatch:
        """每批推进所有已就绪分片，再按原有环境列序拼接独立轨迹。"""
        initial = self.hidden
        size = len(initial)
        stats = _RolloutStats([0.0] * len(self.shards))
        ranges: list[range] = []
        histories: list[_ShardHistory] = []
        resets = self.pending_reset.tolist()
        offset = 0
        for shard in self.shards:
            end = offset + len(shard.observations)
            ranges.append(range(offset, end))
            histories.append(_ShardHistory(initial[offset:end], resets[offset:end]))
            offset = end
        macro_noise, delay_noise = self._sampling_noise(steps, initial)
        storage = self._physical
        if storage is None or storage.steps != steps:
            storage = _ReadyStorage(steps, size, initial)
        self._physical = None
        destinations: list[int] = []
        ready = list(range(len(self.shards)))
        remaining = len(ready) * steps
        # 每次换位只影响下一步，已经写入的轨迹沿用当时的物理列号。
        orders = [self._logical_lanes] * steps
        pending_reset: dict[int, list[tuple[int, int, int]]] = {}
        resetting = 0
        mask_layout = None
        while remaining or resetting:
            if ready:
                observations: list[Observation | PacketRow] = []
                for index in ready:
                    previous = histories[index].rows
                    if previous and isinstance(previous[-1][0], PacketRow):
                        # A fixed-size reply always contains the entire shard in route order.
                        observations.extend(cast(Sequence[PacketRow], previous[-1]))
                    else:
                        observations.extend(self.shards[index].observations.values())
                first_obs = observations[0]
                layout = (
                    (MACROS, MACROS)
                    if isinstance(first_obs, PacketRow)
                    else (len(first_obs.macro_mask), len(first_obs.delay_mask))
                )
                if mask_layout is not None and layout != mask_layout:
                    raise ValueError("Action mask layout changed during rollout")
                mask_layout = layout
                batch = self._staging.borrow_ready(observations)
                positions, forced, reset, hidden = storage.prepare(
                    len(destinations),
                    observations,
                    ready,
                    histories,
                    ranges,
                    self._logical_lanes,
                    self.model.encoder.semantics["resetOnRound"],
                )
                with self.timer.record():
                    out = self._ready_actor.replay(
                        ActorInput(
                            batch.dense,
                            batch.tokens,
                            hidden,
                            forced,
                            macro_noise.index_select(0, positions),
                            delay_noise.index_select(0, positions),
                            batch.macro_mask,
                            batch.delay_mask,
                        )
                    )
                actions = self._ready_actor.read_actions(out.actions)
                offset = 0
                for i in ready:
                    end = offset + len(ranges[i])
                    request = [
                        (env_id, m, d)
                        for env_id, (m, d) in zip(self.shards[i].observations, actions[offset:end])
                    ]
                    self.shards[i].worker.submit(request)
                    last = len(histories[i].rows) + 1 == steps
                    readers.submit(i, partial(self._receive_ready, i, request, last))
                    offset = end
                state = storage.record(len(destinations), batch, forced, reset, out)
                offset = 0
                for i in ready:
                    end = offset + len(ranges[i])
                    history = histories[i]
                    history.state = state[offset:end]
                    first = len(history.rows) * size + ranges[i].start
                    destinations.extend(range(first, first + len(ranges[i])))
                    offset = end
                for reading in self.timer.poll_ready():
                    self.sink.observe("rollout.cuda_ms", reading)
            ready = []
            for i, reply in readers.receive():
                history = histories[i]
                if reply is None:
                    resetting -= 1
                    if len(history.rows) < steps:
                        ready.append(i)
                    continue
                rows, telemetry = reply
                stats.add(i, rows, telemetry)
                t = len(history.rows)
                history.rows.append(rows)
                history.reset = [r.terminated or r.truncated for r in rows]
                remaining -= 1
                if (
                    (self.refill is not None or self.refill_slots is not None)
                    and telemetry is not None
                    and any(history.reset)
                ):
                    pending_reset.setdefault(t, []).extend(
                        (lane, i, row.env_id)
                        for lane, row, ended in zip(ranges[i], rows, history.reset)
                        if ended
                    )
                    continue
                if len(history.rows) < steps:
                    ready.append(i)
            if pending_reset:
                # 只有等待补局的分片暂停。随机序列按原时间和环境列序消耗。
                known = (
                    steps
                    if self.immediate_refill
                    else min(len(history.rows) for history in histories)
                )
                for t in sorted(t for t in pending_reset if t < known):
                    refills = self._refill_at(t, pending_reset.pop(t), orders)
                    for i, specs in refills.items():
                        readers.submit(i, partial(self._reset, i, specs))
                        resetting += 1
            ready.sort()

        storage.assemble(destinations)
        return self._assemble_ready(storage, histories, orders, initial, stats, started)

    def _assemble_ready(
        self,
        storage: _ReadyStorage,
        histories: list[_ShardHistory],
        orders: list[tuple[int, ...]],
        initial: Tensor,
        stats: _RolloutStats,
        started: float,
    ) -> TransitionBatch:
        """拼接工作进程的轨迹并逐步恢复逻辑列序。"""
        device = initial.device
        steps, size = len(orders), len(initial)
        pin = device.type == "cuda"
        data = storage.data.copy()
        state = data.pop("state")
        rows_by_time = [
            [row for history in histories for row in history.rows[t]] for t in range(steps)
        ]
        for rows in rows_by_time:
            self.sink.increment("rollout.frames", sum(r.duration_frames for r in rows))
        for key, dtype in (
            ("reward", torch.float32),
            ("discount", torch.float32),
            ("duration_frames", torch.long),
            ("terminated", torch.bool),
            ("truncated", torch.bool),
        ):
            data[key] = torch.tensor(
                [[getattr(row, key) for row in rows] for rows in rows_by_time],
                dtype=dtype,
                pin_memory=pin,
            ).to(device, non_blocking=True)
        self.pending_reset = data["terminated"][-1] | data["truncated"][-1]
        self.hidden = state[-1].masked_fill(self.pending_reset[:, None], 0)
        data["valid"] = torch.ones_like(data["reset"])
        critic = _CriticRollout(self.critic_hidden) if self.critic_hidden is not None else None
        if critic is not None:
            for t, (order, rows) in enumerate(zip(orders, rows_by_time)):
                critic.record(t, order, rows, last=t == steps - 1)
        else:
            data["bootstrap"] = initial.new_zeros((steps, size))
            extra = [
                (t, i, r)
                for t, rows in enumerate(rows_by_time)
                for i, r in enumerate(rows)
                if r.truncated or (t == steps - 1 and not r.terminated)
            ]
            for start in range(0, len(extra), self.micro_batch):
                selected = extra[start : start + self.micro_batch]
                times, lanes, ends = zip(*selected)
                values = self._bootstrap(
                    [r.final_obs or r.observation for r in ends], state[times, lanes]
                )
                data["bootstrap"][times, lanes] = values
        finals = [[row.final_obs for row in rows] for rows in rows_by_time]
        # 在逻辑列序下计算 next_value，保持 PPO 和冻结参考模型的记忆对齐。
        identity = tuple(range(size))
        if any(order != identity for order in orders):
            restore = [sorted(range(size), key=order.__getitem__) for order in orders]
            physical = torch.tensor(restore, device=device)
            times_index = torch.arange(steps, device=device)[:, None]
            data = {key: values[times_index, physical] for key, values in data.items()}
            finals = [[rows[i] for i in indices] for rows, indices in zip(finals, restore)]
            initial = initial.index_select(0, physical[0])
            if critic is not None:
                critic.initial = critic.initial.index_select(0, physical[0])
        else:
            # 原序返回时只有内部记忆不外借。重排列时可复用全部物理列。
            storage.data = {"state": state}
        if self.overlap:
            self._physical, self._spare = self._spare, storage
        else:
            self._physical = storage
        return self._finish(data, finals, initial, stats, started, grouped=False, critic=critic)

    def _finish(
        self,
        data: dict[str, Tensor],
        finals: list[list[Observation | None]],
        initial: Tensor,
        stats: _RolloutStats,
        started: float,
        *,
        grouped: bool,
        critic: _CriticRollout | None,
    ) -> TransitionBatch:
        """组装时间优先训练批次及单次采集的统计。"""
        critic_ms = 0.0
        if grouped:
            value = next_value = initial.new_empty(0)
        elif critic is not None and self.overlap:
            self._deferred = critic
            value = next_value = initial.new_empty(0)
        elif critic is not None:
            critic_started = perf_counter()
            with self._critic_timer.record():
                value, next_value = self._evaluate_critic(data, critic, self.model)
            critic_ms = (perf_counter() - critic_started) * 1000
        else:
            value = data["value"]
            next_value = data["bootstrap"]
            next_value[:-1] = torch.where(
                data["terminated"][:-1] | data["truncated"][:-1], next_value[:-1], value[1:]
            )
        self.sink.increment("rollout.decisions", stats.decisions)
        for reading in self.timer.flush(synchronize=True):
            self.sink.observe("rollout.cuda_ms", reading)
        if self._critic_timer.enabled:
            critic_ms = sum(self._critic_timer.flush(synchronize=True))
        elapsed = perf_counter() - started
        worker_sim_ms = sum(stats.sim_ms)
        imbalance_ratio = (
            max(stats.sim_ms) * len(stats.sim_ms) / worker_sim_ms if worker_sim_ms else 1.0
        )
        metrics = {
            "rollout_ms": elapsed * 1000,
            "worker_sim_ms": worker_sim_ms,
            "worker_imbalance_ratio": imbalance_ratio,
            "fps": stats.frames / max(elapsed, 1e-9),
            "frames": float(stats.frames),
            "decisions": float(stats.decisions),
            "episodes_completed": float(stats.completed),
            "wins": float(stats.wins),
            "losses": float(stats.losses),
            "win_rate": stats.wins / max(1, stats.wins + stats.losses),
            "mean_damage_dealt": stats.dealt / max(1, stats.completed),
            "mean_damage_taken": stats.taken / max(1, stats.completed),
            "fighting_frames": float(stats.fighting_frames),
            "damage_dealt_per_1k": 1000 * stats.damage_dealt / max(1, stats.fighting_frames),
            "damage_taken_per_1k": 1000 * stats.damage_taken / max(1, stats.fighting_frames),
            "mean_reward": float(data["reward"].sum()) / stats.decisions,
        }
        if critic is not None and not self.overlap:
            metrics["critic_rollout_ms"] = critic_ms
        for key, metric in metrics.items():
            if key not in ("frames", "decisions"):
                self.sink.observe("rollout." + key, metric)
        for key in WORKER_TIMINGS:
            metric = stats.worker_timings.get(key, 0.0)
            metrics[key] = metric
            self.sink.observe("worker." + key, metric)
        self.sink.flush()
        return TransitionBatch(
            reward=data["reward"],
            duration_frames=data["duration_frames"],
            discount=data["discount"],
            terminated=data["terminated"],
            truncated=data["truncated"],
            final_obs=finals,
            dense=data["dense"],
            tokens=data["tokens"],
            hidden=initial,
            macro=data["macro"],
            delay=data["delay"],
            log_prob=data["log_prob"],
            value=value,
            next_value=next_value,
            macro_mask=data.get("macro_mask"),
            delay_mask=data.get("delay_mask"),
            reset=data["reset"],
            forced=data["forced"],
            valid=data["valid"],
            metrics=metrics,
            critic_hidden=critic.initial if critic is not None else None,
        )
