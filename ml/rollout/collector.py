"""【ml/rollout/ 批量采集层】
合并各分片观测送入策略，动作发出后与仿真并行计算对数概率，再按环境顺序收回结果。
从工作进程取得奖励和帧数，为训练器准备旧策略概率、估值和隐藏状态。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter
from dataclasses import dataclass

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink, NoopMetricSink
from ml.networks import Policy, PolicyOutput
from ml.sampling import EpisodeSpec

from .staging import stage
from .transitions import Observation, Transition, TransitionBatch
from .workers import Worker, WorkerClient


@dataclass
class Shard:
    """一个工作进程及其按环境编号保存的当前观测，字典顺序决定隐藏状态的行序。"""

    worker: Worker
    observations: dict[int, Observation]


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
    ):
        """检查分片独占工作进程及客户端布局与循环约定。gamma 是逐帧折扣，micro_batch 限制单次推理行数。"""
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
        self.refill = refill
        self.model = model
        self.shards = shards
        self.gamma = gamma
        self.micro_batch = micro_batch
        self.sink = sink or NoopMetricSink()
        self.hidden = model.encoder.initial(sum(len(s.observations) for s in shards))
        self.timer = timer or CudaEventTimer(enabled=self.hidden.is_cuda)

        self.pending_reset = torch.zeros(
            len(self.hidden), dtype=torch.bool, device=self.hidden.device
        )

    def _bootstrap(self, observations: list[Observation], state: Tensor) -> Tensor:
        """只对截断末帧和采集块末尾仍存活的环境补算估值。"""
        device = state.device
        staged = stage(observations, device, include_masks=False)
        x, _ = self.model.encoder(
            staged.dense,
            staged.tokens,
            state,
            round_start=torch.tensor([o.round_start for o in observations], device=device),
            forced=torch.tensor([o.forced for o in observations], device=device),
        )
        values: Tensor = self.model.value_head(x).squeeze(-1)
        return values

    @torch.no_grad()
    def collect(self, steps: int, *, grouped: bool = False) -> TransitionBatch:
        """按时间采集，分组模式只推进各分支首段并跳过价值头。"""
        if steps < 1:
            raise ValueError("Expected positive rollout length")
        started = perf_counter()
        frames = wins = losses = completed = decisions = 0
        sim_ms = dealt = taken = 0.0
        initial = self.hidden
        device = initial.device
        size = len(initial)
        history: dict[str, list[Tensor]] = {}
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
            batch = stage(obs, device)
            indices = torch.tensor(active, device=device) if len(active) < size else None

            def full(x: Tensor, fill: int = 0) -> Tensor:
                """仅为已退出的分支补齐矩形批次，保持原始环境列号。"""
                if indices is None:
                    return x
                return x.new_full((size, *x.shape[1:]), fill).index_copy_(0, indices, x)

            def add(key: str, x: Tensor, fill: int = 0) -> None:
                """将当前时间步的数据按原始环境列号写入批次。"""
                history.setdefault(key, []).append(full(x, fill))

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
                        critic=not grouped,
                    )
                    delay = torch.multinomial(out.delay_logits.softmax(-1), 1).squeeze(1)
                    parts.setdefault("macro", []).append(out.macro)
                    parts.setdefault("delay", []).append(delay)
                    predictions.append((out, delay))
                    parts.setdefault("state", []).append(out.hidden)
                    if not grouped:
                        parts.setdefault("value", []).append(out.value)
            outputs = {k: v[0] if len(v) == 1 else torch.cat(v) for k, v in parts.items()}
            state = outputs.pop("state")
            for name, x in outputs.items():
                add(name, x)
            actions = torch.stack((outputs["macro"], outputs["delay"]), -1).tolist()
            requests: dict[int, list[tuple[int, int, int]]] = {}
            for lane, (macro, bucket) in zip(active, actions):
                shard, env_id = routes[lane]
                requests.setdefault(id(shard), []).append((env_id, macro, bucket))
            ready = [s for s in self.shards if id(s) in requests]
            for shard in ready:
                shard.worker.submit(requests[id(shard)])
            # 动作已经送出，保留原有微批次和采样顺序，在工作进程仿真时补算联合概率。
            probabilities = [prediction.log_prob(bucket) for prediction, bucket in predictions]
            add(
                "log_prob",
                probabilities[0] if len(probabilities) == 1 else torch.cat(probabilities),
            )
            rows: list[Transition] = []
            for shard in ready:
                reply = shard.worker.receive()
                if [r.env_id for r in reply] != [a[0] for a in requests[id(shard)]]:
                    raise ValueError("Worker returned wrong environment order")
                for row in reply:
                    row.validate(self.gamma)
                    shard.observations[row.env_id] = row.observation
                if isinstance(shard.worker, WorkerClient):
                    stats = shard.worker.telemetry
                    assert stats is not None
                    sim_ms += stats.sim_ms
                    wins += stats.wins
                    losses += stats.losses
                    dealt += stats.mean_damage_dealt * stats.episodes_completed
                    taken += stats.mean_damage_taken * stats.episodes_completed
                    if self.refill and not grouped:
                        refill = {
                            r.env_id: self.refill() for r in reply if r.terminated or r.truncated
                        }
                        if refill:
                            shard.observations.update(shard.worker.reset(refill))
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
            self.pending_reset = history["terminated"][-1] | history["truncated"][-1]
            self.hidden = full(state).masked_fill(self.pending_reset[:, None], 0)
            if not grouped:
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
            decisions += len(rows)
            live = [i for i, r in zip(active, rows) if not (r.terminated or r.truncated)]
            completed += len(rows) - len(live)
            if grouped:
                active = live
            count = sum(r.duration_frames for r in rows)
            frames += count
            self.sink.increment("rollout.frames", count)
            for reading in self.timer.poll_ready():
                self.sink.observe("rollout.cuda_ms", reading)

        data = {key: torch.stack(values) for key, values in history.items()}
        if grouped:
            value = next_value = initial.new_empty(0)
        else:
            value = data["value"]
            next_value = data["bootstrap"]
            next_value[:-1] = torch.where(
                data["terminated"][:-1] | data["truncated"][:-1], next_value[:-1], value[1:]
            )
        self.sink.increment("rollout.decisions", decisions)
        for reading in self.timer.flush(synchronize=True):
            self.sink.observe("rollout.cuda_ms", reading)
        elapsed = perf_counter() - started
        metrics = {
            "rollout_ms": elapsed * 1000,
            "worker_sim_ms": sim_ms,
            "fps": frames / max(elapsed, 1e-9),
            "frames": float(frames),
            "decisions": float(decisions),
            "episodes_completed": float(completed),
            "wins": float(wins),
            "losses": float(losses),
            "win_rate": wins / max(1, wins + losses),
            "mean_damage_dealt": dealt / max(1, completed),
            "mean_damage_taken": taken / max(1, completed),
            "mean_reward": float(data["reward"].sum()) / decisions,
        }
        for key, metric in metrics.items():
            if key not in ("frames", "decisions"):
                self.sink.observe("rollout." + key, metric)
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
        )
