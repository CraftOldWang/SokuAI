from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from metrics.cuda_timer import CudaEventTimer
from metrics.sink import MetricSink, NoopMetricSink
from ml.networks import Policy

from .staging import stage
from .transitions import Observation, TransitionBatch
from .workers import Worker, WorkerClient


@dataclass
class Shard:
    """One independently pipelined worker and its reset observations."""

    worker: Worker
    observations: dict[int, Observation]


class RolloutCollector:
    def __init__(
        self,
        model: Policy,
        shards: Sequence[Shard],
        gamma: float,
        *,
        micro_batch: int = 64,
        sink: MetricSink | None = None,
        timer: CudaEventTimer | None = None,
    ):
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
        self.model = model
        self.shards = shards
        self.gamma = gamma
        self.micro_batch = micro_batch
        self.sink = sink or NoopMetricSink()
        self.hidden = model.encoder.initial(sum(len(s.observations) for s in shards))
        self.timer = timer or CudaEventTimer(enabled=self.hidden.is_cuda)

    @torch.no_grad()
    def collect(self, steps: int) -> TransitionBatch:
        if steps < 1:
            raise ValueError("Expected positive rollout length")
        device = self.hidden.device
        history: dict[str, list[Tensor]] = {}
        finals: list[Observation | None] = []

        def add(key: str, value: Tensor) -> None:
            history.setdefault(key, []).append(value)

        mask_layout: tuple[int, int] | None = None
        for _ in range(steps):
            # Dispatch each shard before inferring the next. Do not wait for a reply here.
            start = 0
            for shard in self.shards:
                ids = list(shard.observations)
                actions: list[tuple[int, int, int]] = []
                for i in range(0, len(ids), self.micro_batch):
                    keys = ids[i : i + self.micro_batch]
                    obs = [shard.observations[k] for k in keys]
                    layout = (len(obs[0].macro_mask), len(obs[0].delay_mask))
                    if mask_layout is not None and layout != mask_layout:
                        raise ValueError("Action mask layout changed during rollout")
                    mask_layout = layout
                    batch = stage(obs, device)
                    hidden = self.hidden[start : start + len(keys)]
                    if self.model.encoder.semantics["resetOnRound"]:
                        hidden = hidden.masked_fill(
                            torch.tensor([o.round_start for o in obs], device=device)[:, None], 0
                        )
                    with self.timer.record():
                        output = self.model.infer(
                            batch.dense,
                            batch.tokens,
                            hidden,
                            macro_mask=batch.macro_mask,
                            delay_mask=batch.delay_mask,
                            sample=True,
                        )
                        delay = torch.multinomial(output.delay_logits.softmax(-1), 1).squeeze(1)
                        logp = output.log_prob(delay)
                    add("dense", batch.dense)
                    add("tokens", batch.tokens)
                    add("hidden", hidden)
                    add("state", output.hidden)
                    add("macro", output.macro)
                    add("delay", delay)
                    add("log_prob", logp)
                    add("value", output.value)
                    if batch.macro_mask is not None:
                        add("macro_mask", batch.macro_mask)
                    if batch.delay_mask is not None:
                        add("delay_mask", batch.delay_mask)
                    actions.extend(zip(keys, output.macro.tolist(), delay.tolist()))
                    start += len(keys)
                shard.worker.submit(actions)
            rows = []
            for shard in self.shards:
                reply = shard.worker.receive()
                if [r.env_id for r in reply] != list(shard.observations):
                    raise ValueError("Worker returned wrong environment order")
                for row in reply:
                    row.validate(self.gamma)
                    shard.observations[row.env_id] = row.observation
                rows.extend(reply)
            for name in ("reward", "discount", "duration_frames", "terminated", "truncated"):
                dtype = (
                    torch.long
                    if name == "duration_frames"
                    else torch.bool
                    if name in ("terminated", "truncated")
                    else torch.float32
                )
                add(
                    name, torch.tensor([getattr(r, name) for r in rows], dtype=dtype, device=device)
                )
            finals.extend(r.final_obs for r in rows)
            state = torch.cat(history.pop("state"))
            # Bootstrap cutoffs from the last live world, never from the autoreset state.
            bootstrap = [
                r.final_obs if r.truncated and r.final_obs else r.observation for r in rows
            ]
            staged = stage(bootstrap, device, include_masks=False)
            resets = torch.tensor([o.round_start for o in bootstrap], device=device)
            x, _ = self.model.encoder(staged.dense, staged.tokens, state, round_start=resets)
            terminated = history["terminated"][-1]
            add("next_value", self.model.value_head(x).squeeze(-1).masked_fill(terminated, 0))
            self.hidden = state.masked_fill((terminated | history["truncated"][-1])[:, None], 0)
            self.sink.increment("rollout.frames", sum(r.duration_frames for r in rows))
            for reading in self.timer.poll_ready():
                self.sink.observe("rollout.cuda_ms", reading)

        def flat(name: str) -> Tensor:
            return torch.cat(history[name])

        def scalar(name: str) -> Tensor:
            return flat(name).view(steps, -1)

        self.sink.increment("rollout.decisions", steps * len(self.hidden))
        for reading in self.timer.flush(synchronize=True):
            self.sink.observe("rollout.cuda_ms", reading)
        self.sink.flush()
        return TransitionBatch(
            scalar("reward"),
            scalar("duration_frames"),
            scalar("discount"),
            scalar("terminated"),
            scalar("truncated"),
            finals,
            flat("dense"),
            flat("tokens"),
            flat("hidden"),
            flat("macro"),
            flat("delay"),
            flat("log_prob"),
            scalar("value"),
            scalar("next_value"),
            flat("macro_mask") if "macro_mask" in history else None,
            flat("delay_mask") if "delay_mask" in history else None,
        )
