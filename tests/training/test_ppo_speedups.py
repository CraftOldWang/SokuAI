"""Step 4 precision, scheduling, and ownership checks."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from threading import Event, current_thread, main_thread
from threading import enumerate as threads
from typing import Any, Literal

import pytest
import torch

from ml.networks import Policy, StateEncoder
from ml.rollout import RolloutCollector, Shard, TransitionBatch
from ml.sampling import EpisodeSpec
from ml.train import online
from ml.train.ppo import trainer
from ml.train.recipes import parse_recipe, starter
from ml.train.run import TrainingRun
from ml.train.stages import align_stage_log
from tests.ml.test_collector_batched_storage import LAYOUT, _obs, _Worker
from tests.ml.test_ppo_cuda_graph import _batch


def test_switch_defaults_and_types() -> None:
    raw = json.loads(json.dumps(asdict(starter("ppo"))))
    for key in ("immediateRefill", "asyncRolloutOverlap", "ampDtype"):
        del raw[key]
    r = parse_recipe(raw)
    assert not r.immediateRefill and not r.asyncRolloutOverlap and r.ampDtype == "none"
    for key, value in (
        ("immediateRefill", 1),
        ("asyncRolloutOverlap", "true"),
        ("ampDtype", "fp16"),
    ):
        with pytest.raises(ValueError, match=key):
            parse_recipe({**raw, key: value})


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_amp_precision_and_graph(
    tmp_path: Path, device: Literal["cpu", "cuda"], monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.delenv("TH123_PPO_CUDA_GRAPH", raising=False)
    r = replace(
        starter("ppo"),
        device=device,
        stepsPerUpdate=6,
        hiddenDim=32,
        epochs=1,
        criticMode="separate",
        ampDtype="bf16",
        klCoef=0.01,
    )
    run = TrainingRun("ppo", r, tmp_path / "amp")
    dtypes: list[torch.dtype] = []

    def record(module: Any, args: Any, out: torch.Tensor) -> None:
        if torch.is_grad_enabled():
            dtypes.append(out.dtype)

    run.model.macro_head.register_forward_hook(record)
    run.model.value_head.register_forward_hook(record)
    batches = [_batch(run) for _ in range(3)]
    batches[-1].reset[2, 1] = True
    for batch in batches:
        trainer.optimize(run, batch)
        for param in run.model.parameters():
            assert param.dtype == torch.float32
            if param.grad is not None:
                assert param.grad.dtype == torch.float32 and param.grad.isfinite().all()
        metrics = json.loads((tmp_path / "amp/report.json").read_text())["metrics"]
        assert all(
            math.isfinite(metrics[k])
            for k in ("loss", "approx_kl", "value_loss", "kl", "clip_fraction")
        )
    assert set(dtypes) == {torch.bfloat16 if device == "cuda" else torch.float32}
    if device == "cuda":
        assert run.ppo_graph and run.ppo_graph.graph
        assert all(v.dtype == torch.float32 for v in run.ppo_graph.outputs.values())
    else:
        reference = TrainingRun("ppo", replace(r, ampDtype="none"), tmp_path / "default")
        for batch in batches:
            trainer.optimize(reference, batch)
        torch.testing.assert_close(
            run.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0
        )


def test_refill_precedes_straggler() -> None:
    reset = Event()
    model = Policy(
        StateEncoder(LAYOUT.block_ids, 8, {"resetOnRound": False, "observeForcedSpan": True})
    )

    class Fast(_Worker):
        def reset(self, episodes):
            reset.set()
            return super().reset(episodes)

    class Slow(_Worker):
        def receive(self):
            assert reset.wait(5), "fast shard blocked behind the slower worker"
            return super().receive()

    shards = [
        Shard(worker(model.encoder, [seed]), {0: _obs(seed, 0)})
        for worker, seed in [(Fast, 0), (Slow, 5)]
    ]
    with RolloutCollector(
        model, shards, 0.997, immediate_refill=True, refill=lambda: EpisodeSpec(8, "lua", "normal")
    ) as collector:
        batch = collector.collect(3)
    assert batch.terminated[:, 0].tolist() == [False, True, False]
    assert batch.reset[:, 0].tolist() == [False, False, True]
    assert not batch.reset[:, 1].any()
    assert batch.final_obs[1][0] is not None and batch.valid.all()
    assert batch.dense[2, 0, 0].item() == _obs(8, 2).dense[0]


def _recipe():
    return replace(
        starter("ppo"),
        device="cpu",
        workers=2,
        envsPerWorker=2,
        hiddenDim=8,
        opponentMix={"lua": 1},
        stepsPerUpdate=4,
        epochs=1,
        updates=3,
        saveEvery=1,
        horizonFrames=2,
        lookaheadBlockSize=5,
        snapshotSamplingMode="quota_bag",
        recurrentSemantics={"resetOnRound": False, "observeForcedSpan": False},
        immediateRefill=True,
        asyncRolloutOverlap=True,
        criticMode="separate",
    )


def test_overlap_pins_dynamic_selfplay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = replace(_recipe(), workers=1, opponentMix={"selfplay": 1}, freshStartRatio=1.0)
    run = TrainingRun("ppo", recipe, tmp_path)
    reset = online._OpponentWorker.reset
    optimize = trainer.optimize
    collect = RolloutCollector.collect
    published = [Event(), Event()]
    rollout = -1
    checked: set[int] = set()

    def start(collector: RolloutCollector, steps: int) -> TransitionBatch:
        nonlocal rollout
        rollout += 1
        return collect(collector, steps)

    pinned: list[Path] = []
    versions: list[bytes] = []

    def inspect(worker: online._OpponentWorker, episodes: Mapping[int, EpisodeSpec]) -> Any:
        path = Path(next(iter(episodes.values())).opponent.removeprefix("neural:"))
        assert path != tmp_path / "actor.json"
        pinned.append(path)
        if rollout > 0:
            assert published[rollout - 1].wait(10)
            assert path.read_bytes() == versions[rollout - 1]
            checked.add(rollout)
        return reset(worker, episodes)

    def update(r: TrainingRun, batch: TransitionBatch, **kwargs: Any) -> None:
        versions.append((tmp_path / "actor.json").read_bytes())
        optimize(r, batch, **kwargs)
        if r.step <= len(published):
            published[r.step - 1].set()

    monkeypatch.setattr(RolloutCollector, "collect", start)
    monkeypatch.setattr(online._OpponentWorker, "reset", inspect)
    monkeypatch.setattr(trainer, "optimize", update)
    online.train_online(run, 0)
    assert checked == {1, 2} and versions[0] != versions[1]
    assert all(not path.exists() for path in pinned)


def test_overlap_ownership_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = TrainingRun("ppo", _recipe(), tmp_path)
    collect, optimize = RolloutCollector.collect, trainer.optimize
    weights: list[torch.Tensor] = []
    trained = [next(run.model.parameters()).detach().clone()]
    saved: list[TransitionBatch] = []
    critic = run.model.critic_encoder
    assert critic is not None
    original_sequence = critic.sequence_states
    critic_steps = []

    def trace_critic(*args: Any, **kwargs: Any) -> Any:
        assert current_thread() is main_thread()
        if not torch.is_grad_enabled():
            critic_steps.append(run.step)
        return original_sequence(*args, **kwargs)

    monkeypatch.setattr(critic, "sequence_states", trace_critic)
    barriers = [Event() for _ in range(3)]

    def inspect(self: RolloutCollector, steps: int) -> TransitionBatch:
        assert current_thread() is not main_thread()
        assert not self.model.training
        for a, b in zip(self.model.parameters(), run.model.parameters(), strict=True):
            assert not a.requires_grad and a.data_ptr() != b.data_ptr()
        weights.append(next(self.model.parameters()).clone())
        barriers[len(weights) - 1].set()
        result = collect(self, steps)
        assert not result.value.numel()
        return result

    def update(r: TrainingRun, batch: TransitionBatch, **kwargs: Any) -> None:
        assert current_thread() is main_thread()
        if r.step < 2:
            assert barriers[r.step + 1].wait(5)
        assert batch.value.shape == batch.reward.shape
        snapshot = batch.dense.clone()
        saved.append(batch)
        optimize(r, batch, **kwargs)
        assert torch.equal(snapshot, batch.dense)
        trained.append(next(r.model.parameters()).detach().clone())

    with monkeypatch.context() as patch:
        patch.setattr(RolloutCollector, "collect", inspect)
        patch.setattr(trainer, "optimize", update)
        online.train_online(run, 0)
    assert critic_steps == [0, 1, 2]
    assert run.step == run.optimizer_steps == len(saved) == 3
    assert not torch.equal(trained[0], trained[1])
    for actual, expected in zip(weights, [trained[0], trained[0], trained[1]], strict=True):
        assert torch.equal(actual, expected)
    for a, b in pairwise(saved):
        for name, value in vars(a).items():
            if isinstance(value, torch.Tensor) and value.numel():
                assert value.data_ptr() != getattr(b, name).data_ptr()
    checkpoint = tmp_path / "checkpoint.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert state["step"] == state["optimizer_steps"] == 3
    assert state["lookahead"] == run.lookahead_state and state["snapshot_quota"] == run.quota_state
    align_stage_log(tmp_path, 3)
    resumed = TrainingRun("ppo", replace(run.recipe, updates=1), tmp_path, resume=checkpoint)
    assert resumed.rollout_rng is not None
    assert torch.equal(state["rollout_rng"], resumed.rollout_rng)
    assert resumed.lookahead_state == run.lookahead_state and resumed.quota_state == run.quota_state
    online.train_online(resumed, 0)
    assert resumed.step == resumed.optimizer_steps == 4
    records = [json.loads(line) for line in (tmp_path / "updates.jsonl").read_text().splitlines()]
    assert [row["step"] for row in records] == [1, 2, 3, 4]
    for row in records:
        m = row["metrics"]
        assert m["fps"] == m["end_to_end_fps"] == 1000 * m["frames"] / m["update_wall_ms"]
        assert m["rollout_ms"] > 0 and m["update_wall_ms"] >= m["train_ms"] > 0


@pytest.mark.parametrize("source", ["collector", "trainer"])
def test_overlap_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    run = TrainingRun("ppo", _recipe(), tmp_path)
    processes: list[Any] = []
    reset = online.SubprocessWorkerPool.reset

    def track(self, episodes):
        processes.extend(t.process for t in self.transports)
        return reset(self, episodes)

    monkeypatch.setattr(online.SubprocessWorkerPool, "reset", track)
    collect = RolloutCollector.collect
    calls = 0

    def fail(self, steps):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("collection failed")
        return collect(self, steps)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    if source == "collector":
        monkeypatch.setattr(RolloutCollector, "collect", fail)
    else:
        monkeypatch.setattr(trainer, "optimize", interrupt)
    with pytest.raises(RuntimeError if source == "collector" else KeyboardInterrupt):
        online.train_online(run, 0)
    assert processes and all(p.poll() is not None for p in processes)
    assert not any(t.name.startswith("ppo-rollout") for t in threads())
